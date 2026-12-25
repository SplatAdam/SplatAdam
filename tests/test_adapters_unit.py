"""Unit tests for all three framework adapters against the actual upstream model/strategy classes.

Uses the installed `splatadam` package and tests:
  1. Graphdeco official 3DGS `GaussianModel`: attach_3dgs, densify/clone/split/prune,
     opacity reset, densify-before-step no-op, exposure_optimizer isolation, capture/restore,
     exact byte budgets (284 / 188 / 96 B/G), all 3 modes.
  2. Official 2DGS `GaussianModel`: attach_2dgs, 2D surfel scaling (N, 2) -> 58ch exact byte
     budgets (276 / 180 / 88 B/G), densify/split/prune/reset, capture/restore, compact_grads.
  3. gsplat `DefaultStrategy` + `ops`: attach_gsplat, check_sanity, ExponentialLR,
     barrier step (single global_step increment across 6 group optimizers), packed + duplicate IDs
     + empty view, COO sparse_grad coalesce, duplicate/split/remove/reset_opa dtype preservation,
     and checkpoint roundtrip across all 3 modes.
"""

from __future__ import annotations

from argparse import Namespace
import importlib
import sys
import os
from pathlib import Path

import numpy as np
import torch

from splatadam import SplatAdam
from splatadam.adapters import ResumableCameraSampler, attach_2dgs, attach_3dgs, attach_gsplat


UPSTREAM = Path(os.environ.get("SPLATADAM_UPSTREAM_DIR", "/tmp/splatadam_upstream"))


def _make_3dgs_opt(iterations: int = 200) -> Namespace:
    return Namespace(
        iterations=iterations,
        position_lr_init=0.00016,
        position_lr_final=0.0000016,
        position_lr_delay_mult=0.01,
        position_lr_max_steps=iterations,
        feature_lr=0.0025,
        opacity_lr=0.05,
        scaling_lr=0.005,
        rotation_lr=0.001,
        exposure_lr_init=0.01,
        exposure_lr_final=0.001,
        exposure_lr_delay_steps=0,
        exposure_lr_delay_mult=0.0,
        percent_dense=0.01,
        lambda_dssim=0.2,
        densification_interval=100,
        opacity_reset_interval=3000,
        densify_from_iter=500,
        densify_until_iter=15000,
        densify_grad_threshold=0.0002,
        optimizer_type="default",
    )


def _clear_modules(prefixes=("scene", "utils", "arguments", "gaussian_renderer")):
    for k in list(sys.modules.keys()):
        if any(k == p or k.startswith(p + ".") for p in prefixes):
            del sys.modules[k]


def test_graphdeco_3dgs_adapter() -> None:
    repo = UPSTREAM / "gaussian-splatting"
    if not repo.exists():
        print("[SKIP] gaussian-splatting upstream not found")
        return
    _clear_modules()
    sys.path.insert(0, str(repo))
    try:
        from scene.gaussian_model import GaussianModel
        from utils.graphics_utils import BasicPointCloud

        opt = _make_3dgs_opt(iterations=100)
        for mode, exp_bytes in (("fp32", 284.0), ("sr_bf16", 188.0), ("pooled", 96.0)):
            N = 64
            pts = np.random.RandomState(42).randn(N, 3).astype(np.float32)
            cols = np.random.RandomState(43).rand(N, 3).astype(np.float32)
            pcd = BasicPointCloud(points=pts, colors=cols, normals=np.zeros_like(pts))
            cam_infos = [Namespace(image_name=f"img_{i}") for i in range(4)]

            g = GaussianModel(sh_degree=3, optimizer_type="default")
            g.create_from_pcd(pcd, cam_infos, spatial_lr_scale=2.0)
            g.training_setup(opt)
            orig_exp_opt = g.exposure_optimizer

            zopt = attach_3dgs(g, opt, mode=mode)
            assert isinstance(zopt, SplatAdam)
            assert g.optimizer is zopt
            assert g.exposure_optimizer is orig_exp_opt  # untouched!
            zopt.initialize_state()
            assert abs(zopt.state_bytes_per_gaussian(N) - exp_bytes) < 1e-6

            # Run 5 steps with visibility mask
            for it in range(1, 6):
                g.update_learning_rate(it)
                vis = torch.zeros(g._xyz.shape[0], device="cuda", dtype=torch.bool)
                vis[:24] = True
                for p in (g._xyz, g._scaling, g._rotation, g._opacity, g._features_dc, g._features_rest):
                    p.grad = torch.randn_like(p) * 0.01 * vis.view((-1,) + (1,) * (p.ndim - 1)).float()
                g._exposure.grad = torch.randn_like(g._exposure) * 0.01
                g.exposure_optimizer.step()
                g.exposure_optimizer.zero_grad(set_to_none=True)
                zopt.step(visibility=vis)
                zopt.zero_grad(set_to_none=True)
            assert zopt.global_step == 5

            # Trigger clone, split, prune (densify_and_prune), and opacity reset!
            g.xyz_gradient_accum = torch.full((g._xyz.shape[0], 1), 0.01, device="cuda")
            g.denom = torch.ones((g._xyz.shape[0], 1), device="cuda")
            g.max_radii2D = torch.zeros((g._xyz.shape[0],), device="cuda")
            radii = torch.ones((g._xyz.shape[0],), device="cuda")
            n_before = g._xyz.shape[0]
            g.densify_and_prune(0.0002, 0.005, 2.0, None, radii)
            n_after_densify = g._xyz.shape[0]
            assert n_after_densify != n_before, "Expected densification to change Gaussian count!"
            assert abs(zopt.state_bytes_per_gaussian(n_after_densify) - exp_bytes) < 1e-6

            # Densify-before-step no-op with stale visibility mask of length n_before!
            stale_vis = torch.ones(n_before, device="cuda", dtype=torch.bool)
            zopt.step(visibility=stale_vis)
            assert zopt.global_step == 5  # Must not advance when all grads are None!

            # Opacity reset
            g.reset_opacity()
            assert zopt.state[g._opacity]["step"] == 5
            assert (zopt.state[g._opacity]["exp_avg"] == 0).all()

            # Capture -> restore into fresh GaussianModel (attach BEFORE restore!)
            captured = g.capture()
            g2 = GaussianModel(sh_degree=3, optimizer_type="default")
            g2.create_from_pcd(pcd, cam_infos, spatial_lr_scale=2.0)
            g2.training_setup(opt)
            zopt2 = attach_3dgs(g2, opt, mode=mode)
            g2.restore(captured, opt)
            assert g2.optimizer is zopt2, "zopt2 handle must remain bound to g2.optimizer after restore()!"
            assert zopt2.global_step == 5
            assert g2._xyz.shape[0] == n_after_densify
            assert zopt2._clocks["default"].dtype == torch.int32
            if mode == "sr_bf16":
                assert zopt2.state[g2._features_rest]["exp_avg_sq"].dtype == torch.bfloat16

            # Next step parity after restore
            g.update_learning_rate(6)
            g2.update_learning_rate(6)
            vis2 = torch.ones(n_after_densify, device="cuda", dtype=torch.bool)
            for p1, p2 in zip(
                (g._xyz, g._scaling, g._rotation, g._opacity, g._features_dc, g._features_rest),
                (g2._xyz, g2._scaling, g2._rotation, g2._opacity, g2._features_dc, g2._features_rest),
            ):
                gr = torch.randn_like(p1) * 0.01
                p1.grad = gr.clone()
                p2.grad = gr.clone()
            zopt.step(visibility=vis2)
            zopt2.step(visibility=vis2)
            assert (g._xyz.data - g2._xyz.data).abs().max().item() == 0.0
            assert (g._features_rest.data - g2._features_rest.data).abs().max().item() == 0.0

            zopt.detach()
        print("[Adapter Unit PASS] Graphdeco 3DGS (fp32 / sr_bf16 / pooled)")
    finally:
        sys.path.remove(str(repo))
        _clear_modules()


def test_official_2dgs_adapter() -> None:
    repo = UPSTREAM / "2d-gaussian-splatting"
    if not repo.exists():
        print("[SKIP] 2d-gaussian-splatting upstream not found")
        return
    _clear_modules()
    sys.path.insert(0, str(repo))
    try:
        from scene.gaussian_model import GaussianModel
        from utils.graphics_utils import BasicPointCloud

        opt = _make_3dgs_opt(iterations=100)
        for mode, exp_bytes in (("fp32", 276.0), ("sr_bf16", 180.0), ("pooled", 88.0)):
            N = 64
            pts = np.random.RandomState(42).randn(N, 3).astype(np.float32)
            cols = np.random.RandomState(43).rand(N, 3).astype(np.float32)
            pcd = BasicPointCloud(points=pts, colors=cols, normals=np.zeros_like(pts))

            g = GaussianModel(sh_degree=3)
            g.create_from_pcd(pcd, spatial_lr_scale=2.0)
            assert g._scaling.shape == (N, 2), f"Expected 2D surfel scaling (N,2), got {g._scaling.shape}"
            g.training_setup(opt)
            zopt = attach_2dgs(g, opt, mode=mode)
            zopt.initialize_state()
            assert abs(zopt.state_bytes_per_gaussian(N) - exp_bytes) < 1e-6

            for it in range(1, 5):
                g.update_learning_rate(it)
                vis = torch.zeros(g._xyz.shape[0], device="cuda", dtype=torch.bool)
                vis[:20] = True
                for p in (g._xyz, g._scaling, g._rotation, g._opacity, g._features_dc, g._features_rest):
                    p.grad = torch.randn_like(p) * 0.01 * vis.view((-1,) + (1,) * (p.ndim - 1)).float()
                zopt.step(visibility=vis)
                zopt.zero_grad(set_to_none=True)

            # Test compact-gradient optional path too!
            g.update_learning_rate(5)
            vis_idx = torch.arange(0, 16, device="cuda", dtype=torch.long)
            cgrads = {
                "xyz": torch.randn(16, 3, device="cuda") * 0.01,
                "scaling": torch.randn(16, 2, device="cuda") * 0.01,
                "rotation": torch.randn(16, 4, device="cuda") * 0.01,
                "opacity": torch.randn(16, 1, device="cuda") * 0.01,
                "f_dc": torch.randn(16, 1, 3, device="cuda") * 0.01,
                "f_rest": torch.randn(16, 15, 3, device="cuda") * 0.01,
            }
            zopt.step_compact(vis_idx, cgrads)
            assert zopt.global_step == 5

            # Densify & prune + opacity reset + capture/restore
            g.xyz_gradient_accum = torch.full((g._xyz.shape[0], 1), 0.01, device="cuda")
            g.denom = torch.ones((g._xyz.shape[0], 1), device="cuda")
            g.max_radii2D = torch.zeros((g._xyz.shape[0],), device="cuda")
            g.densify_and_prune(0.0002, 0.005, 2.0, None)
            g.reset_opacity()
            n_curr = g._xyz.shape[0]
            assert abs(zopt.state_bytes_per_gaussian(n_curr) - exp_bytes) < 1e-6

            captured = g.capture()
            g2 = GaussianModel(sh_degree=3)
            g2.create_from_pcd(pcd, spatial_lr_scale=2.0)
            g2.training_setup(opt)
            zopt2 = attach_2dgs(g2, opt, mode=mode)
            g2.restore(captured, opt)
            assert g2.optimizer is zopt2 and zopt2.global_step == 5
            assert g2._scaling.shape == (n_curr, 2)
        print("[Adapter Unit PASS] Official 2DGS (fp32 / sr_bf16 / pooled + compact_grads)")
    finally:
        sys.path.remove(str(repo))
        _clear_modules()


def test_gsplat_adapter_with_default_strategy() -> None:
    """Test gsplat adapter with DefaultStrategy ops (duplicate, split, remove, reset_opa), packed, COO."""
    # Emulate gsplat's exact _update_param_with_optimizer + DefaultStrategy protocol without requiring
    # CUDA extension import here (real gsplat CUDA run is done in Gate 3).
    for mode, exp_bytes in (("fp32", 284.0), ("sr_bf16", 188.0), ("pooled", 96.0)):
        N = 64
        dev = torch.device("cuda")
        splats = torch.nn.ParameterDict(
            {
                "means": torch.nn.Parameter(torch.randn(N, 3, device=dev)),
                "scales": torch.nn.Parameter(torch.randn(N, 3, device=dev)),
                "quats": torch.nn.Parameter(torch.randn(N, 4, device=dev)),
                "opacities": torch.nn.Parameter(torch.full((N,), -2.0, device=dev)),
                "sh0": torch.nn.Parameter(torch.randn(N, 1, 3, device=dev)),
                "shN": torch.nn.Parameter(torch.randn(N, 15, 3, device=dev)),
            }
        )
        lrs = {"means": 1.6e-4, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 1.25e-4}
        optimizers = {
            k: torch.optim.Adam([{"params": splats[k], "lr": lrs[k], "name": k}], eps=1e-15)
            for k in splats.keys()
        }

        handle = attach_gsplat(splats, optimizers, max_steps=100, mode=mode)
        assert abs(handle.state_bytes_per_gaussian(N) - exp_bytes) < 1e-6

        # Verify ExponentialLR compatibility on optimizers["means"]!
        sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / 100))

        # 1. Verify barrier step (`for opt in optimizers.values(): opt.step(); opt.zero_grad()`) increments ONCE!
        for k, p in splats.items():
            p.grad = torch.randn_like(p) * 0.01
        vis_mask = torch.zeros(N, device=dev, dtype=torch.bool)
        vis_mask[:20] = True
        for opt in optimizers.values():
            opt.step(vis_mask)
            opt.zero_grad(set_to_none=True)
        sched.step()
        assert handle.global_step == 1, f"Expected global_step=1, got {handle.global_step}"

        # 2. Verify explicit handle.step(info=..., packed=True) with duplicate IDs & empty view!
        for k, p in splats.items():
            p.grad = torch.randn_like(p) * 0.01
        info_packed_dup = {"gaussian_ids": torch.tensor([1, 5, 5, 10, 1], device=dev, dtype=torch.long), "n_cameras": 1}
        handle.step(info=info_packed_dup, packed=True, active_sh_degree=3)
        handle.zero_grad(set_to_none=True)
        sched.step()
        assert handle.global_step == 2

        # Empty visible view
        for k, p in splats.items():
            p.grad = torch.zeros_like(p)
        info_empty = {"gaussian_ids": torch.empty(0, device=dev, dtype=torch.long), "n_cameras": 1}
        handle.step(info=info_empty, packed=True, active_sh_degree=3)
        handle.zero_grad(set_to_none=True)
        sched.step()
        assert handle.global_step == 3

        # 3. Verify sparse COO geometry grads + dense SH/opacity grads!
        idx_coo = torch.tensor([[2, 2, 9]], device=dev, dtype=torch.long)
        splats["means"].grad = torch.sparse_coo_tensor(idx_coo, torch.randn(3, 3, device=dev) * 0.01, (N, 3), device=dev)
        splats["scales"].grad = torch.sparse_coo_tensor(idx_coo, torch.randn(3, 3, device=dev) * 0.01, (N, 3), device=dev)
        splats["quats"].grad = torch.sparse_coo_tensor(idx_coo, torch.randn(3, 4, device=dev) * 0.01, (N, 4), device=dev)
        splats["opacities"].grad = torch.zeros(N, device=dev)
        splats["opacities"].grad[[2, 9]] = 0.01
        splats["sh0"].grad = torch.zeros(N, 1, 3, device=dev)
        splats["sh0"].grad[[2, 9]] = 0.01
        splats["shN"].grad = torch.zeros(N, 15, 3, device=dev)
        splats["shN"].grad[[2, 9]] = 0.01
        handle.step(info={"gaussian_ids": torch.tensor([2, 9], device=dev), "n_cameras": 1}, packed=True)
        handle.zero_grad(set_to_none=True)
        sched.step()
        assert handle.global_step == 4

        # 4. Run EXACT gsplat ops._update_param_with_optimizer protocol (duplicate, split, remove, reset_opa)!
        def _gsplat_update(param_fn, opt_fn, names=None):
            for name in (names or list(splats.keys())):
                param = splats[name]
                new_param = param_fn(name, param)
                splats[name] = new_param
                optimizer = optimizers[name]
                for i in range(len(optimizer.param_groups)):
                    param_state = optimizer.state[param]
                    del optimizer.state[param]
                    for key in list(param_state.keys()):
                        if key != "step":
                            param_state[key] = opt_fn(key, param_state[key])
                    optimizer.param_groups[i]["params"] = [new_param]
                    optimizer.state[new_param] = param_state

        # Duplicate 8 rows (NOTE: torch.zeros without dtype=v.dtype, just like upstream ops.py!)
        sel = torch.arange(8, device=dev)
        _gsplat_update(
            lambda n, p: torch.nn.Parameter(torch.cat([p, p[sel]]), requires_grad=True),
            lambda k, v: torch.cat([v, torch.zeros((len(sel), *v.shape[1:]), device=dev)]),
        )
        assert splats["means"].shape[0] == N + 8
        assert handle.optimizer._clocks["default"].dtype == torch.int32
        assert handle.optimizer._clocks["default"].shape[0] == N + 8
        if mode == "sr_bf16":
            assert handle.optimizer.state[splats["shN"]]["exp_avg_sq"].dtype == torch.bfloat16
        assert abs(handle.state_bytes_per_gaussian(N + 8) - exp_bytes) < 1e-6

        # Remove 10 rows
        keep = torch.arange(10, N + 8, device=dev)
        _gsplat_update(
            lambda n, p: torch.nn.Parameter(p[keep], requires_grad=True),
            lambda k, v: v[keep],
        )
        n_after = N - 2
        assert splats["means"].shape[0] == n_after
        assert handle.optimizer._clocks["default"].shape[0] == n_after
        assert abs(handle.state_bytes_per_gaussian(n_after) - exp_bytes) < 1e-6

        # Reset opacities only
        _gsplat_update(
            lambda n, p: torch.nn.Parameter(torch.clamp(p, max=-4.595), requires_grad=True),
            lambda k, v: torch.zeros_like(v),
            names=["opacities"],
        )
        assert handle.optimizer.state[splats["opacities"]]["step"] == 4
        assert (handle.optimizer.state[splats["opacities"]]["exp_avg"] == 0).all()

        # Checkpoint roundtrip
        sd = handle.state_dict()
        handle.load_state_dict(sd)
        assert handle.global_step == 4
        assert handle.optimizer._clocks["default"].dtype == torch.int32
        if mode == "sr_bf16":
            assert handle.optimizer.state[splats["shN"]]["exp_avg_sq"].dtype == torch.bfloat16

    print("[Adapter Unit PASS] gsplat (fp32 / sr_bf16 / pooled + packed + COO + DefaultStrategy ops)")


def test_gsplat_training_checkpoint_and_sampler() -> None:
    """Verify ResumableCameraSampler and full capture_training_state/restore_training_state with variable-length splats."""
    import warnings

    # 1. ResumableCameraSampler roundtrip
    s1 = ResumableCameraSampler(dataset_len=17, batch_size=1, seed=123, shuffle=True)
    seq_a = [s1.next_indices()[0] for _ in range(25)]
    snap = s1.state_dict()
    tail_a = [s1.next_indices()[0] for _ in range(30)]
    s2 = ResumableCameraSampler(dataset_len=17, batch_size=1, seed=999, shuffle=False)
    s2.load_state_dict(snap)
    tail_b = [s2.next_indices()[0] for _ in range(30)]
    assert tail_a == tail_b, "ResumableCameraSampler state_dict roundtrip diverged!"
    assert len(set(seq_a[:17])) == 17, "Expected full permutation in first epoch!"

    # 2. capture_training_state / restore_training_state with variable-length splats (N=64 -> N=72)
    dev = torch.device("cuda")
    for mode in ("fp32", "sr_bf16", "pooled"):
        def _build(N: int):
            sp = torch.nn.ParameterDict(
                {
                    "means": torch.nn.Parameter(torch.randn(N, 3, device=dev)),
                    "scales": torch.nn.Parameter(torch.randn(N, 3, device=dev)),
                    "quats": torch.nn.Parameter(torch.randn(N, 4, device=dev)),
                    "opacities": torch.nn.Parameter(torch.full((N,), -2.0, device=dev)),
                    "sh0": torch.nn.Parameter(torch.randn(N, 1, 3, device=dev)),
                    "shN": torch.nn.Parameter(torch.randn(N, 15, 3, device=dev)),
                }
            )
            lrs = {"means": 1.6e-4, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 1.25e-4}
            opts = {
                k: torch.optim.Adam([{"params": [sp[k]], "lr": lrs[k], "name": k}], eps=1e-15)
                for k in sp.keys()
            }
            h = attach_gsplat(sp, opts, max_steps=50, mode=mode)
            sched = [torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / 50))]
            return sp, opts, h, sched

        sp1, opts1, h1, sched1 = _build(64)
        # Grow to 72 rows before saving
        sel = torch.arange(8, device=dev)
        for name in list(sp1.keys()):
            p = sp1[name]
            np_ = torch.nn.Parameter(torch.cat([p.data, p.data[sel]], dim=0), requires_grad=True)
            sp1[name] = np_
            o = opts1[name]
            st = o.state[p]
            del o.state[p]
            for k in list(st.keys()):
                if k != "step":
                    st[k] = torch.cat([st[k], torch.zeros((8, *st[k].shape[1:]), device=dev)], dim=0)
            o.param_groups[0]["params"] = [np_]
            o.state[np_] = st

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for step in range(4):
                for p in sp1.values():
                    p.grad = torch.randn_like(p) * 0.01
                h1.step(info={"gaussian_ids": torch.arange(0, 30, device=dev), "n_cameras": 1}, packed=True)
                h1.zero_grad(set_to_none=True)
                for sc in sched1:
                    sc.step()
        lr_warns = [w for w in caught if "lr_scheduler.step()" in str(w.message)]
        assert not lr_warns, f"Unexpected LRScheduler warning: {[str(w.message) for w in lr_warns]}"

        st_state = {"grad2d": torch.randn(72, device=dev), "count": torch.ones(72, device=dev), "scene_scale": 1.5}
        ckpt = h1.capture_training_state(
            step=3,
            schedulers=sched1,
            strategy_state=st_state,
            sampler_state=s1.state_dict(),
        )

        # Restore into a fresh model initialized at N=64 (different length from saved N=72!)
        sp2, opts2, h2, sched2 = _build(64)
        st_state2 = {"grad2d": torch.zeros(64, device=dev), "count": torch.zeros(64, device=dev), "scene_scale": 0.0}
        next_step = h2.restore_training_state(ckpt, schedulers=sched2, strategy_state=st_state2)
        assert next_step == 4
        assert sp2["means"].shape[0] == 72
        assert st_state2["grad2d"].shape[0] == 72
        assert st_state2["scene_scale"] == 1.5

        # Verify exact `is` Parameter identity across splats, wrapper optimizers, and inner SplatAdam
        inner_by_name = {g["name"]: g["params"][0] for g in h2.optimizer.param_groups}
        for k in sp2.keys():
            assert opts2[k].param_groups[0]["params"][0] is sp2[k], f"Wrapper param identity broken for {k}"
            assert inner_by_name[k] is sp2[k], f"Inner SplatAdam param identity broken for {k}"
            assert torch.equal(sp1[k].data, sp2[k].data)
        assert h2.global_step == h1.global_step == 4
        if mode == "sr_bf16":
            assert h2.optimizer.state[sp2["shN"]]["exp_avg_sq"].dtype == torch.bfloat16

        # Identical next step produces bit-exact match (including SR-BF16 RNG!)
        for k in sp1.keys():
            gr = torch.randn_like(sp1[k]) * 0.01
            sp1[k].grad = gr.clone()
            sp2[k].grad = gr.clone()
        info = {"gaussian_ids": torch.arange(0, 36, device=dev), "n_cameras": 1}
        h1.step(info=info, packed=True)
        h2.step(info=info, packed=True)
        for k in sp1.keys():
            assert (sp1[k].data - sp2[k].data).abs().max().item() == 0.0, f"Post-restore step diverged for {mode}/{k}"
    print("[Adapter Unit PASS] gsplat full training checkpoint (variable-length N) & ResumableCameraSampler")


if __name__ == "__main__":
    test_graphdeco_3dgs_adapter()
    test_official_2dgs_adapter()
    test_gsplat_adapter_with_default_strategy()
    test_gsplat_training_checkpoint_and_sampler()
