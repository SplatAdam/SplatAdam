"""Gate 2: State lifecycle, per-Gaussian memory budget, checkpointing & safety tests.

Verifies:
  1. Synthetic Gaussians with unique row IDs undergoing:
     clone/append, split, prune, reorder (including N_new == N_old), opacity reset,
     parameter replacement, densify-before-step (grad=None + stale visibility mask),
     checkpoint save/load, and multi-step continuation.
  2. Exact deduplicated storage byte budgets on standard 59-channel degree-3 3DGS:
     - Dense Adam reference: 472 B/G
     - SplatAdam fp32:       284 B/G
     - SplatAdam sr_bf16:    188 B/G
     - SplatAdam pooled:      96 B/G
     And non-59ch (e.g. 2DGS 58ch: xyz:3, scaling:2, rot:4, opacity:1, sh:48):
     - fp32:    9*8 + 1*8 + 48*4 + 4 = 276 B/G
     - sr_bf16: 9*8 + 1*8 + 48*2 + 4 = 180 B/G
     - pooled:  9*8 + 1*8 + 4 + 4    =  88 B/G
  3. Checkpoint dtype preservation (exp_avg_sq stays bfloat16 in sr_bf16; clocks stay int32)
     + SR RNG state restoration (exact bit-identical next steps after resume!).
  4. Raw Dense Adam checkpoint rejection with clear error.
  5. Visibility audit mode, COO sparse gradient coalesce (duplicate rows summed before squaring),
     shared clock automatic isolation on mixed grad=None / distinct active sets,
     strict schedule mutation detection, and unknown group/option rejection.
"""

from __future__ import annotations

import copy
import io
import torch

from splatadam import SplatAdam


def _make_59ch(N: int, device: torch.device, seed: int = 0) -> dict:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return {
        "xyz": torch.nn.Parameter(torch.randn(N, 3, generator=gen).to(device)),
        "scaling": torch.nn.Parameter(torch.randn(N, 3, generator=gen).to(device)),
        "rotation": torch.nn.Parameter(torch.randn(N, 4, generator=gen).to(device)),
        "opacity": torch.nn.Parameter(torch.full((N, 1), -2.0, device=device)),
        "f_dc": torch.nn.Parameter(torch.randn(N, 1, 3, generator=gen).to(device)),
        "f_rest": torch.nn.Parameter(torch.randn(N, 15, 3, generator=gen).to(device)),
    }


def _make_opt(ps: dict, mode: str, **kwargs) -> SplatAdam:
    pgs = [
        {"params": [ps["xyz"]], "lr": 1.6e-3, "name": "xyz"},
        {"params": [ps["scaling"]], "lr": 5e-3, "name": "scaling"},
        {"params": [ps["rotation"]], "lr": 1e-3, "name": "rotation"},
        {"params": [ps["opacity"]], "lr": 5e-2, "name": "opacity"},
        {"params": [ps["f_dc"]], "lr": 2.5e-3, "name": "f_dc"},
        {"params": [ps["f_rest"]], "lr": 1.25e-4, "name": "f_rest"},
    ]
    return SplatAdam(pgs, betas=(0.9, 0.999), eps=1e-15, mode=mode, **kwargs)


def test_memory_budgets(device: torch.device) -> dict:
    N = 1024
    expected_59 = {"fp32": 284.0, "sr_bf16": 188.0, "pooled": 96.0}
    measured_59 = {}
    for mode, exp_b in expected_59.items():
        ps = _make_59ch(N, device)
        opt = _make_opt(ps, mode=mode)
        opt.initialize_state()
        b = opt.state_bytes_per_gaussian(N)
        breakdown = opt.state_memory_bytes()
        assert abs(b - exp_b) < 1e-6, f"59ch {mode}: expected {exp_b} B/G, got {b} ({breakdown})"
        measured_59[mode] = {"bytes_per_gaussian": b, "breakdown_bytes": breakdown}

    # 2DGS 58-channel surfel (2D scaling instead of 3D scaling)
    expected_58 = {"fp32": 276.0, "sr_bf16": 180.0, "pooled": 88.0}
    measured_58 = {}
    for mode, exp_b in expected_58.items():
        ps = _make_59ch(N, device)
        ps["scaling"] = torch.nn.Parameter(torch.randn(N, 2, device=device))
        opt = _make_opt(ps, mode=mode)
        opt.initialize_state()
        b = opt.state_bytes_per_gaussian(N)
        assert abs(b - exp_b) < 1e-6, f"58ch {mode}: expected {exp_b} B/G, got {b}"
        measured_58[mode] = b

    # Geometry-only (10ch geom + 1ch opacity, no SH): 10*8 + 1*8 + 4 = 92 B/G
    ps_g = _make_59ch(N, device)
    opt_g = SplatAdam(
        [
            {"params": [ps_g["xyz"]], "lr": 1e-3, "role": "geometry"},
            {"params": [ps_g["scaling"]], "lr": 5e-3, "role": "geometry"},
            {"params": [ps_g["rotation"]], "lr": 1e-3, "role": "geometry"},
            {"params": [ps_g["opacity"]], "lr": 5e-2, "role": "opacity"},
        ],
        mode="fp32",
    )
    opt_g.initialize_state()
    b_geom_only = opt_g.state_bytes_per_gaussian(N)
    assert abs(b_geom_only - 92.0) < 1e-6, f"Geometry-only expected 92 B/G, got {b_geom_only}"

    return {"59ch": measured_59, "58ch_2dgs": measured_58, "geom_plus_opacity_only": b_geom_only}


def test_row_lifecycle_and_checkpoint(device: torch.device) -> None:
    """Track unique row IDs across append, prune, reorder, opacity reset, densify-before-step, save/load."""
    for mode in ("fp32", "sr_bf16", "pooled"):
        N = 40
        ps = _make_59ch(N, device, seed=10)
        opt = _make_opt(ps, mode=mode, sr_seed=4242)

        # Run 8 steps with distinct visibility per row so each row has unique moments & clock
        row_ids = torch.arange(N, device=device)
        for step_i in range(8):
            vis = torch.zeros(N, device=device, dtype=torch.bool)
            vis[step_i * 4 : (step_i + 1) * 4 + 8] = True
            for k, p in ps.items():
                g = torch.randn_like(p) * 0.05
                g = g * vis.view((N,) + (1,) * (p.ndim - 1)).float()
                p.grad = g
            opt.step(visibility=vis, skip_zero_grad=False)

        assert opt.global_step == 8
        assert opt.state[ps["opacity"]]["step"] == 8
        # Verify no dangling old parameters
        assert len(opt.state) == len(ps)

        # Snapshot pre-migration row state for surviving rows
        xyz_m_before = opt.state[ps["xyz"]]["exp_avg"].clone()
        clk_before = opt._clocks["default"].clone()
        pv_before = opt._pooled_v["sh"].clone() if mode == "pooled" else None
        sh_v_before = opt.state[ps["f_rest"]]["exp_avg_sq"].clone() if mode != "pooled" else None

        # 1. Append 12 new rows (clone/split)
        n_add = 12
        pairs = []
        new_ps = {}
        for k, p in ps.items():
            np_ = torch.nn.Parameter(torch.cat([p.data, torch.zeros((n_add, *p.shape[1:]), device=device)], dim=0))
            pairs.append((p, np_))
            new_ps[k] = np_
        opt.append_rows(pairs, n_add)
        ps = new_ps
        row_ids = torch.cat([row_ids, torch.full((n_add,), -1, device=device)])
        assert len(opt.state) == len(ps), "Dangling state after append!"
        assert opt._clocks["default"].shape[0] == N + n_add
        assert (opt._clocks["default"][N:] == 0).all()
        assert torch.equal(opt._clocks["default"][:N], clk_before)
        assert torch.equal(opt.state[ps["xyz"]]["exp_avg"][:N], xyz_m_before)
        assert (opt.state[ps["xyz"]]["exp_avg"][N:] == 0).all()

        # 2. Prune (keep odd indices + all newly appended)
        keep_mask = torch.zeros(N + n_add, device=device, dtype=torch.bool)
        keep_mask[1:N:2] = True
        keep_mask[N:] = True
        pairs = []
        new_ps = {}
        for k, p in ps.items():
            np_ = torch.nn.Parameter(p.data[keep_mask].contiguous())
            pairs.append((p, np_))
            new_ps[k] = np_
        opt.prune_rows(pairs, keep_mask)
        ps = new_ps
        row_ids = row_ids[keep_mask]
        M_curr = int(keep_mask.sum().item())
        assert len(opt.state) == len(ps), "Dangling state after prune!"
        assert opt._clocks["default"].shape[0] == M_curr
        # Check surviving original odd rows match exactly
        orig_keep_idx = torch.arange(1, N, 2, device=device)
        assert torch.equal(opt._clocks["default"][: orig_keep_idx.numel()], clk_before[orig_keep_idx])
        assert torch.equal(opt.state[ps["xyz"]]["exp_avg"][: orig_keep_idx.numel()], xyz_m_before[orig_keep_idx])
        if mode == "pooled":
            assert torch.equal(opt._pooled_v["sh"][: orig_keep_idx.numel()], pv_before[orig_keep_idx])
        else:
            assert torch.equal(opt.state[ps["f_rest"]]["exp_avg_sq"][: orig_keep_idx.numel()], sh_v_before[orig_keep_idx])

        # 3. Same-length reorder (reverse permutation!) — catches double-permutation bugs on shared buffers!
        perm = torch.arange(M_curr - 1, -1, -1, device=device, dtype=torch.long)
        clk_pre_reorder = opt._clocks["default"].clone()
        pv_pre_reorder = opt._pooled_v["sh"].clone() if mode == "pooled" else None
        pairs = []
        new_ps = {}
        for k, p in ps.items():
            np_ = torch.nn.Parameter(p.data.index_select(0, perm).contiguous())
            pairs.append((p, np_))
            new_ps[k] = np_
        opt.reorder_rows(pairs, perm)
        ps = new_ps
        assert torch.equal(opt._clocks["default"], clk_pre_reorder.index_select(0, perm))
        if mode == "pooled":
            assert torch.equal(opt._pooled_v["sh"], pv_pre_reorder.index_select(0, perm))

        # 4. Opacity reset (replace_param with reset_state=True, keep_step=True)
        old_op = ps["opacity"]
        new_op = torch.nn.Parameter(torch.clamp(old_op.data, max=-4.59512))
        opt.replace_param(old_op, new_op, reset_state=True, keep_step=True)
        ps["opacity"] = new_op
        assert opt.state[ps["opacity"]]["step"] == 8, "opacity reset must preserve Adam step count!"
        assert (opt.state[ps["opacity"]]["exp_avg"] == 0).all()
        assert (opt.state[ps["opacity"]]["exp_avg_sq"] == 0).all()

        # Verify next opacity step matches torch.optim.Adam after reset!
        op_ref = torch.nn.Parameter(new_op.data.clone())
        adam_ref = torch.optim.Adam([op_ref], lr=5e-2, betas=(0.9, 0.999), eps=1e-15)
        adam_ref.state[op_ref]["step"] = torch.tensor(8.0)
        adam_ref.state[op_ref]["exp_avg"] = torch.zeros_like(op_ref)
        adam_ref.state[op_ref]["exp_avg_sq"] = torch.zeros_like(op_ref)

        # 5. Densify-before-step edge case: all grads are None + stale visibility mask of old length N!
        stale_vis = torch.ones(N, device=device, dtype=torch.bool)
        for p in ps.values():
            p.grad = None
        step_before_noop = opt.global_step
        opt.step(visibility=stale_vis)  # Must be a clean no-op, NOT crash on N != M_curr!
        assert opt.global_step == step_before_noop

        # 6. Checkpoint save -> reload into fresh optimizer -> exact bit-identical next 5 steps!
        buf = io.BytesIO()
        torch.save({"params": {k: p.data.clone() for k, p in ps.items()}, "opt": opt.state_dict()}, buf)
        buf.seek(0)
        ckpt = torch.load(buf, map_location=device)

        ps_res = {k: torch.nn.Parameter(v.to(device).clone()) for k, v in ckpt["params"].items()}
        opt_res = _make_opt(ps_res, mode=mode, sr_seed=99999)  # intentionally different seed before load
        opt_res.load_state_dict(ckpt["opt"])

        # Verify strict dtype preservation after reload!
        assert opt_res._clocks["default"].dtype == torch.int32, "Shared clock dtype corrupted after load!"
        if mode == "sr_bf16":
            assert opt_res.state[ps_res["f_dc"]]["exp_avg_sq"].dtype == torch.bfloat16, "f_dc v promoted from bf16!"
            assert opt_res.state[ps_res["f_rest"]]["exp_avg_sq"].dtype == torch.bfloat16, "f_rest v promoted from bf16!"
        elif mode == "fp32":
            assert opt_res.state[ps_res["f_rest"]]["exp_avg_sq"].dtype == torch.float32
        else:
            assert opt_res._pooled_v["sh"].dtype == torch.float32

        # Run 5 identical steps on original vs resumed (including opacity parity check on step 1!)
        for s in range(5):
            vis = torch.rand(M_curr, device=device) < 0.5
            vis[0] = True
            for k in ps:
                g = torch.randn_like(ps[k]) * 0.05 * vis.view((M_curr,) + (1,) * (ps[k].ndim - 1)).float()
                ps[k].grad = g.clone()
                ps_res[k].grad = g.clone()
                if s == 0 and k == "opacity":
                    op_ref.grad = g.clone()
            opt.step(visibility=vis, skip_zero_grad=False)
            opt_res.step(visibility=vis, skip_zero_grad=False)
            if s == 0:
                adam_ref.step()
                op_diff = (ps["opacity"].data - op_ref.data).abs().max().item()
                assert op_diff < 1e-6, f"Post-reset opacity parity failed: {op_diff}"

        for k in ps:
            diff = (ps[k].data - ps_res[k].data).abs().max().item()
            assert diff == 0.0, f"Mode {mode} param {k} diverged after checkpoint resume: {diff}"


def test_audit_coo_safety_and_errors(device: torch.device) -> None:
    """Test visibility audit, COO coalesce, duplicate indices, raw Adam guard, schedule guard, clock isolation."""
    N = 32
    # 1. Raw Dense Adam checkpoint rejection
    ps = _make_59ch(N, device)
    adam = torch.optim.Adam([p for p in ps.values()], lr=1e-3)
    for p in ps.values():
        p.grad = torch.ones_like(p) * 0.01
    adam.step()
    opt = _make_opt(ps, mode="fp32")
    try:
        opt.load_state_dict(adam.state_dict())
        raise AssertionError("Should have rejected raw Dense Adam checkpoint!")
    except ValueError as exc:
        assert "splatadam_meta" in str(exc)

    # 2. Unknown parameter group / unsupported options rejection
    try:
        SplatAdam([{"params": [ps["xyz"]], "name": "camera_exposure"}])
        raise AssertionError("Should have rejected unknown group 'camera_exposure'!")
    except ValueError as exc:
        assert "camera_exposure" in str(exc)

    try:
        SplatAdam([{"params": [ps["xyz"]], "name": "xyz"}], weight_decay=1e-4)
        raise AssertionError("Should have rejected non-zero weight_decay!")
    except ValueError:
        pass

    # 3. Strict schedule mutation detection
    p_z = torch.nn.Parameter(torch.randn(N, 3, device=device))
    opt_s = SplatAdam([{"params": [p_z], "lr": 1e-3, "role": "geometry"}], schedule_check="strict")
    p_z.grad = torch.ones_like(p_z) * 0.01
    opt_s.step(visibility=torch.ones(N, device=device, dtype=torch.bool))
    opt_s.param_groups[0]["lr"] = 5e-4  # unexpected external change!
    p_z.grad = torch.ones_like(p_z) * 0.01
    try:
        opt_s.step(visibility=torch.ones(N, device=device, dtype=torch.bool))
        raise AssertionError("Should have caught unexpected external LR change!")
    except RuntimeError as exc:
        assert "External LR change" in str(exc)

    # 4. Visibility audit detects missed non-zero gradients (e.g. from regularizer outside frustum)
    p_a = torch.nn.Parameter(torch.randn(N, 3, device=device))
    opt_a = SplatAdam([{"params": [p_a], "lr": 1e-3, "name": "xyz"}], audit_visibility=True, audit_on_miss="record")
    p_a.grad = torch.zeros_like(p_a)
    p_a.grad[0] = 1.0
    p_a.grad[15] = 0.25  # outside candidate mask!
    vis = torch.zeros(N, device=device, dtype=torch.bool)
    vis[0] = True
    opt_a.step(visibility=vis)
    assert len(opt_a.last_audit) == 1
    rep = opt_a.last_audit[0]
    assert rep.missed_rows == 1 and abs(rep.max_missed_abs_grad - 0.25) < 1e-6

    # 5. Sparse COO gradient with duplicate rows (multi-camera): MUST coalesce (sum) before squaring!
    p_coo = torch.nn.Parameter(torch.ones(N, 3, device=device))
    p_dense = torch.nn.Parameter(torch.ones(N, 3, device=device))
    opt_coo = SplatAdam([{"params": [p_coo], "lr": 1e-2, "role": "geometry"}])
    opt_den = SplatAdam([{"params": [p_dense], "lr": 1e-2, "role": "geometry"}])
    # Duplicate index 3 twice with grad 0.3 and 0.4 -> coalesced grad = 0.7 (0.7^2 = 0.49 != 0.3^2 + 0.4^2 = 0.25)
    idx_dup = torch.tensor([[3, 3, 7]], device=device, dtype=torch.long)
    vals_dup = torch.tensor([[0.3, 0.3, 0.3], [0.4, 0.4, 0.4], [-0.2, 0.1, 0.5]], device=device)
    g_coo = torch.sparse_coo_tensor(idx_dup, vals_dup, size=(N, 3), device=device)
    g_den = torch.zeros(N, 3, device=device)
    g_den[3] = torch.tensor([0.7, 0.7, 0.7], device=device)
    g_den[7] = torch.tensor([-0.2, 0.1, 0.5], device=device)
    p_coo.grad = g_coo
    p_dense.grad = g_den
    opt_coo.step()
    opt_den.step(visibility=torch.tensor([3, 7, 3], device=device))  # also tests duplicate int visibility!
    assert (p_coo.data - p_dense.data).abs().max().item() < 1e-6

    # 6. Shared clock safety: when f_rest has grad=None while xyz updates, f_rest's clock must NOT advance!
    ps_c = _make_59ch(N, device)
    opt_c = _make_opt(ps_c, mode="fp32")
    vis1 = torch.ones(N, device=device, dtype=torch.bool)
    for p in ps_c.values():
        p.grad = torch.ones_like(p) * 0.01
    opt_c.step(visibility=vis1)  # all at step 1
    assert (opt_c._clocks["default"] == 1).all()
    # Step 2: f_rest has grad=None!
    for k, p in ps_c.items():
        p.grad = None if k == "f_rest" else torch.ones_like(p) * 0.01
    opt_c.step(visibility=vis1)
    assert (opt_c._clocks["default"] == 2).all()
    assert id(ps_c["f_rest"]) in opt_c._detached_params
    assert (opt_c.state[ps_c["f_rest"]]["last_step"] == 1).all(), "f_rest clock falsely advanced when grad was None!"


def run_all() -> None:
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    for dev in devices:
        b = test_memory_budgets(dev)
        test_row_lifecycle_and_checkpoint(dev)
        test_audit_coo_safety_and_errors(dev)
        print(
            f"[Gate 2 PASS | {dev}] 59ch B/G: fp32={b['59ch']['fp32']['bytes_per_gaussian']:.0f}, "
            f"sr_bf16={b['59ch']['sr_bf16']['bytes_per_gaussian']:.0f}, "
            f"pooled={b['59ch']['pooled']['bytes_per_gaussian']:.0f} | "
            f"58ch_2dgs: {b['58ch_2dgs']} | lifecycle+ckpt+audit+COO+clock_isolation PASS"
        )


if __name__ == "__main__":
    run_all()
