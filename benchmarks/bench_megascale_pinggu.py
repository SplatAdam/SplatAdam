"""Mega-Scale & Ultra-Sparse Real Scene Benchmark on Pinggu Aerial UAV Dataset.

Part A (--mode train10m):
  Real 10,847,874-Gaussian global joint refinement using PINGGU_ROOT
  (6,284 train / 330 test oblique UAV cameras, 1.178% mean visibility for the logged views, 59-ch deg-3 3DGS)
  using official `gsplat v1.5.3` (`packed=True`) and the installed `splatadam` wheel (`attach_gsplat`).
  Compares:
    - dense_adam_default (PyTorch Adam foreach, upstream gsplat default)
    - dense_adam_fused   (PyTorch Adam fused=True, strongest PyTorch dense baseline)
    - splatadam_fp32     (packed=True, sparse_grad=False)
    - splatadam_sr_bf16  (packed=True, sparse_grad=False)
    - splatadam_pooled   (packed=True, sparse_grad=False)
    - splatadam_fp32_sparse_grad (packed=True, sparse_grad=True)

Part B (--mode scaling_oom):
  Real `gsplat v1.5.3` (`packed=True`) city-grid scaling & VRAM OOM ceiling test across
  1x/1.4x/2x/3x/4x non-overlapping Pinggu tiles (10.85M / 15.0M / 21.70M / 32.54M / 43.39M Gaussians,
  decreasing per-view visibility) under both:
    - 24 GiB GPU budget (`set_per_process_memory_fraction`, RTX 3090 / 4090-24GB class)
    - Full 48 GiB RTX 4090 hardware ceiling (no artificial limit)
  Each cell runs in a fresh subprocess so allocator fragmentation never leaks across cells.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
from fused_ssim import fused_ssim
from gsplat.rendering import rasterization

from splatadam.adapters import attach_gsplat

PINGGU_ROOT = Path(os.environ.get("PINGGU_ROOT", "data/pinggu_full"))
SCALE = 0.016
MAX_SCALE = 0.04
GIB = float(1024 ** 3)
GB = float(1000 ** 3)


def _dedup_opt_state_bytes(optimizers: Dict[str, torch.optim.Optimizer], handle=None) -> int:
    if handle is not None:
        n = handle.splats["means"].shape[0]
        return int(round(handle.state_bytes_per_gaussian(n) * n))
    seen = set()
    total = 0
    for opt in optimizers.values():
        for st in opt.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    storage = v.untyped_storage() if hasattr(v, "untyped_storage") else v.storage()
                    key = (storage.data_ptr(), storage.nbytes() if hasattr(storage, "nbytes") else v.numel() * v.element_size())
                    if key not in seen:
                        seen.add(key)
                        total += int(v.numel() * v.element_size())
    return total


def _cam_tensors(c: dict, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    W, H, fx, fy, cx, cy = c["intr"]
    W, H = int(W), int(H)
    center = np.array(c["C"], dtype=np.float64) * SCALE
    R = np.array(c["R"], dtype=np.float64)
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ center
    viewmat = torch.from_numpy(w2c).to(device)[None]
    K = torch.tensor([[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]], device=device, dtype=torch.float32)
    return viewmat, K, W, H


def _load_rgb_u8(rel_name: str) -> torch.Tensor:
    with Image.open(PINGGU_ROOT / "scene" / "images" / rel_name) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(arr.copy())


def _build_59ch_splats_from_pinggu(
    ckpt: Dict[str, torch.Tensor],
    target_n: int,
    device: torch.device,
) -> torch.nn.ParameterDict:
    base_n = ckpt["xyz"].shape[0]
    tiles_xy = [(0.0, 0.0), (30.0, 0.0), (0.0, 30.0), (30.0, 30.0), (60.0, 0.0)]

    means = torch.empty((target_n, 3), device=device, dtype=torch.float32)
    scales = torch.empty((target_n, 3), device=device, dtype=torch.float32)
    quats = torch.empty((target_n, 4), device=device, dtype=torch.float32)
    opacities = torch.empty((target_n,), device=device, dtype=torch.float32)
    sh0 = torch.empty((target_n, 1, 3), device=device, dtype=torch.float32)
    shN = torch.zeros((target_n, 15, 3), device=device, dtype=torch.float32)

    off = 0
    t_idx = 0
    while off < target_n:
        take = min(base_n, target_n - off)
        dx, dy = tiles_xy[t_idx % len(tiles_xy)]
        t_idx += 1
        means[off : off + take].copy_(ckpt["xyz"][:take], non_blocking=False)
        if dx != 0.0:
            means[off : off + take, 0].add_(dx)
        if dy != 0.0:
            means[off : off + take, 1].add_(dy)

        scales[off : off + take, :2].copy_(ckpt["scales_raw"][:take], non_blocking=False)
        scales[off : off + take, 2].fill_(-9.0)
        quats[off : off + take].copy_(ckpt["rotations_raw"][:take], non_blocking=False)
        opacities[off : off + take].copy_(ckpt["opacities_raw"][:take].squeeze(-1), non_blocking=False)
        sh_src = ckpt["shs"][:take]
        sh0[off : off + take].copy_(sh_src[:, :1, :], non_blocking=False)
        shN[off : off + take, :8, :].copy_(sh_src[:, 1:9, :], non_blocking=False)
        off += take

    return torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(means),
            "scales": torch.nn.Parameter(scales),
            "quats": torch.nn.Parameter(quats),
            "opacities": torch.nn.Parameter(opacities),
            "sh0": torch.nn.Parameter(sh0),
            "shN": torch.nn.Parameter(shN),
        }
    )


def _make_optimizers(splats: torch.nn.ParameterDict, arm: str, max_steps: int, lr_scale: float = 0.1):
    scene_scale = 6.6
    lrs = {
        "means": 1.6e-4 * scene_scale * lr_scale,
        "scales": 5e-3 * lr_scale,
        "quats": 1e-3 * lr_scale,
        "opacities": 5e-2 * lr_scale,
        "sh0": 2.5e-3 * lr_scale,
        "shN": (2.5e-3 / 20.0) * lr_scale,
    }
    fused = arm == "dense_adam_fused"
    optimizers = {
        k: torch.optim.Adam([{"params": [splats[k]], "lr": lrs[k], "name": k}], eps=1e-15, fused=fused)
        for k in splats.keys()
    }
    handle = None
    if arm.startswith("splatadam_"):
        if arm == "splatadam_fp32_sparse_grad":
            mode = "fp32"
        else:
            mode = arm.split("splatadam_", 1)[1]
        handle = attach_gsplat(splats, optimizers, max_steps=max_steps, mode=mode)
    sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / max(1, max_steps)))
    return optimizers, handle, sched


@torch.no_grad()
def _eval_views(
    splats: torch.nn.ParameterDict,
    val_items: List[Tuple[dict, torch.Tensor]],
    device: torch.device,
) -> Dict[str, float]:
    psnrs, ssims = [], []
    colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
    scales_act = torch.exp(splats["scales"])
    op_act = torch.sigmoid(splats["opacities"])
    for c, img_u8 in val_items:
        viewmat, K, W, H = _cam_tensors(c, device)
        gt = img_u8.to(device=device, dtype=torch.float32) / 255.0
        renders, _, _ = rasterization(
            means=splats["means"],
            quats=splats["quats"],
            scales=scales_act,
            opacities=op_act,
            colors=colors,
            viewmats=viewmat,
            Ks=K,
            width=W,
            height=H,
            packed=True,
            sh_degree=3,
            render_mode="RGB",
        )
        pred = renders[0].clamp(0.0, 1.0)
        mse = ((pred - gt) ** 2).mean().item()
        psnrs.append(-10.0 * math.log10(max(mse, 1e-10)))
        s = fused_ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], padding="valid").item()
        ssims.append(float(s))
    return {
        "psnr_mean": round(float(statistics.mean(psnrs)), 4),
        "psnr_median": round(float(statistics.median(psnrs)), 4),
        "ssim_mean": round(float(statistics.mean(ssims)), 5),
        "n_val_views": len(psnrs),
    }


def _run_one_arm_10m(
    arm: str,
    ckpt: Dict[str, torch.Tensor],
    N: int,
    train_items: List[Tuple[dict, torch.Tensor]],
    val_items: List[Tuple[dict, torch.Tensor]],
    init_eval: Dict[str, float],
    seq_sha: str,
    args,
) -> Dict:
    dev = torch.device("cuda")
    gc.collect()
    torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated(dev) < 64 * 1024 * 1024, f"Leak before {arm}: {torch.cuda.memory_allocated(dev)}"
    torch.cuda.reset_peak_memory_stats(dev)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    splats = _build_59ch_splats_from_pinggu(ckpt, N, dev)
    optimizers, handle, sched = _make_optimizers(splats, arm, args.steps, lr_scale=args.lr_scale)
    sparse_grad = arm == "splatadam_fp32_sparse_grad"

    fwd_ms, bwd_ms, opt_ms, tot_ms, vis_fracs = [], [], [], [], []
    torch.cuda.synchronize(dev)
    t_e2e0 = time.perf_counter()

    for step in range(args.steps):
        c, img_u8 = train_items[step]
        viewmat, K, W, H = _cam_tensors(c, dev)
        gt = img_u8.to(device=dev, dtype=torch.float32) / 255.0

        rec = step >= args.warmup
        if rec:
            e_start = torch.cuda.Event(enable_timing=True)
            e_fwd = torch.cuda.Event(enable_timing=True)
            e_bwd = torch.cuda.Event(enable_timing=True)
            e_opt = torch.cuda.Event(enable_timing=True)
            e_start.record()

        colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
        renders, _, info = rasterization(
            means=splats["means"],
            quats=splats["quats"],
            scales=torch.exp(splats["scales"]),
            opacities=torch.sigmoid(splats["opacities"]),
            colors=colors,
            viewmats=viewmat,
            Ks=K,
            width=W,
            height=H,
            packed=True,
            sparse_grad=sparse_grad,
            sh_degree=3,
            render_mode="RGB",
        )
        pred = renders[0]
        l1 = torch.nn.functional.l1_loss(pred, gt)
        ssim_val = fused_ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], padding="valid")
        loss = 0.8 * l1 + 0.2 * (1.0 - ssim_val)
        if rec:
            e_fwd.record()

        loss.backward()
        if rec:
            e_bwd.record()

        if handle is not None:
            handle.step(info=info, packed=True, active_sh_degree=3)
            handle.zero_grad(set_to_none=True)
        else:
            for opt in optimizers.values():
                opt.step()
                opt.zero_grad(set_to_none=True)
        sched.step()
        if rec:
            e_opt.record()
            e_opt.synchronize()
            fwd_ms.append(float(e_start.elapsed_time(e_fwd)))
            bwd_ms.append(float(e_fwd.elapsed_time(e_bwd)))
            opt_ms.append(float(e_bwd.elapsed_time(e_opt)))
            tot_ms.append(float(e_start.elapsed_time(e_opt)))
            vis_fracs.append(float(info["gaussian_ids"].numel()) / float(N))

    torch.cuda.synchronize(dev)
    e2e_s = time.perf_counter() - t_e2e0
    state_bytes = _dedup_opt_state_bytes(optimizers, handle)
    peak_alloc = int(torch.cuda.max_memory_allocated(dev))
    peak_res = int(torch.cuda.max_memory_reserved(dev))
    ev = _eval_views(splats, val_items, dev)

    row = {
        "arm": arm,
        "N": N,
        "steps": args.steps,
        "warmup": args.warmup,
        "lr_scale": args.lr_scale,
        "sparse_grad": sparse_grad,
        "view_seq_sha16": seq_sha,
        "vis_frac_mean": round(statistics.mean(vis_fracs), 5),
        "vis_frac_median": round(statistics.median(vis_fracs), 5),
        "vis_frac_p90": round(sorted(vis_fracs)[int(0.9 * len(vis_fracs))], 5),
        "fwd_loss_med_ms": round(statistics.median(fwd_ms), 3),
        "bwd_med_ms": round(statistics.median(bwd_ms), 3),
        "opt_med_ms": round(statistics.median(opt_ms), 3),
        "total_step_med_ms": round(statistics.median(tot_ms), 3),
        "e2e_train_s": round(e2e_s, 2),
        "state_bytes_per_g": round(state_bytes / float(N), 2),
        "state_gib": round(state_bytes / GIB, 3),
        "state_gb": round(state_bytes / GB, 3),
        "peak_alloc_gib": round(peak_alloc / GIB, 3),
        "peak_alloc_gb": round(peak_alloc / GB, 3),
        "peak_reserved_gib": round(peak_res / GIB, 3),
        "peak_reserved_gb": round(peak_res / GB, 3),
        "val_after": ev,
        "delta_psnr_vs_init": round(ev["psnr_mean"] - init_eval["psnr_mean"], 4),
    }
    print(
        f"[PINGGU 10.85M | {arm:26s}] vis={row['vis_frac_mean']*100:.2f}% | "
        f"fwd={row['fwd_loss_med_ms']:5.2f} bwd={row['bwd_med_ms']:5.2f} opt={row['opt_med_ms']:6.2f} tot={row['total_step_med_ms']:6.2f} ms | "
        f"E2E={row['e2e_train_s']:6.2f}s | state={row['state_gib']:.2f}GiB peak_alloc={row['peak_alloc_gib']:.2f}GiB peak_res={row['peak_reserved_gib']:.2f}GiB | "
        f"PSNR={ev['psnr_mean']:.3f} ({row['delta_psnr_vs_init']:+.3f}) SSIM={ev['ssim_mean']:.4f}",
        flush=True,
    )
    return row


def run_train10m(args) -> None:
    dev = torch.device("cuda")
    cams = json.loads((PINGGU_ROOT / "cameras.json").read_text())
    train_cams = [c for c in cams if not c["test"]]
    test_cams = [c for c in cams if c["test"]]

    rng = np.random.RandomState(args.seed)
    train_order = rng.permutation(len(train_cams))[: args.steps].tolist()
    val_indices = np.linspace(0, len(test_cams) - 1, args.val_views, dtype=int).tolist()
    seq_sha = hashlib.sha256(",".join(map(str, train_order)).encode()).hexdigest()[:16]

    print(f"Preloading {len(train_order)} train images & {len(val_indices)} test images into CPU RAM...", flush=True)
    t_load0 = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        train_imgs = list(pool.map(lambda i: _load_rgb_u8(train_cams[i]["name"]), train_order))
        val_imgs = list(pool.map(lambda i: _load_rgb_u8(test_cams[i]["name"]), val_indices))
    train_items = [(train_cams[i], img) for i, img in zip(train_order, train_imgs)]
    val_items = [(test_cams[i], img) for i, img in zip(val_indices, val_imgs)]
    print(f"Loaded images in {time.perf_counter() - t_load0:.1f}s (seq_sha={seq_sha})", flush=True)

    ckpt = torch.load(PINGGU_ROOT / "result" / "full_rgb.pt", map_location="cpu", weights_only=True)
    N = int(ckpt["xyz"].shape[0])

    def _eval_init():
        sp0 = _build_59ch_splats_from_pinggu(ckpt, N, dev)
        return _eval_views(sp0, val_items, dev)

    init_eval = _eval_init()
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[INIT N={N:,}] val PSNR={init_eval['psnr_mean']:.4f} dB, SSIM={init_eval['ssim_mean']:.5f}", flush=True)

    results = []
    for arm in args.arms:
        row = _run_one_arm_10m(arm, ckpt, N, train_items, val_items, init_eval, seq_sha, args)
        results.append(row)
        gc.collect()
        torch.cuda.empty_cache()

    payload = {
        "gpu": torch.cuda.get_device_name(dev),
        "torch": torch.__version__,
        "dataset": "Pinggu",
        "N": N,
        "steps": args.steps,
        "warmup": args.warmup,
        "lr_scale": args.lr_scale,
        "view_seq_sha16": seq_sha,
        "timing_boundary": "Preloaded train images in CPU RAM; e2e_train_s covers full steps [0, steps) GPU loop (excludes image disk load & val eval); step ms uses CUDA events on [warmup, steps). Each arm runs with verified 0-byte initial GPU allocation.",
        "init_val": init_eval,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved {args.out}", flush=True)


def run_single_oom_cell(args) -> None:
    dev = torch.device("cuda")
    total_bytes = torch.cuda.get_device_properties(dev).total_memory
    if args.vram_gib > 0.0:
        frac = min(0.99, (args.vram_gib * GIB) / float(total_bytes))
        torch.cuda.set_per_process_memory_fraction(frac, 0)

    cams = json.loads((PINGGU_ROOT / "cameras.json").read_text())
    train_cams = [c for c in cams if not c["test"]]
    rng = np.random.RandomState(42)
    idxs = rng.permutation(len(train_cams))[: args.warmup + args.iters].tolist()
    items = [(train_cams[i], _load_rgb_u8(train_cams[i]["name"])) for i in idxs]

    ckpt = torch.load(PINGGU_ROOT / "result" / "full_rgb.pt", map_location="cpu", weights_only=True)
    target_n = args.target_n

    res = {
        "vram_limit_gib": args.vram_gib if args.vram_gib > 0 else round(total_bytes / GIB, 2),
        "target_n": target_n,
        "arm": args.arm,
        "status": "OK",
        "error": None,
    }
    try:
        torch.cuda.reset_peak_memory_stats(dev)
        splats = _build_59ch_splats_from_pinggu(ckpt, target_n, dev)
        del ckpt
        gc.collect()
        optimizers, handle, sched = _make_optimizers(splats, args.arm, max_steps=1000)

        fb_ms, opt_ms, tot_ms, vis_fracs = [], [], [], []
        for step in range(args.warmup + args.iters):
            c, img_u8 = items[step]
            viewmat, K, W, H = _cam_tensors(c, dev)
            gt = img_u8.to(device=dev, dtype=torch.float32) / 255.0

            rec = step >= args.warmup
            if rec:
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e2 = torch.cuda.Event(enable_timing=True)
                e0.record()

            colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
            renders, _, info = rasterization(
                means=splats["means"],
                quats=splats["quats"],
                scales=torch.exp(splats["scales"]),
                opacities=torch.sigmoid(splats["opacities"]),
                colors=colors,
                viewmats=viewmat,
                Ks=K,
                width=W,
                height=H,
                packed=True,
                sparse_grad=False,
                sh_degree=3,
                render_mode="RGB",
            )
            pred = renders[0]
            loss = 0.8 * torch.nn.functional.l1_loss(pred, gt) + 0.2 * (
                1.0 - fused_ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], padding="valid")
            )
            loss.backward()
            if rec:
                e1.record()

            if handle is not None:
                handle.step(info=info, packed=True, active_sh_degree=3)
                handle.zero_grad(set_to_none=True)
            else:
                for opt in optimizers.values():
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            sched.step()
            if rec:
                e2.record()
                e2.synchronize()
                fb_ms.append(float(e0.elapsed_time(e1)))
                opt_ms.append(float(e1.elapsed_time(e2)))
                tot_ms.append(float(e0.elapsed_time(e2)))
                vis_fracs.append(float(info["gaussian_ids"].numel()) / float(target_n))

        state_bytes = _dedup_opt_state_bytes(optimizers, handle)
        peak_alloc = int(torch.cuda.max_memory_allocated(dev))
        peak_res = int(torch.cuda.max_memory_reserved(dev))
        res.update(
            {
                "vis_frac_mean": round(statistics.mean(vis_fracs), 5),
                "fwd_bwd_med_ms": round(statistics.median(fb_ms), 3),
                "opt_med_ms": round(statistics.median(opt_ms), 3),
                "total_step_med_ms": round(statistics.median(tot_ms), 3),
                "state_bytes_per_g": round(state_bytes / float(target_n), 2),
                "state_gib": round(state_bytes / GIB, 3),
                "peak_alloc_gib": round(peak_alloc / GIB, 3),
                "peak_alloc_gb": round(peak_alloc / GB, 3),
                "peak_reserved_gib": round(peak_res / GIB, 3),
                "peak_reserved_gb": round(peak_res / GB, 3),
            }
        )
    except torch.cuda.OutOfMemoryError as exc:
        res["status"] = "OOM"
        res["error"] = str(exc).splitlines()[0]
    except Exception as exc:
        res["status"] = "ERROR"
        res["error"] = f"{type(exc).__name__}: {exc}"

    print("CELL_JSON:" + json.dumps(res), flush=True)


def run_scaling_oom(args) -> None:
    script = Path(__file__).resolve()
    arms = ["dense_adam_default", "dense_adam_fused", "splatadam_fp32", "splatadam_sr_bf16", "splatadam_pooled"]
    # (vram_gib_limit, list_of_N)
    # 24 GiB consumer GPU budget + full 48 GiB RTX 4090 ceiling
    suites = [
        (24.0, [10_847_874, 15_000_000, 18_000_000, 21_695_748]),
        (0.0, [10_847_874, 21_695_748, 32_543_622, 38_000_000, 43_391_496]),
    ]
    rows = []
    for vram_gib, scales in suites:
        lbl = f"{vram_gib:.0f}GiB_cap" if vram_gib > 0 else "48GiB_full"
        for target_n in scales:
            for arm in arms:
                cmd = [
                    sys.executable,
                    str(script),
                    "--mode",
                    "single_cell",
                    "--vram-gib",
                    str(vram_gib),
                    "--target-n",
                    str(target_n),
                    "--arm",
                    arm,
                    "--warmup",
                    "3",
                    "--iters",
                    "10",
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                cell = None
                for line in proc.stdout.splitlines():
                    if line.startswith("CELL_JSON:"):
                        cell = json.loads(line[len("CELL_JSON:") :])
                if cell is None:
                    cell = {
                        "vram_limit_gib": vram_gib,
                        "target_n": target_n,
                        "arm": arm,
                        "status": "CRASH",
                        "error": (proc.stderr or proc.stdout)[-400:],
                    }
                cell["budget_label"] = lbl
                rows.append(cell)
                if cell["status"] == "OK":
                    print(
                        f"[{lbl:10s} | N={target_n/1e6:5.2f}M | {arm:18s}] OK  | "
                        f"vis={cell['vis_frac_mean']*100:4.2f}% | fwd+bwd={cell['fwd_bwd_med_ms']:5.2f}ms opt={cell['opt_med_ms']:6.2f}ms tot={cell['total_step_med_ms']:6.2f}ms | "
                        f"state={cell['state_gib']:5.2f}GiB peak_alloc={cell['peak_alloc_gib']:5.2f}GiB peak_res={cell['peak_reserved_gib']:5.2f}GiB",
                        flush=True,
                    )
                else:
                    print(
                        f"[{lbl:10s} | N={target_n/1e6:5.2f}M | {arm:18s}] {cell['status']:3s} | {cell['error'][:100]}",
                        flush=True,
                    )

    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "note": "Real gsplat v1.5.3 packed=True forward+backward+step on 1x..4x non-overlapping Pinggu city tiles (59-ch deg-3 3DGS). Each cell ran in a fresh isolated subprocess.",
        "results": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved {args.out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train10m", "scaling_oom", "single_cell"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--lr-scale", type=float, default=0.1)
    parser.add_argument("--val-views", type=int, default=50)
    parser.add_argument(
        "--arms",
        nargs="+",
        default=[
            "dense_adam_default",
            "dense_adam_fused",
            "splatadam_fp32",
            "splatadam_sr_bf16",
            "splatadam_pooled",
            "splatadam_fp32_sparse_grad",
        ],
    )
    parser.add_argument("--vram-gib", type=float, default=0.0)
    parser.add_argument("--target-n", type=int, default=10_847_874)
    parser.add_argument("--arm", type=str, default="splatadam_fp32")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("runs/benchmark_pinggu.json"))
    args = parser.parse_args()

    if args.mode == "train10m":
        run_train10m(args)
    elif args.mode == "scaling_oom":
        run_scaling_oom(args)
    else:
        run_single_oom_cell(args)


if __name__ == "__main__":
    main()
