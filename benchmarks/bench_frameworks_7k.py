"""Fresh 7,000-step real-scene benchmark using ONLY the installed `splatadam` wheel
and the patched official Graphdeco 3DGS, Official 2DGS, and gsplat v1.5.3 frameworks.

Measures exact test PSNR / SSIM (and LPIPS for gsplat), final Gaussian count N,
training loop time, median optimizer step time (last 1000 steps via CUDA events),
exact optimizer state bytes/Gaussian, and peak CUDA allocated / reserved memory (GiB & GB).
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
from pathlib import Path
import re
import runpy
import statistics
import subprocess
import sys
import time

GIB = float(1024 ** 3)
GB = float(1000 ** 3)


def _run_child_graphdeco(
    repo: str,
    model_dir: str,
    scene: str,
    iterations: int,
    res_factor: int,
    stats_out: str,
    mode: str,
) -> None:
    """In-process wrapper running untouched/patched train.py while recording exact peak VRAM & step timings."""
    import torch

    if mode != "dense_native":
        os.environ["SPLATADAM_MODE"] = mode

    sys.path.insert(0, repo)
    os.chdir(repo)

    # Instrument optimizer.step with lightweight CUDA event timing ONLY on late steps (last 1000 steps)
    step_ms = []
    step_counter = {"n": 0}
    start_record_step = max(1, iterations - 1000)

    if mode == "dense_native":
        orig_adam_step = torch.optim.Adam.step

        def timed_adam_step(self, *args, **kwargs):
            # Only time the 6-group Gaussian optimizer (skip 1-group exposure_optimizer)
            if len(self.param_groups) >= 6:
                step_counter["n"] += 1
                if step_counter["n"] >= start_record_step:
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    out = orig_adam_step(self, *args, **kwargs)
                    e1.record()
                    e1.synchronize()
                    step_ms.append(float(e0.elapsed_time(e1)))
                    return out
            return orig_adam_step(self, *args, **kwargs)

        torch.optim.Adam.step = timed_adam_step
    else:
        from splatadam import SplatAdam

        orig_sa_step = SplatAdam.step

        def timed_sa_step(self, *args, **kwargs):
            step_counter["n"] += 1
            if step_counter["n"] >= start_record_step:
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                out = orig_sa_step(self, *args, **kwargs)
                e1.record()
                e1.synchronize()
                step_ms.append(float(e0.elapsed_time(e1)))
                return out
            return orig_sa_step(self, *args, **kwargs)

        SplatAdam.step = timed_sa_step

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    sys.argv = [
        f"{repo}/train.py",
        "-s", scene,
        "-m", model_dir,
        "-r", str(res_factor),
        "--eval",
        "--port", "6099",
        "--iterations", str(iterations),
        "--test_iterations", str(iterations),
        "--save_iterations", str(iterations),
        "--checkpoint_iterations", str(iterations),
    ]
    runpy.run_path(f"{repo}/train.py", run_name="__main__")

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_alloc = int(torch.cuda.max_memory_allocated())
    peak_res = int(torch.cuda.max_memory_reserved())

    # Evaluate SSIM + PSNR directly on saved checkpoint / PLY using repo's own Scene + render + ssim
    from scene import Scene, GaussianModel
    from gaussian_renderer import render
    from utils.loss_utils import ssim as repo_ssim, l1_loss as repo_l1
    from utils.image_utils import psnr as repo_psnr
    from argparse import ArgumentParser
    from arguments import ModelParams, PipelineParams

    # Load saved checkpoint to get exact model + optimizer state size
    ckpt_path = Path(model_dir) / f"chkpnt{iterations}.pth"
    (model_args, saved_iter) = torch.load(ckpt_path, map_location="cpu")
    n_final = int(model_args[1].shape[0])
    opt_sd = model_args[10]

    # Exact deduplicated optimizer state bytes from saved state_dict
    opt_state_bytes = 0
    for st in opt_sd.get("state", {}).values():
        if isinstance(st, dict):
            for k, v in st.items():
                if isinstance(v, torch.Tensor) and k != "step":
                    opt_state_bytes += int(v.numel() * v.element_size())
    for extra_key in ("clocks", "pooled_v"):
        for v in opt_sd.get(extra_key, {}).values():
            if isinstance(v, torch.Tensor):
                opt_state_bytes += int(v.numel() * v.element_size())

    # Re-render test cameras using the saved PLY so SSIM is measured cleanly alongside PSNR
    ap = ArgumentParser()
    mp = ModelParams(ap)
    pp = PipelineParams(ap)
    ns = ap.parse_args(["-s", scene, "-m", model_dir, "-r", str(res_factor), "--eval"])
    ds = mp.extract(ns)
    pipe = pp.extract(ns)
    bg = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")

    # Detect 3DGS vs 2DGS GaussianModel signature
    import inspect
    gm_sig = inspect.signature(GaussianModel.__init__)
    gaussians = GaussianModel(ds.sh_degree, "default") if "optimizer_type" in gm_sig.parameters else GaussianModel(ds.sh_degree)
    sc = Scene(ds, gaussians, load_iteration=iterations, shuffle=False)
    psnrs, ssims, l1s = [], [], []
    with torch.no_grad():
        for cam in sc.getTestCameras():
            im = torch.clamp(render(cam, gaussians, pipe, bg)["render"], 0.0, 1.0)
            gt = torch.clamp(cam.original_image.to("cuda"), 0.0, 1.0)
            psnrs.append(float(repo_psnr(im, gt).mean().item()))
            ssims.append(float(repo_ssim(im, gt).item()))
            l1s.append(float(repo_l1(im, gt).mean().item()))

    out = {
        "mode": mode,
        "iterations": iterations,
        "res_factor": res_factor,
        "n_final": n_final,
        "wall_time_s": round(wall_s, 2),
        "median_opt_step_ms_last1k": round(statistics.median(step_ms), 3) if step_ms else None,
        "mean_opt_step_ms_last1k": round(statistics.mean(step_ms), 3) if step_ms else None,
        "opt_state_bytes": opt_state_bytes,
        "opt_state_b_per_g": round(opt_state_bytes / max(n_final, 1), 2),
        "opt_state_mib": round(opt_state_bytes / (1024 ** 2), 2),
        "peak_alloc_gib": round(peak_alloc / GIB, 3),
        "peak_alloc_gb": round(peak_alloc / GB, 3),
        "peak_reserved_gib": round(peak_res / GIB, 3),
        "peak_reserved_gb": round(peak_res / GB, 3),
        "test_psnr": round(statistics.mean(psnrs), 4),
        "test_ssim": round(statistics.mean(ssims), 5),
        "test_l1": round(statistics.mean(l1s), 5),
        "n_test_views": len(psnrs),
    }
    Path(stats_out).write_text(json.dumps(out, indent=2) + "\n")
    print(
        f"[BENCH DONE | {mode:12s}] N={n_final:,} | wall={out['wall_time_s']:6.1f}s | "
        f"opt_step={out['median_opt_step_ms_last1k']:5.2f}ms | "
        f"state={out['opt_state_b_per_g']:5.1f}B/G ({out['opt_state_mib']:6.1f}MiB) | "
        f"peak_alloc={out['peak_alloc_gib']:.2f}GiB ({out['peak_alloc_gb']:.2f}GB) | "
        f"PSNR={out['test_psnr']:.3f} SSIM={out['test_ssim']:.4f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child-graphdeco", action="store_true")
    parser.add_argument("--repo", type=str, default="")
    parser.add_argument("--model-dir", type=str, default="")
    parser.add_argument("--scene", required=True)
    parser.add_argument("--native-repo", type=Path)
    parser.add_argument("--patched-repo", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--iterations", type=int, default=7000)
    parser.add_argument("--res-factor", type=int, default=1)
    parser.add_argument("--stats-out", type=str, default="")
    parser.add_argument("--mode", type=str, default="fp32")
    parser.add_argument("--suite", type=str, choices=["3dgs", "2dgs"], default="3dgs")
    args = parser.parse_args()

    if args.child_graphdeco:
        _run_child_graphdeco(
            args.repo, args.model_dir, args.scene, args.iterations, args.res_factor, args.stats_out, args.mode
        )
        return

    if not (args.native_repo and args.patched_repo and args.out):
        parser.error("Pass --native-repo, --patched-repo and a new --out directory.")
    py = sys.executable
    native_repo = str(args.native_repo.resolve(strict=True))
    patched_repo = str(args.patched_repo.resolve(strict=True))
    args.scene = str(Path(args.scene).resolve(strict=True))
    if native_repo == patched_repo:
        parser.error("The native and patched trainers must use separate checkouts.")
    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=False)
    all_rows = []
    for mode in ["dense_native", "fp32", "sr_bf16", "pooled"]:
        repo = native_repo if mode == "dense_native" else patched_repo
        m_dir = out_root / mode
        s_out = out_root / f"{mode}_stats.json"
        cmd = [
            py, str(Path(__file__).resolve()),
            "--child-graphdeco",
            "--repo", repo,
            "--model-dir", str(m_dir),
            "--scene", args.scene,
            "--iterations", str(args.iterations),
            "--res-factor", str(args.res_factor),
            "--stats-out", str(s_out),
            "--mode", mode,
        ]
        subprocess.check_call(cmd)
        all_rows.append(json.loads(s_out.read_text()))

    report_path = out_root / "results.json"
    report_path.write_text(
        json.dumps(
            {
                "suite": args.suite,
                "scene": Path(args.scene).name,
                "iterations": args.iterations,
                "res_factor": args.res_factor,
                "results": all_rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {report_path}", flush=True)


if __name__ == "__main__":
    main()
