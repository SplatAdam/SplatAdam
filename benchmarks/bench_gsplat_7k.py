"""Fresh 7,000-step real-scene benchmark for gsplat v1.5.3 using ONLY the installed `splatadam` wheel
and the patched `examples/simple_trainer.py` (with zero edits to the patch).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import runpy
import statistics
import subprocess
import sys
import time

GIB = float(1024 ** 3)
GB = float(1000 ** 3)


def _run_child(
    repo: str,
    result_dir: str,
    scene: str,
    max_steps: int,
    stats_out: str,
    mode: str,
    packed: bool,
) -> None:
    import torch

    if mode != "dense_native":
        os.environ["SPLATADAM_MODE"] = mode

    ex_dir = f"{repo}/examples"
    sys.path.insert(0, ex_dir)
    os.chdir(repo)

    step_ms = []
    step_counter = {"n": 0}
    measured_state = {"bytes": None, "n": None}
    start_record = max(1, max_steps - 1000)

    if mode == "dense_native":
        # gsplat creates 6 separate Adam optimizers (1 per Gaussian key); group 6 consecutive calls into 1 global step!
        orig_adam_step = torch.optim.Adam.step
        sub_call = {"k": 0, "e0": None, "opts": {}}

        def timed_adam_step(self, *args, **kwargs):
            # All 6 Gaussian optimizers have 1 param_group with a 'name' in standard gsplat keys
            gname = self.param_groups[0].get("name") if self.param_groups else None
            if gname in ("means", "scales", "quats", "opacities", "sh0", "shN"):
                sub_call["opts"][gname] = self
                if sub_call["k"] == 0:
                    step_counter["n"] += 1
                    if step_counter["n"] >= start_record:
                        e0 = torch.cuda.Event(enable_timing=True)
                        e0.record()
                        sub_call["e0"] = e0
                out = orig_adam_step(self, *args, **kwargs)
                sub_call["k"] += 1
                if sub_call["k"] == 6:
                    if sub_call["e0"] is not None:
                        e1 = torch.cuda.Event(enable_timing=True)
                        e1.record()
                        e1.synchronize()
                        step_ms.append(float(sub_call["e0"].elapsed_time(e1)))
                        sub_call["e0"] = None
                    if step_counter["n"] == max_steps:
                        seen_ptrs = set()
                        total_b = 0
                        for opt_obj in sub_call["opts"].values():
                            for st in opt_obj.state.values():
                                for k, v in st.items():
                                    if isinstance(v, torch.Tensor) and k != "step" and v.ndim > 0:
                                        ptr = (v.untyped_storage().data_ptr(), v.untyped_storage().nbytes())
                                        if ptr not in seen_ptrs:
                                            seen_ptrs.add(ptr)
                                            total_b += int(v.numel() * v.element_size())
                        measured_state["bytes"] = total_b
                        measured_state["n"] = int(sub_call["opts"]["means"].param_groups[0]["params"][0].shape[0])
                    sub_call["k"] = 0
                return out
            return orig_adam_step(self, *args, **kwargs)

        torch.optim.Adam.step = timed_adam_step
    else:
        from splatadam.adapters.gsplat_adapter import GsplatAdapterHandle

        orig_h_step = GsplatAdapterHandle.step

        def timed_h_step(self, *args, **kwargs):
            step_counter["n"] += 1
            if step_counter["n"] >= start_record:
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                out = orig_h_step(self, *args, **kwargs)
                e1.record()
                e1.synchronize()
                step_ms.append(float(e0.elapsed_time(e1)))
            else:
                out = orig_h_step(self, *args, **kwargs)
            if step_counter["n"] == max_steps:
                mem_info = self.optimizer.state_memory_bytes()
                measured_state["bytes"] = int(mem_info["total"])
                measured_state["n"] = int(self.splats["means"].shape[0])
            return out

        GsplatAdapterHandle.step = timed_h_step

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    argv = [
        f"{ex_dir}/simple_trainer.py",
        "default",
        "--data_dir", scene,
        "--data_factor", "1",
        "--result_dir", result_dir,
        "--disable_viewer",
        "--disable_video",
        "--max_steps", str(max_steps),
        "--eval_steps", str(max_steps),
        "--save_steps", str(max_steps),
    ]
    if packed:
        argv.append("--packed")
    sys.argv = argv
    runpy.run_path(f"{ex_dir}/simple_trainer.py", run_name="__main__")

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_alloc = int(torch.cuda.max_memory_allocated())
    peak_res = int(torch.cuda.max_memory_reserved())

    step_idx = max_steps - 1
    train_stats = json.loads((Path(result_dir) / "stats" / f"train_step{step_idx:04d}_rank0.json").read_text())
    val_stats = json.loads((Path(result_dir) / "stats" / f"val_step{step_idx:04d}.json").read_text())
    n_final = int(train_stats["num_GS"])

    # Exact deduplicated live optimizer state bytes measured at final step
    opt_state_bytes = int(measured_state["bytes"] or 0)
    n_state = int(measured_state["n"] or n_final)
    b_per_g = round(opt_state_bytes / max(n_state, 1), 2)

    out = {
        "label": f"{mode}_packed" if packed else mode,
        "mode": mode,
        "packed": packed,
        "max_steps": max_steps,
        "n_final": n_final,
        "train_loop_time_s": round(float(train_stats["ellipse_time"]), 2),
        "total_wall_time_s": round(wall_s, 2),
        "median_opt_step_ms_last1k": round(statistics.median(step_ms), 3) if step_ms else None,
        "mean_opt_step_ms_last1k": round(statistics.mean(step_ms), 3) if step_ms else None,
        "opt_state_bytes": opt_state_bytes,
        "opt_state_b_per_g": b_per_g,
        "opt_state_mib": round(opt_state_bytes / (1024 ** 2), 2),
        "train_peak_alloc_gib": round(float(train_stats["mem"]), 3),
        "peak_alloc_gib": round(peak_alloc / GIB, 3),
        "peak_alloc_gb": round(peak_alloc / GB, 3),
        "peak_reserved_gib": round(peak_res / GIB, 3),
        "peak_reserved_gb": round(peak_res / GB, 3),
        "test_psnr": round(float(val_stats["psnr"]), 4),
        "test_ssim": round(float(val_stats["ssim"]), 5),
        "test_lpips": round(float(val_stats["lpips"]), 5),
    }
    Path(stats_out).write_text(json.dumps(out, indent=2) + "\n")
    print(
        f"[GSPLAT 7K DONE | {out['label']:13s}] N={n_final:,} | train={out['train_loop_time_s']:5.1f}s | "
        f"opt_step={out['median_opt_step_ms_last1k']:5.2f}ms | "
        f"state={b_per_g:5.1f}B/G ({out['opt_state_mib']:6.1f}MiB) | "
        f"peak_alloc={out['train_peak_alloc_gib']:.2f}GiB | "
        f"PSNR={out['test_psnr']:.3f} SSIM={out['test_ssim']:.4f} LPIPS={out['test_lpips']:.4f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--repo", type=str, default="")
    parser.add_argument("--result-dir", type=str, default="")
    parser.add_argument("--scene", required=True)
    parser.add_argument("--native-repo", type=Path)
    parser.add_argument("--patched-repo", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-steps", type=int, default=7000)
    parser.add_argument("--stats-out", type=str, default="")
    parser.add_argument("--mode", type=str, default="fp32")
    parser.add_argument("--packed", action="store_true")
    args = parser.parse_args()

    if args.child:
        _run_child(args.repo, args.result_dir, args.scene, args.max_steps, args.stats_out, args.mode, args.packed)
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
    specs = [
        ("dense_native", native_repo, False),
        ("fp32", patched_repo, False),
        ("sr_bf16", patched_repo, False),
        ("pooled", patched_repo, False),
        ("fp32", patched_repo, True),
    ]
    rows = []
    for mode, repo, packed in specs:
        label = f"{mode}_packed" if packed else mode
        r_dir = out_root / label
        s_out = out_root / f"{label}_stats.json"
        cmd = [
            py, str(Path(__file__).resolve()),
            "--child",
            "--repo", repo,
            "--result-dir", str(r_dir),
            "--scene", args.scene,
            "--max-steps", str(args.max_steps),
            "--stats-out", str(s_out),
            "--mode", mode,
        ]
        if packed:
            cmd.append("--packed")
        subprocess.check_call(cmd)
        rows.append(json.loads(s_out.read_text()))

    report_path = out_root / "results.json"
    report_path.write_text(
        json.dumps(
            {
                "suite": "gsplat_v1.5.3",
                "scene": Path(args.scene).name,
                "max_steps": args.max_steps,
                "results": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {report_path}", flush=True)


if __name__ == "__main__":
    main()
