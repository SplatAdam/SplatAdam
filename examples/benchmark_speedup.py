"""Standalone GPU microbenchmark comparing PyTorch Dense Adam vs SplatAdam.

Measures pure optimizer step() latency and memory footprint on synthetic 3DGS (59ch)
or 2DGS (58ch) Gaussian tensors with zero external dependencies beyond PyTorch and
`splatadam`.

Usage:
    python examples/benchmark_speedup.py
    python examples/benchmark_speedup.py --scales 1000000 5000000 --active-fracs 0.20 0.05
    python examples/benchmark_speedup.py --channels 2dgs --json-out result.json
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
from typing import Dict, List, Optional

import torch

from splatadam import SplatAdam
from splatadam.rounding import check_bf16_support

MIB = float(1024 ** 2)
GIB = float(1024 ** 3)


def _make_gaussians(N: int, channels: str, device: torch.device, seed: int = 42) -> Dict[str, torch.nn.Parameter]:
    gen = torch.Generator(device=device).manual_seed(seed)
    scale_dim = 2 if channels == "2dgs" else 3
    return {
        "xyz": torch.nn.Parameter(torch.randn(N, 3, device=device, generator=gen)),
        "scaling": torch.nn.Parameter(torch.randn(N, scale_dim, device=device, generator=gen)),
        "rotation": torch.nn.Parameter(torch.randn(N, 4, device=device, generator=gen)),
        "opacity": torch.nn.Parameter(torch.full((N, 1), -2.0, device=device)),
        "f_dc": torch.nn.Parameter(torch.randn(N, 1, 3, device=device, generator=gen)),
        "f_rest": torch.nn.Parameter(torch.randn(N, 15, 3, device=device, generator=gen)),
    }


def _dedup_state_bytes(opt) -> int:
    seen = set()
    total = 0

    def _add(t) -> None:
        nonlocal total
        if isinstance(t, torch.Tensor):
            st = t.untyped_storage() if hasattr(t, "untyped_storage") else t.storage()
            nbytes = st.nbytes() if hasattr(st, "nbytes") else t.numel() * t.element_size()
            key = (st.data_ptr(), nbytes)
            if key not in seen:
                seen.add(key)
                total += int(t.numel() * t.element_size())

    for st in opt.state.values():
        for v in st.values():
            _add(v)
    for attr in ("_clocks", "_pooled_v"):
        d = getattr(opt, attr, None)
        if isinstance(d, dict):
            for v in d.values():
                _add(v)
    return total


def _supports_bf16(device: torch.device) -> bool:
    try:
        check_bf16_support(device)
        return True
    except Exception:
        return False


def _supports_fused_adam(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    try:
        p = torch.nn.Parameter(torch.zeros(4, device=device))
        opt = torch.optim.Adam([p], lr=1e-3, fused=True)
        p.grad = torch.ones_like(p)
        opt.step()
        return True
    except Exception:
        return False


def _bench_one(
    label: str,
    N: int,
    channels: str,
    active_frac: float,
    warmup: int,
    iters: int,
    device: torch.device,
) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    ps = _make_gaussians(N, channels=channels, device=device, seed=42)
    M = max(1, int(round(N * active_frac)))

    masks: List[torch.Tensor] = []
    for k in range(warmup + iters):
        m = torch.zeros(N, device=device, dtype=torch.bool)
        start = (k * M) % N
        end = start + M
        if end <= N:
            m[start:end] = True
        else:
            m[start:] = True
            m[: end - N] = True
        masks.append(m)

    # Pre-allocated full-N grad buffers (matches standard 3DGS/2DGS backward layout)
    for p in ps.values():
        p.grad = torch.zeros_like(p)
        p.grad[:M].normal_(0.0, 0.01)

    if label == "dense_adam_foreach":
        opt = torch.optim.Adam(
            [
                {"params": [ps["xyz"]], "lr": 1.6e-4},
                {"params": [ps["scaling"]], "lr": 5e-3},
                {"params": [ps["rotation"]], "lr": 1e-3},
                {"params": [ps["opacity"]], "lr": 5e-2},
                {"params": [ps["f_dc"]], "lr": 2.5e-3},
                {"params": [ps["f_rest"]], "lr": 1.25e-4},
            ],
            betas=(0.9, 0.999),
            eps=1e-15,
        )
        call_step = lambda m: opt.step()
    elif label == "dense_adam_fused":
        opt = torch.optim.Adam(
            [
                {"params": [ps["xyz"]], "lr": 1.6e-4},
                {"params": [ps["scaling"]], "lr": 5e-3},
                {"params": [ps["rotation"]], "lr": 1e-3},
                {"params": [ps["opacity"]], "lr": 5e-2},
                {"params": [ps["f_dc"]], "lr": 2.5e-3},
                {"params": [ps["f_rest"]], "lr": 1.25e-4},
            ],
            betas=(0.9, 0.999),
            eps=1e-15,
            fused=True,
        )
        call_step = lambda m: opt.step()
    elif label.startswith("splatadam_"):
        mode = label.split("splatadam_", 1)[1]
        opt = SplatAdam(
            [
                {"params": [ps["xyz"]], "lr": 1.6e-4, "name": "xyz"},
                {"params": [ps["scaling"]], "lr": 5e-3, "name": "scaling"},
                {"params": [ps["rotation"]], "lr": 1e-3, "name": "rotation"},
                {"params": [ps["opacity"]], "lr": 5e-2, "name": "opacity"},
                {"params": [ps["f_dc"]], "lr": 2.5e-3, "name": "f_dc"},
                {"params": [ps["f_rest"]], "lr": 1.25e-4, "name": "f_rest"},
            ],
            betas=(0.9, 0.999),
            eps=1e-15,
            mode=mode,
        )
        call_step = lambda m: opt.step(visibility=m, skip_zero_grad=False)
    else:
        raise ValueError(f"Unknown label: {label}")

    for i in range(warmup):
        call_step(masks[i])
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    times_ms: List[float] = []
    for i in range(warmup, warmup + iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        call_step(masks[i])
        e1.record()
        e1.synchronize()
        times_ms.append(float(e0.elapsed_time(e1)))

    state_bytes = _dedup_state_bytes(opt)
    peak_alloc = int(torch.cuda.max_memory_allocated(device))
    peak_res = int(torch.cuda.max_memory_reserved(device))

    del opt, ps, masks
    gc.collect()
    torch.cuda.empty_cache()

    times_sorted = sorted(times_ms)
    return {
        "label": label,
        "N": N,
        "channels": channels,
        "active_frac": active_frac,
        "median_step_ms": statistics.median(times_ms),
        "p90_step_ms": times_sorted[min(len(times_sorted) - 1, int(0.9 * len(times_sorted)))],
        "state_bytes": state_bytes,
        "state_bytes_per_gaussian": state_bytes / float(N),
        "state_mib": state_bytes / MIB,
        "peak_alloc_gib": peak_alloc / GIB,
        "peak_reserved_gib": peak_res / GIB,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Dense Adam vs SplatAdam GPU speedup benchmark")
    parser.add_argument("--scales", type=int, nargs="+", default=[1_000_000, 3_000_000], help="Gaussian counts N")
    parser.add_argument(
        "--active-fracs",
        type=float,
        nargs="+",
        default=[0.20, 0.05],
        help="Active visible fraction per step (e.g. 0.20 0.05)",
    )
    parser.add_argument("--channels", choices=("3dgs", "2dgs"), default="3dgs", help="3dgs (59ch) or 2dgs (58ch)")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON benchmark report")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU is required for benchmark_speedup.py.", file=sys.stderr)
        sys.exit(1)

    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(dev)
    has_fused = _supports_fused_adam(dev)
    has_bf16 = _supports_bf16(dev)

    labels = ["dense_adam_foreach"]
    if has_fused:
        labels.append("dense_adam_fused")
    labels.append("splatadam_fp32")
    if has_bf16:
        labels.append("splatadam_sr_bf16")
    labels.append("splatadam_pooled")

    print(
        f"GPU: {gpu_name} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | "
        f"channels: {args.channels} | fused_adam={has_fused} | bf16={has_bf16}"
    )
    print("-" * 124)
    header = (
        f"{'Workload':<20} | {'Optimizer':<18} | {'Med (ms)':>8} | {'P90 (ms)':>8} | "
        f"{'vs Foreach':>10} | {'vs Fused':>9} | {'State (B/G)':>11} | {'State (MiB)':>11} | {'Peak (GiB)':>10}"
    )
    print(header)
    print("-" * 124)

    all_rows: List[dict] = []
    for N in args.scales:
        for af in args.active_fracs:
            dense_med: Optional[float] = None
            fused_med: Optional[float] = None
            workload = f"N={N/1e6:.1f}M act={af*100:4.1f}%"
            for lb in labels:
                r = _bench_one(lb, N, args.channels, af, args.warmup, args.iters, dev)
                if lb == "dense_adam_foreach":
                    dense_med = r["median_step_ms"]
                elif lb == "dense_adam_fused":
                    fused_med = r["median_step_ms"]
                sp_foreach = (dense_med / r["median_step_ms"]) if (dense_med and r["median_step_ms"] > 0) else 1.0
                sp_fused = (fused_med / r["median_step_ms"]) if (fused_med and r["median_step_ms"] > 0) else None
                r["speedup_vs_foreach"] = sp_foreach
                r["speedup_vs_fused"] = sp_fused
                all_rows.append(r)
                fused_str = f"{sp_fused:8.2f}x" if sp_fused is not None else f"{'—':>9}"
                print(
                    f"{workload:<20} | {lb:<18} | {r['median_step_ms']:8.2f} | {r['p90_step_ms']:8.2f} | "
                    f"{sp_foreach:9.2f}x | {fused_str} | {r['state_bytes_per_gaussian']:11.1f} | "
                    f"{r['state_mib']:11.1f} | {r['peak_alloc_gib']:10.2f}"
                )
            print("-" * 124)

    print(
        "Note: Measures pure optimizer step() latency (excludes rasterizer forward/backward).\n"
        "End-to-end training speedup depends on optimizer time share, which grows with N and lower visibility ratio."
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "gpu": gpu_name,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "channels": args.channels,
            "warmup": args.warmup,
            "iters": args.iters,
            "results": all_rows,
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
