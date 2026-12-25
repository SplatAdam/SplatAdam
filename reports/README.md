# Benchmark evidence

The optimizer, adapters, tests and CPU demo are in this repository. The records below distinguish results from the research training pipelines from runs of the standalone package. Data, checkpoints and specialized rasterizers are external.

## Single-GPU capacity and peak memory

[SMBU capacity measurements](smbu_capacity.csv) transcribe three experiments. The main setup used PyTorch 2.0.1, CUDA 11.8 and a modified RTX 4090 with 48 GB of memory. All scenes were trained without spatial partitioning. The two capped tests used a PyTorch allocator fraction of 24.0/47.99. Peak refers to allocated tensors. Other process allocations may require additional headroom.

- **3DGS under a 24 GiB cap.** At 2736 × 1824 with a unified SH tensor, 10k steps and LiDAR initialization, the largest completed models tested were 18M (chunked Adam), 21M (FP32) and 24M (SR-BF16). The difference of 6M is 33.3% relative to 18M. Standard dense Adam and HiGS-Lazy ran out of memory in the tested 20–24M range.
- **2DGS under the same cap.** Starting from 199k SfM points without LiDAR, the 18k-step stress test used 59 channels and a densification threshold of 0.00008. With a 25M target, dense Adam exhausted memory at 21.85M while SR-BF16 completed at 24.35M. A separate 30M target also exhausted memory with SR-BF16. An OOM count records the point of failure, never a completed run.
- **Fixed count without the cap.** At 28.33M LiDAR points, 5 MP and 10k steps, peak allocation fell from 36.93 to 29.44 GiB (20.3%) and wall time fell from 2,720.3 to 1,860.3 seconds (31.6%) with SR-BF16 relative to foreach Adam. PSNR changed from 22.697 to 22.686 dB. This comparison holds capacity fixed.

## SMBU

[15M surfels, 2DGS](smbu_15m.csv) · 15,000 steps from 199k SfM points, 736 training views and 93 test views. No LiDAR. This research pipeline supplied compact gradients. The minimal 2DGS adapter does not convert a stock rasterizer to compact output.

- Chunked Adam vs. FP32 took 2,004.3 vs. 606.9 seconds end to end (3.30×). SelectiveAdam took 747.9 seconds (1.23× relative to FP32).
- Test PSNR rose from 22.179 to 22.312 dB relative to chunked Adam. Peak allocated memory fell from 15.75 to 12.92 GiB.

[The crop viewer](https://splatadam.github.io/SplatAdam/#compare) uses **separate** capacity experiments under a 24 GiB PyTorch allocation cap on the modified 48 GB GPU. This cap does not describe the total process footprint on a stock 24 GB card.

| SMBU crop | Dense Adam | SR-BF16 | Interpretation |
| --- | --- | --- | --- |
| Toll plaza · 3DGS · view 80 | 18M, 18.88 dB | 24M, 19.23 dB | 5 MP, 10k steps, +0.048 dB over 104 full test images |
| Bleachers · 2DGS · view 25 | 20M, 22.97 dB | 24.35M, 26.20 dB | SfM, 18k steps, lowered densification threshold, oblique-view artifacts in both runs |

These 4× close-ups were selected using Sobel gradients. Capacity and optimizer both vary. The crop metrics cannot isolate a quality gain from the optimizer alone.

## Pinggu

[Recorded measurements](megascale_pinggu_10m.json) · [benchmark code](../benchmarks/bench_megascale_pinggu.py). This is a 1,000-step fine-tune of a fixed 10,847,874-Gaussian checkpoint. Mean visibility is 1.178%. The main comparison uses gsplat 1.5.3, PyTorch 2.4.1+cu121, packed rasterization and dense gradients. The separate sparse-gradient arm changes that last setting.

| Boundary | Fused Adam | SplatAdam pooled | Change |
| --- | ---: | ---: | ---: |
| Median optimizer step, CUDA events after 100 warm-up steps | 26.564 ms | 2.211 ms | 12.0× |
| Training loop including all 1,000 steps, excluding disk load and evaluation | 48.60 s | 24.46 s | 1.99× |
| State per primitive | 472 B | 96 B | −79.7% |
| Peak allocated tensors | 13.493 GiB | 9.693 GiB | −28.2% |
| Mean PSNR over 50 validation views | 22.3247 dB | 22.3251 dB | +0.0004 dB |

The JSON omits machine paths. Running the script requires compatible Pinggu inputs under `PINGGU_ROOT` including `cameras.json`, `scene/images/` and `result/full_rgb.pt`, plus the renderer, fused SSIM, NumPy and Pillow. These files are not bundled.

## Standalone package

The [3DGS](fresh_7k_3dgs.json), [2DGS](fresh_7k_2dgs.json) and [gsplat](fresh_7k_gsplat.json) logs use the full-resolution Tanks and Temples **truck** scene, 7k iterations each, one run per setting. They came from an early 0.1.0 build before tiling, cache and resume changes. In gsplat compare `packed=False` arms to isolate the optimizer change. The extra packed FP32 run changes both optimizer and rasterization.

To run a new comparison, install the respective framework dependencies and prepare two checkouts of the [same upstream revision](../patches/README.md). Apply the matching minimal patch to only the second checkout. Each output path must be new.

```bash
# Use --suite 2dgs with the corresponding 2DGS checkouts for the other trainer.
python benchmarks/bench_frameworks_7k.py --suite 3dgs --scene "$TRUCK" \
  --native-repo "$NATIVE_3DGS" --patched-repo "$PATCHED_3DGS" --out runs/truck_3dgs
python benchmarks/bench_gsplat_7k.py --scene "$TRUCK" \
  --native-repo "$NATIVE_GSPLAT" --patched-repo "$PATCHED_GSPLAT" --out runs/truck_gsplat
```

For an independent GPU check without scene data, use [the synthetic step benchmark](../examples/benchmark_speedup.py). The [frozen traces](reference_traces/) are CPU regression fixtures for the optimizer equations. They contain no scene imagery or trained scene weights.

## Public 3DGS

[Per-scene results](public_3dgs_30k.csv) for seven Mip-NeRF 360, two Tanks and Temples and two Deep Blending scenes. Each uses 30,000 steps and one seed. Within each comparison, initialization, view order, learning rates and densification settings were matched. The main experiments used PyTorch 2.0.1, CUDA 11.8 and a modified 48 GB RTX 4090.

| Mean over 11 scenes | End-to-end (s) | Late optimizer step (ms) | Peak allocated (GiB) | PSNR (dB) | SSIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense Adam | 1,024 | 12.81 | 3.49 | 28.135 | .8727 |
| SelectiveAdam | 846 | 6.19 | 3.49 | 28.038 | .8709 |
| HiGS-Lazy FP32 | 928 | 8.73 | 3.57 | 28.080 | .8724 |
| SplatAdam FP32 | 844 | 5.20 | 3.04 | 28.180 | .8737 |
| SplatAdam SR-BF16 | 846 | 5.34 | 2.81 | 28.126 | .8734 |

Scene averages are equally weighted. The CSV transcribes rounded per-scene measurements from the study, so recomputing the mean can change the last displayed digit. The reported mean time reduction is 1 − 844/1,024 ≈ 17.6%. FP32 took 175 seconds longer on playroom and 125 seconds longer on counter. The mean paired PSNR difference was small (+0.045 dB, p = 0.067). Timing for HiGS-Lazy uses a PyTorch implementation of its update rule and excludes specialized CUDA kernels.
