[![SplatAdam — Zero-drift sparse optimization for large-scale Gaussian splatting](docs/assets/banner.png)](https://splatadam.github.io/SplatAdam/)

<p align="center">
  <a href="https://splatadam.github.io/SplatAdam/"><b>Project page</b></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2612.37051"><b>arXiv:2612.37051</b></a> &nbsp;·&nbsp;
  <a href="https://splatadam.github.io/SplatAdam/#video">Video</a> &nbsp;·&nbsp;
  <a href="https://splatadam.github.io/SplatAdam/#method">Interactive demo</a> &nbsp;·&nbsp;
  <a href="reports/README.md">Results</a> &nbsp;·&nbsp;
  <a href="docs/integration.md">Integration guide</a> &nbsp;·&nbsp;
  <a href="LICENSE">MIT License</a> &nbsp;·&nbsp;
  <a href="README_zh.md">中文</a>
</p>

## Equilibrium coordinates for Gaussian splatting

**We compute where Adam would take a Gaussian if all future gradients vanished.** SplatAdam uses that endpoint as the geometric coordinate seen by the renderer. We prove that this coordinate remains fixed throughout a zero-gradient interval.

Freezing a parameter after its last observation keeps its old position. Adam's momentum would still move it. With a known learning-rate schedule, we can sum that entire remaining motion analytically. For the idealized geometry update with $\epsilon=0$ in exact arithmetic,

$$
z_t=x_t-F_t\frac{m_t}{\sqrt{v_t}},\qquad
g_t=0\quad\Longrightarrow\quad z_t=z_{t-1}.
$$

The renderer needs geometry to decide which Gaussians are visible. With equilibrium coordinates it can read the stored position **before the active set is known**. The next observation revises the endpoint.

[Read the proof](docs/proof.md) · [Try the 20-step experiment](https://splatadam.github.io/SplatAdam/#method) · [Inspect the CPU code](examples/zero_drift.py)

## Aerial reconstruction on SMBU

Compare Dense Adam and SplatAdam across six held-out aerial views in 2DGS and 3DGS. The two crops follow the same region. PSNR is measured on each full image.

<p align="center">
  <a href="https://splatadam.github.io/SplatAdam/#video">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/SplatAdam-aerial-en.jpg">
      <img src="docs/assets/SplatAdam-aerial-en.webp" width="800" alt="Watch the SMBU aerial comparison with full-image PSNR, optimizer step time, training time and peak GPU memory">
    </picture>
  </a>
  <br>
  <a href="https://splatadam.github.io/SplatAdam/#video"><b>▶ Watch the video (25 s)</b></a> &nbsp;·&nbsp;
  <a href="https://splatadam.github.io/SplatAdam/assets/SplatAdam-aerial-en.mp4">MP4 (7.2 MB)</a>
</p>

## 24 million Gaussians under a 24 GiB allocation cap

One GPU, one scene, no spatial partitioning. On SMBU at 2736 × 1824, SplatAdam SR-BF16 completed **6 million more Gaussians (+33%)** than chunked dense Adam in the largest successful runs tested.

| 3DGS · 10,000 steps | Completed Gaussians | Peak allocated | Training time |
| --- | ---: | ---: | ---: |
| Dense Adam (chunked) | 18M | 20.46 GiB | 1,848.7 s |
| SplatAdam FP32 | 21M | 20.10 GiB | 1,831.1 s |
| **SplatAdam SR-BF16** | **24M** | **20.74 GiB** | **1,767.6 s** |

In a separate 2DGS stress test, SR-BF16 finished with **24.35M surfels** at **19.75 GiB** peak allocation. With the same 25M target, dense Adam ran out of memory at 21.85M.

These experiments capped the PyTorch allocator on a modified 48 GB RTX 4090. A stock 24 GB card's full-process footprint remains unverified. [Capacity records and OOM cases](reports/smbu_capacity.csv) · [Compare the bleachers](https://splatadam.github.io/SplatAdam/#compare)

## How much memory and time does it save?

| Experiment | Comparison | Result |
| --- | --- | --- |
| [Same 28.33M Gaussians](reports/smbu_capacity.csv) · 5 MP · uncapped | Dense Adam (foreach) → SR-BF16 | **7.49 GiB less peak allocation**, 36.93 → 29.44 GiB. Training time fell 31.6%. PSNR changed by −0.011 dB. |
| [SMBU](reports/smbu_15m.csv) · 15M surfels · compact gradients | Chunked Adam → FP32 | **3.30× faster end to end**, 2,004.3 → 606.9 s. PSNR rose 0.133 dB. |
| [Pinggu](reports/megascale_pinggu_10m.json) · 10.85M Gaussians · 1.178% mean visibility | Fused Adam → pooled | **79.7% less optimizer state**, 472 → 96 B per Gaussian. Peak allocation fell 28.2%. Optimizer steps ran 12.0× faster and the fine-tuning loop ran 1.99× faster. |

The compact-gradient experiment uses a specialized renderer. See [protocols, limitations and additional scene results](reports/README.md).

## Try it on CPU

In an environment with PyTorch installed, run

```bash
git clone https://github.com/SplatAdam/SplatAdam.git
cd SplatAdam
python -m pip install .
python examples/zero_drift.py
python examples/minimal_standalone.py
```

**Step 20, computed at step 1.** In the first experiment we supply one gradient. SplatAdam stores **0.469667** at step 1. Dense Adam goes from 0.900000 to that same endpoint 19 steps later. In the second experiment we observe the coordinate again at step 12. Evaluating gradients at different positions can change the final result.

## Choose a framework

| Upstream | Adapter | Minimal patch on a clean checkout |
| --- | --- | --- |
| [Graphdeco 3DGS](https://github.com/graphdeco-inria/gaussian-splatting) | [`attach_3dgs`](examples/example_3dgs.py) | [train.py](patches/3dgs_graphdeco.patch) · `54c035f7834b` |
| [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) | [`attach_2dgs`](examples/example_2dgs.py) | [train.py](patches/2dgs_official.patch) · `f3e3b9fa67bb` |
| [gsplat](https://github.com/nerfstudio-project/gsplat) | [`attach_gsplat`](examples/example_gsplat.py) | [simple_trainer.py](patches/gsplat_simple_trainer.patch) · v1.5.3 |

For Graphdeco's default optimizer path, keep the existing setup and attach before checkpoint restore.

```python
from splatadam.adapters import attach_3dgs

gaussians.training_setup(opt)
zopt = attach_3dgs(gaussians, opt, mode="fp32")

# Inside training, replace the existing Gaussian optimizer step.
zopt.step(visibility=visibility_filter)
gaussians.optimizer.zero_grad(set_to_none=True)
```

Each renderer still needs its own dependencies. Read the [integration guide](docs/integration.md) for checkpoint migration, visibility audits, custom schedules and gsplat's separate sparse-gradient and resume patches.

## Choose a mode

Per-primitive optimizer state with degree-3 SH and a shared clock

| Mode | SH second moment | 3DGS (59 ch) | 2DGS (58 ch) |
| --- | --- | ---: | ---: |
| Dense Adam | Two FP32 moments per parameter | 472 B | 464 B |
| **`fp32`** · start here | Per coefficient, FP32 | 284 B | 276 B |
| `sr_bf16` | Per coefficient, stochastically rounded BF16 | 188 B | 180 B |
| `pooled` | One FP32 scalar per primitive, using SHrank pooling | 96 B | 88 B |

The **79.7%** reduction from 472 to 96 bytes applies to optimizer state. Total peak allocation also includes parameters, gradients and rendering buffers. On Pinggu it fell **28.2%**, from 13.49 to 9.69 GiB. [Estimate your state budget →](https://splatadam.github.io/SplatAdam/#memory)

## Verify and benchmark

```bash
# CPU tests, also run on CUDA when available
python tests/test_equivalence.py
python tests/test_lifecycle.py

# CUDA only, synthetic tensors, optimizer step only
python examples/benchmark_speedup.py --scales 1000000 --active-fracs 0.20 0.05 --json-out bench_result.json
```

[Architecture](docs/architecture.md) · [Patch versions and rollback](patches/README.md) · [Benchmark scripts](benchmarks/) · [Report a result or issue](https://github.com/SplatAdam/SplatAdam/issues)

## Acknowledgments

The pooled variant builds on SHrank (Goel et al.). The reduced-precision variant draws on HiGS (Pająk et al.) and stochastic rounding (Gupta et al.). We thank the authors of 3DGS, 2DGS and gsplat. The SMBU bleachers images are from GauU-Scene V2. The blue campus is a procedural illustration.

## License

SplatAdam is released under the [MIT License](LICENSE). Third-party code and datasets retain their respective licenses.
