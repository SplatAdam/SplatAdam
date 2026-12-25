[![SplatAdam — Zero-drift sparse optimization for large-scale Gaussian splatting](docs/assets/banner.png)](https://splatadam.github.io/SplatAdam/)

<p align="center">
  <a href="https://splatadam.github.io/SplatAdam/"><b>Project page</b></a> &nbsp;·&nbsp;
  <a href="https://splatadam.github.io/SplatAdam/#method">Interactive demo</a> &nbsp;·&nbsp;
  <a href="reports/README.md">Results</a> &nbsp;·&nbsp;
  <a href="docs/integration.md">Integration guide</a> &nbsp;·&nbsp;
  <a href="README_zh.md">中文</a>
</p>

**Why does a Gaussian still move when its gradient is zero?** Adam's momentum keeps updating its position. That matters because the renderer needs the position to decide whether the next camera can see it.

**SplatAdam** stores the position the Gaussian would reach if all future gradients vanished. This *equilibrium coordinate* stays fixed until new evidence arrives. The renderer can read it directly and the optimizer can skip inactive geometry. Opacity keeps dense Adam, and spherical harmonics use sparse second-moment updates.

Pure PyTorch · Python ≥ 3.9 · PyTorch ≥ 2.0 · No extra CUDA extension for the optimizer

## What changes in practice?

| Workload | Comparison | Result |
| --- | --- | --- |
| [11 public 3DGS scenes](reports/public_3dgs_30k.csv) · 30k steps | Dense Adam → FP32 | **17.6% less mean training time**, 1,024 → 844 s. Mean PSNR 28.135 → 28.180 dB. |
| [SMBU](reports/smbu_15m.csv) · 15M surfels · compact-gradient 2DGS | Chunked Adam → FP32 | **3.30× end-to-end speedup**, 2,004.3 → 606.9 s. PSNR 22.179 → 22.312 dB. |
| [Pinggu](reports/megascale_pinggu_10m.json) · 10.85M Gaussians · 1.178% mean visibility | Fused Adam → pooled | **12.0× faster optimizer steps**, 26.56 → 2.21 ms. **1.99× faster fine-tuning loop**, 48.60 → 24.46 s. |

The largest gains occur when few primitives are active. On the 11-scene benchmark, FP32 trained faster on nine scenes and took longer on *playroom* and *counter*. The SMBU run used a specialized compact-gradient renderer. See [protocols, raw logs and limitations](reports/README.md) and [compare reconstructions](https://splatadam.github.io/SplatAdam/#compare).

## Try it on CPU

In an environment with PyTorch installed, run

```bash
git clone https://github.com/SplatAdam/SplatAdam.git
cd SplatAdam
python -m pip install .
python examples/zero_drift.py
python examples/minimal_standalone.py
```

The [20-step example](examples/zero_drift.py) observes one coordinate twice. Between steps 1 and 11, dense Adam moves from **0.900000 to 0.564344** while SplatAdam stays at **0.469667**. At step 12 each optimizer sees a different gradient because it samples a different position. Their final positions can differ in training.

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

The pooled variant builds on SHrank (Goel et al.). The reduced-precision variant draws on HiGS (Pająk et al.) and stochastic rounding (Gupta et al.). We thank the authors of 3DGS, 2DGS and gsplat. The SMBU crops are from GauU-Scene V2. The blue campus is a procedural illustration.

No license has been specified for this release.
