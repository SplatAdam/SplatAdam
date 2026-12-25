# Integration guide

## Minimal Framework Integration

### 1. Graphdeco Official 3DGS (`graphdeco-inria/gaussian-splatting`)

3 lines touched in `train.py` (2 added, 1 replaced; see [patches/3dgs_graphdeco.patch](../patches/3dgs_graphdeco.patch)):

```python
from splatadam.adapters import attach_3dgs

# Keep gaussians.training_setup(opt), attach BEFORE checkpoint restore
gaussians.training_setup(opt)
zopt = attach_3dgs(gaussians, opt, mode="fp32")
if checkpoint:
    (model_params, first_iter) = torch.load(checkpoint)
    gaussians.restore(model_params, opt)

# In the training loop, replace gaussians.optimizer.step() (do not call both)
zopt.step(visibility=visibility_filter)
gaussians.optimizer.zero_grad(set_to_none=True)
```

- `gaussians.exposure_optimizer` remains untouched on native `torch.optim.Adam`.
- Supports `densify_and_prune` (clone/split/prune), `reset_opacity`, `scene.save()` PLY export, and `capture()`/`restore()` checkpointing (see **Checkpoint Save & Process-Exit Resume** below for upstream `train.py`'s camera-sampler caveat).

### 2. Official 2DGS (`hbb1/2d-gaussian-splatting`)

3 lines touched in `train.py` (2 added, 1 replaced; see [patches/2dgs_official.patch](../patches/2dgs_official.patch)):

```python
from splatadam.adapters import attach_2dgs

gaussians.training_setup(opt)
zopt = attach_2dgs(gaussians, opt, mode="fp32")
if checkpoint:
    (model_params, first_iter) = torch.load(checkpoint)
    gaussians.restore(model_params, opt)

# In the training loop, replace gaussians.optimizer.step()
zopt.step(visibility=visibility_filter)
gaussians.optimizer.zero_grad(set_to_none=True)
```

- Automatically adapts to 2D surfel scaling `(N, 2)` (58 channels for degree-3 SH) without hardcoding 3DGS channel counts.
- Preserves native normal consistency and depth distortion losses; optional `zopt.step_compact(visible_indices, compact_grads_by_name)` supports compact-gradient renderers.

### 3. gsplat (`nerfstudio-project/gsplat`, `simple_trainer.py` + `DefaultStrategy`)

4 lines added/replaced in `examples/simple_trainer.py` (see [patches/gsplat_simple_trainer.patch](../patches/gsplat_simple_trainer.patch)):

```python
from splatadam.adapters import attach_gsplat

# Right after create_splats_with_optimizers(...) and before strategy.check_sanity(...)
self.splatadam = attach_gsplat(
    self.splats, self.optimizers, max_steps=cfg.max_steps, mode="fp32"
)

# In train(), replace the per-optimizer step loop
self.splatadam.step(info=info, packed=cfg.packed, active_sh_degree=sh_degree_to_use)
self.splatadam.zero_grad(set_to_none=True)
```

- `self.optimizers["means"]` remains a `torch.optim.Optimizer` facade compatible with `ExponentialLR` and `DefaultStrategy.check_sanity` / `duplicate` / `split` / `remove` / `reset_opa`.
- Non-Gaussian optimizers (`pose_optimizers`, `app_optimizers`, `bil_grid_optimizers`, `post_processing_optimizers`) remain on their original optimizers.
- Patch diffstat on clean `gsplat v1.5.3` (`937e29912570`): **`+4 / -6`** in `examples/simple_trainer.py`. Covers standard `packed=False` and `packed=True` (`sparse_grad=False`) training across all 3 modes. For optional `sparse_grad=True` or `gsplat` full training-checkpoint resume, see **Integration Matrix: Standard Training, Sparse Gradients & Checkpoint Resume** below.

## Mode Selection

| Mode | Geometry (`xyz`/`scaling`/`rotation`) | Opacity | SH / Appearance | 59-ch 3DGS State | 58-ch 2DGS State | Recommended Use |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| `fp32` *(default)* | Equilibrium `z_geom` FP32 ($O(M)$) | Dense Adam FP32 ($O(N)$) | Per-coeff `lazy_v` FP32 ($O(M)$) | **284 B/G** (-39.8%) | **276 B/G** | Default quality-first drop-in replacement |
| `sr_bf16` | Equilibrium `z_geom` FP32 ($O(M)$) | Dense Adam FP32 ($O(N)$) | Per-coeff `lazy_v` BF16 + IEEE-754 SR ($O(M)$) | **188 B/G** (-60.2%) | **180 B/G** | Tight VRAM with full per-coefficient SH adaptivity |
| `pooled` | Equilibrium `z_geom` FP32 ($O(M)$) | Dense Adam FP32 ($O(N)$) | SHrank pooled scalar FP32 `v` ($O(M)$) | **96 B/G** (-79.7%) | **88 B/G** | Maximum VRAM savings (composes SHrank + equilibrium geometry) |
| *Dense Adam ref* | Dense FP32 ($O(N)$) | Dense FP32 ($O(N)$) | Dense FP32 ($O(N)$) | 472 B/G | 464 B/G | Baseline |

All three modes share a single `int32` timestamp per Gaussian (`4 B/G`) across co-updated sparse groups.

## Core Optimizer Usage (Custom Models)

Use `SplatAdam` directly without any adapter for custom Gaussian models or geometry-only setups:

```python
import torch
from splatadam import SplatAdam, build_expon_lr_schedule

xyz_lrs = build_expon_lr_schedule(total_steps=30_000, lr_init=1.6e-4, lr_final=1.6e-6)
opt = SplatAdam(
    [
        {"params": [xyz], "lr": xyz_lrs[0], "role": "geometry", "lr_schedule": xyz_lrs, "name": "xyz"},
        {"params": [scaling], "lr": 5e-3, "role": "geometry", "name": "scaling"},
        {"params": [rotation], "lr": 1e-3, "role": "geometry", "name": "rotation"},
        {"params": [opacity], "lr": 5e-2, "role": "opacity", "name": "opacity"},
        {"params": [f_dc], "lr": 2.5e-3, "role": "sh_dc", "name": "f_dc"},
        {"params": [f_rest], "lr": 1.25e-4, "role": "sh_rest", "name": "f_rest"},
    ],
    betas=(0.9, 0.999),
    eps=1e-15,
    mode="fp32",
)
```

- **Parameter roles:** `geometry` (`xyz`, `means`, `scaling`, `scales`, `rotation`, `quats`), `opacity` (`opacities`), `sh` (`shs`, merged SH), `sh_dc` (`f_dc`, `sh0`), `sh_rest` (`f_rest`, `shN`). Unknown group names raise `ValueError` so exposure/pose/MLP parameters are never silently misassigned.
- **Geometry-only mode:** Omit SH groups (or pass `geometry_only=True` to adapters) when using custom neural appearance models.
- **Schedules:** Supports constant LR, exponential decay (`lr_decay`), official 3DGS/2DGS `ScheduleSpec(kind="expon_3dgs", ...)`, explicit sequence `lr_schedule=[eta_1, ..., eta_T]`, and deterministic callable `lr_fn` + `total_steps`. Unexpected external LR changes raise `RuntimeError` under default `schedule_check="strict"`.
- **Non-standard losses & visibility audit:** Visibility masks are candidate active sets; regularizers (e.g., scale/opacity/neighbor losses) can create non-zero gradients on frustum-culled rows. Enable `audit_visibility=True` (`audit_on_miss="warn"` or `"raise"`) during integration to verify zero missed gradients, or pass `visibility=None` for exact non-zero scanning.
- **Pooled SH assumptions:** `pooled_mode="dc_unsold"` (default) uses Unsöld's theorem (`mean(g_dc^2)`) which is exact for single-camera standard orthonormal SH basis without extra SH regularization. For multi-camera batches, non-standard SH bases, or SH regularizers, set `pooled_mode="exact_active"` and pass `active_sh_degree=...` so inactive warmup bands are excluded from the denominator.
- **State migration:** Built-in `append_rows`, `prune_rows`, `reorder_rows`, `replace_param`, `reset_param_state`, and `reset_rows` migrate moments, `int32` clocks, and pooled scalars consistently with zero dangling old `nn.Parameter` references.
- **Checkpointing & migration from Dense Adam:** `state_dict()` / `load_state_dict()` preserve `bfloat16` (`sr_bf16`), `int32` clocks, schedule metadata, and the isolated SR RNG generator. Loading a raw `torch.optim.Adam` checkpoint raises `ValueError` because Dense Adam parameters live in $x$-space rather than equilibrium $z$-space; to migrate an existing model, load model weights only and initialize a fresh `SplatAdam` optimizer.

See [docs/architecture.md](architecture.md) and [patches/README.md](../patches/README.md) for detailed troubleshooting, exact patch diffs, and rollback instructions.

## Integration Matrix: Standard Training, Sparse Gradients & Checkpoint Resume

All patches below apply directly onto **clean upstream checkouts** (never stack optional `gsplat` patches on top of the minimal patch or on top of each other).

| Workflow | Framework & Base Version | Patch File | Net Diff (`+/-`) | Verified Environment | Combinable? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Standard training** (minimal) | Graphdeco 3DGS @ `54c035f7834b` | `patches/3dgs_graphdeco.patch` | `+3 / -1` (`train.py`) | PyTorch `2.0.1+cu118` | Standalone |
| **Standard training** (minimal) | Official 2DGS @ `f3e3b9fa67bb` | `patches/2dgs_official.patch` | `+3 / -1` (`train.py`) | PyTorch `2.0.1+cu118` | Standalone |
| **Standard training** (`packed=False`/`True`) | `gsplat v1.5.3` (`937e29912570`) | `patches/gsplat_simple_trainer.patch` | **`+4 / -6`** (`examples/simple_trainer.py`) | PyTorch `2.0.1+cu118`, `2.4.1+cu121` | Mutually exclusive with optional `gsplat` patches |
| **Sparse gradients** (`packed=True, sparse_grad=True`) | `gsplat v1.5.3` (`937e29912570`) | `patches/gsplat_simple_trainer_sparse_grad.patch` | **`+8 / -19`** (`examples/simple_trainer.py`) | PyTorch `2.4.1+cu121` (`gsplat==1.5.3`) | **Not combinable** with resume patch (conflicts at line 38); combination **unverified** |
| **Full training-checkpoint resume** (single-GPU) | `gsplat v1.5.3` (`937e29912570`) | `patches/gsplat_simple_trainer_resume.patch` | **`+87 / -19`** (`examples/simple_trainer.py`) | PyTorch `2.0.1+cu118` (`gsplat==1.5.3`) | **Not combinable** with sparse-grad patch (conflicts at line 38); combination **unverified** |

> **Mutual exclusivity of optional `gsplat` extensions**: `gsplat_simple_trainer.patch` (`+4/-6`), `gsplat_simple_trainer_sparse_grad.patch` (`+8/-19`), and `gsplat_simple_trainer_resume.patch` (`+87/-19`) all target clean `gsplat v1.5.3` (`937e29912570`) and modify overlapping hunks starting at `examples/simple_trainer.py:38` (`git apply --check` fails when stacking any pair in either order). Enabling `sparse_grad=True` and full training-checkpoint resume simultaneously is **not verified**; only each single extension is verified independently.

### 1. Standard Training Commands (Minimal Patches)

```bash
# Graphdeco 3DGS (base: 54c035f7834b, +3/-1)
git -C "$REPO_3DGS" apply /path/to/SplatAdam/patches/3dgs_graphdeco.patch
SPLATADAM_MODE=fp32 python "$REPO_3DGS/train.py" -s "$SCENE_DIR" -m out/3dgs_fp32 --eval

# Official 2DGS (base: f3e3b9fa67bb, +3/-1)
git -C "$REPO_2DGS" apply /path/to/SplatAdam/patches/2dgs_official.patch
SPLATADAM_MODE=fp32 python "$REPO_2DGS/train.py" -s "$SCENE_DIR" -m out/2dgs_fp32 --eval

# gsplat v1.5.3 (base: 937e29912570, +4/-6; supports packed=False and packed=True)
git -C "$REPO_GSPLAT" apply /path/to/SplatAdam/patches/gsplat_simple_trainer.patch
SPLATADAM_MODE=fp32 python "$REPO_GSPLAT/examples/simple_trainer.py" default \
  --data_dir "$SCENE_DIR" --result_dir out/gsplat_fp32 --disable_viewer --disable_video
```

### 2. Optional Sparse-Gradient Path (`gsplat v1.5.3`, `+8 / -19`)

- **Base version & environment**: Apply directly onto clean `gsplat v1.5.3` (`937e29912570`). Verified on PyTorch `2.4.1+cu121` (`gsplat==1.5.3`) across `fp32`, `sr_bf16`, `pooled` (`batch_size=1` and `batch_size=2`).
- **Why PyTorch `2.0.1+cu118` is blocked**: Two independent upstream issues: (a) upstream `simple_trainer.py:293` passes bare tensor `"params": splats[name]` which PyTorch `2.0.1` `SparseAdam` unpacks into non-leaf row slices (fixed in this patch via `"params": [splats[name]]`), and (b) `gsplat/cuda/_wrapper.py:1740` calls `torch.sparse_coo_tensor(..., is_coalesced=...)` (parameter documented since PyTorch `2.1.0`, absent in `2.0.1`; tested strictly on `2.0.1` and `2.4.1`).
- **Multi-camera `2.0×` bug fix**: Removes upstream `simple_trainer.py`'s dense-to-COO re-indexing loop on `means`/`opacities`/`sh0`/`shN` (which otherwise double-counts duplicate `gaussian_ids` by `2.0×` on multi-camera batches); `SplatAdam` natively coalesces COO `scales`/`quats` gradients and consumes already-summed dense gradients once in the same `step()`.

```bash
# Apply on clean gsplat v1.5.3 (not on top of gsplat_simple_trainer.patch)
git -C "$REPO_GSPLAT" apply /path/to/SplatAdam/patches/gsplat_simple_trainer_sparse_grad.patch
SPLATADAM_MODE=fp32 python "$REPO_GSPLAT/examples/simple_trainer.py" default \
  --data_dir "$SCENE_DIR" --result_dir out/gsplat_sparse --disable_viewer --disable_video \
  --packed --sparse_grad
```

### 3. Checkpoint Save & Process-Exit Resume

- **Graphdeco 3DGS & Official 2DGS (included in minimal `+3/-1` patches)**:
  - Use upstream `--checkpoint_iterations` and `--start_checkpoint`. `SplatAdam` restores model parameters, moments, `int32` clocks, `bfloat16` (`sr_bf16`), schedules, and isolated SR RNG bit-exact (`0.0` post-load diff).
  - **Camera-sampler limitation in upstream `train.py`**: Neither Graphdeco 3DGS nor Official 2DGS serializes `viewpoint_stack` or Python `random` state in `chkpnt*.pth`. Consequently, resuming a default `train.py` run draws a different camera sequence after restart than an uninterrupted run (whereas fixed-camera replay matches cleanly across process exit).
- **`gsplat v1.5.3` optional full training-checkpoint resume (`+87 / -19`, single-GPU `DefaultStrategy`)**:
  - Apply directly onto clean `gsplat v1.5.3` (`937e29912570`). Upstream `--ckpt` saves weights before the optimizer step and enters eval-only mode on restart; this patch preserves `--ckpt` eval semantics and adds `--train_ckpt_steps`, `--resume_train_ckpt`, and `--fixed_camera_order`, powered by `handle.capture_training_state(...)`, `handle.restore_training_state(...)`, and `ResumableCameraSampler`.
  - Captures checkpoints at the exact end-of-iteration boundary (`next_step = step + 1`), handles variable-length `splats` after densification/pruning, preserves `nn.Parameter` `is` identity across `splats`/`optimizers`/`SplatAdam`, and restores `bfloat16` (`sr_bf16`), `int32` clocks, SR RNG, `strategy_state`, schedulers, and camera-sampler progress.

```bash
# Apply on clean gsplat v1.5.3 (not on top of minimal or sparse_grad patches)
git -C "$REPO_GSPLAT" apply /path/to/SplatAdam/patches/gsplat_simple_trainer_resume.patch

# Part 1: save full training checkpoint at step 120
SPLATADAM_MODE=fp32 python "$REPO_GSPLAT/examples/simple_trainer.py" default \
  --data_dir "$SCENE_DIR" --result_dir out/gsplat_part1 --disable_viewer --disable_video \
  --max_steps 260 --train_ckpt_steps 120

# Part 2: process-exit resume from step 120 to 260
SPLATADAM_MODE=fp32 python "$REPO_GSPLAT/examples/simple_trainer.py" default \
  --data_dir "$SCENE_DIR" --result_dir out/gsplat_resumed --disable_viewer --disable_video \
  --max_steps 260 --resume_train_ckpt out/gsplat_part1/ckpts/train_ckpt_120_rank0.pt
```
