# Upstream Integration Patches

Version-locked patches for Graphdeco official 3DGS, official 2DGS, and `gsplat v1.5.3`.
Minimal patches modify only a single trainer entrypoint file and read `SPLATADAM_MODE` (`fp32` by default, or `sr_bf16`, `pooled`). Optional patches extend `gsplat`'s `simple_trainer.py` for single-GPU process-exit training resume and `packed=True, sparse_grad=True`.

## 1. Minimal Training Patches (Default Recommended Path)

| Patch File | Upstream Repo & Commit | Modified File | Added | Deleted | Replaced | Net Diff (`+/-`) |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `3dgs_graphdeco.patch` | `graphdeco-inria/gaussian-splatting` @ `54c035f7834b564019656c3e3fcc3646292f727d` | `train.py` | 2 | 0 | 1 | `+3 / -1` |
| `2dgs_official.patch` | `hbb1/2d-gaussian-splatting` @ `f3e3b9fa67bbd1c75e05167ff37391d8dab2a678` | `train.py` | 2 | 0 | 1 | `+3 / -1` |
| `gsplat_simple_trainer.patch` | `nerfstudio-project/gsplat` @ `937e29912570` (`v1.5.3`) | `examples/simple_trainer.py` | 2 | 4 | 2 | `+4 / -6` |

## 2. Optional `gsplat` Patches (Mutually Exclusive Alternatives to `gsplat_simple_trainer.patch`)

Each optional patch applies cleanly directly onto a clean `gsplat v1.5.3` (`937e29912570`) checkout. **Do not stack them on top of `gsplat_simple_trainer.patch` or on top of each other**: all three `gsplat` patches modify overlapping hunks starting at `examples/simple_trainer.py:38` (`git apply --check` fails when combining any pair in either order). Simultaneous use of `sparse_grad=True` and full training-checkpoint resume is **not verified**; only single-extension verification holds.

| Patch File | Upstream Repo & Commit | Modified File | Added | Deleted | Replaced | Net Diff (`+/-`) | Purpose |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| `gsplat_simple_trainer_sparse_grad.patch` | `nerfstudio-project/gsplat` @ `937e29912570` (`v1.5.3`) | `examples/simple_trainer.py` | 2 | 13 | 6 | `+8 / -19` | Fixes upstream `"params": [splats[name]]` + removes multi-camera `2.0×` dense-to-COO doubling loop so `SplatAdam` runs `packed=True, sparse_grad=True` cleanly (tested on PyTorch `2.4.1+cu121`) |
| `gsplat_simple_trainer_resume.patch` | `nerfstudio-project/gsplat` @ `937e29912570` (`v1.5.3`) | `examples/simple_trainer.py` | 73 | 5 | 14 | `+87 / -19` | Full single-GPU `DefaultStrategy` training-checkpoint save/resume (`--train_ckpt_steps`, `--resume_train_ckpt`, `--fixed_camera_order`); preserves upstream `--ckpt` eval-only semantics (tested on PyTorch `2.0.1+cu118`) |

## Apply & Rollback Commands

```bash
# 1. Graphdeco 3DGS
git -C "$REPO_3DGS" apply /path/to/SplatAdam/patches/3dgs_graphdeco.patch
# Rollback to native Dense Adam:
git -C "$REPO_3DGS" apply -R /path/to/SplatAdam/patches/3dgs_graphdeco.patch

# 2. Official 2DGS
git -C "$REPO_2DGS" apply /path/to/SplatAdam/patches/2dgs_official.patch
# Rollback to native Dense Adam:
git -C "$REPO_2DGS" apply -R /path/to/SplatAdam/patches/2dgs_official.patch

# 3. gsplat v1.5.3 (minimal default)
git -C "$REPO_GSPLAT" apply /path/to/SplatAdam/patches/gsplat_simple_trainer.patch
# Rollback to native Dense Adam:
git -C "$REPO_GSPLAT" apply -R /path/to/SplatAdam/patches/gsplat_simple_trainer.patch

# 3b. gsplat v1.5.3 (optional single-GPU training-checkpoint resume, on a clean checkout)
git -C "$REPO_GSPLAT" apply /path/to/SplatAdam/patches/gsplat_simple_trainer_resume.patch
git -C "$REPO_GSPLAT" apply -R /path/to/SplatAdam/patches/gsplat_simple_trainer_resume.patch

# 3c. gsplat v1.5.3 (optional packed=True + sparse_grad=True, on a clean checkout, tested PyTorch 2.4.1)
git -C "$REPO_GSPLAT" apply /path/to/SplatAdam/patches/gsplat_simple_trainer_sparse_grad.patch
git -C "$REPO_GSPLAT" apply -R /path/to/SplatAdam/patches/gsplat_simple_trainer_sparse_grad.patch
```

## Native vs Patched Launch Commands (Reproducible Short Test)

Assume `$SCENE_DIR` points to a COLMAP scene (e.g. Tanks & Temples `truck`).

### Graphdeco 3DGS

```bash
# Native Dense Adam (before applying patch)
python train.py -s "$SCENE_DIR" -m out/3dgs_dense -r 4 --eval \
  --densify_from_iter 50 --densification_interval 50 --opacity_reset_interval 150 \
  --densify_until_iter 250 --checkpoint_iterations 120 260 --save_iterations 260 \
  --test_iterations 260 --iterations 260

# SplatAdam (after applying 3dgs_graphdeco.patch; mode in {fp32, sr_bf16, pooled})
SPLATADAM_MODE=fp32 python train.py -s "$SCENE_DIR" -m out/3dgs_fp32 -r 4 --eval \
  --densify_from_iter 50 --densification_interval 50 --opacity_reset_interval 150 \
  --densify_until_iter 250 --checkpoint_iterations 120 260 --save_iterations 260 \
  --test_iterations 260 --iterations 260

# Process-exit resume from checkpoint 120 to 260 (same total iterations=260 schedule)
# Note: upstream 3DGS train.py does NOT save viewpoint_stack or Python random state,
# so resumed runs draw a different camera order than uninterrupted runs even though
# model parameters, SplatAdam moments, clocks, and SR RNG are restored bit-exact (0.0).
SPLATADAM_MODE=fp32 python train.py -s "$SCENE_DIR" -m out/3dgs_fp32_resume -r 4 --eval \
  --start_checkpoint out/3dgs_fp32/chkpnt120.pth \
  --densify_from_iter 50 --densification_interval 50 --opacity_reset_interval 150 \
  --densify_until_iter 250 --checkpoint_iterations 260 --save_iterations 260 \
  --test_iterations 260 --iterations 260
```

### Official 2DGS

```bash
# Native Dense Adam
python train.py -s "$SCENE_DIR" -m out/2dgs_dense -r 4 --eval \
  --densify_from_iter 50 --densification_interval 50 --opacity_reset_interval 150 \
  --densify_until_iter 250 --checkpoint_iterations 120 260 --save_iterations 260 \
  --test_iterations 260 --iterations 260

# SplatAdam (after applying 2dgs_official.patch; mode in {fp32, sr_bf16, pooled})
SPLATADAM_MODE=fp32 python train.py -s "$SCENE_DIR" -m out/2dgs_fp32 -r 4 --eval \
  --densify_from_iter 50 --densification_interval 50 --opacity_reset_interval 150 \
  --densify_until_iter 250 --checkpoint_iterations 120 260 --save_iterations 260 \
  --test_iterations 260 --iterations 260

# Process-exit resume (same upstream camera-sampler caveat as 3DGS: viewpoint_stack & random not saved)
SPLATADAM_MODE=fp32 python train.py -s "$SCENE_DIR" -m out/2dgs_fp32_resume -r 4 --eval \
  --start_checkpoint out/2dgs_fp32/chkpnt120.pth \
  --densify_from_iter 50 --densification_interval 50 --opacity_reset_interval 150 \
  --densify_until_iter 250 --checkpoint_iterations 260 --save_iterations 260 \
  --test_iterations 260 --iterations 260
```

### gsplat (`v1.5.3`)

```bash
# Native Dense Adam
python examples/simple_trainer.py default --data_dir "$SCENE_DIR" --data_factor 1 \
  --result_dir out/gsplat_dense --disable_viewer --disable_video \
  --max_steps 260 --eval_steps 260 --save_steps 260 --save_ply --ply_steps 260 \
  --strategy.refine_start_iter 50 --strategy.refine_every 50 --strategy.reset_every 150 \
  --strategy.refine_stop_iter 250 --strategy.verbose

# SplatAdam minimal (after applying gsplat_simple_trainer.patch; add --packed for packed mode)
SPLATADAM_MODE=fp32 python examples/simple_trainer.py default --data_dir "$SCENE_DIR" --data_factor 1 \
  --result_dir out/gsplat_fp32 --disable_viewer --disable_video \
  --max_steps 260 --eval_steps 260 --save_steps 260 --save_ply --ply_steps 260 \
  --strategy.refine_start_iter 50 --strategy.refine_every 50 --strategy.reset_every 150 \
  --strategy.refine_stop_iter 250 --strategy.verbose

# Optional: SplatAdam single-GPU training-checkpoint save & process-exit resume
# (after applying gsplat_simple_trainer_resume.patch; upstream --ckpt stays eval-only)
SPLATADAM_MODE=fp32 python examples/simple_trainer.py default --data_dir "$SCENE_DIR" --data_factor 1 \
  --result_dir out/gsplat_fp32_part1 --disable_viewer --disable_video \
  --max_steps 260 --eval_steps 260 --save_steps 260 --train_ckpt_steps 120 \
  --strategy.refine_start_iter 50 --strategy.refine_every 50 --strategy.reset_every 150 \
  --strategy.refine_stop_iter 250 --strategy.verbose

SPLATADAM_MODE=fp32 python examples/simple_trainer.py default --data_dir "$SCENE_DIR" --data_factor 1 \
  --result_dir out/gsplat_fp32_resumed --disable_viewer --disable_video \
  --max_steps 260 --eval_steps 260 --save_steps 260 \
  --resume_train_ckpt out/gsplat_fp32_part1/ckpts/train_ckpt_120_rank0.pt \
  --strategy.refine_start_iter 50 --strategy.refine_every 50 --strategy.reset_every 150 \
  --strategy.refine_stop_iter 250 --strategy.verbose

# Optional: SplatAdam packed=True + sparse_grad=True
# (after applying gsplat_simple_trainer_sparse_grad.patch; tested on PyTorch 2.4.1+cu121)
SPLATADAM_MODE=fp32 python examples/simple_trainer.py default --data_dir "$SCENE_DIR" --data_factor 1 \
  --result_dir out/gsplat_sparse --disable_viewer --disable_video --packed --sparse_grad \
  --max_steps 260 --eval_steps 260 --save_steps 260 \
  --strategy.refine_start_iter 50 --strategy.refine_every 50 --strategy.reset_every 150 \
  --strategy.refine_stop_iter 250 --strategy.verbose
```
