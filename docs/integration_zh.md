# 接入指南

## 三套框架最小接入示例

### 1. Graphdeco 官方 3DGS (`graphdeco-inria/gaussian-splatting`)

仅改动 `train.py` 3 行（新增 2 行、替换 1 行，完整补丁见 [patches/3dgs_graphdeco.patch](../patches/3dgs_graphdeco.patch)）：

```python
from splatadam.adapters import attach_3dgs

# 保留原来的 gaussians.training_setup(opt)，在恢复 checkpoint 之前接入
gaussians.training_setup(opt)
zopt = attach_3dgs(gaussians, opt, mode="fp32")
if checkpoint:
    (model_params, first_iter) = torch.load(checkpoint)
    gaussians.restore(model_params, opt)

# 在原有更新位置替换高斯优化器 step（不要调用两次）
zopt.step(visibility=visibility_filter)
gaussians.optimizer.zero_grad(set_to_none=True)
```

- `gaussians.exposure_optimizer` 保持原生 `torch.optim.Adam` 不变。
- 完整兼容 `densify_and_prune`（clone / split / prune）、`reset_opacity`、PLY 导出与 `capture()` / `restore()` 断点续训（默认检查点的相机采样限制见下方「断点续训」小节）。

### 2. 官方 2DGS (`hbb1/2d-gaussian-splatting`)

仅改动 `train.py` 3 行（新增 2 行、替换 1 行，完整补丁见 [patches/2dgs_official.patch](../patches/2dgs_official.patch)）：

```python
from splatadam.adapters import attach_2dgs

gaussians.training_setup(opt)
zopt = attach_2dgs(gaussians, opt, mode="fp32")
if checkpoint:
    (model_params, first_iter) = torch.load(checkpoint)
    gaussians.restore(model_params, opt)

# 在原有更新位置替换高斯优化器 step
zopt.step(visibility=visibility_filter)
gaussians.optimizer.zero_grad(set_to_none=True)
```

- 自动适配 2D 面元二维尺度 `(N, 2)`（三阶 SH 共 58 通道），不写死 3DGS 的 59 通道。
- 保留原版法线一致性与深度畸变损失；若渲染器支持紧凑梯度，可调用 `zopt.step_compact(visible_indices, compact_grads_by_name)`。

### 3. gsplat (`nerfstudio-project/gsplat`, `simple_trainer.py` + `DefaultStrategy`)

改动 `examples/simple_trainer.py` 4 行新增/替换（完整补丁见 [patches/gsplat_simple_trainer.patch](../patches/gsplat_simple_trainer.patch)）：

```python
from splatadam.adapters import attach_gsplat

# 在 create_splats_with_optimizers(...) 之后、strategy.check_sanity(...) 之前接入
self.splatadam = attach_gsplat(
    self.splats, self.optimizers, max_steps=cfg.max_steps, mode="fp32"
)

# 在 train() 中替换原有逐 optimizer 循环 step
self.splatadam.step(info=info, packed=cfg.packed, active_sh_degree=sh_degree_to_use)
self.splatadam.zero_grad(set_to_none=True)
```

- `self.optimizers` 中各键仍为遵循 `torch.optim.Optimizer` 协议的轻量包装对象，原生兼容 `ExponentialLR` 与 `DefaultStrategy` 的 `check_sanity`、`duplicate`、`split`、`remove`、`reset_opa`，且单步仅递增一次全局步数。
- 非高斯参数优化器（`pose_optimizers`、`app_optimizers`、`bil_grid_optimizers`、`post_processing_optimizers`）不受影响。
- 相对干净 `gsplat v1.5.3`（`937e29912570`）的补丁规模为 `examples/simple_trainer.py` **`+4 / -6`**，已覆盖 `packed=False` 与 `packed=True`（`sparse_grad=False`）三模式常规训练。稀疏梯度与完整续训见下方「最小接入与可选扩展总览」。

## 三种模式选择

| 模式 | 几何 (`xyz`/`scaling`/`rotation`) | 不透明度 (`opacity`) | 球谐外观 (SH) | 59 通道 3DGS 状态 | 58 通道 2DGS 状态 | 适用场景 |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| `fp32` *(默认)* | 平衡坐标 `z_geom` FP32 ($O(M)$) | 全量 Dense Adam FP32 ($O(N)$) | 逐系数 `lazy_v` FP32 ($O(M)$) | **284 B/G** (-39.8%) | **276 B/G** | 默认首选，质量与吞吐均衡 |
| `sr_bf16` | 平衡坐标 `z_geom` FP32 ($O(M)$) | 全量 Dense Adam FP32 ($O(N)$) | 逐系数 `lazy_v` BF16 + IEEE-754 随机舍入 ($O(M)$) | **188 B/G** (-60.2%) | **180 B/G** | 显存紧张且希望保留逐通道 SH 自适应性 |
| `pooled` | 平衡坐标 `z_geom` FP32 ($O(M)$) | 全量 Dense Adam FP32 ($O(N)$) | SHrank 共享标量 FP32 `v` ($O(M)$) | **96 B/G** (-79.7%) | **88 B/G** | 极致省显存（组合 SHrank 共享方差与 SplatAdam 稀疏几何） |
| *原生 Dense Adam* | Dense FP32 ($O(N)$) | Dense FP32 ($O(N)$) | Dense FP32 ($O(N)$) | 472 B/G | 464 B/G | 基线对照 |

三种模式在同组更新的稀疏参数间共享一份 `int32` 时间戳（`4 B/G`）。

## 参数映射、调度、审计与自研模型接入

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

- **角色映射与安全校验**：显式 `role` 支持 `geometry`、`opacity`、`sh`、`sh_dc`、`sh_rest`（也可按标准组名自动推断）。未知参数组名（如曝光、相机位姿、外观 MLP）会直接报错，避免误接非目标参数；非标准外观模型可省略 SH 组或向适配器传 `geometry_only=True`。
- **学习率调度**：几何组支持常数、`lr_decay` 指数衰减、官方 3DGS/2DGS `ScheduleSpec(kind="expon_3dgs", ...)`、显式序列 `lr_schedule` 或确定性函数 `lr_fn` + `total_steps`。默认 `schedule_check="strict"`，若外部调度器未经声明修改几何组学习率，会立即抛出 `RuntimeError` 防止静默使用错误的势函数 $F_t$。
- **非标准损失与可见性审计**：若训练包含作用于视锥外高斯的正则项或邻域损失，请先开启 `audit_visibility=True` 检查 `opt.last_audit` 中 `missed_rows` 是否为 0，或传入 `visibility=None` 启用精确非零梯度扫描。
- **`pooled` 模式条件**：默认 `pooled_mode="dc_unsold"` 依赖单视角标准正交 SH 基的 Unsöld 恒等式（`mean(g_dc^2)`）。多相机累计梯度、非标准 SH 基或额外 SH 正则请改用 `pooled_mode="exact_active"` 并传入 `active_sh_degree`，避免将预热期未激活通道计入分母。
- **状态迁移与断点续训**：内置 `append_rows`、`prune_rows`、`reorder_rows`、`replace_param`、`reset_param_state`、`reset_rows`；`state_dict()` / `load_state_dict()` 严格保留 `bfloat16`（`sr_bf16`）、`int32` 时钟、调度配置与独立随机舍入 RNG 状态。禁止直接加载原生 Dense Adam 的优化器状态作为 SplatAdam 续训（会抛出明确错误提示）；从旧模型迁移时仅加载模型权重并新建 `SplatAdam`。

更多架构细节与排查方法见 [docs/architecture.md](architecture.md) 与 [patches/README.md](../patches/README.md)。

## 最小接入与可选扩展总览（标准训练 / 稀疏梯度 / 断点续训）

以下补丁均**直接应用于干净的上游代码检出**（请勿将 `gsplat` 可选补丁叠加在基础补丁之上，也不要相互叠加）：

| 功能类别 | 框架与基线版本 | 补丁文件 | 改动量 (`+/-`) | 已验证环境 | 是否可组合 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **标准训练**（最小接入） | Graphdeco 3DGS @ `54c035f7834b` | `patches/3dgs_graphdeco.patch` | `+3 / -1` (`train.py`) | PyTorch `2.0.1+cu118` | 独立使用 |
| **标准训练**（最小接入） | 官方 2DGS @ `f3e3b9fa67bb` | `patches/2dgs_official.patch` | `+3 / -1` (`train.py`) | PyTorch `2.0.1+cu118` | 独立使用 |
| **标准训练**（`packed=False`/`True`） | `gsplat v1.5.3` (`937e29912570`) | `patches/gsplat_simple_trainer.patch` | **`+4 / -6`** (`examples/simple_trainer.py`) | PyTorch `2.0.1+cu118`、`2.4.1+cu121` | 与两个 `gsplat` 可选补丁互斥 |
| **稀疏梯度**（`packed=True, sparse_grad=True`） | `gsplat v1.5.3` (`937e29912570`) | `patches/gsplat_simple_trainer_sparse_grad.patch` | **`+8 / -19`** (`examples/simple_trainer.py`) | PyTorch `2.4.1+cu121` (`gsplat==1.5.3`) | **不可与续训补丁叠加**（第 38 行冲突）；组合路径**未验证** |
| **完整训练断点续训**（单卡） | `gsplat v1.5.3` (`937e29912570`) | `patches/gsplat_simple_trainer_resume.patch` | **`+87 / -19`** (`examples/simple_trainer.py`) | PyTorch `2.0.1+cu118` (`gsplat==1.5.3`) | **不可与稀疏梯度补丁叠加**（第 38 行冲突）；组合路径**未验证** |

> **`gsplat` 可选补丁互斥与组合状态说明**：`gsplat_simple_trainer.patch`（`+4/-6`）、`gsplat_simple_trainer_sparse_grad.patch`（`+8/-19`）与 `gsplat_simple_trainer_resume.patch`（`+87/-19`）均以干净的 `gsplat v1.5.3`（`937e29912570`）为基线，且在 `examples/simple_trainer.py` 第 38 行起存在重叠改动（任意两两顺序执行 `git apply --check` 均冲突）。同时启用 `sparse_grad=True` 与完整断点续训的组合**尚未实现与验证**，当前仅保留各自的单项验证结论。

### 1. 标准训练命令（最小补丁）

```bash
# Graphdeco 3DGS（基线 54c035f7834b，+3/-1）
git -C "$REPO_3DGS" apply /path/to/SplatAdam/patches/3dgs_graphdeco.patch
SPLATADAM_MODE=fp32 python "$REPO_3DGS/train.py" -s "$SCENE_DIR" -m out/3dgs_fp32 --eval

# 官方 2DGS（基线 f3e3b9fa67bb，+3/-1）
git -C "$REPO_2DGS" apply /path/to/SplatAdam/patches/2dgs_official.patch
SPLATADAM_MODE=fp32 python "$REPO_2DGS/train.py" -s "$SCENE_DIR" -m out/2dgs_fp32 --eval

# gsplat v1.5.3（基线 937e29912570，+4/-6；支持 packed=False 与 packed=True）
git -C "$REPO_GSPLAT" apply /path/to/SplatAdam/patches/gsplat_simple_trainer.patch
SPLATADAM_MODE=fp32 python "$REPO_GSPLAT/examples/simple_trainer.py" default \
  --data_dir "$SCENE_DIR" --result_dir out/gsplat_fp32 --disable_viewer --disable_video
```

### 2. 可选稀疏梯度扩展（`gsplat v1.5.3`，`+8 / -19`）

- **基线版本与适用环境**：直接应用于干净的 `gsplat v1.5.3`（`937e29912570`）。已在 PyTorch `2.4.1+cu121` + `gsplat==1.5.3` 隔离环境实测通过（`fp32` / `sr_bf16` / `pooled`，`batch_size=1` 与 `batch_size=2`）。
- **PyTorch `2.0.1+cu118` 受阻原因**：上游两处独立问题：（a）`simple_trainer.py:293` 传入裸张量 `"params": splats[name]`，PyTorch `2.0.1` `SparseAdam` 对其执行 `list(...)` 展开为逐行非叶张量（本补丁已通过 `"params": [splats[name]]` 修复）；（b）`gsplat/cuda/_wrapper.py:1740` 调用 `torch.sparse_coo_tensor(..., is_coalesced=...)`（该参数自 PyTorch `2.1.0` 文档起支持，`2.0.1` 无此参数；实测仅覆盖 `2.0.1` 与 `2.4.1`）。
- **多相机 `2.0×` 梯度翻倍修复**：移除上游 `simple_trainer.py` 对已汇总稠密梯度（`means`/`opacities`/`sh0`/`shN`）按 `gaussian_ids` 重新构造 COO 的循环；`SplatAdam` 原生在同一 `step()` 内合并 COO 梯度（`scales`/`quats`）并仅消费一次已汇总的稠密梯度。

```bash
# 直接在干净的 gsplat v1.5.3 上应用（不要叠加在基础补丁之上）
git -C "$REPO_GSPLAT" apply /path/to/SplatAdam/patches/gsplat_simple_trainer_sparse_grad.patch
SPLATADAM_MODE=fp32 python "$REPO_GSPLAT/examples/simple_trainer.py" default \
  --data_dir "$SCENE_DIR" --result_dir out/gsplat_sparse --disable_viewer --disable_video \
  --packed --sparse_grad
```

### 3. 断点续训（3DGS / 2DGS 默认检查点与 `gsplat` 完整续训）

- **Graphdeco 3DGS 与官方 2DGS（已包含在最小 `+3/-1` 补丁中）**：
  - 使用上游 `--checkpoint_iterations` 与 `--start_checkpoint`。`SplatAdam` 在加载检查点后可按位一致（误差 `0.0`）恢复模型参数、一/二阶矩、`int32` 时钟、`bfloat16`（`sr_bf16`）、调度状态与独立 SR RNG。
  - **默认检查点的相机采样限制**：上游 3DGS 与 2DGS 的 `train.py` 均**不保存** `viewpoint_stack` 队列与 Python `random` 状态。因此默认 `train.py` 续训后抽到的相机顺序会与不间断训练不同（而在固定相机顺序验证中，跨进程续训前后完全对齐）。
- **`gsplat v1.5.3` 可选完整训练存档与跨进程续训（`+87 / -19`，单卡 `DefaultStrategy`）**：
  - 直接应用于干净的 `gsplat v1.5.3`（`937e29912570`）。上游 `--ckpt` 在更新前保存权重且重启后仅进入评测分支；本补丁保留 `--ckpt` 评测语义，新增 `--train_ckpt_steps`、`--resume_train_ckpt` 与 `--fixed_camera_order`，底层调用 `handle.capture_training_state(...)`、`handle.restore_training_state(...)` 与 `ResumableCameraSampler`。
  - 存档点位于完整迭代边界（记录 `next_step = step + 1`），支持增密/剪枝后的变长参数恢复，严格保持 `splats` / `optimizers` / `SplatAdam` 间的 `nn.Parameter` 对象 `is` 一致，并恢复 `bfloat16`（`sr_bf16`）、`int32` 时钟、SR RNG、`strategy_state`、学习率调度器与相机采样进度。

```bash
# 直接在干净的 gsplat v1.5.3 上应用（不要与基础补丁或稀疏梯度补丁叠加）
git -C "$REPO_GSPLAT" apply /path/to/SplatAdam/patches/gsplat_simple_trainer_resume.patch

# 阶段 1：在 step 120 保存完整训练存档
SPLATADAM_MODE=fp32 python "$REPO_GSPLAT/examples/simple_trainer.py" default \
  --data_dir "$SCENE_DIR" --result_dir out/gsplat_part1 --disable_viewer --disable_video \
  --max_steps 260 --train_ckpt_steps 120

# 阶段 2：跨进程从 step 120 恢复训练至 260
SPLATADAM_MODE=fp32 python "$REPO_GSPLAT/examples/simple_trainer.py" default \
  --data_dir "$SCENE_DIR" --result_dir out/gsplat_resumed --disable_viewer --disable_video \
  --max_steps 260 --resume_train_ckpt out/gsplat_part1/ckpts/train_ckpt_120_rank0.pt
```
