# SplatAdam Architecture & Troubleshooting

## 1. Two-Layer Package Design

- **Core layer (`splatadam.optimizer.SplatAdam`)**: Pure-PyTorch `torch.optim.Optimizer` implementing all three dynamical regimes (`z_geom`, `dense`, `lazy_v` / `shrank_lazy`), schedule potential precomputation (`splatadam.schedules`), isolated-RNG IEEE-754 stochastic rounding (`splatadam.rounding`), visibility normalization, sparse COO gradient coalescing, audit mode, row lifecycle migration, and dtype-preserving checkpoint serialization.
- **Adapter layer (`splatadam.adapters`)**: Thin, lazily-imported integration wrappers (`attach_3dgs`, `attach_2dgs`, `attach_gsplat`) that bind to a single host model/optimizer instance without global class monkey-patching and share the exact same core optimizer.

## 2. Dynamical Decomposition

1. **Unbounded Geometry (`z_geom`, e.g., `xyz`, `scaling`, `rotation`)**:
   - Stored and rendered directly in equilibrium coordinates $z_t = x_t - F_t m_t / (\sqrt{v_t} + \epsilon)$.
   - Backward potential $F_T = 0$, $F_{t-1} = r(\eta_t b_t + F_t)$ with $r = \beta_1 / \sqrt{\beta_2}$ and $b_t = \sqrt{1 - \beta_2^t}/(1 - \beta_1^t)$ is precomputed once on CPU per schedule.
   - Zero dark-step drift: when $g_t = 0$, $z_t = z_{t-1}$ identically. No pre-forward recovery or `flush()` is needed.
2. **Absorbing-Boundary Opacity (`dense`)**:
   - Exact $O(N)$ Dense Adam on the 1-channel opacity scalar ($8\text{ B/G}$), preserving `step` count across `reset_opacity` so post-reset impulses do not cross the $0.005$ pruning threshold.
3. **Spherical Harmonics (`lazy_v` / `shrank_lazy`)**:
   - Removes first moment $m$ while retaining exact wall-clock variance decay $v_t = \beta_2^{\Delta+1} v_a + (1-\beta_2) g_t^2$.
   - `mode="fp32"` stores per-coefficient FP32 $v$ (284 B/G total on 59ch 3DGS).
   - `mode="sr_bf16"` computes in FP32 and writes back BF16 using unbiased IEEE-754 stochastic rounding driven by an isolated `torch.Generator` (188 B/G total).
   - `mode="pooled"` stores one shared FP32 scalar $\bar{v}$ per Gaussian across SH bands (96 B/G total). Default `pooled_mode="dc_unsold"` uses Unsöld's theorem (`mean(g_dc^2)`); `pooled_mode="exact_active"` computes the exact active-channel mean square for multi-camera or non-standard SH setups.

## 3. Shared Clocks, Densify-Before-Step & Serialization Safety

- **Shared clock isolation**: Co-updated sparse groups share a single `(N,) int32` timestamp buffer (`4 B/G`). If any member group has `grad is None` or a different active row set on a given step, SplatAdam automatically detaches that parameter's clock by cloning the current timestamps into per-parameter `state[p]["last_step"]` so no group's clock is prematurely advanced.
- **Densify-before-step no-op**: Official 3DGS and 2DGS run `densify_and_prune` between `loss.backward()` and `optimizer.step()`, replacing all parameters with fresh `nn.Parameter`s whose `.grad` is `None` while the pre-densify `visibility_filter` still has the old length. When all managed parameters have `grad is None`, `SplatAdam.step()` returns without advancing `global_step` or touching the stale mask.
- **Dtype preservation on `load_state_dict()`**: PyTorch's base `Optimizer.load_state_dict()` casts floating-point and integer state tensors to `param.dtype` (`float32`). `SplatAdam.load_state_dict()` overrides this to strictly preserve `torch.bfloat16` on `sr_bf16` SH `exp_avg_sq` and `torch.int32` on timestamps, and restores the isolated SR RNG state.

## 4. Common Errors & Troubleshooting

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `ValueError: Checkpoint does not contain 'splatadam_meta'` | Passed a raw `torch.optim.Adam` checkpoint to `SplatAdam.load_state_dict()`. | Load only model weights/PLY and construct a fresh `SplatAdam` optimizer. |
| `RuntimeError: External LR change detected for z_geom group` | An external scheduler changed a geometry group's LR without matching the registered schedule. | Pass `lr_schedule`, `lr_fn` + `total_steps`, `ScheduleSpec`, or `lr_decay` (or set `schedule_check="warn"` if intentional). |
| `ValueError: Unrecognized parameter role/name` | A non-Gaussian parameter (e.g. exposure, pose, MLP) was included in `SplatAdam`. | Keep non-Gaussian parameters on their original optimizer, or assign explicit `role`. |
| `RuntimeError: Mode 'sr_bf16' requires bfloat16 support` | Target CUDA GPU does not support BF16. | Use `mode="fp32"` or `mode="pooled"`. |
| `RuntimeError: pooled_mode='dc_unsold' assumes single-camera` | Multi-camera batch (`n_cameras > 1`) breaks single-view rank-1 SH Unsöld identity. | Pass `pooled_mode="exact_active"` and `active_sh_degree`. |
