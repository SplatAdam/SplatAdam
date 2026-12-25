"""Adapter for gsplat (`nerfstudio-project/gsplat`, `simple_trainer.py` + `DefaultStrategy`).

Minimal integration in `simple_trainer.py`:
    from splatadam.adapters import attach_gsplat
    ...
    self.splatadam = attach_gsplat(self.splats, self.optimizers, max_steps=cfg.max_steps, mode="fp32")
    ...
    self.splatadam.step(info=info, packed=cfg.packed, active_sh_degree=sh_degree_to_use)
    self.splatadam.zero_grad(set_to_none=True)

Design highlights:
  - Replaces `optimizers[name]` entries in-place with lightweight `GsplatOptimizerGroup` wrappers
    that subclass `torch.optim.Optimizer`, satisfy `DefaultStrategy.check_sanity(...)`, and work
    natively with `torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], ...)`.
  - All Gaussian groups share a single `SplatAdam` coordinator (single global step counter,
    single shared int32 clock, single pooled_v buffer in pooled mode). Even if caller loops
    `for opt in optimizers.values(): opt.step()`, the coordinator executes exactly ONCE per step!
  - Intercepts `gsplat.strategy.ops._update_param_with_optimizer` state dict edits cleanly:
    preserves `bfloat16` on `sr_bf16` SH `v` and `int32` on shared clocks across `duplicate`,
    `split`, `remove`, and `reset_opa` with ZERO modifications to `DefaultStrategy` or `ops.py`!
  - Supports dense grads, `packed=True` (with multi-camera duplicate ID deduplication & empty view),
    and `sparse_grad=True` (coalesced COO geometry grads + dense/visible SH & opacity).
  - Leaves `pose_optimizers`, `app_optimizers`, and `post_processing_optimizers` completely untouched.
"""

from __future__ import annotations

import random
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Set, Tuple

import torch
from torch.optim.optimizer import Optimizer

from ..optimizer import SplatAdam


_GSPLAT_ROLES = {
    "means": "geometry",
    "scales": "geometry",
    "quats": "geometry",
    "opacities": "opacity",
    "sh0": "sh_dc",
    "shN": "sh_rest",
}


class _GsplatParamStateProxy(dict):
    """Dict proxy bridging gsplat `ops._update_param_with_optimizer` to shared `SplatAdam` state.

    When `gsplat.strategy.ops` executes:
        param_state = optimizer.state[old_param]
        del optimizer.state[old_param]
        for k in param_state:
            if k != "step": param_state[k] = optimizer_fn(k, param_state[k])
        optimizer.param_groups[0]["params"] = [new_param]
        optimizer.state[new_param] = param_state

    This proxy:
      1. Exposes per-parameter moments AND (on designated owner groups only) virtual keys for
         the shared `int32` clock and shared `pooled_v` so `duplicate`/`split`/`remove` transform
         them with the exact same `optimizer_fn`!
      2. Re-casts any `torch.zeros(...)`-promoted tensors back to their exact dtypes
         (`bfloat16` for `sr_bf16` `exp_avg_sq`, `int32` for clocks, `float32` for `exp_avg`/`pooled_v`).
      3. Syncs `self._coordinator.state`, `_clocks`, and `_pooled_v` with zero dangling old keys!
    """

    _CLOCK_KEY = "_splatadam_shared_clock"
    _POOLED_KEY = "_splatadam_pooled_v"

    def __init__(
        self,
        coordinator: SplatAdam,
        group: dict,
        *,
        owns_clock: bool,
        owns_pooled_v: bool,
    ):
        super().__init__()
        self._coord = coordinator
        self._group = group
        self._owns_clock = owns_clock
        self._owns_pooled_v = owns_pooled_v

    def _build_view(self, param: torch.Tensor) -> dict:
        if param not in self._coord.state and self._group["attr_mode"] not in ("shrank_lazy", "shrank_dense"):
            self._coord._ensure_state(param, self._group)
        raw = self._coord.state.get(param, {})
        view = dict(raw)
        cg = self._group.get("clock_group")
        if self._owns_clock and cg is not None and cg in self._coord._clocks:
            view[self._CLOCK_KEY] = self._coord._clocks[cg]
        vg = self._group.get("v_pool_group")
        if self._owns_pooled_v and vg is not None and vg in self._coord._pooled_v:
            view[self._POOLED_KEY] = self._coord._pooled_v[vg]
        return view

    def __getitem__(self, param: torch.Tensor) -> dict:
        return self._build_view(param)

    def get(self, param: torch.Tensor, default=None):
        if param in self._coord.state or (self._group["params"] and self._group["params"][0] is param):
            return self._build_view(param)
        return default

    def __contains__(self, param: object) -> bool:
        return param in self._coord.state

    def __delitem__(self, param: torch.Tensor) -> None:
        self._coord.state.pop(param, None)
        self._coord._detached_params.discard(id(param))

    def __setitem__(self, param: torch.Tensor, value: dict) -> None:
        dev = param.device
        cg = self._group.get("clock_group")
        vg = self._group.get("v_pool_group")
        v_dt = torch.bfloat16 if self._group.get("v_dtype") == "bfloat16_sr" else torch.float32

        new_st: Dict[str, Any] = {}
        for k, v in value.items():
            if k == self._CLOCK_KEY:
                if cg is not None and isinstance(v, torch.Tensor):
                    self._coord._clocks[cg] = v.to(device=dev, dtype=torch.int32).contiguous()
                continue
            if k == self._POOLED_KEY:
                if vg is not None and isinstance(v, torch.Tensor):
                    self._coord._pooled_v[vg] = v.to(device=dev, dtype=torch.float32).contiguous()
                continue
            if not isinstance(v, torch.Tensor):
                new_st[k] = v
            elif k == "last_step":
                new_st[k] = v.to(device=dev, dtype=torch.int32).contiguous()
            elif k == "exp_avg_sq":
                new_st[k] = v.to(device=dev, dtype=v_dt).contiguous()
            elif k in ("exp_avg", "pooled_v"):
                new_st[k] = v.to(device=dev, dtype=torch.float32).contiguous()
            else:
                new_st[k] = v.to(device=dev).contiguous()

        self._coord.state[param] = new_st


class GsplatOptimizerGroup(Optimizer):
    """Per-parameter `torch.optim.Optimizer` facade backed by a shared `SplatAdam` coordinator.

    Satisfies `gsplat.strategy.DefaultStrategy.check_sanity` and `torch.optim.lr_scheduler.ExponentialLR`.
    """

    def __init__(
        self,
        name: str,
        handle: "GsplatAdapterHandle",
        group: dict,
        *,
        owns_clock: bool,
        owns_pooled_v: bool,
    ):
        self.name = name
        self._handle = handle
        self._coord = handle.optimizer
        self.defaults = dict(self._coord.defaults)
        # Share the EXACT same param_group dict object with coordinator so LR schedulers &
        # DefaultStrategy parameter replacement stay 100% synchronized!
        self.param_groups = [group]
        self.state = _GsplatParamStateProxy(
            self._coord, group, owns_clock=owns_clock, owns_pooled_v=owns_pooled_v
        )
        # Required by PyTorch Optimizer / LR scheduler hooks in PyTorch 2.0+
        self._optimizer_step_pre_hooks: Dict[int, Any] = {}
        self._optimizer_step_post_hooks: Dict[int, Any] = {}
        self._optimizer_state_dict_pre_hooks: Dict[int, Any] = {}
        self._optimizer_state_dict_post_hooks: Dict[int, Any] = {}
        self._optimizer_load_state_dict_pre_hooks: Dict[int, Any] = {}
        self._optimizer_load_state_dict_post_hooks: Dict[int, Any] = {}
        self._hook_for_profile_step = None
        self._step_count: int = 0

    def zero_grad(self, set_to_none: bool = True) -> None:
        # Only zero this parameter's grad AFTER coordinator step has flushed
        if self._handle._defer_zero_grad:
            self._handle._deferred_zero_keys.add(self.name)
            return
        for p in self.param_groups[0]["params"]:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.detach_()
                    p.grad.zero_()

    @torch.no_grad()
    def step(self, visibility: Optional[torch.Tensor] = None, closure=None):
        """Barrier-coordinated step: triggers the shared SplatAdam ONCE when all groups arrive."""
        return self._handle._group_step_barrier(self.name, visibility=visibility, closure=closure)

    def state_dict(self) -> dict:
        return {"group_name": self.name, "splatadam": self._coord.state_dict()}

    def load_state_dict(self, state_dict: dict) -> None:
        if "splatadam" in state_dict:
            self._coord.load_state_dict(state_dict["splatadam"])
        else:
            self._coord.load_state_dict(state_dict)


class GsplatAdapterHandle:
    """Coordinator handle returned by `attach_gsplat(...)`."""

    def __init__(
        self,
        splats: MutableMapping[str, torch.nn.Parameter],
        optimizers: MutableMapping[str, Optimizer],
        *,
        max_steps: int,
        means_lr_decay_ratio: float = 0.01,
        mode: str = "fp32",
        pooled_mode: str = "dc_unsold",
        geometry_only: bool = False,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-15,
        schedule_check: str = "strict",
        audit_visibility: bool = False,
        audit_on_miss: str = "warn",
        chunk_size: int = 262_144,
        sr_seed: int = 20250101,
    ):
        self.splats = splats
        self.optimizers = optimizers
        self.mode = mode
        self.managed_keys: List[str] = []
        self._barrier_seen: Set[str] = set()
        self._barrier_visibility: Optional[torch.Tensor] = None
        self._defer_zero_grad: bool = False
        self._deferred_zero_keys: Set[str] = set()

        gamma_means = (
            float(means_lr_decay_ratio) ** (1.0 / float(max_steps))
            if (max_steps > 0 and means_lr_decay_ratio > 0.0)
            else 1.0
        )

        pgs: List[dict] = []
        for name, opt in list(optimizers.items()):
            if name not in _GSPLAT_ROLES:
                continue
            role = _GSPLAT_ROLES[name]
            if geometry_only and role in ("sh_dc", "sh_rest"):
                continue
            if not opt.param_groups or len(opt.param_groups[0]["params"]) != 1:
                raise ValueError(
                    f"gsplat optimizer for {name!r} must have 1 param_group with 1 parameter."
                )
            p = opt.param_groups[0]["params"][0]
            g_lr = float(opt.param_groups[0]["lr"])
            g_betas = tuple(opt.param_groups[0].get("betas", betas))
            g_eps = float(opt.param_groups[0].get("eps", eps))
            entry: Dict[str, Any] = {
                "params": [p],
                "lr": g_lr,
                "betas": g_betas,
                "eps": g_eps,
                "name": name,
                "role": role,
            }
            if name == "means":
                entry["lr_decay"] = gamma_means
            pgs.append(entry)
            self.managed_keys.append(name)

        if not pgs:
            raise ValueError(
                f"No standard gsplat parameter keys ({sorted(_GSPLAT_ROLES)}) found in optimizers."
            )

        self.optimizer = SplatAdam(
            pgs,
            betas=betas,
            eps=eps,
            mode=mode,
            pooled_mode=pooled_mode,
            schedule_check=schedule_check,
            audit_visibility=audit_visibility,
            audit_on_miss=audit_on_miss,
            chunk_size=chunk_size,
            sr_seed=sr_seed,
        )
        # Ensure state buffers are allocated upfront so DefaultStrategy ops always see valid tensors
        self.optimizer.initialize_state()

        # Assign exact single owner for shared clock and shared pooled_v across DefaultStrategy ops
        clock_owner: Optional[str] = None
        pooled_owner: Optional[str] = None
        for g in self.optimizer.param_groups:
            if clock_owner is None and g.get("clock_group") is not None:
                clock_owner = g["name"]
            if pooled_owner is None and g.get("v_pool_group") is not None and g.get("is_pool_source", False):
                pooled_owner = g["name"]
        if pooled_owner is None:
            for g in self.optimizer.param_groups:
                if g.get("v_pool_group") is not None:
                    pooled_owner = g["name"]
                    break

        self._wrappers: Dict[str, GsplatOptimizerGroup] = {}
        for g in self.optimizer.param_groups:
            name = g["name"]
            w = GsplatOptimizerGroup(
                name=name,
                handle=self,
                group=g,
                owns_clock=(name == clock_owner),
                owns_pooled_v=(name == pooled_owner),
            )
            self._wrappers[name] = w
            optimizers[name] = w

    @staticmethod
    def extract_visibility_from_info(
        info: Mapping[str, Any],
        n_gaussians: int,
        device: torch.device,
        *,
        packed: bool = False,
    ) -> torch.Tensor:
        """Extract 1D visibility mask/indices from gsplat `rasterization(...)` info dict."""
        if packed:
            if "gaussian_ids" not in info:
                raise KeyError("packed=True requires 'gaussian_ids' in gsplat render info.")
            gs_ids = info["gaussian_ids"]
            if gs_ids.numel() == 0:
                return torch.empty(0, device=device, dtype=torch.long)
            return torch.unique(gs_ids.to(device=device, dtype=torch.long))
        if "radii" not in info:
            raise KeyError("packed=False requires 'radii' in gsplat render info.")
        radii = info["radii"]
        # gsplat >= 1.5 uses radii shape [C, N, 2]; older versions used [C, N]
        if radii.ndim == 3:
            vis = (radii > 0).all(dim=-1).any(dim=0)
        elif radii.ndim == 2:
            vis = (radii > 0).any(dim=0)
        elif radii.ndim == 1:
            vis = radii > 0
        else:
            raise ValueError(f"Unexpected gsplat info['radii'] shape: {tuple(radii.shape)}")
        if int(vis.shape[0]) != n_gaussians:
            raise ValueError(
                f"Extracted visibility length {vis.shape[0]} != number of Gaussians {n_gaussians}."
            )
        return vis.to(device=device)

    @torch.no_grad()
    def _group_step_barrier(
        self,
        group_name: str,
        *,
        visibility: Optional[torch.Tensor] = None,
        closure=None,
    ):
        """Coordinate `for opt in optimizers.values(): opt.step(); opt.zero_grad()` so global_step increments ONCE."""
        if visibility is not None:
            self._barrier_visibility = visibility
        self._barrier_seen.add(group_name)
        # Defer zero_grad until all managed groups have arrived so gradients remain intact for the joint step!
        self._defer_zero_grad = True
        if len(self._barrier_seen) < len(self.managed_keys):
            return None
        try:
            vis = self._barrier_visibility
            loss = self.optimizer.step(closure=closure, visibility=vis)
        finally:
            self._barrier_seen.clear()
            self._barrier_visibility = None
            self._defer_zero_grad = False
            # Flush deferred zero_grads now that the joint step has completed
            for k in list(self._deferred_zero_keys):
                self._wrappers[k].zero_grad(set_to_none=True)
            self._deferred_zero_keys.clear()
        return loss

    @torch.no_grad()
    def step(
        self,
        *,
        info: Optional[Mapping[str, Any]] = None,
        packed: bool = False,
        visibility: Optional[torch.Tensor] = None,
        active_sh_degree: Optional[int] = None,
        skip_zero_grad: Optional[bool] = None,
        audit: Optional[bool] = None,
    ):
        """Execute a single global SplatAdam step across all managed gsplat parameters."""
        # Also step any unmanaged keys in self.optimizers? No: caller steps unmanaged optimizers
        # (like features/colors in geometry_only mode) or we step them if they live in self.optimizers!
        vis = visibility
        if vis is None and info is not None:
            p0 = self.optimizer.param_groups[0]["params"][0]
            vis = self.extract_visibility_from_info(info, int(p0.shape[0]), p0.device, packed=packed)

        # In multi-camera packed/batch_size>1, Unsöld shortcut requires single-view rank-1 SH grad.
        # Check n_cameras if available in info.
        if (
            self.mode == "pooled"
            and self.optimizer.pooled_mode == "dc_unsold"
            and info is not None
            and int(info.get("n_cameras", 1)) > 1
        ):
            raise RuntimeError(
                f"SplatAdam mode='pooled' with pooled_mode='dc_unsold' assumes single-camera (n_cameras=1) "
                f"rank-1 SH gradients, but info['n_cameras']={info['n_cameras']}. "
                f"Pass pooled_mode='exact_active' to attach_gsplat(...) for multi-camera batches."
            )

        prev_step = self.optimizer.global_step
        loss = self.optimizer.step(
            visibility=vis,
            active_sh_degree=active_sh_degree,
            skip_zero_grad=skip_zero_grad,
            indices_unique=packed,  # extract_visibility_from_info already ran torch.unique
            audit=audit,
        )
        if self.optimizer.global_step > prev_step:
            for w in self._wrappers.values():
                w._step_count += 1
                w._opt_called = True
        # Step any unmanaged Gaussian keys left in self.optimizers (e.g., features/colors in app_opt=True)
        for k, opt in self.optimizers.items():
            if k not in self._wrappers:
                opt.step()
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.optimizer.zero_grad(set_to_none=set_to_none)
        for k, opt in self.optimizers.items():
            if k not in self._wrappers:
                opt.zero_grad(set_to_none=set_to_none)

    @property
    def global_step(self) -> int:
        return self.optimizer.global_step

    def state_dict(self) -> dict:
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict: dict) -> None:
        self.optimizer.load_state_dict(state_dict)
        for w in self._wrappers.values():
            w._step_count = int(self.optimizer.global_step)
            w._opt_called = w._step_count > 0

    def capture_training_state(
        self,
        *,
        step: int,
        schedulers: Optional[Sequence[Any]] = None,
        strategy_state: Optional[Mapping[str, Any]] = None,
        extra_modules: Optional[Mapping[str, torch.nn.Module]] = None,
        extra_optimizers: Optional[Mapping[str, Sequence[Optimizer]]] = None,
        sampler_state: Optional[Dict[str, Any]] = None,
        include_host_rng: bool = True,
    ) -> Dict[str, Any]:
        """Capture a complete single-GPU training checkpoint at the end of iteration `step`.

        Call AFTER `splatadam.step()`, `zero_grad()`, `schedulers.step()`, and
        `strategy.step_post_backward()`. The saved checkpoint stores `next_step = step + 1`
        so resuming starts cleanly at `range(next_step, max_steps)` without skipping or
        repeating an update.
        """
        st_strategy: Dict[str, Any] = {}
        if strategy_state is not None:
            for k, v in strategy_state.items():
                if isinstance(v, torch.Tensor):
                    st_strategy[k] = v.detach().cpu().clone()
                else:
                    st_strategy[k] = v

        ckpt: Dict[str, Any] = {
            "format": "splatadam_gsplat_train_ckpt_v1",
            "completed_step": int(step),
            "next_step": int(step) + 1,
            "splats": {k: v.detach().cpu().clone() for k, v in self.splats.items()},
            "splatadam": self.optimizer.state_dict(),
            "unmanaged_optimizers": {
                k: opt.state_dict() for k, opt in self.optimizers.items() if k not in self._wrappers
            },
            "schedulers": [s.state_dict() for s in schedulers] if schedulers is not None else [],
            "strategy_state": st_strategy,
            "extra_modules": (
                {k: m.state_dict() for k, m in extra_modules.items()}
                if extra_modules is not None
                else {}
            ),
            "extra_optimizers": (
                {k: [o.state_dict() for o in opts] for k, opts in extra_optimizers.items()}
                if extra_optimizers is not None
                else {}
            ),
            "sampler_state": sampler_state,
        }
        if include_host_rng:
            host_rng: Dict[str, Any] = {
                "python": random.getstate(),
                "torch_cpu": torch.get_rng_state().clone(),
            }
            if torch.cuda.is_available():
                host_rng["torch_cuda_all"] = [s.clone() for s in torch.cuda.get_rng_state_all()]
            try:
                import numpy as np

                host_rng["numpy"] = np.random.get_state()
            except Exception:
                pass
            ckpt["host_rng"] = host_rng
        return ckpt

    def restore_training_state(
        self,
        ckpt: Mapping[str, Any],
        *,
        schedulers: Optional[Sequence[Any]] = None,
        strategy_state: Optional[MutableMapping[str, Any]] = None,
        extra_modules: Optional[Mapping[str, torch.nn.Module]] = None,
        extra_optimizers: Optional[Mapping[str, Sequence[Optimizer]]] = None,
        restore_host_rng: bool = True,
    ) -> int:
        """Restore a full single-GPU training checkpoint into live `(splats, optimizers, strategy)`.

        Safely handles variable-length `splats` (after densification/pruning), preserves exact
        `is` Parameter identity across `splats`, `optimizers`, and `SplatAdam`, restores exact
        dtypes (`bfloat16` / `int32` / `float32`), SR RNG, schedulers, strategy buffers, and host
        RNG states, and returns `next_step` (`completed_step + 1`).
        """
        if not isinstance(ckpt, Mapping) or ckpt.get("format") != "splatadam_gsplat_train_ckpt_v1":
            raise ValueError(
                "Checkpoint is not a SplatAdam gsplat training checkpoint "
                "(expected format='splatadam_gsplat_train_ckpt_v1'). Upstream gsplat `--ckpt` files "
                "contain only evaluation weights and cannot resume optimizer/strategy state."
            )

        saved_splats = ckpt["splats"]
        # Determine target device from existing splats
        first_p = next(iter(self.splats.values()))
        dev = first_p.device

        # 1. Replace every Parameter in splats with the saved (possibly resized) tensor and
        #    rebind the exact same Parameter instance in optimizers & SplatAdam.param_groups!
        new_params: Dict[str, torch.nn.Parameter] = {}
        for k, saved_t in saved_splats.items():
            if k not in self.splats:
                raise KeyError(f"Checkpoint contains unexpected splat key {k!r}.")
            new_p = torch.nn.Parameter(saved_t.to(device=dev).clone().requires_grad_(True))
            self.splats[k] = new_p
            new_params[k] = new_p

        # Update SplatAdam param_groups (shared dict objects with GsplatOptimizerGroup wrappers!)
        self.optimizer.state.clear()
        for g in self.optimizer.param_groups:
            name = g["name"]
            if name not in new_params:
                raise KeyError(f"Managed group {name!r} missing from checkpoint splats.")
            g["params"] = [new_params[name]]

        # Update unmanaged optimizers if present (e.g., features/colors in app_opt=True)
        unmanaged_sds = ckpt.get("unmanaged_optimizers", {})
        for k, opt in self.optimizers.items():
            if k in self._wrappers:
                continue
            if k in new_params and opt.param_groups:
                opt.state.clear()
                opt.param_groups[0]["params"] = [new_params[k]]
            if k in unmanaged_sds:
                opt.load_state_dict(unmanaged_sds[k])

        # 2. Load SplatAdam state (moments, int32 clocks, pooled_v, global_step, sr_rng, schedules)
        self.optimizer.load_state_dict(ckpt["splatadam"])
        for w in self._wrappers.values():
            w._step_count = int(self.optimizer.global_step)
            w._opt_called = w._step_count > 0

        # 3. Verify exact Parameter object identity across splats, optimizers, and coordinator!
        for gi, g in enumerate(self.optimizer.param_groups):
            name = g["name"]
            p_splat = self.splats[name]
            p_coord = g["params"][0]
            p_wrap = self._wrappers[name].param_groups[0]["params"][0]
            if not (p_splat is p_coord and p_splat is p_wrap):
                raise RuntimeError(
                    f"Parameter identity mismatch after restore for {name!r}: "
                    f"splats={id(p_splat)}, coord={id(p_coord)}, wrapper={id(p_wrap)}."
                )

        # 4. Restore LR schedulers
        if schedulers is not None:
            saved_scheds = ckpt.get("schedulers", [])
            if len(saved_scheds) != len(schedulers):
                raise ValueError(
                    f"Scheduler count mismatch: live={len(schedulers)}, checkpoint={len(saved_scheds)}."
                )
            for s, sd in zip(schedulers, saved_scheds):
                s.load_state_dict(sd)

        # 5. Restore strategy_state in-place and validate variable-length buffers match N_ckpt
        n_ckpt = int(next(iter(new_params.values())).shape[0])
        if strategy_state is not None:
            saved_ss = ckpt.get("strategy_state", {})
            strategy_state.clear()
            for k, v in saved_ss.items():
                if isinstance(v, torch.Tensor):
                    t_rest = v.to(device=dev).clone()
                    if t_rest.ndim >= 1 and k in ("grad2d", "count", "radii") and int(t_rest.shape[0]) != n_ckpt:
                        raise ValueError(
                            f"Strategy state {k!r} length {t_rest.shape[0]} != restored N={n_ckpt}."
                        )
                    strategy_state[k] = t_rest
                else:
                    strategy_state[k] = v

        # 6. Restore optional extra modules and optimizers (pose/app/bil_grid)
        if extra_modules is not None:
            saved_mods = ckpt.get("extra_modules", {})
            for k, m in extra_modules.items():
                if k in saved_mods:
                    m.load_state_dict(saved_mods[k])
        if extra_optimizers is not None:
            saved_eopts = ckpt.get("extra_optimizers", {})
            for k, opts in extra_optimizers.items():
                if k in saved_eopts:
                    for o, sd in zip(opts, saved_eopts[k]):
                        o.load_state_dict(sd)

        # 7. Restore host RNG states (Python, NumPy, PyTorch CPU & CUDA)
        if restore_host_rng and "host_rng" in ckpt:
            hr = ckpt["host_rng"]
            if "python" in hr:
                random.setstate(hr["python"])
            if "numpy" in hr:
                try:
                    import numpy as np

                    np.random.set_state(hr["numpy"])
                except Exception:
                    pass
            if "torch_cpu" in hr:
                torch.set_rng_state(hr["torch_cpu"].to(device="cpu", dtype=torch.uint8))
            if "torch_cuda_all" in hr and torch.cuda.is_available():
                saved_cuda = [s.to(device="cpu", dtype=torch.uint8) for s in hr["torch_cuda_all"]]
                if len(saved_cuda) == torch.cuda.device_count():
                    torch.cuda.set_rng_state_all(saved_cuda)
                elif saved_cuda:
                    torch.cuda.set_rng_state(saved_cuda[0])

        self.last_restored_sampler_state = ckpt.get("sampler_state")
        return int(ckpt["next_step"])

    def state_bytes_per_gaussian(self, n_gauss: Optional[int] = None) -> float:
        return self.optimizer.state_bytes_per_gaussian(n_gauss)


class ResumableCameraSampler:
    """Deterministic, checkpoint-resumable batch sampler for single-GPU gsplat DataLoader.

    Tracks exact epoch permutation, RNG state, and consumed step cursor on the main thread
    (immune to DataLoader multi-worker prefetch skew) so process-exit resume draws the exact
    next camera batch as an uninterrupted training run.
    """

    def __init__(
        self,
        dataset_len: int,
        batch_size: int = 1,
        *,
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.dataset_len = int(dataset_len)
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self._gen = torch.Generator(device="cpu")
        self._gen.manual_seed(self.seed)
        self.epoch = 0
        self.cursor = 0
        self.order: List[int] = self._new_order()

    def _new_order(self) -> List[int]:
        if self.shuffle:
            return torch.randperm(self.dataset_len, generator=self._gen).tolist()
        return list(range(self.dataset_len))

    def next_indices(self) -> List[int]:
        """Return the next `batch_size` dataset indices and advance the cursor."""
        if self.cursor >= self.dataset_len:
            self.epoch += 1
            self.cursor = 0
            self.order = self._new_order()
        end = min(self.cursor + self.batch_size, self.dataset_len)
        batch = self.order[self.cursor:end]
        self.cursor = end
        # Wrap seamlessly if batch_size > 1 hits tail shorter than batch_size
        while len(batch) < self.batch_size:
            self.epoch += 1
            self.cursor = 0
            self.order = self._new_order()
            need = self.batch_size - len(batch)
            take = min(need, self.dataset_len)
            batch.extend(self.order[:take])
            self.cursor = take
        return batch

    def state_dict(self) -> Dict[str, Any]:
        return {
            "dataset_len": self.dataset_len,
            "batch_size": self.batch_size,
            "shuffle": self.shuffle,
            "seed": self.seed,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "order": list(self.order),
            "gen_state": self._gen.get_state().clone(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if int(state["dataset_len"]) != self.dataset_len:
            raise ValueError(
                f"Sampler dataset_len mismatch: live={self.dataset_len}, ckpt={state['dataset_len']}."
            )
        self.batch_size = int(state["batch_size"])
        self.shuffle = bool(state["shuffle"])
        self.seed = int(state["seed"])
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        self.order = [int(i) for i in state["order"]]
        self._gen.set_state(state["gen_state"].to(device="cpu", dtype=torch.uint8))


def attach_gsplat(
    splats: MutableMapping[str, torch.nn.Parameter],
    optimizers: MutableMapping[str, Optimizer],
    *,
    max_steps: int = 30_000,
    means_lr_decay_ratio: float = 0.01,
    mode: str = "fp32",
    pooled_mode: str = "dc_unsold",
    geometry_only: bool = False,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-15,
    schedule_check: str = "strict",
    audit_visibility: bool = False,
    audit_on_miss: str = "warn",
    chunk_size: int = 262_144,
    sr_seed: int = 20250101,
) -> GsplatAdapterHandle:
    """Attach SplatAdam to a gsplat `(splats, optimizers)` pair in-place.

    Replaces managed entries in `optimizers` (`means`, `scales`, `quats`, `opacities`, `sh0`, `shN`)
    with `GsplatOptimizerGroup` wrappers backed by a single `SplatAdam` coordinator.
    Non-Gaussian optimizers (`pose_optimizers`, `app_optimizers`, `post_processing_optimizers`) and
    unmanaged keys (e.g. `features`/`colors` when `app_opt=True`) remain on their original optimizers.
    """
    return GsplatAdapterHandle(
        splats,
        optimizers,
        max_steps=max_steps,
        means_lr_decay_ratio=means_lr_decay_ratio,
        mode=mode,
        pooled_mode=pooled_mode,
        geometry_only=geometry_only,
        betas=betas,
        eps=eps,
        schedule_check=schedule_check,
        audit_visibility=audit_visibility,
        audit_on_miss=audit_on_miss,
        chunk_size=chunk_size,
        sr_seed=sr_seed,
    )
