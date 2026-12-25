"""Shared instance-level adapter utilities for Graphdeco 3DGS and Official 2DGS GaussianModel."""

from __future__ import annotations

import math
import types
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn

from ..optimizer import SplatAdam
from ..schedules import ScheduleSpec


_STANDARD_GRAPHDECO_ROLES = {
    "xyz": "geometry",
    "scaling": "geometry",
    "rotation": "geometry",
    "opacity": "opacity",
    "f_dc": "sh_dc",
    "f_rest": "sh_rest",
}


def _extract_graphdeco_groups(
    gaussians: Any,
    opt: Any,
    *,
    geometry_only: bool = False,
) -> Tuple[List[dict], List[dict]]:
    """Read existing optimizer param_groups from `gaussians.optimizer` and build SplatAdam groups.

    Preserves host learning rates, `spatial_lr_scale`, `position_lr_delay_steps/mult`,
    `position_lr_max_steps`, and SH DC vs rest LR ratio without hardcoding channel counts.
    Returns `(splatadam_groups, external_groups)`.
    """
    if getattr(gaussians, "optimizer", None) is None:
        raise RuntimeError(
            "gaussians.optimizer is None. Call `gaussians.training_setup(opt)` BEFORE calling attach_3dgs/attach_2dgs."
        )

    spatial_scale = float(getattr(gaussians, "spatial_lr_scale", 1.0))
    pos_lr_init = float(getattr(opt, "position_lr_init", 1.6e-4)) * spatial_scale
    pos_lr_final = float(getattr(opt, "position_lr_final", 1.6e-6)) * spatial_scale
    pos_max_steps = int(getattr(opt, "position_lr_max_steps", getattr(opt, "iterations", 30_000)))
    total_iters = int(getattr(opt, "iterations", pos_max_steps))
    delay_steps = int(getattr(opt, "position_lr_delay_steps", 0))
    delay_mult = float(getattr(opt, "position_lr_delay_mult", 0.01))

    splat_groups: List[dict] = []
    external_groups: List[dict] = []

    for g in gaussians.optimizer.param_groups:
        name = g.get("name")
        if name not in _STANDARD_GRAPHDECO_ROLES:
            external_groups.append(g)
            continue
        role = _STANDARD_GRAPHDECO_ROLES[name]
        if geometry_only and role in ("sh_dc", "sh_rest"):
            external_groups.append(g)
            continue

        entry: Dict[str, Any] = {
            "params": list(g["params"]),
            "lr": float(g["lr"]),
            "name": name,
            "role": role,
        }
        if name == "xyz":
            if delay_steps > 0:
                entry["schedule_spec"] = ScheduleSpec(
                    kind="expon_3dgs",
                    lr_init=pos_lr_init,
                    lr_final=pos_lr_final,
                    lr_delay_steps=delay_steps,
                    lr_delay_mult=delay_mult,
                    max_steps=max(pos_max_steps, 1),
                    total_steps=max(total_iters, 1),
                    start_step=1,
                )
            elif pos_lr_init > 0.0 and pos_lr_final > 0.0 and pos_max_steps > 0:
                entry["lr_decay"] = (pos_lr_final / pos_lr_init) ** (1.0 / float(pos_max_steps))
            else:
                entry["lr_decay"] = 1.0
        splat_groups.append(entry)

    if not splat_groups:
        raise ValueError("Could not find standard Gaussian parameter groups on gaussians.optimizer.")
    return splat_groups, external_groups


class _GraphdecoSplatAdam(SplatAdam):
    """SplatAdam subclass bound to a single Graphdeco 3DGS / 2DGS `GaussianModel` instance.

    Supports:
      - `zopt.step(visibility=visibility_filter)` with optional occlusion skipping on visible rows
      - `gaussians.restore(model_params, opt)` rebuilding groups in-place on the SAME `zopt` object
      - `zopt.detach()` cleanly restoring the instance's original methods
    """

    def __init__(
        self,
        gaussians: Any,
        opt: Any,
        *,
        framework: str,
        mode: str = "fp32",
        pooled_mode: str = "dc_unsold",
        geometry_only: bool = False,
        skip_occluded: bool = True,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-15,
        schedule_check: str = "strict",
        audit_visibility: bool = False,
        audit_on_miss: str = "warn",
        chunk_size: int = 262_144,
        sr_seed: int = 20250101,
    ):
        self._gaussians = gaussians
        self._opt_args = opt
        self._framework = framework
        self._geometry_only = bool(geometry_only)
        self._skip_occluded = bool(skip_occluded)
        self._orig_methods: Dict[str, Any] = {}
        self._attached = False

        splat_groups, external_groups = _extract_graphdeco_groups(
            gaussians, opt, geometry_only=self._geometry_only
        )
        if external_groups:
            ext_names = [g.get("name", "<unnamed>") for g in external_groups]
            if not self._geometry_only:
                raise ValueError(
                    f"Unsupported non-Gaussian parameter groups found on gaussians.optimizer: {ext_names}. "
                    f"Keep non-Gaussian parameters (e.g., exposure, camera poses, MLPs) on a separate optimizer, "
                    f"or pass geometry_only=True if you manage appearance externally."
                )
            self.external_optimizer: Optional[torch.optim.Optimizer] = torch.optim.Adam(
                external_groups, lr=0.0, betas=betas, eps=eps
            )
        else:
            self.external_optimizer = None

        super().__init__(
            splat_groups,
            lr=0.0,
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
        self._bind_instance_methods()

    def _bind_instance_methods(self) -> None:
        g_model = self._gaussians
        if self._attached:
            return
        for mname in (
            "replace_tensor_to_optimizer",
            "_prune_optimizer",
            "cat_tensors_to_optimizer",
            "training_setup",
        ):
            self._orig_methods[mname] = getattr(g_model, mname)

        zopt = self

        def _replace_tensor_to_optimizer(model_self, tensor, name):
            optimizable_tensors = {}
            for group in zopt.param_groups:
                if group.get("name") == name:
                    old_p = group["params"][0]
                    new_p = nn.Parameter(tensor.requires_grad_(True))
                    zopt.replace_param(old_p, new_p, reset_state=True, keep_step=True)
                    optimizable_tensors[name] = new_p
            if zopt.external_optimizer is not None:
                for group in zopt.external_optimizer.param_groups:
                    if group.get("name") == name:
                        old_p = group["params"][0]
                        st = zopt.external_optimizer.state.pop(old_p, None)
                        new_p = nn.Parameter(tensor.requires_grad_(True))
                        group["params"][0] = new_p
                        if st is not None:
                            if "exp_avg" in st:
                                st["exp_avg"] = torch.zeros_like(tensor)
                            if "exp_avg_sq" in st:
                                st["exp_avg_sq"] = torch.zeros_like(tensor)
                            zopt.external_optimizer.state[new_p] = st
                        optimizable_tensors[name] = new_p
            return optimizable_tensors

        def _prune_optimizer(model_self, mask):
            optimizable_tensors = {}
            pairs = []
            for group in zopt.param_groups:
                old_p = group["params"][0]
                new_p = nn.Parameter(old_p[mask].requires_grad_(True))
                pairs.append((old_p, new_p))
                optimizable_tensors[group["name"]] = new_p
            zopt.prune_rows(pairs, mask)

            if zopt.external_optimizer is not None:
                for group in zopt.external_optimizer.param_groups:
                    old_p = group["params"][0]
                    st = zopt.external_optimizer.state.pop(old_p, None)
                    new_p = nn.Parameter(old_p[mask].requires_grad_(True))
                    group["params"][0] = new_p
                    if st is not None:
                        if "exp_avg" in st:
                            st["exp_avg"] = st["exp_avg"][mask]
                        if "exp_avg_sq" in st:
                            st["exp_avg_sq"] = st["exp_avg_sq"][mask]
                        zopt.external_optimizer.state[new_p] = st
                    optimizable_tensors[group["name"]] = new_p
            return optimizable_tensors

        def _cat_tensors_to_optimizer(model_self, tensors_dict):
            optimizable_tensors = {}
            pairs = []
            n_add: Optional[int] = None
            for group in zopt.param_groups:
                assert len(group["params"]) == 1
                name = group["name"]
                ext = tensors_dict[name]
                if n_add is None:
                    n_add = int(ext.shape[0])
                old_p = group["params"][0]
                new_p = nn.Parameter(torch.cat((old_p, ext), dim=0).requires_grad_(True))
                pairs.append((old_p, new_p))
                optimizable_tensors[name] = new_p
            zopt.append_rows(pairs, 0 if n_add is None else n_add)

            if zopt.external_optimizer is not None:
                for group in zopt.external_optimizer.param_groups:
                    name = group["name"]
                    ext = tensors_dict[name]
                    old_p = group["params"][0]
                    st = zopt.external_optimizer.state.pop(old_p, None)
                    new_p = nn.Parameter(torch.cat((old_p, ext), dim=0).requires_grad_(True))
                    group["params"][0] = new_p
                    if st is not None:
                        if "exp_avg" in st:
                            st["exp_avg"] = torch.cat((st["exp_avg"], torch.zeros_like(ext)), dim=0)
                        if "exp_avg_sq" in st:
                            st["exp_avg_sq"] = torch.cat((st["exp_avg_sq"], torch.zeros_like(ext)), dim=0)
                        zopt.external_optimizer.state[new_p] = st
                    optimizable_tensors[name] = new_p
            return optimizable_tensors

        def _training_setup(model_self, training_args):
            # Call original training_setup so host initializes xyz_gradient_accum, denom,
            # xyz_scheduler_args, exposure_optimizer (3DGS), etc.
            zopt._orig_methods["training_setup"](training_args)
            zopt._opt_args = training_args
            # Rebind the SAME zopt instance in-place so `zopt is gaussians.optimizer` stays True across restore()!
            splat_groups, external_groups = _extract_graphdeco_groups(
                model_self, training_args, geometry_only=zopt._geometry_only
            )
            zopt._rebind_groups_inplace(splat_groups, external_groups)
            model_self.optimizer = zopt

        g_model.replace_tensor_to_optimizer = types.MethodType(_replace_tensor_to_optimizer, g_model)
        g_model._prune_optimizer = types.MethodType(_prune_optimizer, g_model)
        g_model.cat_tensors_to_optimizer = types.MethodType(_cat_tensors_to_optimizer, g_model)
        g_model.training_setup = types.MethodType(_training_setup, g_model)
        g_model.optimizer = self
        self._attached = True

    def _rebind_groups_inplace(self, splat_groups: List[dict], external_groups: List[dict]) -> None:
        """Re-initialize param_groups & internal state in-place when `gaussians.restore()` calls `training_setup`."""
        self.state.clear()
        self._clocks.clear()
        self._pooled_v.clear()
        self._sched_tables.clear()
        self._prev_applied_lr.clear()
        self._schedule_specs.clear()
        self._detached_params.clear()
        self.global_step = 0

        # Build a temporary SplatAdam to reuse exact role/schedule resolution logic, then transplant.
        fresh = SplatAdam(
            splat_groups,
            lr=0.0,
            betas=self.defaults["betas"],
            eps=self.defaults["eps"],
            mode=self.mode,
            pooled_mode=self.pooled_mode,
            infer_roles=self.infer_roles,
            schedule_check=self.schedule_check,
            skip_zero_grad=self.default_skip_zero_grad,
            audit_visibility=self.audit_visibility,
            audit_on_miss=self.audit_on_miss,
            chunk_size=self.defaults["chunk_size"],
            max_age=self.defaults["max_age"],
            sr_seed=self._sr_pool.base_seed,
        )
        self.param_groups = fresh.param_groups
        self._sched_tables = fresh._sched_tables
        self._schedule_specs = fresh._schedule_specs
        if external_groups:
            self.external_optimizer = torch.optim.Adam(
                external_groups, lr=0.0, betas=self.defaults["betas"], eps=self.defaults["eps"]
            )
        else:
            self.external_optimizer = None

    def detach(self) -> None:
        """Restore original instance methods on `gaussians` (reverts to vanilla GaussianModel)."""
        if not self._attached:
            return
        for mname in self._orig_methods:
            if mname in self._gaussians.__dict__:
                del self._gaussians.__dict__[mname]
        self._orig_methods.clear()
        self._attached = False

    def zero_grad(self, set_to_none: bool = True) -> None:
        super().zero_grad(set_to_none=set_to_none)
        if self.external_optimizer is not None:
            self.external_optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(
        self,
        closure=None,
        *,
        visibility: Optional[torch.Tensor] = None,
        visible_indices: Optional[torch.Tensor] = None,
        visible_mask: Optional[torch.Tensor] = None,
        compact_grads: Optional[Dict[torch.Tensor, Optional[torch.Tensor]]] = None,
        active_mask_from_param: Optional[torch.Tensor] = None,
        skip_zero_grad: Optional[bool] = None,
        active_sh_degree: Optional[int] = None,
        indices_unique: bool = False,
        validate_indices: bool = False,
        audit: Optional[bool] = None,
    ):
        if active_sh_degree is None:
            active_sh_degree = getattr(self._gaussians, "active_sh_degree", None)

        # Cheap lossless occlusion skip on visible rows (checks only low-dim geometry + DC, NEVER full N x 48 SH!)
        do_skip = self._skip_occluded if skip_zero_grad is None else bool(skip_zero_grad)
        eff_vis = visibility
        eff_vis_idx = visible_indices
        eff_vis_mask = visible_mask
        eff_act_mask = active_mask_from_param

        if (
            do_skip
            and compact_grads is None
            and active_mask_from_param is None
            and not (self.audit_visibility if audit is None else bool(audit))
        ):
            g_xyz = getattr(self._gaussians, "_xyz", None)
            if g_xyz is not None and g_xyz.grad is not None and not g_xyz.grad.is_sparse:
                N = int(g_xyz.shape[0])
                raw_vis = visibility if visibility is not None else (visible_mask if visible_mask is not None else visible_indices)
                if raw_vis is not None:
                    # Handle both 1D (N,) bool masks (2DGS / classic 3DGS) and 2D (M, 1) int indices
                    # returned by `(radii > 0).nonzero()` in newer Graphdeco 3DGS.
                    rv = raw_vis.squeeze(1) if (raw_vis.ndim == 2 and raw_vis.shape[1] == 1) else raw_vis
                    if rv.dtype == torch.bool and rv.ndim == 1 and int(rv.shape[0]) == N:
                        vis_i = torch.nonzero(rv.to(device=g_xyz.device), as_tuple=False).squeeze(-1)
                    elif rv.dtype != torch.bool and rv.ndim == 1:
                        vis_i = torch.unique(rv.to(device=g_xyz.device, dtype=torch.long))
                    else:
                        vis_i = None
                    if vis_i is not None and vis_i.numel() > 0:
                        nz = g_xyz.grad.index_select(0, vis_i).abs().sum(dim=-1) > 0.0
                        for attr_name in ("_scaling", "_rotation", "_features_dc"):
                            pa = getattr(self._gaussians, attr_name, None)
                            if pa is not None and pa.grad is not None and pa.shape[0] == N:
                                nz = nz | (pa.grad.index_select(0, vis_i).abs().reshape(vis_i.shape[0], -1).sum(dim=-1) > 0.0)
                        eff_vis = None
                        eff_vis_mask = None
                        eff_vis_idx = vis_i
                        eff_act_mask = nz
                        indices_unique = True

        loss = super().step(
            closure=closure,
            visibility=eff_vis,
            visible_indices=eff_vis_idx,
            visible_mask=eff_vis_mask,
            compact_grads=compact_grads,
            active_mask_from_param=eff_act_mask,
            skip_zero_grad=do_skip,
            active_sh_degree=active_sh_degree,
            indices_unique=indices_unique,
            validate_indices=validate_indices,
            audit=audit,
        )
        if self.external_optimizer is not None:
            self.external_optimizer.step()
        return loss
