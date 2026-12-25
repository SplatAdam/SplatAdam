"""Adapter for Official 2D Gaussian Splatting (`hbb1/2d-gaussian-splatting`).

Minimal integration in `train.py` (3 lines):
    from splatadam.adapters import attach_2dgs
    ...
    gaussians.training_setup(opt)
    zopt = attach_2dgs(gaussians, opt, mode="fp32")
    ...
    zopt.step(visibility=visibility_filter)

Handles 2D surfel scaling shape `(N, 2)` (58 channels for degree-3 SH) dynamically without
hardcoding 3DGS's 59 channels, preserves normal consistency and depth distortion losses,
and supports optional compact-gradient stepping via `step_compact(...)`.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import torch

from ._graphdeco_common import _GraphdecoSplatAdam


class Official2DGSHandle(_GraphdecoSplatAdam):
    """SplatAdam optimizer attached to an official 2DGS `GaussianModel`."""

    @torch.no_grad()
    def step_compact(
        self,
        visible_indices: torch.Tensor,
        compact_grads_by_name: Mapping[str, Optional[torch.Tensor]],
        *,
        active_mask: Optional[torch.Tensor] = None,
        skip_zero_grad: Optional[bool] = None,
        active_sh_degree: Optional[int] = None,
    ):
        """Optional compact-gradient fast path for custom 2DGS renderers returning `(M, ...)` grads."""
        c_grads: Dict[torch.Tensor, Optional[torch.Tensor]] = {}
        for g in self.param_groups:
            name = g.get("name")
            if name in compact_grads_by_name and g["params"]:
                c_grads[g["params"][0]] = compact_grads_by_name[name]
        return self.step(
            visible_indices=visible_indices,
            compact_grads=c_grads,
            active_mask_from_param=active_mask,
            skip_zero_grad=skip_zero_grad,
            active_sh_degree=active_sh_degree,
        )


def attach_2dgs(
    gaussians: Any,
    opt: Any,
    *,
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
) -> Official2DGSHandle:
    """Attach SplatAdam to an official 2DGS `GaussianModel` instance.

    Call immediately after `gaussians.training_setup(opt)` and BEFORE `gaussians.restore(...)`.
    Returns the live `SplatAdam` optimizer (`gaussians.optimizer is zopt`).
    """
    return Official2DGSHandle(
        gaussians,
        opt,
        framework="official_2dgs",
        mode=mode,
        pooled_mode=pooled_mode,
        geometry_only=geometry_only,
        skip_occluded=skip_occluded,
        betas=betas,
        eps=eps,
        schedule_check=schedule_check,
        audit_visibility=audit_visibility,
        audit_on_miss=audit_on_miss,
        chunk_size=chunk_size,
        sr_seed=sr_seed,
    )
