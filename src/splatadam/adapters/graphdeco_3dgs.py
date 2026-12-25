"""Adapter for Graphdeco official 3D Gaussian Splatting (`graphdeco-inria/gaussian-splatting`).

Minimal integration in `train.py` (3 lines):
    from splatadam.adapters import attach_3dgs
    ...
    gaussians.training_setup(opt)
    zopt = attach_3dgs(gaussians, opt, mode="fp32")
    ...
    zopt.step(visibility=visibility_filter)

Preserves `gaussians.exposure_optimizer` on its native `torch.optim.Adam`, handles
densify/split/prune/opacity_reset without dummy state placeholders, and survives
`gaussians.restore(model_params, opt)` across checkpoint resumption.
"""

from __future__ import annotations

from typing import Any, Tuple

from ._graphdeco_common import _GraphdecoSplatAdam


class Graphdeco3DGSHandle(_GraphdecoSplatAdam):
    """SplatAdam optimizer attached to an official Graphdeco 3DGS `GaussianModel`."""


def attach_3dgs(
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
) -> Graphdeco3DGSHandle:
    """Attach SplatAdam to an official Graphdeco 3DGS `GaussianModel` instance.

    Call immediately after `gaussians.training_setup(opt)` and BEFORE `gaussians.restore(...)`.
    Returns the live `SplatAdam` optimizer (`gaussians.optimizer is zopt`).
    """
    return Graphdeco3DGSHandle(
        gaussians,
        opt,
        framework="graphdeco_3dgs",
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
