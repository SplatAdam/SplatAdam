"""SplatAdam: Equilibrium-coordinate zero-drift sparse Adam for Gaussian Splatting."""

from .optimizer import AuditReport, SplatAdam
from .rounding import check_bf16_support, fp32_to_bf16_sr
from .schedules import (
    ScheduleSpec,
    build_callable_lr_schedule,
    build_expon_lr_schedule,
    eval_expon_lr_func,
    get_infinite_decay_tables,
    precompute_schedule_potentials,
)

__version__ = "0.1.0"

__all__ = [
    "AuditReport",
    "ScheduleSpec",
    "SplatAdam",
    "__version__",
    "build_callable_lr_schedule",
    "build_expon_lr_schedule",
    "check_bf16_support",
    "eval_expon_lr_func",
    "fp32_to_bf16_sr",
    "get_infinite_decay_tables",
    "precompute_schedule_potentials",
]
