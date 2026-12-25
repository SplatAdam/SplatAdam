"""Schedule & backward coasting potential utilities for SplatAdam.

Implements the exact backward coasting potential recurrence:
    r = beta1 / sqrt(beta2)
    b_t = sqrt(1 - beta2^t) / (1 - beta1^t)
    F_T = 0
    F_{t-1} = r * (eta_t * b_t + F_t)

Supports:
  1. Constant learning rate (infinite-horizon cached scalar table or finite horizon).
  2. Pure exponential decay eta_{t+1} = gamma * eta_t (infinite-horizon cached table
     matching the original research implementation, or exact finite-horizon).
  3. Official 3DGS / 2DGS log-linear exponential schedule with optional sinusoidal delay
     (`expon_lr_schedule`, matching `get_expon_lr_func`).
  4. Arbitrary explicit finite sequence `lr_schedule = [eta_1, ..., eta_T]`.
  5. Arbitrary deterministic callable `lr_fn(step)` evaluated over a finite horizon `total_steps`.

All tables are computed in float64 on CPU and cached/reused across steps with zero
per-Gaussian duplication and zero GPU-CPU synchronization in the hot loop.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple


# Cache for infinite-horizon exponential / constant schedules:
# key = (beta1, beta2, round(lr_decay, 12), max_age) -> (phi_table, inv_sqrt_bc2_table)
_INFINITE_PHI_CACHE: Dict[Tuple[float, float, float, int], Tuple[List[float], List[float]]] = {}


def get_infinite_decay_tables(
    beta1: float,
    beta2: float,
    lr_decay: float = 1.0,
    max_age: int = 8192,
) -> Tuple[List[float], List[float]]:
    """Precompute infinite-horizon potential ratio phi[t] and 1/sqrt(1-beta2^t).

    For an exponential schedule eta_{t+1} = gamma * eta_t (gamma = lr_decay):
        F_t = eta_t * gamma * G_t
        G_{t-1} = r * (b_t + gamma * G_t),  G_inf = r / (1 - r * gamma)
        phi_t = b_t + gamma * G_t
        eta_t * b_t + F_t = eta_t * phi_t
        F_{t-1} = r * eta_t * phi_t

    Returns 1-indexed CPU float lists of length `max_age + 1` (index 0 unused).
    """
    b1 = float(beta1)
    b2 = float(beta2)
    gamma = float(lr_decay)
    if not (0.0 <= b1 < 1.0) or not (0.0 < b2 < 1.0):
        raise ValueError(f"Invalid betas: ({b1}, {b2}); expected 0 <= beta1 < 1 and 0 < beta2 < 1.")
    if gamma <= 0.0:
        raise ValueError(f"lr_decay must be positive, got {gamma}.")
    r = b1 / math.sqrt(b2)
    if r * gamma >= 1.0:
        raise ValueError(
            f"Infinite-horizon potential diverges when (beta1 / sqrt(beta2)) * lr_decay >= 1 "
            f"(got r={r:.6f}, lr_decay={gamma:.6f}, product={r * gamma:.6f}). "
            f"Use a finite lr_schedule instead."
        )

    key = (b1, b2, round(gamma, 12), int(max_age))
    cached = _INFINITE_PHI_CACHE.get(key)
    if cached is not None:
        return cached

    G = [0.0] * (max_age + 2)
    G[max_age + 1] = r / max(1.0 - r * gamma, 1e-12)
    b_arr = [1.0] * (max_age + 2)
    inv_sqrt_bc2 = [1.0] * (max_age + 1)

    for a in range(1, max_age + 2):
        bc1 = 1.0 - (b1 ** a) if a <= 400 else 1.0
        bc2 = 1.0 - (b2 ** a)
        s_bc2 = math.sqrt(max(bc2, 1e-30))
        b_arr[a] = s_bc2 / max(bc1, 1e-30)
        if a <= max_age:
            inv_sqrt_bc2[a] = 1.0 / s_bc2

    for a in range(max_age + 1, 0, -1):
        G[a - 1] = r * (b_arr[a] + gamma * G[a])

    phi = [0.0] * (max_age + 1)
    for a in range(1, max_age + 1):
        phi[a] = b_arr[a] + gamma * G[a]

    _INFINITE_PHI_CACHE[key] = (phi, inv_sqrt_bc2)
    return phi, inv_sqrt_bc2


def precompute_schedule_potentials(
    lrs: Sequence[float],
    beta1: float = 0.9,
    beta2: float = 0.999,
) -> Tuple[List[float], List[float], List[float]]:
    """Compute exact finite-horizon backward potentials for an arbitrary LR sequence.

    Args:
        lrs: 0-indexed sequence [eta_1, eta_2, ..., eta_T] of length T >= 1,
             where lrs[t - 1] is the learning rate applied at global optimization step t.
        beta1: First-moment decay factor.
        beta2: Second-moment decay factor.

    Returns:
        step_scale: 1-indexed list of length T+1 where step_scale[t] = eta_t * b_t + F_t.
        inv_sqrt_bc2: 1-indexed list of length T+1 where inv_sqrt_bc2[t] = 1 / sqrt(1 - beta2^t).
        F: 1-indexed list of length T+1 where F[T] = 0 and F[t-1] = r * step_scale[t].
    """
    T = len(lrs)
    if T <= 0:
        raise ValueError("lr_schedule must be a non-empty sequence of non-negative floats.")
    b1 = float(beta1)
    b2 = float(beta2)
    if not (0.0 <= b1 < 1.0) or not (0.0 < b2 < 1.0):
        raise ValueError(f"Invalid betas: ({b1}, {b2}).")

    r = b1 / math.sqrt(b2)
    b = [1.0] * (T + 1)
    isbc2 = [1.0] * (T + 1)
    for t in range(1, T + 1):
        bc1 = 1.0 - (b1 ** t) if t <= 400 else 1.0
        bc2 = 1.0 - (b2 ** t)
        s_bc2 = math.sqrt(max(bc2, 1e-30))
        b[t] = s_bc2 / max(bc1, 1e-30)
        isbc2[t] = 1.0 / s_bc2

    F = [0.0] * (T + 1)
    step_scale = [0.0] * (T + 1)
    for t in range(T, 0, -1):
        eta = float(lrs[t - 1])
        if eta < 0.0 or not math.isfinite(eta):
            raise ValueError(f"lr_schedule[{t - 1}] must be finite and >= 0, got {eta}.")
        sc = eta * b[t] + F[t]
        step_scale[t] = sc
        F[t - 1] = r * sc

    return step_scale, isbc2, F


def eval_expon_lr_func(
    step: int,
    lr_init: float,
    lr_final: float,
    lr_delay_steps: int = 0,
    lr_delay_mult: float = 1.0,
    max_steps: int = 1_000_000,
) -> float:
    """Exact replica of official 3DGS/2DGS `get_expon_lr_func` (Plenoxels schedule)."""
    if step < 0 or (lr_init == 0.0 and lr_final == 0.0):
        return 0.0
    if lr_delay_steps > 0:
        delay_rate = lr_delay_mult + (1.0 - lr_delay_mult) * math.sin(
            0.5 * math.pi * min(max(step / float(lr_delay_steps), 0.0), 1.0)
        )
    else:
        delay_rate = 1.0
    t = min(max(step / float(max_steps), 0.0), 1.0)
    log_lerp = math.exp(math.log(lr_init) * (1.0 - t) + math.log(lr_final) * t)
    return float(delay_rate * log_lerp)


def build_expon_lr_schedule(
    total_steps: int,
    lr_init: float,
    lr_final: float,
    lr_delay_steps: int = 0,
    lr_delay_mult: float = 1.0,
    max_steps: Optional[int] = None,
    start_step: int = 1,
) -> List[float]:
    """Generate the exact 1-step-per-entry LR list for official 3DGS / 2DGS training.

    Args:
        total_steps: Total number of optimizer steps T.
        lr_init: Initial learning rate (already scaled by spatial_lr_scale if applicable).
        lr_final: Final learning rate (already scaled by spatial_lr_scale if applicable).
        lr_delay_steps: Optional sinusoidal delay warmup steps.
        lr_delay_mult: Delay multiplier at step 0.
        max_steps: Horizon parameter of `get_expon_lr_func` (defaults to `total_steps`).
        start_step: Step index passed to `get_expon_lr_func` on the first optimizer step
                    (1 for official 3DGS/2DGS where `iteration` starts at 1; 0 for 0-based).
    """
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}.")
    ms = int(max_steps) if max_steps is not None else int(total_steps)
    return [
        eval_expon_lr_func(
            step=start_step + i,
            lr_init=lr_init,
            lr_final=lr_final,
            lr_delay_steps=lr_delay_steps,
            lr_delay_mult=lr_delay_mult,
            max_steps=ms,
        )
        for i in range(int(total_steps))
    ]


def build_callable_lr_schedule(
    lr_fn: Callable[[int], float],
    total_steps: int,
    start_step: int = 1,
) -> List[float]:
    """Evaluate a deterministic LR callable `lr_fn(step)` for `total_steps` steps."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}.")
    return [float(lr_fn(start_step + i)) for i in range(int(total_steps))]


@dataclass(frozen=True)
class ScheduleSpec:
    """Serializable schedule descriptor for checkpointing and schedule validation.

    Supported kinds:
      - `"constant"`: Constant LR equal to `lr_init`.
      - `"exponential"`: Infinite-horizon exponential decay eta_t = lr_init * lr_decay^(t - 1).
      - `"expon_3dgs"`: Finite-horizon official 3DGS/2DGS `get_expon_lr_func` schedule.
      - `"explicit"`: Arbitrary finite sequence `lrs` of length T.
    """

    kind: str
    lr_init: float = 0.0
    lr_final: float = 0.0
    lr_decay: float = 1.0
    lr_delay_steps: int = 0
    lr_delay_mult: float = 1.0
    max_steps: int = 0
    total_steps: int = 0
    start_step: int = 1
    lrs: Optional[Tuple[float, ...]] = None

    def to_dict(self) -> dict:
        d = {
            "kind": self.kind,
            "lr_init": float(self.lr_init),
            "lr_final": float(self.lr_final),
            "lr_decay": float(self.lr_decay),
            "lr_delay_steps": int(self.lr_delay_steps),
            "lr_delay_mult": float(self.lr_delay_mult),
            "max_steps": int(self.max_steps),
            "total_steps": int(self.total_steps),
            "start_step": int(self.start_step),
        }
        if self.lrs is not None:
            d["lrs"] = list(self.lrs)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ScheduleSpec":
        lrs = tuple(float(x) for x in d["lrs"]) if d.get("lrs") is not None else None
        return cls(
            kind=str(d["kind"]),
            lr_init=float(d.get("lr_init", 0.0)),
            lr_final=float(d.get("lr_final", 0.0)),
            lr_decay=float(d.get("lr_decay", 1.0)),
            lr_delay_steps=int(d.get("lr_delay_steps", 0)),
            lr_delay_mult=float(d.get("lr_delay_mult", 1.0)),
            max_steps=int(d.get("max_steps", 0)),
            total_steps=int(d.get("total_steps", 0)),
            start_step=int(d.get("start_step", 1)),
            lrs=lrs,
        )

    def resolve_lrs(self) -> Optional[List[float]]:
        """Return finite LR list if finite-horizon, else None (infinite-horizon)."""
        if self.kind == "explicit":
            if not self.lrs:
                raise ValueError("ScheduleSpec(kind='explicit') requires non-empty lrs.")
            return list(self.lrs)
        if self.kind == "expon_3dgs":
            return build_expon_lr_schedule(
                total_steps=self.total_steps,
                lr_init=self.lr_init,
                lr_final=self.lr_final,
                lr_delay_steps=self.lr_delay_steps,
                lr_delay_mult=self.lr_delay_mult,
                max_steps=self.max_steps or self.total_steps,
                start_step=self.start_step,
            )
        return None
