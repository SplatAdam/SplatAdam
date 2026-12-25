"""Core SplatAdam optimizer (100% Pure PyTorch, zero custom CUDA extensions).

Implements the three dynamical regimes of Gaussian Splatting optimization:
  1. Unbounded continuous geometry (`attr_mode="z_geom"`):
     Equilibrium-coordinate zero-drift sparse Adam in O(M) active primitives.
  2. Absorbing-boundary opacity (`attr_mode="dense"`):
     Exact O(N) Dense Adam preserving reset and pruning parity.
  3. View-dependent spherical harmonics (`attr_mode="lazy_v"` or `"shrank_lazy"`):
     Momentum-free wall-clock lazy second-moment update in O(M) with three modes:
       - `mode="fp32"` (default): per-coefficient FP32 v (284 B/G on 59ch 3DGS)
       - `mode="sr_bf16"`: per-coefficient BF16 v with IEEE-754 stochastic rounding (188 B/G)
       - `mode="pooled"`: SHrank-style shared scalar FP32 v per Gaussian (96 B/G)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import warnings
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import torch
from torch.optim.optimizer import Optimizer

from .rounding import SRGeneratorPool, check_bf16_support, fp32_to_bf16_sr
from .schedules import (
    ScheduleSpec,
    build_callable_lr_schedule,
    get_infinite_decay_tables,
    precompute_schedule_potentials,
)


SPLATADAM_STATE_VERSION = 1

VALID_MODES = ("fp32", "sr_bf16", "pooled")
VALID_ATTR_MODES = ("z_geom", "dense", "lazy_v", "shrank_lazy", "shrank_dense")
VALID_V_DTYPES = ("float32", "bfloat16_sr")
VALID_POOLED_MODES = ("dc_unsold", "exact_active")
VALID_SCHEDULE_CHECKS = ("strict", "warn", "ignore")

_GEOM_ROLES = frozenset({"geometry", "geom", "z_geom", "xyz", "means", "scaling", "scales", "rotation", "quats"})
_OPACITY_ROLES = frozenset({"opacity", "opacities", "dense"})
_SH_UNIFIED_ROLES = frozenset({"sh", "shs", "appearance"})
_SH_DC_ROLES = frozenset({"sh_dc", "f_dc", "sh0"})
_SH_REST_ROLES = frozenset({"sh_rest", "f_rest", "shN"})


@dataclass
class AuditReport:
    """Visibility audit record for a single parameter in one optimizer step."""

    step: int
    group_name: str
    attr_mode: str
    candidate_rows: int
    true_nonzero_rows: int
    missed_rows: int
    max_missed_abs_grad: float
    zero_grad_candidate_rows: int


def _resolve_role_to_config(
    role: Optional[str],
    group_name: Optional[str],
    top_mode: str,
    explicit_attr_mode: Optional[str],
    explicit_v_dtype: Optional[str],
    explicit_clock_group: Any,
    explicit_v_pool_group: Any,
    explicit_is_pool_source: Optional[bool],
    infer_roles: bool,
) -> Tuple[str, str, Optional[str], Optional[str], bool]:
    """Resolve user-provided role/name/mode into concrete internal group attributes."""
    if explicit_attr_mode is not None:
        attr_mode = str(explicit_attr_mode)
        if attr_mode not in VALID_ATTR_MODES:
            raise ValueError(
                f"Unknown attr_mode={attr_mode!r}. Expected one of {VALID_ATTR_MODES}."
            )
        v_dtype = explicit_v_dtype
        if v_dtype is None:
            v_dtype = "bfloat16_sr" if (attr_mode == "lazy_v" and top_mode == "sr_bf16") else "float32"
        if v_dtype not in VALID_V_DTYPES:
            raise ValueError(f"Unknown v_dtype={v_dtype!r}. Expected one of {VALID_V_DTYPES}.")
        if attr_mode != "lazy_v" and v_dtype == "bfloat16_sr":
            raise ValueError(
                f"v_dtype='bfloat16_sr' is only supported for attr_mode='lazy_v' (got attr_mode={attr_mode!r})."
            )
        cg = explicit_clock_group
        if cg is _UNSET:
            cg = "default" if attr_mode in ("z_geom", "lazy_v", "shrank_lazy") else None
        vg = explicit_v_pool_group
        if vg is _UNSET:
            vg = "sh" if attr_mode in ("shrank_lazy", "shrank_dense") else None
        is_src = True if explicit_is_pool_source is None else bool(explicit_is_pool_source)
        return attr_mode, v_dtype, cg, vg, is_src

    key = role
    if key is None and infer_roles and group_name is not None:
        key = group_name

    if key is None:
        raise ValueError(
            "Each parameter group must specify 'role' (e.g. 'geometry', 'opacity', 'sh', 'sh_dc', 'sh_rest'), "
            "'attr_mode' ('z_geom', 'dense', 'lazy_v', 'shrank_lazy'), or a standard 'name' "
            "('xyz', 'means', 'scaling', 'scales', 'rotation', 'quats', 'opacity', 'opacities', "
            "'f_dc', 'sh0', 'f_rest', 'shN', 'shs'). Non-Gaussian parameters (e.g. exposure, camera poses, "
            "appearance MLPs) should remain on their original optimizer."
        )

    key_str = str(key)
    if key_str in _GEOM_ROLES:
        attr_mode = "z_geom"
        v_dtype = "float32"
        cg = "default" if explicit_clock_group is _UNSET else explicit_clock_group
        vg = None if explicit_v_pool_group is _UNSET else explicit_v_pool_group
        is_src = False if explicit_is_pool_source is None else bool(explicit_is_pool_source)
    elif key_str in _OPACITY_ROLES:
        attr_mode = "dense"
        v_dtype = "float32"
        cg = None if explicit_clock_group is _UNSET else explicit_clock_group
        vg = None if explicit_v_pool_group is _UNSET else explicit_v_pool_group
        is_src = False if explicit_is_pool_source is None else bool(explicit_is_pool_source)
    elif key_str in _SH_UNIFIED_ROLES or key_str in _SH_DC_ROLES or key_str in _SH_REST_ROLES:
        if top_mode == "pooled":
            attr_mode = "shrank_lazy"
            v_dtype = "float32"
            vg = "sh" if explicit_v_pool_group is _UNSET else explicit_v_pool_group
            default_src = key_str not in _SH_REST_ROLES
            is_src = default_src if explicit_is_pool_source is None else bool(explicit_is_pool_source)
        elif top_mode == "sr_bf16":
            attr_mode = "lazy_v"
            v_dtype = "bfloat16_sr" if explicit_v_dtype is None else explicit_v_dtype
            vg = None if explicit_v_pool_group is _UNSET else explicit_v_pool_group
            is_src = False if explicit_is_pool_source is None else bool(explicit_is_pool_source)
        else:  # fp32
            attr_mode = "lazy_v"
            v_dtype = "float32" if explicit_v_dtype is None else explicit_v_dtype
            vg = None if explicit_v_pool_group is _UNSET else explicit_v_pool_group
            is_src = False if explicit_is_pool_source is None else bool(explicit_is_pool_source)
        cg = "default" if explicit_clock_group is _UNSET else explicit_clock_group
    else:
        raise ValueError(
            f"Unrecognized parameter role/name {key_str!r}. Valid roles are: "
            f"geometry ({sorted(_GEOM_ROLES)}), opacity ({sorted(_OPACITY_ROLES)}), "
            f"SH ({sorted(_SH_UNIFIED_ROLES | _SH_DC_ROLES | _SH_REST_ROLES)}). "
            f"Non-Gaussian parameters such as exposure, camera poses, or MLPs should be kept on "
            f"a separate optimizer rather than passed to SplatAdam."
        )

    if explicit_v_dtype is not None:
        if explicit_v_dtype not in VALID_V_DTYPES:
            raise ValueError(f"Unknown v_dtype={explicit_v_dtype!r}. Expected one of {VALID_V_DTYPES}.")
        if attr_mode != "lazy_v" and explicit_v_dtype == "bfloat16_sr":
            raise ValueError(
                f"v_dtype='bfloat16_sr' is only supported for per-coefficient SH ('lazy_v'), "
                f"not role={key_str!r} (attr_mode={attr_mode!r})."
            )
        v_dtype = explicit_v_dtype

    return attr_mode, v_dtype, cg, vg, is_src


_UNSET = object()


class SplatAdam(Optimizer):
    """Equilibrium-coordinate zero-drift sparse Adam optimizer for Gaussian Splatting.

    Args:
        params: Iterable of parameter group dicts (recommended, with `role` or standard `name`).
        lr: Default learning rate.
        betas: Adam momentum coefficients `(beta1, beta2)`. Default `(0.9, 0.999)`.
        eps: Numerical stability term. Default `1e-15` (standard 3DGS/2DGS).
        mode: Preset mode for SH/appearance state:
            - `"fp32"` (default): Equilibrium z-geom + dense opacity + per-coeff FP32 lazy-v SH (284 B/G on 59ch).
            - `"sr_bf16"`: Equilibrium z-geom + dense opacity + per-coeff SR-BF16 lazy-v SH (188 B/G on 59ch).
            - `"pooled"`: Equilibrium z-geom + dense opacity + SHrank pooled scalar lazy-v SH (96 B/G on 59ch).
        pooled_mode: For `mode="pooled"`, `"dc_unsold"` (default, exact under single-view standard SH basis
            via Unsöld's theorem: `mean(g_dc^2)`) or `"exact_active"` (computes exact mean squared gradient
            across all active SH channels; required for multi-camera accumulation, non-standard SH bases, or
            extra SH regularizers).
        infer_roles: If True, infers parameter roles from standard group names (`xyz`, `means`, `scaling`,
            `scales`, `rotation`, `quats`, `opacity`, `opacities`, `f_dc`, `sh0`, `f_rest`, `shN`, `shs`).
        schedule_check: `"strict"` (default), `"warn"`, or `"ignore"`. Verifies that external callers do not
            silently mutate `group["lr"]` in conflict with the precomputed equilibrium potential `F_t`.
        skip_zero_grad: Default behavior for skipping exact zero-gradient rows on sparse groups.
        audit_visibility: If True, compares candidate visibility against true non-zero gradients on every step
            and records `AuditReport` entries in `self.last_audit`.
        audit_on_miss: `"warn"` (default), `"raise"`, or `"record"` when `audit_visibility=True` detects
            non-zero gradients outside the candidate visibility set.
        chunk_size: Row tile size for wide tensors (D >= 8) to bound temporary VRAM.
        max_age: Precomputed table size for infinite-horizon exponential/constant schedules.
        sr_seed: Dedicated RNG seed for IEEE-754 stochastic rounding (`mode="sr_bf16"`). Isolated from host RNG.
        weight_decay: Must be 0.0 (coupled weight decay violates zero-gradient invariance).
        amsgrad: Must be False.
        maximize: Must be False.
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-15,
        mode: str = "fp32",
        pooled_mode: str = "dc_unsold",
        infer_roles: bool = True,
        schedule_check: str = "strict",
        skip_zero_grad: bool = True,
        audit_visibility: bool = False,
        audit_on_miss: str = "warn",
        chunk_size: int = 262_144,
        max_age: int = 8192,
        sr_seed: int = 20250101,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
        maximize: bool = False,
    ):
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode={mode!r}. Expected one of {VALID_MODES}.")
        if pooled_mode not in VALID_POOLED_MODES:
            raise ValueError(f"Unknown pooled_mode={pooled_mode!r}. Expected one of {VALID_POOLED_MODES}.")
        if schedule_check not in VALID_SCHEDULE_CHECKS:
            raise ValueError(
                f"Unknown schedule_check={schedule_check!r}. Expected one of {VALID_SCHEDULE_CHECKS}."
            )
        if audit_on_miss not in ("warn", "raise", "record"):
            raise ValueError(f"Unknown audit_on_miss={audit_on_miss!r}. Expected 'warn', 'raise', or 'record'.")
        if weight_decay != 0.0:
            raise ValueError(
                "weight_decay != 0 is not supported by SplatAdam because coupled weight decay produces "
                "non-zero updates on invisible Gaussians and breaks zero-drift invariance."
            )
        if amsgrad:
            raise ValueError("amsgrad=True is not supported by SplatAdam.")
        if maximize:
            raise ValueError("maximize=True is not supported by SplatAdam.")
        b1, b2 = float(betas[0]), float(betas[1])
        if not (0.0 <= b1 < 1.0) or not (0.0 < b2 < 1.0):
            raise ValueError(f"Invalid betas={betas}; expected 0 <= beta1 < 1 and 0 < beta2 < 1.")
        if eps < 0.0:
            raise ValueError(f"Invalid eps={eps}; expected eps >= 0.")

        self.mode: str = str(mode)
        self.pooled_mode: str = str(pooled_mode)
        self.infer_roles: bool = bool(infer_roles)
        self.schedule_check: str = str(schedule_check)
        self.default_skip_zero_grad: bool = bool(skip_zero_grad)
        self.audit_visibility: bool = bool(audit_visibility)
        self.audit_on_miss: str = str(audit_on_miss)
        self.last_audit: List[AuditReport] = []

        defaults = dict(
            lr=float(lr),
            betas=(b1, b2),
            eps=float(eps),
            role=None,
            attr_mode=None,
            v_dtype=None,
            lr_decay=1.0,
            lr_schedule=None,
            lr_fn=None,
            total_steps=None,
            start_step=1,
            schedule_spec=None,
            clock_group=_UNSET,
            v_pool_group=_UNSET,
            is_pool_source=None,
            allow_shared_mask=True,
            lr_col_scales=None,
            clamp_min=None,
            clamp_max=None,
            chunk_size=int(chunk_size),
            max_age=int(max_age),
            weight_decay=0.0,
            amsgrad=False,
            maximize=False,
        )
        super().__init__(params, defaults)

        self.global_step: int = 0
        self._clocks: Dict[str, torch.Tensor] = {}
        self._pooled_v: Dict[str, torch.Tensor] = {}
        self._sr_pool = SRGeneratorPool(seed=sr_seed)
        # Per-group schedule tables (finite horizon): gi -> (step_scale, isbc2, lrs_list)
        self._sched_tables: Dict[int, Tuple[List[float], List[float], List[float]]] = {}
        # Track previous applied LR per group for strict schedule verification
        self._prev_applied_lr: Dict[int, float] = {}
        # Store serializable ScheduleSpec per group
        self._schedule_specs: Dict[int, ScheduleSpec] = {}
        # Remember original clock_group intent & handle automatic isolation if active sets diverge
        self._detached_params: Set[int] = set()

        for gi, g in enumerate(self.param_groups):
            if g.get("weight_decay", 0.0) != 0.0:
                raise ValueError(f"Param group {gi} ({g.get('name')!r}): weight_decay != 0 is unsupported.")
            if g.get("amsgrad", False):
                raise ValueError(f"Param group {gi} ({g.get('name')!r}): amsgrad=True is unsupported.")
            if g.get("maximize", False):
                raise ValueError(f"Param group {gi} ({g.get('name')!r}): maximize=True is unsupported.")

            attr_mode, v_dtype, cg, vg, is_src = _resolve_role_to_config(
                role=g.get("role"),
                group_name=g.get("name"),
                top_mode=self.mode,
                explicit_attr_mode=g.get("attr_mode"),
                explicit_v_dtype=g.get("v_dtype"),
                explicit_clock_group=g.get("clock_group", _UNSET),
                explicit_v_pool_group=g.get("v_pool_group", _UNSET),
                explicit_is_pool_source=g.get("is_pool_source"),
                infer_roles=self.infer_roles,
            )
            g["attr_mode"] = attr_mode
            g["v_dtype"] = v_dtype
            g["clock_group"] = cg
            g["v_pool_group"] = vg
            g["is_pool_source"] = is_src

            # Validate BF16 hardware/backend support upfront for sr_bf16 groups
            if v_dtype == "bfloat16_sr":
                for p in g["params"]:
                    check_bf16_support(p.device)

            # Resolve schedule for group
            self._init_group_schedule(gi, g)

    def _init_group_schedule(self, gi: int, g: dict) -> None:
        gb1, gb2 = float(g["betas"][0]), float(g["betas"][1])
        spec = g.get("schedule_spec")
        sched = g.get("lr_schedule")
        lr_fn = g.get("lr_fn")

        lrs: Optional[List[float]] = None
        if spec is not None:
            if isinstance(spec, dict):
                spec = ScheduleSpec.from_dict(spec)
            if not isinstance(spec, ScheduleSpec):
                raise TypeError(f"schedule_spec must be ScheduleSpec or dict, got {type(spec).__name__}.")
            lrs = spec.resolve_lrs()
            if spec.kind == "exponential":
                g["lr_decay"] = float(spec.lr_decay)
            self._schedule_specs[gi] = spec
        elif sched is not None:
            lrs = [float(x) for x in sched]
            self._schedule_specs[gi] = ScheduleSpec(kind="explicit", lrs=tuple(lrs), total_steps=len(lrs))
        elif lr_fn is not None:
            total_steps = g.get("total_steps")
            if total_steps is None or int(total_steps) <= 0:
                raise ValueError(
                    f"Param group {gi} ({g.get('name')!r}): 'lr_fn' requires a positive 'total_steps' "
                    f"to precompute backward potentials F_t."
                )
            start_step = int(g.get("start_step", 1))
            lrs = build_callable_lr_schedule(lr_fn, int(total_steps), start_step=start_step)
            self._schedule_specs[gi] = ScheduleSpec(kind="explicit", lrs=tuple(lrs), total_steps=len(lrs))
        else:
            lr_decay = float(g.get("lr_decay", 1.0))
            if abs(lr_decay - 1.0) > 1e-12:
                self._schedule_specs[gi] = ScheduleSpec(
                    kind="exponential", lr_init=float(g["lr"]), lr_decay=lr_decay
                )
            else:
                self._schedule_specs[gi] = ScheduleSpec(kind="constant", lr_init=float(g["lr"]), lr_decay=1.0)

        # Remove non-picklable callable from param_groups after precomputation
        g["lr_fn"] = None
        g["lr_schedule"] = None
        g["schedule_spec"] = None

        if lrs is not None:
            step_scale, isbc2, _ = precompute_schedule_potentials(lrs, gb1, gb2)
            self._sched_tables[gi] = (step_scale, isbc2, lrs)
        elif g["attr_mode"] == "z_geom":
            # Validate infinite-horizon table upfront so invalid lr_decay fails immediately
            get_infinite_decay_tables(gb1, gb2, float(g["lr_decay"]), max_age=int(g["max_age"]))

    def set_group_schedule(
        self,
        group_idx_or_name: Union[int, str],
        *,
        lr_schedule: Optional[Sequence[float]] = None,
        lr_fn: Optional[Callable[[int], float]] = None,
        total_steps: Optional[int] = None,
        start_step: int = 1,
        schedule_spec: Optional[ScheduleSpec] = None,
        lr_decay: Optional[float] = None,
    ) -> None:
        """Register or replace the known LR schedule for a parameter group."""
        gi = self._find_group_index(group_idx_or_name)
        g = self.param_groups[gi]
        if lr_decay is not None:
            g["lr_decay"] = float(lr_decay)
        g["lr_schedule"] = lr_schedule
        g["lr_fn"] = lr_fn
        g["total_steps"] = total_steps
        g["start_step"] = start_step
        g["schedule_spec"] = schedule_spec
        self._sched_tables.pop(gi, None)
        self._prev_applied_lr.pop(gi, None)
        self._init_group_schedule(gi, g)

    def _find_group_index(self, key: Union[int, str]) -> int:
        if isinstance(key, int):
            if 0 <= key < len(self.param_groups):
                return key
            raise IndexError(f"Group index {key} out of range [0, {len(self.param_groups)}).")
        for gi, g in enumerate(self.param_groups):
            if g.get("name") == key:
                return gi
        raise KeyError(f"No parameter group named {key!r}.")

    # ------------------------------------------------------------------
    # State management & memory accounting
    # ------------------------------------------------------------------
    def _param_uses_shared_clock(self, p: torch.Tensor, cgroup: Optional[str]) -> bool:
        return cgroup is not None and id(p) not in self._detached_params

    def _get_clock(self, p: torch.Tensor, cgroup: Optional[str]) -> torch.Tensor:
        if self._param_uses_shared_clock(p, cgroup):
            assert cgroup is not None
            clk = self._clocks.get(cgroup)
            if clk is None or clk.shape[0] != p.shape[0] or clk.device != p.device:
                clk = torch.zeros(p.shape[0], device=p.device, dtype=torch.int32)
                self._clocks[cgroup] = clk
            return clk
        st = self.state[p]
        clk = st.get("last_step")
        if clk is None or clk.shape[0] != p.shape[0] or clk.device != p.device:
            clk = torch.zeros(p.shape[0], device=p.device, dtype=torch.int32)
            st["last_step"] = clk
        return clk

    def _detach_param_clock(self, p: torch.Tensor, cgroup: Optional[str]) -> torch.Tensor:
        """Isolate parameter `p` from a shared clock group while preserving its exact timestamps."""
        if cgroup is not None and id(p) not in self._detached_params:
            shared_clk = self._clocks.get(cgroup)
            self._detached_params.add(id(p))
            st = self.state[p]
            if shared_clk is not None and shared_clk.shape[0] == p.shape[0] and shared_clk.device == p.device:
                st["last_step"] = shared_clk.clone()
            elif "last_step" not in st:
                st["last_step"] = torch.zeros(p.shape[0], device=p.device, dtype=torch.int32)
            return st["last_step"]
        return self._get_clock(p, None)

    def _get_pooled_v(self, p: torch.Tensor, vgroup: Optional[str]) -> torch.Tensor:
        if vgroup is not None:
            vb = self._pooled_v.get(vgroup)
            if vb is None or vb.shape[0] != p.shape[0] or vb.device != p.device:
                vb = torch.zeros((p.shape[0],), device=p.device, dtype=torch.float32)
                self._pooled_v[vgroup] = vb
            return vb
        st = self.state[p]
        vb = st.get("pooled_v")
        if vb is None or vb.shape[0] != p.shape[0] or vb.device != p.device:
            vb = torch.zeros((p.shape[0],), device=p.device, dtype=torch.float32)
            st["pooled_v"] = vb
        return vb

    def _ensure_state(self, p: torch.Tensor, group: dict) -> dict:
        st = self.state[p]
        mode = group["attr_mode"]
        if mode in ("shrank_lazy", "shrank_dense"):
            self._get_pooled_v(p, group.get("v_pool_group"))
            if mode == "shrank_lazy":
                self._get_clock(p, group.get("clock_group"))
            return st
        if "exp_avg_sq" not in st:
            if mode == "dense":
                st["step"] = 0
                st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
            elif mode == "z_geom":
                st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                self._get_clock(p, group.get("clock_group"))
            else:  # lazy_v
                v_dt = torch.bfloat16 if group["v_dtype"] == "bfloat16_sr" else torch.float32
                st["exp_avg_sq"] = torch.zeros_like(p, dtype=v_dt)
                self._get_clock(p, group.get("clock_group"))
        return st

    def initialize_state(self) -> None:
        """Eagerly allocate optimizer state buffers for all registered parameters."""
        for g in self.param_groups:
            for p in g["params"]:
                self._ensure_state(p, g)

    def state_memory_bytes(self) -> Dict[str, int]:
        """Deduplicated persistent optimizer state memory breakdown (in bytes) by storage pointer."""
        seen_storages: Set[Tuple[int, int]] = set()
        buckets: Dict[str, int] = {
            "exp_avg": 0,
            "exp_avg_sq": 0,
            "clocks": 0,
            "pooled_v": 0,
            "total": 0,
        }

        def _count(t: Optional[torch.Tensor], bucket: str) -> None:
            if t is None or not isinstance(t, torch.Tensor):
                return
            st_obj = t.untyped_storage() if hasattr(t, "untyped_storage") else t.storage()
            key = (st_obj.data_ptr(), st_obj.nbytes() if hasattr(st_obj, "nbytes") else t.numel() * t.element_size())
            if key in seen_storages:
                return
            seen_storages.add(key)
            nbytes = int(t.numel() * t.element_size())
            buckets[bucket] += nbytes
            buckets["total"] += nbytes

        for st in self.state.values():
            _count(st.get("exp_avg"), "exp_avg")
            _count(st.get("exp_avg_sq"), "exp_avg_sq")
            _count(st.get("last_step"), "clocks")
            _count(st.get("pooled_v"), "pooled_v")
        for t in self._clocks.values():
            _count(t, "clocks")
        for t in self._pooled_v.values():
            _count(t, "pooled_v")
        return buckets

    def state_bytes_per_gaussian(self, n_gauss: Optional[int] = None) -> float:
        """Exact deduplicated persistent optimizer state bytes per Gaussian."""
        if n_gauss is None:
            for g in self.param_groups:
                if g["params"]:
                    n_gauss = int(g["params"][0].shape[0])
                    break
        if not n_gauss or n_gauss <= 0:
            return 0.0
        return float(self.state_memory_bytes()["total"]) / float(n_gauss)

    # ------------------------------------------------------------------
    # Checkpointing (exact dtype & RNG preservation + raw Adam guard)
    # ------------------------------------------------------------------
    def state_dict(self) -> dict:
        # Build state dict directly to avoid accidental dtype coercions
        param_mappings: Dict[int, int] = {}
        start_index = 0
        packed_groups = []
        for gi, group in enumerate(self.param_groups):
            packed = {
                k: v
                for k, v in group.items()
                if k not in ("params", "lr_fn", "lr_schedule", "schedule_spec")
            }
            if packed.get("lr_col_scales") is not None and isinstance(packed["lr_col_scales"], torch.Tensor):
                packed["lr_col_scales"] = packed["lr_col_scales"].detach().cpu().clone()
            param_ids = []
            for p in group["params"]:
                pid = id(p)
                if pid not in param_mappings:
                    param_mappings[pid] = start_index
                    start_index += 1
                param_ids.append(param_mappings[pid])
            packed["params"] = param_ids
            packed_groups.append(packed)

        packed_state: Dict[int, dict] = {}
        for p, st in self.state.items():
            pid = param_mappings.get(id(p))
            if pid is None:
                continue
            dst = {}
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    dst[k] = v.detach().clone()
                else:
                    dst[k] = v
            packed_state[pid] = dst

        detached_indices = sorted(
            param_mappings[pid] for pid in self._detached_params if pid in param_mappings
        )

        return {
            "splatadam_meta": {
                "version": SPLATADAM_STATE_VERSION,
                "mode": self.mode,
                "pooled_mode": self.pooled_mode,
                "global_step": int(self.global_step),
                "sr_rng": self._sr_pool.state_dict(),
                "schedule_specs": {str(gi): sp.to_dict() for gi, sp in self._schedule_specs.items()},
                "prev_applied_lr": {str(gi): float(v) for gi, v in self._prev_applied_lr.items()},
                "detached_param_indices": detached_indices,
            },
            "state": packed_state,
            "param_groups": packed_groups,
            "clocks": {k: v.detach().clone() for k, v in self._clocks.items()},
            "pooled_v": {k: v.detach().clone() for k, v in self._pooled_v.items()},
        }

    def load_state_dict(self, state_dict: dict) -> None:
        if not isinstance(state_dict, dict) or "splatadam_meta" not in state_dict:
            raise ValueError(
                "Checkpoint does not contain 'splatadam_meta' (it appears to be a raw torch.optim.Adam "
                "or third-party optimizer checkpoint). Raw Dense Adam states are stored in x-coordinates "
                "and cannot be loaded directly into SplatAdam's equilibrium z-coordinates. "
                "To migrate an existing model, load ONLY the model parameters/weights and initialize a "
                "fresh SplatAdam optimizer."
            )

        meta = state_dict["splatadam_meta"]
        ver = int(meta.get("version", 0))
        if ver != SPLATADAM_STATE_VERSION:
            raise ValueError(
                f"Unsupported SplatAdam checkpoint version {ver} (expected {SPLATADAM_STATE_VERSION})."
            )
        saved_mode = meta.get("mode")
        if saved_mode is not None and saved_mode != self.mode:
            raise ValueError(
                f"Checkpoint mode {saved_mode!r} does not match optimizer mode {self.mode!r}. "
                f"Instantiate SplatAdam(..., mode={saved_mode!r}) to resume this checkpoint."
            )

        saved_groups = state_dict.get("param_groups", [])
        if len(saved_groups) != len(self.param_groups):
            raise ValueError(
                f"Loaded state dict has {len(saved_groups)} param groups, "
                f"but optimizer has {len(self.param_groups)}."
            )

        # Map saved integer param IDs -> live Parameter objects + group metadata
        id_to_param: Dict[int, Tuple[torch.Tensor, dict]] = {}
        for g_live, g_saved in zip(self.param_groups, saved_groups):
            if len(g_live["params"]) != len(g_saved["params"]):
                raise ValueError(
                    f"Param group {g_live.get('name')!r} size mismatch: "
                    f"live={len(g_live['params'])}, saved={len(g_saved['params'])}."
                )
            for k, v in g_saved.items():
                if k == "params":
                    continue
                if k == "lr_col_scales" and isinstance(v, torch.Tensor) and g_live["params"]:
                    g_live[k] = v.to(device=g_live["params"][0].device, dtype=torch.float32)
                else:
                    g_live[k] = v
            for p_live, pid in zip(g_live["params"], g_saved["params"]):
                id_to_param[int(pid)] = (p_live, g_live)

        # Restore per-parameter state with STRICT dtype preservation (never upcast BF16 or int32!)
        self.state.clear()
        saved_state = state_dict.get("state", {})
        for pid_raw, st_saved in saved_state.items():
            pid = int(pid_raw)
            if pid not in id_to_param:
                continue
            p_live, g_live = id_to_param[pid]
            dev = p_live.device
            restored: Dict[str, Any] = {}
            for k, v in st_saved.items():
                if not isinstance(v, torch.Tensor):
                    restored[k] = v
                    continue
                if k == "last_step":
                    restored[k] = v.to(device=dev, dtype=torch.int32).contiguous()
                elif k == "exp_avg_sq":
                    target_dt = torch.bfloat16 if g_live.get("v_dtype") == "bfloat16_sr" else torch.float32
                    restored[k] = v.to(device=dev, dtype=target_dt).contiguous()
                elif k in ("exp_avg", "pooled_v"):
                    restored[k] = v.to(device=dev, dtype=torch.float32).contiguous()
                else:
                    restored[k] = v.to(device=dev).contiguous()
            self.state[p_live] = restored

        # Restore shared clocks (strictly int32) and shared pooled_v (strictly float32)
        dev_by_cg = {
            g["clock_group"]: g["params"][0].device
            for g in self.param_groups
            if g.get("clock_group") and g["params"]
        }
        dev_by_vg = {
            g["v_pool_group"]: g["params"][0].device
            for g in self.param_groups
            if g.get("v_pool_group") and g["params"]
        }
        self._clocks = {
            k: v.to(device=dev_by_cg.get(k, v.device), dtype=torch.int32).contiguous()
            for k, v in state_dict.get("clocks", {}).items()
        }
        self._pooled_v = {
            k: v.to(device=dev_by_vg.get(k, v.device), dtype=torch.float32).contiguous()
            for k, v in state_dict.get("pooled_v", {}).items()
        }

        self.global_step = int(meta.get("global_step", 0))
        if "pooled_mode" in meta:
            self.pooled_mode = str(meta["pooled_mode"])
        if "sr_rng" in meta:
            self._sr_pool.load_state_dict(meta["sr_rng"])

        self._detached_params = set()
        for pid in meta.get("detached_param_indices", []):
            entry = id_to_param.get(int(pid))
            if entry is not None:
                self._detached_params.add(id(entry[0]))

        self._prev_applied_lr = {int(k): float(v) for k, v in meta.get("prev_applied_lr", {}).items()}
        self._schedule_specs = {}
        self._sched_tables = {}
        saved_specs = meta.get("schedule_specs", {})
        for gi, g in enumerate(self.param_groups):
            sp_dict = saved_specs.get(str(gi))
            if sp_dict is not None:
                g["schedule_spec"] = ScheduleSpec.from_dict(sp_dict)
            self._init_group_schedule(gi, g)

    # ------------------------------------------------------------------
    # Unified State Lifecycle / Migration Helpers (densify, prune, reorder, reset)
    # ------------------------------------------------------------------
    def _find_param_group(self, target_param: torch.Tensor) -> Tuple[Optional[dict], int]:
        for g in self.param_groups:
            for i, p in enumerate(g["params"]):
                if p is target_param:
                    return g, i
        return None, -1

    @torch.no_grad()
    def resize_param(
        self,
        old_param: torch.Tensor,
        new_param: torch.Tensor,
        mode: str,
        arg: Any = None,
    ) -> None:
        """Migrate state for a single parameter across row lifecycle operations.

        Supported modes:
          - `"append"`: `arg` is `n_add: int`. Zero-initializes appended rows (including clocks = 0).
          - `"mask"`: `arg` is 1D bool mask `(N_old,)` or 1D int index tensor `(N_new,)` (supports prune & reorder!).
          - `"replace"`: `arg` is optional dict `{"reset_state": bool, "keep_step": bool}`.
            Replaces parameter reference in-place (e.g. `opacity_reset` or parameter swap).
        """
        g, idx_in_g = self._find_param_group(old_param)
        if g is None:
            raise KeyError("old_param is not managed by this SplatAdam optimizer.")

        g["params"][idx_in_g] = new_param
        was_detached = id(old_param) in self._detached_params
        if was_detached:
            self._detached_params.discard(id(old_param))
            self._detached_params.add(id(new_param))

        cgroup = g.get("clock_group") if (not was_detached and g["attr_mode"] in ("z_geom", "lazy_v", "shrank_lazy")) else None
        vgroup = g.get("v_pool_group") if g["attr_mode"] in ("shrank_lazy", "shrank_dense") else None

        old_st = self.state.pop(old_param, None)
        if old_st is not None:
            new_st: Dict[str, Any] = {}
            if "step" in old_st:
                new_st["step"] = old_st.pop("step")

            if mode == "append":
                n_add = int(arg)
                if n_add < 0:
                    raise ValueError(f"append n_add must be >= 0, got {n_add}.")
                for k in ("exp_avg", "exp_avg_sq"):
                    if k in old_st:
                        t = old_st.pop(k)
                        if n_add == 0:
                            new_st[k] = t
                        else:
                            zeros = torch.zeros((n_add, *t.shape[1:]), device=t.device, dtype=t.dtype)
                            new_st[k] = torch.cat([t, zeros], dim=0)
                        del t
                for k in ("last_step", "pooled_v"):
                    if k in old_st:
                        t = old_st.pop(k)
                        if n_add == 0:
                            new_st[k] = t
                        else:
                            zeros = torch.zeros(n_add, device=t.device, dtype=t.dtype)
                            new_st[k] = torch.cat([t, zeros], dim=0)
                        del t
            elif mode in ("mask", "index", "reorder"):
                sel = arg.to(device=new_param.device)
                for k in ("exp_avg", "exp_avg_sq", "last_step", "pooled_v"):
                    if k in old_st:
                        t = old_st.pop(k)
                        new_st[k] = t[sel].contiguous()
                        del t
            elif mode == "replace":
                opts = arg if isinstance(arg, dict) else {}
                reset_state = bool(opts.get("reset_state", False))
                keep_step = bool(opts.get("keep_step", True))
                if not keep_step and "step" in new_st:
                    new_st["step"] = 0
                for k in ("exp_avg", "exp_avg_sq", "last_step", "pooled_v"):
                    if k in old_st:
                        t = old_st.pop(k)
                        if reset_state or tuple(t.shape) != (
                            (new_param.shape[0],) if k in ("last_step", "pooled_v") else tuple(new_param.shape)
                        ):
                            shape = (new_param.shape[0],) if k in ("last_step", "pooled_v") else new_param.shape
                            new_st[k] = torch.zeros(shape, device=new_param.device, dtype=t.dtype)
                        else:
                            new_st[k] = t.to(device=new_param.device)
                        del t
            else:
                raise ValueError(f"Unknown resize_param mode={mode!r}. Expected 'append', 'mask', 'reorder', or 'replace'.")
            self.state[new_param] = new_st

        # Synchronize shared clock / pooled_v ONCE per group resize (idempotent when subsequent params in the
        # same clock/pool group are resized in the same batch, as long as N_new != N_old).
        # Note: for same-length reorder (N_new == N_old), use `migrate_rows` / `reorder_rows` so shared
        # buffers are permuted exactly once!
        if cgroup is not None and cgroup in self._clocks:
            clk = self._clocks[cgroup]
            if mode == "append" and clk.shape[0] != new_param.shape[0]:
                n_add = int(arg)
                self._clocks[cgroup] = torch.cat(
                    [clk, torch.zeros(n_add, device=clk.device, dtype=torch.int32)], dim=0
                )
            elif mode == "mask" and clk.shape[0] != new_param.shape[0]:
                sel = arg.to(device=clk.device)
                self._clocks[cgroup] = clk[sel].contiguous()
            elif mode == "replace":
                opts = arg if isinstance(arg, dict) else {}
                if bool(opts.get("reset_state", False)) or clk.shape[0] != new_param.shape[0]:
                    self._clocks[cgroup] = torch.zeros(new_param.shape[0], device=new_param.device, dtype=torch.int32)

        if vgroup is not None and vgroup in self._pooled_v:
            vb = self._pooled_v[vgroup]
            if mode == "append" and vb.shape[0] != new_param.shape[0]:
                n_add = int(arg)
                self._pooled_v[vgroup] = torch.cat(
                    [vb, torch.zeros(n_add, device=vb.device, dtype=torch.float32)], dim=0
                )
            elif mode == "mask" and vb.shape[0] != new_param.shape[0]:
                sel = arg.to(device=vb.device)
                self._pooled_v[vgroup] = vb[sel].contiguous()
            elif mode == "replace":
                opts = arg if isinstance(arg, dict) else {}
                if bool(opts.get("reset_state", False)) or vb.shape[0] != new_param.shape[0]:
                    self._pooled_v[vgroup] = torch.zeros(
                        new_param.shape[0], device=new_param.device, dtype=torch.float32
                    )

    @torch.no_grad()
    def append_rows(self, param_pairs: Sequence[Tuple[torch.Tensor, torch.Tensor]], n_add: int) -> None:
        """Batch append `n_add` new zero-initialized rows across all `(old_param, new_param)` pairs."""
        n_add = int(n_add)
        for old_p, new_p in param_pairs:
            self.resize_param(old_p, new_p, "append", n_add)

    @torch.no_grad()
    def prune_rows(self, param_pairs: Sequence[Tuple[torch.Tensor, torch.Tensor]], keep_mask: torch.Tensor) -> None:
        """Batch prune rows using boolean `keep_mask` across all `(old_param, new_param)` pairs."""
        seen_cg: Set[str] = set()
        seen_vg: Set[str] = set()
        for old_p, new_p in param_pairs:
            g, _ = self._find_param_group(old_p)
            if g is None:
                raise KeyError("old_param is not managed by this SplatAdam optimizer.")
            was_detached = id(old_p) in self._detached_params
            cg = g.get("clock_group") if (not was_detached and g["attr_mode"] in ("z_geom", "lazy_v", "shrank_lazy")) else None
            vg = g.get("v_pool_group") if g["attr_mode"] in ("shrank_lazy", "shrank_dense") else None
            self._migrate_single_param_state_only(old_p, new_p, "mask", keep_mask)
            if cg is not None and cg in self._clocks and cg not in seen_cg:
                self._clocks[cg] = self._clocks[cg][keep_mask.to(device=self._clocks[cg].device)].contiguous()
                seen_cg.add(cg)
            if vg is not None and vg in self._pooled_v and vg not in seen_vg:
                self._pooled_v[vg] = self._pooled_v[vg][keep_mask.to(device=self._pooled_v[vg].device)].contiguous()
                seen_vg.add(vg)

    @torch.no_grad()
    def reorder_rows(self, param_pairs: Sequence[Tuple[torch.Tensor, torch.Tensor]], indices: torch.Tensor) -> None:
        """Batch reorder / gather rows by 1D integer `indices` (safe even when `N_new == N_old`)."""
        seen_cg: Set[str] = set()
        seen_vg: Set[str] = set()
        for old_p, new_p in param_pairs:
            g, _ = self._find_param_group(old_p)
            if g is None:
                raise KeyError("old_param is not managed by this SplatAdam optimizer.")
            was_detached = id(old_p) in self._detached_params
            cg = g.get("clock_group") if (not was_detached and g["attr_mode"] in ("z_geom", "lazy_v", "shrank_lazy")) else None
            vg = g.get("v_pool_group") if g["attr_mode"] in ("shrank_lazy", "shrank_dense") else None
            self._migrate_single_param_state_only(old_p, new_p, "reorder", indices)
            if cg is not None and cg in self._clocks and cg not in seen_cg:
                idx_d = indices.to(device=self._clocks[cg].device, dtype=torch.long)
                self._clocks[cg] = self._clocks[cg].index_select(0, idx_d).contiguous()
                seen_cg.add(cg)
            if vg is not None and vg in self._pooled_v and vg not in seen_vg:
                idx_d = indices.to(device=self._pooled_v[vg].device, dtype=torch.long)
                self._pooled_v[vg] = self._pooled_v[vg].index_select(0, idx_d).contiguous()
                seen_vg.add(vg)

    @torch.no_grad()
    def _migrate_single_param_state_only(
        self,
        old_param: torch.Tensor,
        new_param: torch.Tensor,
        mode: str,
        sel: torch.Tensor,
    ) -> None:
        g, idx_in_g = self._find_param_group(old_param)
        assert g is not None
        g["params"][idx_in_g] = new_param
        if id(old_param) in self._detached_params:
            self._detached_params.discard(id(old_param))
            self._detached_params.add(id(new_param))
        old_st = self.state.pop(old_param, None)
        if old_st is None:
            return
        new_st: Dict[str, Any] = {}
        if "step" in old_st:
            new_st["step"] = old_st.pop("step")
        sel_d = sel.to(device=new_param.device)
        if mode == "reorder":
            sel_d = sel_d.to(dtype=torch.long)
        for k in ("exp_avg", "exp_avg_sq", "last_step", "pooled_v"):
            if k in old_st:
                t = old_st.pop(k)
                new_st[k] = (t.index_select(0, sel_d) if mode == "reorder" else t[sel_d]).contiguous()
                del t
        self.state[new_param] = new_st

    @torch.no_grad()
    def replace_param(
        self,
        old_param: torch.Tensor,
        new_param: torch.Tensor,
        *,
        reset_state: bool = False,
        keep_step: bool = True,
    ) -> None:
        """Replace `old_param` with `new_param`, optionally zeroing moments while preserving `step`."""
        self.resize_param(old_param, new_param, "replace", {"reset_state": reset_state, "keep_step": keep_step})

    @torch.no_grad()
    def reset_param_state(self, param: torch.Tensor, *, keep_step: bool = True) -> None:
        """Zero moments for `param` (e.g. `opacity_reset`), preserving `step` by default."""
        st = self.state.get(param)
        if not st:
            return
        if not keep_step and "step" in st:
            st["step"] = 0
        for k in ("exp_avg", "exp_avg_sq", "pooled_v"):
            if k in st:
                st[k].zero_()
        if "last_step" in st:
            st["last_step"].zero_()

    @torch.no_grad()
    def reset_rows(self, indices: torch.Tensor, params: Optional[Sequence[torch.Tensor]] = None) -> None:
        """Zero moments and timestamps for specific row indices (e.g., split/relocate)."""
        if indices.numel() == 0:
            return
        idx = indices.to(dtype=torch.long)
        target_ids = {id(p) for p in params} if params is not None else None
        cleared_cg: Set[str] = set()
        cleared_vg: Set[str] = set()
        for g in self.param_groups:
            for p in g["params"]:
                if target_ids is not None and id(p) not in target_ids:
                    continue
                idx_d = idx.to(device=p.device)
                st = self.state.get(p)
                if st:
                    for k in ("exp_avg", "exp_avg_sq", "pooled_v"):
                        if k in st:
                            st[k].index_fill_(0, idx_d, 0.0)
                    if "last_step" in st:
                        st["last_step"].index_fill_(0, idx_d, 0)
                cg = g.get("clock_group") if (self._param_uses_shared_clock(p, g.get("clock_group")) and g["attr_mode"] in ("z_geom", "lazy_v", "shrank_lazy")) else None
                vg = g.get("v_pool_group") if g["attr_mode"] in ("shrank_lazy", "shrank_dense") else None
                if cg is not None and cg in self._clocks and cg not in cleared_cg:
                    self._clocks[cg].index_fill_(0, idx.to(device=self._clocks[cg].device), 0)
                    cleared_cg.add(cg)
                if vg is not None and vg in self._pooled_v and vg not in cleared_vg:
                    self._pooled_v[vg].index_fill_(0, idx.to(device=self._pooled_v[vg].device), 0.0)
                    cleared_vg.add(vg)

    def flush(self) -> None:
        """No-op: equilibrium coordinates have zero dark-step drift and require no flush."""
        return

    # ------------------------------------------------------------------
    # Pooled SH helper & Visibility / Audit helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _unsold_sq_mean(g_slice: torch.Tensor) -> torch.Tensor:
        """Unsöld-invariant per-Gaussian mean squared SH gradient from DC band."""
        if g_slice.ndim == 3:
            return g_slice[:, :1, :].pow(2).mean(dim=(1, 2))
        if g_slice.ndim == 2:
            return g_slice.pow(2).mean(dim=-1)
        return g_slice.pow(2)

    @staticmethod
    def _extract_sparse_coo_rows(grad: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Coalesce a PyTorch sparse COO gradient and return (unique_row_indices, summed_values)."""
        g_coal = grad.coalesce()
        if g_coal.sparse_dim() != 1:
            raise ValueError(
                f"SplatAdam expects hybrid sparse COO gradients with sparse_dim=1 (Gaussian row axis), "
                f"got sparse_dim={g_coal.sparse_dim()}."
            )
        idx = g_coal.indices()[0].to(dtype=torch.long)
        vals = g_coal.values()
        return idx, vals

    @staticmethod
    def _normalize_visibility(
        visibility: Optional[torch.Tensor],
        visible_indices: Optional[torch.Tensor],
        visible_mask: Optional[torch.Tensor],
        n_rows: int,
        device: torch.device,
        *,
        indices_unique: bool = False,
        validate_indices: bool = False,
    ) -> Optional[torch.Tensor]:
        """Normalize boolean mask or integer index visibility into 1D unique int64 tensor on `device`."""
        if visibility is not None:
            if visible_indices is not None or visible_mask is not None:
                raise ValueError("Pass only one of 'visibility', 'visible_indices', or 'visible_mask'.")
            if visibility.dtype == torch.bool:
                visible_mask = visibility
            elif visibility.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                visible_indices = visibility
            else:
                raise TypeError(
                    f"'visibility' must be a bool mask or integer index tensor, got dtype={visibility.dtype}."
                )

        if visible_mask is not None:
            if visible_mask.dtype != torch.bool:
                raise TypeError(f"'visible_mask' must have dtype=torch.bool, got {visible_mask.dtype}.")
            if visible_mask.ndim == 2 and visible_mask.shape[1] == 1:
                visible_mask = visible_mask.squeeze(1)
            if visible_mask.ndim != 1 or int(visible_mask.shape[0]) != n_rows:
                raise ValueError(
                    f"'visible_mask' shape {tuple(visible_mask.shape)} does not match parameter row count ({n_rows},)."
                )
            mask_d = visible_mask.to(device=device)
            return torch.nonzero(mask_d, as_tuple=False).squeeze(-1)

        if visible_indices is not None:
            if visible_indices.ndim == 2 and visible_indices.shape[1] == 1:
                visible_indices = visible_indices.squeeze(1)
            if visible_indices.ndim != 1:
                raise ValueError(
                    f"'visible_indices' must be 1D (or (M, 1) from nonzero()), got shape {tuple(visible_indices.shape)}."
                )
            idx = visible_indices.to(device=device, dtype=torch.long)
            if idx.numel() == 0:
                return idx
            if validate_indices:
                min_v = int(idx.min().item())
                max_v = int(idx.max().item())
                if min_v < 0 or max_v >= n_rows:
                    raise IndexError(
                        f"Visibility indices out of bounds for N={n_rows}: min={min_v}, max={max_v}."
                    )
            if not indices_unique:
                idx = torch.unique(idx)
            return idx

        return None

    def _audit_param_visibility(
        self,
        t: int,
        group: dict,
        p: torch.Tensor,
        grad_src: torch.Tensor,
        is_compact: bool,
        is_sparse_coo: bool,
        sparse_idx: Optional[torch.Tensor],
        sparse_vals: Optional[torch.Tensor],
        candidate_idx: torch.Tensor,
    ) -> AuditReport:
        N = int(p.shape[0])
        cand_mask = torch.zeros(N, device=p.device, dtype=torch.bool)
        if candidate_idx.numel() > 0:
            cand_mask.index_fill_(0, candidate_idx, True)

        if is_compact:
            # Compact gradients only exist on candidate rows by construction
            row_max = grad_src.detach().abs().reshape(grad_src.shape[0], -1).max(dim=1).values
            nz_in_cand = int((row_max > 0).sum().item())
            report = AuditReport(
                step=t,
                group_name=str(group.get("name", group["attr_mode"])),
                attr_mode=str(group["attr_mode"]),
                candidate_rows=int(candidate_idx.numel()),
                true_nonzero_rows=nz_in_cand,
                missed_rows=0,
                max_missed_abs_grad=0.0,
                zero_grad_candidate_rows=int(candidate_idx.numel()) - nz_in_cand,
            )
            return report

        if is_sparse_coo and sparse_idx is not None and sparse_vals is not None:
            row_max = torch.zeros(N, device=p.device, dtype=torch.float32)
            if sparse_idx.numel() > 0:
                vals_max = sparse_vals.detach().float().abs().reshape(sparse_idx.shape[0], -1).max(dim=1).values
                row_max.index_copy_(0, sparse_idx, vals_max)
        else:
            row_max = grad_src.detach().float().abs().reshape(N, -1).max(dim=1).values

        nz_mask = row_max > 0.0
        missed_mask = nz_mask & (~cand_mask)
        missed_count = int(missed_mask.sum().item())
        max_missed = float(row_max[missed_mask].max().item()) if missed_count > 0 else 0.0
        zero_cand = int((cand_mask & (~nz_mask)).sum().item())

        report = AuditReport(
            step=t,
            group_name=str(group.get("name", group["attr_mode"])),
            attr_mode=str(group["attr_mode"]),
            candidate_rows=int(cand_mask.sum().item()),
            true_nonzero_rows=int(nz_mask.sum().item()),
            missed_rows=missed_count,
            max_missed_abs_grad=max_missed,
            zero_grad_candidate_rows=zero_cand,
        )
        if missed_count > 0:
            msg = (
                f"SplatAdam visibility audit (step={t}, group={report.group_name!r}): "
                f"{missed_count} rows have non-zero gradients outside the candidate visibility set "
                f"(max |grad|={max_missed:.3e}). Ensure visibility includes rows touched by regularizers "
                f"or pass visibility=None for exact non-zero gradient scanning."
            )
            if self.audit_on_miss == "raise":
                raise RuntimeError(msg)
            elif self.audit_on_miss == "warn":
                warnings.warn(msg, UserWarning, stacklevel=3)
        return report

    def _check_and_resolve_schedule_scale(self, gi: int, group: dict, t: int) -> Tuple[float, float]:
        """Verify LR schedule consistency and return (eff_scale, isbc2_scalar) for step `t`."""
        b1, b2 = float(group["betas"][0]), float(group["betas"][1])
        lr = float(group["lr"])
        lr_decay = float(group["lr_decay"])
        max_age = int(group["max_age"])
        is_zgeom = group["attr_mode"] == "z_geom"

        sched = self._sched_tables.get(gi)
        if sched is not None:
            sc_tab, isbc2_tab, lrs = sched
            T = len(lrs)
            if t > T:
                if is_zgeom and self.schedule_check == "strict":
                    raise RuntimeError(
                        f"SplatAdam step t={t} exceeded precomputed lr_schedule length T={T} "
                        f"for geometry group {group.get('name')!r}. Pass a schedule covering all "
                        f"training steps (e.g. total_steps >= iterations) or call set_group_schedule()."
                    )
                elif is_zgeom and self.schedule_check == "warn":
                    warnings.warn(
                        f"SplatAdam step t={t} exceeded lr_schedule length T={T} for group "
                        f"{group.get('name')!r}; clamping to final step.",
                        UserWarning,
                        stacklevel=3,
                    )
                idx_t = T
            else:
                idx_t = t

            expected_lr = lrs[idx_t - 1]
            prev_lr = self._prev_applied_lr.get(gi)
            # Accept either: (a) host updated group["lr"] to expected_lr, or
            # (b) host left group["lr"] untouched from previous step / initial lr (so SplatAdam drives it).
            if is_zgeom and self.schedule_check != "ignore":
                tol = max(1e-4 * abs(expected_lr), 1e-12)
                matches_expected = abs(lr - expected_lr) <= tol
                untouched = (prev_lr is not None and abs(lr - prev_lr) <= max(1e-9 * abs(prev_lr), 1e-15)) or (
                    prev_lr is None and abs(lr - lrs[0]) <= max(1e-4 * abs(lrs[0]), 1e-12)
                )
                if not matches_expected and not untouched:
                    msg = (
                        f"External LR mutation detected for z_geom group {group.get('name')!r} at step {t}: "
                        f"group['lr']={lr:.6e}, expected {expected_lr:.6e} from registered schedule. "
                        f"Equilibrium coordinates require F_t to match the true schedule; register the "
                        f"schedule via lr_schedule/lr_fn/schedule_spec or set schedule_check='ignore'."
                    )
                    if self.schedule_check == "strict":
                        raise RuntimeError(msg)
                    warnings.warn(msg, UserWarning, stacklevel=3)

            group["lr"] = expected_lr
            self._prev_applied_lr[gi] = expected_lr
            return sc_tab[idx_t], isbc2_tab[idx_t]

        # Infinite-horizon constant or exponential schedule
        if is_zgeom and self.schedule_check != "ignore":
            prev_lr = self._prev_applied_lr.get(gi)
            if prev_lr is not None:
                expected_lr = prev_lr * lr_decay
                tol = max(1e-3 * abs(expected_lr), 1e-12)
                if abs(lr - expected_lr) > tol:
                    msg = (
                        f"External LR change detected for z_geom group {group.get('name')!r} at step {t}: "
                        f"group['lr']={lr:.6e}, expected {expected_lr:.6e} (prev={prev_lr:.6e} * lr_decay={lr_decay:.8g}). "
                        f"For non-constant/non-exponential schedules, pass an explicit lr_schedule, lr_fn+total_steps, "
                        f"or ScheduleSpec so backward potential F_t is exact (or set schedule_check='warn'/'ignore')."
                    )
                    if self.schedule_check == "strict":
                        raise RuntimeError(msg)
                    warnings.warn(msg, UserWarning, stacklevel=3)
        self._prev_applied_lr[gi] = lr

        phi_tab, isbc2_tab = get_infinite_decay_tables(b1, b2, lr_decay, max_age=max_age)
        idx_t = min(t, max_age)
        return lr * phi_tab[idx_t], isbc2_tab[idx_t]

    # ------------------------------------------------------------------
    # Main step()
    # ------------------------------------------------------------------
    @torch.no_grad()
    def step(
        self,
        closure=None,
        *,
        visibility: Optional[torch.Tensor] = None,
        visible_indices: Optional[torch.Tensor] = None,
        visible_mask: Optional[torch.Tensor] = None,
        compact_grads: Optional[Mapping[torch.Tensor, Optional[torch.Tensor]]] = None,
        active_mask_from_param: Optional[torch.Tensor] = None,
        skip_zero_grad: Optional[bool] = None,
        active_sh_degree: Optional[int] = None,
        indices_unique: bool = False,
        validate_indices: bool = False,
        audit: Optional[bool] = None,
    ):
        """Execute a single SplatAdam optimization step.

        Args:
            closure: Optional PyTorch closure that reevaluates the model and returns loss.
            visibility: Candidate active Gaussians as 1D bool mask `(N,)` or 1D int indices `(M,)`.
            visible_indices: Alias for 1D int index visibility (compat with original research API).
            visible_mask: Alias for 1D bool mask visibility.
            compact_grads: Optional dict `{param: compact_grad_tensor}` of shape `(M, ...)` aligned
                           with `visibility`/`visible_indices` (for compact-gradient 2DGS renderers).
            active_mask_from_param: Optional 1D bool mask `(M,)` over the compact/visible slice
                                    indicating non-occluded rows.
            skip_zero_grad: Override default zero-gradient row skipping on sparse groups.
            active_sh_degree: Optional active SH degree L in {0,1,2,3} for `pooled_mode="exact_active"`
                              so inactive warmup SH bands are excluded from the pooled denominator.
            indices_unique: Set True only if integer `visibility` indices are guaranteed deduplicated.
            validate_indices: If True, bounds-checks integer `visibility` indices (adds a GPU sync).
            audit: Override `self.audit_visibility` for this step.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        do_skip = self.default_skip_zero_grad if skip_zero_grad is None else bool(skip_zero_grad)
        do_audit = self.audit_visibility if audit is None else bool(audit)
        if do_audit:
            self.last_audit = []

        # 1. Check whether ANY parameter has a gradient.
        #    Matches torch.optim.Adam semantics: if all grads are None (e.g., immediately after
        #    densify_and_prune replaced nn.Parameters before step() in official 3DGS/2DGS),
        #    this step is a complete no-op and global_step does NOT advance.
        any_grad = False
        ref_n_rows: Optional[int] = None
        ref_device: Optional[torch.device] = None
        for g in self.param_groups:
            for p in g["params"]:
                c_g = compact_grads.get(p) if compact_grads is not None else None
                if c_g is not None or p.grad is not None:
                    any_grad = True
                    if ref_n_rows is None:
                        ref_n_rows = int(p.shape[0])
                        ref_device = p.device
                    break
            if any_grad:
                break

        if not any_grad:
            return loss

        assert ref_n_rows is not None and ref_device is not None
        self.global_step += 1
        t = self.global_step

        # 2. Normalize visibility once (zero sync for bool mask? nonzero produces exact unique sorted indices)
        vis_idx = self._normalize_visibility(
            visibility=visibility,
            visible_indices=visible_indices,
            visible_mask=visible_mask,
            n_rows=ref_n_rows,
            device=ref_device,
            indices_unique=indices_unique,
            validate_indices=(validate_indices or do_audit),
        )

        # Optional occlusion sub-selection on visible rows:
        # Either caller passed `active_mask_from_param` OR we derive it cheaply from geometry/DC grad
        # (never scanning the full N x 48 SH tensor!).
        act_sel: Optional[torch.Tensor] = None
        shared_act_idx: Optional[torch.Tensor] = vis_idx
        if vis_idx is not None and do_skip and active_mask_from_param is not None:
            act_sel = torch.nonzero(active_mask_from_param.to(device=vis_idx.device), as_tuple=False).squeeze(-1)
            shared_act_idx = vis_idx.index_select(0, act_sel) if act_sel.numel() > 0 else vis_idx[:0]

        # 3. Pre-pass: resolve per-parameter gradient sources, active index sets, and shared clock safety.
        #    This guarantees:
        #      (a) Shared clock groups never advance a member whose grad is None or whose active set differs.
        #      (b) Pooled SH (`shrank_lazy` / `shrank_dense`) updates pooled_v BEFORE any consumer group runs,
        #          making SplatAdam 100% independent of param_groups ordering!
        #      (c) Sparse COO gradients are coalesced ONCE per parameter so duplicate contributions sum before squaring.
        param_plans: List[Tuple[int, dict, torch.Tensor, dict]] = []
        cg_active_sigs: Dict[str, List[Tuple[torch.Tensor, Optional[torch.Tensor]]]] = {}

        for gi, group in enumerate(self.param_groups):
            mode = group["attr_mode"]
            cgroup = group["clock_group"]
            use_shared = bool(group["allow_shared_mask"])

            for p in group["params"]:
                c_grad = compact_grads.get(p) if compact_grads is not None else None
                grad_src = c_grad if c_grad is not None else p.grad

                if mode == "dense":
                    if grad_src is None:
                        continue
                    is_compact = c_grad is not None
                    is_sparse = (not is_compact) and grad_src.is_sparse
                    sp_idx, sp_vals = self._extract_sparse_coo_rows(grad_src) if is_sparse else (None, None)
                    param_plans.append(
                        (
                            gi,
                            group,
                            p,
                            {
                                "grad_src": grad_src,
                                "is_compact": is_compact,
                                "is_sparse": is_sparse,
                                "sp_idx": sp_idx,
                                "sp_vals": sp_vals,
                            },
                        )
                    )
                    continue

                # Sparse modes: z_geom, lazy_v, shrank_lazy, shrank_dense
                if grad_src is None:
                    if mode in ("z_geom", "lazy_v", "shrank_lazy") and self._param_uses_shared_clock(p, cgroup):
                        assert cgroup is not None
                        cg_active_sigs.setdefault(cgroup, []).append((p, None))
                    continue

                is_compact = c_grad is not None
                is_sparse = (not is_compact) and grad_src.is_sparse
                sp_idx: Optional[torch.Tensor] = None
                sp_vals: Optional[torch.Tensor] = None
                sel: Optional[torch.Tensor] = None

                if is_sparse:
                    sp_idx, sp_vals = self._extract_sparse_coo_rows(grad_src)
                    if vis_idx is not None:
                        # Intersect or trust sparse COO exact non-zero rows; sparse COO already contains
                        # every non-zero gradient row in O(M), so using sp_idx directly guarantees zero missed rows!
                        idx = sp_idx
                    else:
                        idx = sp_idx
                elif use_shared and shared_act_idx is not None:
                    idx = shared_act_idx.to(device=p.device)
                    sel = act_sel.to(device=p.device) if act_sel is not None else None
                elif vis_idx is not None:
                    idx = vis_idx.to(device=p.device)
                else:
                    if do_skip and not is_compact:
                        idx = torch.nonzero(
                            grad_src.detach().abs().reshape(p.shape[0], -1).sum(dim=1) > 0, as_tuple=False
                        ).squeeze(-1)
                    else:
                        idx = torch.arange(p.shape[0], device=p.device, dtype=torch.long)

                if do_audit:
                    rep = self._audit_param_visibility(
                        t, group, p, grad_src, is_compact, is_sparse, sp_idx, sp_vals, idx
                    )
                    self.last_audit.append(rep)

                if mode in ("z_geom", "lazy_v", "shrank_lazy") and self._param_uses_shared_clock(p, cgroup):
                    assert cgroup is not None
                    cg_active_sigs.setdefault(cgroup, []).append((p, idx))

                param_plans.append(
                    (
                        gi,
                        group,
                        p,
                        {
                            "grad_src": grad_src,
                            "is_compact": is_compact,
                            "is_sparse": is_sparse,
                            "sp_idx": sp_idx,
                            "sp_vals": sp_vals,
                            "idx": idx,
                            "sel": sel,
                        },
                    )
                )

        # 4. Shared clock consistency check:
        #    If any parameter in a shared clock group has grad=None while another updates, OR has a
        #    different active index tensor, isolate the mismatched parameters to their own per-param clocks
        #    so no group's clock is ever advanced prematurely!
        for cg, entries in cg_active_sigs.items():
            non_none = [(p, idx) for p, idx in entries if idx is not None]
            if not non_none:
                continue
            ref_idx = non_none[0][1]
            assert ref_idx is not None
            # Check if all entries share the exact same active set
            all_same = True
            for p, idx in entries:
                if idx is None:
                    all_same = False
                    break
                if idx is ref_idx or (idx.data_ptr() == ref_idx.data_ptr() and idx.shape == ref_idx.shape):
                    continue
                if idx.shape != ref_idx.shape or not torch.equal(idx, ref_idx):
                    all_same = False
                    break
            if not all_same:
                # Detach every parameter whose idx differs from ref_idx (including grad=None members)
                for p, idx in entries:
                    same = idx is not None and (
                        idx is ref_idx
                        or (idx.data_ptr() == ref_idx.data_ptr() and idx.shape == ref_idx.shape)
                        or (idx.shape == ref_idx.shape and torch.equal(idx, ref_idx))
                    )
                    if not same:
                        self._detach_param_clock(p, cg)

        # 5. Pre-compute schedule scales per active sparse group
        group_scales: Dict[int, Tuple[float, float]] = {}
        seen_gis: Set[int] = set()
        for gi, group, _, _ in param_plans:
            if gi in seen_gis or group["attr_mode"] in ("dense", "shrank_dense"):
                continue
            seen_gis.add(gi)
            group_scales[gi] = self._check_and_resolve_schedule_scale(gi, group, t)

        # 6. Pre-pass for pooled SH (`shrank_lazy` and `shrank_dense`):
        #    Update each v_pool_group's scalar v buffer BEFORE updating any SH parameter,
        #    ensuring exact order-independence (f_rest can appear before f_dc!).
        clock_cache: Dict[Tuple, Tuple[Optional[torch.Tensor], torch.Tensor]] = {}
        b2_cache: Dict[Tuple, torch.Tensor] = {}
        clocks_to_stamp: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        pooled_denom_cache: Dict[Tuple[Optional[str], int], torch.Tensor] = {}

        def _get_b_pows(
            p: torch.Tensor,
            cgroup: Optional[str],
            idx: torch.Tensor,
            b1: float,
            b2: float,
            need_b1: bool,
        ) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
            clk = self._get_clock(p, cgroup)
            use_cg = self._param_uses_shared_clock(p, cgroup)
            b2_key = (cgroup, b2, idx.data_ptr(), idx.shape[0]) if use_cg else None
            if not need_b1 and b2_key is not None:
                cached_b2 = b2_cache.get(b2_key)
                if cached_b2 is not None:
                    return None, cached_b2, clk
            ckey = (cgroup, b1 if need_b1 else 0.0, b2, idx.data_ptr(), idx.shape[0]) if use_cg else None
            cached = clock_cache.get(ckey) if ckey is not None else None
            if cached is not None:
                return cached[0], cached[1], clk
            log_b1 = math.log(max(b1, 1e-12))
            log_b2 = math.log(max(b2, 1e-12))
            ls = clk.index_select(0, idx)
            touched = ls > 0
            delta = torch.where(touched & ((t - 1) > ls), (t - 1) - ls, torch.zeros_like(ls)).float()
            b2_pow = torch.where(touched, torch.exp(log_b2 * delta), torch.ones_like(delta))
            if need_b1:
                b1_pow = torch.where(
                    touched & (delta <= 250.0),
                    torch.exp(log_b1 * delta.clamp_max(250.0)),
                    torch.where(touched, torch.zeros_like(delta), torch.ones_like(delta)),
                )
            else:
                b1_pow = None
            if ckey is not None:
                clock_cache[ckey] = (b1_pow, b2_pow)
            if b2_key is not None and b2_key not in b2_cache:
                b2_cache[b2_key] = b2_pow
            return b1_pow, b2_pow, clk

        # Collect pooled SH groups
        pooled_groups: Dict[Tuple[Optional[str], str], List[Tuple[int, dict, torch.Tensor, dict]]] = {}
        for item in param_plans:
            gi, group, p, plan = item
            if group["attr_mode"] in ("shrank_lazy", "shrank_dense"):
                vkey = (group.get("v_pool_group"), group["attr_mode"])
                pooled_groups.setdefault(vkey, []).append(item)

        for (vgroup, pmode), items in pooled_groups.items():
            gi0, g0, p0, plan0 = items[0]
            b2 = float(g0["betas"][1])
            eps = float(g0["eps"])
            isbc2_scalar = (
                group_scales[gi0][1]
                if gi0 in group_scales
                else 1.0 / math.sqrt(max(1.0 - (b2 ** t), 1e-30))
            )
            for _, g_i, p_i, _ in items:
                self._ensure_state(p_i, g_i)
            vb = self._get_pooled_v(p0, vgroup)

            if self.pooled_mode == "dc_unsold":
                src_items = [it for it in items if it[1].get("is_pool_source", False)]
                if not src_items:
                    raise ValueError(
                        f"Pooled SH group {vgroup!r} in pooled_mode='dc_unsold' has no pool source "
                        f"(expected a group with role='sh_dc'/'sh' or is_pool_source=True)."
                    )
                _, g_src, p_src, plan_src = src_items[0]
                idx_s = plan_src["idx"]
                M_s = int(idx_s.numel())
                if pmode == "shrank_dense":
                    vb.mul_(b2)
                    if M_s > 0:
                        g_s = self._gather_grad_slice(plan_src, idx_s, 0, M_s)
                        g2_bar = self._unsold_sq_mean(g_s)
                        vb.index_add_(0, idx_s, g2_bar, alpha=1.0 - b2)
                else:  # shrank_lazy
                    if M_s > 0:
                        _, b2_pow, _ = _get_b_pows(p_src, g_src["clock_group"], idx_s, 0.0, b2, need_b1=False)
                        g_s = self._gather_grad_slice(plan_src, idx_s, 0, M_s)
                        g2_bar = self._unsold_sq_mean(g_s)
                        v_sub = vb.index_select(0, idx_s)
                        v_sub.mul_(b2_pow).mul_(b2).add_(g2_bar, alpha=1.0 - b2)
                        vb.index_copy_(0, idx_s, v_sub)
                        denom_all = v_sub.sqrt().mul_(isbc2_scalar).add_(eps)
                        pooled_denom_cache[(vgroup, idx_s.data_ptr())] = denom_all
            else:  # exact_active: exact mean squared gradient over ALL active SH channels in pool group
                # Compute sum(g^2) and active channel count across all members (respecting active_sh_degree!)
                # Active SH basis count for degree L is (L + 1)^2 (1, 4, 9, 16) -> 3*(L+1)^2 scalar channels.
                idx_ref = plan0["idx"]
                M_s = int(idx_ref.numel())
                if pmode == "shrank_dense":
                    vb.mul_(b2)
                if M_s > 0:
                    sq_sum = torch.zeros(M_s, device=p0.device, dtype=torch.float32)
                    active_ch = 0
                    for _, g_i, p_i, pl_i in items:
                        g_sl = self._gather_grad_slice(pl_i, idx_ref, 0, M_s)
                        if active_sh_degree is not None and g_sl.ndim == 3:
                            n_bands_total = (int(active_sh_degree) + 1) ** 2
                            role_i = str(g_i.get("role") or g_i.get("name") or "")
                            if role_i in _SH_DC_ROLES or (g_i.get("is_pool_source") and g_sl.shape[1] == 1):
                                g_act = g_sl[:, :1, :]
                            elif role_i in _SH_REST_ROLES or (not g_i.get("is_pool_source")):
                                n_rest = max(0, min(n_bands_total - 1, int(g_sl.shape[1])))
                                if n_rest == 0:
                                    continue
                                g_act = g_sl[:, :n_rest, :]
                            else:
                                n_k = min(n_bands_total, int(g_sl.shape[1]))
                                g_act = g_sl[:, :n_k, :]
                        else:
                            g_act = g_sl
                        sq_sum.add_(g_act.pow(2).reshape(M_s, -1).sum(dim=1))
                        active_ch += int(g_act.numel() // max(M_s, 1))
                    if active_ch <= 0:
                        raise ValueError("exact_active pooled mode found 0 active SH channels.")
                    g2_bar = sq_sum.div_(float(active_ch))
                    if pmode == "shrank_dense":
                        vb.index_add_(0, idx_ref, g2_bar, alpha=1.0 - b2)
                    else:
                        _, b2_pow, _ = _get_b_pows(p0, g0["clock_group"], idx_ref, 0.0, b2, need_b1=False)
                        v_sub = vb.index_select(0, idx_ref)
                        v_sub.mul_(b2_pow).mul_(b2).add_(g2_bar, alpha=1.0 - b2)
                        vb.index_copy_(0, idx_ref, v_sub)
                        denom_all = v_sub.sqrt().mul_(isbc2_scalar).add_(eps)
                        pooled_denom_cache[(vgroup, idx_ref.data_ptr())] = denom_all

        # 7. Execute parameter updates
        for gi, group, p, plan in param_plans:
            lr = float(group["lr"])
            b1, b2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            mode = group["attr_mode"]
            use_sr_bf16 = group["v_dtype"] == "bfloat16_sr"
            cgroup = group["clock_group"]
            vgroup = group["v_pool_group"]
            col_scales = group["lr_col_scales"]
            cmin, cmax = group["clamp_min"], group["clamp_max"]
            chunk_sz = int(group["chunk_size"])

            if mode == "dense":
                st = self._ensure_state(p, group)
                st["step"] += 1
                td = st["step"]
                mb, vb = st["exp_avg"], st["exp_avg_sq"]
                bc1 = 1.0 - (b1 ** td) if td <= 400 else 1.0
                isbc2 = 1.0 / math.sqrt(max(1.0 - (b2 ** td), 1e-30))

                if plan["is_compact"]:
                    mb.mul_(b1)
                    vb.mul_(b2)
                    if vis_idx is not None and vis_idx.numel() > 0:
                        v_d = vis_idx.to(device=p.device)
                        gc_ = torch.nan_to_num(plan["grad_src"].float(), nan=0.0, posinf=0.0, neginf=0.0)
                        mb.index_add_(0, v_d, gc_, alpha=1.0 - b1)
                        vb.index_add_(0, v_d, gc_ * gc_, alpha=1.0 - b2)
                    denom = vb.sqrt().mul_(isbc2).add_(eps)
                    self._apply_dense_update(p.data, mb, denom, lr, bc1, col_scales, cmin, cmax)
                elif plan["is_sparse"]:
                    mb.mul_(b1)
                    vb.mul_(b2)
                    sp_idx, sp_vals = plan["sp_idx"], plan["sp_vals"]
                    if sp_idx is not None and sp_idx.numel() > 0:
                        gc_ = torch.nan_to_num(sp_vals.float(), nan=0.0, posinf=0.0, neginf=0.0)
                        mb.index_add_(0, sp_idx, gc_, alpha=1.0 - b1)
                        vb.index_add_(0, sp_idx, gc_ * gc_, alpha=1.0 - b2)
                    denom = vb.sqrt().mul_(isbc2).add_(eps)
                    self._apply_dense_update(p.data, mb, denom, lr, bc1, col_scales, cmin, cmax)
                else:
                    grad_full = plan["grad_src"]
                    N_p = int(p.shape[0])
                    D_p = max(1, p.numel() // max(N_p, 1))
                    tile_d = max(1, 16_000_000 // D_p)
                    if N_p <= tile_d:
                        gc_ = torch.nan_to_num(grad_full.float(), nan=0.0, posinf=0.0, neginf=0.0)
                        mb.mul_(b1).add_(gc_, alpha=1.0 - b1)
                        vb.mul_(b2).addcmul_(gc_, gc_, value=1.0 - b2)
                        denom = vb.sqrt().mul_(isbc2).add_(eps)
                        self._apply_dense_update(p.data, mb, denom, lr, bc1, col_scales, cmin, cmax)
                    else:
                        for s0 in range(0, N_p, tile_d):
                            s1 = min(N_p, s0 + tile_d)
                            gc_ = torch.nan_to_num(grad_full[s0:s1].float(), nan=0.0, posinf=0.0, neginf=0.0)
                            mc = mb[s0:s1]
                            vc = vb[s0:s1]
                            mc.mul_(b1).add_(gc_, alpha=1.0 - b1)
                            vc.mul_(b2).addcmul_(gc_, gc_, value=1.0 - b2)
                            denom = vc.sqrt().mul_(isbc2).add_(eps)
                            self._apply_dense_update(p.data[s0:s1], mc, denom, lr, bc1, col_scales, cmin, cmax)
                continue

            idx = plan["idx"]
            M = int(idx.numel())
            if M == 0:
                continue

            vshape = (-1,) + (1,) * (p.ndim - 1)
            D = p.numel() // max(int(p.shape[0]), 1)
            tile = chunk_sz if (chunk_sz > 0 and D >= 8 and M > chunk_sz) else M

            if mode == "shrank_dense":
                vb = self._get_pooled_v(p, vgroup)
                isbc2_scalar = 1.0 / math.sqrt(max(1.0 - (b2 ** t), 1e-30))
                lr_eff = (lr * col_scales) if col_scales is not None else None
                for s0 in range(0, M, tile):
                    s1 = min(M, s0 + tile)
                    i_c = idx[s0:s1]
                    g_c = self._gather_grad_slice(plan, i_c, s0, s1)
                    denom = vb.index_select(0, i_c).sqrt().mul_(isbc2_scalar).add_(eps).view(vshape)
                    p_c = p.data.index_select(0, i_c)
                    if lr_eff is not None:
                        p_c.sub_(g_c.div_(denom).mul_(lr_eff))
                    else:
                        p_c.addcdiv_(g_c, denom, value=-lr)
                    if cmin is not None or cmax is not None:
                        p_c.clamp_(min=cmin, max=cmax)
                    p.data.index_copy_(0, i_c, p_c)
                continue

            eff_scale, isbc2_scalar = group_scales[gi]
            st = self._ensure_state(p, group)
            need_b1 = mode == "z_geom"
            b1_pow, b2_pow, clk = _get_b_pows(p, cgroup, idx, b1, b2, need_b1=need_b1)

            if mode == "shrank_lazy":
                vb = self._get_pooled_v(p, vgroup)
                denom_all = pooled_denom_cache.get((vgroup, idx.data_ptr()))
                if denom_all is None:
                    denom_all = vb.index_select(0, idx).sqrt().mul_(isbc2_scalar).add_(eps)
                lr_eff = (lr * col_scales) if col_scales is not None else None
                for s0 in range(0, M, tile):
                    s1 = min(M, s0 + tile)
                    i_c = idx[s0:s1]
                    g_c = self._gather_grad_slice(plan, i_c, s0, s1)
                    denom = denom_all[s0:s1].view(vshape)
                    p_c = p.data.index_select(0, i_c)
                    if lr_eff is not None:
                        p_c.sub_(g_c.div_(denom).mul_(lr_eff))
                    else:
                        p_c.addcdiv_(g_c, denom, value=-lr)
                    if cmin is not None or cmax is not None:
                        p_c.clamp_(min=cmin, max=cmax)
                    p.data.index_copy_(0, i_c, p_c)

            elif mode == "lazy_v":
                v_buf = st["exp_avg_sq"]
                v_is_bf16 = v_buf.dtype == torch.bfloat16
                sr_gen = self._sr_pool.get(p.device) if use_sr_bf16 else None
                lr_eff = (lr * col_scales) if col_scales is not None else None
                for s0 in range(0, M, tile):
                    s1 = min(M, s0 + tile)
                    i_c = idx[s0:s1]
                    g_c = self._gather_grad_slice(plan, i_c, s0, s1)
                    v_raw = v_buf.index_select(0, i_c)
                    v_c = v_raw.float() if v_is_bf16 else v_raw
                    b2_c = b2_pow[s0:s1].view(vshape)
                    v_c.mul_(b2_c).mul_(b2).addcmul_(g_c, g_c, value=1.0 - b2)

                    denom = v_c.sqrt().mul_(isbc2_scalar).add_(eps)
                    p_c = p.data.index_select(0, i_c)
                    if lr_eff is not None:
                        denom.reciprocal_().mul_(g_c).mul_(lr_eff)
                        p_c.sub_(denom)
                    else:
                        p_c.addcdiv_(g_c, denom, value=-lr)
                    if cmin is not None or cmax is not None:
                        p_c.clamp_(min=cmin, max=cmax)
                    p.data.index_copy_(0, i_c, p_c)
                    v_buf.index_copy_(
                        0, i_c, fp32_to_bf16_sr(v_c, generator=sr_gen) if use_sr_bf16 else v_c
                    )

            else:  # z_geom
                r = b1 / math.sqrt(b2)
                m_buf = st["exp_avg"]
                v_buf = st["exp_avg_sq"]
                for s0 in range(0, M, tile):
                    s1 = min(M, s0 + tile)
                    i_c = idx[s0:s1]
                    g_c = self._gather_grad_slice(plan, i_c, s0, s1)

                    m_c = m_buf.index_select(0, i_c)
                    v_c = v_buf.index_select(0, i_c)
                    b1_c = b1_pow[s0:s1].view(vshape)
                    b2_c = b2_pow[s0:s1].view(vshape)

                    # Catch up missed dark steps Delta = t - 1 - a
                    m_c.mul_(b1_c)
                    v_c.mul_(b2_c)
                    if eps == 0.0:
                        old_ratio = torch.where(v_c > 0.0, m_c / v_c.sqrt().clamp_min(1e-38), torch.zeros_like(m_c))
                    else:
                        old_ratio = m_c / (v_c.sqrt().add_(eps))

                    # Fold step t gradient
                    m_c.mul_(b1).add_(g_c, alpha=1.0 - b1)
                    v_c.mul_(b2).addcmul_(g_c, g_c, value=1.0 - b2)
                    if eps == 0.0:
                        new_ratio = torch.where(v_c > 0.0, m_c / v_c.sqrt().clamp_min(1e-38), torch.zeros_like(m_c))
                    else:
                        new_ratio = m_c / (v_c.sqrt().add_(eps))

                    delta_r = new_ratio.sub_(old_ratio, alpha=r)
                    if col_scales is not None:
                        delta_r.mul_(col_scales)

                    p_c = p.data.index_select(0, i_c)
                    p_c.add_(delta_r, alpha=-eff_scale)
                    if cmin is not None or cmax is not None:
                        p_c.clamp_(min=cmin, max=cmax)
                    p.data.index_copy_(0, i_c, p_c)
                    m_buf.index_copy_(0, i_c, m_c)
                    v_buf.index_copy_(0, i_c, v_c)

            if self._param_uses_shared_clock(p, cgroup):
                assert cgroup is not None
                clocks_to_stamp[cgroup] = (clk, idx)
            else:
                clk.index_fill_(0, idx, t)

        for clk, idx in clocks_to_stamp.values():
            clk.index_fill_(0, idx, t)

        return loss

    @staticmethod
    def _gather_grad_slice(plan: dict, i_c: torch.Tensor, s0: int, s1: int) -> torch.Tensor:
        if plan["is_compact"]:
            sel = plan["sel"]
            g_src = plan["grad_src"]
            g_c = (g_src.index_select(0, sel[s0:s1]) if sel is not None else g_src[s0:s1]).float()
        elif plan["is_sparse"]:
            g_c = plan["sp_vals"][s0:s1].float()
        else:
            g_c = plan["grad_src"].index_select(0, i_c).float()
        torch.nan_to_num_(g_c, nan=0.0, posinf=0.0, neginf=0.0)
        return g_c

    @staticmethod
    def _apply_dense_update(
        p_data: torch.Tensor,
        mb: torch.Tensor,
        denom: torch.Tensor,
        lr: float,
        bc1: float,
        col_scales: Optional[torch.Tensor],
        cmin: Optional[float],
        cmax: Optional[float],
    ) -> None:
        step_size = lr / max(bc1, 1e-30)
        if col_scales is not None:
            denom.reciprocal_().mul_(mb).mul_(col_scales * step_size)
            p_data.sub_(denom)
        else:
            p_data.addcdiv_(mb, denom, value=-step_size)
        if cmin is not None or cmax is not None:
            p_data.clamp_(min=cmin, max=cmax)
