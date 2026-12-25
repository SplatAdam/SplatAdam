"""IEEE-754 unbiased BF16 stochastic rounding with isolated RNG management.

Standard round-to-nearest-even (RTNE) BF16 has ULP 2^-8 = 0.00391 below 1.0
(half-ULP 0.00195 > 1 - beta2 = 0.001), freezing single-step exponential decay
v <- beta2 * v. Adding uniform 16-bit integer noise u ~ U{0, ..., 65535} to the
IEEE-754 binary32 bit pattern before masking the lower 16 bits restores unbiased
expectation E[SR_BF16(x)] = x identically for all finite normal FP32 values.

A dedicated `torch.Generator` is maintained per device inside `SplatAdam` so that
stochastic rounding never mutates PyTorch's global RNG stream (e.g., camera order
or densification split sampling) and is fully serialized in `state_dict()`.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch


def check_bf16_support(device: torch.device) -> None:
    """Validate that `device` supports bfloat16 storage and FP32<->BF16 conversion."""
    dev = torch.device(device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested for sr_bf16, but CUDA is unavailable.")
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        major, minor = torch.cuda.get_device_capability(idx)
        # Note: bfloat16 storage & cast works on Ampere+ (sm_80) natively;
        # on pre-Ampere GPUs torch.cuda.is_bf16_supported() may be False.
        if major < 8 and not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                f"Mode 'sr_bf16' requires bfloat16 support, but CUDA device {idx} "
                f"(compute capability {major}.{minor}) does not report BF16 support. "
                f"Use mode='fp32' or mode='pooled' instead."
            )
    elif dev.type not in ("cpu", "mps"):
        # Verify by running a tiny probe conversion
        try:
            _ = torch.ones(1, device=dev, dtype=torch.float32).to(torch.bfloat16).float()
        except Exception as exc:
            raise RuntimeError(
                f"Device '{dev}' does not support bfloat16 required for mode='sr_bf16': {exc}"
            ) from exc


def fp32_to_bf16_sr(
    x: torch.Tensor,
    generator: Optional[torch.Generator] = None,
    rand_u16: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Unbiased IEEE-754 stochastic rounding from FP32 tensor to BF16.

    Args:
        x: Contiguous or non-contiguous float32 tensor (typically non-negative `v`).
        generator: Dedicated `torch.Generator` on `x.device` (isolates RNG from host).
        rand_u16: Optional explicit int32 tensor of uniform integers in [0, 65535] with
                  shape `x.shape` (used in deterministic equivalence tests).

    Returns:
        `torch.bfloat16` tensor with E[out.float()] == x for finite normal inputs.
    """
    if x.dtype != torch.float32:
        x = x.float()
    x_contig = x.contiguous()
    bits = x_contig.view(torch.int32)
    if rand_u16 is not None:
        if rand_u16.shape != bits.shape:
            raise ValueError(f"rand_u16 shape {tuple(rand_u16.shape)} != x shape {tuple(bits.shape)}")
        rnd = rand_u16.to(device=bits.device, dtype=torch.int32).clone()
    else:
        rnd = torch.randint(
            0,
            65536,
            bits.shape,
            device=bits.device,
            dtype=torch.int32,
            generator=generator,
        )
    # Preserve exact zeros and handle finite values without overflowing into NaN.
    # For finite normals/subnormals, adding u in [0, 65535] and masking -65536 (0xFFFF0000)
    # rounds up with probability frac_16 / 65536.
    rnd.add_(bits).bitwise_and_(-65536)
    return rnd.view(torch.float32).to(torch.bfloat16)


class SRGeneratorPool:
    """Manages isolated per-device `torch.Generator` instances for stochastic rounding."""

    def __init__(self, seed: int = 20250101):
        self.base_seed = int(seed)
        self._generators: Dict[str, torch.Generator] = {}

    def _key(self, device: torch.device) -> str:
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        return str(dev)

    def get(self, device: torch.device) -> torch.Generator:
        key = self._key(device)
        gen = self._generators.get(key)
        if gen is None:
            gen = torch.Generator(device=key)
            gen.manual_seed(self.base_seed)
            self._generators[key] = gen
        return gen

    def state_dict(self) -> dict:
        return {
            "base_seed": int(self.base_seed),
            "states": {k: g.get_state().cpu().clone() for k, g in self._generators.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        self.base_seed = int(state.get("base_seed", self.base_seed))
        self._generators.clear()
        for k, s_tensor in state.get("states", {}).items():
            try:
                dev = torch.device(k)
                if dev.type == "cuda" and not torch.cuda.is_available():
                    continue
                gen = torch.Generator(device=k)
                gen.set_state(s_tensor.to(dtype=torch.uint8, device="cpu"))
                self._generators[k] = gen
            except Exception:
                # Fallback if saved device index differs on restore: re-seed cleanly on first use
                continue
