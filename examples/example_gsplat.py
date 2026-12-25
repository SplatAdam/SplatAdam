"""Minimal gsplat integration snippet (matches patches/gsplat_simple_trainer.patch).

Apply in `gsplat/examples/simple_trainer.py`:
  1. Import `attach_gsplat` from `splatadam.adapters`.
  2. Call `self.splatadam = attach_gsplat(self.splats, self.optimizers, max_steps=cfg.max_steps, mode="fp32")`
     right after `create_splats_with_optimizers(...)` and BEFORE `strategy.check_sanity(...)`.
  3. Replace the per-optimizer step loop with:
       self.splatadam.step(info=info, packed=cfg.packed, active_sh_degree=sh_degree_to_use)
       self.splatadam.zero_grad(set_to_none=True)
"""

import os
from splatadam.adapters import attach_gsplat


def integrate_gsplat_example(splats, optimizers, cfg):
    return attach_gsplat(
        splats,
        optimizers,
        max_steps=cfg.max_steps,
        mode=os.environ.get("SPLATADAM_MODE", "fp32"),
    )


# Checkpointing & resume with gsplat:
#   torch.save({"splats": splats.state_dict(), "splatadam": splatadam.state_dict()}, "ckpt.pt")
#   ckpt = torch.load("ckpt.pt")
#   splats.load_state_dict(ckpt["splats"])
#   splatadam.load_state_dict(ckpt["splatadam"])
