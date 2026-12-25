"""Minimal Graphdeco 3DGS integration snippet (matches patches/3dgs_graphdeco.patch).

Apply in `gaussian-splatting/train.py`:
  1. Import `attach_3dgs` from `splatadam.adapters`.
  2. Call `zopt = attach_3dgs(gaussians, opt, mode="fp32")` right after `gaussians.training_setup(opt)`
     and BEFORE `gaussians.restore(model_params, opt)`.
  3. Replace `gaussians.optimizer.step()` with `zopt.step(visibility=visibility_filter)`.
"""

import os
from splatadam.adapters import attach_3dgs


def integrate_3dgs_example(gaussians, opt, checkpoint=None):
    gaussians.training_setup(opt)
    zopt = attach_3dgs(gaussians, opt, mode=os.environ.get("SPLATADAM_MODE", "fp32"))
    if checkpoint:
        import torch

        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
    return zopt


# Inside the training loop (replacing `gaussians.optimizer.step()`):
#   zopt.step(visibility=visibility_filter)
#   gaussians.optimizer.zero_grad(set_to_none=True)
