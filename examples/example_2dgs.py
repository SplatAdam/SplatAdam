"""Minimal Official 2DGS integration snippet (matches patches/2dgs_official.patch).

Apply in `2d-gaussian-splatting/train.py`:
  1. Import `attach_2dgs` from `splatadam.adapters`.
  2. Call `zopt = attach_2dgs(gaussians, opt, mode="fp32")` right after `gaussians.training_setup(opt)`
     and BEFORE `gaussians.restore(model_params, opt)`.
  3. Replace `gaussians.optimizer.step()` with `zopt.step(visibility=visibility_filter)`.
"""

import os
from splatadam.adapters import attach_2dgs


def integrate_2dgs_example(gaussians, opt, checkpoint=None):
    gaussians.training_setup(opt)
    zopt = attach_2dgs(gaussians, opt, mode=os.environ.get("SPLATADAM_MODE", "fp32"))
    if checkpoint:
        import torch

        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
    return zopt


# Inside the training loop (replacing `gaussians.optimizer.step()`):
#   zopt.step(visibility=visibility_filter)
#   gaussians.optimizer.zero_grad(set_to_none=True)
#
# Optional compact-gradient path for custom 2DGS renderers:
#   zopt.step_compact(visible_indices, {"xyz": g_xyz, "scaling": g_scale, ...})
