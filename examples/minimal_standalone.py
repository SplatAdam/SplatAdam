"""Minimal standalone usage of SplatAdam without any external GS framework."""

import torch
from splatadam import SplatAdam, build_expon_lr_schedule


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N = 1024
    T = 20

    xyz = torch.nn.Parameter(torch.randn(N, 3, device=device))
    scaling = torch.nn.Parameter(torch.randn(N, 3, device=device))
    rotation = torch.nn.Parameter(torch.randn(N, 4, device=device))
    opacity = torch.nn.Parameter(torch.full((N, 1), -2.0, device=device))
    f_dc = torch.nn.Parameter(torch.randn(N, 1, 3, device=device))
    f_rest = torch.nn.Parameter(torch.randn(N, 15, 3, device=device))

    xyz_lrs = build_expon_lr_schedule(total_steps=T, lr_init=1.6e-3, lr_final=1.6e-5)

    opt = SplatAdam(
        [
            {"params": [xyz], "lr": xyz_lrs[0], "role": "geometry", "lr_schedule": xyz_lrs, "name": "xyz"},
            {"params": [scaling], "lr": 5e-3, "role": "geometry", "name": "scaling"},
            {"params": [rotation], "lr": 1e-3, "role": "geometry", "name": "rotation"},
            {"params": [opacity], "lr": 5e-2, "role": "opacity", "name": "opacity"},
            {"params": [f_dc], "lr": 2.5e-3, "role": "sh_dc", "name": "f_dc"},
            {"params": [f_rest], "lr": 1.25e-4, "role": "sh_rest", "name": "f_rest"},
        ],
        betas=(0.9, 0.999),
        eps=1e-15,
        mode="fp32",  # or "sr_bf16" or "pooled"
    )

    for t in range(T):
        vis = torch.rand(N, device=device) < 0.25
        for p in (xyz, scaling, rotation, opacity, f_dc, f_rest):
            g = torch.randn_like(p) * 0.01
            p.grad = g * vis.view((N,) + (1,) * (p.ndim - 1)).float()
        opt.step(visibility=vis)
        opt.zero_grad(set_to_none=True)

    print(f"Completed {opt.global_step} steps | state = {opt.state_bytes_per_gaussian(N):.1f} B/Gaussian")


if __name__ == "__main__":
    main()
