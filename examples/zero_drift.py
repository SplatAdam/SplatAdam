"""Reproduce the website's 20-step scalar geometry example on CPU."""
import torch
from splatadam import SplatAdam


def trajectory():
    # The loss x²/2 is observed twice. All other steps have a zero gradient.
    x = torch.nn.Parameter(torch.tensor([[1.0]]))
    z = torch.nn.Parameter(x.detach().clone())
    dense = torch.optim.Adam([x], lr=0.1, eps=0.0)
    sparse = SplatAdam(
        [{"params": [z], "role": "geometry", "lr": 0.1, "lr_schedule": [0.1] * 20}],
        eps=0.0,
    )
    for step in range(1, 21):
        active = step in (1, 12)
        # Each optimizer evaluates the gradient at its own current coordinate.
        x.grad = x.detach().clone() if active else torch.zeros_like(x)
        z.grad = z.detach().clone() if active else torch.zeros_like(z)
        dense.step()
        sparse.step(visibility=torch.tensor([active]))
        yield step, active, x.item(), z.item()


if __name__ == "__main__":
    rows = list(trajectory())
    print("step  observed  Dense Adam   SplatAdam")
    for step, active, x, z in rows:
        print(f"{step:4}  {str(active):>8}  {x:10.6f}  {z:10.6f}")
    assert len({row[3] for row in rows[:11]}) == 1
    assert len({row[3] for row in rows[11:]}) == 1
    assert abs(rows[10][2] - 0.564344) < 1e-5
    assert abs(rows[-1][3] - 0.350604) < 1e-5
