"""Check the equilibrium-coordinate identity against two real optimizers on CPU."""
import math

import torch
from splatadam import SplatAdam


def trajectory(reobserve=True):
    # Each optimizer evaluates x²/2 at its own coordinate when observed.
    x = torch.nn.Parameter(torch.tensor([[1.0]]))
    z = torch.nn.Parameter(x.detach().clone())
    dense = torch.optim.Adam([x], lr=0.1, eps=0.0)
    sparse = SplatAdam(
        [{"params": [z], "role": "geometry", "lr": 0.1, "lr_schedule": [0.1] * 20}],
        eps=0.0,
    )
    for step in range(1, 21):
        active = step == 1 or (reobserve and step == 12)
        x.grad = x.detach().clone() if active else torch.zeros_like(x)
        z.grad = z.detach().clone() if active else torch.zeros_like(z)
        dense.step()
        sparse.step(visibility=torch.tensor([active]))
        yield step, active, x.item(), z.item()


def first_endpoint():
    """Compute the step-20 endpoint from the first observation alone."""
    beta1, beta2, lr = 0.9, 0.999, 0.1
    r = beta1 / math.sqrt(beta2)
    # First gradient is 1. The remaining gradient sequence is assumed to be zero.
    q1 = (1 - beta1) / math.sqrt(1 - beta2)
    F1 = sum(
        r ** (s - 1) * lr * math.sqrt(1 - beta2**s) / (1 - beta1**s)
        for s in range(2, 21)
    )
    return 1 - lr - F1 * q1


if __name__ == "__main__":
    endpoint = first_endpoint()
    print(f"Step 1 analytic prediction for step 20: {endpoint:.6f}")
    for reobserve in (False, True):
        rows = list(trajectory(reobserve))
        print("\nObserved at steps 1 and 12" if reobserve else "\nObserved at step 1 only")
        print("step  observed  Dense Adam   SplatAdam")
        for step, active, x, z in rows:
            print(f"{step:4}  {str(active):>8}  {x:10.6f}  {z:10.6f}")
        assert abs(rows[0][3] - endpoint) < 1e-6
        assert abs(rows[10][2] - 0.564344) < 1e-5
        for prev, cur in zip(rows, rows[1:]):
            if not cur[1]:
                assert prev[3] == cur[3]
        if not reobserve:
            assert abs(rows[-1][2] - endpoint) < 1e-6
        else:
            assert abs(rows[-1][3] - 0.350604) < 1e-5
            assert abs(rows[-1][2] - rows[-1][3]) > 0.01
