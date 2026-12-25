# Why equilibrium coordinates have zero drift

[Paper · arXiv:2612.37051](https://arxiv.org/abs/2612.37051) · [Interactive check](https://splatadam.github.io/SplatAdam/#method) · [CPU example](../examples/zero_drift.py) · [Numerical tests](../tests/test_equivalence.py) · [Implementation](../src/splatadam/optimizer.py)

Suppose a Gaussian has just received its last gradient for a while. Freezing the current position keeps the value Adam reached **so far**. We instead store the position Adam **would reach** if its future gradients were zero. That position can be computed at the last observation. It is available for visibility testing before the renderer knows which Gaussians are active.

## 1. Sum the conditional motion

Consider one geometric coordinate with a known sequence of learning rates $\eta_1,\dots,\eta_T$, fixed Adam coefficients $0<\beta_1,\beta_2<1$, exact arithmetic, and $\epsilon=0$. There is no weight decay or external coordinate change. Take $0/0=0$ for zero moment history.

$$
q_t=\frac{m_t}{\sqrt{v_t}},\qquad
r=\frac{\beta_1}{\sqrt{\beta_2}},\qquad
b_t=\frac{\sqrt{1-\beta_2^t}}{1-\beta_1^t},\qquad
x_t=x_{t-1}-\eta_t b_t q_t.
$$

If the next $k$ gradients are zero, the Adam recurrences give $m_{t+k}=\beta_1^k m_t$ and $v_{t+k}=\beta_2^k v_t$. Consequently $q_{t+k}=r^k q_t$. Under zero gradients for the rest of the schedule, sum all remaining displacements to get the equilibrium coordinate

$$
z_t=x_t-F_t q_t,\qquad
F_t=\sum_{s=t+1}^{T} r^{s-t}\eta_s b_s.
$$

The scalar $F_t$ depends only on the schedule and Adam coefficients. All coordinates sharing them use the same table. Factoring out the first power of $r$ gives a single backward pass

$$
F_T=0,\qquad F_{t-1}=r(\eta_t b_t+F_t).
$$

## 2. Prove the invariant

**Claim.** At any step with $g_t=0$, the equilibrium coordinate satisfies $z_t=z_{t-1}$.

**Proof.** Since $q_t=rq_{t-1}$ on this step,

$$
\begin{aligned}
z_t &= x_t-F_t q_t \\
    &= x_{t-1}-(\eta_t b_t+F_t)r q_{t-1} \\
    &= x_{t-1}-F_{t-1}q_{t-1} \\
    &= z_{t-1}.
\end{aligned}
$$

The cancellation uses only the local recurrence. Applying it repeatedly covers an arbitrarily long inactive interval. A later nonzero observation revises the conditional endpoint.

## 3. Update on reactivation

For a last active step $a$ and next active step $t$, decay the saved moments through $t-1$ with $\Delta=t-1-a$. Let $\tilde m=\beta_1^\Delta m_a$ and $\tilde v=\beta_2^\Delta v_a$. After incorporating the new gradient into $m_t,v_t$, the active-row update is

$$
z_t=z_a-(\eta_t b_t+F_t)
\left(\frac{m_t}{\sqrt{v_t}}-r\frac{\tilde m}{\sqrt{\tilde v}}\right).
$$

This uses the difference between the observed and predicted normalized moments. Only active rows need this write. With active indices available, the geometry and appearance updates cost $O(M)$ for $M$ active primitives. Visibility scanning and dense opacity still cost $O(N)$ for $N$ total primitives. The state savings come from how spherical-harmonic moments are stored.

## 4. Verify the prediction

Run `python examples/zero_drift.py` with the package installed. The scalar starts at 1 with zero moments. The observed loss is $x^2/2$, the learning rate is 0.1, the schedule has 20 steps, and $(\beta_1,\beta_2)=(0.9,0.999)$.

| Observed steps | Method | Step 1 | Step 11 | Step 20 |
| --- | --- | ---: | ---: | ---: |
| 1 | Dense Adam | 0.900000 | 0.564344 | 0.469667 |
| 1 | SplatAdam | **0.469667** | **0.469667** | **0.469667** |
| 1 and 12 | Dense Adam | 0.900000 | 0.564344 | 0.333918 |
| 1 and 12 | SplatAdam | 0.469667 | 0.469667 | 0.350604 |

**Endpoint equality has separate assumptions.** For the same initial point, zero initial moments, the same prescribed gradient sequence and a finite schedule with $F_T=0$, the definition gives $z_T=x_T$. In the second experiment, each optimizer evaluates the gradient at its own coordinate on step 12. They then receive different gradients.

**Scene training.** Rendering from $z$ changes visibility and gradients. The scene experiments use a continuing learning-rate tail and $\epsilon=10^{-15}$. For that tail the local recurrence persists but $F_T$ generally differs from zero at the last training step. With positive epsilon, cancellation on an explicitly processed zero can be approximate. Skipped rows are left unchanged by construction.
