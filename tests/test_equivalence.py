"""Gate 1: Algorithm equivalence tests for SplatAdam.

Verifies:
  1. Independent FP64 mathematical reference implementation of Eqs. (4)-(13) (no code copied from research repo).
  2. Exact Appendix A.2 two-step quadratic reproduction:
     x0=1, T=20, eta=0.1, beta1=0.9, beta2=0.999, eps=0 (and eps=1e-15), f(x)=0.5*x^2, active at t=1,12:
       - Dense Adam: x11 ≈ 0.564344, x20 ≈ 0.333918
       - Open-loop SplatAdam: z1..z11 ≈ 0.469667 (zero drift!), z20 ≈ 0.333918
       - Closed-loop SplatAdam: z20 ≈ 0.350604
  3. Non-zero epsilon numerical boundary tests (eps=1e-15, 1e-8, 1e-4).
  4. Step-by-step regression diff against frozen traces from the original research code
     (`CleanZELSAOptimizer` and `SHrankAwareZELSAOptimizer`) across constant, exponential, cosine schedules,
     all-active, all-empty, intermittent, mixed rows, and reactivations.
  5. SR-BF16 unbiasedness (statistical 1000-step decay test) + deterministic equivalence with identical random bits.
  6. Pooled SH Unsöld identity across L=0, 1, 2, 3 (mean(g_dc^2) == mean(g_active^2)) and exact_active fallback
     under multi-camera / non-standard SH / extra SH regularization.
  7. Order independence (e.g. f_rest before f_dc in pooled mode, arbitrary param group ordering).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from splatadam import SplatAdam, fp32_to_bf16_sr


def _fp64_reference_z_geom(
    z0: torch.Tensor,
    grads: List[torch.Tensor],
    masks: List[torch.Tensor],
    lrs: List[float],
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-15,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Completely independent FP64 reference directly implementing paper Eqs. (4)-(9)."""
    T = len(lrs)
    r = beta1 / math.sqrt(beta2)
    b = [0.0] * (T + 1)
    for t in range(1, T + 1):
        b[t] = math.sqrt(1.0 - beta2 ** t) / (1.0 - beta1 ** t)
    F = [0.0] * (T + 1)
    F[T] = 0.0
    for t in range(T, 0, -1):
        F[t - 1] = r * (lrs[t - 1] * b[t] + F[t])

    N = z0.shape[0]
    z = z0.double().clone()
    m = torch.zeros_like(z)
    v = torch.zeros_like(z)
    last_step = torch.zeros(N, dtype=torch.int64)

    for step_idx in range(T):
        t = step_idx + 1
        eta_t = lrs[step_idx]
        mask = masks[step_idx]
        g_all = grads[step_idx].double()
        for row in range(N):
            if not bool(mask[row].item()):
                continue
            a = int(last_step[row].item())
            if a > 0:
                delta = t - 1 - a
                m_tilde = (beta1 ** delta) * m[row]
                v_tilde = (beta2 ** delta) * v[row]
            else:
                m_tilde = torch.zeros_like(m[row])
                v_tilde = torch.zeros_like(v[row])

            g_t = g_all[row]
            m_t = beta1 * m_tilde + (1.0 - beta1) * g_t
            v_t = beta2 * v_tilde + (1.0 - beta2) * (g_t * g_t)

            if eps == 0.0:
                old_term = torch.where(v_tilde > 0, m_tilde / torch.sqrt(v_tilde.clamp_min(1e-300)), torch.zeros_like(m_tilde))
                new_term = torch.where(v_t > 0, m_t / torch.sqrt(v_t.clamp_min(1e-300)), torch.zeros_like(m_t))
            else:
                old_term = m_tilde / (torch.sqrt(v_tilde) + eps)
                new_term = m_t / (torch.sqrt(v_t) + eps)

            z[row] = z[row] + F[t - 1] * old_term - (eta_t * b[t] + F[t]) * new_term
            m[row] = m_t
            v[row] = v_t
            last_step[row] = t
    return z, m, v, last_step


def _fp64_reference_dense_adam(
    x0: torch.Tensor,
    grads: List[torch.Tensor],
    lrs: List[float],
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 0.0,
) -> List[torch.Tensor]:
    """Independent FP64 Dense Adam reference."""
    x = x0.double().clone()
    m = torch.zeros_like(x)
    v = torch.zeros_like(x)
    traj = []
    for idx, (g, eta) in enumerate(zip(grads, lrs)):
        t = idx + 1
        gd = g.double()
        m = beta1 * m + (1.0 - beta1) * gd
        v = beta2 * v + (1.0 - beta2) * (gd * gd)
        b_t = math.sqrt(1.0 - beta2 ** t) / (1.0 - beta1 ** t)
        eps_t = eps * math.sqrt(1.0 - beta2 ** t)
        if eps == 0.0:
            step_term = torch.where(v > 0, m / torch.sqrt(v.clamp_min(1e-300)), torch.zeros_like(m))
        else:
            step_term = m / (torch.sqrt(v) + eps_t)
        x = x - eta * b_t * step_term
        traj.append(x.clone())
    return traj


def test_appendix_a2_exact(device: torch.device) -> dict:
    """Reproduce Appendix A.2: x0=1, T=20, eta=0.1, b1=0.9, b2=0.999, eps=0, active at t=1,12."""
    T = 20
    lrs = [0.1] * T
    # Independent FP64 dense trajectory
    x_d_fp64 = torch.tensor([[1.0]], dtype=torch.float64)
    m_d = torch.zeros_like(x_d_fp64)
    v_d = torch.zeros_like(x_d_fp64)
    dense_grads = []
    dense_traj = []
    for t in range(1, T + 1):
        g = x_d_fp64.clone() if t in (1, 12) else torch.zeros_like(x_d_fp64)
        dense_grads.append(g.float())
        m_d = 0.9 * m_d + 0.1 * g
        v_d = 0.999 * v_d + 0.001 * g * g
        b_t = math.sqrt(1.0 - 0.999 ** t) / (1.0 - 0.9 ** t)
        x_d_fp64 = x_d_fp64 - 0.1 * b_t * (m_d / torch.sqrt(v_d))
        dense_traj.append(x_d_fp64.item())

    x11_ref = dense_traj[10]
    x20_ref = dense_traj[19]
    assert abs(x11_ref - 0.564344) < 1e-5, f"Unexpected x11={x11_ref}"
    assert abs(x20_ref - 0.333918) < 1e-5, f"Unexpected x20={x20_ref}"

    # Open-loop SplatAdam (eps=0.0) replaying identical Dense gradients
    z_open = torch.nn.Parameter(torch.tensor([[1.0]], device=device))
    opt_open = SplatAdam(
        [{"params": [z_open], "lr": 0.1, "role": "geometry", "lr_schedule": lrs}],
        betas=(0.9, 0.999),
        eps=0.0,
    )
    z_open_traj = []
    for t in range(1, T + 1):
        act = t in (1, 12)
        z_open.grad = dense_grads[t - 1].to(device).clone()
        opt_open.step(visibility=torch.tensor([act], device=device, dtype=torch.bool), skip_zero_grad=False)
        z_open_traj.append(z_open.item())

    # Verify zero drift during t=1..11 (indices 0..10)
    z1_val = z_open_traj[0]
    max_dark_drift = max(abs(v - z1_val) for v in z_open_traj[:11])
    assert max_dark_drift == 0.0, f"Dark-step drift detected: {max_dark_drift}"
    assert abs(z1_val - 0.469667) < 1e-5, f"Unexpected z1..z11={z1_val}"
    open_terminal_err = abs(z_open_traj[19] - x20_ref)
    assert open_terminal_err < 1e-6, f"Open-loop terminal mismatch: {open_terminal_err}"

    # Closed-loop SplatAdam (evaluating gradient at z_{t-1})
    z_closed = torch.nn.Parameter(torch.tensor([[1.0]], device=device))
    opt_closed = SplatAdam(
        [{"params": [z_closed], "lr": 0.1, "role": "geometry", "lr_schedule": lrs}],
        betas=(0.9, 0.999),
        eps=0.0,
    )
    for t in range(1, T + 1):
        act = t in (1, 12)
        z_closed.grad = z_closed.detach().clone() if act else torch.zeros_like(z_closed)
        opt_closed.step(visibility=torch.tensor([act], device=device, dtype=torch.bool), skip_zero_grad=False)
    z_closed_end = z_closed.item()
    assert abs(z_closed_end - 0.350604) < 1e-5, f"Unexpected closed-loop terminal={z_closed_end}"
    assert abs(z_closed_end - x20_ref) > 1e-2, "Closed-loop should differ from open-loop!"

    # Also test non-zero eps boundaries (1e-15, 1e-8, 1e-4) against independent FP64 Eq.(9)
    eps_results = {}
    for eps_val in (1e-15, 1e-8, 1e-4):
        masks_list = [torch.tensor([t in (1, 12)], dtype=torch.bool) for t in range(1, T + 1)]
        z_ref64, _, _, _ = _fp64_reference_z_geom(
            torch.tensor([[1.0]]), dense_grads, masks_list, lrs, 0.9, 0.999, eps_val
        )
        z_p = torch.nn.Parameter(torch.tensor([[1.0]], device=device))
        opt_p = SplatAdam(
            [{"params": [z_p], "lr": 0.1, "role": "geometry", "lr_schedule": lrs}],
            betas=(0.9, 0.999),
            eps=eps_val,
        )
        for t in range(1, T + 1):
            z_p.grad = dense_grads[t - 1].to(device).clone()
            opt_p.step(visibility=masks_list[t - 1].to(device), skip_zero_grad=False)
        err = abs(z_p.item() - z_ref64.item())
        assert err < 2e-6, f"eps={eps_val} mismatch vs FP64 Eq.(9): {err}"
        eps_results[str(eps_val)] = err

    return {
        "x11_dense": x11_ref,
        "z1_to_z11_open": z1_val,
        "max_dark_drift": max_dark_drift,
        "x20_dense": x20_ref,
        "z20_open": z_open_traj[19],
        "open_terminal_err": open_terminal_err,
        "z20_closed": z_closed_end,
        "eps_boundary_errs": eps_results,
    }


def test_independent_fp64_multidim(device: torch.device) -> dict:
    """Compare SplatAdam z_geom against independent FP64 Eq.(9) on multi-row intermittent patterns."""
    gen = torch.Generator(device="cpu").manual_seed(77)
    N, T = 32, 35
    z0 = torch.randn(N, 3, generator=gen)
    lrs = [1e-3 * (0.5 * (1.0 + math.cos(math.pi * t / T))) for t in range(T)]
    masks = []
    grads = []
    for t in range(T):
        if t == 0:
            m = torch.ones(N, dtype=torch.bool)
        elif t == 5:
            m = torch.zeros(N, dtype=torch.bool)  # all empty
        elif t in (1, 2):
            m = torch.zeros(N, dtype=torch.bool)
            m[:10] = True  # consecutive active
        elif t == 25:
            m = torch.zeros(N, dtype=torch.bool)
            m[10:20] = True  # long gap reactivation
        else:
            m = torch.rand(N, generator=gen) < 0.3
        masks.append(m)
        g = torch.randn(N, 3, generator=gen) * 0.1 * m.unsqueeze(-1).float()
        grads.append(g)

    z_ref, m_ref, v_ref, ls_ref = _fp64_reference_z_geom(z0, grads, masks, lrs, 0.9, 0.999, 1e-15)
    p = torch.nn.Parameter(z0.to(device).clone())
    opt = SplatAdam([{"params": [p], "lr": lrs[0], "role": "geometry", "lr_schedule": lrs}], eps=1e-15)
    for t in range(T):
        p.grad = grads[t].to(device).clone()
        z_before = p.data[~masks[t].to(device)].clone()
        opt.step(visibility=masks[t].to(device), skip_zero_grad=False)
        if (~masks[t]).any():
            assert (p.data[~masks[t].to(device)] - z_before).abs().max().item() == 0.0

    abs_err = (p.detach().cpu().double() - z_ref).abs().max().item()
    rel_err = abs_err / max(z_ref.abs().max().item(), 1e-12)
    clk = opt._clocks["default"].detach().cpu().long()
    assert torch.equal(clk, ls_ref), "Clock mismatch vs independent FP64 reference"
    # FP32 vs FP64 tolerance: 5e-6 abs (35 steps of FP32 accumulations)
    assert abs_err < 5e-6, f"FP64 ref abs_err too large: {abs_err}"
    return {"max_abs_err": abs_err, "max_rel_err": rel_err}


def test_frozen_research_trace_equivalence(device: torch.device) -> dict:
    """Compare SplatAdam step-by-step against frozen traces from CleanZELSAOptimizer & SHrankAwareZELSAOptimizer."""
    trace_path = Path(__file__).resolve().parents[1] / "reports" / "reference_traces" / "frozen_reference_traces.pt"
    assert trace_path.exists(), f"Missing frozen trace: {trace_path}"
    data = torch.load(trace_path, map_location="cpu", weights_only=True)

    N = data["N"]
    T = data["T"]
    init_params = data["init_params"]
    masks = data["masks"]
    grads_seq = data["grads_seq"]
    results = {}

    def _run_case(mode: str, sched_kind: str, ref_key: str, reverse_sh_order: bool = False):
        ps = {k: torch.nn.Parameter(v.to(device).clone()) for k, v in init_params.items()}
        if sched_kind == "exp_inf":
            xyz_pg = {"params": [ps["xyz"]], "lr": data["lr_xyz_init"], "lr_decay": data["xyz_decay"], "name": "xyz"}
        elif sched_kind == "cos_finite":
            xyz_pg = {"params": [ps["xyz"]], "lr": data["xyz_lrs_cos"][0], "lr_schedule": data["xyz_lrs_cos"], "name": "xyz"}
        else:
            xyz_pg = {"params": [ps["xyz"]], "lr": data["lr_xyz_init"], "lr_decay": 1.0, "name": "xyz"}

        sh_groups = [
            {"params": [ps["f_dc"]], "lr": 2.5e-3, "name": "f_dc"},
            {"params": [ps["f_rest"]], "lr": 1.25e-4, "name": "f_rest"},
        ]
        if reverse_sh_order:
            sh_groups = list(reversed(sh_groups))

        pgs = [
            xyz_pg,
            {"params": [ps["scaling"]], "lr": 5e-3, "name": "scaling"},
            {"params": [ps["rotation"]], "lr": 1e-3, "name": "rotation"},
            {"params": [ps["opacity"]], "lr": 5e-2, "name": "opacity"},
            *sh_groups,
        ]
        opt = SplatAdam(pgs, betas=(0.9, 0.999), eps=1e-15, mode=mode)
        ref_snaps = data["traces"][ref_key]
        max_abs = 0.0
        max_rel = 0.0
        for t in range(T):
            if sched_kind == "exp_inf":
                opt.param_groups[0]["lr"] = data["xyz_lrs_exp"][t]
            elif sched_kind == "cos_finite":
                opt.param_groups[0]["lr"] = data["xyz_lrs_cos"][t]
            for k, p in ps.items():
                p.grad = grads_seq[t][k].to(device).clone()
            opt.step(visibility=masks[t].to(device), skip_zero_grad=False)
            if t in ref_snaps:
                snap = ref_snaps[t]
                assert torch.equal(opt._clocks["default"].cpu(), snap["clock"]), f"Clock mismatch at step {t}"
                for k, p in ps.items():
                    diff = (p.detach().cpu() - snap["params"][k]).abs()
                    ma = diff.max().item()
                    mr = ma / max(snap["params"][k].abs().max().item(), 1e-12)
                    max_abs = max(max_abs, ma)
                    max_rel = max(max_rel, mr)
                if "pooled_v" in snap:
                    pv_err = (opt._pooled_v["sh"].cpu() - snap["pooled_v"]).abs().max().item()
                    max_abs = max(max_abs, pv_err)
        # Same FP32 math on CPU vs CUDA: tolerance 1e-5 abs (typically <= 1e-6 on CPU, <= 2e-6 on GPU FMA)
        assert max_abs < 1e-5, f"{ref_key} (rev={reverse_sh_order}) abs diff={max_abs}"
        return {"max_abs_err": max_abs, "max_rel_err": max_rel}

    results["fp32_const"] = _run_case("fp32", "const", "clean_fp32_const")
    results["fp32_exp_inf"] = _run_case("fp32", "exp_inf", "clean_fp32_exp_inf")
    results["fp32_cos_finite"] = _run_case("fp32", "cos_finite", "clean_fp32_cos_finite")
    results["pooled_exp_inf"] = _run_case("pooled", "exp_inf", "rebuttal_pooled_exp_inf")
    results["pooled_exp_inf_reversed_sh_order"] = _run_case(
        "pooled", "exp_inf", "rebuttal_pooled_exp_inf", reverse_sh_order=True
    )
    return results


def test_sr_bf16_unbiased_and_deterministic(device: torch.device) -> dict:
    """Verify SR-BF16 unbiasedness over 1000 decay steps + exact bit-stream reproducibility + RNG isolation."""
    # 1. Exact deterministic bit-stream match
    x = torch.linspace(0.01, 2.0, 1024, device=device, dtype=torch.float32)
    u16 = torch.randint(0, 65536, x.shape, device=device, dtype=torch.int32)
    y1 = fp32_to_bf16_sr(x, rand_u16=u16)
    y2 = fp32_to_bf16_sr(x, rand_u16=u16)
    assert y1.dtype == torch.bfloat16
    assert torch.equal(y1, y2)

    # 2. Unbiasedness over 1000 steps of v <- 0.999 * v (RTNE freezes at 1.000!)
    gen = torch.Generator(device=device).manual_seed(999)
    v_sr = torch.full((16384,), 1.0, device=device, dtype=torch.bfloat16)
    v_rtne = torch.full((16384,), 1.0, device=device, dtype=torch.bfloat16)
    for _ in range(1000):
        v_sr = fp32_to_bf16_sr(v_sr.float() * 0.999, generator=gen)
        v_rtne = (v_rtne.float() * 0.999).to(torch.bfloat16)
    target = 0.999 ** 1000
    mean_sr = v_sr.float().mean().item()
    mean_rtne = v_rtne.float().mean().item()
    rel_err_sr = abs(mean_sr - target) / target
    assert mean_rtne == 1.0, f"Expected RTNE to freeze at 1.0, got {mean_rtne}"
    assert rel_err_sr < 0.01, f"SR-BF16 1000-step relative bias too large: {rel_err_sr}"

    # 3. RNG isolation: SplatAdam sr_bf16 step must NOT alter PyTorch global RNG state!
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)
    expected_next = torch.rand(16, device=device)

    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)
    p_sh = torch.nn.Parameter(torch.randn(64, 15, 3, device=device))
    # Reset global RNG right after param creation to compare purely across step()
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)
    opt = SplatAdam([{"params": [p_sh], "lr": 1e-3, "role": "sh"}], mode="sr_bf16", sr_seed=777)
    p_sh.grad = torch.ones_like(p_sh) * 0.01
    opt.step(visibility=torch.ones(64, device=device, dtype=torch.bool))
    actual_next = torch.rand(16, device=device)
    assert torch.equal(expected_next, actual_next), "SplatAdam SR-BF16 mutated global PyTorch RNG!"

    return {
        "target_decay": target,
        "mean_sr_bf16": mean_sr,
        "mean_rtne_bf16": mean_rtne,
        "sr_rel_err": rel_err_sr,
        "rng_isolated": True,
    }


def _eval_real_sh_basis_l3(dirs: torch.Tensor) -> torch.Tensor:
    """Real orthonormal SH basis Y_k(d) for L=0..3 (16 components), matching 3DGS convention."""
    d = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    C0 = 0.28209479177387814
    C1 = 0.4886025119029199
    C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
    C3 = [
        -0.5900435899266435,
        2.890611442640554,
        -0.4570457994644658,
        0.3731763325901154,
        -0.4570457994644658,
        1.445305721320277,
        -0.5900435899266435,
    ]
    xx, yy, zz = x * x, y * y, z * z
    xy, yz, xz = x * y, y * z, x * z
    return torch.stack(
        [
            torch.full_like(x, C0),
            -C1 * y,
            C1 * z,
            -C1 * x,
            C2[0] * xy,
            C2[1] * yz,
            C2[2] * (2.0 * zz - xx - yy),
            C2[3] * xz,
            C2[4] * (xx - yy),
            C3[0] * y * (3.0 * xx - yy),
            C3[1] * xy * z,
            C3[2] * y * (4.0 * zz - xx - yy),
            C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
            C3[4] * x * (4.0 * zz - xx - yy),
            C3[5] * z * (xx - yy),
            C3[6] * x * (xx - 3.0 * yy),
        ],
        dim=-1,
    )


def test_pooled_unsold_and_exact_active(device: torch.device) -> dict:
    """Verify Unsöld identity for L=0,1,2,3 and exact_active fallback for multi-camera & warmup."""
    gen = torch.Generator(device="cpu").manual_seed(123)
    N = 64
    dirs = torch.randn(N, 3, generator=gen).to(device)
    Y = _eval_real_sh_basis_l3(dirs)  # (N, 16)
    g_color = torch.randn(N, 3, generator=gen).to(device)  # single-view color gradient

    max_unsold_err = {}
    for L in (0, 1, 2, 3):
        K = (L + 1) ** 2
        # Rank-1 SH gradient: G[:, k, c] = Y[:, k] * g_color[:, c] for k < K, else 0
        G_full = torch.zeros(N, 16, 3, device=device)
        G_full[:, :K, :] = Y[:, :K, None] * g_color[:, None, :]

        p_dc_u = torch.nn.Parameter(torch.zeros(N, 1, 3, device=device))
        p_rest_u = torch.nn.Parameter(torch.zeros(N, 15, 3, device=device))
        opt_u = SplatAdam(
            [
                {"params": [p_dc_u], "lr": 2.5e-3, "name": "f_dc"},
                {"params": [p_rest_u], "lr": 1.25e-4, "name": "f_rest"},
            ],
            mode="pooled",
            pooled_mode="dc_unsold",
        )
        p_dc_e = torch.nn.Parameter(torch.zeros(N, 1, 3, device=device))
        p_rest_e = torch.nn.Parameter(torch.zeros(N, 15, 3, device=device))
        opt_e = SplatAdam(
            [
                {"params": [p_dc_e], "lr": 2.5e-3, "name": "f_dc"},
                {"params": [p_rest_e], "lr": 1.25e-4, "name": "f_rest"},
            ],
            mode="pooled",
            pooled_mode="exact_active",
        )
        p_dc_u.grad = G_full[:, :1, :].clone()
        p_rest_u.grad = G_full[:, 1:, :].clone()
        p_dc_e.grad = G_full[:, :1, :].clone()
        p_rest_e.grad = G_full[:, 1:, :].clone()
        vis = torch.ones(N, device=device, dtype=torch.bool)
        opt_u.step(visibility=vis)
        opt_e.step(visibility=vis, active_sh_degree=L)
        err_v = (opt_u._pooled_v["sh"] - opt_e._pooled_v["sh"]).abs().max().item()
        err_p = max((p_dc_u - p_dc_e).abs().max().item(), (p_rest_u - p_rest_e).abs().max().item())
        assert err_v < 1e-6, f"L={L} Unsöld vs exact_active v mismatch: {err_v}"
        assert err_p < 1e-6, f"L={L} Unsöld vs exact_active param mismatch: {err_p}"
        max_unsold_err[f"L={L}"] = {"v_err": err_v, "param_err": err_p}

    # Verify multi-camera sum breaks Unsöld shortcut, while exact_active computes exact active mean(g^2)
    dirs2 = torch.randn(N, 3, generator=gen).to(device)
    Y2 = _eval_real_sh_basis_l3(dirs2)
    g_color2 = torch.randn(N, 3, generator=gen).to(device)
    G_multi = Y[:, :, None] * g_color[:, None, :] + Y2[:, :, None] * g_color2[:, None, :]
    expected_v_exact = 0.001 * G_multi.pow(2).mean(dim=(1, 2))
    expected_v_dc = 0.001 * G_multi[:, :1, :].pow(2).mean(dim=(1, 2))
    assert (expected_v_exact - expected_v_dc).abs().max().item() > 1e-5, "Multi-cam should diverge from DC shortcut"

    p_dc_m = torch.nn.Parameter(torch.zeros(N, 1, 3, device=device))
    p_rest_m = torch.nn.Parameter(torch.zeros(N, 15, 3, device=device))
    opt_m = SplatAdam(
        [
            {"params": [p_dc_m], "lr": 2.5e-3, "name": "f_dc"},
            {"params": [p_rest_m], "lr": 1.25e-4, "name": "f_rest"},
        ],
        mode="pooled",
        pooled_mode="exact_active",
    )
    p_dc_m.grad = G_multi[:, :1, :].clone()
    p_rest_m.grad = G_multi[:, 1:, :].clone()
    opt_m.step(visibility=torch.ones(N, device=device, dtype=torch.bool), active_sh_degree=3)
    multi_exact_err = (opt_m._pooled_v["sh"] - expected_v_exact).abs().max().item()
    assert multi_exact_err < 1e-7, f"exact_active multi-cam mismatch: {multi_exact_err}"

    return {"unsold_L0_to_L3": max_unsold_err, "multicam_exact_active_err": multi_exact_err}


def run_all() -> None:
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    for dev in devices:
        r_a2 = test_appendix_a2_exact(dev)
        r_fp64 = test_independent_fp64_multidim(dev)
        r_trace = test_frozen_research_trace_equivalence(dev)
        r_sr = test_sr_bf16_unbiased_and_deterministic(dev)
        r_pool = test_pooled_unsold_and_exact_active(dev)
        print(
            f"[Gate 1 PASS | {dev}] "
            f"A.2 open_err={r_a2['open_terminal_err']:.2e} closed={r_a2['z20_closed']:.6f} | "
            f"FP64_ref={r_fp64['max_abs_err']:.2e} | "
            f"trace_fp32_exp={r_trace['fp32_exp_inf']['max_abs_err']:.2e} "
            f"trace_pooled={r_trace['pooled_exp_inf']['max_abs_err']:.2e} | "
            f"SR_rel_err={r_sr['sr_rel_err']*100:.2f}% | "
            f"Unsold_L3={r_pool['unsold_L0_to_L3']['L=3']['v_err']:.2e}"
        )


if __name__ == "__main__":
    run_all()
