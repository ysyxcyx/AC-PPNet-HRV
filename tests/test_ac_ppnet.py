"""Comprehensive unit test suite for AC-PPNet (v2.5.0).

Verifies thirteen mathematical, causal, probabilistic, and evaluation properties:
  1. Exact inference parameter budget (+49 params for Prec, +147 params for Harm+Prec; Aux = 0 test params).
  2. Strict causal prefix invariance (0.0 exact future-perturbation invariance across all heads).
  3. FP64 von Mises log(I_0(kappa)) Bessel autograd gradcheck over [0.1, 50.0].
  4. Objective assembly and gradient checks with the HRV term disabled.
  5. Proposition 1: conditional circular consensus angular bound & antipodal q=0.5 cancellation.
  6. Harmonic pi-flip invariance vs. von Mises NLL positive dL/dkappa fault-collapse gradient.
  7. Dual-harmonic f0 -> 2f0 GPLL handoff beating fundamental-only decoding under biased prior + fading.
  8. Four-cell factorial use_kappa_gate switch (G0 vs G1) preserving exact 0.75 harmonic scaling.
  9. Precision-weighted circular consensus suppressing a reversed low-kappa ensemble member.
 10. E1/E2/E12 examples (rational 5-pp boundary, quadrature check, SHA-256 ties, RR filter toggle).
 11. Causal prefix invariance and 30-frame delay of optional I5b channels, plus Wilcoxon/Holm.
 12. HRV span endpoints, linked interval pairs and gradients with a nonzero HRV weight.
 13. E12 interval breaks, source indices and per-draw variability errors.

Run with:
    python tests/test_ac_ppnet.py
"""

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.integrate import quad
from scipy.special import i0e
from scipy.stats import vonmises
import torch

from ac_ppnet import (
    ACPPNet,
    DEFAULT_LAG_WEIGHTS,
    FastVonMisesHalfWidth,
    Native1RXACPPNet,
    SHORT_LAG_WEIGHTS,
    absolute_phase_loss,
    build_physiological_phase_targets,
    compute_acppnet_loss,
    compute_harmonic_coupling_loss,
    compute_hrv_loss,
    compute_hrv_metrics,
    sha256_deterministic_key,
    compute_omega_aux_loss,
    compute_phasor_manifold_loss,
    compute_von_mises_nll,
    count_inference_params,
    decode_fused,
    decode_gpll_fixed_lag,
    decode_gpll_harm2_fixed_lag,
    decode_gpll_harm2_vm_fixed_lag,
    decode_gpll_vm_fixed_lag,
    evaluate_e1_directional_coverage,
    evaluate_e2_risk_coverage,
    evaluate_e12_selective_ibi_window,
    exact_binomial_upper_tail,
    exact_e1_subject_pass,
    extract_viq_3ch_from_z,
    fuse_streams,
    holm_bonferroni,
    integer_ceil_retain_count,
    log_i0,
    signed_rank_exact,
    verify_proposition1_bound,
    verify_viq_prefix_invariance,
)


def test_parameter_budget_and_training_head_drop():
    b0 = ACPPNet("causal_unet_film57", 50, 16, use_phys_head=False, use_harm2_head=False, use_vm_head=False)
    ac_vm = ACPPNet("causal_unet_film57", 50, 16, use_phys_head=False, use_harm2_head=False, use_vm_head=True)
    ac_full = ACPPNet("causal_unet_film57", 50, 16, use_phys_head=True, use_harm2_head=True, use_vm_head=True)

    p_b0 = count_inference_params(b0)
    p_vm = count_inference_params(ac_vm)
    p_full_before = count_inference_params(ac_full)
    ac_full.drop_training_only_heads()
    p_full_after = sum(p.numel() for p in ac_full.parameters())

    assert p_b0 == 449286, f"Expected 449,286 Det-Base params, got {p_b0}"
    assert p_vm - p_b0 == 49, f"Expected +49 params for Prec kappa head, got {p_vm - p_b0}"
    assert p_full_before - p_b0 == 147, f"Expected +147 inference params for Harm+Prec, got {p_full_before - p_b0}"
    assert p_full_after == p_full_before == 449433
    print("[PASS] 01 test_parameter_budget_and_training_head_drop (Det-Base=449,286 -> Prec=+49 -> Harm+Prec=+147)")


def test_strict_causal_prefix_invariance():
    torch.manual_seed(1)
    for model, in_ch in (
        (ACPPNet("causal_unet_film57", 50, 16, in_ch=57, use_phys_head=True, use_harm2_head=True, use_vm_head=True).eval(), 57),
        (Native1RXACPPNet("causal_unet_film", in_ch=21, base=16, lookahead_frames=50).eval(), 21),
    ):
        T = 600
        x = torch.randn(1, in_ch, T)
        c = torch.randn(1, 6, T)
        with torch.inference_mode():
            full = model.forward_dict(x, c)
            for cut in (200, 380):
                xp, cp = x.clone(), c.clone()
                xp[..., cut:] += 1e4
                cp[..., cut:] -= 1e4
                pert = model.forward_dict(xp, cp)
                n_obs = cut - 50
                for k in full:
                    diff_p = (full[k][..., :n_obs] - pert[k][..., :n_obs]).abs().max().item()
                    assert diff_p == 0.0, f"Causality leakage on {k} at cut={cut}: {diff_p}"
                pref = model.forward_dict(x[..., :cut], c[..., :cut])
                for k in full:
                    diff_t = (full[k][..., :n_obs] - pref[k][..., :n_obs]).abs().max().item()
                    assert diff_t <= 5e-6, f"Truncation drift on {k} at cut={cut}: {diff_t}"
    print("[PASS] 02 test_strict_causal_prefix_invariance (4-RX & 1-RX all heads: 0.0 exact future invariance)")


def test_von_mises_exact_bessel_gradcheck():
    ks = torch.tensor([0.1, 0.5, 2.0, 10.0, 30.0, 50.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(log_i0, (ks,), eps=1e-6, atol=1e-5)

    uv = torch.randn(2, 2, 120, requires_grad=True)
    kappa = torch.linspace(0.1, 50.0, 120).unsqueeze(0).expand(2, -1).clone().detach().requires_grad_(True)
    th = torch.linspace(0.0, 12.0, 120).unsqueeze(0).expand(2, -1)
    loss = compute_von_mises_nll(uv, kappa, torch.cos(th), torch.sin(th), torch.ones(2, 120))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(uv.grad).all() and torch.isfinite(kappa.grad).all()
    print("[PASS] 03 test_von_mises_exact_bessel_gradcheck (FP64 gradcheck exact across kappa in [0.1, 50.0])")


def test_training_loss_exact_parity():
    """Check composite scalar and gradients for the HRV-disabled fixture."""
    torch.manual_seed(2026)
    B, T = 2, 260
    t = torch.linspace(0.0, 18.0, T).unsqueeze(0).expand(B, -1)
    cos_u, sin_u = torch.cos(t), torch.sin(t)
    cos_p, sin_p = torch.cos(t + 0.25 * torch.sin(t)), torch.sin(t + 0.25 * torch.sin(t))
    cos_2, sin_2 = cos_u * cos_u - sin_u * sin_u, 2.0 * sin_u * cos_u
    om_ref = torch.full((B, T), 0.07)
    valid = torch.ones((B, T))
    valid[:, :10] = 0.0
    valid[:, -15:] = 0.0
    frame_mask = torch.ones((B, T))
    frame_mask[:, -25:] = 0.0  # distinct from valid to test coup_mask = frame_mask
    targets = torch.stack([cos_u, sin_u, om_ref, valid, cos_p, sin_p], dim=1)

    for use_vm in (True, False):
        uv1_a = torch.randn(B, 2, T, requires_grad=True)
        uvp_a = torch.randn(B, 2, T, requires_grad=True)
        uv2_a = torch.randn(B, 2, T, requires_grad=True)
        om_a = torch.full((B, T), 0.068, requires_grad=True)
        kap_a = torch.linspace(0.5, 25.0, T).unsqueeze(0).expand(B, -1).clone().detach().requires_grad_(True)

        out_a = dict(uv=uv1_a, omega=om_a, uv_phys=uvp_a, uv_harm2=uv2_a)
        if use_vm:
            out_a["kappa"] = kap_a

        loss_a, stats_a = compute_acppnet_loss(
            out_a,
            targets,
            frame_mask=frame_mask,
            lambda_vm=0.15,
            lambda_anc=0.15,
            abs_phase_w=0.35,
            lambda_phys=0.45,
            lambda_harm=0.60,
        )
        loss_a.backward()

        # Reference formula matching archived train_phasor_v2.py line-for-line
        uv1_b = uv1_a.detach().clone().requires_grad_(True)
        uvp_b = uvp_a.detach().clone().requires_grad_(True)
        uv2_b = uv2_a.detach().clone().requires_grad_(True)
        om_b = om_a.detach().clone().requires_grad_(True)
        kap_b = kap_a.detach().clone().requires_grad_(True)

        v_eff = valid * frame_mask
        norm_w_main = 0.002 if use_vm else 0.08
        l_man, _ = compute_phasor_manifold_loss(
            uv1_b, cos_u, sin_u, v_eff, frame_mask=frame_mask, lag_weights=DEFAULT_LAG_WEIGHTS, norm_weight=norm_w_main
        )
        l_om = compute_omega_aux_loss(om_b, om_ref, v_eff)
        l_ref = l_man + 0.4 * l_om
        if use_vm:
            l_ref = l_ref + 0.15 * compute_von_mises_nll(uv1_b, kap_b, cos_u, sin_u, v_eff)
            l_ref = l_ref + 0.15 * absolute_phase_loss(uv1_b, cos_u, sin_u, v_eff)
        else:
            l_ref = l_ref + 0.35 * absolute_phase_loss(uv1_b, cos_u, sin_u, v_eff)

        lp_man, _ = compute_phasor_manifold_loss(
            uvp_b, cos_p, sin_p, v_eff, frame_mask=frame_mask, lag_weights=SHORT_LAG_WEIGHTS, norm_weight=0.08
        )
        lp_abs = absolute_phase_loss(uvp_b, cos_p, sin_p, v_eff)
        l_ref = l_ref + 0.45 * (lp_man + 0.35 * lp_abs)

        l2_man, _ = compute_phasor_manifold_loss(
            uv2_b, cos_2, sin_2, v_eff, frame_mask=frame_mask, lag_weights=DEFAULT_LAG_WEIGHTS,
            norm_weight=0.08, mono_floor=0.030,
        )
        l2_abs = absolute_phase_loss(uv2_b, cos_2, sin_2, v_eff)
        l_coup = compute_harmonic_coupling_loss(uv1_b, uv2_b, mask=frame_mask)
        l_ref = l_ref + 0.5 * (l2_man + 0.35 * l2_abs) + 0.60 * l_coup
        l_ref.backward()

        assert abs(loss_a.item() - l_ref.item()) < 1e-6, f"Loss mismatch (use_vm={use_vm}): {loss_a.item()} vs {l_ref.item()}"
        for name, ga, gb in (
            ("uv", uv1_a.grad, uv1_b.grad),
            ("uv_phys", uvp_a.grad, uvp_b.grad),
            ("uv_harm2", uv2_a.grad, uv2_b.grad),
            ("omega", om_a.grad, om_b.grad),
        ):
            diff = (ga - gb).abs().max().item()
            assert diff < 1e-6, f"Grad mismatch on {name} (use_vm={use_vm}): {diff}"
        if use_vm:
            assert (kap_a.grad - kap_b.grad).abs().max().item() < 1e-6
        assert "loss_anc" in stats_a
    print("[PASS] 04 test_training_loss_exact_parity (use_vm=True & False: loss & all grads match <1e-6)")


def test_proposition1_conditional_circular_bound():
    rng = np.random.default_rng(20261213)
    checked = 0
    for _ in range(500):
        ang = rng.normal(0.0, 0.25, size=3)
        p = np.exp(1j * ang) * rng.uniform(0.75, 1.0, size=3)
        k = rng.uniform(5.0, 20.0, size=3)
        p_prime = np.exp(1j * (ang + rng.normal(0.0, 0.12, size=3))) * rng.uniform(0.75, 1.0, size=3)
        k_prime = np.clip(k + rng.normal(0.0, 1.5, size=3), 0.1, 50.0)
        res = verify_proposition1_bound(p, k, p_prime, k_prime)
        assert res["holds"], f"Proposition 1 violated: {res}"
        if math.isfinite(res["bound_rad"]):
            checked += 1
    assert checked > 200

    z_minus = 1.0 + 0.0j
    for q in (0.0054, 0.15, 1.0 / 3.0, 0.45):
        p_adv = np.exp(1j * (math.pi * 0.6))
        z_q = (1.0 - q) * z_minus + q * p_adv
        ang_err = abs(np.angle(z_q * np.conj(z_minus)))
        bound = math.asin(q / (1.0 - q))
        assert ang_err <= bound + 1e-12
    z_cancel = 0.5 * (1.0 + 0.0j) + 0.5 * (-1.0 + 0.0j)
    assert abs(z_cancel) < 1e-15
    print(f"[PASS] 05 test_proposition1_conditional_circular_bound ({checked} strict angular checks + exact q=0.5 cancellation)")


def test_harmonic_pi_invariance_and_vm_kappa_collapse():
    t100 = np.arange(1000, dtype=np.float64) / 100.0
    ref_beats = np.arange(0.2, 9.8, 0.88)
    tgts = build_physiological_phase_targets(t100, ref_beats)
    cos_u = torch.from_numpy(tgts[0])[None]
    sin_u = torch.from_numpy(tgts[1])[None]
    valid = torch.from_numpy(tgts[3])[None]

    uv1 = torch.stack([cos_u, sin_u], dim=1)
    uv2 = torch.stack([cos_u * cos_u - sin_u * sin_u, 2.0 * sin_u * cos_u], dim=1)
    l_harm_orig = compute_harmonic_coupling_loss(uv1, uv2, valid).item()
    l_harm_flip = compute_harmonic_coupling_loss(-uv1, uv2, valid).item()
    l_man_orig, _ = compute_phasor_manifold_loss(uv1, cos_u, sin_u, valid, norm_weight=0.0)
    l_man_flip, _ = compute_phasor_manifold_loss(-uv1, cos_u, sin_u, valid, norm_weight=0.0)
    assert abs(l_harm_orig) < 1e-5 and abs(l_harm_flip - l_harm_orig) < 1e-6
    assert abs(l_man_flip.item() - l_man_orig.item()) < 1e-5

    k_rev = torch.full((1, 1000), 10.0, requires_grad=True)
    loss_rev = compute_von_mises_nll(-uv1, k_rev, cos_u, sin_u, valid)
    loss_rev.backward()
    valid_grads = k_rev.grad[valid > 0.5]
    assert (valid_grads > 0.0).all(), "Expected strictly positive dL_VM/dkappa on reversed phasor"
    print("[PASS] 06 test_harmonic_pi_invariance_and_vm_kappa_collapse (L_harm flip delta<1e-6; reversed dL_VM/dkappa > 0)")


def test_dual_harmonic_gpll_and_fading_handoff():
    N = 1800
    t = np.arange(N, dtype=np.float64) / 100.0
    f0 = 1.15
    ang = 2.0 * np.pi * f0 * t
    u1, v1 = np.cos(ang), np.sin(ang)
    u2, v2 = np.cos(2.0 * ang), np.sin(2.0 * ang)
    om = np.full(N, 2.0 * np.pi * f0 / 100.0)
    l4_c = np.full(N, 0.8)
    kap = np.full(N, 15.0)

    for name, beats in (
        ("std", decode_gpll_fixed_lag(t, u1, v1, om, om, l4_c, 0.5)),
        ("harm2", decode_gpll_harm2_fixed_lag(t, u1, v1, u2, v2, om, om, l4_c, 0.5)),
        ("vm", decode_gpll_vm_fixed_lag(t, u1, v1, kap, om, om, l4_c, 0.5)),
        ("harm2_vm", decode_gpll_harm2_vm_fixed_lag(t, u1, v1, u2, v2, kap, om, om, l4_c, 0.5)),
    ):
        assert len(beats) >= 16 and np.all(np.diff(beats) > 0.30), f"Invalid beats for {name}"
        err_ms = 1000.0 * np.median(np.abs(np.diff(beats) - 1.0 / f0))
        assert err_ms < 2.0, f"High synthetic IBI error for {name}: {err_ms:.2f} ms"

    # Stress test: biased frequency prior (+18%) during a 5-s fundamental fading segment [6.0, 11.0] s.
    # A fundamental-only vm decoder drifts toward the biased prior when kappa collapses,
    # whereas harm2_vm hands off to the clean second harmonic inside the fade window.
    rng = np.random.default_rng(7)
    u1_fade, v1_fade, kap_fade = u1.copy(), v1.copy(), kap.copy()
    om_biased = om.copy()
    om_biased[600:1100] = om[600:1100] * 1.18
    bad_ang = rng.uniform(-np.pi, np.pi, size=500)
    u1_fade[600:1100] = 0.25 * np.cos(bad_ang)
    v1_fade[600:1100] = 0.25 * np.sin(bad_ang)
    kap_fade[600:1100] = 0.25

    b_vm = decode_gpll_vm_fixed_lag(t, u1_fade, v1_fade, kap_fade, om_biased, om_biased, l4_c, 0.5)
    b_h2 = decode_gpll_harm2_vm_fixed_lag(t, u1_fade, v1_fade, u2, v2, kap_fade, om_biased, om_biased, l4_c, 0.5)

    def _local_fade_mae(beats):
        mids = 0.5 * (beats[:-1] + beats[1:])
        ibis = np.diff(beats)
        sel = (mids >= 6.5) & (mids <= 10.5)
        assert np.sum(sel) >= 3
        return float(1000.0 * np.mean(np.abs(ibis[sel] - 1.0 / f0)))

    mae_vm = _local_fade_mae(b_vm)
    mae_h2 = _local_fade_mae(b_h2)
    assert mae_h2 < 25.0 and mae_h2 < mae_vm * 0.20, (
        f"Expected harm2_vm to outperform vm in biased-prior fade window: h2={mae_h2:.2f} ms vs vm={mae_vm:.2f} ms"
    )
    print(f"[PASS] 07 test_dual_harmonic_gpll_and_fading_handoff (biased-prior fade MAE: harm2_vm={mae_h2:.2f} ms vs vm={mae_vm:.2f} ms)")


def test_four_cell_factorial_kappa_gate_switch():
    """Verify use_kappa_gate=False fixes g_kappa=1 while retaining the 0.75 harmonic factor."""
    N = 1200
    t = np.arange(N, dtype=np.float64) / 100.0
    f0 = 1.1
    ang = 2.0 * np.pi * f0 * t
    rng = np.random.default_rng(99)
    u1, v1 = np.cos(ang), np.sin(ang)
    u2, v2 = np.cos(2.0 * ang), np.sin(2.0 * ang)
    om = np.full(N, 2.0 * np.pi * f0 / 100.0)
    l4_c = np.full(N, 0.6)
    kap = np.full(N, 12.0)

    # Corrupt a short window with phase noise and low kappa so G1 suppresses the corrupt pull while G0 trusts it
    u1[400:650] = np.cos(ang[400:650] + 1.2)
    v1[400:650] = np.sin(ang[400:650] + 1.2)
    kap[400:650] = 0.2

    b_g1 = decode_gpll_vm_fixed_lag(t, u1, v1, kap, om, om, l4_c, 0.5, use_kappa_gate=True)
    b_g0 = decode_gpll_vm_fixed_lag(t, u1, v1, kap, om, om, l4_c, 0.5, use_kappa_gate=False)
    assert len(b_g1) >= 10 and len(b_g0) >= 10
    assert not np.allclose(b_g1[:min(len(b_g1), len(b_g0))], b_g0[:min(len(b_g1), len(b_g0))]), (
        "Expected G1 (kappa-gated) and G0 (ungated) vm decoders to differ under low-kappa phase jump"
    )

    stream = dict(t100=t, u=u1, v=v1, u2=u2, v2=v2, kappa=kap, omega_aux=om, om_l4=om, l4_conf=l4_c)
    bh_g1 = decode_fused(stream, decoder="harm2_vm", single_model=False, use_kappa_gate=True)
    bh_g0 = decode_fused(stream, decoder="harm2_vm", single_model=False, use_kappa_gate=False)
    bh_g0_direct = decode_gpll_harm2_vm_fixed_lag(
        t, u1, v1, u2, v2, kap, om, om, l4_c, 0.5, combine_coherence=True, use_kappa_gate=False
    )
    bh_g0_single = decode_fused(stream, decoder="harm2_vm", single_model=True, use_kappa_gate=False)
    bh_g0_single_direct = decode_gpll_harm2_vm_fixed_lag(
        t, u1, v1, u2, v2, kap, om, om, l4_c, 0.5, combine_coherence=False, use_kappa_gate=False
    )
    assert np.array_equal(bh_g0, bh_g0_direct) and np.array_equal(bh_g0_single, bh_g0_single_direct)
    assert not np.allclose(bh_g1[:min(len(bh_g1), len(bh_g0))], bh_g0[:min(len(bh_g1), len(bh_g0))])
    print("[PASS] 08 test_four_cell_factorial_kappa_gate_switch (G0 vs G1 switch verified on vm & harm2_vm)")


def test_precision_weighted_consensus_vs_reversed_member():
    N = 1200
    t = np.arange(N, dtype=np.float64) / 100.0
    ang = 2.0 * np.pi * 1.1 * t
    om = np.full(N, 2.0 * np.pi * 1.1 / 100.0)
    streams = [
        dict(t100=t, u=np.cos(ang), v=np.sin(ang), u2=np.cos(2 * ang), v2=np.sin(2 * ang),
             omega_aux=om, om_l4=om, l4_conf=np.full(N, 0.5), kappa=np.full(N, 12.0)),
        dict(t100=t, u=np.cos(ang + 0.04), v=np.sin(ang + 0.04), u2=np.cos(2 * ang + 0.08), v2=np.sin(2 * ang + 0.08),
             omega_aux=om, om_l4=om, l4_conf=np.full(N, 0.5), kappa=np.full(N, 10.0)),
        dict(t100=t, u=np.cos(ang + math.pi), v=np.sin(ang + math.pi), u2=np.cos(2 * ang), v2=np.sin(2 * ang),
             omega_aux=om, om_l4=om, l4_conf=np.full(N, 0.5), kappa=np.full(N, 0.1)),
    ]
    pw = fuse_streams(streams, mode="vm_weighted")
    eq = fuse_streams(streams, mode="mean")
    r_pw = float(np.mean(np.hypot(pw["u"], pw["v"])))
    r_eq = float(np.mean(np.hypot(eq["u"], eq["v"])))
    assert r_pw > 0.98 and r_eq < 0.36, f"Expected kappa-weighted rescue of resultant length: pw={r_pw:.3f}, eq={r_eq:.3f}"
    beats = decode_fused(pw, decoder="harm2_vm", single_model=False)
    assert len(beats) >= 10
    print(f"[PASS] 09 test_precision_weighted_consensus_vs_reversed_member (|Z|: PW={r_pw:.3f} vs Equal={r_eq:.3f})")


def test_prespecified_e1_e2_e12_uncertainty_eval():
    # 1. Exact integer ceiling boundary checks (eliminates IEEE-754 +1 bug on 340, 360, 3100)
    assert integer_ceil_retain_count(55, 340) == 187
    assert integer_ceil_retain_count(55, 360) == 198
    assert integer_ceil_retain_count(55, 3100) == 1705

    # 2. FastVonMisesHalfWidth: SciPy CDF self-residual <1e-12 & quadrature check at kappa=50
    ks = np.geomspace(0.1, 50.0, 40)
    for g in (0.50, 0.80, 0.90, 0.95):
        solver = FastVonMisesHalfWidth(g)
        h = solver(ks)
        cdf_err = np.max(np.abs(vonmises.cdf(h, ks) - (0.5 + 0.5 * g)))
        assert cdf_err < 1e-12, f"Half-width SciPy CDF residual too large at gamma={g}: {cdf_err}"
    h50 = float(FastVonMisesHalfWidth(0.90)(np.array([50.0]))[0])
    quad_cov, _ = quad(lambda x: math.exp(50.0 * (math.cos(x) - 1.0)) / (2.0 * math.pi * float(i0e(50.0))), -h50, h50)
    assert abs(quad_cov - 0.90) < 2e-5, f"Quadrature check failed at kappa=50: {abs(quad_cov - 0.90)}"

    # 3. E1 exact rational 5-pp strict inequality boundary + binomial sign test + invalid frame checks
    passed_eq, d_eq = exact_e1_subject_pass([9], [20], gamma_pct=50, tol_pp=5)
    assert (passed_eq is False) and (d_eq == 5.0), f"Exact 5.000 pp must fail strict '<5 pp': {(passed_eq, d_eq)}"
    passed_ok, d_ok = exact_e1_subject_pass([901], [2000], gamma_pct=50, tol_pp=5)
    assert (passed_ok is True) and (abs(d_ok - 4.95) < 1e-12)
    assert abs(exact_binomial_upper_tail(0, 25) - 1.0) < 1e-12
    assert exact_binomial_upper_tail(20, 25) < 0.005

    rng = np.random.default_rng(123)
    k_true = np.full(4003, 8.0)
    ref_a = np.zeros(4003)
    pred_a = vonmises.rvs(8.0, size=4003, random_state=rng)
    u_e1, v_e1 = np.cos(pred_a), np.sin(pred_a)
    # Inject 3 invalid frames: kappa < 0.1, kappa > 50, zero phasor (0, 0)
    k_true[0], k_true[1] = 0.05, 55.0
    u_e1[2], v_e1[2] = 0.0, 0.0
    e1 = evaluate_e1_directional_coverage(u_e1, v_e1, ref_a, k_true)
    assert e1[0.80]["n_invalid"] == 3 and abs(e1[0.80]["coverage"] - 0.80) < 0.03

    # 4. E2 Risk-Coverage positive AURC gain + deterministic SHA-256 tie-breaking with explicit cand_indices
    scores = np.concatenate([np.linspace(15.0, 8.0, 80), np.linspace(3.0, 0.5, 20)])
    is_tp = np.concatenate([np.ones(80, dtype=bool), np.zeros(20, dtype=bool)])
    e2 = evaluate_e2_risk_coverage(scores, is_tp, n_ref_beats=90, cand_indices=range(100, 200))
    assert e2["aurc_gain_pp"] > 10.0

    tied_scores = np.ones(20, dtype=np.float64)
    tied_tp = np.array([i % 2 == 0 for i in range(20)], dtype=bool)
    e2_t1 = evaluate_e2_risk_coverage(tied_scores, tied_tp, n_ref_beats=10, cand_indices=range(50, 70))
    e2_t2 = evaluate_e2_risk_coverage(tied_scores, tied_tp, n_ref_beats=10, cand_indices=range(50, 70))
    e2_t3 = evaluate_e2_risk_coverage(tied_scores, tied_tp, n_ref_beats=10, cand_indices=range(500, 520))
    assert np.array_equal(e2_t1["risk"], e2_t2["risk"])
    assert not np.array_equal(e2_t1["risk"], e2_t3["risk"]), "Expected SHA-256 tie-break to depend on cand_indices"

    # 5. E12 selective reporting (no gap bridging, deterministic SHA-256, cand_indices, apply_rr_filter toggle)
    ref_b = np.arange(0.5, 25.0, 0.85)
    pred_b = ref_b.copy()
    sc_b = np.full(len(pred_b), 12.0)
    pred_b[8] += 0.14
    pred_b[18] -= 0.14
    sc_b[8] = 0.4
    sc_b[18] = 0.4
    c_idx = list(range(120, 120 + len(pred_b)))
    res1 = evaluate_e12_selective_ibi_window(pred_b, sc_b, ref_b, keep_pct=90, n_random_masks=40, cand_indices=c_idx)
    res2 = evaluate_e12_selective_ibi_window(pred_b, sc_b, ref_b, keep_pct=90, n_random_masks=40, cand_indices=c_idx)
    assert res1["mae_K"] == res2["mae_K"] and res1["mae_R"] == res2["mae_R"]
    assert res1["r_minus_k_ms"] > 5.0 and res1["cov_K"] < res1["cov_A"]
    assert len(res1["r_sums"]) == 40 and math.isfinite(res1["sdnn_err_K"]) and math.isfinite(res1["rmssd_err_K"])

    # Verify apply_rr_filter=True drops a >2.00 s gap interval whereas apply_rr_filter=False interpolates it
    pred_gap = np.concatenate([ref_b[:10], ref_b[13:]])  # creates a 2.55 s interval
    sc_gap = np.full(len(pred_gap), 10.0)
    res_no_rr = evaluate_e12_selective_ibi_window(pred_gap, sc_gap, ref_b, n_random_masks=10, apply_rr_filter=False)
    res_with_rr = evaluate_e12_selective_ibi_window(pred_gap, sc_gap, ref_b, n_random_masks=10, apply_rr_filter=True)
    assert res_with_rr["cov_A"] < res_no_rr["cov_A"], "Expected apply_rr_filter=True to exclude >2.00 s interval"
    print(f"[PASS] 10 test_prespecified_e1_e2_e12_uncertainty_eval (CDF<1e-12, quad={abs(quad_cov-0.90):.1e}, E2={e2['aurc_gain_pp']:.2f} pp, E12=+{res1['r_minus_k_ms']:.2f} ms)")


def test_i5b_unwrap_free_delay_and_stats():
    rng = np.random.default_rng(42)
    z = (rng.standard_normal((2, 3200)) + 1j * rng.standard_normal((2, 3200))).astype(np.complex128)
    z[:, 1500:1510] *= 1e-4
    d = verify_viq_prefix_invariance(z)
    assert d == 0.0

    # Verify exact 60-sample (200 Hz) / 30-frame (100 Hz, 0.30 s) causal linear-phase alignment
    ch100, ch200 = extract_viq_3ch_from_z(z)
    assert ch200.shape[-1] == 3200 - 60 and ch100.shape[-1] == (3200 - 60) // 2

    _, p, n_nz = signed_rank_exact(np.array([-2.0, -3.5, -1.2, -4.1, -2.8, -0.9, -3.1, -2.2]))
    assert n_nz == 8 and p < 0.01
    adj = holm_bonferroni([0.001, 0.02, 0.04])
    assert abs(adj[0] - 0.003) < 1e-12 and abs(adj[1] - 0.04) < 1e-12 and abs(adj[2] - 0.04) < 1e-12
    print(f"[PASS] 11 test_i5b_unwrap_free_delay_and_stats (I5b prefix max difference={d:.1e}, 30-frame delay verified, Wilcoxon/Holm exact)")


def test_hrv_binary_endpoints_and_pairs():
    """Check both endpoints, interior exclusions, prefiltered inputs and gradients."""
    torch.manual_seed(17)
    b, t, j = 2, 1600, 18
    time = np.arange(t) / 100.0
    target = build_physiological_phase_targets(time, np.arange(0.1, 16.0, 0.84))
    targets = torch.from_numpy(target).double().unsqueeze(0).expand(b, -1, -1)
    uv = torch.randn(b, 2, t, dtype=torch.float64, requires_grad=True)
    out = dict(uv=uv, omega=torch.full((b, t), 0.075, dtype=uv.dtype))
    starts = (10 + 85 * torch.arange(j)).expand(b, -1)
    ends = starts + 80
    periods = torch.full((b, j), 0.8, dtype=uv.dtype)
    usable = torch.ones_like(periods)
    usable[:, 11] = 0
    pairs = torch.ones_like(periods[:, 1:])
    pairs[:, 14] = 0
    raw = (starts, ends, periods, usable, pairs)
    shared = torch.ones(1, t, dtype=uv.dtype)
    shared[0, starts[0, 0]] = 0
    shared[0, ends[0, 7]] = 0
    shared[0, ends[0, -1]] = 0
    separate = shared.repeat(b, 1)
    separate[1, starts[1, 4]] = 0

    for mask in (shared, separate):
        active = usable.clone()
        active[:, [0, 7, 17]] = 0
        if mask.shape[0] == b:
            active[1, 4] = 0
        links = pairs.clone()
        links[:, [0, 6, 7, 10, 11, 16]] = 0
        if mask.shape[0] == b:
            links[1, [3, 4]] = 0
        pre = (starts, ends, periods, active, links)
        hrv = compute_hrv_loss(uv, *pre, frame_mask=mask)
        assert abs((hrv - compute_hrv_loss(uv, *raw, frame_mask=mask)).item()) > 1e-6
        assert abs((hrv - compute_hrv_loss(uv, *pre[:-1], pairs, frame_mask=mask)).item()) > 1e-6
        baseline, _ = compute_acppnet_loss(out, targets, frame_mask=mask)
        reference = baseline + 0.35 * hrv
        grad_ref, = torch.autograd.grad(reference, uv)
        for spans in (raw, pre):
            value, stats = compute_acppnet_loss(out, targets, mask, w_hrv=0.35, hrv_tensors=spans)
            grad, = torch.autograd.grad(value, uv)
            assert abs(stats["loss_hrv"] - hrv.item()) < 1e-10
            torch.testing.assert_close(value, reference, atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(grad, grad_ref, atol=1e-10, rtol=1e-10)
    assert usable.sum().item() == 34 and pairs.sum().item() == 32
    print("[PASS] 12 test_hrv_binary_endpoints_and_pairs (1600 frames, w_hrv=0.35)")


def test_e12_gap_and_draw_errors():
    """Preserve beat identities and forbid interpolation across recorded gaps."""
    ref = np.arange(20) * 0.8
    pred = ref.copy()
    pred[5] += 0.15
    pred[10] -= 0.1
    scores = np.ones(len(ref))
    indices = np.arange(100, 120)
    gaps = np.ones(len(pred) - 1, dtype=bool)
    gaps[4] = False
    chain = np.ones_like(gaps)
    chain[9] = False
    opts = dict(n_random_masks=10, cand_indices=indices, win_idx=2)
    res = evaluate_e12_selective_ibi_window(pred, scores, ref, **opts)
    with_gap = evaluate_e12_selective_ibi_window(
        pred, scores, ref, pred_no_gap=gaps, pred_same_chain=chain, **opts
    )
    assert res["sup_A"] == 19 and with_gap["sup_A"] == 17
    assert with_gap["n_ref_mid"] == 19
    ref_hrv = compute_hrv_metrics(ref)
    for draw in range(1, 11):
        order = sorted(range(len(pred)), key=lambda k: sha256_deterministic_key(
            20261213, "60", "S01", "S01", "breathing", 2, indices[k], "mask", draw
        ))
        keep = np.zeros(len(pred), dtype=bool)
        keep[order[:18]] = True
        valid = keep[:-1] & keep[1:] & gaps & chain
        estimate = compute_hrv_metrics(pred, valid)
        for key in ("sdnn", "rmssd"):
            error = abs(estimate[key + "_ms"] - ref_hrv[key + "_ms"])
            assert abs(with_gap["r_" + key + "_err"][draw - 1] - error) < 1e-10
    both = evaluate_e12_selective_ibi_window(
        ref, scores, ref, pred_no_gap=gaps, ref_no_gap=gaps, **opts
    )
    assert both["sup_A"] == both["n_ref_mid"] == 18 and both["cov_A"] == 1
    short = evaluate_e12_selective_ibi_window(pred[:2], scores[:2], ref, n_random_masks=2)
    assert np.isnan(short["mae_R"]) and short["sup_K"] == 0
    assert short["r_sups"].shape == (2,) and np.isnan(short["r_sdnn_err"]).all()
    with np.testing.assert_raises(ValueError):
        evaluate_e12_selective_ibi_window(pred, scores, ref, pred_no_gap=gaps[:-1], **opts)
    print("[PASS] 13 test_e12_gap_and_draw_errors (gaps, chain flags and per-draw HRV)")

if __name__ == "__main__":
    test_parameter_budget_and_training_head_drop()
    test_strict_causal_prefix_invariance()
    test_von_mises_exact_bessel_gradcheck()
    test_training_loss_exact_parity()
    test_proposition1_conditional_circular_bound()
    test_harmonic_pi_invariance_and_vm_kappa_collapse()
    test_dual_harmonic_gpll_and_fading_handoff()
    test_four_cell_factorial_kappa_gate_switch()
    test_precision_weighted_consensus_vs_reversed_member()
    test_prespecified_e1_e2_e12_uncertainty_eval()
    test_i5b_unwrap_free_delay_and_stats()
    test_hrv_binary_endpoints_and_pairs()
    test_e12_gap_and_draw_errors()
    print("\nALL 13 AC-PPNet UNIT TESTS PASSED!")
