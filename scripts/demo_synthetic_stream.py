"""Zero-data end-to-end synthetic streaming demo of AC-PPNet.

Demonstrates:
  1. Constructing a realistic 60-s beat sequence with respiratory sinus arrhythmia (RSA @ 0.25 Hz).
  2. Training-mode forward pass & composite AC-PPNet loss (Aux + Harm + Prec) in FP32.
  3. Dropping training-only Aux phys_head for deployment (+147 inference params over Det-Base).
  4. Precision-weighted 3-member circular consensus with a corrupted low-kappa member.
  5. Dual-harmonic kappa-gated GPLL decoding, HRV/F1/r_RSA scoring, and a synthetic score diagnostic.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from ac_ppnet import (
    ACPPNet,
    audit_vm_calibration,
    build_physiological_phase_targets,
    compute_acppnet_loss,
    compute_hrv_metrics,
    compute_rsa_r,
    count_inference_params,
    decode_fused,
    fuse_streams,
    match_beats,
)


def make_synthetic_rsa_beats(duration_s: float = 60.0) -> np.ndarray:
    """Generate realistic physiological beat times with 0.25 Hz RSA modulation (~68 bpm)."""
    beats = [0.40]
    while beats[-1] < duration_s:
        t = beats[-1]
        ibi = 0.88 + 0.065 * np.sin(2.0 * np.pi * 0.25 * t)
        beats.append(t + ibi)
    return np.asarray(beats, dtype=np.float64)


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    T = 6000
    t100 = np.arange(T, dtype=np.float64) / 100.0
    ref_beats = make_synthetic_rsa_beats(60.0)
    targets_np = build_physiological_phase_targets(t100, ref_beats)

    # 1. Verify training objective & parameter overhead
    b0 = ACPPNet("causal_unet_film57", 50, 16, use_phys_head=False, use_harm2_head=False, use_vm_head=False)
    model = ACPPNet("causal_unet_film57", 50, 16, use_phys_head=True, use_harm2_head=True, use_vm_head=True)
    x = torch.randn(2, 57, 1600)
    cond = torch.randn(2, 6, 1600)
    tgt = torch.from_numpy(targets_np[:, :1600]).unsqueeze(0).expand(2, -1, -1)
    out = model.forward_dict(x, cond)
    loss, stats = compute_acppnet_loss(out, tgt)
    loss.backward()

    p_b0 = count_inference_params(b0)
    model.drop_training_only_heads()
    p_ac = count_inference_params(model)
    print(
        "[1] Forward+Backward OK | total_loss=%.4f | Det-Base params=%d | AC-PPNet inf params=%d (+%d)"
        % (stats["loss_total"], p_b0, p_ac, p_ac - p_b0)
    )

    # 2. Simulate 3-member ensemble:
    #    - Member 2 suffers severe +2.6 rad interference during [12s, 28s] with assigned low kappa
    #    - Continuous SNR gradient across the 60-s stream so all 4 kappa quartiles are well populated
    cos_u, sin_u, om_ref = targets_np[0].astype(np.float64), targets_np[1].astype(np.float64), targets_np[2].astype(np.float64)
    ang = np.arctan2(sin_u, cos_u)
    streams = []
    snr_profile = np.linspace(1.0, 0.0, T)  # clean early -> noisier late
    shared_jitter = (1.0 - snr_profile) * 0.65 * np.sin(2.0 * np.pi * 0.31 * t100)
    for m_idx in range(3):
        noise_std = 0.04 + 0.35 * (1.0 - snr_profile)
        bias = np.zeros(T, dtype=np.float64)
        kappa = 2.0 + 26.0 * snr_profile + 0.5 * m_idx
        if m_idx == 2:
            bias[1200:2800] = 2.6
            noise_std[1200:2800] = 0.6
            kappa[1200:2800] = 0.3
        a1 = ang + shared_jitter + bias + rng.normal(0.0, noise_std)
        a2 = 2.0 * (ang + shared_jitter) + 2.0 * bias + rng.normal(0.0, 0.08, size=T)
        streams.append(dict(
            t100=t100,
            u=np.cos(a1),
            v=np.sin(a1),
            u2=np.cos(a2),
            v2=np.sin(a2),
            omega_aux=np.where(om_ref > 0, om_ref, 2.0 * np.pi / 88.0),
            om_l4=np.where(om_ref > 0, om_ref, 2.0 * np.pi / 88.0),
            l4_conf=np.full(T, 0.7),
            kappa=kappa,
        ))

    fused_pw = fuse_streams(streams, mode="vm_weighted")
    fused_eq = fuse_streams(streams, mode="mean")
    beats_pw = decode_fused(fused_pw, decoder="harm2_vm", lag_s=0.5, single_model=False)
    beats_eq = decode_fused(fused_eq, decoder="harm2_vm", lag_s=0.5, single_model=False)

    m_pw = match_beats(beats_pw, ref_beats, tol_s=0.05)
    m_eq = match_beats(beats_eq, ref_beats, tol_s=0.05)
    hrv_ref = compute_hrv_metrics(ref_beats)
    hrv_pw = compute_hrv_metrics(beats_pw)
    r_rsa = compute_rsa_r(2.0, 58.0, beats_pw, ref_beats)
    cal = audit_vm_calibration({"SYN001": (beats_pw, ref_beats, t100, fused_pw["kappa"])})

    print(
        "[2] Precision-Weighted Consensus: F1@50=%.2f%% (Equal-weight: %.2f%%) | r_RSA=%.4f"
        % (m_pw["f1_pct"], m_eq["f1_pct"], r_rsa)
    )
    print(
        "[3] HRV comparison: SDNN pred=%.2f vs ref=%.2f ms | RMSSD pred=%.2f vs ref=%.2f ms"
        % (hrv_pw["sdnn_ms"], hrv_ref["sdnn_ms"], hrv_pw["rmssd_ms"], hrv_ref["rmssd_ms"])
    )
    print(
        "[4] Synthetic score diagnostic: n_beats=%d | rho_EMD=%.3f | Q1/Q4 ratio=%.2fx"
        % (cal["pooled_n_beats"], cal["pooled_rho_emd"], cal["q1_q4_emd_mean_ratio"])
    )


if __name__ == "__main__":
    main()
