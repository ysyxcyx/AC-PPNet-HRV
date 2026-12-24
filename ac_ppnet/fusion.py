"""Precision-weighted circular consensus fusion and score diagnostics."""

from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr

from .gpll import (
    decode_gpll_fixed_lag,
    decode_gpll_harm2_fixed_lag,
    decode_gpll_harm2_vm_fixed_lag,
    decode_gpll_vm_fixed_lag,
)


def fuse_streams(streams: Sequence[Mapping[str, np.ndarray]], mode: str = "vm_weighted") -> Dict[str, np.ndarray]:
    """Fuse M per-architecture phasor streams via precision-weighted circular consensus.

    Each element in `streams` is a dict containing at least:
      `t100`, `u`, `v`, `omega_aux`, `om_l4`, `l4_conf`
    and optionally:
      `u2`, `v2`, `kappa`, `r1_raw`, `r2_raw`.
    """
    if not streams:
        raise ValueError("streams must be non-empty")
    first = streams[0]
    n = min(len(s["t100"]) for s in streams)
    fused = {
        "t100": np.asarray(first["t100"][:n], dtype=np.float64),
        "om_l4": np.asarray(first["om_l4"][:n], dtype=np.float64),
        "l4_conf": np.asarray(first["l4_conf"][:n], dtype=np.float64),
    }

    has_kappa = all("kappa" in s for s in streams)
    if mode == "vm_weighted" and has_kappa:
        ks = np.stack([np.asarray(s["kappa"][:n], dtype=np.float64) for s in streams], axis=0)
        w = ks / np.maximum(ks.sum(axis=0, keepdims=True), 1e-8)
        fused["u"] = np.sum(w * np.stack([np.asarray(s["u"][:n], dtype=np.float64) for s in streams], axis=0), axis=0)
        fused["v"] = np.sum(w * np.stack([np.asarray(s["v"][:n], dtype=np.float64) for s in streams], axis=0), axis=0)
        fused["omega_aux"] = np.sum(
            w * np.stack([np.asarray(s["omega_aux"][:n], dtype=np.float64) for s in streams], axis=0), axis=0
        )
        fused["kappa"] = np.mean(ks, axis=0)
    else:
        fused["u"] = np.mean([np.asarray(s["u"][:n], dtype=np.float64) for s in streams], axis=0)
        fused["v"] = np.mean([np.asarray(s["v"][:n], dtype=np.float64) for s in streams], axis=0)
        fused["omega_aux"] = np.mean([np.asarray(s["omega_aux"][:n], dtype=np.float64) for s in streams], axis=0)
        if has_kappa:
            fused["kappa"] = np.mean([np.asarray(s["kappa"][:n], dtype=np.float64) for s in streams], axis=0)

    if all("u2" in s and "v2" in s for s in streams):
        if mode == "vm_weighted" and has_kappa:
            fused["u2"] = np.sum(
                w * np.stack([np.asarray(s["u2"][:n], dtype=np.float64) for s in streams], axis=0), axis=0
            )
            fused["v2"] = np.sum(
                w * np.stack([np.asarray(s["v2"][:n], dtype=np.float64) for s in streams], axis=0), axis=0
            )
        else:
            fused["u2"] = np.mean([np.asarray(s["u2"][:n], dtype=np.float64) for s in streams], axis=0)
            fused["v2"] = np.mean([np.asarray(s["v2"][:n], dtype=np.float64) for s in streams], axis=0)
        if all("r1_raw" in s and "r2_raw" in s for s in streams):
            fused["r1_raw"] = np.mean([np.asarray(s["r1_raw"][:n], dtype=np.float64) for s in streams], axis=0)
            fused["r2_raw"] = np.mean([np.asarray(s["r2_raw"][:n], dtype=np.float64) for s in streams], axis=0)

    return fused


def decode_fused(
    fused: Mapping[str, np.ndarray],
    decoder: str = "harm2_vm",
    lag_s: float = 0.5,
    *,
    eta_max: float = 0.65,
    tau0: float = 1.0,
    taus: float = 0.5,
    single_model: bool = False,
    use_kappa_gate: bool = True,
) -> np.ndarray:
    """Decode fused AC-PPNet streams into beat timestamps (seconds)."""
    t = fused["t100"]
    u, v, om, om_l4, l4_conf = fused["u"], fused["v"], fused["omega_aux"], fused["om_l4"], fused["l4_conf"]
    if decoder == "std":
        return decode_gpll_fixed_lag(t, u, v, om, om_l4, l4_conf, lag_s=lag_s)
    if decoder == "harm2":
        r1_ov = np.minimum(np.sqrt(u * u + v * v), fused["r1_raw"]) if (single_model and "r1_raw" in fused) else None
        r2_ov = (
            np.minimum(np.sqrt(fused["u2"] ** 2 + fused["v2"] ** 2), fused["r2_raw"])
            if (single_model and "r2_raw" in fused)
            else None
        )
        return decode_gpll_harm2_fixed_lag(
            t, u, v, fused["u2"], fused["v2"], om, om_l4, l4_conf, lag_s=lag_s,
            eta_max=eta_max, r1_override=r1_ov, r2_override=r2_ov,
        )
    if decoder == "vm":
        return decode_gpll_vm_fixed_lag(
            t, u, v, fused["kappa"], om, om_l4, l4_conf, lag_s=lag_s,
            tau0=tau0, taus=taus, combine_coherence=(not single_model), use_kappa_gate=use_kappa_gate,
        )
    if decoder == "harm2_vm":
        return decode_gpll_harm2_vm_fixed_lag(
            t, u, v, fused["u2"], fused["v2"], fused["kappa"], om, om_l4, l4_conf, lag_s=lag_s,
            eta_max=eta_max, tau0=tau0, taus=taus, combine_coherence=(not single_model), use_kappa_gate=use_kappa_gate,
        )
    raise ValueError("Unknown decoder %r" % (decoder,))


def audit_vm_calibration(
    subject_streams: Mapping[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    trailing_frames: int = 15,
    max_match_s: float = 0.250,
) -> Dict[str, object]:
    """Audit Von Mises kappa calibration against reference ECG beats.

    Args:
      subject_streams: mapping sid -> (pred_beats_s, ref_beats_s, t100, kappa_stream)
    Returns:
      Dictionary with pooled & per-subject Spearman rho (raw, EMD-centered, IBI) and Q1-Q4 stats.
    """
    all_k, all_err, all_emd = [], [], []
    all_k_ibi, all_e_ibi = [], []
    per_sub = []

    for sid, (beats, ref, t100, kappa) in sorted(subject_streams.items()):
        beats = np.asarray(beats, dtype=np.float64)
        ref = np.asarray(ref, dtype=np.float64)
        t100 = np.asarray(t100, dtype=np.float64)
        kappa = np.asarray(kappa, dtype=np.float64)
        idx = np.searchsorted(ref, beats)
        k_s, signed_s, bi_s, rj_s = [], [], [], []
        for bi, (b, j) in enumerate(zip(beats, idx)):
            best_d, best_j = None, -1
            for cand_j in (j - 1, j):
                if 0 <= cand_j < len(ref):
                    d = b - ref[cand_j]
                    if best_d is None or abs(d) < abs(best_d):
                        best_d, best_j = d, cand_j
            if best_d is None or abs(best_d) > max_match_s:
                continue
            fi = int(np.searchsorted(t100, b, side="right")) - 1
            if fi < trailing_frames or fi >= len(kappa):
                continue
            k_s.append(float(np.mean(kappa[fi - trailing_frames:fi + 1])))
            signed_s.append(1000.0 * best_d)
            bi_s.append(bi)
            rj_s.append(best_j)
        if len(k_s) >= 20:
            ks_arr = np.asarray(k_s, float)
            sg_arr = np.asarray(signed_s, float)
            raw_e = np.abs(sg_arr)
            emd_e = np.abs(sg_arr - np.median(sg_arr))
            rho_raw = float(spearmanr(ks_arr, raw_e)[0])
            rho_emd = float(spearmanr(ks_arr, emd_e)[0])
            k_ibi, e_ibi = [], []
            for m in range(len(bi_s) - 1):
                if bi_s[m + 1] == bi_s[m] + 1 and rj_s[m + 1] == rj_s[m] + 1:
                    p_ibi = beats[bi_s[m + 1]] - beats[bi_s[m]]
                    r_ibi = ref[rj_s[m + 1]] - ref[rj_s[m]]
                    if 0.30 <= r_ibi <= 2.0:
                        k_ibi.append(0.5 * (ks_arr[m] + ks_arr[m + 1]))
                        e_ibi.append(1000.0 * abs(p_ibi - r_ibi))
            rho_ibi = float(spearmanr(k_ibi, e_ibi)[0]) if len(k_ibi) >= 20 else float("nan")
            per_sub.append(dict(
                subject=sid,
                n_beats=len(k_s),
                rho_raw=rho_raw,
                rho_emd=rho_emd,
                rho_ibi=rho_ibi,
                emd_med_ms=float(np.median(sg_arr)),
            ))
            all_k.extend(k_s)
            all_err.extend(raw_e.tolist())
            all_emd.extend(emd_e.tolist())
            all_k_ibi.extend(k_ibi)
            all_e_ibi.extend(e_ibi)

    ak, ae, aemd = np.asarray(all_k, float), np.asarray(all_err, float), np.asarray(all_emd, float)
    aki, aei = np.asarray(all_k_ibi, float), np.asarray(all_e_ibi, float)
    qs = np.quantile(ak, [0.0, 0.25, 0.50, 0.75, 1.0]) if len(ak) >= 4 else [float("nan")] * 5
    quartiles = []
    for q_idx in range(4):
        lo, hi = qs[q_idx], qs[q_idx + 1]
        m = (ak >= lo) & (ak <= hi if q_idx == 3 else ak < hi)
        quartiles.append(dict(
            quartile="Q%d" % (q_idx + 1),
            kappa_lo=float(lo),
            kappa_hi=float(hi),
            n=int(m.sum()),
            raw_err_med_ms=float(np.median(ae[m])) if m.any() else float("nan"),
            emd_err_med_ms=float(np.median(aemd[m])) if m.any() else float("nan"),
            emd_err_mean_ms=float(np.mean(aemd[m])) if m.any() else float("nan"),
        ))
    q1_mean = quartiles[0]["emd_err_mean_ms"]
    q4_mean = quartiles[3]["emd_err_mean_ms"]
    ratio = float(q1_mean / q4_mean) if (np.isfinite(q1_mean) and np.isfinite(q4_mean) and q4_mean > 0) else float("nan")
    return dict(
        pooled_n_beats=int(len(ak)),
        pooled_rho_raw=float(spearmanr(ak, ae)[0]) if len(ak) > 10 else float("nan"),
        pooled_rho_emd=float(spearmanr(ak, aemd)[0]) if len(ak) > 10 else float("nan"),
        pooled_rho_ibi=float(spearmanr(aki, aei)[0]) if len(aki) > 10 else float("nan"),
        q1_q4_emd_mean_ratio=ratio,
        quartiles=quartiles,
        per_subject=per_sub,
    )
