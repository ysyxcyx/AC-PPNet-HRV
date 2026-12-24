"""Reusable directional-uncertainty evaluation components & Proposition 1 bound verifier.

Provides reference building blocks aligned with the AC-PPNet evaluation protocol:
  - FastVonMisesHalfWidth: central von Mises half-width h(kappa, gamma) solved via log-kappa
    CubicSpline + 2 Newton polish steps (<1e-12 SciPy CDF self-residual; ~6e-6 quadrature
    accuracy at kappa=50, gamma=0.90).
  - integer_ceil_retain_count: exact integer ceiling floor((pct * N + 99) / 100).
  - exact_e1_subject_pass: exact rational Fraction check D_i(gamma) < 5 pp across K cells
    plus exact upper-tail Binomial sign test.
  - evaluate_e1_directional_coverage: single-stream framewise directional arc coverage with
    strict validity checks (kappa in [0.1, 50.0], nonzero phasor).
  - evaluate_e2_risk_coverage: 11-point nominal (50..100%) Risk-Coverage curve & AURC gain
    with deterministic SHA-256 tie-breaking and explicit full-record candidate indices.
  - evaluate_e12_selective_ibi_window: single-window selective beat masking (A, K, R;
    default 1,000 SHA-256 masks, no gap bridging, explicit full-record indices, configurable
    0.30-2.00 s midpoint filter, per-draw IBI sums/supports and SDNN/RMSSD errors).
  - verify_proposition1_bound: exact numerical verification of Proposition 1 circular bounds.

Note: Cohort-level multi-window / dual-state aggregation requires the full participant recording
indices, chain/gap metadata, and refiner outputs of the archived cohorts.
"""

from fractions import Fraction
import functools
import hashlib
import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import i0e
from scipy.stats import binomtest, vonmises

from .metrics import compute_hrv_metrics


@functools.lru_cache(maxsize=32)
def _build_vm_spline(gamma: float, k_min: float, k_max: float, n_grid: int) -> CubicSpline:
    log_grid = np.linspace(math.log(k_min), math.log(k_max), int(n_grid))
    k_grid = np.exp(log_grid)
    h_grid = np.array([float(vonmises.ppf(0.5 + 0.5 * gamma, k)) for k in k_grid], dtype=np.float64)
    return CubicSpline(log_grid, h_grid)


class FastVonMisesHalfWidth:
    """Vectorized central von Mises half-width solver for kappa in [0.05, 60.0]."""

    def __init__(self, gamma: float, k_min: float = 0.05, k_max: float = 60.0, n_grid: int = 64):
        if not (0.0 < gamma < 1.0):
            raise ValueError("gamma must lie strictly in (0, 1)")
        self.gamma = float(gamma)
        self.k_min = float(k_min)
        self.k_max = float(k_max)
        self._spline = _build_vm_spline(self.gamma, self.k_min, self.k_max, int(n_grid))

    def __call__(self, kappa: np.ndarray) -> np.ndarray:
        k = np.asarray(kappa, dtype=np.float64)
        k_clip = np.clip(k, self.k_min, self.k_max)
        h = np.clip(self._spline(np.log(k_clip)), 1e-12, math.pi - 1e-12)
        target = 0.5 + 0.5 * self.gamma
        # Two vectorized Newton updates reduce SciPy CDF self-residual below 1e-12 across [0.1, 50.0].
        for _ in range(2):
            cdf = vonmises.cdf(h, k_clip)
            pdf = np.exp(k_clip * (np.cos(h) - 1.0)) / (2.0 * math.pi * i0e(k_clip))
            h = np.clip(h - (cdf - target) / np.maximum(pdf, 1e-15), 1e-12, math.pi - 1e-12)
        return h


def integer_ceil_retain_count(pct: int, n_total: int) -> int:
    """Exact integer ceiling for retaining `pct`% of `n_total` candidates: (pct*N + 99) // 100."""
    if n_total <= 0:
        return 0
    return min(int(n_total), max(1, (int(pct) * int(n_total) + 99) // 100))


def exact_e1_subject_pass(
    hits_per_cell: Sequence[int],
    totals_per_cell: Sequence[int],
    gamma_pct: int,
    tol_pp: int = 5,
) -> Tuple[bool, float]:
    """Exact rational test for D_i(gamma) < tol_pp (strict inequality; equality counts as failure)."""
    if len(hits_per_cell) != len(totals_per_cell) or len(hits_per_cell) == 0:
        raise ValueError("hits_per_cell and totals_per_cell must be non-empty and equal length")
    g_frac = Fraction(int(gamma_pct), 100)
    k = len(hits_per_cell)
    total_abs = Fraction(0, 1)
    for h, n in zip(hits_per_cell, totals_per_cell):
        if int(n) <= 0:
            raise ValueError("Cell frame total must be strictly positive")
        total_abs += abs(Fraction(int(h), int(n)) - g_frac)
    d_pp = Fraction(100, k) * total_abs
    return bool(d_pp < Fraction(int(tol_pp), 1)), float(d_pp)


def exact_binomial_upper_tail(n_pass: int, n_total: int, p0: float = 0.5) -> float:
    """Exact one-sided upper-tail Binomial test for H1: p > p0."""
    return float(binomtest(int(n_pass), int(n_total), p=float(p0), alternative="greater").pvalue)


def evaluate_e1_directional_coverage(
    pred_u: np.ndarray,
    pred_v: np.ndarray,
    ref_angle_rad: np.ndarray,
    kappa: np.ndarray,
    gammas: Sequence[float] = (0.50, 0.80, 0.90, 0.95),
    *,
    k_bounds: Tuple[float, float] = (0.1, 50.0),
) -> Dict[float, Dict[str, float]]:
    """Compute exact framewise directional arc coverage; nonfinite, zero, or out-of-range frames miss."""
    u = np.asarray(pred_u, dtype=np.float64)
    v = np.asarray(pred_v, dtype=np.float64)
    ref = np.asarray(ref_angle_rad, dtype=np.float64)
    kap = np.asarray(kappa, dtype=np.float64)
    k_lo, k_hi = float(k_bounds[0]), float(k_bounds[1])
    valid = (
        np.isfinite(u) & np.isfinite(v) & np.isfinite(ref) & np.isfinite(kap)
        & (kap >= k_lo) & (kap <= k_hi)
        & ((u != 0.0) | (v != 0.0))
    )
    pred = np.arctan2(v, u)
    err = np.abs((pred - ref + math.pi) % (2.0 * math.pi) - math.pi)
    out: Dict[float, Dict[str, float]] = {}
    for g in gammas:
        solver = FastVonMisesHalfWidth(float(g))
        h = np.zeros_like(kap)
        if np.any(valid):
            h[valid] = solver(kap[valid])
        hits = valid & (err <= h)
        cov = float(np.mean(hits)) if len(hits) else float("nan")
        out[float(g)] = dict(
            coverage=cov,
            abs_dev_pp=100.0 * abs(cov - float(g)),
            mean_full_arc_rad=float(2.0 * np.mean(h[valid])) if np.any(valid) else float("nan"),
            n_hits=int(np.sum(hits)),
            n_frames=int(len(hits)),
            n_invalid=int(np.sum(~valid)),
        )
    return out


def sha256_deterministic_key(
    seed: int,
    cohort: str,
    subject: str,
    record: str,
    state: str,
    win_idx: int,
    cand_idx: int,
    purpose: str,
    rep: int,
) -> str:
    """Lexicographic SHA-256 digest following the locally specified tie-break and mask rules."""
    payload = f"{seed}|{cohort}|{subject}|{record}|{state}|{win_idx}|{cand_idx}|{purpose}|{rep}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def evaluate_e2_risk_coverage(
    scores: np.ndarray,
    is_tp: np.ndarray,
    n_ref_beats: int,
    pcts: Sequence[int] = (50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100),
    *,
    cand_indices: Optional[Sequence[int]] = None,
    win_indices: Optional[Sequence[int]] = None,
    seed: int = 20261213,
    cohort: str = "60",
    subject: str = "S01",
    record: str = "S01",
    state: str = "breathing",
) -> Dict[str, object]:
    """Score one candidate pool with fixed match labels and SHA-256 tie-breaking.

    Supply source window and candidate indices for replay. Local indices
    generate a new order within ties. The default grid spans 50 through 100%.
    """
    sc = np.asarray(scores, dtype=np.float64)
    tp = np.asarray(is_tp, dtype=bool)
    n = len(sc)
    if n == 0 or sc.ndim != 1 or tp.shape != sc.shape:
        raise ValueError("scores and is_tp must be nonempty vectors of the same length")
    c_idx = list(range(n)) if cand_indices is None else [int(c) for c in cand_indices]
    w_idx = [0] * n if win_indices is None else [int(w) for w in win_indices]
    if len(c_idx) != n or len(w_idx) != n:
        raise ValueError("cand_indices and win_indices must match length of scores")

    order = sorted(
        range(n),
        key=lambda i: (
            0 if math.isfinite(sc[i]) else 1,
            -float(sc[i]) if math.isfinite(sc[i]) else 0.0,
            sha256_deterministic_key(seed, cohort, subject, record, state, w_idx[i], c_idx[i], "tie", 0),
            c_idx[i],
        ),
    )
    tp_sorted = tp[order]

    grid_c = np.asarray(pcts, dtype=np.float64) / 100.0
    risks, recalls, f1s = [], [], []
    for p in pcts:
        k = integer_ceil_retain_count(int(p), n)
        tp_k = int(np.sum(tp_sorted[:k]))
        risks.append(1.0 - tp_k / float(k))
        recalls.append(tp_k / float(max(1, n_ref_beats)))
        f1s.append(2.0 * tp_k / float(max(1, k + n_ref_beats)))

    risk_arr = np.asarray(risks, dtype=np.float64)
    rec_arr = np.asarray(recalls, dtype=np.float64)
    f1_arr = np.asarray(f1s, dtype=np.float64)
    span = float(grid_c[-1] - grid_c[0])
    norm_aurc = float(np.trapezoid(risk_arr, grid_c) / span) if hasattr(np, "trapezoid") else float(np.trapz(risk_arr, grid_c) / span)
    r_full = float(risk_arr[-1])
    gain_pp = 100.0 * (r_full - norm_aurc)
    return dict(
        pcts=list(pcts),
        risk=risk_arr,
        recall=rec_arr,
        f1=f1_arr,
        r_full=r_full,
        norm_aurc=norm_aurc,
        aurc_gain_pp=gain_pp,
    )


def evaluate_e12_selective_ibi_window(
    pred_beats_s: np.ndarray,
    beat_scores: np.ndarray,
    ref_beats_s: np.ndarray,
    *,
    keep_pct: int = 90,
    n_random_masks: int = 1000,
    apply_rr_filter: bool = False,
    pred_no_gap: Optional[Sequence[bool]] = None,
    pred_same_chain: Optional[Sequence[bool]] = None,
    ref_no_gap: Optional[Sequence[bool]] = None,
    cand_indices: Optional[Sequence[int]] = None,
    seed: int = 20261213,
    cohort: str = "60",
    subject: str = "S01",
    record: str = "S01",
    state: str = "breathing",
    win_idx: int = 0,
) -> Dict[str, object]:
    """Single-window selective beat reporting (A: all, K: top-kappa, R: count-matched SHA-256 masks).

    Times are strictly increasing vectors in seconds. Preserve the original beat
    slots and pass full-record cand_indices, identifiers, seed and win_idx for
    deterministic replay. The default local indices are for standalone examples.
    A rejected beat invalidates its two adjacent intervals. Mark pre-existing
    breaks with False in pred_no_gap and ref_no_gap (one boolean per interval
    on each timeline). In the 60-GHz protocol pred_same_chain additionally
    gates HRV. Missing masks mean uninterrupted data. If the reference has
    disjoint segments, supply corresponding breaks in the predictions too.
    `apply_rr_filter=False` matches the archived 60-GHz score_qc25 midpoint rule (HRV still enforces
    0.30-2.00 s); `apply_rr_filter=True` enforces 0.30-2.00 s on midpoint interpolation as at 24 GHz.
    r_sums and r_sups store the IBI error sums in ms and support counts.
    r_sdnn_err and r_rmssd_err contain one absolute error in ms per draw.
    Unsupported errors are NaN. Coverage is a fraction. Pool sums/counts
    within a draw before aggregating across draws when combining windows.
    """
    beats = np.asarray(pred_beats_s, dtype=np.float64)
    sc = np.asarray(beat_scores, dtype=np.float64)
    ref = np.asarray(ref_beats_s, dtype=np.float64)
    n = len(beats)
    c_idx = list(range(n)) if cand_indices is None else [int(c) for c in cand_indices]
    if len(c_idx) != n:
        raise ValueError("cand_indices length must match pred_beats_s")
    if beats.ndim != 1 or ref.ndim != 1 or sc.shape != beats.shape:
        raise ValueError("Use time vectors and one score per predicted beat")
    if any(not np.isfinite(x).all() or np.any(np.diff(x) <= 0) for x in (beats, ref)):
        raise ValueError("Beat times must be finite and strictly increasing")
    if n_random_masks < 1 or not 1 <= keep_pct <= 100:
        raise ValueError("Use at least one mask and keep_pct in 1..100")

    def interval_mask(values, size, name):
        count = max(0, size - 1)
        if values is None:
            return np.ones(count, dtype=bool)
        mask = np.asarray(values)
        if mask.shape != (count,) or not np.isin(mask, [0, 1]).all():
            raise ValueError(f"{name} must have one binary flag per interval")
        return mask.astype(bool)

    p_gap_ok = interval_mask(pred_no_gap, n, "pred_no_gap")
    p_linked = interval_mask(pred_same_chain, n, "pred_same_chain")
    r_gap_ok = interval_mask(ref_no_gap, len(ref), "ref_no_gap")
    r_ibi = np.diff(ref)
    r_ok = r_gap_ok.copy()
    if apply_rr_filter:
        r_ok &= (r_ibi >= 0.30) & (r_ibi <= 2.00)
    r_mid = (0.5 * (ref[:-1] + ref[1:]))[r_ok]
    r_val = 1000.0 * r_ibi[r_ok]
    ref_hrv = compute_hrv_metrics(ref, eligible=r_gap_ok)
    p_ibi = np.diff(beats)
    p_mid = 0.5 * (beats[:-1] + beats[1:])
    p_ok_rr = (p_ibi >= 0.30) & (p_ibi <= 2.00)

    def _score_mask(keep_mask: np.ndarray) -> Tuple[float, int, float, float]:
        available = keep_mask[:-1] & keep_mask[1:] & p_gap_ok
        int_ok = available
        if apply_rr_filter:
            int_ok = int_ok & p_ok_rr
        valid_idx = np.flatnonzero(int_ok)
        est = np.full(len(r_mid), np.nan, dtype=np.float64)
        if len(valid_idx):
            for run in np.split(valid_idx, np.flatnonzero(np.diff(valid_idx) != 1) + 1):
                if len(run) >= 2:
                    inside = (r_mid >= p_mid[run[0]]) & (r_mid <= p_mid[run[-1]])
                    est[inside] = np.interp(r_mid[inside], p_mid[run], 1000.0 * p_ibi[run])
        fin = np.isfinite(est)
        n_sup = int(np.sum(fin))
        err_sum = float(np.sum(np.abs(est[fin] - r_val[fin]))) if n_sup > 0 else 0.0
        # HRV always enforces 0.30-2.00 s and uninterrupted surviving adjacent beats
        hrv_p = compute_hrv_metrics(beats, eligible=available & p_linked)
        sdnn_e = abs(hrv_p["sdnn_ms"] - ref_hrv["sdnn_ms"]) if (math.isfinite(hrv_p["sdnn_ms"]) and math.isfinite(ref_hrv["sdnn_ms"])) else float("nan")
        rmssd_e = abs(hrv_p["rmssd_ms"] - ref_hrv["rmssd_ms"]) if (math.isfinite(hrv_p["rmssd_ms"]) and math.isfinite(ref_hrv["rmssd_ms"])) else float("nan")
        return err_sum, n_sup, sdnn_e, rmssd_e

    k_keep = integer_ceil_retain_count(keep_pct, n)
    n_ref_mid = int(len(r_mid))
    denom = float(max(n_ref_mid, 1))
    mask_A = np.ones(n, dtype=bool)
    sum_A, sup_A, sd_A, rm_A = _score_mask(mask_A)

    order_K = sorted(
        range(n),
        key=lambda i: (
            0 if math.isfinite(sc[i]) else 1,
            -float(sc[i]) if math.isfinite(sc[i]) else 0.0,
            sha256_deterministic_key(seed, cohort, subject, record, state, win_idx, c_idx[i], "tie", 0),
            c_idx[i],
        ),
    )
    mask_K = np.zeros(n, dtype=bool)
    mask_K[order_K[:k_keep]] = True
    sum_K, sup_K, sd_K, rm_K = _score_mask(mask_K)

    r_sums = np.zeros(n_random_masks, dtype=np.float64)
    r_sups = np.zeros(n_random_masks, dtype=np.int64)
    r_sd = np.full(n_random_masks, float("nan"), dtype=np.float64)
    r_rm = np.full(n_random_masks, float("nan"), dtype=np.float64)
    for rep in range(1, n_random_masks + 1):
        order_R = sorted(
            range(n),
            key=lambda i: (
                sha256_deterministic_key(seed, cohort, subject, record, state, win_idx, c_idx[i], "mask", rep),
                c_idx[i],
            ),
        )
        mask_R = np.zeros(n, dtype=bool)
        mask_R[order_R[:k_keep]] = True
        rs, rn, rsd, rrm = _score_mask(mask_R)
        r_sums[rep - 1], r_sups[rep - 1], r_sd[rep - 1], r_rm[rep - 1] = rs, rn, rsd, rrm

    mae_A = (sum_A / sup_A) if sup_A > 0 else float("nan")
    mae_K = (sum_K / sup_K) if sup_K > 0 else float("nan")
    r_maes = np.where(r_sups > 0, r_sums / np.maximum(r_sups, 1), np.nan)
    mae_R = float(np.nanmean(r_maes)) if np.any(np.isfinite(r_maes)) else float("nan")
    return dict(
        n_ref_mid=n_ref_mid,
        sum_A=sum_A, sup_A=sup_A, mae_A=mae_A, cov_A=sup_A / denom, sdnn_err_A=sd_A, rmssd_err_A=rm_A,
        sum_K=sum_K, sup_K=sup_K, mae_K=mae_K, cov_K=sup_K / denom, sdnn_err_K=sd_K, rmssd_err_K=rm_K,
        r_sums=r_sums, r_sups=r_sups, mae_R=mae_R, cov_R=float(np.mean(r_sups)) / denom,
        r_sdnn_err=r_sd, r_rmssd_err=r_rm,
        sdnn_err_R=float(np.nanmean(r_sd)) if np.any(np.isfinite(r_sd)) else float("nan"),
        rmssd_err_R=float(np.nanmean(r_rm)) if np.any(np.isfinite(r_rm)) else float("nan"),
        r_minus_k_ms=float(mae_R - mae_K) if (math.isfinite(mae_R) and math.isfinite(mae_K)) else float("nan"),
    )


def verify_proposition1_bound(
    p: np.ndarray,
    kappa: np.ndarray,
    p_prime: np.ndarray,
    kappa_prime: np.ndarray,
) -> Dict[str, float]:
    """Verify Proposition 1 (finite perturbation bound on circular consensus) on complex phasor arrays."""
    p = np.asarray(p, dtype=np.complex128)
    p_prime = np.asarray(p_prime, dtype=np.complex128)
    k = np.asarray(kappa, dtype=np.float64)
    k_prime = np.asarray(kappa_prime, dtype=np.float64)
    w = k / np.sum(k)
    w_prime = k_prime / np.sum(k_prime)
    Z = np.sum(w * p)
    Z_prime = np.sum(w_prime * p_prime)
    R = float(abs(Z))
    delta = float(np.sum(w * np.abs(p_prime - p)) + np.sum(np.abs(w_prime - w)))
    diff_mag = float(abs(Z_prime - Z))
    ang_err = float(abs(np.angle(Z_prime * np.conj(Z))))
    bound_rad = float(math.asin(min(1.0, delta / R))) if (R > 0.0 and delta < R) else float("nan")
    return dict(
        R=R,
        delta=delta,
        diff_mag=diff_mag,
        R_prime=float(abs(Z_prime)),
        ang_err_rad=ang_err,
        bound_rad=bound_rad,
        holds=bool(
            diff_mag <= delta + 1e-12
            and abs(Z_prime) >= R - delta - 1e-12
            and (not math.isfinite(bound_rad) or ang_err <= bound_rad + 1e-12)
        ),
    )
