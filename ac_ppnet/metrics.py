"""Exact HRV, beat-matching, respiratory sinus arrhythmia (r_RSA), and Wilcoxon/Holm statistics."""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal
from scipy.stats import rankdata


RSA_FS = 4
RSA_BAND = (0.15, 0.40)
RSA_MIN_SAMPLES = 96
RSA_SOS = signal.butter(3, RSA_BAND, btype="bandpass", fs=RSA_FS, output="sos")


def valid_intervals(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    if len(t) < 2:
        return np.zeros(0, dtype=bool)
    tol = 8 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(t))))
    d = np.diff(t)
    return (d >= 0.30 - tol) & (d <= 2.00 + tol)


def compute_hrv_metrics(beats_s: np.ndarray, eligible: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Compute time-domain HRV metrics: mean NN (ms), SDNN (ms), RMSSD (ms), pNN50 (%)."""
    t = np.asarray(beats_s, dtype=np.float64)
    if len(t) < 2:
        return dict(mean_nn_ms=float("nan"), sdnn_ms=float("nan"), rmssd_ms=float("nan"), pnn50_pct=float("nan"))
    d = np.diff(t)
    keep = valid_intervals(t) if eligible is None else (valid_intervals(t) & np.asarray(eligible, dtype=bool))
    v = d[keep]
    delta = np.diff(d)[keep[:-1] & keep[1:]]
    return dict(
        mean_nn_ms=float(1000.0 * v.mean()) if len(v) else float("nan"),
        sdnn_ms=float(1000.0 * v.std(ddof=1)) if len(v) > 1 else float("nan"),
        rmssd_ms=float(1000.0 * np.sqrt(np.mean(delta ** 2))) if len(delta) else float("nan"),
        pnn50_pct=float(100.0 * np.mean(np.abs(delta) > 0.05)) if len(delta) else float("nan"),
    )


def match_beats(pred_s: np.ndarray, ref_s: np.ndarray, tol_s: float = 0.05) -> Dict[str, float]:
    """Greedy monotonic beat matching within +/- tol_s returning TP, FP, FN, Precision, Recall, F1 (%)."""
    pred = np.asarray(pred_s, dtype=np.float64)
    ref = np.asarray(ref_s, dtype=np.float64)
    i = j = tp = 0
    while i < len(pred) and j < len(ref):
        delta = pred[i] - ref[j]
        if abs(delta) <= tol_s:
            if j + 1 < len(ref) and abs(pred[i] - ref[j + 1]) < abs(delta):
                j += 1
            i += 1
            j += 1
            tp += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    fp = len(pred) - tp
    fn = len(ref) - tp
    prec = 100.0 * tp / max(1, tp + fp)
    rec = 100.0 * tp / max(1, tp + fn)
    f1 = 200.0 * tp / max(1, 2 * tp + fp + fn)
    return dict(tp=tp, fp=fp, fn=fn, precision_pct=prec, recall_pct=rec, f1_pct=f1)


def _interpolate_runs(grid: np.ndarray, mids: np.ndarray, values: np.ndarray, keep: np.ndarray) -> np.ndarray:
    out = np.full(len(grid), np.nan)
    valid = np.flatnonzero(keep)
    if len(valid) == 0:
        return out
    for run in np.split(valid, np.flatnonzero(np.diff(valid) != 1) + 1):
        if len(run) >= 2:
            inside = (grid >= mids[run[0]]) & (grid <= mids[run[-1]])
            out[inside] = np.interp(grid[inside], mids[run], values[run])
    return out


def compute_rsa_r(lo_s: float, hi_s: float, pred_beats_s: np.ndarray, ref_beats_s: np.ndarray) -> float:
    """Compute respiratory sinus arrhythmia fidelity r_RSA in the 0.15-0.40 Hz band (>=24 s overlap)."""
    r = np.asarray(ref_beats_s, dtype=np.float64)
    p = np.asarray(pred_beats_s, dtype=np.float64)
    if len(r) < 3 or len(p) < 3:
        return float("nan")
    rmid, rms, rkeep = 0.5 * (r[:-1] + r[1:]), 1000.0 * np.diff(r), valid_intervals(r)
    pmid, pms, pkeep = 0.5 * (p[:-1] + p[1:]), 1000.0 * np.diff(p), valid_intervals(p)
    grid = lo_s + np.arange(int(np.floor((hi_s - lo_s) * RSA_FS)) + 1) / float(RSA_FS)
    e = _interpolate_runs(grid, rmid, rms, rkeep)
    q = _interpolate_runs(grid, pmid, pms, pkeep)
    mask = np.isfinite(e) & np.isfinite(q)
    valid = np.flatnonzero(mask)
    if len(valid) < RSA_MIN_SAMPLES:
        return float("nan")
    runs = [run for run in np.split(valid, np.flatnonzero(np.diff(valid) != 1) + 1) if len(run)]
    best = max(runs, key=len)
    if len(best) < RSA_MIN_SAMPLES:
        return float("nan")
    ef, pf = signal.sosfiltfilt(RSA_SOS, signal.detrend(np.stack((e[best], q[best]))), axis=1)
    if np.std(ef) <= 1e-10 or np.std(pf) <= 1e-10:
        return float("nan")
    return float(np.corrcoef(ef, pf)[0, 1])


def signed_rank_exact(delta: np.ndarray) -> Tuple[float, float, int]:
    """Exact two-sided Wilcoxon signed-rank test (exact null distribution via DP)."""
    delta = np.asarray(delta, dtype=np.float64)
    delta = delta[delta != 0]
    if len(delta) == 0:
        return 0.0, 1.0, 0
    ranks = np.rint(2 * rankdata(np.abs(delta))).astype(int)
    positive = ranks[delta > 0].sum()
    w = min(positive, ranks.sum() - positive)
    mass = np.zeros(ranks.sum() + 1)
    mass[0] = 1.0
    for rank in ranks:
        mass[rank:] += mass[:-rank]
        mass *= 0.5
    return w / 2.0, float(min(1.0, 2.0 * mass[:w + 1].sum())), int(len(delta))


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni family-wise error correction."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj.tolist()
