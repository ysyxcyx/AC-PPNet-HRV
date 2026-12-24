"""Float64 fixed-lag Generalized Phase-Locked Loop (GPLL) decoders for AC-PPNet.

Provides:
  - decode_gpll_fixed_lag: standard fundamental-only fixed-lag GPLL
  - decode_gpll_harm2_fixed_lag: dual-harmonic adaptive f0 -> 2f0 handoff GPLL (Harm)
  - decode_gpll_vm_fixed_lag: von Mises kappa-gated fixed-lag GPLL (Prec)
  - decode_gpll_harm2_vm_fixed_lag: joint AC-PPNet dual-harmonic kappa-gated GPLL
"""

import math
from typing import Optional

import numpy as np


FS = 100.0
TAU = 2.0 * math.pi
REFRACTORY_S = 0.30
CROSSING_BUDGET_S = 0.02


def l4_from_acf(acf5: np.ndarray):
    """Extract coarse beat angular step (rad/frame) and confidence from 5-D causal ACF summary."""
    acf = np.asarray(acf5, dtype=np.float64)
    period = np.clip(0.85 * np.exp(0.35 * acf[0]), 0.38, 1.85)
    confidence = np.clip((acf[1] - 0.35) / 0.35, 0.0, 1.0)
    confidence *= np.clip((acf[4] - 0.10) / 0.30, 0.0, 1.0)
    return TAU / (period * FS), confidence


def _sigmoid_clipped(z: np.ndarray) -> np.ndarray:
    g = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
    g[z > 20.0] = 1.0
    g[z < -20.0] = 0.0
    return g


def _prepare(t, u, v, om, om_l4, l4_conf):
    t, u, v, om, om_l4, l4_conf = [
        np.asarray(x, dtype=np.float64) for x in (t, u, v, om, om_l4, l4_conf)
    ]
    weight = 0.30 * l4_conf
    anchor = np.where(l4_conf > 0, (1.0 - weight) * om + weight * om_l4, om)
    z = (np.sqrt(u * u + v * v) - 0.72) / 0.06
    gate = _sigmoid_clipped(z)
    return t, np.arctan2(v, u), om, anchor, 0.30 * gate


def _emit_crossings(t: np.ndarray, cycles: np.ndarray) -> np.ndarray:
    beats = []
    if len(cycles) < 2:
        return np.empty(0, dtype=np.float64)
    target = math.floor(cycles[0]) + 1
    high_water = np.maximum.accumulate(cycles)
    crossed = np.flatnonzero(np.floor(high_water[1:]) > np.floor(high_water[:-1])) + 1
    for i in crossed:
        while target <= cycles[i]:
            frac = (target - cycles[i - 1]) / (cycles[i] - cycles[i - 1])
            beat = t[i - 1] + frac * (t[i] - t[i - 1])
            if not beats or beat - beats[-1] >= REFRACTORY_S:
                beats.append(beat)
            target += 1
    return np.asarray(beats, dtype=np.float64)


def _pll_core(angle, om, anchor, gain, fmin_rad=0.025, fmax_rad=0.22):
    phase = np.empty_like(angle)
    if not len(angle):
        return phase
    previous, ema = float(angle[0]), float(om[0])
    phase[0] = previous
    for i in range(1, len(phase)):
        step = float(anchor[i - 1])
        ema = 0.992 * ema + 0.008 * step
        pred = previous + step
        innovation = (float(angle[i]) - pred + math.pi) % TAU - math.pi
        increment = step + float(gain[i]) * innovation
        lo, hi = 0.75 * ema, 1.25 * ema
        if increment < lo:
            increment = lo
        elif increment > hi:
            increment = hi
        previous += min(max(increment, fmin_rad), fmax_rad)
        phase[i] = previous
    return phase


def _local_backward_core(angle, om, anchor, gain, forward, lag_frames, fmin_rad=0.025, fmax_rad=0.22):
    n = len(angle) - lag_frames
    phase = -forward[lag_frames:]
    ema = om[lag_frames:]
    for offset in range(lag_frames, 0, -1):
        step = anchor[offset:offset + n]
        ema = 0.992 * ema + 0.008 * step
        pred = phase + step
        innovation = (-angle[offset - 1:offset - 1 + n] - pred + math.pi) % TAU - math.pi
        increment = step + gain[offset - 1:offset - 1 + n] * innovation
        lo, hi = 0.75 * ema, 1.25 * ema
        increment = np.where(increment < lo, lo, np.minimum(increment, hi))
        phase = phase + np.clip(increment, fmin_rad, fmax_rad)
    return -phase


def decode_gpll_fixed_lag(t, u, v, om, om_l4, l4_conf, lag_s: float = 0.5) -> np.ndarray:
    """Standard fundamental-only fixed-lag GPLL decoder."""
    t, angle, om, anchor, gain = _prepare(t, u, v, om, om_l4, l4_conf)
    lag_frames = round(lag_s * FS)
    if len(t) <= lag_frames:
        return np.empty(0, dtype=np.float64)
    forward = _pll_core(angle, om, anchor, gain)
    backward = _local_backward_core(angle, om, anchor, gain, forward, lag_frames)
    forward = forward[:-lag_frames]
    difference = (backward - forward + math.pi) % TAU - math.pi
    wrapped = (forward + 0.5 * difference + math.pi) % TAU - math.pi
    return _emit_crossings(t[:-lag_frames], np.unwrap(wrapped) / TAU)


def decode_gpll_harm2_fixed_lag(
    t, u1, v1, u2, v2, om, om_l4, l4_conf, lag_s: float = 0.5,
    *,
    eta_max: float = 0.65,
    r1_override: Optional[np.ndarray] = None,
    r2_override: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Dual-harmonic joint innovation fixed-lag GPLL with half-wrapped 2f0 handoff."""
    t, u1, v1, u2, v2, om, om_l4, l4_conf = [
        np.asarray(x, dtype=np.float64) for x in (t, u1, v1, u2, v2, om, om_l4, l4_conf)
    ]
    lag_frames = round(lag_s * FS)
    if len(t) <= lag_frames:
        return np.empty(0, dtype=np.float64)

    weight = 0.30 * l4_conf
    anchor = np.where(l4_conf > 0, (1.0 - weight) * om + weight * om_l4, om)
    r1 = np.sqrt(u1 * u1 + v1 * v1) if r1_override is None else np.asarray(r1_override, dtype=np.float64)
    r2 = np.sqrt(u2 * u2 + v2 * v2) if r2_override is None else np.asarray(r2_override, dtype=np.float64)

    c1 = _sigmoid_clipped((r1 - 0.72) / 0.06)
    c2 = _sigmoid_clipped((r2 - 0.72) / 0.06)
    gain = 0.30 * np.maximum(c1, 0.85 * c2)
    eta = np.clip(eta_max * c2 / (c1 + c2 + 1e-6), 0.0, eta_max)

    angle1 = np.arctan2(v1, u1)
    angle2 = np.arctan2(v2, u2)

    forward = np.empty_like(angle1)
    previous, ema = float(angle1[0]), float(om[0])
    forward[0] = previous
    for i in range(1, len(forward)):
        step = float(anchor[i - 1])
        ema = 0.992 * ema + 0.008 * step
        pred = previous + step
        inn1 = (float(angle1[i]) - pred + math.pi) % TAU - math.pi
        inn2 = 0.5 * ((float(angle2[i]) - 2.0 * pred + math.pi) % TAU - math.pi)
        ei = float(eta[i])
        innovation = (1.0 - ei) * inn1 + ei * inn2
        increment = step + float(gain[i]) * innovation
        lo, hi = 0.75 * ema, 1.25 * ema
        if increment < lo:
            increment = lo
        elif increment > hi:
            increment = hi
        previous += min(max(increment, 0.025), 0.22)
        forward[i] = previous

    n = len(angle1) - lag_frames
    phase = -forward[lag_frames:]
    ema_b = om[lag_frames:]
    for offset in range(lag_frames, 0, -1):
        sl = slice(offset - 1, offset - 1 + n)
        step = anchor[offset:offset + n]
        ema_b = 0.992 * ema_b + 0.008 * step
        pred = phase + step
        inn1 = (-angle1[sl] - pred + math.pi) % TAU - math.pi
        inn2 = 0.5 * ((-angle2[sl] - 2.0 * pred + math.pi) % TAU - math.pi)
        ei = eta[sl]
        innovation = (1.0 - ei) * inn1 + ei * inn2
        increment = step + gain[sl] * innovation
        lo, hi = 0.75 * ema_b, 1.25 * ema_b
        increment = np.where(increment < lo, lo, np.minimum(increment, hi))
        phase = phase + np.clip(increment, 0.025, 0.22)
    backward = -phase

    fwd_prefix = forward[:-lag_frames]
    difference = (backward - fwd_prefix + math.pi) % TAU - math.pi
    wrapped = (fwd_prefix + 0.5 * difference + math.pi) % TAU - math.pi
    return _emit_crossings(t[:-lag_frames], np.unwrap(wrapped) / TAU)


def decode_gpll_vm_fixed_lag(
    t, u, v, kappa, om, om_l4, l4_conf, lag_s: float = 0.5,
    *,
    tau0: float = 1.0,
    taus: float = 0.5,
    combine_coherence: bool = False,
    use_kappa_gate: bool = True,
) -> np.ndarray:
    """Von Mises kappa-gated fixed-lag GPLL decoder (use_kappa_gate=False sets g_kappa=1)."""
    t, u, v, kappa, om, om_l4, l4_conf = [
        np.asarray(x, dtype=np.float64) for x in (t, u, v, kappa, om, om_l4, l4_conf)
    ]
    lag_frames = round(lag_s * FS)
    if len(t) <= lag_frames:
        return np.empty(0, dtype=np.float64)

    weight = 0.30 * l4_conf
    anchor = np.where(l4_conf > 0, (1.0 - weight) * om + weight * om_l4, om)
    gate_k = _sigmoid_clipped((np.log(np.maximum(kappa, 1e-6)) - tau0) / taus) if use_kappa_gate else np.ones_like(kappa)
    if combine_coherence:
        gate_c = _sigmoid_clipped((np.sqrt(u * u + v * v) - 0.72) / 0.06)
        gain = 0.30 * gate_k * gate_c
    else:
        gain = 0.30 * gate_k
    angle = np.arctan2(v, u)
    forward = _pll_core(angle, om, anchor, gain)
    backward = _local_backward_core(angle, om, anchor, gain, forward, lag_frames)
    fwd_prefix = forward[:-lag_frames]
    difference = (backward - fwd_prefix + math.pi) % TAU - math.pi
    wrapped = (fwd_prefix + 0.5 * difference + math.pi) % TAU - math.pi
    return _emit_crossings(t[:-lag_frames], np.unwrap(wrapped) / TAU)


def decode_gpll_harm2_vm_fixed_lag(
    t, u1, v1, u2, v2, kappa, om, om_l4, l4_conf, lag_s: float = 0.5,
    *,
    eta_max: float = 0.65,
    tau0: float = 1.0,
    taus: float = 0.5,
    combine_coherence: bool = False,
    use_kappa_gate: bool = True,
) -> np.ndarray:
    """Joint AC-PPNet (Harm+Prec) decoder; setting use_kappa_gate=False fixes g_kappa=1 while keeping 0.75 harmonic factor."""
    t, u1, v1, u2, v2, kappa, om, om_l4, l4_conf = [
        np.asarray(x, dtype=np.float64) for x in (t, u1, v1, u2, v2, kappa, om, om_l4, l4_conf)
    ]
    lag_frames = round(lag_s * FS)
    if len(t) <= lag_frames:
        return np.empty(0, dtype=np.float64)

    weight = 0.30 * l4_conf
    anchor = np.where(l4_conf > 0, (1.0 - weight) * om + weight * om_l4, om)
    gate_k = _sigmoid_clipped((np.log(np.maximum(kappa, 1e-6)) - tau0) / taus) if use_kappa_gate else np.ones_like(kappa)
    r1 = np.sqrt(u1 * u1 + v1 * v1)
    r2 = np.sqrt(u2 * u2 + v2 * v2)
    c1 = gate_k * _sigmoid_clipped((r1 - 0.72) / 0.06) if combine_coherence else gate_k
    c2 = _sigmoid_clipped((r2 - 0.72) / 0.06)
    gain = 0.30 * np.maximum(c1, 0.75 * c2 * np.sqrt(np.maximum(gate_k, 0.05)))
    eta = np.clip(eta_max * c2 / (c1 + c2 + 1e-6), 0.0, eta_max)

    angle1 = np.arctan2(v1, u1)
    angle2 = np.arctan2(v2, u2)

    forward = np.empty_like(angle1)
    previous, ema = float(angle1[0]), float(om[0])
    forward[0] = previous
    for i in range(1, len(forward)):
        step = float(anchor[i - 1])
        ema = 0.992 * ema + 0.008 * step
        pred = previous + step
        inn1 = (float(angle1[i]) - pred + math.pi) % TAU - math.pi
        inn2 = 0.5 * ((float(angle2[i]) - 2.0 * pred + math.pi) % TAU - math.pi)
        ei = float(eta[i])
        innovation = (1.0 - ei) * inn1 + ei * inn2
        increment = step + float(gain[i]) * innovation
        lo, hi = 0.75 * ema, 1.25 * ema
        if increment < lo:
            increment = lo
        elif increment > hi:
            increment = hi
        previous += min(max(increment, 0.025), 0.22)
        forward[i] = previous

    n = len(angle1) - lag_frames
    phase = -forward[lag_frames:]
    ema_b = om[lag_frames:]
    for offset in range(lag_frames, 0, -1):
        sl = slice(offset - 1, offset - 1 + n)
        step = anchor[offset:offset + n]
        ema_b = 0.992 * ema_b + 0.008 * step
        pred = phase + step
        inn1 = (-angle1[sl] - pred + math.pi) % TAU - math.pi
        inn2 = 0.5 * ((-angle2[sl] - 2.0 * pred + math.pi) % TAU - math.pi)
        ei = eta[sl]
        innovation = (1.0 - ei) * inn1 + ei * inn2
        increment = step + gain[sl] * innovation
        lo, hi = 0.75 * ema_b, 1.25 * ema_b
        increment = np.where(increment < lo, lo, np.minimum(increment, hi))
        phase = phase + np.clip(increment, 0.025, 0.22)
    backward = -phase

    fwd_prefix = forward[:-lag_frames]
    difference = (backward - fwd_prefix + math.pi) % TAU - math.pi
    wrapped = (fwd_prefix + 0.5 * difference + math.pi) % TAU - math.pi
    return _emit_crossings(t[:-lag_frames], np.unwrap(wrapped) / TAU)
