"""Optional I5b channels from the complex differential velocity.

The velocity is Im(z[n] * conj(z[n-1])) / (|z[n]| * |z[n-1]| + eps).
The three channels cover the cardiac band (0.55 or 0.65 to 5 Hz),
the 5 to 20 Hz band, and its quadrature log-envelope. The 121-tap
filters run at 200 Hz. The aligned sample at index i uses inputs through
i + 60 and becomes available 0.30 s after its assigned timestamp.
At 100 Hz this delay is 30 frames. The streaming caller must wait for
these samples or exclude the unresolved tail of the record.
"""

from typing import Tuple

import numpy as np
from scipy.signal import butter, firwin, lfilter, sosfilt


FS200 = 200
FS100 = 100
FIR_HALF = 60  # 0.30 s linear-phase group delay at 200 Hz
EPS = 1e-12


def _ewma(x: np.ndarray, tau: float) -> np.ndarray:
    alpha = -np.expm1(-1.0 / (FS200 * tau))
    return lfilter([alpha], [1.0, alpha - 1.0], x, axis=-1)


def _trailing_mean(x: np.ndarray, n: int) -> np.ndarray:
    total = np.cumsum(x, axis=-1, dtype=np.float64)
    summed = total.copy()
    summed[..., n:] -= total[..., :-n]
    return summed / np.minimum(np.arange(1, x.shape[-1] + 1), n)


def _trailing_rms(x: np.ndarray, fs: int) -> np.ndarray:
    return np.sqrt(np.maximum(_trailing_mean(x * x, 10 * fs), EPS))


def robust_local_norm(x: np.ndarray, fs: int) -> np.ndarray:
    return 8.0 * np.tanh(x / (8.0 * _trailing_rms(x, fs)))


def _filter_sos(x: np.ndarray, freq: float, kind: str) -> np.ndarray:
    sos = butter(2, freq, btype=kind, fs=FS200, output="sos")
    return sosfilt(sos.copy(), x, axis=-1)


def _cardiac_lp_kernel(cutoff: float = 5.0) -> np.ndarray:
    k = np.arange(-FIR_HALF, FIR_HALF + 1, dtype=np.float64)
    taps = firwin(k.size, cutoff, fs=FS200, window=("kaiser", 4.0), scale=False)
    taps = 0.5 * (taps + taps[::-1])
    taps /= np.sum(taps * np.cos(2 * np.pi * 2.5 * k / FS200))
    return taps


def _scg_fir_kernel(quadrature: bool = False) -> np.ndarray:
    k = np.arange(-FIR_HALF, FIR_HALF + 1, dtype=np.float64)
    lo, hi = 5.0, 20.0
    w = np.hamming(k.size)
    omega = 2 * np.pi * (lo + hi) / (2 * FS200)
    if quadrature:
        denom = np.pi * np.where(k == 0, 1.0, k)
        taps = w * (np.cos(2 * np.pi * lo * k / FS200) - np.cos(2 * np.pi * hi * k / FS200)) / denom
        taps = 0.5 * (taps - taps[::-1])
        taps /= np.sum(taps * np.sin(omega * k))
    else:
        taps = firwin(k.size, (lo, hi), pass_zero=False, fs=FS200, scale=False)
        taps = 0.5 * (taps + taps[::-1])
        taps -= w * (taps.sum() / w.sum())
        taps /= np.sum(taps * np.cos(omega * k))
    return taps


def _aligned_fir(x: np.ndarray, taps: np.ndarray) -> np.ndarray:
    return lfilter(taps, [1.0], x, axis=-1)[..., FIR_HALF:]


def _envelope(x: np.ndarray, q: np.ndarray) -> np.ndarray:
    power = 0.5 * (x * x + q * q)
    amp = np.sqrt(np.maximum(_filter_sos(power, 12.0, "lowpass"), 0.0))
    log_amp = np.log1p(amp / _trailing_rms(amp, FS200))
    return _filter_sos(log_amp, 0.50, "highpass")


def compute_viq(z: np.ndarray) -> np.ndarray:
    """Strictly causal unwrap-free complex differential velocity in [-1, 1]."""
    z = np.asarray(z, dtype=np.complex128)
    z_prev = np.concatenate([z[..., :1], z[..., :-1]], axis=-1)
    num = (z * z_prev.conj()).imag
    den = np.abs(z) * np.abs(z_prev) + EPS
    return num / den


def extract_viq_3ch_from_z(z: np.ndarray, *, card_hp_hz: float = 0.65) -> Tuple[np.ndarray, np.ndarray]:
    """Extract 3 aligned channels with a 0.30-s delay from 200-Hz complex IQ stream z (..., N200).

    Returns:
      (ch100, ch200) of shapes (..., 3, N100) and (..., 3, N200_out).
    """
    n200 = max(0, z.shape[-1] - FIR_HALF)
    if n200 == 0:
        lead = z.shape[:-1]
        return np.empty(lead + (3, 0), np.float32), np.empty(lead + (3, 0), np.float32)

    v_iq = compute_viq(z)
    hp = _filter_sos(v_iq, card_hp_hz, "highpass")
    v_card = _aligned_fir(hp, _cardiac_lp_kernel(5.0))
    v_scg = _aligned_fir(v_iq, _scg_fir_kernel(False))
    v_scg_q = _aligned_fir(v_iq, _scg_fir_kernel(True))
    v_env = _envelope(v_scg, v_scg_q)

    raw3 = np.stack((v_card, v_scg, v_env), axis=-2)
    ch200 = robust_local_norm(raw3, FS200).astype(np.float32)
    ch100 = robust_local_norm(raw3[..., ::2], FS100).astype(np.float32)
    return ch100, ch200


def compute_1rx_viq3(iq200: np.ndarray, n100: int, card_hp_hz: float = 0.55) -> np.ndarray:
    """Return aligned velocity channels padded to the requested frame count.

    An aligned frame at 100 Hz becomes available 30 frames later. The last
    30 slots of a full-length request are zero padding for a 200-Hz record.
    """
    z = np.asarray(iq200, dtype=np.complex128)
    z = z - z[..., :1]
    z = z - _ewma(z, 8.0)
    ch100, _ = extract_viq_3ch_from_z(z, card_hp_hz=card_hp_hz)
    if ch100.shape[-1] >= n100:
        return ch100[..., :n100].astype(np.float32)
    pad = n100 - ch100.shape[-1]
    pad_width = [(0, 0)] * (ch100.ndim - 1) + [(0, pad)]
    return np.pad(ch100, pad_width).astype(np.float32)


def verify_viq_prefix_invariance(z_stream: np.ndarray, cuts: Tuple[int, ...] = (400, 1200, 2400)) -> float:
    """Compare available prefix samples with their full-record values after alignment."""
    full_100, full_200 = extract_viq_3ch_from_z(z_stream)
    max_diff = 0.0
    for cut in cuts:
        if cut >= z_stream.shape[-1]:
            continue
        p100, p200 = extract_viq_3ch_from_z(z_stream[..., :cut])
        d1 = float(np.max(np.abs(p100 - full_100[..., :p100.shape[-1]])))
        d2 = float(np.max(np.abs(p200 - full_200[..., :p200.shape[-1]])))
        max_diff = max(max_diff, d1, d2)
        if max_diff != 0.0:
            raise AssertionError("I5b prefix invariance violated at cut=%d: max_diff=%g" % (cut, max_diff))
    return max_diff
