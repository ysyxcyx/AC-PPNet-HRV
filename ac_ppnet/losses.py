"""Loss functions and physiological target builders for AC-PPNet on S^1.

Implements:
  - build_physiological_phase_targets: cycle-adaptive auxiliary phase theta^{phys} (Aux)
  - log_i0: FP64 exponentially scaled Bessel autograd operator (Prec)
  - compute_phasor_manifold_loss: multi-lag relative + global/sub coherence + monotonicity
  - compute_harmonic_coupling_loss: algebraic 2nd-harmonic coupling L_harm = 1 - Re(p1^2 * conj(p2)) (Harm)
  - compute_von_mises_nll: stabilized von Mises objective (Prec)
  - compute_hrv_loss / compute_omega_aux_loss / compute_acppnet_loss
"""

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F


FS = 100.0
DEFAULT_LAG_WEIGHTS = ((5, 1.0), (15, 1.0), (35, 1.2), (75, 1.5), (150, 1.5), (300, 1.2))
SHORT_LAG_WEIGHTS = ((5, 1.0), (15, 1.2), (35, 1.4), (75, 1.2), (150, 0.8))


class _LogI0Func(torch.autograd.Function):
    """Exact overflow-free log(I_0(kappa)) = kappa + log(i0e(kappa)) with exact derivative I_1/I_0."""

    @staticmethod
    def forward(ctx, kappa: torch.Tensor) -> torch.Tensor:
        k64 = kappa.to(torch.float64)
        i0e = torch.special.i0e(k64)
        i1e = torch.special.i1e(k64)
        ctx.save_for_backward(i0e, i1e)
        out = k64 + torch.log(i0e.clamp(min=1e-30))
        return out.to(kappa.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        i0e, i1e = ctx.saved_tensors
        ratio = (i1e / i0e.clamp(min=1e-30)).to(grad_output.dtype)
        return grad_output * ratio


def log_i0(kappa: torch.Tensor) -> torch.Tensor:
    """Compute log(I_0(kappa)) stably in FP64 with exact analytic derivative I_1(kappa)/I_0(kappa)."""
    return _LogI0Func.apply(kappa)


def build_physiological_phase_targets(t100: np.ndarray, ref_beats_s: np.ndarray, fs: float = FS) -> np.ndarray:
    """Construct 6-channel supervision targets: [cos_u, sin_u, omega_ref, valid, cos_phys, sin_phys].

    Modelled cycle split in seconds (Bazett-inspired square-root scaling, Aux):
        T_sys(T_k) = clip(0.35 * sqrt(T_k), 0.22, min(0.42, 0.80 * T_k))
    Phase is zero at the ECG R peak and pi at the assumed split.
    This construction uses no measured heart-sound or valve timings.
    """
    t100 = np.asarray(t100, dtype=np.float64)
    ref = np.asarray(ref_beats_s, dtype=np.float64)
    targets = np.zeros((6, len(t100)), dtype=np.float32)
    if len(t100) == 0 or len(ref) < 2:
        return targets

    indices = np.searchsorted(ref, t100, side="right") - 1
    frames = np.flatnonzero((indices >= 0) & (indices < len(ref) - 1))
    beats = indices[frames]
    ibi = ref[beats + 1] - ref[beats]
    valid = (ibi >= 0.30) & (ibi <= 2.00)
    frames, beats, ibi = frames[valid], beats[valid], ibi[valid]
    dt = t100[frames] - ref[beats]

    angle_u = 2.0 * np.pi * (dt / ibi)
    t_sys = np.clip(0.35 * np.sqrt(ibi), 0.22, np.minimum(0.42, 0.80 * ibi))
    t_dia = np.maximum(ibi - t_sys, 1e-4)
    angle_p = np.where(
        dt < t_sys,
        np.pi * (dt / t_sys),
        np.pi + np.pi * ((dt - t_sys) / t_dia),
    )

    targets[:, frames] = np.stack((
        np.cos(angle_u),
        np.sin(angle_u),
        2.0 * np.pi / (ibi * fs),
        np.ones_like(ibi),
        np.cos(angle_p),
        np.sin(angle_p),
    ))
    return targets


def compute_phasor_manifold_loss(
    uv: torch.Tensor,
    cos_ref: torch.Tensor,
    sin_ref: torch.Tensor,
    valid: torch.Tensor,
    frame_mask: Optional[torch.Tensor] = None,
    *,
    lag_weights: Sequence[Tuple[int, float]] = DEFAULT_LAG_WEIGHTS,
    mono_floor: float = 0.015,
    norm_weight: float = 0.08,
) -> Tuple[torch.Tensor, float]:
    """Multi-lag relative-phasor distance + global/sub-window coherence + unit norm + forward guard."""
    u_raw = uv[:, 0, :]
    v_raw = uv[:, 1, :]
    norm = torch.sqrt(u_raw * u_raw + v_raw * v_raw + 1e-6)
    u = u_raw / norm
    v = v_raw / norm

    loss_rel = uv.new_zeros(())
    w_tot = 0.0
    for k, w_k in lag_weights:
        if k >= u.shape[-1]:
            continue
        rh_re = u[:, k:] * u[:, :-k] + v[:, k:] * v[:, :-k]
        rh_im = v[:, k:] * u[:, :-k] - u[:, k:] * v[:, :-k]
        rr_re = cos_ref[:, k:] * cos_ref[:, :-k] + sin_ref[:, k:] * sin_ref[:, :-k]
        rr_im = sin_ref[:, k:] * cos_ref[:, :-k] - cos_ref[:, k:] * sin_ref[:, :-k]
        vk = valid[:, k:] * valid[:, :-k]
        dist_k = 1.0 - (rh_re * rr_re + rh_im * rr_im)
        loss_rel = loss_rel + w_k * ((dist_k * vk).sum() / vk.sum().clamp(min=1.0))
        w_tot += w_k
    if w_tot > 0.0:
        loss_rel = loss_rel / w_tot

    re = u * cos_ref + v * sin_ref
    im = v * cos_ref - u * sin_ref
    denom = valid.sum(dim=1).clamp(min=1.0)
    c_re = (re * valid).sum(dim=1) / denom
    c_im = (im * valid).sum(dim=1) / denom
    coh_sq_global = c_re * c_re + c_im * c_im
    coh_abs_global = torch.sqrt(coh_sq_global + 1e-6)
    loss_coh_global = (1.0 - coh_abs_global).mean()

    B, T = u.shape
    sub_len = 320
    n_sub = T // sub_len
    if n_sub >= 1:
        re_s = re[:, : n_sub * sub_len].view(B, n_sub, sub_len)
        im_s = im[:, : n_sub * sub_len].view(B, n_sub, sub_len)
        va_s = valid[:, : n_sub * sub_len].view(B, n_sub, sub_len)
        d_s = va_s.sum(dim=-1).clamp(min=1.0)
        has_s = (va_s.sum(dim=-1) >= 100.0).float()
        c_s_abs = torch.sqrt(
            ((re_s * va_s).sum(dim=-1) / d_s) ** 2 + ((im_s * va_s).sum(dim=-1) / d_s) ** 2 + 1e-6
        )
        loss_coh_sub = ((1.0 - c_s_abs) * has_s).sum() / has_s.sum().clamp(min=1.0)
    else:
        loss_coh_sub = uv.new_zeros(())

    if norm_weight > 0.0:
        norm_error = (norm - 1.0).square()
        if frame_mask is not None:
            norm_error = norm_error * frame_mask
            loss_norm = norm_error.sum() / frame_mask.expand_as(norm_error).sum().clamp(min=1.0)
        else:
            loss_norm = norm_error.mean()
    else:
        loss_norm = uv.new_zeros(())

    step1_sin = v[:, 1:] * u[:, :-1] - u[:, 1:] * v[:, :-1]
    v1 = valid[:, 1:] * valid[:, :-1]
    loss_mono = (F.relu(mono_floor - step1_sin) * v1).sum() / v1.sum().clamp(min=1.0)

    total = 2.5 * loss_rel + 1.0 * loss_coh_global + 0.8 * loss_coh_sub + norm_weight * loss_norm + 1.5 * loss_mono
    return total, float(coh_sq_global.mean().item())


def compute_omega_aux_loss(omega_aux: torch.Tensor, omega_ref: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return (
        F.smooth_l1_loss(omega_aux * 20.0, omega_ref * 20.0, reduction="none", beta=0.5) * valid
    ).sum() / valid.sum().clamp(min=1.0)


def compute_hrv_loss(
    uv: torch.Tensor,
    b_starts: torch.Tensor,
    b_ends: torch.Tensor,
    b_pref: torch.Tensor,
    b_valid: torch.Tensor,
    b_adj: torch.Tensor,
    frame_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Low-level interval loss given prefiltered interval and pair masks.

    The frame mask gates phase increments here. The composite loss also
    applies the endpoint and pair checks before calling this function.
    """
    u_raw = uv[:, 0, :]
    v_raw = uv[:, 1, :]
    norm = torch.sqrt(u_raw * u_raw + v_raw * v_raw + 1e-6)
    u = u_raw / norm
    v = v_raw / norm

    dcyc = (v[:, 1:] * u[:, :-1] - u[:, 1:] * v[:, :-1]) / (2.0 * math.pi)
    if frame_mask is not None:
        dcyc = dcyc * frame_mask[:, 1:] * frame_mask[:, :-1]
    phi_cum = torch.cat(
        [torch.zeros(dcyc.shape[0], 1, device=dcyc.device, dtype=dcyc.dtype), torch.cumsum(dcyc, dim=1)],
        dim=1,
    )

    phi_s = torch.gather(phi_cum, dim=1, index=b_starts)
    phi_e = torch.gather(phi_cum, dim=1, index=b_ends)
    dphi_beat = phi_e - phi_s

    p_hat = b_pref * (2.0 - torch.clamp(dphi_beat, min=0.2, max=2.2))
    u_hat = p_hat[:, 1:] - p_hat[:, :-1]
    u_ref = b_pref[:, 1:] - b_pref[:, :-1]

    sc = 10.0
    m_b = b_valid.sum().clamp(min=1.0)
    loss_cyc = (((dphi_beat - 1.0) ** 2) * b_valid).sum() / m_b

    m_u = b_adj.sum().clamp(min=1.0)
    loss_b_u = (F.smooth_l1_loss(u_hat * sc, u_ref * sc, reduction="none", beta=0.5) * b_adj).sum() / m_u

    cnt_u = b_adj.sum(dim=1)
    has_u = (cnt_u >= 4.0).float()
    rmssd_hat = torch.sqrt(((u_hat * sc) ** 2 * b_adj).sum(dim=1) / cnt_u.clamp(min=1.0) + 1e-4)
    rmssd_ref = torch.sqrt(((u_ref * sc) ** 2 * b_adj).sum(dim=1) / cnt_u.clamp(min=1.0) + 1e-4)
    loss_b_rmssd = (torch.abs(rmssd_hat - rmssd_ref) * has_u).sum() / has_u.sum().clamp(min=1.0)

    return 0.6 * loss_cyc + 0.8 * loss_b_u + 0.6 * loss_b_rmssd


def absolute_phase_loss(
    uv: torch.Tensor, cos_ref: torch.Tensor, sin_ref: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    u, v = uv[:, 0, :], uv[:, 1, :]
    norm = torch.sqrt(u * u + v * v + 1e-6)
    agreement = (u * cos_ref + v * sin_ref) / norm
    return ((1.0 - agreement) * valid).sum() / valid.sum().clamp(min=1.0)


def compute_harmonic_coupling_loss(
    uv1: torch.Tensor, uv2: torch.Tensor, mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Algebraic 2nd-harmonic coupling loss: L_harm = 1 - Re(p1^2 * conj(p2))."""
    u1, v1 = uv1[:, 0, :], uv1[:, 1, :]
    n1 = torch.sqrt(u1 * u1 + v1 * v1 + 1e-6)
    u1, v1 = u1 / n1, v1 / n1

    u2, v2 = uv2[:, 0, :], uv2[:, 1, :]
    n2 = torch.sqrt(u2 * u2 + v2 * v2 + 1e-6)
    u2, v2 = u2 / n2, v2 / n2

    p1sq_re = u1 * u1 - v1 * v1
    p1sq_im = 2.0 * u1 * v1
    re_prod = p1sq_re * u2 + p1sq_im * v2
    loss_map = 1.0 - re_prod
    if mask is not None:
        return (loss_map * mask).sum() / mask.expand_as(loss_map).sum().clamp(min=1.0)
    return loss_map.mean()


def compute_von_mises_nll(
    uv: torch.Tensor,
    kappa: torch.Tensor,
    cos_ref: torch.Tensor,
    sin_ref: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Stabilized directional loss with the historical additive constant 2.55.

    At unit phasor magnitude the result equals von Mises NLL up to a constant.
    """
    u, v = uv[:, 0, :], uv[:, 1, :]
    norm = torch.sqrt(u * u + v * v + 1e-6)
    cos_diff = ((u * cos_ref + v * sin_ref) / norm).clamp(-1.0, 1.0)
    nll = -kappa * cos_diff + log_i0(kappa) + 2.55
    return (nll * valid).sum() / valid.sum().clamp(min=1.0)


def compute_acppnet_loss(
    out: Dict[str, torch.Tensor],
    targets: torch.Tensor,
    frame_mask: Optional[torch.Tensor] = None,
    *,
    hrv_tensors: Optional[Tuple[torch.Tensor, ...]] = None,
    w_hrv: float = 0.0,
    lambda_vm: float = 0.15,
    lambda_anc: float = 0.15,
    abs_phase_w: float = 0.35,
    lambda_phys: float = 0.45,
    lambda_harm: float = 0.60,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Composite AC-PPNet objective for the active outputs.

    Use a binary frame mask of shape [B,T] or [1,T]. With w_hrv > 0, pass
    (starts, ends, periods, beat_valid, adjacent). starts and ends are long
    tensors of in-range frame indices [B,J], including padded slots. periods
    contains reference durations in seconds. Binary masks beat_valid [B,J]
    and adjacent [B,J-1] encode usable intervals and linked pairs. When
    frame_mask is present both endpoints must be active for an interval
    to contribute, and both intervals must be active for a pair.
    """
    cos_u, sin_u, om_ref, valid, cos_p, sin_p = targets.unbind(dim=1)
    if frame_mask is not None:
        valid = valid * frame_mask

    has_vm = "kappa" in out
    norm_w = 0.002 if has_vm else 0.08
    loss_man, coh_sq = compute_phasor_manifold_loss(
        out["uv"], cos_u, sin_u, valid, frame_mask=frame_mask, norm_weight=norm_w
    )
    loss_om = compute_omega_aux_loss(out["omega"], om_ref, valid)
    total = loss_man + 0.4 * loss_om
    stats = {"loss_man": float(loss_man.item()), "coh_sq": coh_sq, "loss_om": float(loss_om.item())}

    if hrv_tensors is not None and w_hrv > 0.0:
        # Historical training used binary masks for both span endpoints.
        if frame_mask is not None:
            starts, ends, periods, beat_valid, adjacent = hrv_tensors
            mask = frame_mask.expand(out["uv"].shape[0], -1)
            beat_valid = beat_valid * mask.gather(1, starts) * mask.gather(1, ends)
            adjacent = adjacent * beat_valid[:, 1:] * beat_valid[:, :-1]
            hrv_tensors = starts, ends, periods, beat_valid, adjacent
        loss_h = compute_hrv_loss(out["uv"], *hrv_tensors, frame_mask=frame_mask)
        total = total + w_hrv * loss_h
        stats["loss_hrv"] = float(loss_h.item())

    if has_vm and lambda_vm > 0.0:
        loss_vm = compute_von_mises_nll(out["uv"], out["kappa"], cos_u, sin_u, valid)
        total = total + lambda_vm * loss_vm
        stats["loss_vm"] = float(loss_vm.item())
        if lambda_anc > 0.0:
            loss_anc = absolute_phase_loss(out["uv"], cos_u, sin_u, valid)
            total = total + lambda_anc * loss_anc
            stats["loss_anc"] = float(loss_anc.item())
    elif abs_phase_w > 0.0:
        loss_anc = absolute_phase_loss(out["uv"], cos_u, sin_u, valid)
        total = total + abs_phase_w * loss_anc
        stats["loss_anc"] = float(loss_anc.item())

    if "uv_phys" in out and lambda_phys > 0.0:
        lp_man, _ = compute_phasor_manifold_loss(
            out["uv_phys"], cos_p, sin_p, valid, frame_mask=frame_mask,
            lag_weights=SHORT_LAG_WEIGHTS, norm_weight=0.08,
        )
        lp_abs = absolute_phase_loss(out["uv_phys"], cos_p, sin_p, valid)
        loss_p = lp_man + abs_phase_w * lp_abs
        total = total + lambda_phys * loss_p
        stats["loss_phys"] = float(loss_p.item())

    if "uv_harm2" in out:
        cos2 = cos_u * cos_u - sin_u * sin_u
        sin2 = 2.0 * sin_u * cos_u
        l2_man, _ = compute_phasor_manifold_loss(
            out["uv_harm2"], cos2, sin2, valid, frame_mask=frame_mask,
            lag_weights=DEFAULT_LAG_WEIGHTS, mono_floor=0.030, norm_weight=0.08,
        )
        l2_abs = absolute_phase_loss(out["uv_harm2"], cos2, sin2, valid)
        coup_mask = frame_mask if frame_mask is not None else valid
        l_harm = compute_harmonic_coupling_loss(out["uv"], out["uv_harm2"], coup_mask)
        total = total + 0.5 * (l2_man + abs_phase_w * l2_abs) + lambda_harm * l_harm
        stats["loss_harm"] = float(l_harm.item())

    stats["loss_total"] = float(total.item())
    return total, stats
