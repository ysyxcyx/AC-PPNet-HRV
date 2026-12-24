"""Simplified single-model 24-GHz 1-RX Schellenberger (Scientific Data, 2020) training example.

Scope notice:
  This script provides a compact, from-scratch single-model reference training example on raw
  24-GHz Schellenberger recordings (18-ch causal 1-RX features + optional 3-ch I5b velocity
  channels, 5-fold subject-disjoint CV, seeded FP32 training, and dual-harmonic
  kappa-gated GPLL decoding). This example uses a compact feature set and leaves
  w_hrv at zero. Reproducing the adapted ensemble also requires the original
  splits, Det-Base weights, pair-holdout models, training schedules and AbsDTR refiners.

Dataset reference:
  Schellenberger et al., "A dataset of clinically recorded radar vital signs with synchronised
  reference sensor signals", Scientific Data 7, 291 (2020), DOI: 10.1038/s41597-020-00629-5.

Example:
  python scripts/run_24ghz_schellenberger.py \
      --cache-npz /path/to/schellenberger_records.npz \
      --out-dir ./outputs/acppnet_24ghz \
      --epochs 40 --device cpu
"""

import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.signal import butter, sosfilt
import torch
from torch.nn import functional as F

from ac_ppnet import (
    Native1RXACPPNet,
    build_physiological_phase_targets,
    compute_1rx_viq3,
    compute_acppnet_loss,
    compute_hrv_metrics,
    decode_gpll_harm2_vm_fixed_lag,
    match_beats,
)


FS = 100.0
CHUNK_LEN = 1600
LOOKAHEAD = 50


def extract_causal_1rx_features(iq200: np.ndarray, *, enable_i5b: bool = False):
    """Extract 100-Hz features and respiratory conditioning with optional I5b.

    Args:
      iq200: complex64/128 1-RX baseband radar IQ sampled at 200 Hz, shape (N200,).
      enable_i5b: if True, append three aligned channels. Their final 30
        frames are padding until 0.30 s of later input becomes available.
    Returns:
      (t100, x100, resp_torus) with shapes (N100,), (C, N100), (6, N100).
    """
    z = np.asarray(iq200, dtype=np.complex128)
    z = z - z[0]
    alpha = -np.expm1(-1.0 / (200.0 * 8.0))
    from scipy.signal import lfilter
    z = z - lfilter([alpha], [1.0, alpha - 1.0], z)

    phase = np.unwrap(np.angle(z))
    vel = np.diff(phase, prepend=phase[0]) * 200.0

    def bp(sig, lo, hi):
        sos = butter(2, [lo, hi], btype="bandpass", fs=200.0, output="sos")
        return sosfilt(sos, sig)

    def lp(sig, hi):
        sos = butter(2, hi, btype="lowpass", fs=200.0, output="sos")
        return sosfilt(sos, sig)

    resp = bp(phase, 0.08, 0.60)
    disp = bp(phase, 0.55, 5.0)
    cvel = bp(vel, 0.55, 5.0)
    scg = bp(vel, 5.0, 20.0)
    hs = bp(vel, 15.0, 45.0)
    scg_env = np.log1p(np.sqrt(np.maximum(lp(scg * scg, 12.0), 0.0)))
    hs_env = np.log1p(np.sqrt(np.maximum(lp(hs * hs, 12.0), 0.0)))

    # 18-ch compact causal feature stack at 100 Hz
    base_list = [
        resp, disp, cvel, scg, scg_env, hs_env, z.real, z.imag,
        bp(phase, 0.8, 2.5), bp(phase, 2.5, 5.0), bp(vel, 0.8, 2.5), bp(vel, 2.5, 5.0),
        bp(vel, 5.0, 12.0), bp(vel, 12.0, 20.0), np.abs(z), np.diff(disp, prepend=disp[0]),
        np.diff(cvel, prepend=cvel[0]), np.diff(scg, prepend=scg[0]),
    ]
    raw18 = np.stack([a[::2] for a in base_list], axis=0).astype(np.float64)
    # Causal trailing RMS robust normalization
    csum = np.cumsum(raw18 * raw18, axis=-1)
    win = 1000
    sq = csum.copy()
    sq[:, win:] -= csum[:, :-win]
    rms = np.sqrt(np.maximum(sq / np.minimum(np.arange(1, raw18.shape[-1] + 1), win), 1e-12))
    x100 = (8.0 * np.tanh(raw18 / (8.0 * rms))).astype(np.float32)
    n100 = x100.shape[-1]
    t100 = np.arange(n100, dtype=np.float64) / FS

    if enable_i5b:
        viq3 = compute_1rx_viq3(iq200, n100, card_hp_hz=0.55)
        x100 = np.concatenate([x100, viq3], axis=0)

    # 6-D causal respiratory torus conditioning vector
    r_sig = x100[0].astype(np.float64)
    r_vel = np.diff(r_sig, prepend=r_sig[0]) * FS
    r_ang = np.arctan2(r_vel, r_sig + 1e-6)
    r_env = np.sqrt(r_sig * r_sig + (r_vel / 2.0) ** 2 + 1e-6)
    r_om = np.clip(np.abs(np.diff(np.unwrap(r_ang), prepend=0.0)) * FS, 0.3, 4.0)
    resp_torus = np.stack([
        np.cos(r_ang), np.sin(r_ang), np.cos(2.0 * r_ang), np.sin(2.0 * r_ang),
        (r_om - 1.5) / 1.5, np.tanh(r_env / 3.0),
    ], axis=0).astype(np.float32)
    return t100, x100, resp_torus


def train_and_eval_fold(train_recs, test_recs, *, in_ch, epochs, batch_size, lr, device, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Native1RXACPPNet(
        arch="causal_unet_film",
        in_ch=in_ch,
        base=16,
        lookahead_frames=LOOKAHEAD,
        use_phys_head=True,
        use_harm2_head=True,
        use_vm_head=True,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-4)

    for epoch in range(epochs):
        model.train()
        for _ in range(32):
            xs, cs, tgts = [], [], []
            for _b in range(batch_size):
                rec = train_recs[int(rng.integers(len(train_recs)))]
                n = rec["x"].shape[-1]
                s = int(rng.integers(0, max(1, n - CHUNK_LEN)))
                xs.append(rec["x"][:, s:s + CHUNK_LEN])
                cs.append(rec["cond"][:, s:s + CHUNK_LEN])
                tgts.append(rec["targets"][:, s:s + CHUNK_LEN])
            xb = torch.from_numpy(np.stack(xs)).to(device)
            cb = torch.from_numpy(np.stack(cs)).to(device)
            tb = torch.from_numpy(np.stack(tgts)).to(device)
            opt.zero_grad(set_to_none=True)
            out = model.forward_dict(xb, cb)
            frame_mask = torch.ones_like(tb[:, 0])
            frame_mask[:, -LOOKAHEAD:] = 0
            loss, _ = compute_acppnet_loss(out, tb, frame_mask=frame_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    model.drop_training_only_heads()
    results = []
    with torch.inference_mode():
        for rec in test_recs:
            xb = torch.from_numpy(rec["x"][None]).to(device)
            cb = torch.from_numpy(rec["cond"][None]).to(device)
            out = model.forward_dict(xb, cb)
            n = rec["x"].shape[-1] - LOOKAHEAD
            uv1 = out["uv"][0, :, :n].cpu().numpy().astype(np.float64)
            uv2 = out["uv_harm2"][0, :, :n].cpu().numpy().astype(np.float64)
            om = out["omega"][0, :n].cpu().numpy().astype(np.float64)
            kap = out["kappa"][0, :n].cpu().numpy().astype(np.float64)
            u1, v1 = uv1[0] / np.sqrt(uv1[0] ** 2 + uv1[1] ** 2 + 1e-6), uv1[1] / np.sqrt(uv1[0] ** 2 + uv1[1] ** 2 + 1e-6)
            u2, v2 = uv2[0] / np.sqrt(uv2[0] ** 2 + uv2[1] ** 2 + 1e-6), uv2[1] / np.sqrt(uv2[0] ** 2 + uv2[1] ** 2 + 1e-6)
            beats = decode_gpll_harm2_vm_fixed_lag(
                rec["t100"][:n], u1, v1, u2, v2, kap, om, om, np.zeros(n), lag_s=0.5, combine_coherence=False
            )
            ref_eval = rec["ref_beats"][rec["ref_beats"] < n / FS]
            m50 = match_beats(beats, ref_eval, tol_s=0.05)
            h_pred = compute_hrv_metrics(beats)
            h_ref = compute_hrv_metrics(ref_eval)
            results.append(dict(
                record=rec["id"],
                subject=rec["subject"],
                f1_50_pct=m50["f1_pct"],
                sdnn_err_ms=abs(h_pred["sdnn_ms"] - h_ref["sdnn_ms"]),
                rmssd_err_ms=abs(h_pred["rmssd_ms"] - h_ref["rmssd_ms"]),
            ))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-npz", type=Path, required=True, help="NPZ archive with <rec>_iq200, <rec>_ref_beats, records, subjects")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for fold metrics JSON")
    ap.add_argument("--enable-i5b", action="store_true", help="Enable 3-ch unwrap-free I5b velocity plugin (21-ch)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False

    with np.load(args.cache_npz, allow_pickle=False) as z:
        rec_ids = [str(r) for r in z["records"]]
        sub_ids = [str(s) for s in z["subjects"]]
        records = []
        for rid, sid in zip(rec_ids, sub_ids):
            t100, x100, cond = extract_causal_1rx_features(z[rid + "_iq200"], enable_i5b=args.enable_i5b)
            if args.enable_i5b:
                # Drop the unresolved 0.30-s alignment tail before windowing.
                t100, x100, cond = t100[:-30], x100[:, :-30], cond[:, :-30]
            if x100.shape[-1] < CHUNK_LEN + LOOKAHEAD:
                continue
            ref = np.asarray(z[rid + "_ref_beats"], dtype=np.float64)
            targets = build_physiological_phase_targets(t100, ref)
            records.append(dict(id=rid, subject=sid, t100=t100, x=x100, cond=cond, ref_beats=ref, targets=targets))

    unique_subs = sorted({r["subject"] for r in records})
    folds = [set(unique_subs[i::args.n_folds]) for i in range(args.n_folds)]
    in_ch = 21 if args.enable_i5b else 18

    all_rows = []
    t0 = time.perf_counter()
    for fi, test_subs in enumerate(folds):
        tr = [r for r in records if r["subject"] not in test_subs]
        te = [r for r in records if r["subject"] in test_subs]
        if not tr or not te:
            continue
        fold_res = train_and_eval_fold(
            tr, te, in_ch=in_ch, epochs=args.epochs, batch_size=args.batch_size,
            lr=args.lr, device=torch.device(args.device), seed=args.seed + fi * 37,
        )
        all_rows.extend(fold_res)
        print("Fold %d/%d done (%d test records)" % (fi + 1, args.n_folds, len(fold_res)), flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(
        enable_i5b=bool(args.enable_i5b),
        n_records=len(all_rows),
        mean_f1_50_pct=float(np.nanmean([r["f1_50_pct"] for r in all_rows])),
        mean_sdnn_err_ms=float(np.nanmean([r["sdnn_err_ms"] for r in all_rows])),
        mean_rmssd_err_ms=float(np.nanmean([r["rmssd_err_ms"] for r in all_rows])),
        elapsed_s=float(time.perf_counter() - t0),
        records=all_rows,
    )
    (args.out_dir / "summary_24ghz.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        "Completed 24-GHz %d-fold CV in %.1fs | F1@50=%.2f%% | SDNN=%.2f ms | RMSSD=%.2f ms"
        % (args.n_folds, summary["elapsed_s"], summary["mean_f1_50_pct"], summary["mean_sdnn_err_ms"], summary["mean_rmssd_err_ms"])
    )


if __name__ == "__main__":
    main()
