"""Single-core CPU (OMP_NUM_THREADS=1) latency & parameter benchmark for AC-PPNet profiles.

Measures amortized Stage-1 neural forward + Float64 GPLL decoding compute per 100 ms
equivalent hop (10 frames at 100 Hz) using one thread. The timing excludes acquisition,
feature extraction, refinement and offline selection.

Usage:
    python scripts/bench_single_core_cpu.py --seconds 60 --repeats 5
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from ac_ppnet import (
    ACPPNet,
    count_inference_params,
    decode_gpll_fixed_lag,
    decode_gpll_harm2_vm_fixed_lag,
    decode_gpll_vm_fixed_lag,
)


@torch.inference_mode()
def bench_profile(name, models, x_dict, cond_t, om_l4, l4_conf, t100, *, decoder="std", repeats=5):
    for m in models:
        m.forward_dict(x_dict[m.in_ch], cond_t if m.use_film else None)

    n_frames = t100.shape[0]
    n_hops = n_frames / 10.0
    nn_ms, gpll_ms, tot_ms = [], [], []

    for _ in range(repeats):
        t0 = time.perf_counter()
        outs = [m.forward_dict(x_dict[m.in_ch], cond_t if m.use_film else None) for m in models]
        t1 = time.perf_counter()

        n = n_frames - 50
        if decoder == "std":
            us, vs, oms = [], [], []
            for o in outs:
                uv = o["uv"][0, :, :n].numpy().astype(np.float64)
                nm = np.sqrt(uv[0] ** 2 + uv[1] ** 2 + 1e-6)
                us.append(uv[0] / nm)
                vs.append(uv[1] / nm)
                oms.append(o["omega"][0, :n].numpy().astype(np.float64))
            decode_gpll_fixed_lag(t100[:n], np.mean(us, 0), np.mean(vs, 0), np.mean(oms, 0), om_l4[:n], l4_conf[:n], 0.5)
        elif decoder == "vm":
            ks = np.stack([o["kappa"][0, :n].numpy().astype(np.float64) for o in outs], axis=0)
            w = ks / np.maximum(ks.sum(axis=0, keepdims=True), 1e-8)
            u1s, v1s, oms = [], [], []
            for o in outs:
                uv = o["uv"][0, :, :n].numpy().astype(np.float64)
                nm = np.sqrt(uv[0] ** 2 + uv[1] ** 2 + 1e-6)
                u1s.append(uv[0] / nm)
                v1s.append(uv[1] / nm)
                oms.append(o["omega"][0, :n].numpy().astype(np.float64))
            u1 = np.sum(w * np.stack(u1s, 0), 0)
            v1 = np.sum(w * np.stack(v1s, 0), 0)
            om = np.sum(w * np.stack(oms, 0), 0)
            decode_gpll_vm_fixed_lag(
                t100[:n], u1, v1, np.mean(ks, 0), om, om_l4[:n], l4_conf[:n], 0.5,
                combine_coherence=(len(models) > 1),
            )
        else:
            ks = np.stack([o["kappa"][0, :n].numpy().astype(np.float64) for o in outs], axis=0)
            w = ks / np.maximum(ks.sum(axis=0, keepdims=True), 1e-8)
            u1s, v1s, u2s, v2s, oms = [], [], [], [], []
            for o in outs:
                uv = o["uv"][0, :, :n].numpy().astype(np.float64)
                nm = np.sqrt(uv[0] ** 2 + uv[1] ** 2 + 1e-6)
                u1s.append(uv[0] / nm)
                v1s.append(uv[1] / nm)
                uv2 = o["uv_harm2"][0, :, :n].numpy().astype(np.float64)
                nm2 = np.sqrt(uv2[0] ** 2 + uv2[1] ** 2 + 1e-6)
                u2s.append(uv2[0] / nm2)
                v2s.append(uv2[1] / nm2)
                oms.append(o["omega"][0, :n].numpy().astype(np.float64))
            u1 = np.sum(w * np.stack(u1s, 0), 0)
            v1 = np.sum(w * np.stack(v1s, 0), 0)
            u2 = np.sum(w * np.stack(u2s, 0), 0)
            v2 = np.sum(w * np.stack(v2s, 0), 0)
            om = np.sum(w * np.stack(oms, 0), 0)
            decode_gpll_harm2_vm_fixed_lag(
                t100[:n], u1, v1, u2, v2, np.mean(ks, 0), om, om_l4[:n], l4_conf[:n], 0.5,
                combine_coherence=(len(models) > 1),
            )
        t2 = time.perf_counter()
        nn_ms.append((t1 - t0) * 1000.0 / n_hops)
        gpll_ms.append((t2 - t1) * 1000.0 / n_hops)
        tot_ms.append((t2 - t0) * 1000.0 / n_hops)

    params = sum(count_inference_params(m) for m in models)
    return dict(
        profile=name,
        n_models=len(models),
        stage1_inference_params=int(params),
        nn_ms_per_100ms_hop=float(np.median(nn_ms)),
        gpll_ms_per_100ms_hop=float(np.median(gpll_ms)),
        total_ms_per_100ms_hop=float(np.median(tot_ms)),
        rtf=float(np.median(tot_ms) / 100.0),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds", type=int, default=60, help="Synthetic stream duration in seconds (default: 60)")
    ap.add_argument("--repeats", type=int, default=5, help="Timing repeats (default: 5)")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to save benchmark JSON")
    args = ap.parse_args()

    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)

    T = args.seconds * 100
    t100 = np.arange(T, dtype=np.float64) / 100.0
    x_dict = {57: torch.randn(1, 57, T), 33: torch.randn(1, 33, T)}
    cond = torch.randn(1, 6, T)
    om_l4 = np.full(T, 2.0 * np.pi * 1.1 / 100.0)
    l4_conf = np.full(T, 0.7)

    def make(arch, h2, vm):
        m = ACPPNet(arch, 50, 16, use_phys_head=False, use_harm2_head=h2, use_vm_head=vm).eval()
        return m

    b0_1x = [make("causal_unet_film57", False, False)]
    b0_3x = [make("causal_unet_film57", False, False), make("causal_unet_joint57", False, False), make("causal_unet_mimo33", False, False)]
    edge_i3 = [make("causal_unet_film57", False, True)]
    edge_full = [make("causal_unet_film57", True, True)]
    prec_3x = [make("causal_unet_film57", False, True), make("causal_unet_joint57", False, True), make("causal_unet_mimo33", False, True)]
    full_3x = [make("causal_unet_film57", True, True), make("causal_unet_joint57", True, True), make("causal_unet_mimo33", True, True)]

    rows = [
        bench_profile("Det-Base Single (1x)", b0_1x, x_dict, cond, om_l4, l4_conf, t100, decoder="std", repeats=args.repeats),
        bench_profile("Det-Base Ensemble (3x)", b0_3x, x_dict, cond, om_l4, l4_conf, t100, decoder="std", repeats=args.repeats),
        bench_profile("AC-PPNet Prec (1x)", edge_i3, x_dict, cond, om_l4, l4_conf, t100, decoder="vm", repeats=args.repeats),
        bench_profile("AC-PPNet Full (1x)", edge_full, x_dict, cond, om_l4, l4_conf, t100, decoder="harm2_vm", repeats=args.repeats),
        bench_profile("AC-PPNet Prec (3x)", prec_3x, x_dict, cond, om_l4, l4_conf, t100, decoder="vm", repeats=args.repeats),
        bench_profile("AC-PPNet Full (3x)", full_3x, x_dict, cond, om_l4, l4_conf, t100, decoder="harm2_vm", repeats=args.repeats),
    ]

    print("Single-Core CPU Benchmark (OMP_NUM_THREADS=1, 100 ms hop budget):")
    print("-" * 96)
    for r in rows:
        print(
            "{:<26s} | S1 params={:9,d} | NN={:6.3f} ms | GPLL={:5.3f} ms | Total={:6.3f} ms/hop | RTF={:.4f} ({:.0f}x RT)".format(
                r["profile"],
                r["stage1_inference_params"],
                r["nn_ms_per_100ms_hop"],
                r["gpll_ms_per_100ms_hop"],
                r["total_ms_per_100ms_hop"],
                r["rtf"],
                100.0 / max(r["total_ms_per_100ms_hop"], 1e-6),
            )
        )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
