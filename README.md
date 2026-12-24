# AC-PPNet: Directional Concentration for Radar Heartbeat Localization and Selective Interval Reporting

**Reference implementation · v2.6.0 · MIT License**

Yixuan Chen, Feiyang Zheng, Zhenmiao Deng\*, and Shaocan Fan  
School of Electronics and Communication Engineering, Sun Yat-sen University & School of Biomedical Engineering, Guangdong Medical University

AC-PPNet predicts continuous circular heartbeat phase and a scalar von Mises directional concentration $\kappa$ from contactless chest-wall radar features. A single learned concentration head (+49 inference parameters per causal U-Net member) simultaneously governs multi-receiver circular consensus weighting, fixed-lag generalized phase-locked loop (GPLL) gain modulation, and beat-level selective interval reporting.

![Deployment-time AC-PPNet pipeline](assets/fig1_acppnet_framework.png)

## Quick Start and Unit Verification

Using a Python environment with the packages in `requirements.txt` (`numpy`, `scipy`, `torch`), run the 13 CPU unit tests and the zero-data streaming demonstration:

```sh
python tests/test_ac_ppnet.py
python scripts/demo_synthetic_stream.py
```

The 13 unit tests verify exact parameter budgets and training-head removal, strict causal prefix invariance, FP64 von Mises $\log I_0(\kappa)$ autograd gradients, the Proposition 1 perturbation bound, second-harmonic orientation invariance, decoder switches, concentration-weighted consensus, risk-coverage and selective interval evaluators, and HRV gap-continuity masks. `demo_synthetic_stream.py` runs an end-to-end training step and decodes a simulated multi-member stream containing one low-concentration discordant channel.

## Model Variants

| Configuration | Active inference heads beyond Det-Base | Extra parameters per member |
| :--- | :--- | ---: |
| `Prec` | Directional concentration $\kappa$ | 49 |
| `Harm` | Coupled second harmonic $p^{(2)}$ | 98 |
| `Harm+Prec` | Second harmonic $p^{(2)}$ + concentration $\kappa$ | 147 |
| `Full` | Second harmonic $p^{(2)}$ + concentration $\kappa$ (auxiliary head dropped at inference) | 147 |

`Full` appends a training-only asymmetric phase head that sets phase $0$ at each ECG R peak and phase $\pi$ at the cycle split $\mathrm{clip}(0.35\sqrt{T}, 0.22, \min(0.42, 0.80T))$ for cycle duration $T$ seconds. Call `drop_training_only_heads()` prior to inference or export so the auxiliary branch adds zero runtime parameters.

### Directional Supervision and Circular Consensus

For normalized phasor $p = (u + iv)/\sqrt{u^2 + v^2 + 10^{-6}}$, the directional von Mises training objective is

$$
\ell_{\mathrm{VM}} = -\kappa \mathrm{Re}(p e^{-i\theta}) + \log I_0(\kappa) + 2.55.
$$

For numerical stability across $\kappa \in [0.1, 50]$, `log_i0` evaluates $\kappa + \log I_{0e}(\kappa)$ in FP64 using exponentially scaled Bessel functions with exact derivative $I_{1e}(\kappa)/I_{0e}(\kappa)$.

`fuse_streams(..., mode="vm_weighted")` forms precision weights $w_m = \kappa_m / \sum_j \kappa_j$. Writing $Z = \sum_m w_m p_m$ with $|p_m|, |p'_m| \le 1$, Proposition 1 guarantees that whenever

$$
\delta = \sum_m w_m |p'_m - p_m| + \sum_m |w'_m - w_m| < |Z|,
$$

the resultant angular deviation satisfies

$$
|\arg(Z'\overline{Z})| \le \arcsin(\delta / |Z|).
$$

### HRV Loss Inputs

For `compute_acppnet_loss(out, targets, frame_mask, hrv_tensors=spans, w_hrv=0.35)`, pass a binary frame mask `[B, T]` or `[1, T]` and `spans = (starts, ends, periods, beat_valid, adjacent)`:

- `starts` and `ends` (`torch.long`, shape `[B, J]`): in-range integer frame indices; `periods`: reference interval durations in seconds.
- `beat_valid` (`[B, J]`) and `adjacent` (`[B, J - 1]`): binary flags marking valid beat pairs and contiguous adjacent interval pairs without gap bridging.

## Selective Reporting and Evaluation Modules

Candidate quality scores average the trailing 16 concentration frames through each candidate timestamp and propagate to refined beats:

| Function | Role |
| :--- | :--- |
| `evaluate_e1_directional_coverage` | Audits central von Mises arc coverage against reference phase directions across nominal levels. |
| `evaluate_e2_risk_coverage` | Computes normalized partial AURC risk reduction across 50%–100% retention using integer-ceiling cutoffs $\lfloor(pN + 99)/100\rfloor$ and deterministic SHA-256 tie-breaking. |
| `evaluate_e12_selective_ibi_window` | Compares unpruned All-Beats, Top-90% concentration gating, and 1,000 count-matched random masks with explicit adjacent-interval break geometry (`pred_no_gap`, `ref_no_gap`, `pred_same_chain`). |

## Key Experimental Highlights

- **60-GHz FMCW Benchmark (`n = 25`, TI IWR6843AOP + BIOPAC ECG)**: Three-member `Prec` and `Full` achieve `21.27 ms` and `21.64 ms` dual-state IBI MAE with median respiratory sinus arrhythmia correlation $r_{\mathrm{RSA}} = 0.83$, substantially outperforming six external baselines (`61.63–396.15 ms` IBI MAE). Single-member `Prec` halves parameters (`2.10x` fewer) relative to three-member `Det-Ref` at `0.46 ms` per 100-ms hop on a single desktop CPU core.
- **24-GHz CW Cross-Band Validation (`n = 30`, 135 public recordings, Schellenberger et al.)**: Causal `Full` achieves `26.46 ms` midpoint IBI MAE and `16.22 ms` RMSSD MAE (`15.61 ms` under `Prec`), cutting RMSSD error by more than half against noncausal neural comparators (`64.84–68.50 ms`) and spectral pipelines (`206.72 ms`).
- **Consensus Polarity Rescue (`Fold 2` & Multi-Seed Refits)**: Across 30 multi-seed Joint-Net refits, `Prec` and `Harm+Prec` incur `0/10` reversals each while inverted `Full` runs collapse to $\kappa = 0.100$ (vs. `8.62–15.95` aligned). Precision-weighted consensus wins `15/15` paired comparisons on `Fold 2` and rescues polarity inversions by up to `+38.42 pp`.
- **Selective Top-90% Interval Reporting**: Concentration ranking lowers partial candidate risk by `5.47 pp` at 60 GHz ($p_{\mathrm{Holm}} = 5.84 \times 10^{-6}$) and `6.67 pp` at 24 GHz. Top-90% selection further reduces midpoint IBI MAE by `3.75 ms` at 60 GHz ($p_{\mathrm{Holm}} = 8.94 \times 10^{-7}$) and `6.43 ms` at 24 GHz over count-matched random masking while preserving higher continuous midpoint support (`76.96%` vs. `72.39%` at 60 GHz; `77.13%` vs. `71.72%` at 24 GHz).
- **Embedded Rockchip RK3566 Real-Time Streaming**: Explicit-state ONNX Runtime ring-buffer streaming paired with vectorized FP64 GPLL decoding executes in `47.59–90.61 ms` per `160-ms` hop (`29.74%–56.63%` single-core ARM Cortex-A55 duty cycle; `6.98%–16.17%` at `640-ms` hop), alongside `93.29 ms` RKNN FP16 NPU execution over 8-s windows (`<= 1.488 ms` beat deviation vs. FP32).

## Included Scripts and Scope

- `scripts/bench_single_core_cpu.py`: Single-core amortized forward, circular fusion, and GPLL timing benchmark.
- `scripts/demo_synthetic_stream.py`: End-to-end synthetic streaming demo with discordant-channel suppression.
- `scripts/run_24ghz_schellenberger.py`: Reference training and evaluation script for the public 24-GHz CW dataset (`https://doi.org/10.6084/m9.figshare.12186516`).

Raw 60-GHz human radar and ECG recordings remain protected under institutional ethics approval (Approval No. KY-2025-215-01, Seventh Affiliated Hospital, Sun Yat-sen University); de-identified summary tables are available from the corresponding author upon reasonable institutional request.
