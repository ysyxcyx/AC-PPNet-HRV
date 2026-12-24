"""AC-PPNet: Directional concentration for radar heartbeat localization and selective interval reporting."""

from .frontend_viq import (
    compute_1rx_viq3,
    compute_viq,
    extract_viq_3ch_from_z,
    verify_viq_prefix_invariance,
)
from .fusion import audit_vm_calibration, decode_fused, fuse_streams
from .gpll import (
    CROSSING_BUDGET_S,
    FS,
    decode_gpll_fixed_lag,
    decode_gpll_harm2_fixed_lag,
    decode_gpll_harm2_vm_fixed_lag,
    decode_gpll_vm_fixed_lag,
    l4_from_acf,
)
from .losses import (
    DEFAULT_LAG_WEIGHTS,
    SHORT_LAG_WEIGHTS,
    absolute_phase_loss,
    build_physiological_phase_targets,
    compute_acppnet_loss,
    compute_harmonic_coupling_loss,
    compute_hrv_loss,
    compute_omega_aux_loss,
    compute_phasor_manifold_loss,
    compute_von_mises_nll,
    log_i0,
)
from .metrics import (
    compute_hrv_metrics,
    compute_rsa_r,
    holm_bonferroni,
    match_beats,
    signed_rank_exact,
)
from .model import (
    ACPPNet,
    CausalSpatialPhasorUNetV2,
    Native1RXACPPNet,
    count_inference_params,
)
from .uncertainty_eval import (
    FastVonMisesHalfWidth,
    evaluate_e1_directional_coverage,
    evaluate_e2_risk_coverage,
    evaluate_e12_selective_ibi_window,
    exact_binomial_upper_tail,
    exact_e1_subject_pass,
    integer_ceil_retain_count,
    sha256_deterministic_key,
    verify_proposition1_bound,
)

__version__ = "2.5.0"

__all__ = [
    "ACPPNet",
    "CausalSpatialPhasorUNetV2",
    "Native1RXACPPNet",
    "count_inference_params",
    "log_i0",
    "build_physiological_phase_targets",
    "compute_phasor_manifold_loss",
    "compute_omega_aux_loss",
    "compute_hrv_loss",
    "absolute_phase_loss",
    "compute_harmonic_coupling_loss",
    "compute_von_mises_nll",
    "compute_acppnet_loss",
    "DEFAULT_LAG_WEIGHTS",
    "SHORT_LAG_WEIGHTS",
    "FS",
    "CROSSING_BUDGET_S",
    "l4_from_acf",
    "decode_gpll_fixed_lag",
    "decode_gpll_harm2_fixed_lag",
    "decode_gpll_vm_fixed_lag",
    "decode_gpll_harm2_vm_fixed_lag",
    "fuse_streams",
    "decode_fused",
    "audit_vm_calibration",
    "compute_viq",
    "extract_viq_3ch_from_z",
    "compute_1rx_viq3",
    "verify_viq_prefix_invariance",
    "compute_hrv_metrics",
    "match_beats",
    "compute_rsa_r",
    "signed_rank_exact",
    "holm_bonferroni",
    "FastVonMisesHalfWidth",
    "integer_ceil_retain_count",
    "exact_e1_subject_pass",
    "exact_binomial_upper_tail",
    "sha256_deterministic_key",
    "evaluate_e1_directional_coverage",
    "evaluate_e2_risk_coverage",
    "evaluate_e12_selective_ibi_window",
    "verify_proposition1_bound",
]
