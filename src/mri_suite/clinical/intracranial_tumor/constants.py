"""Label sets and response thresholds (RANO and pseudoprogression)."""

from __future__ import annotations

from typing import Any

# ============================================================================
# Constants
# ============================================================================

TUMOR_SUBREGION_LABELS: dict[int, str] = {
    1: "enhancing_tumor",   # ET
    2: "tumor_core",        # TC  (ET + necrosis)
    3: "whole_tumor",       # WT  (TC + oedema)
}

# RANO 2010 / RANO-BM thresholds (volumetric adaption of bi-dimensional)
RANO_THRESHOLDS: dict[str, dict] = {
    "RANO2010": {
        "CR":  {"change_pct": -100.0, "requires_no_steroids": True,
                "requires_no_enhancement": True},
        "PR":  {"change_pct": -50.0},   # ≥50% decrease in bi-dimensional product
        "PD":  {"change_pct":  25.0},   # ≥25% increase
        # SD: anything between PR and PD
    },
    "RANO_BM": {
        # Lin 2015: applied to the SUM OF LONGEST DIAMETERS (RECIST-like),
        # not to bi-dimensional products.
        "CR":  {"change_pct": -100.0, "requires_no_steroids": True},
        "PR":  {"change_pct": -30.0},   # ≥30% decrease in sum of LD
        "PD":  {"change_pct":  20.0},   # ≥20% increase in sum of LD (vs nadir)
    },
    "VOLUMETRIC": {
        # 3-D volumetric (Ellingson 2015 modified criteria)
        "CR":  {"change_pct": -100.0, "requires_no_steroids": True},
        "PR":  {"change_pct": -65.0},   # ≥65% volume decrease ≈ 50% bi-dim
        "PD":  {"change_pct":  40.0},   # ≥40% volume increase ≈ 25% bi-dim
    },
}

# Minimum measurable lesion size (mm): RANO 2010 / RANO 2.0 require both
# perpendicular diameters ≥ 10 mm; RANO-BM requires longest diameter ≥ 10 mm.
RANO_MEASURABLE_MIN_MM: float = 10.0

# Pseudoprogression vs true progression published thresholds
PSEUDOPROG_THRESHOLDS: dict[str, Any] = {
    # rCBV (relative to contralateral NAWM)
    "rCBV_pseudoprog_max": 1.47,     # Young et al. 2011 / Mangla et al. 2010
    "rCBV_true_prog_min":  1.47,
    # ADC (×10⁻³ mm²/s) in enhancing tumour
    "ADC_pseudoprog_min":  1.24e-3,  # mm²/s  (Asao et al. 2018)
    "ADC_true_prog_max":   1.00e-3,
    # Ktrans (min⁻¹) — less validated, indicative only
    "Kt_pseudoprog_max":   0.08,
    "Kt_true_prog_min":    0.10,
    # Fractional tumour burden change at ~6–8 weeks post-RT
    "early_vol_psp_max":   0.10,     # <10% volume increase  → likely PsP
}
