"""
intracranial_tumor.py — Intracranial Tumour MRI Analysis
=========================================================
Quantitative MRI analysis for intracranial tumours, covering the
complete pipeline from multi-parametric map extraction through
response assessment and longitudinal volumetric modelling.

Intended population
-------------------
Primary and secondary brain tumours analysed under current clinical imaging
guidelines: glioblastoma (GBM), lower-grade glioma (LGG), brain metastases,
meningioma, and CNS lymphoma.  The framework is protocol-agnostic — it
consumes parameter maps produced by other suite modules (DCE, DSC, DWI, ASL,
T1/T2 mapping) and synthesises them into a tumour-centric report.

Module overview
---------------

**Sub-region masks** (``TumorMasks``)
    Derive or import the three BraTS sub-regions: enhancing tumour (ET),
    tumour core (TC = ET + necrosis), whole tumour (WT = TC + oedema).
    Also builds a peritumoral oedema-only mask (PTOE = WT − TC) and an
    infiltrative margin mask (IM) from DWI/FLAIR overlap.

**Volumetric response** (``RANOAssessor``)
    RANO (2010) and RANO-BM (2012) 2-D bi-dimensional and 3-D volumetric
    response criteria for primary glioma and brain metastases respectively.
    Produces CR / PR / SD / PD calls at each timepoint.

**Multi-parametric histogram analysis** (``TumorHistogram``)
    Per-sub-region histogram metrics (p10, p25, p50, p75, p90, mean, std,
    skewness, kurtosis) for any continuous parameter map (Ktrans, rCBV,
    ADC, T1, rCBF, etc.).  Supports whole-lesion and hot-spot (top-10%)
    summaries.

**Pseudoprogression classification** (``classify_pseudoprogression``)
    ADC-based and DSC-rCBV-based rules to flag pseudoprogression (PsP)
    versus true tumour progression (TP) after chemo-radiation, based on
    published thresholds (Young et al. 2011, Mangla et al. 2010).

**Tumour growth kinetics** (``TumorGrowthKinetics``)
    Longitudinal volumetric modelling: tumour growth rate constant (TGKR),
    volumetric doubling time (VDT), treatment-induced volume change rate,
    and survival surrogate metrics (early volume change at 6–8 weeks).

**Treatment response summary** (``TumorResponseSummary``)
    Aggregates multi-parametric, multi-timepoint data into a per-subject
    response table.  Bridges to ``study_summary.QuantSummary``.

Physics background
------------------
* **Enhancing tumour** reflects breakdown of the blood-brain barrier (BBB)
  and is quantified by Ktrans (DCE) and rCBV (DSC).  Higher Ktrans/rCBV
  correlates with higher grade and poorer prognosis.
* **ADC** in the enhancing core distinguishes necrosis (high ADC) from
  cellular tumour (low ADC).  ADC < 1.0 × 10⁻³ mm²/s in the WT region
  suggests highly cellular (infiltrative) tissue.
* **Pseudoprogression** after temozolomide + RT produces T1ce enlargement
  within 12 weeks of treatment completion without true tumour growth.
  rCBV < 1.47 (relative to contralateral NAWM) and ADC > 1.24 × 10⁻³
  are published thresholds for PsP.
* **RANO 2010 criteria** use the product of two perpendicular diameters
  of the T1ce lesion plus non-enhancing FLAIR lesion (for LGG) to define
  CR/PR/SD/PD.  Three-dimensional volumetric criteria have higher
  inter-rater reproducibility.

References
----------
Wen PY et al. (2010) "Updated Response Assessment Criteria for High-Grade
    Gliomas: RANO Working Group." J Clin Oncol 28:1963–1972.
Lin NU et al. (2015) "Responses and Relapses in Patients with HER2-Positive
    Breast Cancer Brain Metastases." RANO-BM criteria.  J Clin Oncol.
Young RJ et al. (2011) "Potential Utility of Conventional MRI Signs in
    Diagnosing Pseudoprogression."  J Neurooncol 105:539–545.
Mangla R et al. (2010) "Changes in Relative Cerebral Blood Volume 1 Month
    after Radiation-Temozolomide Therapy Can Help Predict Overall Survival."
    AJNR 31:1534–1541.
Ellingson BM et al. (2017) "Pseudoprogression, Radionecrosis, Inflammation or
    True Tumor Progression?"  CNS Oncol 6:157–170.

Quick start
-----------
::

    from mri_suite.clinical.intracranial_tumor import TumorMasks, RANOAssessor, TumorHistogram

    # 1. Build sub-region masks from a BraTS-style segmentation
    masks = TumorMasks.from_brats_seg("sub01_seg.nii.gz")
    print(f"ET volume: {masks.volume_mm3('ET'):.0f} mm³")
    print(f"WT volume: {masks.volume_mm3('WT'):.0f} mm³")

    # 2. Histogram analysis of DCE Ktrans in each sub-region
    hist = TumorHistogram(
        param_map    = "sub01_Kt.nii.gz",
        masks        = masks,
        param_name   = "Kt",
        param_units  = "min-1",
    )
    df = hist.compute()

    # 3. RANO response assessment
    rano = RANOAssessor(subject_id="sub01", criteria="RANO2010")
    rano.add_timepoint("BL", et_volume_mm3=8500, nonenhancing_mm3=12000)
    rano.add_timepoint("W8", et_volume_mm3=6200, nonenhancing_mm3=9500)
    responses = rano.assess()
    print(responses)    # → [{'timepoint': 'W8', 'response': 'PR', ...}]
"""

from __future__ import annotations

__all__ = [
    # Core classes
    "TumorMasks",
    "RANOAssessor",
    "TumorHistogram",
    "TumorGrowthKinetics",
    "TumorResponseSummary",
    # Stateless helpers
    "classify_pseudoprogression",
    "hotspot_mask",
    "nawm_reference",
    "compute_rcbv_ratio",
    "volume_from_mask",
    "diameter_from_mask",
    # Constants
    "RANO_THRESHOLDS",
    "PSEUDOPROG_THRESHOLDS",
    "TUMOR_SUBREGION_LABELS",
]

import csv
import logging
import os
import warnings
from pathlib import Path
from typing import Any

import ants
import numpy as np
from scipy import ndimage
from scipy import stats as scipy_stats

from mri_suite.core.io import load_ants, save_nifti

logger = logging.getLogger(__name__)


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


# ============================================================================
# I/O helpers (private)
# ============================================================================

def _load(path: str) -> tuple[ants.ANTsImage, np.ndarray, tuple, tuple]:
    return load_ants(path, dtype=None)


def _save(arr: np.ndarray, sp: tuple, or_: tuple, path: str,
          meta: dict | None = None) -> None:
    save_nifti(arr, path, spacing=sp, origin=or_, sidecar=meta or {})


def _voxel_volume_mm3(spacing: tuple) -> float:
    """Voxel volume in mm³ from a 3-element spacing tuple."""
    return float(spacing[0]) * float(spacing[1]) * float(spacing[2])


# ============================================================================
# Stateless helpers
# ============================================================================

def volume_from_mask(
    mask:    np.ndarray,
    spacing: tuple,
) -> float:
    """
    Compute volume in mm³ from a binary mask.

    Parameters
    ----------
    mask : np.ndarray  Binary array (True/1 = tumour).
    spacing : tuple    Voxel spacing in mm (3-element).

    Returns
    -------
    float  Volume in mm³.
    """
    return float(np.sum(mask > 0)) * _voxel_volume_mm3(spacing)


def diameter_from_mask(
    mask:    np.ndarray,
    spacing: tuple,
    axis:    int | None = None,
) -> float:
    """
    Estimate the maximum diameter (mm) of a binary mask via its bounding box.

    This approximates the RANO bi-dimensional measurement convention.
    For the longest axis diameter set ``axis=None`` (default); for a
    specific anatomical direction supply the axis index.

    Parameters
    ----------
    mask : np.ndarray
    spacing : tuple
    axis : int or None
        If None, returns the longest dimension of the bounding box.

    Returns
    -------
    float  Diameter in mm.
    """
    if not np.any(mask):
        return 0.0

    coords = np.argwhere(mask > 0)
    extents = coords.max(axis=0) - coords.min(axis=0) + 1   # voxels per axis

    if axis is not None:
        return float(extents[axis]) * float(spacing[axis])

    # Longest diameter across all axes
    diameters = [float(extents[i]) * float(spacing[i]) for i in range(3)]
    return float(max(diameters))


def hotspot_mask(
    param_map:  np.ndarray,
    roi_mask:   np.ndarray,
    percentile: float = 90.0,
) -> np.ndarray:
    """
    Create a "hotspot" mask: voxels in ``roi_mask`` above ``percentile``
    of the parameter distribution within that mask.

    Used to characterise the most aggressive portion of a tumour
    (e.g. top-10% rCBV voxels as a surrogate for the highest-grade region).

    Parameters
    ----------
    param_map : np.ndarray  Continuous parameter map.
    roi_mask  : np.ndarray  Boolean mask.
    percentile : float      Default 90 (top-10%).

    Returns
    -------
    np.ndarray  Boolean mask (same shape as roi_mask).
    """
    roi_vals = param_map[roi_mask.astype(bool)]
    roi_vals = roi_vals[np.isfinite(roi_vals)]
    if len(roi_vals) == 0:
        return np.zeros_like(roi_mask, dtype=bool)
    threshold = np.percentile(roi_vals, percentile)
    return (param_map >= threshold) & roi_mask.astype(bool)


def nawm_reference(
    param_map:    np.ndarray,
    nawm_mask:    np.ndarray,
    stat:         str = "median",
) -> float:
    """
    Compute a reference value from normal-appearing white matter (NAWM),
    used to normalise DSC-rCBV (and optionally DCE Ktrans) to a ratio.

    Parameters
    ----------
    param_map : np.ndarray
    nawm_mask : np.ndarray  Binary NAWM mask (contralateral hemisphere WM).
    stat : str              'median' (default, robust) or 'mean'.

    Returns
    -------
    float  Reference value.
    """
    vals = param_map[nawm_mask.astype(bool)]
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        warnings.warn("nawm_reference: NAWM mask is empty.", UserWarning, stacklevel=2)
        return np.nan
    return float(np.median(vals) if stat == "median" else np.mean(vals))


def compute_rcbv_ratio(
    cbv_map:   np.ndarray,
    nawm_mask: np.ndarray,
    roi_mask:  np.ndarray,
) -> np.ndarray:
    """
    Compute relative CBV (rCBV) = CBV / median(NAWM CBV).

    Normalising to NAWM corrects for inter-subject and inter-session
    variability in DSC dose and AIF.  Published pseudoprogression
    thresholds (e.g. 1.47) are defined in rCBV units.

    Parameters
    ----------
    cbv_map   : np.ndarray  Absolute CBV map (any units).
    nawm_mask : np.ndarray  NAWM reference mask.
    roi_mask  : np.ndarray  Tumour mask (for scoping; rCBV computed everywhere).

    Returns
    -------
    np.ndarray  rCBV map (same shape, ratio units).
    """
    ref = nawm_reference(cbv_map, nawm_mask, stat="median")
    if ref == 0.0 or not np.isfinite(ref):
        warnings.warn("compute_rcbv_ratio: NAWM reference is zero or NaN. "
                      "Returning raw CBV.", UserWarning, stacklevel=2)
        return cbv_map.copy()
    return cbv_map / ref


def classify_pseudoprogression(
    rcbv_et:   float | None = None,
    adc_et_mm2s: float | None = None,
    kt_et:     float | None = None,
    vol_change_pct: float | None = None,
    weeks_post_rt:  float | None = None,
) -> dict:
    """
    Rule-based pseudoprogression (PsP) vs true progression (TP) classifier.

    Applies published thresholds independently to each available biomarker
    and combines them by majority vote.  Any biomarker can be omitted
    (``None``) without affecting the others.

    Parameters
    ----------
    rcbv_et : float or None
        Relative CBV (normalised to contralateral NAWM) in the ET region.
    adc_et_mm2s : float or None
        Mean ADC in the ET region (mm²/s).
    kt_et : float or None
        Mean Ktrans in the ET region (min⁻¹).
    vol_change_pct : float or None
        Percentage change in ET volume from the prior timepoint.
        Positive = growth, negative = shrinkage.
    weeks_post_rt : float or None
        Weeks since completion of radiation therapy.  Pseudoprogression
        is most common in the first 12 weeks post-RT.

    Returns
    -------
    dict with keys:
        'classification' : str   'PsP', 'TP', 'Equivocal', or 'Insufficient_data'
        'confidence'     : str   'high', 'moderate', 'low'
        'votes_psp'      : int   Number of biomarkers favouring PsP
        'votes_tp'       : int   Number of biomarkers favouring TP
        'biomarker_calls': dict  Per-biomarker individual classification
        'rationale'      : list  Plain-English rationale lines
    """
    thr = PSEUDOPROG_THRESHOLDS
    calls: dict[str, str] = {}
    rationale: list[str] = []

    # rCBV
    if rcbv_et is not None:
        if rcbv_et < thr["rCBV_pseudoprog_max"]:
            calls["rCBV"] = "PsP"
            rationale.append(
                f"rCBV={rcbv_et:.2f} < {thr['rCBV_pseudoprog_max']:.2f} "
                f"(Mangla/Young threshold) → PsP"
            )
        elif rcbv_et >= thr["rCBV_true_prog_min"]:
            calls["rCBV"] = "TP"
            rationale.append(
                f"rCBV={rcbv_et:.2f} ≥ {thr['rCBV_true_prog_min']:.2f} → TP"
            )
        else:
            calls["rCBV"] = "Equivocal"
            rationale.append(f"rCBV={rcbv_et:.2f}: equivocal zone")

    # ADC
    if adc_et_mm2s is not None:
        if adc_et_mm2s >= thr["ADC_pseudoprog_min"]:
            calls["ADC"] = "PsP"
            rationale.append(
                f"ADC={adc_et_mm2s*1e3:.3f}×10⁻³ ≥ {thr['ADC_pseudoprog_min']*1e3:.3f} "
                f"(Asao threshold) → PsP"
            )
        elif adc_et_mm2s <= thr["ADC_true_prog_max"]:
            calls["ADC"] = "TP"
            rationale.append(
                f"ADC={adc_et_mm2s*1e3:.3f}×10⁻³ ≤ {thr['ADC_true_prog_max']*1e3:.3f} → TP"
            )
        else:
            calls["ADC"] = "Equivocal"
            rationale.append(f"ADC={adc_et_mm2s*1e3:.3f}×10⁻³: equivocal zone")

    # Ktrans (less validated — treated as supportive only)
    if kt_et is not None:
        if kt_et <= thr["Kt_pseudoprog_max"]:
            calls["Kt"] = "PsP"
            rationale.append(
                f"Ktrans={kt_et:.3f} ≤ {thr['Kt_pseudoprog_max']:.3f} → PsP (supportive)"
            )
        elif kt_et >= thr["Kt_true_prog_min"]:
            calls["Kt"] = "TP"
            rationale.append(
                f"Ktrans={kt_et:.3f} ≥ {thr['Kt_true_prog_min']:.3f} → TP (supportive)"
            )
        else:
            calls["Kt"] = "Equivocal"

    # Early volume change (6–8 weeks post-RT)
    if vol_change_pct is not None and weeks_post_rt is not None and weeks_post_rt <= 12:
        if vol_change_pct <= thr["early_vol_psp_max"] * 100:
            calls["vol_change"] = "PsP"
            rationale.append(
                f"Volume change={vol_change_pct:.1f}% at {weeks_post_rt:.0f} wks "
                f"(within PsP window <12 wks) → PsP"
            )
        elif vol_change_pct > thr["early_vol_psp_max"] * 100:
            calls["vol_change"] = "TP"
            rationale.append(
                f"Volume change={vol_change_pct:.1f}% at {weeks_post_rt:.0f} wks → TP"
            )

    if not calls:
        return {
            "classification":  "Insufficient_data",
            "confidence":      "low",
            "votes_psp":       0,
            "votes_tp":        0,
            "biomarker_calls": calls,
            "rationale":       ["No biomarkers supplied."],
        }

    votes_psp = sum(1 for v in calls.values() if v == "PsP")
    votes_tp  = sum(1 for v in calls.values() if v == "TP")
    n         = len(calls)

    if votes_psp > votes_tp and votes_psp >= (n + 1) // 2:
        classification = "PsP"
        confidence = "high" if votes_psp == n else "moderate"
    elif votes_tp > votes_psp and votes_tp >= (n + 1) // 2:
        classification = "TP"
        confidence = "high" if votes_tp == n else "moderate"
    else:
        classification = "Equivocal"
        confidence = "low"

    return {
        "classification":  classification,
        "confidence":      confidence,
        "votes_psp":       votes_psp,
        "votes_tp":        votes_tp,
        "biomarker_calls": calls,
        "rationale":       rationale,
    }


# ============================================================================
# TumorMasks
# ============================================================================


def _feret_diameters(ij: np.ndarray, spacing2: np.ndarray) -> tuple[float, float]:
    """
    Longest (Feret) diameter of a 2-D voxel set and its perpendicular width.

    Distances are measured between voxel centres and one voxel width is
    added (each voxel spans ±½ voxel around its centre), so an
    axis-aligned run of ``n`` voxels measures ``n`` voxels and diagonal
    directions are not inflated by voxel corners.
    """
    if len(ij) == 0:
        return 0.0, 0.0
    vox = float(np.mean(spacing2))
    pts = np.unique(ij * spacing2, axis=0)
    if len(pts) == 1:
        return vox, vox
    try:
        from scipy.spatial import ConvexHull
        pts = pts[ConvexHull(pts).vertices]
    except (RuntimeError, ValueError):   # Qhull error: degenerate (collinear) set
        pass
    d = pts[:, None, :] - pts[None, :, :]
    dist2 = np.einsum("ijk,ijk->ij", d, d)
    i, j = np.unravel_index(int(np.argmax(dist2)), dist2.shape)
    span = float(np.sqrt(dist2[i, j]))
    u = (pts[j] - pts[i]) / span
    v = np.array([-u[1], u[0]])
    return span + vox, _max_perpendicular_chord(pts, u, v) + vox


def _pct_change(current: float, reference: float) -> float:
    """Percent change; exact at threshold boundaries (no epsilon)."""
    if reference == 0:
        return 0.0 if current == 0 else float("inf")
    return (current - reference) / abs(reference) * 100.0


def _max_perpendicular_chord(hull: np.ndarray, u: np.ndarray, v: np.ndarray,
                             n_samples: int = 256) -> float:
    """Longest chord of the convex polygon ``hull`` along direction ``v``.

    Lines ``{p : p·u = s}`` are swept across the polygon and the length of
    each intersection is measured; the maximum is the RANO perpendicular
    diameter.
    """
    if len(hull) < 3:
        proj = hull @ v
        return float(proj.max() - proj.min())
    a = hull @ u
    b = hull @ v
    edges_a = np.stack([a, np.roll(a, -1)], axis=1)
    edges_b = np.stack([b, np.roll(b, -1)], axis=1)
    best = 0.0
    for s in np.linspace(a.min(), a.max(), n_samples):
        hits = []
        for (a0, a1), (b0, b1) in zip(edges_a, edges_b):
            if (a0 - s) * (a1 - s) <= 0 and a0 != a1:
                hits.append(b0 + (s - a0) / (a1 - a0) * (b1 - b0))
            elif a0 == a1 == s:
                hits.extend([b0, b1])
        if len(hits) >= 2:
            best = max(best, max(hits) - min(hits))
    return float(best)

class TumorMasks:
    """
    Container for BraTS-compatible tumour sub-region masks.

    Sub-regions
    -----------
    ET  : Enhancing tumour (label 1 in BraTS convention)
    TC  : Tumour core = ET + necrosis (label 2; superset of ET)
    WT  : Whole tumour = TC + oedema (label 3; superset of TC)
    PTOE: Peritumoral oedema = WT − TC (derived)
    NEC : Necrosis = TC − ET (derived)

    All masks are stored as boolean arrays with the same spatial
    dimensions.

    Parameters
    ----------
    et, tc, wt : np.ndarray (x,y,z) bool
    spacing : tuple  Voxel spacing in mm (3-element).
    origin  : tuple  Image origin in mm (3-element).
    """

    def __init__(
        self,
        et:      np.ndarray,
        tc:      np.ndarray,
        wt:      np.ndarray,
        spacing: tuple = (1.0, 1.0, 1.0),
        origin:  tuple = (0.0, 0.0, 0.0),
    ) -> None:
        self.ET  = et.astype(bool)
        self.TC  = tc.astype(bool)
        self.WT  = wt.astype(bool)
        self.spacing = tuple(spacing[:3])
        self.origin  = tuple(origin[:3])

    # ── derived sub-regions ────────────────────────────────────────────────

    @property
    def PTOE(self) -> np.ndarray:
        """Peritumoral oedema: WT minus TC."""
        return self.WT & ~self.TC

    @property
    def NEC(self) -> np.ndarray:
        """Necrosis: TC minus ET."""
        return self.TC & ~self.ET

    def get(self, region: str) -> np.ndarray:
        """
        Return the boolean mask for a named region.

        Parameters
        ----------
        region : str  One of 'ET', 'TC', 'WT', 'PTOE', 'NEC'.
        """
        mapping = {
            "ET":   self.ET,
            "TC":   self.TC,
            "WT":   self.WT,
            "PTOE": self.PTOE,
            "NEC":  self.NEC,
        }
        if region not in mapping:
            raise KeyError(
                f"Unknown region '{region}'. Choose from: {list(mapping)}"
            )
        return mapping[region]

    # ── volume / geometry ──────────────────────────────────────────────────

    def volume_mm3(self, region: str = "ET") -> float:
        """Volume of a sub-region in mm³."""
        return volume_from_mask(self.get(region), self.spacing)

    def max_diameter_mm(self, region: str = "ET") -> float:
        """Maximum bounding-box diameter in mm."""
        return diameter_from_mask(self.get(region), self.spacing)

    def bidim_diameters_mm(
        self, region: str = "ET", slice_axis: int = 2,
    ) -> tuple[float, float]:
        """
        RANO in-plane diameters ``(longest, perpendicular)`` in mm.

        For every slice along ``slice_axis`` (axial by default), the
        longest in-plane (Feret) diameter is found and the lesion width
        perpendicular to it is measured.  The slice with the largest
        product is reported, matching the RANO convention of measuring
        on the axial image with the largest cross-section.
        """
        mask = self.get(region)
        best = (0.0, 0.0)
        if not np.any(mask):
            return best
        in_plane = [i for i in range(3) if i != slice_axis]
        sp2 = np.array([float(self.spacing[i]) for i in in_plane])
        for k in np.unique(np.argwhere(mask)[:, slice_axis]):
            sl = np.take(mask, k, axis=slice_axis)
            ld, pd = _feret_diameters(np.argwhere(sl), sp2)
            if ld * pd > best[0] * best[1]:
                best = (ld, pd)
        return best

    def bidim_product_mm2(self, region: str = "ET", slice_axis: int = 2) -> float:
        """
        Bi-dimensional product (longest × perpendicular in-plane
        diameter, mm²) per RANO; see :meth:`bidim_diameters_mm`.
        """
        ld, pd = self.bidim_diameters_mm(region, slice_axis)
        return ld * pd

    def longest_diameter_mm(self, region: str = "ET", slice_axis: int = 2) -> float:
        """Longest in-plane diameter (mm), as used by RANO-BM."""
        mask = self.get(region)
        if not np.any(mask):
            return 0.0
        in_plane = [i for i in range(3) if i != slice_axis]
        sp2 = np.array([float(self.spacing[i]) for i in in_plane])
        return max(
            _feret_diameters(np.argwhere(np.take(mask, k, axis=slice_axis)), sp2)[0]
            for k in np.unique(np.argwhere(mask)[:, slice_axis])
        )

    def summary(self) -> dict[str, float]:
        """Return a dict of volumes and diameters for all sub-regions."""
        result = {}
        for region in ["ET", "TC", "WT", "PTOE", "NEC"]:
            result[f"vol_mm3_{region}"]        = self.volume_mm3(region)
            result[f"max_diam_mm_{region}"]    = self.max_diameter_mm(region)
        ld, pd = self.bidim_diameters_mm("ET")
        result["longest_diam_mm_ET"]   = ld
        result["perp_diam_mm_ET"]      = pd
        result["bidim_product_mm2_ET"] = ld * pd
        result["bidim_product_mm2_WT"] = self.bidim_product_mm2("WT")
        return result

    # ── constructors ──────────────────────────────────────────────────────

    @classmethod
    def from_brats_seg(
        cls, seg_path: str, convention: str = "auto",
    ) -> TumorMasks:
        """
        Build TumorMasks from a BraTS integer segmentation NIfTI.

        Label conventions
        -----------------
        ``'brats2021'`` (BraTS 2017–2021): 1 = NCR/NET, 2 = ED, 4 = ET
        ``'brats2023'`` (BraTS 2023+):     1 = NCR,     2 = ED, 3 = ET

        In both, TC = NCR ∪ ET and WT = NCR ∪ ED ∪ ET.

        ``convention='auto'`` picks ``'brats2021'`` when label 4 is present
        and ``'brats2023'`` when label 3 is present.  With only labels 1/2
        both conventions agree (no ET).  Pass the convention explicitly
        when it is known.

        Parameters
        ----------
        seg_path   : str  Path to integer-label NIfTI.
        convention : str  'auto', 'brats2021' or 'brats2023'.
        """
        _, seg, sp, or_ = _load(seg_path)
        seg = np.rint(seg).astype(int)
        labels = set(np.unique(seg).tolist()) - {0}

        if convention == "auto":
            if 4 in labels and 3 in labels:
                raise ValueError(
                    "Segmentation contains both labels 3 and 4; "
                    "pass convention='brats2021' or 'brats2023'."
                )
            convention = "brats2021" if 4 in labels else "brats2023"
        if convention not in ("brats2021", "brats2023"):
            raise ValueError(
                f"Unknown convention '{convention}'; "
                "use 'auto', 'brats2021' or 'brats2023'."
            )
        et_label = 4 if convention == "brats2021" else 3
        unexpected = labels - {1, 2, et_label}
        if unexpected:
            raise ValueError(
                f"Labels {sorted(unexpected)} are not part of the "
                f"{convention} convention (1, 2, {et_label})."
            )

        et = seg == et_label
        ncr = seg == 1
        tc = ncr | et
        wt = tc | (seg == 2)
        return cls(et=et, tc=tc, wt=wt, spacing=sp, origin=or_)

    @classmethod
    def from_arrays(
        cls,
        et:      np.ndarray,
        tc:      np.ndarray | None = None,
        wt:      np.ndarray | None = None,
        spacing: tuple = (1.0, 1.0, 1.0),
        origin:  tuple = (0.0, 0.0, 0.0),
    ) -> TumorMasks:
        """
        Build TumorMasks from boolean arrays.

        If only ``et`` is provided, ``tc`` and ``wt`` default to ``et``.
        Useful when you have only an enhancing tumour mask from a manual
        segmentation.
        """
        if tc is None:
            tc = et.copy()
        if wt is None:
            wt = et.copy()
        return cls(et=et, tc=tc, wt=wt, spacing=spacing, origin=origin)

    @classmethod
    def from_threshold(
        cls,
        t1ce_image:  str,
        flair_image: str | None = None,
        brain_mask:  str | None = None,
        et_sigma:    float = 2.5,
        wt_sigma:    float = 2.0,
        spacing:     tuple | None = None,
    ) -> TumorMasks:
        """
        Threshold-based tumour mask without deep-learning segmentation.

        Used when antspynet is unavailable or for quick QC.

        Algorithm
        ---------
        1. ET mask: T1ce voxels > (NAWM mean + et_sigma × NAWM std).
           NAWM is estimated as the central 50th percentile of brain voxels
           (excluding the top and bottom 25%).
        2. WT mask (if FLAIR provided): FLAIR voxels > (NAWM + wt_sigma × std).
        3. TC mask: dilation of ET by 2 mm to include necrotic core.

        Parameters
        ----------
        t1ce_image  : str   T1 post-contrast image (required).
        flair_image : str or None   FLAIR image for oedema segmentation.
        brain_mask  : str or None   Binary brain mask (improves thresholding).
        et_sigma    : float         Threshold multiplier for ET.
        wt_sigma    : float         Threshold multiplier for WT.
        spacing     : tuple or None If None, read from t1ce_image.
        """
        _, t1ce, sp, or_ = _load(t1ce_image)
        if spacing is not None:
            sp = tuple(spacing[:3])

        # Brain mask
        if brain_mask is not None:
            _, bm, _, _ = _load(brain_mask)
            brain = bm.astype(bool)
        else:
            brain = t1ce > np.percentile(t1ce[t1ce > 0], 5)

        # NAWM reference: voxels between 25th and 75th percentile of brain signal
        brain_vals = t1ce[brain]
        brain_vals = brain_vals[brain_vals > 0]  # exclude background zeros
        if len(brain_vals) < 10:
            raise ValueError(
                "from_threshold: brain mask contains too few non-zero voxels. "
                "Supply a brain_mask or check that t1ce_image is skull-stripped."
            )
        q25, q75   = np.percentile(brain_vals, [25, 75])
        nawm_vals  = brain_vals[(brain_vals >= q25) & (brain_vals <= q75)]
        nawm_vals  = nawm_vals[nawm_vals > 0]
        if len(nawm_vals) == 0:
            nawm_vals = brain_vals
        nawm_mean  = float(nawm_vals.mean())
        nawm_std   = float(nawm_vals.std()) + 1e-6

        # ET: hyper-intense on T1ce
        et_thresh = nawm_mean + et_sigma * nawm_std
        et = brain & (t1ce >= et_thresh)
        # Remove very small clusters (< 5 voxels)
        labeled, n_labels = ndimage.label(et)
        for lbl in range(1, n_labels + 1):
            if (labeled == lbl).sum() < 5:
                et[labeled == lbl] = False

        # TC: dilate ET by ~2 mm to include surrounding necrosis
        vox_mm = float(np.mean(sp[:3]))
        dil_vox = max(1, round(2.0 / vox_mm))
        struct  = ndimage.generate_binary_structure(3, 1)
        tc = ndimage.binary_dilation(et, structure=struct, iterations=dil_vox)
        tc &= brain

        # WT: FLAIR-based or TC dilation
        if flair_image is not None:
            _, flair, _, _ = _load(flair_image)
            flair_vals = flair[brain]
            fq25, fq75 = np.percentile(flair_vals, [25, 75])
            fnawm_vals = flair_vals[(flair_vals >= fq25) & (flair_vals <= fq75)]
            fnawm_mean = float(fnawm_vals.mean())
            fnawm_std  = float(fnawm_vals.std()) + 1e-6
            wt_thresh  = fnawm_mean + wt_sigma * fnawm_std
            wt = brain & (flair >= wt_thresh)
            wt = wt | tc   # whole tumour is superset of TC
        else:
            # Fall back: dilate TC by additional 5 mm
            dil2 = max(1, round(5.0 / vox_mm))
            wt   = ndimage.binary_dilation(tc, structure=struct, iterations=dil2)
            wt  &= brain

        return cls(et=et, tc=tc, wt=wt, spacing=sp, origin=or_)

    def save(self, outdir: str, prefix: str = "tumor") -> dict[str, str]:
        """
        Save all sub-region masks as NIfTI files.

        Returns
        -------
        dict {region: path}
        """
        os.makedirs(outdir, exist_ok=True)
        paths = {}
        for region in ["ET", "TC", "WT", "PTOE", "NEC"]:
            arr  = self.get(region).astype(np.float32)
            path = str(Path(outdir) / f"{prefix}_{region}.nii.gz")
            _save(arr, self.spacing, self.origin, path,
                  meta={"region": region, "volume_mm3": self.volume_mm3(region)})
            paths[region] = path
        logger.info(f"[TumorMasks] Saved to {outdir}")
        return paths

    def __repr__(self) -> str:
        vols = {r: f"{self.volume_mm3(r):.0f}" for r in ["ET", "TC", "WT"]}
        return (
            f"TumorMasks("
            f"ET={vols['ET']} mm³, TC={vols['TC']} mm³, WT={vols['WT']} mm³)"
        )


# ============================================================================
# TumorHistogram
# ============================================================================

class TumorHistogram:
    """
    Per-sub-region histogram analysis of a continuous parameter map.

    Computes percentile-based, shape, and hotspot statistics for each
    tumour sub-region (ET, TC, WT, PTOE, NEC) and optionally for a
    user-defined reference region (e.g. contralateral NAWM).

    Parameters
    ----------
    param_map  : str or np.ndarray  Parameter map (NIfTI path or array).
    masks      : TumorMasks          Sub-region masks.
    param_name : str                 Parameter label (used in output CSV).
    param_units: str                 Units string (used in output CSV).
    nawm_mask  : np.ndarray or None  NAWM mask for ratio computation.
    """

    REGIONS = ["ET", "TC", "WT", "PTOE", "NEC"]

    def __init__(
        self,
        param_map:   str | np.ndarray,
        masks:       TumorMasks,
        param_name:  str = "param",
        param_units: str = "",
        nawm_mask:   np.ndarray | None = None,
    ) -> None:
        if isinstance(param_map, str):
            _, arr, _, _ = _load(param_map)
            self.param_arr = arr.astype(np.float32)
        else:
            self.param_arr = np.asarray(param_map, dtype=np.float32)

        self.masks       = masks
        self.param_name  = param_name
        self.param_units = param_units
        self.nawm_mask   = nawm_mask

    def _region_stats(self, region: str) -> dict[str, float]:
        """Compute histogram statistics for one sub-region."""
        mask = self.masks.get(region)
        vals = self.param_arr[mask]
        vals = vals[np.isfinite(vals)]

        if len(vals) < 5:
            nan = float("nan")
            return {
                "n_voxels": len(vals), "mean": nan, "median": nan,
                "std": nan, "p10": nan, "p25": nan, "p75": nan,
                "p90": nan, "skewness": nan, "kurtosis": nan,
                "hotspot_mean": nan, "hotspot_p90": nan,
                "volume_mm3": self.masks.volume_mm3(region),
            }

        hs_mask  = hotspot_mask(self.param_arr, mask, percentile=90.0)
        hs_vals  = self.param_arr[hs_mask]
        hs_vals  = hs_vals[np.isfinite(hs_vals)]

        return {
            "n_voxels":    len(vals),
            "volume_mm3":  self.masks.volume_mm3(region),
            "mean":        float(np.mean(vals)),
            "median":      float(np.median(vals)),
            "std":         float(np.std(vals)),
            "p10":         float(np.percentile(vals, 10)),
            "p25":         float(np.percentile(vals, 25)),
            "p75":         float(np.percentile(vals, 75)),
            "p90":         float(np.percentile(vals, 90)),
            "skewness":    float(scipy_stats.skew(vals)),
            "kurtosis":    float(scipy_stats.kurtosis(vals)),
            "hotspot_mean": float(np.mean(hs_vals)) if len(hs_vals) else float("nan"),
            "hotspot_p90":  float(np.percentile(hs_vals, 90)) if len(hs_vals) else float("nan"),
        }

    def compute(
        self,
        regions:    list[str] | None = None,
        normalise:  bool = False,
    ) -> list[dict]:
        """
        Compute histogram statistics for all (or selected) sub-regions.

        Parameters
        ----------
        regions : list of str or None
            Sub-regions to process.  Default: all five (ET, TC, WT, PTOE, NEC).
        normalise : bool
            If True and ``nawm_mask`` was provided, also compute
            ratio-to-NAWM for mean and hotspot_mean.

        Returns
        -------
        list of dicts — one per sub-region, containing all histogram metrics.
        """
        if regions is None:
            regions = self.REGIONS

        nawm_ref = None
        if normalise and self.nawm_mask is not None:
            nawm_ref = nawm_reference(self.param_arr, self.nawm_mask)

        rows = []
        for region in regions:
            row: dict[str, Any] = {"param": self.param_name, "units": self.param_units,
                                   "region": region}
            row.update(self._region_stats(region))
            if nawm_ref is not None and np.isfinite(nawm_ref) and nawm_ref != 0:
                row["mean_ratio_nawm"]     = row["mean"] / nawm_ref
                row["hotspot_mean_ratio"]  = row["hotspot_mean"] / nawm_ref
            rows.append(row)

        logger.info(
            f"[TumorHistogram] {self.param_name}: "
            f"{len(rows)} sub-regions processed"
        )
        return rows

    def save_csv(self, outfile: str, regions: list[str] | None = None) -> str:
        """Write histogram table to CSV and return the path."""
        rows = self.compute(regions=regions)
        if not rows:
            return outfile
        Path(outfile).parent.mkdir(parents=True, exist_ok=True)
        with open(outfile, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        logger.info(f"[TumorHistogram] CSV → {outfile}")
        return outfile


# ============================================================================
# RANOAssessor
# ============================================================================

class RANOAssessor:
    """
    RANO / RANO-BM response assessment for longitudinal tumour studies.

    Supports three criteria sets:
      * ``'RANO2010'``   — Updated RANO for high-grade glioma (Wen 2010).
                           Uses bi-dimensional product of the T1ce lesion.
      * ``'RANO_BM'``    — Brain metastases criteria (Lin 2015).
                           Uses the sum of longest diameters (RECIST-like).
      * ``'VOLUMETRIC'`` — 3-D volumetric adaptation (Ellingson 2017).
                           More reproducible than bi-dimensional.

    CR additionally requires ``off_steroids=True`` and a clinically stable
    patient.  Baselines below the 10 mm measurable-disease threshold are
    reported as ``'NonMeasurable'`` instead of PR/PD.

    Parameters
    ----------
    subject_id : str
    criteria   : str   One of 'RANO2010', 'RANO_BM', 'VOLUMETRIC'.
    baseline_tp : str   Label of the baseline timepoint.
    """

    def __init__(
        self,
        subject_id:   str = "sub",
        criteria:     str = "RANO2010",
        baseline_tp:  str = "BL",
    ) -> None:
        if criteria not in RANO_THRESHOLDS:
            raise ValueError(
                f"Unknown criteria '{criteria}'. "
                f"Choose from: {list(RANO_THRESHOLDS)}"
            )
        self.subject_id  = subject_id
        self.criteria    = criteria
        self.baseline_tp = baseline_tp
        self._thr        = RANO_THRESHOLDS[criteria]
        self._timepoints: list[dict] = []

    # ── data entry ────────────────────────────────────────────────────────

    def add_timepoint(
        self,
        timepoint_id:       str,
        et_volume_mm3:      float | None = None,
        nonenhancing_mm3:   float | None = None,
        bidim_product_mm2:  float | None = None,
        new_lesions:        bool = False,
        steroids_stable:    bool = True,
        clinically_stable:  bool = True,
        notes:              str = "",
        sum_longest_diam_mm: float | None = None,
        min_perp_diam_mm:   float | None = None,
        off_steroids:       bool = False,
    ) -> None:
        """
        Record a tumour measurement at one timepoint.

        For RANO2010/RANO_BM: supply ``bidim_product_mm2`` (the product of
        longest × perpendicular diameters in mm²).  For VOLUMETRIC, supply
        ``et_volume_mm3``.  Both can be provided.

        Parameters
        ----------
        timepoint_id       : str    e.g. 'BL', 'W8', 'W16', 'W24'.
        et_volume_mm3      : float  ET volume (mm³) for volumetric criteria.
        nonenhancing_mm3   : float  Non-enhancing FLAIR lesion (LGG only).
        bidim_product_mm2  : float  Longest × perpendicular diameter (mm²).
        new_lesions        : bool   Any new lesions detected → auto PD.
        steroids_stable    : bool   Steroid dose stable or decreasing.
        clinically_stable  : bool   No clinical deterioration.
        notes              : str
        sum_longest_diam_mm: float  Sum of longest diameters (mm); the
                                    RANO-BM metric.
        min_perp_diam_mm   : float  Smaller of the two perpendicular
                                    diameters (mm), used to check that the
                                    baseline lesion is measurable (≥ 10 mm).
        off_steroids       : bool   Off corticosteroids (or physiologic
                                    dose only); required for CR.
        """
        self._timepoints.append({
            "timepoint_id":      timepoint_id,
            "et_volume_mm3":     et_volume_mm3,
            "nonenhancing_mm3":  nonenhancing_mm3,
            "bidim_product_mm2": bidim_product_mm2,
            "new_lesions":       new_lesions,
            "steroids_stable":   steroids_stable,
            "clinically_stable": clinically_stable,
            "notes":             notes,
            "sum_longest_diam_mm": sum_longest_diam_mm,
            "min_perp_diam_mm":  min_perp_diam_mm,
            "off_steroids":      off_steroids,
        })
        logger.info(
            f"[RANO] {self.subject_id} {timepoint_id}: "
            f"vol={et_volume_mm3} mm³  bidim={bidim_product_mm2} mm²"
        )

    def add_from_masks(
        self,
        masks:       TumorMasks,
        timepoint_id: str,
        **kwargs,
    ) -> None:
        """
        Convenience wrapper: extract measurements directly from a TumorMasks
        object and call ``add_timepoint``.

        Parameters
        ----------
        masks        : TumorMasks
        timepoint_id : str
        **kwargs     : Passed to ``add_timepoint`` (new_lesions, steroids_stable …)
        """
        ld, pd = masks.bidim_diameters_mm("ET")
        kwargs.setdefault("sum_longest_diam_mm", masks.longest_diameter_mm("ET"))
        kwargs.setdefault("min_perp_diam_mm", min(ld, pd))
        self.add_timepoint(
            timepoint_id      = timepoint_id,
            et_volume_mm3     = masks.volume_mm3("ET"),
            nonenhancing_mm3  = masks.volume_mm3("PTOE"),
            bidim_product_mm2 = ld * pd,
            **kwargs,
        )

    # ── response assessment ───────────────────────────────────────────────

    def _get_baseline(self) -> dict | None:
        for tp in self._timepoints:
            if tp["timepoint_id"] == self.baseline_tp:
                return tp
        return None

    def _nadir(self, metric: str) -> float | None:
        """Smallest observed metric value (best response) since baseline."""
        values = [tp[metric] for tp in self._timepoints if tp[metric] is not None]
        return float(min(values)) if values else None

    def _classify(
        self,
        current:   float,
        baseline:  float,
        nadir:     float,
        new_lesions: bool,
        off_steroids: bool,
        clinically_stable: bool = True,
        thresholds: dict | None = None,
    ) -> str:
        """Apply RANO threshold rules and return CR/PR/SD/PD."""
        thr = thresholds or self._thr
        if new_lesions:
            return "PD"

        # Percent change from nadir (for PR/SD/PD per RANO — compared to nadir)
        pct_from_baseline = _pct_change(current, baseline)
        pct_from_nadir    = _pct_change(current, nadir)

        # CR: complete disappearance, off steroids, clinically stable
        if current <= 0.0 and off_steroids and clinically_stable:
            return "CR"

        if pct_from_nadir >= thr["PD"]["change_pct"]:
            return "PD"

        if pct_from_baseline <= thr["PR"]["change_pct"]:
            return "PR"

        return "SD"

    def assess(self) -> list[dict]:
        """
        Assess response at each non-baseline timepoint.

        Returns
        -------
        list of dicts, one per non-baseline timepoint:
            timepoint_id, response (CR/PR/SD/PD),
            pct_change_from_baseline, pct_change_from_nadir,
            et_volume_mm3, bidim_product_mm2, new_lesions, notes.
        """
        baseline = self._get_baseline()
        if baseline is None:
            warnings.warn(
                f"RANOAssessor: no baseline timepoint '{self.baseline_tp}' found. "
                "Add it first with add_timepoint().",
                UserWarning, stacklevel=2,
            )
            return []

        # Choose the primary metric based on criteria
        thr = self._thr
        if self.criteria == "VOLUMETRIC":
            metric = "et_volume_mm3"
        elif self.criteria == "RANO_BM":
            # Lin 2015: thresholds apply to the sum of longest diameters
            metric = "sum_longest_diam_mm"
        else:
            metric = "bidim_product_mm2"
            if baseline.get(metric) is None and baseline.get("et_volume_mm3") is not None:
                # Volume fallback must use the volumetric thresholds
                warnings.warn(
                    "RANOAssessor: no bi-dimensional product at baseline; "
                    "falling back to ET volume with VOLUMETRIC thresholds "
                    "(−65% / +40%).",
                    UserWarning, stacklevel=2,
                )
                metric = "et_volume_mm3"
                thr = RANO_THRESHOLDS["VOLUMETRIC"]

        # Measurable-disease check at baseline (RANO 2010 / RANO-BM)
        measurable = True
        if self.criteria == "RANO2010" and metric == "bidim_product_mm2":
            mpd = baseline.get("min_perp_diam_mm")
            if mpd is not None and mpd < RANO_MEASURABLE_MIN_MM:
                measurable = False
        elif self.criteria == "RANO_BM":
            sld = baseline.get("sum_longest_diam_mm")
            if sld is not None and sld < RANO_MEASURABLE_MIN_MM:
                measurable = False
        if not measurable:
            warnings.warn(
                "RANOAssessor: baseline lesion is below the 10 mm "
                "measurable-disease threshold; percentage-based PR/PD "
                "is not assessed (only new lesions → PD and complete "
                "response → CR).",
                UserWarning, stacklevel=2,
            )

        baseline_val = baseline.get(metric)
        if baseline_val is None or baseline_val == 0:
            warnings.warn(
                f"RANOAssessor: baseline {metric} is None or 0. "
                "Cannot compute percent change.",
                UserWarning, stacklevel=2,
            )
            return []

        results = []
        running_nadir = baseline_val

        for tp in self._timepoints:
            if tp["timepoint_id"] == self.baseline_tp:
                continue
            current_val = tp.get(metric)
            if current_val is None:
                results.append({
                    "timepoint_id":              tp["timepoint_id"],
                    "response":                  "Unknown",
                    "pct_change_from_baseline":  None,
                    "pct_change_from_nadir":     None,
                    "et_volume_mm3":             tp.get("et_volume_mm3"),
                    "bidim_product_mm2":         tp.get("bidim_product_mm2"),
                    "new_lesions":               tp["new_lesions"],
                    "criteria":                  self.criteria,
                    "notes":                     tp["notes"],
                })
                continue

            running_nadir = min(running_nadir, current_val)
            pct_bl = _pct_change(current_val, baseline_val)
            pct_nd = _pct_change(current_val, running_nadir)

            response = self._classify(
                current_val, baseline_val, running_nadir,
                tp["new_lesions"], tp.get("off_steroids", False),
                tp["clinically_stable"], thr,
            )
            if not measurable and response in ("PR", "PD") and not tp["new_lesions"]:
                response = "NonMeasurable"

            results.append({
                "subject_id":                self.subject_id,
                "timepoint_id":              tp["timepoint_id"],
                "response":                  response,
                "pct_change_from_baseline":  round(pct_bl, 1),
                "pct_change_from_nadir":     round(pct_nd, 1),
                "et_volume_mm3":             tp.get("et_volume_mm3"),
                "bidim_product_mm2":         tp.get("bidim_product_mm2"),
                "new_lesions":               tp["new_lesions"],
                "steroids_stable":           tp["steroids_stable"],
                "clinically_stable":         tp["clinically_stable"],
                "criteria":                  self.criteria,
                "metric":                    metric,
                "measurable_baseline":       measurable,
                "notes":                     tp["notes"],
            })

        return results

    def best_response(self) -> str:
        """Return the best response classification across all timepoints."""
        order = {"CR": 0, "PR": 1, "SD": 2, "NonMeasurable": 3, "PD": 4,
                 "Unknown": 5}
        results = self.assess()
        if not results:
            return "Unknown"
        return min((r["response"] for r in results), key=lambda x: order.get(x, 5))

    def save_csv(self, outfile: str) -> str:
        """Write the response table to CSV."""
        rows = self.assess()
        if not rows:
            return outfile
        Path(outfile).parent.mkdir(parents=True, exist_ok=True)
        with open(outfile, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return outfile

    def __repr__(self) -> str:
        n_tp = len(self._timepoints)
        br   = self.best_response() if n_tp > 1 else "N/A"
        return (
            f"RANOAssessor(subject={self.subject_id!r}, criteria={self.criteria!r}, "
            f"n_timepoints={n_tp}, best_response={br!r})"
        )


# ============================================================================
# TumorGrowthKinetics
# ============================================================================

class TumorGrowthKinetics:
    """
    Longitudinal tumour growth modelling.

    Fits an exponential growth/decay model to serial ET volumes to estimate:
      * TGKR — tumour growth kinetics rate (mm³/day, net growth rate)
      * VDT  — volumetric doubling time (days)
      * k    — exponential growth constant (day⁻¹), negative = shrinkage
      * Treatment response onset — first timepoint with significant shrinkage

    Also computes non-parametric metrics:
      * Early volume change (EVC): % change at the first post-treatment scan
      * Best overall volume change

    Model
    -----
    V(t) = V0 × exp(k × t)

    where t is days from baseline and k is estimated by log-linear regression.
    VDT = ln(2) / k (defined only when k > 0, i.e. growing tumour).

    Parameters
    ----------
    subject_id : str
    """

    def __init__(self, subject_id: str = "sub") -> None:
        self.subject_id  = subject_id
        self._data: list[dict] = []   # list of {days, volume_mm3, timepoint_id}

    def add_timepoint(
        self,
        timepoint_id: str,
        volume_mm3:   float,
        days:         float,
    ) -> None:
        """
        Record a tumour volume measurement.

        Parameters
        ----------
        timepoint_id : str    e.g. 'BL', 'W6', 'W12', 'W24'.
        volume_mm3   : float  ET (or WT) volume in mm³.
        days         : float  Days from treatment start (or from baseline).
        """
        self._data.append({
            "timepoint_id": timepoint_id,
            "volume_mm3":   float(volume_mm3),
            "days":         float(days),
        })
        self._data.sort(key=lambda x: x["days"])

    def fit(self) -> dict:
        """
        Fit exponential growth model and return kinetics parameters.

        Returns
        -------
        dict with keys:
            k_per_day       : float   Growth rate constant (day⁻¹)
            VDT_days        : float   Volumetric doubling time (NaN if k ≤ 0)
            TGKR_mm3_day    : float   Tumour growth kinetics rate (mm³/day)
            V0_mm3          : float   Fitted baseline volume (mm³)
            r_squared       : float   Fit quality
            early_vol_change_pct : float  % change at first post-BL timepoint
            best_vol_change_pct  : float  Best (most negative) % change
            n_timepoints    : int
        """
        if len(self._data) < 2:
            warnings.warn(
                "TumorGrowthKinetics.fit: ≥2 timepoints required.",
                UserWarning, stacklevel=2,
            )
            return {"n_timepoints": len(self._data)}

        times = np.array([d["days"] for d in self._data])
        vols  = np.array([d["volume_mm3"] for d in self._data])

        # Protect against zero/negative volumes
        vols_safe = np.maximum(vols, 0.1)
        log_v     = np.log(vols_safe)

        # Log-linear regression: log(V) = log(V0) + k*t
        if len(times) >= 2:
            slope, intercept, r, _, _ = scipy_stats.linregress(times, log_v)
        else:
            slope, intercept, r = 0.0, float(log_v[0]), 0.0

        k     = float(slope)
        V0    = float(np.exp(intercept))
        r2    = float(r ** 2)
        TGKR  = k * V0   # mm³/day at t=0

        VDT = float(np.log(2) / k) if k > 1e-6 else float("nan")

        # Non-parametric metrics
        v0_actual = vols[0]
        early_chg = (vols[1] - v0_actual) / (abs(v0_actual) + 1e-9) * 100.0 if len(vols) > 1 else float("nan")
        best_chg  = float(min((v - v0_actual) / (abs(v0_actual) + 1e-9) * 100.0 for v in vols[1:]) if len(vols) > 1 else float("nan"))

        return {
            "subject_id":           self.subject_id,
            "k_per_day":            round(k, 6),
            "VDT_days":             round(VDT, 1) if np.isfinite(VDT) else float("nan"),
            "TGKR_mm3_day":         round(TGKR, 2),
            "V0_mm3":               round(V0, 1),
            "r_squared":            round(r2, 4),
            "early_vol_change_pct": round(float(early_chg), 1),
            "best_vol_change_pct":  round(best_chg, 1),
            "n_timepoints":         len(self._data),
        }

    def predict(self, days: float) -> float:
        """
        Predict tumour volume at a future timepoint using the fitted model.

        Parameters
        ----------
        days : float  Days from baseline.

        Returns
        -------
        float  Predicted volume in mm³.
        """
        params = self.fit()
        return float(params["V0_mm3"] * np.exp(params["k_per_day"] * days))

    def __repr__(self) -> str:
        n = len(self._data)
        return (
            f"TumorGrowthKinetics(subject={self.subject_id!r}, "
            f"n_timepoints={n})"
        )


# ============================================================================
# TumorResponseSummary
# ============================================================================

class TumorResponseSummary:
    """
    Multi-parametric, multi-timepoint response summary for a single subject.

    Aggregates:
      * Volumetric data (TumorMasks at each timepoint)
      * Histogram data (TumorHistogram rows)
      * RANO response (RANOAssessor)
      * Growth kinetics (TumorGrowthKinetics)
      * Pseudoprogression call (classify_pseudoprogression)

    Produces a flat per-timepoint CSV suitable for merging into a
    cohort-level table.

    Parameters
    ----------
    subject_id  : str
    session_ids : list of str   Ordered list of session labels.
    """

    def __init__(
        self,
        subject_id:  str,
        session_ids: list[str] | None = None,
    ) -> None:
        self.subject_id  = subject_id
        self.session_ids = session_ids or []
        self._rows: list[dict] = []

    def add_timepoint(
        self,
        timepoint_id:    str,
        days_from_bl:    float,
        masks:           TumorMasks | None = None,
        histogram_rows:  list[dict] | None = None,
        rano_response:   str | None = None,
        psp_result:      dict | None = None,
        extra:           dict | None = None,
    ) -> None:
        """
        Add all data for one imaging timepoint.

        Parameters
        ----------
        timepoint_id   : str
        days_from_bl   : float    Days from baseline.
        masks          : TumorMasks or None
        histogram_rows : list of dicts from TumorHistogram.compute()
        rano_response  : str or None  'CR', 'PR', 'SD', 'PD'
        psp_result     : dict from classify_pseudoprogression() or None
        extra          : dict   Any additional key-value pairs.
        """
        row: dict[str, Any] = {
            "subject_id":    self.subject_id,
            "timepoint_id":  timepoint_id,
            "days_from_bl":  days_from_bl,
        }

        if masks is not None:
            row.update(masks.summary())

        if rano_response is not None:
            row["rano_response"] = rano_response

        if psp_result is not None:
            row["psp_classification"] = psp_result.get("classification")
            row["psp_confidence"]     = psp_result.get("confidence")
            row["psp_votes_psp"]      = psp_result.get("votes_psp")
            row["psp_votes_tp"]       = psp_result.get("votes_tp")

        # Flatten histogram rows: pivot by (region, stat) → one column each
        if histogram_rows:
            for hrow in histogram_rows:
                region = hrow.get("region", "")
                param  = hrow.get("param", "")
                prefix = f"{param}_{region}"
                for k, v in hrow.items():
                    if k not in ("param", "units", "region"):
                        row[f"{prefix}_{k}"] = v

        if extra:
            row.update(extra)

        self._rows.append(row)

    def save_csv(self, outfile: str) -> str:
        """
        Write the summary table to a CSV file.

        All columns across all timepoints are included; missing values
        are written as empty strings.
        """
        if not self._rows:
            warnings.warn(
                "TumorResponseSummary.save_csv: no rows to write.",
                UserWarning, stacklevel=2,
            )
            return outfile

        # Collect all column names across all rows
        all_keys: list[str] = []
        seen: set = set()
        for row in self._rows:
            for k in row:
                if k not in seen:
                    all_keys.append(k)
                    seen.add(k)

        Path(outfile).parent.mkdir(parents=True, exist_ok=True)
        with open(outfile, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
            writer.writeheader()
            for row in self._rows:
                writer.writerow({k: row.get(k, "") for k in all_keys})

        logger.info(
            f"[TumorResponseSummary] {outfile}  "
            f"({len(self._rows)} rows × {len(all_keys)} cols)"
        )
        return outfile

    def to_quant_summary(self, summary, param_name: str = "ET_volume_mm3") -> None:
        """
        Push ET volumes into a ``study_summary.QuantSummary`` via ``add_maps``.

        Parameters
        ----------
        summary    : QuantSummary instance
        param_name : str   Parameter key to add (default 'ET_volume_mm3').
        """
        for row in self._rows:
            val = row.get("vol_mm3_ET")
            if val is None or not np.isfinite(val):
                continue
            summary.add_maps(
                maps       = {param_name: np.array([val], dtype=np.float32)},
                roi_mask   = None,
                subject_id = self.subject_id,
                session_id = row.get("timepoint_id", ""),
                roi_label  = "ET",
            )

    def __repr__(self) -> str:
        n = len(self._rows)
        return (
            f"TumorResponseSummary("
            f"subject={self.subject_id!r}, "
            f"n_timepoints={n})"
        )
