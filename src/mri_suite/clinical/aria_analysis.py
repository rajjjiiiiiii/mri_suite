"""
aria_analysis.py — ARIA (Amyloid-Related Imaging Abnormalities) Pipeline
=========================================================================
Quantitative analysis of ARIA-E (edema/sulcal effusions) and ARIA-H
(microhemorrhages and superficial siderosis) for anti-amyloid immunotherapy
monitoring.

Clinical background
-------------------
ARIA is the principal MRI-based safety endpoint in anti-amyloid antibody
trials (lecanemab, donanemab, aducanumab).  Two subtypes:

  ARIA-E  — Vasogenic edema and/or sulcal effusions.  Detected on FLAIR.
             Signal hyperintensity in white matter or subarachnoid spaces.
             Grading: Mild / Moderate / Severe by lesion number and size.

  ARIA-H  — Microhemorrhages (MH) and superficial siderosis (SS).
             Detected on T2*/SWI as signal hypointensities.
             Grading: 0–4 by count (microhemorrhages) or extent (siderosis).

FDA-recommended imaging protocol (2023 guidance)
-------------------------------------------------
  FLAIR   — 3T, 3-D FLAIR, 1×1×1 mm³ or better
  T2*GRE  — 3T, TE ≥ 20ms, FA 20°, ≤ 2mm slice
  SWI     — preferred over T2*GRE when available
  T1w     — for structural reference and registration

Grading criteria (ARIA-E by lesion number / maximum diameter)
-------------------------------------------------------------
  Mild:     1 location, < 5 cm longest diameter
  Moderate: 1 location, 5–10 cm; or 2–5 locations (any size)
  Severe:   > 10 cm; or > 5 locations; or any sulcal effusion with midline shift

ARIA-H grading (microhemorrhages per hemisphere)
-------------------------------------------------
  Grade 0: none
  Grade 1: 1–4
  Grade 2: 5–9
  Grade 3: 10–19
  Grade 4: ≥ 20 or new superficial siderosis

References
----------
Sperling RA et al. (2011). Amyloid-related imaging abnormalities in
amyloid-modifying therapeutic trials. Alzheimers Dement 7(4):367-385.

FDA (2023). Early Alzheimer's Disease: Developing Drugs for Treatment —
Guidance for Industry.

Lecanemab label (2023). LEQEMBI prescribing information — ARIA monitoring
section. Eisai / Biogen.

Quick start
-----------
    from mri_suite.clinical.aria_analysis import ARIAAnalysis

    aria = ARIAAnalysis(
        flair_bl   = "sub01_ses-BL_FLAIR.nii.gz",
        flair_fu   = "sub01_ses-FU_FLAIR.nii.gz",
        swi_bl     = "sub01_ses-BL_SWI.nii.gz",
        swi_fu     = "sub01_ses-FU_SWI.nii.gz",
        t1w        = "sub01_ses-BL_T1w.nii.gz",
        outdir     = "./aria/sub01/",
        subject_id = "sub01",
    )
    result = aria.run()
    report = aria.write_report()
"""



from __future__ import annotations

import csv
import json
import logging
import os
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import ants
import numpy as np
from scipy import ndimage
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
)
from scipy.ndimage import (
    label as nd_label,
)

from mri_suite.core.io import load_ants, save_nifti

logger = logging.getLogger(__name__)

__all__ = [
    "ARIAResult",
    "ARIAAnalysis",
    "detect_aria_e",
    "detect_aria_h",
    "compute_aria_change",
    "run_aria_study",
]


# ============================================================================
# ARIA grading constants (FDA / Sperling 2011)
# ============================================================================

# ARIA-E grading thresholds (mm, longest diameter of lesion cluster)
_ARIA_E_GRADE = {
    "Mild":     {"max_locations": 1, "max_diameter_mm": 50.0},
    "Moderate": {"max_locations": 5, "max_diameter_mm": 100.0},
    "Severe":   {"max_locations": float("inf"), "max_diameter_mm": float("inf")},
}

# ARIA-H microhemorrhage count thresholds (per hemisphere)
_ARIA_H_MH_GRADE = {0: (0, 0), 1: (1, 4), 2: (5, 9), 3: (10, 19), 4: (20, 9999)}

# Detection thresholds
_FLAIR_SIGMA_FACTOR   = 2.5   # FLAIR hyperintensity: mean + N×σ in NAWM
_T2S_SIGMA_FACTOR     = 2.5   # T2*/SWI hypointensity: mean - N×σ in WM
_MIN_ARIA_E_MM3       = 30.0  # minimum lesion volume to count as ARIA-E (mm³)
_MIN_ARIA_H_MM3       = 2.0   # minimum lesion volume to count as MH (mm³)
_FLAIR_DILATION_VOXELS = 1    # morphological dilation to connect nearby lesions
_SWI_EROSION_VOXELS   = 1     # erode SWI candidates to remove noise fringe


# ============================================================================
# I/O helpers
# ============================================================================

def _load(path: str) -> tuple[np.ndarray, tuple, tuple]:
    """Load a NIfTI image; return (array_float32, spacing_3d, origin_3d)."""
    _, arr, sp, or_ = load_ants(path)
    return arr, sp, or_


def _save(arr: np.ndarray, spacing: tuple, origin: tuple,
          path: str, meta: dict | None = None) -> None:
    """Write array to NIfTI and co-write a JSON sidecar with metadata."""
    save_nifti(arr, path, spacing=spacing, origin=origin, sidecar=meta or {})


def _register(moving: str, fixed: str,
               type_of_transform: str = "Rigid") -> ants.ANTsImage:
    """Register moving to fixed; return warped image."""
    result = ants.registration(
        fixed             = ants.image_read(fixed),
        moving            = ants.image_read(moving),
        type_of_transform = type_of_transform,
        verbose           = False,
    )
    return result["warpedmovout"]


# ============================================================================
# White-matter mask construction
# ============================================================================

def _estimate_nawm_mask(
    t1w_arr: np.ndarray,
    brain_mask: np.ndarray,
    percentile_lo: float = 35.0,
    percentile_hi: float = 65.0,
) -> np.ndarray:
    """
    Estimate a normal-appearing white matter (NAWM) mask from T1w signal.

    WM appears bright on T1w; we select voxels in the middle-to-upper
    percentile range within the brain mask, then erode slightly to exclude
    partial-volume cortex.

    This is a simplified atlas-free approach.  For production use, replace
    with a probabilistic WM segmentation (e.g. FSL FAST, FreeSurfer).

    Parameters
    ----------
    t1w_arr : np.ndarray (x, y, z)   T1-weighted signal.
    brain_mask : np.ndarray (x, y, z) Boolean brain mask.
    percentile_lo, percentile_hi : float
        Intensity percentile range within brain that corresponds to WM.

    Returns
    -------
    nawm : np.ndarray (x, y, z) bool
    """
    brain_vals = t1w_arr[brain_mask]
    lo = float(np.percentile(brain_vals, percentile_lo))
    hi = float(np.percentile(brain_vals, percentile_hi))
    wm_rough = brain_mask & (t1w_arr >= lo) & (t1w_arr <= hi)

    # Erode to reduce grey matter contamination at WM–GM boundary
    selem = ndimage.generate_binary_structure(3, 1)
    nawm  = binary_erosion(wm_rough, structure=selem, iterations=2)
    return nawm.astype(bool)


# ============================================================================
# ARIA-E detection (FLAIR hyperintensity)
# ============================================================================

def detect_aria_e(
    flair_fu:    np.ndarray,
    flair_bl:    np.ndarray | None,
    brain_mask:  np.ndarray,
    nawm_mask:   np.ndarray,
    spacing_mm:  tuple,
    sigma_factor: float = _FLAIR_SIGMA_FACTOR,
    min_vol_mm3:  float = _MIN_ARIA_E_MM3,
    dilation_vox: int   = _FLAIR_DILATION_VOXELS,
) -> dict:
    """
    Detect ARIA-E lesions as FLAIR hyperintensities.

    Algorithm
    ---------
    1. If a baseline FLAIR is provided, compute the difference image
       (follow-up − baseline) to isolate *new* signal change.
       Otherwise analyse the follow-up image directly (cross-sectional).
    2. Estimate the NAWM signal distribution (mean μ, std σ) in the
       follow-up FLAIR as the reference for normal tissue.
    3. Threshold at mean + sigma_factor×σ to obtain candidate voxels.
    4. Apply the brain mask and morphological dilation (connect nearby lesions).
    5. Label connected components; compute volume and longest diameter.
    6. Filter by minimum volume; assign ARIA-E grade.

    Parameters
    ----------
    flair_fu : np.ndarray (x, y, z)
        Follow-up FLAIR image (registered to T1w / baseline space).
    flair_bl : np.ndarray or None
        Baseline FLAIR (same space).  Used for subtraction if provided.
    brain_mask : np.ndarray (x, y, z) bool
        Brain mask.
    nawm_mask : np.ndarray (x, y, z) bool
        Normal-appearing WM mask for reference statistics.
    spacing_mm : tuple (3,)
        Voxel dimensions in mm.
    sigma_factor : float
        Threshold = μ_nawm + sigma_factor × σ_nawm.  Default 2.5.
    min_vol_mm3 : float
        Minimum lesion volume to count (mm³).
    dilation_vox : int
        Morphological dilation radius (voxels) to connect nearby lesions.

    Returns
    -------
    dict with keys:
        'lesion_mask'      : (x,y,z) bool   detected ARIA-E voxels
        'lesion_labels'    : (x,y,z) int    connected component labels
        'n_lesions'        : int             number of lesions above threshold
        'total_volume_mm3' : float           total lesion volume (mm³)
        'max_diameter_mm'  : float           longest lesion diameter (mm)
        'lesion_stats'     : list of dict    per-lesion stats
        'threshold'        : float           signal threshold used
        'nawm_mean'        : float
        'nawm_std'         : float
        'grade'            : str             'None'/'Mild'/'Moderate'/'Severe'
        'input_mode'       : str             'subtraction' or 'cross-sectional'
    """
    voxel_vol_mm3 = float(np.prod(spacing_mm))

    # ── Signal image to threshold ─────────────────────────────────────────────
    if flair_bl is not None:
        # Normalise both images to NAWM median before subtracting to reduce
        # scanner-specific scale differences between timepoints
        bl_norm = float(np.median(flair_bl[nawm_mask]))
        fu_norm = float(np.median(flair_fu[nawm_mask]))
        if bl_norm > 0 and fu_norm > 0:
            signal = flair_fu / fu_norm - flair_bl / bl_norm
        else:
            signal = flair_fu - flair_bl
        input_mode = "subtraction"
    else:
        signal = flair_fu.copy()
        input_mode = "cross-sectional"

    # ── Reference NAWM statistics ─────────────────────────────────────────────
    nawm_vals = signal[nawm_mask & brain_mask]
    if nawm_vals.size < 100:
        warnings.warn(
            "NAWM mask has fewer than 100 voxels.  FLAIR threshold may be "
            "unreliable.  Check brain mask and T1w registration.",
            UserWarning, stacklevel=2,
        )
    nawm_mean = float(nawm_vals.mean()) if nawm_vals.size > 0 else 0.0
    nawm_std  = float(nawm_vals.std())  if nawm_vals.size > 0 else 1.0
    threshold = nawm_mean + sigma_factor * nawm_std

    # ── Candidate voxels ──────────────────────────────────────────────────────
    candidates = brain_mask & (signal > threshold)

    # Morphological dilation connects nearby hyperintense voxels into one lesion
    if dilation_vox > 0:
        selem      = ndimage.generate_binary_structure(3, 1)
        candidates = binary_dilation(candidates, structure=selem,
                                     iterations=dilation_vox)
        candidates &= brain_mask    # clip back to brain

    # ── Connected component labelling ─────────────────────────────────────────
    labeled, n_raw = nd_label(candidates)

    # ── Per-lesion analysis ───────────────────────────────────────────────────
    lesion_stats: list[dict[str, Any]] = []
    lesion_mask   = np.zeros_like(candidates, dtype=bool)
    final_labels  = np.zeros_like(labeled)
    lesion_count  = 0

    for comp_idx in range(1, n_raw + 1):
        comp      = labeled == comp_idx
        vol_mm3   = float(comp.sum()) * voxel_vol_mm3
        if vol_mm3 < min_vol_mm3:
            continue   # too small — skip

        # Longest diameter: bounding box diagonal
        coords  = np.argwhere(comp)
        extents = (coords.max(axis=0) - coords.min(axis=0)) * np.array(spacing_mm)
        diam_mm = float(np.linalg.norm(extents))

        # Centroid in mm
        centroid_mm = tuple(
            float(coords[:, i].mean() * spacing_mm[i]) for i in range(3)
        )

        lesion_count += 1
        lesion_stats.append({
            "lesion_id":       lesion_count,
            "volume_mm3":      round(vol_mm3, 1),
            "diameter_mm":     round(diam_mm, 1),
            "centroid_mm":     centroid_mm,
            "mean_signal":     round(float(signal[comp].mean()), 4),
            "peak_signal":     round(float(signal[comp].max()), 4),
        })
        lesion_mask[comp]             = True
        final_labels[comp]            = lesion_count

    # ── Summary stats ─────────────────────────────────────────────────────────
    total_vol   = sum(s["volume_mm3"] for s in lesion_stats)
    max_diam    = max((s["diameter_mm"] for s in lesion_stats), default=0.0)

    # ── Grading (Sperling 2011 / FDA guidance) ────────────────────────────────
    grade = _grade_aria_e(lesion_count, max_diam)

    return {
        "lesion_mask":      lesion_mask,
        "lesion_labels":    final_labels,
        "n_lesions":        lesion_count,
        "total_volume_mm3": round(total_vol, 1),
        "max_diameter_mm":  round(max_diam, 1),
        "lesion_stats":     lesion_stats,
        "threshold":        round(threshold, 4),
        "nawm_mean":        round(nawm_mean, 4),
        "nawm_std":         round(nawm_std,  4),
        "grade":            grade,
        "input_mode":       input_mode,
    }


def _grade_aria_e(n_lesions: int, max_diameter_mm: float) -> str:
    """
    Assign ARIA-E grade per Sperling (2011) / FDA (2023).

    Severe:   >5 locations, OR any lesion >10 cm, OR sulcal effusions with
              midline shift (midline shift not automatically detectable —
              requires radiologist review; flagged here by >10 cm criterion).
    Moderate: 2–5 locations, OR any lesion 5–10 cm in a single location.
    Mild:     1 location, <5 cm.
    None:     no lesions detected.

    Clinical actions: None/Mild → CONTINUE; Moderate → CAUTION/WITHHOLD;
    Severe → DISCONTINUE (per FDA 2023 guidance for anti-amyloid therapies).
    """
    if n_lesions == 0:
        return "None"
    if n_lesions > 5 or max_diameter_mm > 100.0:
        return "Severe"
    if n_lesions > 1 or max_diameter_mm > 50.0:
        return "Moderate"
    return "Mild"


# ============================================================================
# ARIA-H detection (T2*/SWI hypointensity — microhemorrhages & siderosis)
# ============================================================================

def detect_aria_h(
    swi_fu:      np.ndarray,
    swi_bl:      np.ndarray | None,
    brain_mask:  np.ndarray,
    nawm_mask:   np.ndarray,
    spacing_mm:  tuple,
    sigma_factor: float = _T2S_SIGMA_FACTOR,
    min_mh_mm3:   float = _MIN_ARIA_H_MM3,
    erosion_vox:  int   = _SWI_EROSION_VOXELS,
) -> dict:
    """
    Detect ARIA-H lesions (microhemorrhages + superficial siderosis) as
    T2*/SWI signal hypointensities.

    Algorithm
    ---------
    1. Estimate WM signal distribution (mean μ, std σ) in SWI.
    2. Threshold at mean − sigma_factor×σ to find dark candidates.
    3. Erode by erosion_vox to remove single-voxel noise.
    4. If baseline SWI provided: remove candidate voxels that were already
       hypointense at baseline (i.e. not new ARIA-H).
    5. Label connected components; classify as MH (< 10mm diameter, rounded)
       or superficial siderosis (linear, elongated along cortical surface).
    6. Grade by MH count per hemisphere.

    Parameters
    ----------
    swi_fu : np.ndarray (x, y, z)
        Follow-up SWI or T2*GRE magnitude image (registered to T1w space).
    swi_bl : np.ndarray or None
        Baseline SWI in same space.  Used to identify *new* hypointensities.
    brain_mask : np.ndarray (x, y, z) bool
    nawm_mask : np.ndarray (x, y, z) bool
        WM mask for signal reference.
    spacing_mm : tuple (3,)
    sigma_factor : float
        Threshold = μ_wm − sigma_factor × σ_wm.  Default 2.5.
    min_mh_mm3 : float
        Minimum volume to count as a microhemorrhage.  Default 2.0 mm³.
    erosion_vox : int
        Erosion to remove single-voxel noise.  Default 1.

    Returns
    -------
    dict with keys:
        'lesion_mask'         : (x,y,z) bool   all ARIA-H candidates
        'mh_mask'             : (x,y,z) bool   microhemorrhage candidates
        'ss_mask'             : (x,y,z) bool   superficial siderosis candidates
        'lesion_labels'       : (x,y,z) int    connected component labels
        'n_microhemorrhages'  : int
        'n_new_microhemorrhages' : int          new since baseline
        'total_mh_volume_mm3' : float
        'siderosis_detected'  : bool
        'lesion_stats'        : list of dict   per-lesion stats
        'grade'               : int            0–4 (ARIA-H grade)
        'threshold'           : float
    """
    voxel_vol_mm3 = float(np.prod(spacing_mm))

    # ── WM reference statistics ───────────────────────────────────────────────
    wm_vals    = swi_fu[nawm_mask & brain_mask]
    wm_mean    = float(wm_vals.mean()) if wm_vals.size > 0 else 0.0
    wm_std     = float(wm_vals.std())  if wm_vals.size > 0 else 1.0
    threshold  = wm_mean - sigma_factor * wm_std

    # ── Candidate hypointense voxels ──────────────────────────────────────────
    candidates = brain_mask & (swi_fu < threshold)

    # Morphological erosion removes isolated noise voxels
    if erosion_vox > 0:
        selem      = ndimage.generate_binary_structure(3, 1)
        candidates = binary_erosion(candidates, structure=selem,
                                    iterations=erosion_vox)

    # ── Subtract baseline lesions to isolate new ARIA-H ───────────────────────
    if swi_bl is not None:
        bl_threshold  = wm_mean - sigma_factor * wm_std
        bl_candidates = brain_mask & (swi_bl < bl_threshold)
        if erosion_vox > 0:
            bl_candidates = binary_erosion(
                bl_candidates, structure=selem, iterations=erosion_vox
            )
        new_mask    = candidates & ~bl_candidates
    else:
        new_mask     = candidates

    # ── Connected component labelling ─────────────────────────────────────────
    labeled, n_raw = nd_label(candidates)

    # ── Per-lesion classification ─────────────────────────────────────────────
    lesion_stats: list[dict[str, Any]] = []
    mh_mask        = np.zeros_like(candidates, dtype=bool)
    ss_mask        = np.zeros_like(candidates, dtype=bool)
    final_labels   = np.zeros_like(labeled)
    mh_count       = 0
    new_mh_count   = 0
    siderosis_flag = False

    for comp_idx in range(1, n_raw + 1):
        comp      = labeled == comp_idx
        vol_mm3   = float(comp.sum()) * voxel_vol_mm3
        if vol_mm3 < min_mh_mm3:
            continue

        coords  = np.argwhere(comp)
        extents = (coords.max(axis=0) - coords.min(axis=0)) * np.array(spacing_mm)
        diam_mm = float(np.linalg.norm(extents))
        is_new  = bool((new_mask & comp).sum() > comp.sum() * 0.5)

        # Classification heuristic:
        # Superficial siderosis: elongated (largest extent >> 10mm, low vol/diam ratio)
        max_extent = float(extents.max())
        vol_diam_ratio = vol_mm3 / max(diam_mm, 1.0)
        is_siderosis = (max_extent > 10.0) and (vol_diam_ratio < 15.0) and (vol_mm3 < 500.0)

        centroid = tuple(float(coords[:, i].mean() * spacing_mm[i]) for i in range(3))
        lesion_type = "siderosis" if is_siderosis else "microhemorrhage"

        lesion_stats.append({
            "lesion_id":   len(lesion_stats) + 1,
            "type":        lesion_type,
            "volume_mm3":  round(vol_mm3, 1),
            "diameter_mm": round(diam_mm, 1),
            "centroid_mm": centroid,
            "is_new":      is_new,
        })

        if is_siderosis:
            ss_mask[comp]  = True
            siderosis_flag = True
        else:
            mh_mask[comp]  = True
            mh_count       += 1
            if is_new:
                new_mh_count += 1

        final_labels[comp] = len(lesion_stats)

    total_vol = sum(
        s["volume_mm3"] for s in lesion_stats
        if s["type"] == "microhemorrhage"
    )

    # ── ARIA-H grading (MH count, Grade 0–4) ─────────────────────────────────
    grade = _grade_aria_h(mh_count, siderosis_flag)

    return {
        "lesion_mask":               mh_mask | ss_mask,
        "mh_mask":                   mh_mask,
        "ss_mask":                   ss_mask,
        "lesion_labels":             final_labels,
        "n_microhemorrhages":        mh_count,
        "n_new_microhemorrhages":    new_mh_count,
        "total_mh_volume_mm3":       round(total_vol, 1),
        "siderosis_detected":        siderosis_flag,
        "lesion_stats":              lesion_stats,
        "grade":                     grade,
        "threshold":                 round(threshold, 4),
        "wm_mean":                   round(wm_mean, 4),
        "wm_std":                    round(wm_std, 4),
    }


def _grade_aria_h(n_mh: int, siderosis: bool) -> int:
    """
    Assign ARIA-H grade (0–4) by microhemorrhage count (Sperling 2011).

    Grade 0 — none
    Grade 1 — 1–4 microhemorrhages, no macrohemorrhage
    Grade 2 — 5–9 microhemorrhages
    Grade 3 — ≥ 10 microhemorrhages
    Grade 4 — ≥ 10 microhemorrhages with macrohemorrhage, or superficial
               siderosis in any number → DISCONTINUE per FDA guidance.
    """

    """
    ARIA-H grade (0–4) per Sperling (2011).

    New superficial siderosis triggers Grade 4 regardless of MH count.
    """
    if siderosis:
        return 4
    for grade, (lo, hi) in _ARIA_H_MH_GRADE.items():
        if lo <= n_mh <= hi:
            return grade
    return 4


# ============================================================================
# Longitudinal change calculation
# ============================================================================

def compute_aria_change(
    result_bl: dict,
    result_fu: dict,
) -> dict:
    """
    Compute longitudinal ARIA change between two time points.

    Parameters
    ----------
    result_bl : dict   Output of ARIAAnalysis.run() at baseline.
    result_fu : dict   Output of ARIAAnalysis.run() at follow-up.

    Returns
    -------
    dict with keys:
        'aria_e_volume_change_mm3'  : float  (positive = new/growing lesion)
        'aria_e_grade_change'       : str    e.g. 'None → Mild'
        'aria_h_count_change'       : int
        'aria_h_grade_change'       : str    e.g. '1 → 2'
        'new_aria_e'                : bool
        'new_aria_h'                : bool
        'action_required'           : str    clinical action recommendation
    """
    e_bl = result_bl.get("aria_e", {})
    e_fu = result_fu.get("aria_e", {})
    h_bl = result_bl.get("aria_h", {})
    h_fu = result_fu.get("aria_h", {})

    vol_change  = (e_fu.get("total_volume_mm3", 0.0)
                   - e_bl.get("total_volume_mm3", 0.0))
    count_change = (h_fu.get("n_microhemorrhages", 0)
                    - h_bl.get("n_microhemorrhages", 0))

    grade_e_bl = e_bl.get("grade", "None")
    grade_e_fu = e_fu.get("grade", "None")
    grade_h_bl = h_bl.get("grade", 0)
    grade_h_fu = h_fu.get("grade", 0)

    new_aria_e = (grade_e_bl == "None" and grade_e_fu != "None")
    new_aria_h = (grade_h_bl == 0 and grade_h_fu > 0)

    # Clinical action logic (per FDA label / lecanemab prescribing information)
    action = _determine_action(grade_e_fu, grade_h_fu, new_aria_e, new_aria_h)

    return {
        "aria_e_volume_change_mm3": round(vol_change, 1),
        "aria_e_grade_bl":          grade_e_bl,
        "aria_e_grade_fu":          grade_e_fu,
        "aria_e_grade_change":      f"{grade_e_bl} → {grade_e_fu}",
        "aria_h_count_change":      count_change,
        "aria_h_grade_bl":          grade_h_bl,
        "aria_h_grade_fu":          grade_h_fu,
        "aria_h_grade_change":      f"Grade {grade_h_bl} → Grade {grade_h_fu}",
        "new_aria_e":               new_aria_e,
        "new_aria_h":               new_aria_h,
        "action_required":          action,
    }


def _determine_action(
    grade_e: str, grade_h: int,

    new_aria_e: bool, new_aria_h: bool,
) -> str:
    """
    Map ARIA grade to a clinical action recommendation.

    Actions per FDA 2023 guidance for anti-amyloid immunotherapy:
      CONTINUE    — None / Mild-E / Grade 0–1 H
      CAUTION     — Mild-E with symptoms / Moderate-E
      WITHHOLD    — Grade 2 H / Moderate-E symptomatic
      DISCONTINUE — Severe-E / Grade 3–4 H / macrohemorrhage / siderosis

    The returned string is suitable for direct inclusion in the ARIA
    monitoring report JSON and clinical decision support systems.
    """
    """
    Recommend a clinical action based on ARIA grade.

    Based on lecanemab prescribing information (Eisai / Biogen 2023) and
    FDA guidance.  These are algorithm-generated recommendations only —
    all treatment decisions require physician review.
    """
    if grade_e == "Severe" or grade_h >= 3:
        return ("DISCONTINUE — Severe ARIA detected.  "
                "Withhold further dosing pending clinical evaluation.")
    if grade_e == "Moderate" or grade_h == 2:
        return ("WITHHOLD — Moderate ARIA detected.  "
                "Do not dose until resolution confirmed on follow-up MRI.  "
                "Consider permanent discontinuation if symptomatic.")
    if grade_e == "Mild" or grade_h == 1:
        return ("CAUTION — Mild ARIA detected.  "
                "May continue dosing with increased monitoring frequency.  "
                "Obtain follow-up MRI in 4–8 weeks.")
    return "CONTINUE — No significant ARIA detected on current scan."


# ============================================================================
# Main analysis class
# ============================================================================

@dataclass
class ARIAResult:
    """Container for ARIA analysis results at one time point."""
    subject_id:  str
    session_id:  str
    scan_date:   str
    aria_e:      dict = field(default_factory=dict)
    aria_h:      dict = field(default_factory=dict)
    change:      dict = field(default_factory=dict)
    output_files: dict = field(default_factory=dict)


class ARIAAnalysis:
    """
    ARIA (Amyloid-Related Imaging Abnormalities) analysis pipeline.

    Detects and grades ARIA-E (FLAIR hyperintensity) and ARIA-H
    (SWI/T2* hypointensity) at a single follow-up timepoint, optionally
    comparing against a baseline scan to isolate new changes.

    Parameters
    ----------
    flair_fu : str
        Path to follow-up 3-D FLAIR NIfTI.
    swi_fu : str or None
        Path to follow-up SWI or T2*GRE NIfTI.  ARIA-H analysis is skipped
        if not provided.
    t1w : str or None
        Path to T1w structural image.  Used as the registration target for
        aligning FLAIR and SWI into the same space.  If None, FLAIR space
        is used as reference.
    flair_bl : str or None
        Path to baseline FLAIR for longitudinal subtraction.
    swi_bl : str or None
        Path to baseline SWI for new MH identification.
    brain_mask : str or None
        Path to brain mask NIfTI.  Auto-generated from T1w if not provided
        (using a simple intensity threshold).
    outdir : str
        Output directory.
    subject_id : str
    session_id : str
    """

    def __init__(
        self,
        flair_fu:    str,
        swi_fu:      str | None      = None,
        t1w:         str | None      = None,
        flair_bl:    str | None      = None,
        swi_bl:      str | None      = None,
        brain_mask:  str | None      = None,
        outdir:      str             = "./aria/",
        subject_id:  str             = "sub",
        session_id:  str             = "FU",
        sigma_factor: float          = _FLAIR_SIGMA_FACTOR,
        dl_masks:    dict | None     = None,
    ):
        """
        Initialise the ARIAAnalysis pipeline for one subject/session.

        At minimum, flair_fu must be provided.  All other images are
        optional: omitting swi_fu disables ARIA-H; omitting flair_bl
        runs cross-sectional (single-timepoint) detection only.

        If enhance_aria_analysis() was called before run(), dl_masks will
        contain 'brain_mask', 'nawm_mask', and optionally 'wmh_mask' arrays
        from ANTsPyNet, which override the built-in Otsu/percentile fallbacks.
        """
        self.flair_fu    = flair_fu
        self.swi_fu      = swi_fu
        self.t1w         = t1w
        self.flair_bl    = flair_bl
        self.swi_bl      = swi_bl
        self.brain_mask  = brain_mask
        self.outdir      = outdir
        self.subject_id  = subject_id
        self.session_id  = session_id
        self.sigma_factor = sigma_factor
        # dl_masks: optional dict with 'brain_mask', 'nawm_mask', 'wmh_mask'
        # arrays injected by enhance_aria_analysis() in segmentation_ml.py
        self.dl_masks    = dl_masks or {}
        os.makedirs(outdir, exist_ok=True)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _make_brain_mask(self, arr: np.ndarray) -> np.ndarray:
        """
        Rough brain mask when none is provided: Otsu head mask eroded by 3.

        :func:`mri_suite.preprocessing.spatial.foreground_mask` with
        ``erosion=3``; not a skull strip.  Before 3.3 this thresholded at the
        10th percentile of nonzero voxels, which falls in the air noise.
        """
        from mri_suite.preprocessing.spatial import foreground_mask

        return foreground_mask(arr, erosion=3)["mask"]

    # ── Main run ──────────────────────────────────────────────────────────────

    def run(self) -> ARIAResult:
        """
        Execute the full ARIA analysis pipeline.

        Steps
        -----
        1. Load and register all images to a common reference space (T1w or FLAIR).
        2. Generate brain mask (from T1w or FLAIR threshold).
        3. Estimate NAWM mask from T1w (or FLAIR if T1w unavailable).
        4. Detect ARIA-E on FLAIR.
        5. Detect ARIA-H on SWI/T2* (if provided).
        6. Write output maps and report.

        Returns
        -------
        ARIAResult
        """
        logger.info(f"[ARIA] Processing {self.subject_id} — {self.session_id}")

        # ── Load images ───────────────────────────────────────────────────────
        flair_fu, sp_flair, or_flair = _load(self.flair_fu)
        ref_spacing = sp_flair
        ref_origin  = or_flair

        # Register everything to a common reference (T1w if available, else FLAIR)
        if self.t1w is not None:
            t1w_arr, sp_t1, or_t1 = _load(self.t1w)
            ref_spacing = sp_t1
            ref_origin  = or_t1
            # Register FLAIR → T1w
            logger.info("  [1/5] Registering FLAIR → T1w …")
            flair_fu = _register(self.flair_fu, self.t1w).numpy().astype(np.float32)
            if self.flair_bl:
                flair_bl = _register(self.flair_bl, self.t1w).numpy().astype(np.float32)
            else:
                flair_bl = None
        else:
            t1w_arr  = flair_fu.copy()
            flair_bl = None
            if self.flair_bl:
                flair_bl_img = _register(self.flair_bl, self.flair_fu)
                flair_bl     = flair_bl_img.numpy().astype(np.float32)

        # ── Brain mask ────────────────────────────────────────────────────────
        logger.info("  [2/5] Brain mask …")
        if "brain_mask" in self.dl_masks and self.dl_masks["brain_mask"] is not None:
            # DL brain mask injected by enhance_aria_analysis() — most accurate
            brain_mask = self.dl_masks["brain_mask"].astype(bool)
            logger.info("         Using DL brain mask (ANTsPyNet)")
        elif self.brain_mask is not None:
            brain_arr, _, _ = _load(self.brain_mask)
            brain_mask = brain_arr > 0
        else:
            brain_mask = self._make_brain_mask(t1w_arr)

        # ── NAWM mask ─────────────────────────────────────────────────────────
        logger.info("  [3/5] NAWM estimation …")
        if "nawm_mask" in self.dl_masks and self.dl_masks["nawm_mask"] is not None:
            # Deep Atropos WM label injected by enhance_aria_analysis()
            nawm_mask = self.dl_masks["nawm_mask"].astype(bool)
            # Restrict to brain mask and remove any WMH prior if supplied
            nawm_mask &= brain_mask
            if "wmh_mask" in self.dl_masks and self.dl_masks["wmh_mask"] is not None:
                nawm_mask &= ~self.dl_masks["wmh_mask"].astype(bool)
            logger.info("         Using DL NAWM mask (Deep Atropos WM label)")
        else:
            nawm_mask = _estimate_nawm_mask(t1w_arr, brain_mask)
        n_nawm = int(nawm_mask.sum())
        logger.info(f"         NAWM: {n_nawm:,} voxels")

        # ── ARIA-E detection ──────────────────────────────────────────────────
        logger.info("  [4/5] ARIA-E detection (FLAIR) …")
        aria_e = detect_aria_e(
            flair_fu     = flair_fu,
            flair_bl     = flair_bl,
            brain_mask   = brain_mask,
            nawm_mask    = nawm_mask,
            spacing_mm   = ref_spacing,
            sigma_factor = self.sigma_factor,
        )
        logger.info(f"         Grade: {aria_e['grade']}  "
              f"({aria_e['n_lesions']} lesion(s), "
              f"{aria_e['total_volume_mm3']:.1f} mm³)")

        # ── ARIA-H detection ──────────────────────────────────────────────────
        aria_h: dict = {}
        if self.swi_fu is not None:
            logger.info("  [5/5] ARIA-H detection (SWI/T2*) …")
            swi_fu_arr, _, _ = _load(self.swi_fu)
            if self.t1w:
                swi_fu_arr = _register(self.swi_fu, self.t1w).numpy().astype(np.float32)

            swi_bl_arr = None
            if self.swi_bl:
                swi_bl_arr = _register(self.swi_bl, self.t1w or self.flair_fu).numpy().astype(np.float32)

            aria_h = detect_aria_h(
                swi_fu      = swi_fu_arr,
                swi_bl      = swi_bl_arr,
                brain_mask  = brain_mask,
                nawm_mask   = nawm_mask,
                spacing_mm  = ref_spacing,
            )
            logger.info(f"         Grade: {aria_h['grade']}  "
                  f"({aria_h['n_microhemorrhages']} MH, "
                  f"siderosis={'Yes' if aria_h['siderosis_detected'] else 'No'})")
        else:
            logger.info("  [5/5] ARIA-H: no SWI/T2* provided — skipping")

        # ── Save output maps ──────────────────────────────────────────────────
        outfiles = self._save_maps(
            aria_e, aria_h, flair_fu, brain_mask,
            ref_spacing, ref_origin,
        )

        # ── Assemble result ───────────────────────────────────────────────────
        result = ARIAResult(
            subject_id   = self.subject_id,
            session_id   = self.session_id,
            scan_date    = datetime.now().strftime("%Y-%m-%d"),
            aria_e       = aria_e,
            aria_h       = aria_h,
            output_files = outfiles,
        )
        return result

    def _save_maps(
        self,
        aria_e:     dict,
        aria_h:     dict,
        flair_fu:   np.ndarray,
        brain_mask: np.ndarray,
        spacing:    tuple,
        origin:     tuple,
    ) -> dict:
        """Save all output NIfTIs with JSON sidecars."""
        outfiles = {}
        stem     = f"{self.subject_id}_{self.session_id}"

        def _w(arr, suffix, desc, units="binary"):
            """Save one output map and register its path in outfiles."""
            path = str(Path(self.outdir) / f"{stem}-{suffix}.nii.gz")
            _save(arr.astype(np.float32), spacing, origin, path,
                  {"SeriesDescription": desc, "Units": units,
                   "SubjectID": self.subject_id, "Session": self.session_id})
            outfiles[suffix] = path
            return path

        _w(flair_fu,                                "FLAIR_registered",  "FLAIR registered to T1w", "a.u.")
        _w(brain_mask.astype(np.float32),           "brain_mask",        "Brain mask")
        _w(aria_e.get("lesion_mask", np.zeros_like(brain_mask)).astype(np.float32),
           "ARIA-E_mask", "ARIA-E lesion mask")
        _w(aria_e.get("lesion_labels", np.zeros_like(brain_mask)).astype(np.float32),
           "ARIA-E_labels", "ARIA-E connected component labels", "integer")

        if aria_h:
            _w(aria_h.get("mh_mask", np.zeros_like(brain_mask)).astype(np.float32),
               "ARIA-H_MH_mask", "ARIA-H microhemorrhage mask")
            _w(aria_h.get("ss_mask", np.zeros_like(brain_mask)).astype(np.float32),
               "ARIA-H_SS_mask", "ARIA-H superficial siderosis mask")
            _w(aria_h.get("lesion_labels", np.zeros_like(brain_mask)).astype(np.float32),
               "ARIA-H_labels", "ARIA-H connected component labels", "integer")

        return outfiles

    # ── Report writing ────────────────────────────────────────────────────────

    def write_report(self, result: ARIAResult, baseline_result: ARIAResult | None = None) -> str:
        """
        Write a structured ARIA report in JSON format.

        If baseline_result is provided, longitudinal change metrics are
        computed and included, along with a clinical action recommendation.

        Parameters
        ----------
        result : ARIAResult           Current (follow-up) result.
        baseline_result : ARIAResult or None   Baseline for comparison.

        Returns
        -------
        str   Path to the written JSON report.
        """
        report: dict = {
            "report_metadata": {
                "generated_at":  datetime.now().isoformat(),
                "software":      "mri-suite ARIA Analysis Pipeline",
                "version":       "1.0.0",
                "subject_id":    result.subject_id,
                "session_id":    result.session_id,
                "scan_date":     result.scan_date,
            },
            "aria_e": {
                "grade":              result.aria_e.get("grade", "Not assessed"),
                "n_lesions":          result.aria_e.get("n_lesions", 0),
                "total_volume_mm3":   result.aria_e.get("total_volume_mm3", 0.0),
                "max_diameter_mm":    result.aria_e.get("max_diameter_mm", 0.0),
                "input_mode":         result.aria_e.get("input_mode", "N/A"),
                "detection_threshold":result.aria_e.get("threshold", None),
                "nawm_mean":          result.aria_e.get("nawm_mean", None),
                "nawm_std":           result.aria_e.get("nawm_std",  None),
                "lesion_details":     result.aria_e.get("lesion_stats", []),
            },
            "aria_h": {
                "grade":                     result.aria_h.get("grade", "Not assessed"),
                "n_microhemorrhages":        result.aria_h.get("n_microhemorrhages", 0),
                "n_new_microhemorrhages":    result.aria_h.get("n_new_microhemorrhages", 0),
                "total_mh_volume_mm3":       result.aria_h.get("total_mh_volume_mm3", 0.0),
                "siderosis_detected":        result.aria_h.get("siderosis_detected", False),
                "detection_threshold":       result.aria_h.get("threshold", None),
                "lesion_details":            result.aria_h.get("lesion_stats", []),
            },
        }

        if baseline_result is not None:
            change = compute_aria_change(
                {"aria_e": baseline_result.aria_e, "aria_h": baseline_result.aria_h},
                {"aria_e": result.aria_e,           "aria_h": result.aria_h},
            )
            report["longitudinal_change"] = change
            report["clinical_action"]     = change["action_required"]
        else:
            report["clinical_action"] = _determine_action(
                result.aria_e.get("grade", "None"),
                result.aria_h.get("grade", 0),
                False, False,
            )

        report["output_files"] = result.output_files

        report_path = str(Path(self.outdir) /
                         f"{result.subject_id}_{result.session_id}_ARIA_report.json")
        Path(report_path).write_text(json.dumps(report, indent=2, default=str))

        self._write_summary_csv(result, report, baseline_result)
        return report_path

    def _write_summary_csv(
        self,
        result: ARIAResult,
        report: dict,
        baseline_result: ARIAResult | None,
    ) -> str:
        """Write a one-row summary CSV suitable for aggregation across subjects."""
        row = {
            "subject_id":             result.subject_id,
            "session_id":             result.session_id,
            "scan_date":              result.scan_date,
            "aria_e_grade":           result.aria_e.get("grade", "Not assessed"),
            "aria_e_n_lesions":       result.aria_e.get("n_lesions", 0),
            "aria_e_volume_mm3":      result.aria_e.get("total_volume_mm3", 0.0),
            "aria_e_max_diam_mm":     result.aria_e.get("max_diameter_mm", 0.0),
            "aria_h_grade":           result.aria_h.get("grade", "Not assessed"),
            "aria_h_n_mh":            result.aria_h.get("n_microhemorrhages", 0),
            "aria_h_n_new_mh":        result.aria_h.get("n_new_microhemorrhages", 0),
            "aria_h_siderosis":       result.aria_h.get("siderosis_detected", False),
            "clinical_action":        report.get("clinical_action", ""),
        }
        if baseline_result is not None:
            change = report.get("longitudinal_change", {})
            row["aria_e_volume_change_mm3"] = change.get("aria_e_volume_change_mm3", None)
            row["aria_e_grade_change"]      = change.get("aria_e_grade_change", None)
            row["aria_h_count_change"]      = change.get("aria_h_count_change", None)

        csv_path = str(Path(self.outdir) /
                       f"{result.subject_id}_{result.session_id}_ARIA_summary.csv")
        with open(csv_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        return csv_path


# ============================================================================
# Multi-subject longitudinal study helper
# ============================================================================

def run_aria_study(
    subjects: list[dict],
    outdir:   str = "./aria_study/",
    sigma_factor: float = _FLAIR_SIGMA_FACTOR,
) -> list[dict]:
    """
    Run ARIA analysis for a cohort of subjects across multiple timepoints.

    Parameters
    ----------
    subjects : list of dict
        Each dict must contain:
            subject_id : str
            sessions : list of dict, each with:
                session_id  : str
                flair       : str   path to FLAIR NIfTI
                swi         : str   path to SWI NIfTI (optional)
                t1w         : str   path to T1w NIfTI (optional)
                brain_mask  : str   path to brain mask (optional)
    outdir : str
        Root output directory.
    sigma_factor : float
        Detection threshold sigma multiplier.

    Returns
    -------
    list of dicts   One per subject/session with all ARIA metrics.
    """
    all_results = []
    study_rows  = []

    for subject in subjects:
        sub_id   = subject["subject_id"]
        sessions = subject["sessions"]
        prev_result = None

        for sess in sorted(sessions, key=lambda s: s["session_id"]):
            sess_id   = sess["session_id"]
            sess_outdir = os.path.join(outdir, sub_id, sess_id)

            aria = ARIAAnalysis(
                flair_fu    = sess["flair"],
                swi_fu      = sess.get("swi"),
                t1w         = sess.get("t1w"),
                flair_bl    = (prev_result.output_files.get("FLAIR_registered")
                               if prev_result else None),
                brain_mask  = sess.get("brain_mask"),
                outdir      = sess_outdir,
                subject_id  = sub_id,
                session_id  = sess_id,
                sigma_factor = sigma_factor,
            )

            try:
                result      = aria.run()
                report_path = aria.write_report(result, prev_result)
                prev_result = result

                row = {
                    "subject_id":         sub_id,
                    "session_id":         sess_id,
                    "aria_e_grade":       result.aria_e.get("grade", "N/A"),
                    "aria_e_n_lesions":   result.aria_e.get("n_lesions", 0),
                    "aria_e_volume_mm3":  result.aria_e.get("total_volume_mm3", 0.0),
                    "aria_h_grade":       result.aria_h.get("grade", "N/A"),
                    "aria_h_n_mh":        result.aria_h.get("n_microhemorrhages", 0),
                    "aria_h_siderosis":   result.aria_h.get("siderosis_detected", False),
                    "report":             report_path,
                }
                study_rows.append(row)
                all_results.append({"subject": sub_id, "session": sess_id,
                                     "result": result})

            # A batch run continues past a failed subject (registration, I/O and model
            # errors all differ in type); the failure is logged and warned about.
            except Exception as e:  # noqa: BLE001
                logger.warning("ARIA analysis failed for %s %s; skipping.",
                               sub_id, sess_id, exc_info=True)
                warnings.warn(
                    f"ARIA analysis failed for {sub_id} {sess_id}: {e}",
                    RuntimeWarning, stacklevel=2,
                )

    # Write study-level CSV
    if study_rows:
        csv_path = os.path.join(outdir, "aria_study_summary.csv")
        os.makedirs(outdir, exist_ok=True)
        with open(csv_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(study_rows[0].keys()))
            writer.writeheader()
            writer.writerows(study_rows)
        logger.info(f"[ARIA] Study summary written: {csv_path}")

    return all_results
