"""
b1_mapping.py — B1+ Transmit Field Mapping
===========================================
Generates B1+ transmit field maps from raw MRI acquisitions. The maps
quantify flip-angle inhomogeneity across the imaging volume and are used by:
  - pydce/corrections.apply_b1_correction()  (VFA T1 accuracy)
  - corrections_mri.correct_bias_field()     (context for N4 pre-scaling)

All methods return a ratio map: actual_FA / nominal_FA (dimensionless).
Values near 1.0 indicate accurate flip angles; values > 1 = higher-than-
nominal FA (typically at field hotspots); < 1 = lower-than-nominal FA.

Methods:

- `double_angle`: Classic double-angle method (DAM) — simple and robust
- `afi`: Actual Flip angle Imaging (AFI) — fast 3-D
- `dream`: DREAM — fastest, single TR, SAR efficient

References
----------
Insko EK & Bolinger L (1993). Mapping of the radiofrequency field.
J Magn Reson A 103:82-85.

Yarnykh VL (2007). Actual flip-angle imaging in the pulsed steady state.
MRM 57(1):192-200.

Nehrke K & Börner P (2012). DREAM: a novel approach for robust, ultrafast,
multislice B1 mapping. MRM 68(5):1517-1526.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
from scipy import ndimage

from mri_suite.core.io import load_ants, save_nifti

logger = logging.getLogger(__name__)

__all__ = [
    "double_angle",
    "afi",
    "dream",
    "b1_stats",
    "apply_b1_to_fa",
]


# ============================================================================
# I/O helpers
# ============================================================================


def _load(path: str):
    """Load NIfTI; return (image, array_float32, spacing, origin, json_meta)."""
    im, arr, sp, or_ = load_ants(path)
    jp = Path(path).with_suffix("").with_suffix(".json")
    meta = json.loads(jp.read_text()) if jp.exists() else {}
    return im, arr, sp, or_, meta


def _save(arr, sp, or_, path, meta=None):
    """Write float32 NIfTI (spacing, origin and orientation) + JSON sidecar."""
    save_nifti(arr, path, spacing=sp, origin=or_, sidecar=meta or {})
    return str(path)


def _out(outdir, src, tag):
    p = Path(src)
    stem = p.name.split(".")[0]
    ext = "." + ".".join(p.name.split(".")[1:])
    return str(Path(outdir) / f"{stem}_{tag}{ext}")


def _mask_from_magnitude(arr: np.ndarray, pctile: float = 10.0) -> np.ndarray:
    """Simple magnitude brain mask for B1 map smoothing."""
    thresh = float(np.percentile(arr[arr > 0], pctile)) if arr.any() else 0.0
    return arr > thresh


def _finalise_b1(b1_ratio, brain, clip, smooth_mm, spacing):
    """Clip, mask and (optionally) smooth a B1 ratio map.

    Clipping happens before masking so the background stays exactly 0.
    Smoothing is normalised by the smoothed mask, i.e.
    ``G(b1·m) / G(m)``, so voxels near the mask edge are not pulled
    towards the zero background.
    """
    b1_ratio = np.where(brain, np.clip(b1_ratio, *clip), 0.0)
    if smooth_mm > 0:
        sigma = smooth_mm / (2.355 * np.asarray(spacing, dtype=float))
        m = brain.astype(float)
        num = ndimage.gaussian_filter(b1_ratio * m, sigma=sigma)
        den = ndimage.gaussian_filter(m, sigma=sigma)
        with np.errstate(divide="ignore", invalid="ignore"):
            b1_ratio = np.where(brain & (den > 0), num / den, 0.0)
    return b1_ratio


# ============================================================================
# 1. Double-Angle Method (DAM)
# ============================================================================


def double_angle(
    fa1_image: str,
    fa2_image: str,
    nominal_fa1: float,
    outdir: str = "./",
    smooth_mm: float = 5.0,
    mask: str | None = None,
    clip: tuple = (0.3, 1.7),
) -> dict:
    """
    Estimate the B1+ ratio map using the Double Angle Method (DAM).

    Acquires two spoiled GRE volumes at flip angles FA and 2·FA.  The
    relationship between the measured signal ratio and the true FA is:

        S(2α) / S(α)  =  2 · cos(α_true)
        α_true         =  arccos(S(2α) / (2 · S(α)))
        B1_ratio        =  α_true / α_nominal

    The DAM is insensitive to T1 (which cancels in the ratio), TR, and
    proton density — making it one of the most reliable B1 methods.

    Limitations: long acquisition time (requires TR >> T1 to minimise T1
    weighting); not suitable for breath-hold or fast 3-D acquisitions.
    AFI or DREAM are preferred for 3-D whole-brain mapping.

    Parameters
    ----------
    fa1_image   : str   Magnitude image at nominal_fa1 degrees.
    fa2_image   : str   Magnitude image at 2 · nominal_fa1 degrees.
    nominal_fa1 : float Nominal flip angle of the first acquisition (degrees).
    outdir      : str   Output directory.
    smooth_mm   : float FWHM Gaussian smoothing (mm). Suppresses noise.
    mask        : str or None  External brain mask NIfTI.
    clip        : tuple  (min, max) clip range for the B1 ratio.

    Returns
    -------
    dict with keys:
        'b1_ratio'     : np.ndarray  Actual/nominal FA ratio (dimensionless).
        'actual_fa_deg': np.ndarray  Voxelwise actual FA in degrees.
        'b1_path'      : str         Output NIfTI path.
    """
    os.makedirs(outdir, exist_ok=True)
    _, s1, sp, or_, meta = _load(fa1_image)
    _, s2, _, _, _ = _load(fa2_image)

    fa1_rad = np.deg2rad(nominal_fa1)

    # Avoid divide-by-zero in background
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(s1 > 0, s2 / (2.0 * s1), 0.0)
    # Clamp to valid arccos domain
    ratio = np.clip(ratio, -1.0, 1.0)
    alpha_true_rad = np.arccos(ratio)
    b1_ratio = alpha_true_rad / fa1_rad

    # Brain mask
    if mask is not None:
        _, mask_arr, _, _, _ = _load(mask)
        brain = mask_arr > 0
    else:
        brain = _mask_from_magnitude(s1)

    b1_ratio = _finalise_b1(b1_ratio, brain, clip, smooth_mm, sp)

    actual_fa = b1_ratio * nominal_fa1
    logger.info(
        f"[B1map/DAM] ratio range [{b1_ratio[brain].min():.2f}, "
        f"{b1_ratio[brain].max():.2f}]  mean={b1_ratio[brain].mean():.3f}"
    )

    out_path = _out(outdir, fa1_image, "B1ratio_DAM")
    _save(
        b1_ratio,
        sp,
        or_,
        out_path,
        {**meta, "B1Method": "double_angle", "NominalFlipAngle": nominal_fa1, "Units": "ratio"},
    )

    return {"b1_ratio": b1_ratio, "actual_fa_deg": actual_fa, "b1_path": out_path}


# ============================================================================
# 2. Actual Flip Angle Imaging (AFI)
# ============================================================================


def afi(
    afi_tr1: str,
    afi_tr2: str,
    nominal_fa: float,
    tr1_ms: float,
    tr2_ms: float,
    outdir: str = "./",
    smooth_mm: float = 5.0,
    mask: str | None = None,
    clip: tuple = (0.3, 1.7),
) -> dict:
    """
    Estimate the B1+ ratio map using Actual Flip Angle Imaging (AFI).

    AFI acquires two spoiled GRE volumes interleaved with different TRs
    (TR1 << TR2).  In steady state, the signal ratio is:

        r = S2/S1 = (1 - E1 + (1 - E2)·cos(α))
                  / (1 - E2 + (1 - E1)·cos(α)·E2)

    where E1 = exp(-TR1/T1), E2 = exp(-TR2/T1), and α is the true FA.
    Solving for cos(α):

        n = TR2/TR1
        cos(α) = (r·n - 1) / (n - r)
        B1_ratio = arccos(cos(α)) / nominal_fa

    For n >> 1 (TR2/TR1 >> 1) the map becomes T1-insensitive.
    Recommended: TR2/TR1 ≥ 5 (e.g. TR1=20 ms, TR2=120 ms).

    Parameters
    ----------
    afi_tr1   : str    Image acquired at TR1 (shorter TR).
    afi_tr2   : str    Image acquired at TR2 (longer TR).
    nominal_fa: float  Nominal flip angle (degrees).
    tr1_ms    : float  Short repetition time (ms).
    tr2_ms    : float  Long repetition time (ms).
    outdir    : str
    smooth_mm : float  FWHM Gaussian smoothing (mm).
    mask      : str or None
    clip      : tuple  (min, max) B1 ratio clip range.

    Returns
    -------
    dict with keys:
        'b1_ratio'     : np.ndarray
        'actual_fa_deg': np.ndarray
        'b1_path'      : str
    """
    os.makedirs(outdir, exist_ok=True)
    _, s1, sp, or_, meta = _load(afi_tr1)
    _, s2, _, _, _ = _load(afi_tr2)

    n = tr2_ms / tr1_ms

    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(s1 > 0, s2 / s1, 1.0)

    denom = n - r
    cos_alpha = np.where(
        np.abs(denom) > 1e-6,
        (r * n - 1.0) / denom,
        0.0,
    )
    cos_alpha = np.clip(cos_alpha, -1.0, 1.0)
    alpha_true = np.arccos(cos_alpha)
    b1_ratio = alpha_true / np.deg2rad(nominal_fa)

    if mask is not None:
        _, mask_arr, _, _, _ = _load(mask)
        brain = mask_arr > 0
    else:
        brain = _mask_from_magnitude(s1)

    b1_ratio = _finalise_b1(b1_ratio, brain, clip, smooth_mm, sp)

    actual_fa = b1_ratio * nominal_fa
    logger.info(
        f"[B1map/AFI] n={n:.1f}  ratio range "
        f"[{b1_ratio[brain].min():.2f}, {b1_ratio[brain].max():.2f}]"
    )

    out_path = _out(outdir, afi_tr1, "B1ratio_AFI")
    _save(
        b1_ratio,
        sp,
        or_,
        out_path,
        {
            **meta,
            "B1Method": "AFI",
            "TR1_ms": tr1_ms,
            "TR2_ms": tr2_ms,
            "NominalFlipAngle": nominal_fa,
            "Units": "ratio",
        },
    )

    return {"b1_ratio": b1_ratio, "actual_fa_deg": actual_fa, "b1_path": out_path}


# ============================================================================
# 3. DREAM (Driven Equilibrium with Arbitrary FA and T1 Sensitivity)
# ============================================================================


def dream(
    fid_image: str,
    ste_image: str,
    nominal_fa: float,
    outdir: str = "./",
    smooth_mm: float = 4.0,
    mask: str | None = None,
    clip: tuple = (0.3, 1.7),
) -> dict:
    """
    Estimate B1+ using the DREAM method (Nehrke & Börner 2012).

    DREAM uses a prepare–read sequence where the preparation pulse stores
    magnetisation components in the FID and STE (stimulated echo) pathways.
    The B1 ratio is estimated from the ratio:

        B1_ratio = arctan(√(2 · S_STE / S_FID)) / nominal_fa

    DREAM is the fastest B1 mapping method (one TR, single-shot), making it
    suitable for breath-hold body imaging and high-field applications (≥ 7T)
    where SAR constraints prevent AFI.

    Limitations: susceptible to k-space ghosting in EPI readouts; the STE
    signal is weaker at high B0 inhomogeneity.  Consider AFI when ΔB0 > 50 Hz.

    Parameters
    ----------
    fid_image   : str   FID component image.
    ste_image   : str   Stimulated echo (STE) component image.
    nominal_fa  : float Nominal flip angle of the preparation pulse (degrees).
    outdir      : str
    smooth_mm   : float FWHM Gaussian smoothing (mm).
    mask        : str or None
    clip        : tuple (min, max) B1 ratio clip range.

    Returns
    -------
    dict with keys:
        'b1_ratio'     : np.ndarray
        'actual_fa_deg': np.ndarray
        'b1_path'      : str
    """
    os.makedirs(outdir, exist_ok=True)
    _, fid, sp, or_, meta = _load(fid_image)
    _, ste, _, _, _ = _load(ste_image)

    # Nehrke & Börner 2012: STE ∝ ½·sin²α, FID ∝ cos²α  →  tan α = √(2·STE/FID)
    with np.errstate(divide="ignore", invalid="ignore"):
        tan_sq = np.where(fid > 0, 2.0 * np.clip(ste, 0.0, None) / fid, 0.0)

    alpha_true = np.arctan(np.sqrt(tan_sq))
    b1_ratio = alpha_true / np.deg2rad(nominal_fa)

    if mask is not None:
        _, mask_arr, _, _, _ = _load(mask)
        brain = mask_arr > 0
    else:
        brain = _mask_from_magnitude(fid)

    b1_ratio = _finalise_b1(b1_ratio, brain, clip, smooth_mm, sp)

    actual_fa = b1_ratio * nominal_fa
    logger.info(
        f"[B1map/DREAM] ratio range [{b1_ratio[brain].min():.2f}, {b1_ratio[brain].max():.2f}]"
    )

    out_path = _out(outdir, fid_image, "B1ratio_DREAM")
    _save(
        b1_ratio,
        sp,
        or_,
        out_path,
        {**meta, "B1Method": "DREAM", "NominalFlipAngle": nominal_fa, "Units": "ratio"},
    )

    return {"b1_ratio": b1_ratio, "actual_fa_deg": actual_fa, "b1_path": out_path}


# ============================================================================
# 4. B1 statistics and correction application
# ============================================================================


def b1_stats(
    b1_ratio: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict:
    """
    Compute B1 homogeneity statistics over a brain or ROI mask.

    Parameters
    ----------
    b1_ratio : np.ndarray   B1 ratio map (actual/nominal FA).
    mask     : np.ndarray or None   Boolean mask.

    Returns
    -------
    dict with keys:
        'mean_ratio'    : float  Mean B1 ratio (should be ~1.0 after shimming)
        'std_ratio'     : float  Std — homogeneity measure (< 0.10 is excellent)
        'cov_pct'       : float  CoV in percent
        'pct5_ratio'    : float  5th percentile
        'pct95_ratio'   : float  95th percentile
        'n_voxels'      : int

    Interpretation (3T brain)
    -------------------------
    std_ratio < 0.05   — excellent (first-order shimming, small FOV)
    std_ratio 0.05–0.10 — typical 3T brain with volume coil
    std_ratio > 0.10   — poor; VFA T1 and DCE quantification significantly affected
    """
    if mask is None:
        mask = b1_ratio > 0
    vals = b1_ratio[mask]
    mean = float(np.mean(vals))
    std = float(np.std(vals))
    return {
        "mean_ratio": mean,
        "std_ratio": std,
        "cov_pct": float(std / mean * 100.0) if mean > 0 else float("nan"),
        "pct5_ratio": float(np.percentile(vals, 5)),
        "pct95_ratio": float(np.percentile(vals, 95)),
        "n_voxels": int(mask.sum()),
    }


def apply_b1_to_fa(
    b1_ratio: np.ndarray,
    nominal_fa: float,
) -> np.ndarray:
    """
    Apply a B1 map to correct the nominal flip angle voxel-wise.

    Parameters
    ----------
    b1_ratio   : np.ndarray  B1 ratio map (actual/nominal FA).
    nominal_fa : float       Nominal flip angle (degrees).

    Returns
    -------
    actual_fa : np.ndarray   Corrected flip angle per voxel (degrees).

    Usage
    -----
    Typical workflow before VFA T1 fitting::

        b1 = afi("TR1.nii.gz", "TR2.nii.gz", nominal_fa=10.0, ...)
        actual_fa_map = apply_b1_to_fa(b1["b1_ratio"], nominal_fa=10.0)
        t1_result = calculate_t1(
            "VFA.nii.gz", "vfa",
            acq_params={"fa_deg": [actual_fa_map[..., i] for i in range(n_fa)],
                        "tr_ms": 4.2},
        )
    """
    return b1_ratio * nominal_fa
