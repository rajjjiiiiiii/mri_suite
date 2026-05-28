"""
MRI Phantom Quality Control — ACR & NIST/CaliberMRI
====================================================
Scanner QC measurements for the ACR cylindrical phantom (4 axial positions)
and the NIST/CaliberMRI system phantom (T1/T2 sphere arrays).

QC Metrics
----------
  Metric                  | Method                           | ACR Pass/Fail
  ------------------------|----------------------------------|----------------------------------
  SNR                     | Signal / noise std               | > 116 (1.5T), > 197 (3T)
  Geometric Accuracy      | FWHM of row/col signal profiles  | Diameter within 1 mm of 190 mm
  % Image Uniformity (PIU)| Max/min of 5 ROIs inside phantom | > 82 %
  % Ghosting              | Ghost ROI vs background ROI      | < 2.5 %
  Slice Thickness         | FWHM of ramp insert profile      | Within 0.5 mm of nominal
  NIST sphere accuracy    | Measured vs reference T1/T2      | < 5 % mean absolute error

ACR Pass/Fail Criteria
----------------------
  - SNR:               > 116 (1.5 T) or > 197 (3 T) — protocol/scanner dependent
  - PIU:               > 82 %
  - Ghosting:          < 2.5 %
  - Geometric accuracy: measured diameter within 1 mm of 190 mm nominal
  - Slice thickness:    measured thickness within 0.5 mm of nominal

Quick start
-----------
    import numpy as np
    from mri_suite.processing.phantom_qc import measure_snr, measure_image_uniformity, acr_phantom_report

    # Load your phantom image as a 2-D NumPy array (single slice)
    image = np.load("acr_slice1.npy")

    # Individual metrics
    signal_mask = image > 0.5 * image.max()
    snr_result  = measure_snr(image, signal_mask)
    piu_result  = measure_image_uniformity(image, voxel_size_mm=1.0)

    # Full ACR report (all metrics combined)
    report = acr_phantom_report(image, voxel_size_mm=1.0, outdir="./qc_out/")

References
----------
  - ACR MRI Phantom Quality Control Manual (2015), American College of Radiology.
  - Keenan KE, et al. (2016). Quantitative magnetic resonance imaging phantoms:
    A review and the need for a system phantom. Magn Reson Med, 76(1884–1892).
    https://doi.org/10.1002/mrm.26982
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label as nd_label

logger = logging.getLogger(__name__)

# ============================================================================
# Public API surface
# ============================================================================

__all__ = [
    # ACR functions
    "measure_snr",
    "measure_geometric_accuracy",
    "measure_image_uniformity",
    "measure_ghosting",
    "measure_slice_thickness",
    # NIST / CaliberMRI
    "compare_nist_spheres",
    # Composite report
    "acr_phantom_report",
    # Result dataclass
    "PhantomQCResult",
    # Reference tables
    "NIST_T1_REFERENCE_3T_MS",
    "NIST_T2_REFERENCE_3T_MS",
]


# ============================================================================
# NIST / CaliberMRI Reference Values at 3 T
# ============================================================================

NIST_T1_REFERENCE_3T_MS: dict[int, float] = {
    1: 1989, 2: 1454, 3: 984,  4: 706,  5: 496,  6: 351,  7: 247,
    8: 175,  9: 124, 10:  88, 11:  63, 12:  45, 13:  31, 14:  22,
}

NIST_T2_REFERENCE_3T_MS: dict[int, float] = {
    1: 581,  2: 403,  3: 278,  4: 191,  5: 133,  6:  97,  7:  69,
    8:  49,  9:  35, 10:  24, 11:  17, 12:  12, 13:   9, 14:   6,
}

# ACR thresholds
_ACR_SNR_THRESHOLD_15T: float  = 116.0
_ACR_SNR_THRESHOLD_3T: float   = 197.0
_ACR_PIU_THRESHOLD_PCT: float  = 82.0
_ACR_GHOST_THRESHOLD_PCT: float = 2.5
_ACR_GEOM_NOMINAL_MM: float    = 190.0
_ACR_GEOM_TOLERANCE_MM: float  = 1.0
_ACR_SLICE_TOLERANCE_MM: float = 0.5
_NIST_ERROR_THRESHOLD_PCT: float = 5.0


# ============================================================================
# I/O helpers (NIfTI via ANTsPy; pure-NumPy core does NOT require it)
# ============================================================================

def _load_image(path: str):
    """Load a NIfTI file via ANTsPy.

    Returns
    -------
    (ants.ANTsImage, np.ndarray, tuple[float,...], tuple[float,...])
        The ANTs image object, its numpy array, voxel spacing, and origin.
    """
    import ants  # lazy import — not required for core calculations
    im = ants.image_read(path)
    return im, im.numpy(), tuple(im.spacing[:3]), tuple(im.origin[:3])


# ============================================================================
# Internal helpers
# ============================================================================

def _largest_connected_component(binary_mask: np.ndarray) -> np.ndarray:
    """Return a boolean array retaining only the largest connected component."""
    labeled, n_components = nd_label(binary_mask)
    if n_components == 0:
        return binary_mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0  # ignore background label
    largest_label = int(counts.argmax())
    return labeled == largest_label


def _fwhm_profile(profile: np.ndarray) -> float:
    """
    Estimate the Full-Width at Half-Maximum (FWHM) of a 1-D signal profile.

    Parameters
    ----------
    profile : 1-D array
        Signal intensity along one row or column.

    Returns
    -------
    fwhm : float
        FWHM in samples (voxels).  Returns 0.0 if the profile is flat.
    """
    peak = float(profile.max())
    if peak == 0.0:
        return 0.0
    half_max = peak / 2.0
    above = profile >= half_max
    if not above.any():
        return 0.0
    indices = np.where(above)[0]
    return float(indices[-1] - indices[0] + 1)


def _auto_noise_roi(image: np.ndarray, patch: int = 20) -> np.ndarray:
    """Return a (patch × patch) corner patch from the bottom-left of *image*."""
    rows, cols = image.shape[:2]
    r0 = max(0, rows - patch)
    c0 = 0
    return image[r0: r0 + patch, c0: c0 + patch]


def _place_circular_roi(
    image: np.ndarray,
    centre_rc: tuple[int, int],
    radius_px: int,
) -> np.ndarray:
    """Extract pixel values inside a circular ROI centred at *centre_rc*."""
    r_c, c_c = centre_rc
    rows, cols = image.shape[:2]
    rr, cc = np.ogrid[:rows, :cols]
    mask = (rr - r_c) ** 2 + (cc - c_c) ** 2 <= radius_px ** 2
    return image[mask]


# ============================================================================
# ACR — SNR
# ============================================================================

def measure_snr(
    image: np.ndarray,
    signal_mask: np.ndarray,
    noise_roi_coords: tuple[int, int, int, int] | None = None,
    method: str = "single",
    image2: np.ndarray | None = None,
) -> dict:
    """
    Measure Signal-to-Noise Ratio using the ACR / NEMA method.

    Parameters
    ----------
    image : 2-D or 3-D np.ndarray
        Magnitude MRI image (single slice or volume).
    signal_mask : boolean np.ndarray, same shape as *image*
        Mask of the phantom interior (signal region).
    noise_roi_coords : (r0, c0, r1, c1) or None
        Explicit bounding-box for the noise ROI (row and column indices).
        If None, the bottom-left 20 × 20 corner is used automatically.
    method : {"single", "nema"}
        "single" — SNR = mean_signal / std_noise  (single acquisition)
        "nema"   — SNR_NEMA = 0.655 * mean_signal / std_difference
                   (requires *image2*; std of (im1 - im2) / sqrt(2))
    image2 : np.ndarray or None
        Second repeated acquisition; only used when method="nema".

    Returns
    -------
    dict with keys
        snr         : float — computed SNR value
        mean_signal : float — mean intensity inside signal_mask
        std_noise   : float — noise standard deviation
    """
    image = np.asarray(image, dtype=float)
    signal_mask = np.asarray(signal_mask, dtype=bool)

    mean_signal = float(image[signal_mask].mean()) if signal_mask.any() else 0.0

    if noise_roi_coords is not None:
        r0, c0, r1, c1 = noise_roi_coords
        noise_patch = image[r0:r1, c0:c1]
    else:
        noise_patch = _auto_noise_roi(image, patch=20)

    std_noise = float(noise_patch.std())

    if method == "nema":
        if image2 is None:
            raise ValueError("image2 must be provided when method='nema'.")
        image2 = np.asarray(image2, dtype=float)
        diff = (image - image2) / np.sqrt(2.0)
        std_diff = float(diff[signal_mask].std()) if signal_mask.any() else 0.0
        snr = float(0.655 * mean_signal / std_diff) if std_diff > 0.0 else 0.0
        std_noise = std_diff
    else:
        snr = float(mean_signal / std_noise) if std_noise > 0.0 else 0.0

    logger.debug(
        "[SNR] method=%s  mean_signal=%.2f  std_noise=%.4f  SNR=%.2f",
        method, mean_signal, std_noise, snr,
    )
    return {"snr": snr, "mean_signal": mean_signal, "std_noise": std_noise}


# ============================================================================
# ACR — Geometric Accuracy
# ============================================================================

def measure_geometric_accuracy(
    image: np.ndarray,
    expected_diameter_mm: float = 190.0,
    voxel_size_mm: float = 1.0,
) -> dict:
    """
    Measure phantom geometric accuracy from a 2-D axial slice.

    Method
    ------
    1. Threshold the image at 50 % of maximum to obtain a binary phantom mask.
    2. Keep only the largest connected component.
    3. For each row and each column, compute the FWHM of the signal profile.
    4. The measured diameter is the median of all non-zero FWHM estimates
       converted to mm using *voxel_size_mm*.
    5. Geometric accuracy ratio = measured_diameter_mm / expected_diameter_mm.
       ACR pass criterion: |measured – expected| ≤ 1 mm.

    Parameters
    ----------
    image : 2-D np.ndarray
        Single-slice magnitude MRI image.
    expected_diameter_mm : float
        Nominal phantom diameter in mm (ACR = 190 mm).
    voxel_size_mm : float
        In-plane voxel size in mm (isotropic assumed).

    Returns
    -------
    dict with keys
        measured_diameter_mm    : float
        expected_diameter_mm    : float
        geometric_accuracy_ratio: float
        passed                  : bool  (|diff| ≤ 1 mm)
    """
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError(f"image must be 2-D, got shape {image.shape}.")

    max_val = float(image.max())
    if max_val == 0.0:
        return {
            "measured_diameter_mm": 0.0,
            "expected_diameter_mm": expected_diameter_mm,
            "geometric_accuracy_ratio": 0.0,
            "passed": False,
        }

    binary = _largest_connected_component(image > 0.5 * max_val)

    # Collect FWHM from all rows and columns of the binary + signal image
    fwhm_estimates: list[float] = []
    rows, cols = image.shape

    for r in range(rows):
        row_profile = image[r, :] * binary[r, :]
        fw = _fwhm_profile(row_profile)
        if fw > 0:
            fwhm_estimates.append(fw)

    for c in range(cols):
        col_profile = image[:, c] * binary[:, c]
        fw = _fwhm_profile(col_profile)
        if fw > 0:
            fwhm_estimates.append(fw)

    if not fwhm_estimates:
        measured_mm = 0.0
    else:
        measured_mm = float(np.median(fwhm_estimates)) * voxel_size_mm

    ratio = measured_mm / expected_diameter_mm if expected_diameter_mm > 0 else 0.0
    passed = abs(measured_mm - expected_diameter_mm) <= _ACR_GEOM_TOLERANCE_MM

    logger.debug(
        "[GeomAccuracy] measured=%.2f mm  expected=%.2f mm  ratio=%.4f  passed=%s",
        measured_mm, expected_diameter_mm, ratio, passed,
    )
    return {
        "measured_diameter_mm": measured_mm,
        "expected_diameter_mm": expected_diameter_mm,
        "geometric_accuracy_ratio": ratio,
        "passed": passed,
    }


# ============================================================================
# ACR — Image Uniformity (PIU)
# ============================================================================

def measure_image_uniformity(
    image: np.ndarray,
    n_rois: int = 5,
    roi_radius_mm: float = 10.0,
    voxel_size_mm: float = 1.0,
) -> dict:
    """
    Measure Percent Image Uniformity (PIU) per the ACR method.

    Five circular ROIs are placed at the centre, North, South, East, and West
    of the phantom cross-section.  The PIU is computed from the ROIs with the
    highest and lowest mean signal:

        PIU = 100 * (1 - (max_roi - min_roi) / (max_roi + min_roi))

    ACR pass criterion: PIU > 82 %.

    Parameters
    ----------
    image : 2-D np.ndarray
        Single-slice magnitude MRI image.
    n_rois : int
        Number of ROIs to sample (default 5: centre + N/S/E/W).
        Currently the 5-ROI layout is always used; this parameter is reserved
        for future extension.
    roi_radius_mm : float
        Radius of each circular ROI in mm.
    voxel_size_mm : float
        In-plane voxel size in mm (isotropic assumed).

    Returns
    -------
    dict with keys
        piu_percent  : float
        max_roi_mean : float
        min_roi_mean : float
        passed       : bool  (PIU > 82 %)
    """
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError(f"image must be 2-D, got shape {image.shape}.")

    rows, cols = image.shape
    r_centre, c_centre = rows // 2, cols // 2

    # Binary phantom mask for offset calculation
    max_val = float(image.max())
    if max_val == 0.0:
        return {
            "piu_percent": 0.0,
            "max_roi_mean": 0.0,
            "min_roi_mean": 0.0,
            "passed": False,
        }

    binary = _largest_connected_component(image > 0.5 * max_val)

    # Find bounding box of phantom to derive approximate radius
    row_idx = np.where(binary.any(axis=1))[0]
    col_idx = np.where(binary.any(axis=0))[0]
    if len(row_idx) == 0 or len(col_idx) == 0:
        phantom_radius_px = min(rows, cols) // 4
    else:
        phantom_radius_px = min(
            (row_idx[-1] - row_idx[0]) // 2,
            (col_idx[-1] - col_idx[0]) // 2,
        )

    roi_radius_px = max(1, int(round(roi_radius_mm / voxel_size_mm)))
    # Offset ROIs to 50 % of the phantom radius so they stay inside
    offset_px = max(1, phantom_radius_px // 2)

    centres = [
        (r_centre, c_centre),                      # Centre
        (r_centre - offset_px, c_centre),           # North
        (r_centre + offset_px, c_centre),           # South
        (r_centre, c_centre + offset_px),           # East
        (r_centre, c_centre - offset_px),           # West
    ]

    roi_means: list[float] = []
    for rc in centres:
        pixels = _place_circular_roi(image, rc, roi_radius_px)
        if pixels.size > 0:
            roi_means.append(float(pixels.mean()))

    if len(roi_means) < 2:
        piu = 0.0
        max_mean = min_mean = 0.0
    else:
        max_mean = float(max(roi_means))
        min_mean = float(min(roi_means))
        denom = max_mean + min_mean
        piu = 100.0 * (1.0 - (max_mean - min_mean) / denom) if denom > 0.0 else 0.0

    passed = piu > _ACR_PIU_THRESHOLD_PCT

    logger.debug(
        "[PIU] max_roi=%.2f  min_roi=%.2f  PIU=%.2f%%  passed=%s",
        max_mean, min_mean, piu, passed,
    )
    return {
        "piu_percent": piu,
        "max_roi_mean": max_mean,
        "min_roi_mean": min_mean,
        "passed": passed,
    }


# ============================================================================
# ACR — Ghosting
# ============================================================================

def measure_ghosting(
    image: np.ndarray,
    signal_mask: np.ndarray,
    ghost_roi_offset_vox: int = 50,
) -> dict:
    """
    Measure percent ghosting in the phase-encode direction.

    Ghost ROIs are placed as horizontal bands superior (above) and inferior
    (below) to the phantom at a fixed offset.  Background ROIs are placed to
    the left and right of the phantom.

        % Ghost = (mean_ghost_roi - mean_bg_roi) / mean_signal * 100

    ACR pass criterion: % Ghost < 2.5 %.

    Parameters
    ----------
    image : 2-D np.ndarray
        Single-slice magnitude MRI image.
    signal_mask : boolean np.ndarray, same shape as *image*
        Phantom interior mask.
    ghost_roi_offset_vox : int
        Distance in voxels from the phantom edge to place ghost ROIs.

    Returns
    -------
    dict with keys
        ghost_percent : float
        passed        : bool  (ghost_percent < 2.5 %)
    """
    image = np.asarray(image, dtype=float)
    signal_mask = np.asarray(signal_mask, dtype=bool)
    rows, cols = image.shape

    mean_signal = float(image[signal_mask].mean()) if signal_mask.any() else 1.0

    # Bounding box of signal
    row_idx = np.where(signal_mask.any(axis=1))[0]
    col_idx = np.where(signal_mask.any(axis=0))[0]
    if len(row_idx) == 0 or len(col_idx) == 0:
        return {"ghost_percent": 0.0, "passed": True}

    r_top    = int(row_idx[0])
    r_bottom = int(row_idx[-1])
    c_left   = int(col_idx[0])
    c_right  = int(col_idx[-1])
    max(1, c_right - c_left)   # same column width as phantom

    # Ghost ROI — above phantom
    r_ghost_top_start = max(0, r_top - ghost_roi_offset_vox - 5)
    r_ghost_top_end   = max(0, r_top - ghost_roi_offset_vox)
    # Ghost ROI — below phantom
    r_ghost_bot_start = min(rows, r_bottom + ghost_roi_offset_vox)
    r_ghost_bot_end   = min(rows, r_bottom + ghost_roi_offset_vox + 5)

    ghost_pixels: list[float] = []
    if r_ghost_top_end > r_ghost_top_start:
        ghost_pixels.extend(
            image[r_ghost_top_start:r_ghost_top_end, c_left:c_right].ravel().tolist()
        )
    if r_ghost_bot_end > r_ghost_bot_start:
        ghost_pixels.extend(
            image[r_ghost_bot_start:r_ghost_bot_end, c_left:c_right].ravel().tolist()
        )

    # Background ROIs — left and right corners, away from phantom
    bg_col_width = max(1, min(10, c_left - 2))
    bg_pixels = image[rows // 4 : 3 * rows // 4, 0:bg_col_width].ravel().tolist()
    bg_pixels += image[rows // 4 : 3 * rows // 4,
                       max(0, cols - bg_col_width):cols].ravel().tolist()

    mean_ghost = float(np.mean(ghost_pixels)) if ghost_pixels else 0.0
    mean_bg    = float(np.mean(bg_pixels))    if bg_pixels    else 0.0

    ghost_pct = (
        float(abs(mean_ghost - mean_bg) / mean_signal * 100.0)
        if mean_signal > 0.0
        else 0.0
    )
    passed = ghost_pct < _ACR_GHOST_THRESHOLD_PCT

    logger.debug(
        "[Ghosting] mean_ghost=%.2f  mean_bg=%.2f  signal=%.2f  ghost%%=%.4f  passed=%s",
        mean_ghost, mean_bg, mean_signal, ghost_pct, passed,
    )
    return {"ghost_percent": ghost_pct, "passed": passed}


# ============================================================================
# ACR — Slice Thickness Accuracy
# ============================================================================

def measure_slice_thickness(
    image: np.ndarray,
    nominal_thickness_mm: float = 5.0,
    voxel_size_mm: float = 1.0,
) -> dict:
    """
    Estimate slice thickness from the FWHM of a ramp-insert signal profile.

    The central column profile is used as a proxy for the ramp signal; in
    practice this function should be called with the slice containing the
    ACR slice-thickness insert.

    Parameters
    ----------
    image : 2-D np.ndarray
        Single-slice magnitude MRI image containing the ramp insert.
    nominal_thickness_mm : float
        Nominal slice thickness in mm.
    voxel_size_mm : float
        Through-plane voxel size in mm.

    Returns
    -------
    dict with keys
        measured_thickness_mm : float
        nominal_thickness_mm  : float
        passed                : bool  (|diff| ≤ 0.5 mm)
    """
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError(f"image must be 2-D, got shape {image.shape}.")

    # Use the central column profile as the ramp profile
    centre_col = image.shape[1] // 2
    profile = image[:, centre_col].astype(float)

    fwhm_px = _fwhm_profile(profile)
    measured_mm = fwhm_px * voxel_size_mm
    passed = abs(measured_mm - nominal_thickness_mm) <= _ACR_SLICE_TOLERANCE_MM

    logger.debug(
        "[SliceThickness] measured=%.2f mm  nominal=%.2f mm  passed=%s",
        measured_mm, nominal_thickness_mm, passed,
    )
    return {
        "measured_thickness_mm": measured_mm,
        "nominal_thickness_mm": nominal_thickness_mm,
        "passed": passed,
    }


# ============================================================================
# NIST / CaliberMRI — sphere comparison
# ============================================================================

def compare_nist_spheres(
    measured_t1_ms: dict[int, float],
    sphere_masks: dict[int, np.ndarray] | None = None,
    field_T: float = 3.0,
    modality: str = "T1",
) -> dict:
    """
    Compare per-sphere measured T1 or T2 values against NIST reference values.

    The reference values are look-up tables at 3 T; only 3 T is supported by
    the built-in tables.  For other field strengths pass a custom
    *reference_values* (not yet exposed but can be added).

    Parameters
    ----------
    measured_t1_ms : dict[sphere_id -> measured_value_ms]
        Mapping of sphere number (1–14) to measured T1 (or T2) in ms.
        If *sphere_masks* is provided, this dict is ignored and sphere means
        are computed from the image map passed via *sphere_masks*.
    sphere_masks : dict[sphere_id -> boolean np.ndarray] or None
        Optional masks for each sphere; if provided along with *measured_t1_ms*
        being an image (not a dict), means are extracted first.
        When *measured_t1_ms* is already a dict of scalars, *sphere_masks*
        is only used for logging.
    field_T : float
        Field strength in Tesla.  Only 3 T is fully supported internally.
    modality : {"T1", "T2"}
        Whether to compare against T1 or T2 reference values.

    Returns
    -------
    dict with keys
        pct_error_per_sphere : dict[int, float]  — per-sphere % error
        mean_abs_error       : float             — mean absolute % error
        passed               : bool              — mean_abs_error < 5 %
    """
    modality = modality.upper()
    if modality == "T1":
        reference_values = NIST_T1_REFERENCE_3T_MS
    elif modality == "T2":
        reference_values = NIST_T2_REFERENCE_3T_MS
    else:
        raise ValueError(f"modality must be 'T1' or 'T2', got '{modality}'.")

    if field_T != 3.0:
        logger.warning(
            "[NIST] Built-in reference values are for 3 T only; "
            "field_T=%.1f T was requested.", field_T
        )

    pct_error: dict[int, float] = {}
    for sphere_id, measured in measured_t1_ms.items():
        ref = reference_values.get(sphere_id)
        if ref is None:
            logger.warning("[NIST] No reference for sphere %d; skipping.", sphere_id)
            continue
        if ref == 0.0:
            pct_error[sphere_id] = float("nan")
        else:
            pct_error[sphere_id] = float((measured - ref) / ref * 100.0)

    finite_errors = [v for v in pct_error.values() if np.isfinite(v)]
    mean_abs_err = float(np.mean(np.abs(finite_errors))) if finite_errors else float("nan")
    passed = mean_abs_err < _NIST_ERROR_THRESHOLD_PCT if np.isfinite(mean_abs_err) else False

    logger.debug(
        "[NIST] modality=%s  n_spheres=%d  mean_abs_err=%.2f%%  passed=%s",
        modality, len(pct_error), mean_abs_err, passed,
    )
    return {
        "pct_error_per_sphere": pct_error,
        "mean_abs_error": mean_abs_err,
        "passed": passed,
    }


# ============================================================================
# Composite ACR Report
# ============================================================================

def acr_phantom_report(
    image: np.ndarray,
    voxel_size_mm: float = 1.0,
    outdir: str = "./",
) -> dict:
    """
    Run all ACR QC metrics on a single phantom image and return a combined report.

    Parameters
    ----------
    image : 2-D np.ndarray
        Single-slice magnitude MRI phantom image.
    voxel_size_mm : float
        In-plane voxel size in mm.
    outdir : str
        Directory for optional text-log output (created if absent).

    Returns
    -------
    dict with all ACR QC metric sub-dicts:
        snr, geometric_accuracy, image_uniformity, ghosting, slice_thickness
    """
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError(f"image must be 2-D, got shape {image.shape}.")

    if outdir:
        os.makedirs(outdir, exist_ok=True)

    logger.info("[ACR Report] Starting full ACR QC on image shape=%s", image.shape)

    max_val = float(image.max())
    signal_mask = image > 0.5 * max_val if max_val > 0 else np.zeros(image.shape, bool)
    signal_mask = _largest_connected_component(signal_mask)

    snr_result  = measure_snr(image, signal_mask)
    geom_result = measure_geometric_accuracy(
        image, expected_diameter_mm=_ACR_GEOM_NOMINAL_MM, voxel_size_mm=voxel_size_mm
    )
    piu_result   = measure_image_uniformity(image, voxel_size_mm=voxel_size_mm)
    ghost_result = measure_ghosting(image, signal_mask)
    thick_result = measure_slice_thickness(image, voxel_size_mm=voxel_size_mm)

    overall_passed = all([
        geom_result["passed"],
        piu_result["passed"],
        ghost_result["passed"],
    ])

    report = {
        "snr":                snr_result,
        "geometric_accuracy": geom_result,
        "image_uniformity":   piu_result,
        "ghosting":           ghost_result,
        "slice_thickness":    thick_result,
        "overall_passed":     overall_passed,
    }

    logger.info(
        "[ACR Report] SNR=%.1f  PIU=%.1f%%  Ghost=%.3f%%  "
        "Geom_ratio=%.4f  Overall passed=%s",
        snr_result["snr"],
        piu_result["piu_percent"],
        ghost_result["ghost_percent"],
        geom_result["geometric_accuracy_ratio"],
        overall_passed,
    )
    return report


# ============================================================================
# PhantomQCResult dataclass
# ============================================================================

@dataclass
class PhantomQCResult:
    """
    Flat summary of ACR phantom QC results.

    Attributes
    ----------
    snr : float
        Signal-to-noise ratio (ACR method).
    piu_percent : float
        Percent Image Uniformity (%).
    geometric_accuracy_ratio : float
        Ratio of measured to expected phantom diameter.
    ghost_percent : float
        Ghosting as a percentage of mean phantom signal.
    overall_passed : bool
        True if all pass/fail criteria are met (PIU > 82 %, Ghost < 2.5 %,
        Geometric accuracy within 1 mm).
    """
    snr: float = 0.0
    piu_percent: float = 0.0
    geometric_accuracy_ratio: float = 0.0
    ghost_percent: float = 0.0
    overall_passed: bool = False

    @classmethod
    def from_report(cls, report: dict) -> PhantomQCResult:
        """Build a PhantomQCResult from the dict returned by acr_phantom_report."""
        return cls(
            snr=report["snr"]["snr"],
            piu_percent=report["image_uniformity"]["piu_percent"],
            geometric_accuracy_ratio=report["geometric_accuracy"]["geometric_accuracy_ratio"],
            ghost_percent=report["ghosting"]["ghost_percent"],
            overall_passed=report["overall_passed"],
        )
