"""
MRI Phantom Quality Control — ACR & NIST/CaliberMRI
====================================================
Scanner QC measurements for the ACR cylindrical phantom (4 axial positions)
and the NIST/CaliberMRI system phantom (T1/T2 sphere arrays).

QC Metrics
----------
  Metric                  | Method                           | ACR Pass/Fail
  ------------------------|----------------------------------|----------------------------------
  SNR                     | NEMA MS 1 single-image / 2-image | > 116 (1.5T), > 197 (3T)
  Geometric Accuracy      | Diameters through the centroid   | Diameter within 1 mm of 190 mm
                          | (horizontal, vertical, diagonals)|
  % Image Uniformity (PIU)| Max/min of 5 ROIs inside phantom | > 82 %
  % Ghosting              | ACR T/B/L/R background ROIs      | < 2.5 %
  Slice Thickness         | FWHM of the two slice-1 ramps    | Within 0.5 mm of nominal
                          | (ramp ROIs supplied by caller)   |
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
  - ACR Large Phantom Test Guidance for the ACR MRI Accreditation Program (2018).
  - NEMA MS 1-2008 (R2014, R2020): Determination of Signal-to-Noise Ratio (SNR)
    in Diagnostic Magnetic Resonance Imaging.
  - Keenan KE, et al. (2016). Quantitative magnetic resonance imaging phantoms:
    A review and the need for a system phantom. Magn Reson Med, 76(1884–1892).
    https://doi.org/10.1002/mrm.26982
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_fill_holes,
    center_of_mass,
    map_coordinates,
)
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

#: SD of Rayleigh-distributed magnitude noise relative to the Gaussian SD of
#: each complex channel: sqrt(2 - pi/2) = 0.655 (NEMA MS 1-2008).
_RAYLEIGH_SD_FACTOR: float = float(np.sqrt(2.0 - np.pi / 2.0))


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
    Measure Signal-to-Noise Ratio using the NEMA MS 1 methods.

    Two methods are provided (NEMA MS 1-2008, "Determination of
    Signal-to-Noise Ratio (SNR) in Diagnostic Magnetic Resonance Imaging"):

    * ``method="single"`` — single-image method (NEMA method 4).  Noise is the
      standard deviation of a signal-free *magnitude* background ROI.  The
      magnitude of complex Gaussian noise is Rayleigh distributed, whose SD
      is ``sqrt(2 - pi/2) * sigma = 0.655 * sigma`` (sigma = per-channel
      Gaussian SD), so::

          sigma = SD_background / 0.655
          SNR   = mean_signal / sigma = 0.655 * mean_signal / SD_background

    * ``method="nema"`` — two-image difference method (NEMA method 1).  Two
      identical acquisitions are subtracted inside the signal ROI; the
      difference of two independent noise realisations has SD ``sqrt(2) *
      sigma`` (no Rayleigh correction, the signal region is high-SNR)::

          sigma = SD(image1 - image2) / sqrt(2)
          SNR   = sqrt(2) * mean_signal / SD(image1 - image2)

    Both methods therefore estimate the same quantity, ``mean_signal / sigma``.

    Parameters
    ----------
    image : 2-D or 3-D np.ndarray
        Magnitude MRI image (single slice or volume).
    signal_mask : boolean np.ndarray, same shape as *image*
        Mask of the phantom interior (signal region).
    noise_roi_coords : (r0, c0, r1, c1) or None
        Explicit bounding-box for the background noise ROI (row and column
        indices; only used by ``method="single"``).  It must be free of signal
        and ghosting.  If None, the bottom-left 20 × 20 corner is used.
    method : {"single", "nema"}
        See above.
    image2 : np.ndarray or None
        Second repeated acquisition; required when ``method="nema"``.

    Returns
    -------
    dict with keys
        snr         : float — ``mean_signal / std_noise``
        mean_signal : float — mean intensity of *image* inside signal_mask
        std_noise   : float — estimated Gaussian noise SD (sigma) per image,
                      i.e. SD_background / 0.655 (single) or
                      SD(difference) / sqrt(2) (nema)
        std_background : float — raw magnitude SD of the background ROI
                      (``method="single"`` only)
        std_difference : float — SD of image - image2 in the signal ROI
                      (``method="nema"`` only)
        method      : str

    References
    ----------
    NEMA Standards Publication MS 1-2008 (R2014, R2020), sections 2.2 and 2.4.
    Henkelman RM. Measurement of signal intensities in the presence of noise
    in MR images. Med Phys 1985;12:232-233.
    """
    image = np.asarray(image, dtype=float)
    signal_mask = np.asarray(signal_mask, dtype=bool)

    mean_signal = float(image[signal_mask].mean()) if signal_mask.any() else 0.0

    if method == "nema":
        if image2 is None:
            raise ValueError("image2 must be provided when method='nema'.")
        image2 = np.asarray(image2, dtype=float)
        diff = image - image2
        std_diff = float(diff[signal_mask].std(ddof=1)) if signal_mask.sum() > 1 else 0.0
        std_noise = std_diff / np.sqrt(2.0)
        snr = float(np.sqrt(2.0) * mean_signal / std_diff) if std_diff > 0.0 else 0.0
        extra = {"std_difference": std_diff}
    elif method == "single":
        if noise_roi_coords is not None:
            r0, c0, r1, c1 = noise_roi_coords
            noise_patch = image[r0:r1, c0:c1]
        else:
            noise_patch = _auto_noise_roi(image, patch=20)
        std_bg = float(noise_patch.std(ddof=1)) if noise_patch.size > 1 else 0.0
        std_noise = std_bg / _RAYLEIGH_SD_FACTOR
        snr = float(_RAYLEIGH_SD_FACTOR * mean_signal / std_bg) if std_bg > 0.0 else 0.0
        extra = {"std_background": std_bg}
    else:
        raise ValueError(f"method must be 'single' or 'nema', got '{method}'.")

    logger.debug(
        "[SNR] method=%s  mean_signal=%.2f  std_noise=%.4f  SNR=%.2f",
        method, mean_signal, std_noise, snr,
    )
    return {
        "snr": snr,
        "mean_signal": mean_signal,
        "std_noise": float(std_noise),
        **extra,
        "method": method,
    }


# ============================================================================
# ACR — Geometric Accuracy
# ============================================================================

#: Measurement directions for in-plane diameters: name -> (d_row, d_col) unit
#: vector in physical (mm) space.  ACR measures the axial diameter on slice 5
#: top-to-bottom, left-to-right and along both diagonals.
_GEOM_DIRECTIONS: dict[str, tuple[float, float]] = {
    "horizontal":   (0.0, 1.0),
    "vertical":     (1.0, 0.0),
    "diagonal_45":  (-np.sqrt(0.5), np.sqrt(0.5)),   # lower-left -> upper-right
    "diagonal_135": (np.sqrt(0.5), np.sqrt(0.5)),    # upper-left -> lower-right
}


def _spacing_rc(voxel_size_mm) -> tuple[float, float]:
    """Return (row, col) in-plane spacing from a scalar or 2-sequence."""
    vs = np.atleast_1d(np.asarray(voxel_size_mm, dtype=float))
    if vs.size == 1:
        return float(vs[0]), float(vs[0])
    if vs.size == 2:
        return float(vs[0]), float(vs[1])
    raise ValueError(f"voxel_size_mm must be a scalar or (row, col) pair, got {voxel_size_mm}.")


def _threshold_extent(t: np.ndarray, profile: np.ndarray, threshold: float) -> float:
    """
    Length between the outermost threshold crossings of a sampled profile.

    Crossings are located with linear interpolation between samples, giving
    sub-sample precision.  Returns 0.0 if no sample reaches *threshold*.
    """
    above = np.flatnonzero(profile >= threshold)
    if above.size == 0:
        return 0.0
    i0, i1 = int(above[0]), int(above[-1])

    def _cross(ia: int, ib: int) -> float:
        pa, pb = float(profile[ia]), float(profile[ib])
        if pb == pa:
            return float(t[ib])
        return float(t[ia] + (threshold - pa) / (pb - pa) * (t[ib] - t[ia]))

    start = _cross(i0 - 1, i0) if i0 > 0 else float(t[i0])
    end = _cross(i1 + 1, i1) if i1 < profile.size - 1 else float(t[i1])
    return end - start


def measure_geometric_accuracy(
    image: np.ndarray,
    expected_diameter_mm: float = 190.0,
    voxel_size_mm: float | tuple[float, float] = 1.0,
    tolerance_mm: float = _ACR_GEOM_TOLERANCE_MM,
) -> dict:
    """
    Measure phantom diameters through the centroid of a 2-D axial slice.

    Method (ACR Large Phantom Test Guidance, geometric accuracy test)
    -----------------------------------------------------------------
    1. Segment the phantom: threshold at 50 % of the maximum, take the
       largest connected component and its mean signal, then re-threshold at
       half that mean signal (the ACR "level = half the mean phantom signal"
       display setting) and fill holes (inserts, grids).
    2. Find the centroid of the phantom mask.
    3. Along straight lines through the centroid — horizontal, vertical and
       the two diagonals, as in the ACR slice-5 measurements — sample the
       image with linear interpolation and locate the outermost crossings of
       the threshold with sub-voxel precision.  The distance between them (in
       mm, honouring the voxel size per axis) is the diameter along that line.
    4. ``measured_diameter_mm`` is the mean of the four diameters;
       ``passed`` requires *every* diameter to be within *tolerance_mm* of
       *expected_diameter_mm*.

    Parameters
    ----------
    image : 2-D np.ndarray
        Single-slice magnitude MRI image.
    expected_diameter_mm : float
        Nominal phantom diameter in mm (ACR = 190 mm).
    voxel_size_mm : float or (row_mm, col_mm)
        In-plane voxel size in mm.
    tolerance_mm : float
        Allowed absolute deviation per direction (default 1 mm; note that the
        ACR guidance quotes ±2 mm).

    Returns
    -------
    dict with keys
        measured_diameter_mm    : float — mean of the per-direction diameters
        expected_diameter_mm    : float
        geometric_accuracy_ratio: float — measured / expected
        passed                  : bool  — all |diameter − expected| ≤ tolerance
        diameters_mm            : dict[str, float] — "horizontal", "vertical",
                                  "diagonal_45", "diagonal_135"
        max_abs_error_mm        : float — largest |diameter − expected|
        centroid_rc             : (float, float) — phantom centroid (voxels)

    References
    ----------
    American College of Radiology. Large Phantom Test Guidance for the ACR
    MRI Accreditation Program (2018), "Geometric Accuracy".
    """
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError(f"image must be 2-D, got shape {image.shape}.")
    sr, sc = _spacing_rc(voxel_size_mm)

    def _empty() -> dict:
        return {
            "measured_diameter_mm": 0.0,
            "expected_diameter_mm": expected_diameter_mm,
            "geometric_accuracy_ratio": 0.0,
            "passed": False,
            "diameters_mm": {name: 0.0 for name in _GEOM_DIRECTIONS},
            "max_abs_error_mm": float(expected_diameter_mm),
            "centroid_rc": (float("nan"), float("nan")),
        }

    max_val = float(image.max())
    if max_val <= 0.0:
        return _empty()

    rough = _largest_connected_component(image > 0.5 * max_val)
    threshold = 0.5 * float(image[rough].mean())
    mask = binary_fill_holes(_largest_connected_component(image > threshold))
    if not mask.any():
        return _empty()

    r0, c0 = (float(v) for v in center_of_mass(mask))
    # Suppress disconnected bright structures outside the phantom.
    support = binary_dilation(mask, iterations=2)
    masked = np.where(support, image, 0.0)

    rows, cols = image.shape
    half_len = float(np.hypot(rows * sr, cols * sc))
    step = 0.1 * min(sr, sc)
    t = np.arange(-half_len, half_len + step, step)

    diameters: dict[str, float] = {}
    for name, (dr, dc) in _GEOM_DIRECTIONS.items():
        rr = r0 + t * dr / sr
        cc = c0 + t * dc / sc
        profile = map_coordinates(masked, [rr, cc], order=1, mode="constant", cval=0.0)
        diameters[name] = _threshold_extent(t, profile, threshold)

    values = np.array(list(diameters.values()))
    measured_mm = float(values.mean())
    errors = np.abs(values - expected_diameter_mm)
    ratio = measured_mm / expected_diameter_mm if expected_diameter_mm > 0 else 0.0
    passed = bool(np.all(errors <= tolerance_mm))

    logger.debug(
        "[GeomAccuracy] diameters=%s  mean=%.2f mm  expected=%.2f mm  passed=%s",
        {k: round(v, 2) for k, v in diameters.items()}, measured_mm,
        expected_diameter_mm, passed,
    )
    return {
        "measured_diameter_mm": measured_mm,
        "expected_diameter_mm": expected_diameter_mm,
        "geometric_accuracy_ratio": ratio,
        "passed": passed,
        "diameters_mm": diameters,
        "max_abs_error_mm": float(errors.max()),
        "centroid_rc": (r0, c0),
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

def _ghost_roi_bounds(
    side: str,
    edge_lo: int,
    edge_hi: int,
    n_across: int,
    centre_along: float,
    n_along: int,
    thickness: int,
    length: int,
    offset: int | None,
    margin: int,
) -> tuple[int, int, int, int]:
    """
    Bounds (lo, hi, a0, a1) of one rectangular ghost ROI.

    ``lo:hi`` runs across the gap (away from the phantom), ``a0:a1`` along the
    phantom edge.  *edge_lo*/*edge_hi* are the first/last phantom indices on the
    axis perpendicular to this edge; *n_across* is the image size on that axis.
    Raises ValueError if no voxel of the ROI fits inside the image.
    """
    if side == "before":                         # top / left: indices < edge_lo
        gap = edge_lo
        if offset is None:
            hi_lim, lo_lim = edge_lo - margin, 1
            avail = hi_lim - lo_lim
            th = min(thickness, avail)
            mid = 0.5 * (lo_lim + hi_lim)
            lo, hi = int(round(mid - th / 2.0)), int(round(mid - th / 2.0)) + th
        else:
            hi = edge_lo - offset
            lo = hi - thickness
            lo, hi = max(0, lo), min(hi, edge_lo)
    else:                                        # bottom / right: indices > edge_hi
        gap = n_across - 1 - edge_hi
        if offset is None:
            lo_lim, hi_lim = edge_hi + 1 + margin, n_across - 1
            avail = hi_lim - lo_lim
            th = min(thickness, avail)
            mid = 0.5 * (lo_lim + hi_lim)
            lo, hi = int(round(mid - th / 2.0)), int(round(mid - th / 2.0)) + th
        else:
            lo = edge_hi + 1 + offset
            hi = lo + thickness
            lo, hi = max(lo, edge_hi + 1), min(hi, n_across)
    if hi - lo < 1:
        where = f"ghost_roi_offset_vox={offset}" if offset is not None else "automatic placement"
        raise ValueError(
            f"Ghost ROI ({side} the phantom) does not fit inside the image with {where}: "
            f"only {gap} background voxel(s) between the phantom and the image edge. "
            "Acquire with a larger field of view or pass a smaller ghost_roi_offset_vox."
        )
    a0 = max(0, int(round(centre_along - length / 2.0)))
    a1 = min(n_along, a0 + length)
    return lo, hi, a0, a1


def measure_ghosting(
    image: np.ndarray,
    signal_mask: np.ndarray,
    ghost_roi_offset_vox: int | None = None,
) -> dict:
    """
    Measure the ACR percent-signal ghosting ratio.

    Four rectangular background ROIs are placed just outside the phantom —
    above (top), below (bottom), left and right — and a ghosting ratio is
    computed from their means and the mean phantom signal *S*::

        ghosting ratio = |((top + bottom) − (left + right)) / (2 · S)|
        ghost_percent  = 100 · ghosting ratio

    The phase-encode direction may be either image axis; ghosts in it raise
    one pair of ROIs above the other, while the background noise floor
    (present in all four) cancels.  ACR pass criterion: ≤ 2.5 %.

    ROI placement follows the ACR guidance (elongated ROIs of roughly 10 cm²
    with a 4:1 aspect ratio, between the phantom and the edge of the FOV): the
    ROI length along the edge is 0.375 × the phantom extent and its thickness
    0.094 × the phantom extent (≈ 71 × 18 mm on the 190 mm ACR phantom),
    centred on the phantom.  By default each ROI is centred in the gap
    between the phantom and the image edge, keeping a 2-voxel margin from the
    phantom and 1 voxel from the edge, and is thinned to fit.  If
    *ghost_roi_offset_vox* is given, the inner edge of each ROI is placed that
    many voxels from the phantom edge and the ROI is clipped to the image.

    Parameters
    ----------
    image : 2-D np.ndarray
        Single-slice magnitude MRI image.
    signal_mask : boolean np.ndarray, same shape as *image*
        Phantom mask; its bounding box locates the phantom and its mean is *S*.
    ghost_roi_offset_vox : int or None
        Distance in voxels from the phantom edge to the inner edge of the
        ghost ROIs.  None (default) places them automatically from the
        phantom's extent.

    Returns
    -------
    dict with keys
        ghost_percent : float
        passed        : bool  (ghost_percent < 2.5 %)
        top_mean, bottom_mean, left_mean, right_mean : float — ROI means
        mean_signal   : float — S
        rois          : dict[str, (r0, r1, c0, c1)] — ROI bounds (half-open)

    Raises
    ------
    ValueError
        If any of the four ROIs cannot be placed inside the image (e.g. the
        phantom fills the field of view).  Previously such ROIs silently
        contributed a mean of 0.

    References
    ----------
    American College of Radiology. Large Phantom Test Guidance for the ACR
    MRI Accreditation Program (2018), "Percent-Signal Ghosting".
    """
    image = np.asarray(image, dtype=float)
    signal_mask = np.asarray(signal_mask, dtype=bool)
    if image.ndim != 2:
        raise ValueError(f"image must be 2-D, got shape {image.shape}.")
    rows, cols = image.shape

    row_idx = np.where(signal_mask.any(axis=1))[0]
    col_idx = np.where(signal_mask.any(axis=0))[0]
    if len(row_idx) == 0 or len(col_idx) == 0:
        raise ValueError("signal_mask is empty; cannot place ghosting ROIs.")
    mean_signal = float(image[signal_mask].mean())

    r_top, r_bottom = int(row_idx[0]), int(row_idx[-1])
    c_left, c_right = int(col_idx[0]), int(col_idx[-1])
    height, width = r_bottom - r_top + 1, c_right - c_left + 1
    r_mid, c_mid = 0.5 * (r_top + r_bottom), 0.5 * (c_left + c_right)
    margin = 2

    if ghost_roi_offset_vox is not None and ghost_roi_offset_vox < 0:
        raise ValueError("ghost_roi_offset_vox must be >= 0.")

    def _sizes(extent_across: int, extent_along: int) -> tuple[int, int]:
        return (max(1, int(round(0.094 * extent_across))),
                max(1, int(round(0.375 * extent_along))))

    th_tb, len_tb = _sizes(height, width)
    th_lr, len_lr = _sizes(width, height)

    rois: dict[str, tuple[int, int, int, int]] = {}
    lo, hi, a0, a1 = _ghost_roi_bounds("before", r_top, r_bottom, rows, c_mid, cols,
                                       th_tb, len_tb, ghost_roi_offset_vox, margin)
    rois["top"] = (lo, hi, a0, a1)
    lo, hi, a0, a1 = _ghost_roi_bounds("after", r_top, r_bottom, rows, c_mid, cols,
                                       th_tb, len_tb, ghost_roi_offset_vox, margin)
    rois["bottom"] = (lo, hi, a0, a1)
    lo, hi, a0, a1 = _ghost_roi_bounds("before", c_left, c_right, cols, r_mid, rows,
                                       th_lr, len_lr, ghost_roi_offset_vox, margin)
    rois["left"] = (a0, a1, lo, hi)
    lo, hi, a0, a1 = _ghost_roi_bounds("after", c_left, c_right, cols, r_mid, rows,
                                       th_lr, len_lr, ghost_roi_offset_vox, margin)
    rois["right"] = (a0, a1, lo, hi)

    means = {name: float(image[r0:r1, c0:c1].mean()) for name, (r0, r1, c0, c1) in rois.items()}

    ghost_pct = (
        float(abs(((means["top"] + means["bottom"]) - (means["left"] + means["right"]))
                  / (2.0 * mean_signal)) * 100.0)
        if mean_signal > 0.0
        else float("nan")
    )
    passed = bool(ghost_pct < _ACR_GHOST_THRESHOLD_PCT)

    logger.debug(
        "[Ghosting] T=%.2f B=%.2f L=%.2f R=%.2f  signal=%.2f  ghost%%=%.4f  passed=%s",
        means["top"], means["bottom"], means["left"], means["right"],
        mean_signal, ghost_pct, passed,
    )
    return {
        "ghost_percent": ghost_pct,
        "passed": passed,
        "top_mean": means["top"],
        "bottom_mean": means["bottom"],
        "left_mean": means["left"],
        "right_mean": means["right"],
        "mean_signal": mean_signal,
        "rois": rois,
    }


# ============================================================================
# ACR — Slice Thickness Accuracy
# ============================================================================

def measure_slice_thickness(
    image: np.ndarray,
    nominal_thickness_mm: float = 5.0,
    voxel_size_mm: float = 1.0,
    ramp_rois: tuple[tuple[int, int, int, int], tuple[int, int, int, int]] | None = None,
    ramp_tan: float = 0.1,
) -> dict:
    """
    Measure slice thickness from the two signal ramps of ACR slice 1.

    The ACR slice-thickness insert contains two crossed ramps inclined at
    10:1 (``tan α = 0.1``).  For each ramp the full length at half the mean
    ramp signal (FWHM) is measured along the ramp, giving lengths *a* (top)
    and *b* (bottom); the slice thickness, corrected for slice tilt, is::

        thickness = 2 · tan α · a · b / (a + b)        (= 0.2 · a·b/(a+b))

    The ramps must be identified by the caller: pass their rectangular ROIs
    via *ramp_rois*.  Each ROI is averaged across its rows to give a profile
    along the columns (the ramps run left-right in ACR slice 1); the length
    is found with sub-voxel threshold crossings.

    Without *ramp_rois* the thickness is **not measured**: the function
    returns ``measured_thickness_mm = nan`` and ``passed = None`` with an
    explanatory ``note``.  (Earlier versions returned the FWHM of the central
    image column, which on a uniform slice is the phantom diameter, not the
    slice thickness.)

    Parameters
    ----------
    image : 2-D np.ndarray
        ACR slice 1 magnitude image.
    nominal_thickness_mm : float
        Prescribed slice thickness in mm.
    voxel_size_mm : float
        In-plane voxel size along the ramp (column) direction, in mm.
    ramp_rois : ((r0, c0, r1, c1), (r0, c0, r1, c1)) or None
        Half-open bounding boxes of the top and bottom ramp.
    ramp_tan : float
        Tangent of the ramp angle (0.1 for the ACR phantom).

    Returns
    -------
    dict with keys
        measured_thickness_mm : float (nan if not measured)
        nominal_thickness_mm  : float
        passed                : bool or None  (|diff| ≤ 0.5 mm)
        ramp_lengths_mm       : (float, float) — present when measured
        note                  : str — present when not measured

    References
    ----------
    American College of Radiology. Large Phantom Test Guidance for the ACR
    MRI Accreditation Program (2018), "Slice Thickness Accuracy".
    """
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError(f"image must be 2-D, got shape {image.shape}.")

    if ramp_rois is None:
        note = ("slice thickness not measured: pass ramp_rois locating the two "
                "ACR slice-1 ramps")
        logger.info("[SliceThickness] %s", note)
        return {
            "measured_thickness_mm": float("nan"),
            "nominal_thickness_mm": nominal_thickness_mm,
            "passed": None,
            "note": note,
        }

    lengths: list[float] = []
    for r0, c0, r1, c1 in ramp_rois:
        profile = image[r0:r1, c0:c1].mean(axis=0)
        peak = float(profile.max())
        if peak <= 0.0:
            lengths.append(0.0)
            continue
        ramp_mean = float(profile[profile >= 0.5 * peak].mean())
        t = np.arange(profile.size, dtype=float) * voxel_size_mm
        lengths.append(_threshold_extent(t, profile, 0.5 * ramp_mean))

    a, b = lengths
    measured_mm = float(2.0 * ramp_tan * a * b / (a + b)) if (a + b) > 0 else 0.0
    passed = bool(abs(measured_mm - nominal_thickness_mm) <= _ACR_SLICE_TOLERANCE_MM)

    logger.debug(
        "[SliceThickness] ramps=%.2f/%.2f mm  measured=%.2f mm  nominal=%.2f mm  passed=%s",
        a, b, measured_mm, nominal_thickness_mm, passed,
    )
    return {
        "measured_thickness_mm": measured_mm,
        "nominal_thickness_mm": nominal_thickness_mm,
        "passed": passed,
        "ramp_lengths_mm": (float(a), float(b)),
    }


# ============================================================================
# NIST / CaliberMRI — sphere comparison
# ============================================================================

def compare_nist_spheres(
    measured_t1_ms: dict[int, float] | np.ndarray,
    sphere_masks: dict[int, np.ndarray] | None = None,
    field_T: float = 3.0,
    modality: str = "T1",
) -> dict:
    """
    Compare per-sphere measured T1 or T2 values against NIST reference values.

    The reference values are look-up tables at 3 T; only 3 T is supported by
    the built-in tables.

    Parameters
    ----------
    measured_t1_ms : dict[sphere_id -> value_ms] or np.ndarray
        Either a mapping of sphere number (1–14) to measured T1 (or T2) in ms,
        or a T1/T2 *map* (array).  An array requires *sphere_masks*.
    sphere_masks : dict[sphere_id -> boolean np.ndarray] or None
        Masks, same shape as the map, used to compute each sphere's mean when
        *measured_t1_ms* is an array.  Ignored when *measured_t1_ms* is a dict.
    field_T : float
        Field strength in Tesla.  Only 3 T is supported by the built-in tables.
    modality : {"T1", "T2"}
        Whether to compare against T1 or T2 reference values.

    Returns
    -------
    dict with keys
        pct_error_per_sphere : dict[int, float]  — per-sphere % error
        mean_abs_error       : float             — mean absolute % error
        passed               : bool              — mean_abs_error < 5 %
        measured_per_sphere  : dict[int, float]  — values compared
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

    if isinstance(measured_t1_ms, dict):
        measured = {int(k): float(v) for k, v in measured_t1_ms.items()}
    else:
        value_map = np.asarray(measured_t1_ms, dtype=float)
        if sphere_masks is None:
            raise ValueError(
                "sphere_masks is required when measured_t1_ms is an array (a T1/T2 map)."
            )
        measured = {}
        for sid, m in sphere_masks.items():
            m = np.asarray(m, dtype=bool)
            if m.shape != value_map.shape:
                raise ValueError(
                    f"sphere_masks[{sid}] shape {m.shape} != map shape {value_map.shape}."
                )
            vals = value_map[m]
            vals = vals[np.isfinite(vals)]
            measured[int(sid)] = float(vals.mean()) if vals.size else float("nan")

    pct_error: dict[int, float] = {}
    for sphere_id, value in measured.items():
        ref = reference_values.get(sphere_id)
        if ref is None:
            logger.warning("[NIST] No reference for sphere %d; skipping.", sphere_id)
            continue
        if ref == 0.0:
            pct_error[sphere_id] = float("nan")
        else:
            pct_error[sphere_id] = float((value - ref) / ref * 100.0)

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
        "measured_per_sphere": measured,
    }


# ============================================================================
# Composite ACR Report
# ============================================================================

def _format_report(report: dict) -> str:
    """Render an ACR report dict as a human-readable text log."""
    lines = ["ACR phantom QC report", "=" * 21]
    for section in ("snr", "geometric_accuracy", "image_uniformity", "ghosting",
                    "slice_thickness"):
        lines.append(f"[{section}]")
        for key, value in report[section].items():
            if isinstance(value, float):
                value = f"{value:.4g}"
            lines.append(f"  {key}: {value}")
    lines.append(f"overall_passed: {report['overall_passed']}")
    return "\n".join(lines) + "\n"


def acr_phantom_report(
    image: np.ndarray,
    voxel_size_mm: float = 1.0,
    outdir: str | None = None,
) -> dict:
    """
    Run the ACR QC metrics on a single phantom slice and return a combined report.

    SNR uses the NEMA single-image method with the default background corner;
    ghosting ROIs are placed automatically from the phantom extent.  Slice
    thickness needs the ramp locations of ACR slice 1 and is therefore *not*
    measured here (reported as nan with a note; call
    :func:`measure_slice_thickness` with ``ramp_rois``).  ``overall_passed``
    combines geometric accuracy, PIU and ghosting; SNR is reported only.

    Parameters
    ----------
    image : 2-D np.ndarray
        Single-slice magnitude MRI phantom image.
    voxel_size_mm : float
        In-plane voxel size in mm.
    outdir : str or None
        If given, the directory is created and a text log
        ``acr_qc_report.txt`` is written into it (path returned as
        ``report["log_path"]``).  None (default) writes nothing.

    Returns
    -------
    dict with all ACR QC metric sub-dicts:
        snr, geometric_accuracy, image_uniformity, ghosting, slice_thickness,
        overall_passed (and log_path when *outdir* is given).  If the ghosting
        ROIs do not fit in the image, ``ghosting`` holds ghost_percent=nan,
        passed=False and an ``error`` message.
    """
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError(f"image must be 2-D, got shape {image.shape}.")

    logger.info("[ACR Report] Starting full ACR QC on image shape=%s", image.shape)

    max_val = float(image.max())
    signal_mask = image > 0.5 * max_val if max_val > 0 else np.zeros(image.shape, bool)
    signal_mask = _largest_connected_component(signal_mask)

    snr_result  = measure_snr(image, signal_mask)
    geom_result = measure_geometric_accuracy(
        image, expected_diameter_mm=_ACR_GEOM_NOMINAL_MM, voxel_size_mm=voxel_size_mm
    )
    piu_result   = measure_image_uniformity(image, voxel_size_mm=voxel_size_mm)
    try:
        ghost_result = measure_ghosting(image, signal_mask)
    except ValueError as exc:
        logger.warning("[ACR Report] ghosting not measured: %s", exc)
        ghost_result = {"ghost_percent": float("nan"), "passed": False, "error": str(exc)}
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

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        log_path = os.path.join(outdir, "acr_qc_report.txt")
        with open(log_path, "w", encoding="utf-8") as fh:
            fh.write(_format_report(report))
        report["log_path"] = log_path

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
