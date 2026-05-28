"""
Longitudinal MRI Change Analysis
=================================
Voxel-wise and region-of-interest tools for quantifying change between
paired or multi-timepoint MRI acquisitions.

Physics / methods background
-----------------------------
Longitudinal analysis aims to detect and quantify changes in tissue
properties (volume, relaxation times, diffusion metrics, etc.) between
two or more scan sessions separated by a known interval.

Percent change normalises the raw difference to the baseline signal,
making results comparable across subjects and regions with different
absolute signal intensities.

Z-score change places an individual subject's change map in the context
of a normative group, yielding a measure of how *abnormal* the change is.
Voxels with |Z| > 2 correspond roughly to the 95% range of normal ageing.

Annualised rate of change expresses change per year, allowing comparison
across studies with different follow-up intervals.

Jacobian determinant of the warp field quantifies local volume change
when deformable registration is used to align follow-up to baseline.
Values > 1 indicate local expansion; < 1 local compression; < 0 indicate
registration folding (unphysical).

References
----------
Hua X et al. (2013). Unbiased tensor-based morphometry: Improved
robustness and sample size estimates for Alzheimer's disease clinical
trials. NeuroImage 66:648-661.

Reuter M et al. (2012). Within-subject template estimation for unbiased
longitudinal image analysis. NeuroImage 61(4):1402-18.

Fox NC & Schott JM (2004). Imaging cerebral atrophy: normal ageing to
Alzheimer's disease. Lancet 363(9406):392-4.

Quick start
-----------
    from mri_suite.analysis.longitudinal import (
        compute_percent_change,
        compute_zscore_change,
        compute_annualised_rate,
        compute_jacobian_determinant,
        longitudinal_roi_summary,
        LongitudinalResult,
    )

    import numpy as np

    baseline = np.random.rand(10, 10, 5).astype(np.float32)
    followup = baseline * 0.95

    pct = compute_percent_change(baseline, followup)
    print(pct["pct_change"].mean())    # ~ -5 %
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

from dataclasses import dataclass

import numpy as np

# ============================================================================
# Public API
# ============================================================================
__all__ = [
    "compute_percent_change",
    "compute_zscore_change",
    "compute_annualised_rate",
    "compute_jacobian_determinant",
    "longitudinal_roi_summary",
    "LongitudinalResult",
]


# ============================================================================
# I/O helpers
# ============================================================================

def _load_image(path: str) -> np.ndarray:
    """Load a NIfTI image via ANTs and return a float32 numpy array."""
    import ants  # lazy import — only needed when loading from disk
    return ants.image_read(str(path)).numpy().astype(np.float32)


def _save_nifti(array: np.ndarray, fname: str, outdir: str) -> None:
    """Save *array* as a NIfTI file inside *outdir*.

    No-op when *outdir* is the empty string ``""``.
    """
    if not outdir:
        return
    import os

    import ants
    os.makedirs(outdir, exist_ok=True)
    img = ants.from_numpy(array.astype(np.float32))
    ants.image_write(img, os.path.join(outdir, fname))
    logger.debug("Saved %s to %s", fname, outdir)


# ============================================================================
# Dataclass
# ============================================================================

@dataclass
class LongitudinalResult:
    """Container for a full longitudinal pipeline result.

    Attributes
    ----------
    pct_change_map : np.ndarray
        Voxel-wise percent change map (x, y, z).
    z_map : np.ndarray or None
        Voxel-wise Z-score map (x, y, z), if computed.
    jacobian_map : np.ndarray or None
        Jacobian determinant map (x, y, z), if computed.
    roi_summary : list or None
        Per-ROI summary dicts from :func:`longitudinal_roi_summary`.
    interval_days : float
        Time between baseline and follow-up scans in days.
    """

    pct_change_map: np.ndarray
    z_map: np.ndarray | None = None
    jacobian_map: np.ndarray | None = None
    roi_summary: list | None = None
    interval_days: float = 0.0


# ============================================================================
# Percent change
# ============================================================================

def compute_percent_change(
    baseline: np.ndarray,
    followup: np.ndarray,
    mask: np.ndarray | None = None,
    epsilon: float = 1e-6,
) -> dict:
    """Compute voxel-wise percent and absolute change between two scans.

    The signed percent change is defined as::

        pct_change = (followup - baseline) / (|baseline| + epsilon) * 100

    The epsilon term prevents division by zero in background voxels.

    Parameters
    ----------
    baseline : np.ndarray
        Baseline image, shape (x, y, z) or (x, y, z, n_timepoints).
    followup : np.ndarray
        Follow-up image, same shape as *baseline*.
    mask : np.ndarray or None
        Boolean array with the same spatial dimensions as *baseline*.
        When provided, ``baseline_mean`` and ``followup_mean`` are
        computed only over voxels where ``mask == True``.
        If ``None``, all voxels contribute to the means.
    epsilon : float
        Small constant added to ``|baseline|`` to avoid division by zero.
        Default is ``1e-6``.

    Returns
    -------
    dict
        ``pct_change``     — np.ndarray, same shape as inputs.
        ``abs_change``     — np.ndarray, same shape as inputs.
        ``baseline_mean``  — float, mean of *baseline* inside *mask*.
        ``followup_mean``  — float, mean of *followup* inside *mask*.
    """
    baseline = np.asarray(baseline, dtype=np.float64)
    followup = np.asarray(followup, dtype=np.float64)

    if baseline.shape != followup.shape:
        raise ValueError(
            f"baseline and followup must have the same shape; "
            f"got {baseline.shape} vs {followup.shape}."
        )

    abs_change = followup - baseline
    pct_change = abs_change / (np.abs(baseline) + epsilon) * 100.0

    # Means inside mask
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        # Expand mask to match trailing dimensions if arrays are 4-D
        while mask.ndim < baseline.ndim:
            mask = mask[..., np.newaxis]
        baseline_mean = float(np.mean(baseline[mask]))
        followup_mean = float(np.mean(followup[mask]))
    else:
        baseline_mean = float(np.mean(baseline))
        followup_mean = float(np.mean(followup))

    logger.info(
        "Percent change computed; mean pct_change = %.3f %%.",
        float(np.mean(pct_change)),
    )
    return {
        "pct_change":    pct_change.astype(np.float32),
        "abs_change":    abs_change.astype(np.float32),
        "baseline_mean": baseline_mean,
        "followup_mean": followup_mean,
    }


# ============================================================================
# Z-score change
# ============================================================================

def compute_zscore_change(
    change_map: np.ndarray,
    normative_mean: np.ndarray,
    normative_std: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict:
    """Place an individual change map in the context of a normative group.

    Z-score is defined per voxel as::

        Z = (change_map - normative_mean) / normative_std

    Voxels where ``normative_std == 0`` receive ``Z = 0``.

    Parameters
    ----------
    change_map : np.ndarray
        (x, y, z) individual subject change map (e.g. absolute or
        percent change).
    normative_mean : np.ndarray
        (x, y, z) group-level mean of the change metric.
    normative_std : np.ndarray
        (x, y, z) group-level standard deviation of the change metric.
    mask : np.ndarray or None
        Boolean (x, y, z).  Voxels *outside* the mask receive ``Z = 0``.
        ``mean_z_in_mask`` is computed only inside the mask.
        If ``None``, all voxels contribute.

    Returns
    -------
    dict
        ``z_map``          — np.ndarray (x, y, z), Z-score per voxel.
        ``abnormal_mask``  — np.ndarray bool (x, y, z), True where |Z| > 2.
        ``mean_z_in_mask`` — float, mean Z inside *mask* (or globally).
    """
    change_map      = np.asarray(change_map,      dtype=np.float64)
    normative_mean  = np.asarray(normative_mean,  dtype=np.float64)
    normative_std   = np.asarray(normative_std,   dtype=np.float64)

    if not (change_map.shape == normative_mean.shape == normative_std.shape):
        raise ValueError(
            "change_map, normative_mean, and normative_std must all have "
            f"the same shape; got {change_map.shape}, "
            f"{normative_mean.shape}, {normative_std.shape}."
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        z_map = np.where(
            normative_std > 0,
            (change_map - normative_mean) / normative_std,
            0.0,
        )

    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        z_map = np.where(mask, z_map, 0.0)
        mean_z_in_mask = float(np.mean(z_map[mask])) if mask.any() else 0.0
    else:
        mean_z_in_mask = float(np.mean(z_map))

    abnormal_mask = np.abs(z_map) > 2.0

    logger.info(
        "Z-score change computed; abnormal voxels = %d.",
        int(np.sum(abnormal_mask)),
    )
    return {
        "z_map":          z_map.astype(np.float32),
        "abnormal_mask":  abnormal_mask,
        "mean_z_in_mask": mean_z_in_mask,
    }


# ============================================================================
# Annualised rate of change
# ============================================================================

def compute_annualised_rate(
    baseline: np.ndarray,
    followup: np.ndarray,
    interval_days: float,
    mask: np.ndarray | None = None,
    epsilon: float = 1e-6,
) -> dict:
    """Compute the annualised rate of change per voxel.

    The annualised rate is::

        annual_rate     = (followup - baseline) / interval_years
        annual_rate_pct = annual_rate / (|baseline| + epsilon) * 100

    where ``interval_years = interval_days / 365.25``.

    Parameters
    ----------
    baseline : np.ndarray
        (x, y, z) baseline image.
    followup : np.ndarray
        (x, y, z) follow-up image.
    interval_days : float
        Time between scans in days (must be positive).
    mask : np.ndarray or None
        Boolean (x, y, z).  Currently unused in computation; reserved
        for future masked-mean outputs.
    epsilon : float
        Added to ``|baseline|`` for the percent-rate computation.

    Returns
    -------
    dict
        ``annual_rate``      — np.ndarray, same shape as inputs.
        ``annual_rate_pct``  — np.ndarray, annualised rate as % of baseline.
        ``interval_years``   — float, the computed interval in years.
    """
    if interval_days <= 0:
        raise ValueError(f"interval_days must be positive; got {interval_days}.")

    baseline = np.asarray(baseline, dtype=np.float64)
    followup = np.asarray(followup, dtype=np.float64)

    if baseline.shape != followup.shape:
        raise ValueError(
            f"baseline and followup must have the same shape; "
            f"got {baseline.shape} vs {followup.shape}."
        )

    interval_years = interval_days / 365.25
    annual_rate    = (followup - baseline) / interval_years
    annual_rate_pct = annual_rate / (np.abs(baseline) + epsilon) * 100.0

    logger.info(
        "Annualised rate computed over %.2f years; mean rate = %.4f.",
        interval_years,
        float(np.mean(annual_rate)),
    )
    return {
        "annual_rate":     annual_rate.astype(np.float32),
        "annual_rate_pct": annual_rate_pct.astype(np.float32),
        "interval_years":  interval_years,
    }


# ============================================================================
# Jacobian determinant
# ============================================================================

def compute_jacobian_determinant(
    warp_field: np.ndarray,
    voxel_size_mm: tuple = (1.0, 1.0, 1.0),
) -> dict:
    """Compute the Jacobian determinant of a displacement field.

    The deformation gradient is approximated by central finite differences::

        J = det(I + du/dx)

    where ``u`` is the displacement field (in mm) and ``du/dx`` denotes
    the 3x3 spatial gradient matrix.  The conversion from voxel indices
    to mm uses *voxel_size_mm*.

    J > 1  : local volume expansion
    J < 1  : local volume compression
    J < 0  : registration fold (unphysical; folded mesh)

    Parameters
    ----------
    warp_field : np.ndarray
        (x, y, z, 3) displacement field.  The last axis contains
        displacements in mm along x, y, and z respectively.
    voxel_size_mm : tuple of float
        Voxel dimensions (dx, dy, dz) in mm.  Used to scale the finite
        difference gradients to physical units.

    Returns
    -------
    dict
        ``jacobian``        — np.ndarray (x, y, z).
        ``log_jacobian``    — np.ndarray (x, y, z); log(|J|) where J != 0,
                              zero elsewhere.
        ``fold_mask``       — np.ndarray bool (x, y, z); True where J <= 0.
        ``expansion_mask``  — np.ndarray bool (x, y, z); True where J > 1.
    """
    warp_field = np.asarray(warp_field, dtype=np.float64)

    if warp_field.ndim != 4 or warp_field.shape[3] != 3:
        raise ValueError(
            f"warp_field must have shape (x, y, z, 3); got {warp_field.shape}."
        )

    dx, dy, dz = float(voxel_size_mm[0]), float(voxel_size_mm[1]), float(voxel_size_mm[2])

    ux = warp_field[..., 0]  # x-displacement
    uy = warp_field[..., 1]  # y-displacement
    uz = warp_field[..., 2]  # z-displacement

    # Partial derivatives via np.gradient (central differences internally).
    # np.gradient returns [d/di, d/dj, d/dk] when called on a 3-D array,
    # so we pass voxel sizes to get physical-unit derivatives.
    dux_dx, dux_dy, dux_dz = np.gradient(ux, dx, dy, dz)
    duy_dx, duy_dy, duy_dz = np.gradient(uy, dx, dy, dz)
    duz_dx, duz_dy, duz_dz = np.gradient(uz, dx, dy, dz)

    # Jacobian matrix J = I + du/dx  (element-wise per voxel)
    # J11 = 1 + dux/dx,  J12 = dux/dy,   J13 = dux/dz
    # J21 = duy/dx,      J22 = 1+duy/dy, J23 = duy/dz
    # J31 = duz/dx,      J32 = duz/dy,   J33 = 1+duz/dz
    J11 = 1.0 + dux_dx
    J12 = dux_dy
    J13 = dux_dz
    J21 = duy_dx
    J22 = 1.0 + duy_dy
    J23 = duy_dz
    J31 = duz_dx
    J32 = duz_dy
    J33 = 1.0 + duz_dz

    # Determinant via cofactor expansion
    jacobian = (
        J11 * (J22 * J33 - J23 * J32)
        - J12 * (J21 * J33 - J23 * J31)
        + J13 * (J21 * J32 - J22 * J31)
    )

    fold_mask      = jacobian <= 0.0
    expansion_mask = jacobian > 1.0

    with np.errstate(divide="ignore", invalid="ignore"):
        log_jacobian = np.where(
            ~fold_mask,
            np.log(np.abs(np.where(fold_mask, 1.0, jacobian))),
            0.0,
        )

    n_folds = int(np.sum(fold_mask))
    if n_folds > 0:
        logger.warning(
            "Jacobian: %d voxels with J <= 0 (registration folds).", n_folds
        )
    else:
        logger.info("Jacobian determinant computed; no folds detected.")

    return {
        "jacobian":       jacobian.astype(np.float32),
        "log_jacobian":   log_jacobian.astype(np.float32),
        "fold_mask":      fold_mask,
        "expansion_mask": expansion_mask,
    }


# ============================================================================
# ROI summary
# ============================================================================

def longitudinal_roi_summary(
    baseline_map: np.ndarray,
    followup_map: np.ndarray,
    roi_masks: dict[str, np.ndarray],
    interval_days: float,
    epsilon: float = 1e-6,
) -> list[dict]:
    """Compute summary statistics for each region of interest.

    For each ROI, the function extracts voxels within the ROI mask and
    computes mean baseline, mean follow-up, absolute change, percent
    change, and annualised rate.

    Parameters
    ----------
    baseline_map : np.ndarray
        (x, y, z) baseline image.
    followup_map : np.ndarray
        (x, y, z) follow-up image.
    roi_masks : dict[str, np.ndarray]
        Mapping from ROI name to boolean mask array of shape (x, y, z).
    interval_days : float
        Time between scans in days (must be positive).
    epsilon : float
        Added to ``|baseline_mean|`` when computing percent change to
        avoid division by zero for zero-signal ROIs.

    Returns
    -------
    list of dict
        One dict per ROI with keys: ``roi``, ``baseline_mean``,
        ``followup_mean``, ``abs_change``, ``pct_change``,
        ``annual_rate``.  ROIs with zero unmasked voxels receive NaN
        for all numeric fields.
    """
    baseline_map = np.asarray(baseline_map, dtype=np.float64)
    followup_map = np.asarray(followup_map, dtype=np.float64)

    if interval_days <= 0:
        raise ValueError(f"interval_days must be positive; got {interval_days}.")

    interval_years = interval_days / 365.25
    results: list[dict] = []

    for roi_name, roi_mask in roi_masks.items():
        roi_mask = np.asarray(roi_mask, dtype=bool)

        if not roi_mask.any():
            logger.warning("ROI '%s' has no active voxels; recording NaN.", roi_name)
            results.append(
                {
                    "roi":           roi_name,
                    "baseline_mean": float("nan"),
                    "followup_mean": float("nan"),
                    "abs_change":    float("nan"),
                    "pct_change":    float("nan"),
                    "annual_rate":   float("nan"),
                }
            )
            continue

        b_mean = float(np.mean(baseline_map[roi_mask]))
        f_mean = float(np.mean(followup_map[roi_mask]))
        abs_ch = f_mean - b_mean
        pct_ch = abs_ch / (abs(b_mean) + epsilon) * 100.0
        ann_rt = abs_ch / interval_years

        results.append(
            {
                "roi":           roi_name,
                "baseline_mean": b_mean,
                "followup_mean": f_mean,
                "abs_change":    abs_ch,
                "pct_change":    pct_ch,
                "annual_rate":   ann_rt,
            }
        )
        logger.debug(
            "ROI '%s': baseline=%.4f followup=%.4f pct_change=%.2f%%",
            roi_name, b_mean, f_mean, pct_ch,
        )

    logger.info("ROI summary complete; %d ROIs processed.", len(results))
    return results
