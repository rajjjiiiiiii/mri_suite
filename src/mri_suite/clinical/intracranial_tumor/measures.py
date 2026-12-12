"""Stateless measurements on a mask: volume, diameter, hotspot, NAWM reference and rCBV ratio."""

from __future__ import annotations

import warnings

import numpy as np

from ._common import _voxel_volume_mm3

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
