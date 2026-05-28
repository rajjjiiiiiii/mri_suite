"""
Radiomics Feature Extraction — Pure NumPy
==========================================
Quantitative imaging biomarker extraction following the Image Biomarker
Standardisation Initiative (IBSI) feature definitions.  No PyRadiomics
dependency is required.

Feature Groups
--------------
  first_order | Statistics computed directly from voxel intensities:
               | mean, std, median, skewness, kurtosis, entropy, energy,
               | uniformity, RMS, MAD, robust MAD, percentiles, IQR, range
  glcm        | Grey-Level Co-occurrence Matrix (Haralick) texture features:
               | contrast, correlation, homogeneity, energy, dissimilarity, ASM
  shape       | Morphological descriptors of the ROI mask:
               | volume, surface area, sphericity, elongation, flatness,
               | max/minor/least axis diameters
  wavelet     | First-order statistics computed on each 3-D DWT subband
               | (requires pywt; returns empty dict if unavailable)

Quick start
-----------
    import numpy as np
    from mri_suite.processing.radiomics import RoiRadiomics

    rng = np.random.default_rng(0)
    arr  = rng.standard_normal((32, 32, 32)).astype(np.float32)
    mask = np.zeros_like(arr, dtype=bool)
    mask[8:24, 8:24, 8:24] = True          # 16³ cubic ROI

    roi = RoiRadiomics(arr, mask, spacing=(1.0, 1.0, 1.5), label="tumor")
    features = roi.compute(["first_order", "shape"])
    print(features["first_order_mean"], features["shape_volume_mm3"])

    roi.save_csv("/tmp/patient01_features.csv")

References
----------
Zwanenburg A et al. (2020). The Image Biomarker Standardisation Initiative.
  Radiology, 295(2), 328-338. https://doi.org/10.1148/radiol.2020191145

Haralick RM et al. (1973). Textural Features for Image Classification.
  IEEE Trans. Syst. Man Cybern., 3(6), 610-621.
  https://doi.org/10.1109/TSMC.1973.4309314
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import kurtosis as _scipy_kurtosis
from scipy.stats import skew as _scipy_skew

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "FEATURE_GROUPS",
    "first_order_features",
    "glcm_features",
    "shape_features",
    "wavelet_features",
    "RoiRadiomics",
]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FEATURE_GROUPS = ["first_order", "glcm", "shape", "wavelet"]

# Number of grey levels used when building the GLCM
_GLCM_LEVELS = 64

# Default angle set for 2-D GLCM (radians)
_DEFAULT_ANGLES = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]


# ============================================================================
# Helper — extract valid voxels
# ============================================================================

def _masked_values(arr: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Return finite, non-zero values from *arr* within *mask*."""
    if mask is not None:
        values = arr[mask.astype(bool)]
    else:
        values = arr.ravel()
    values = values[np.isfinite(values)]
    values = values[values != 0.0]
    return values


# ============================================================================
# First-order features
# ============================================================================

def first_order_features(
    arr: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict:
    """Extract first-order statistical features from *arr*.

    Parameters
    ----------
    arr:
        3-D (or N-D) intensity array.
    mask:
        Boolean array of the same shape as *arr*.  If *None*, all finite
        non-zero voxels are used.

    Returns
    -------
    dict
        Feature name → scalar value.  Returns an empty dict when fewer than
        two valid voxels are found.
    """
    values = _masked_values(arr, mask)
    if values.size < 2:
        return {}

    # Histogram over 64 bins for entropy/uniformity
    counts, _ = np.histogram(values, bins=64)
    probs = counts / counts.sum()
    nz = probs[probs > 0]

    entropy = float(-np.sum(nz * np.log2(nz)))
    uniformity = float(np.sum(probs ** 2))

    p10, p25, p75, p90 = np.percentile(values, [10, 25, 75, 90])
    mu = float(np.mean(values))
    deviation = np.abs(values - mu)

    # Robust MAD: mean absolute deviation around the median
    median_val = float(np.median(values))
    robust_mad = float(np.mean(np.abs(values - median_val)))

    features = {
        "mean":                        mu,
        "std":                         float(np.std(values, ddof=1)),
        "min":                         float(np.min(values)),
        "max":                         float(np.max(values)),
        "range":                       float(np.max(values) - np.min(values)),
        "median":                      median_val,
        "skewness":                    float(_scipy_skew(values, bias=False)),
        "kurtosis":                    float(_scipy_kurtosis(values, bias=False)),
        "energy":                      float(np.sum(values ** 2)),
        "entropy":                     entropy,
        "uniformity":                  uniformity,
        "variance":                    float(np.var(values, ddof=1)),
        "rms":                         float(np.sqrt(np.mean(values ** 2))),
        "mean_absolute_deviation":     float(np.mean(deviation)),
        "robust_mean_absolute_deviation": robust_mad,
        "p10":                         float(p10),
        "p90":                         float(p90),
        "interquartile_range":         float(p75 - p25),
    }
    return features


# ============================================================================
# GLCM features
# ============================================================================

def _build_glcm_2d(
    quantised: np.ndarray,
    levels: int,
    distance: int,
    angle: float,
) -> np.ndarray:
    """Build a single symmetrised, normalised GLCM for a 2-D image."""
    rows, cols = quantised.shape
    dr = int(round(-np.sin(angle) * distance))
    dc = int(round( np.cos(angle) * distance))

    glcm = np.zeros((levels, levels), dtype=np.float64)

    for r in range(rows):
        rd = r + dr
        if rd < 0 or rd >= rows:
            continue
        for c in range(cols):
            cd = c + dc
            if cd < 0 or cd >= cols:
                continue
            i = int(quantised[r, c])
            j = int(quantised[rd, cd])
            if 0 <= i < levels and 0 <= j < levels:
                glcm[i, j] += 1.0

    # Symmetrise
    glcm = glcm + glcm.T

    total = glcm.sum()
    if total > 0:
        glcm /= total
    return glcm


def _glcm_stats(glcm: np.ndarray) -> dict:
    """Compute Haralick features from a single normalised GLCM."""
    levels = glcm.shape[0]
    i_idx, j_idx = np.meshgrid(
        np.arange(levels, dtype=np.float64),
        np.arange(levels, dtype=np.float64),
        indexing="ij",
    )

    diff = i_idx - j_idx
    contrast     = float(np.sum((diff ** 2) * glcm))
    homogeneity  = float(np.sum(glcm / (1.0 + np.abs(diff))))
    asm          = float(np.sum(glcm ** 2))
    energy       = float(np.sqrt(asm))
    dissimilarity = float(np.sum(np.abs(diff) * glcm))

    # Correlation
    mu_i = float(np.sum(i_idx * glcm))
    mu_j = float(np.sum(j_idx * glcm))
    var_i = float(np.sum(((i_idx - mu_i) ** 2) * glcm))
    var_j = float(np.sum(((j_idx - mu_j) ** 2) * glcm))
    if var_i > 1e-10 and var_j > 1e-10:
        correlation = float(
            np.sum((i_idx - mu_i) * (j_idx - mu_j) * glcm)
            / (np.sqrt(var_i) * np.sqrt(var_j))
        )
    else:
        correlation = 0.0

    return {
        "contrast":      contrast,
        "correlation":   correlation,
        "homogeneity":   homogeneity,
        "energy":        energy,
        "dissimilarity": dissimilarity,
        "asm":           asm,
    }


def glcm_features(
    arr: np.ndarray,
    mask: np.ndarray | None = None,
    distances: list[int] = None,
    angles: list[float] | None = None,
) -> dict:
    """Extract GLCM (Haralick) texture features.

    For 3-D inputs the middle axial slice is used.  Features are averaged
    over all distance × angle combinations.

    Parameters
    ----------
    arr:
        2-D or 3-D intensity array.
    mask:
        Boolean mask (same shape as *arr*).
    distances:
        Pixel distances at which the GLCM is computed.  Default: [1].
    angles:
        Angles in radians.  Default: [0, π/4, π/2, 3π/4].

    Returns
    -------
    dict
        Keys: contrast, correlation, homogeneity, energy, dissimilarity, asm.
    """
    if distances is None:
        distances = [1]
    if angles is None:
        angles = _DEFAULT_ANGLES

    # Reduce to 2-D
    if arr.ndim == 3:
        mid = arr.shape[2] // 2
        slice2d = arr[:, :, mid].copy()
        mask2d  = mask[:, :, mid].astype(bool) if mask is not None else None
    else:
        slice2d = arr.copy()
        mask2d  = mask.astype(bool) if mask is not None else None

    # Quantise to [0, _GLCM_LEVELS-1]
    if mask2d is not None:
        valid_vals = slice2d[mask2d]
    else:
        valid_vals = slice2d[np.isfinite(slice2d)]

    if valid_vals.size == 0:
        return {k: 0.0 for k in ("contrast", "correlation", "homogeneity",
                                  "energy", "dissimilarity", "asm")}

    vmin, vmax = float(valid_vals.min()), float(valid_vals.max())
    if vmax == vmin:
        quantised = np.zeros_like(slice2d, dtype=np.int32)
    else:
        normed = (slice2d - vmin) / (vmax - vmin)
        quantised = np.clip(
            (normed * (_GLCM_LEVELS - 1)).astype(np.int32),
            0, _GLCM_LEVELS - 1,
        )

    # Apply mask: set background to -1 so they are skipped
    if mask2d is not None:
        quantised[~mask2d] = -1

    # Accumulate features
    accum: dict = {}
    count = 0
    for d in distances:
        for a in angles:
            g = _build_glcm_2d(quantised, _GLCM_LEVELS, d, a)
            stats = _glcm_stats(g)
            for k, v in stats.items():
                accum[k] = accum.get(k, 0.0) + v
            count += 1

    if count == 0:
        return {k: 0.0 for k in accum}
    return {k: v / count for k, v in accum.items()}


# ============================================================================
# Shape features
# ============================================================================

def shape_features(
    mask: np.ndarray,
    spacing: tuple = (1.0, 1.0, 1.0),
) -> dict:
    """Extract 3-D morphological shape features from a binary mask.

    Parameters
    ----------
    mask:
        3-D boolean array.
    spacing:
        Voxel size in mm for each axis (rows, cols, slices).

    Returns
    -------
    dict
        Keys: volume_mm3, surface_area_mm2, sphericity, elongation, flatness,
        max_diameter_mm, minor_axis_mm, least_axis_mm.
    """
    mask = mask.astype(bool)
    zeros = {
        "volume_mm3":       0.0,
        "surface_area_mm2": 0.0,
        "sphericity":       float("nan"),
        "elongation":       float("nan"),
        "flatness":         float("nan"),
        "max_diameter_mm":  0.0,
        "minor_axis_mm":    0.0,
        "least_axis_mm":    0.0,
    }

    n_voxels = int(mask.sum())
    if n_voxels == 0:
        return zeros

    sx, sy, sz = float(spacing[0]), float(spacing[1]), float(spacing[2])
    voxel_volume = sx * sy * sz

    # --- Volume ---
    volume = n_voxels * voxel_volume

    # --- Surface area (6-connectivity face count) ---
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    face_area_x = sy * sz  # face perpendicular to x-axis
    face_area_y = sx * sz
    face_area_z = sx * sy

    exposed_x = np.sum(mask & ~padded[:-2, 1:-1, 1:-1]) + \
                np.sum(mask & ~padded[2:,  1:-1, 1:-1])
    exposed_y = np.sum(mask & ~padded[1:-1, :-2, 1:-1]) + \
                np.sum(mask & ~padded[1:-1, 2:,  1:-1])
    exposed_z = np.sum(mask & ~padded[1:-1, 1:-1, :-2]) + \
                np.sum(mask & ~padded[1:-1, 1:-1, 2:])

    surface_area = (
        exposed_x * face_area_x +
        exposed_y * face_area_y +
        exposed_z * face_area_z
    )

    # --- Sphericity ---
    if surface_area > 0:
        sphericity = (np.pi ** (1.0 / 3.0) * (6.0 * volume) ** (2.0 / 3.0)) / surface_area
    else:
        sphericity = float("nan")

    # --- Axis lengths from inertia tensor eigenvalues ---
    coords = np.argwhere(mask).astype(np.float64)
    # Scale to physical space
    coords[:, 0] *= sx
    coords[:, 1] *= sy
    coords[:, 2] *= sz

    centroid = coords.mean(axis=0)
    coords -= centroid

    # Inertia tensor
    Ixx = float(np.sum(coords[:, 1] ** 2 + coords[:, 2] ** 2))
    Iyy = float(np.sum(coords[:, 0] ** 2 + coords[:, 2] ** 2))
    Izz = float(np.sum(coords[:, 0] ** 2 + coords[:, 1] ** 2))
    Ixy = float(-np.sum(coords[:, 0] * coords[:, 1]))
    Ixz = float(-np.sum(coords[:, 0] * coords[:, 2]))
    Iyz = float(-np.sum(coords[:, 1] * coords[:, 2]))

    inertia = np.array([
        [Ixx, Ixy, Ixz],
        [Ixy, Iyy, Iyz],
        [Ixz, Iyz, Izz],
    ])

    eigenvalues = np.linalg.eigvalsh(inertia)
    eigenvalues = np.sort(np.abs(eigenvalues))[::-1]  # λ1 ≥ λ2 ≥ λ3

    lam1, lam2, lam3 = eigenvalues[0], eigenvalues[1], eigenvalues[2]
    elongation = float(np.sqrt(lam2 / lam1)) if lam1 > 1e-10 else 0.0
    flatness   = float(np.sqrt(lam3 / lam1)) if lam1 > 1e-10 else 0.0

    # --- Max diameter (sampled over surface voxels) ---
    # Surface voxels: mask voxels that have at least one background neighbour
    padded_f = np.pad(mask.astype(np.float32), 1, constant_values=0)
    neighbour_sum = (
        padded_f[:-2, 1:-1, 1:-1] + padded_f[2:,  1:-1, 1:-1] +
        padded_f[1:-1, :-2, 1:-1] + padded_f[1:-1, 2:,  1:-1] +
        padded_f[1:-1, 1:-1, :-2] + padded_f[1:-1, 1:-1, 2:]
    )
    surface_mask = mask & (neighbour_sum < 6)
    surface_coords = np.argwhere(surface_mask).astype(np.float64)
    surface_coords[:, 0] *= sx
    surface_coords[:, 1] *= sy
    surface_coords[:, 2] *= sz

    n_surf = surface_coords.shape[0]
    if n_surf >= 2:
        n_sample = min(500, n_surf)
        rng = np.random.default_rng(42)
        idx = rng.choice(n_surf, size=n_sample, replace=False)
        sampled = surface_coords[idx]
        # Pairwise distances via broadcasting (chunks to avoid OOM for large sets)
        chunk = 50
        max_d = 0.0
        for start in range(0, n_sample, chunk):
            diff = sampled[start:start + chunk, np.newaxis, :] - sampled[np.newaxis, :, :]
            dists = np.sqrt((diff ** 2).sum(axis=-1))
            max_d = max(max_d, float(dists.max()))
        max_diameter = max_d
    else:
        max_diameter = 0.0

    # Minor and least axis: diameter along 2nd and 3rd principal axes
    # Approximate as 2 * std of projected coordinates
    if n_voxels > 1:
        coords_all = np.argwhere(mask).astype(np.float64)
        coords_all[:, 0] *= sx
        coords_all[:, 1] *= sy
        coords_all[:, 2] *= sz
        coords_all -= coords_all.mean(axis=0)
        _, _, Vt = np.linalg.svd(coords_all, full_matrices=False)
        proj = coords_all @ Vt.T  # project onto principal axes
        minor_axis = float(2.0 * np.std(proj[:, 1]))
        least_axis = float(2.0 * np.std(proj[:, 2]))
    else:
        minor_axis = 0.0
        least_axis = 0.0

    return {
        "volume_mm3":       float(volume),
        "surface_area_mm2": float(surface_area),
        "sphericity":       float(sphericity),
        "elongation":       float(elongation),
        "flatness":         float(flatness),
        "max_diameter_mm":  float(max_diameter),
        "minor_axis_mm":    float(minor_axis),
        "least_axis_mm":    float(least_axis),
    }


# ============================================================================
# Wavelet features
# ============================================================================

# Subband label order for a 3-D level-1 DWT (pywt convention)
_SUBBAND_NAMES = ["aaa", "aad", "ada", "add", "daa", "dad", "dda", "ddd"]


def wavelet_features(
    arr: np.ndarray,
    mask: np.ndarray | None = None,
    wavelet: str = "haar",
    level: int = 1,
) -> dict:
    """Extract first-order features from each 3-D DWT subband.

    Requires ``pywt``.  Returns an empty dict (with a logged warning) if
    ``pywt`` is not installed.

    Parameters
    ----------
    arr:
        3-D intensity array.
    mask:
        Boolean mask (same shape as *arr*).  Down-sampled to subband size via
        nearest-neighbour approximation.
    wavelet:
        PyWavelets wavelet name (default: ``'haar'``).
    level:
        Decomposition level (default: 1).

    Returns
    -------
    dict
        Flat dict: ``wavelet_<subband>_<stat>`` for each subband and each
        first-order statistic (mean, std only for brevity of the feature
        vector).  All 18 first-order statistics are included.
    """
    try:
        import pywt
    except ImportError:
        logger.warning(
            "pywt is not installed; wavelet_features returns empty dict. "
            "Install with: pip install PyWavelets"
        )
        return {}

    if arr.ndim != 3:
        logger.warning("wavelet_features expects a 3-D array; got %d-D.", arr.ndim)
        return {}

    coeffs = pywt.dwtn(arr, wavelet=wavelet)
    # pywt.dwtn returns a dict with keys like 'aaa', 'aad', ... for 3-D

    features: dict = {}
    for sname in _SUBBAND_NAMES:
        subband = coeffs.get(sname)
        if subband is None:
            continue

        # Build a down-sampled mask for this subband
        if mask is not None:
            # Use block averaging: each subband is half the size per dim
            sub_mask = _downsample_mask(mask.astype(bool), subband.shape)
        else:
            sub_mask = None

        sub_feats = first_order_features(subband, sub_mask)
        for stat, val in sub_feats.items():
            features[f"wavelet_{sname}_{stat}"] = val

    return features


def _downsample_mask(mask: np.ndarray, target_shape: tuple) -> np.ndarray:
    """Nearest-neighbour downsampling of a boolean mask to *target_shape*."""
    src = mask.astype(np.float32)
    out = np.zeros(target_shape, dtype=np.float32)
    for i in range(target_shape[0]):
        si = min(int(i * mask.shape[0] / target_shape[0]), mask.shape[0] - 1)
        for j in range(target_shape[1]):
            sj = min(int(j * mask.shape[1] / target_shape[1]), mask.shape[1] - 1)
            for k in range(target_shape[2]):
                sk = min(int(k * mask.shape[2] / target_shape[2]), mask.shape[2] - 1)
                out[i, j, k] = src[si, sj, sk]
    return out > 0.5


# ============================================================================
# RoiRadiomics — convenience wrapper
# ============================================================================

class RoiRadiomics:
    """Compute and export radiomics features for a single ROI.

    Parameters
    ----------
    arr:
        3-D intensity array (e.g. T1, T2, ADC map).
    mask:
        3-D boolean array of the same shape as *arr*.
    spacing:
        Voxel size in mm (row, col, slice).  Default: isotropic 1 mm.
    label:
        Human-readable ROI label stored in the output CSV header.

    Examples
    --------
    >>> roi = RoiRadiomics(arr, mask, spacing=(0.9, 0.9, 1.5), label="lesion")
    >>> feats = roi.compute(["first_order", "shape"])
    >>> roi.save_csv("/tmp/features.csv")
    """

    def __init__(
        self,
        arr: np.ndarray,
        mask: np.ndarray,
        spacing: tuple = (1.0, 1.0, 1.0),
        label: str = "ROI",
    ) -> None:
        self.arr     = arr
        self.mask    = mask.astype(bool)
        self.spacing = tuple(spacing)
        self.label   = label
        self._cache: dict | None = None

    # ------------------------------------------------------------------
    def compute(
        self,
        feature_sets: list[str] | None = None,
    ) -> dict:
        """Compute radiomics features.

        Parameters
        ----------
        feature_sets:
            Subset of :data:`FEATURE_GROUPS` to compute.  Defaults to all
            four groups.

        Returns
        -------
        dict
            Flat dict with prefixed keys, e.g. ``first_order_mean``,
            ``glcm_contrast``, ``shape_volume_mm3``, ``wavelet_aaa_mean``.
        """
        if feature_sets is None:
            feature_sets = list(FEATURE_GROUPS)

        out: dict = {}

        if "first_order" in feature_sets:
            for k, v in first_order_features(self.arr, self.mask).items():
                out[f"first_order_{k}"] = v

        if "glcm" in feature_sets:
            for k, v in glcm_features(self.arr, self.mask).items():
                out[f"glcm_{k}"] = v

        if "shape" in feature_sets:
            for k, v in shape_features(self.mask, self.spacing).items():
                out[f"shape_{k}"] = v

        if "wavelet" in feature_sets:
            for k, v in wavelet_features(self.arr, self.mask).items():
                out[k] = v  # already prefixed with "wavelet_"

        self._cache = out
        return out

    # ------------------------------------------------------------------
    def to_dataframe(self) -> pd.DataFrame:
        """Return features as a single-row :class:`pandas.DataFrame`.

        Calls :meth:`compute` if not already done.
        """
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "pandas is required for to_dataframe(); "
                "install with: pip install pandas"
            ) from exc

        feats = self._cache if self._cache is not None else self.compute()
        return pd.DataFrame([{"label": self.label, **feats}])

    # ------------------------------------------------------------------
    def save_csv(self, path: str | Path) -> Path:
        """Save features to a CSV file.

        Parameters
        ----------
        path:
            Destination file path.

        Returns
        -------
        Path
            Resolved path to the written file.
        """
        import csv as _csv

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        feats = self._cache if self._cache is not None else self.compute()
        row = {"label": self.label, **feats}

        with path.open("w", newline="") as fh:
            writer = _csv.DictWriter(fh, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)

        logger.info("Radiomics features saved to %s", path)
        return path
