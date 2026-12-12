"""
normalization.py — Intensity normalization of weighted images
=============================================================

Weighted images (T1w, T2w, FLAIR, ...) have arbitrary units: the same tissue
gives different values on different scanners, coils and sessions.  Before
radiomics, machine-learning segmentation or group comparison of such images,
put them on a common scale.  (Quantitative maps — T1, T2, ADC, PDFF — have
physical units and should *not* be normalized.)

Functions
---------
normalize_zscore
    (I − mean) / SD over a mask; ``robust=True`` uses median and MAD.
normalize_percentile
    Map two percentiles of a mask to 0 and 1.
normalize_reference
    Divide by the median (or mean) of a reference tissue (normal-appearing
    white matter, muscle, CSF, ...).  The usual choice for ratios such as rCBV
    or signal-intensity ratios.
normalize_whitestripe
    WhiteStripe (Shinohara 2014): z-score against a narrow band of normal-
    appearing white matter found from the histogram — no segmentation needed.
fit_nyul_landmarks / apply_nyul
    Nyúl–Udupa histogram standardization: learn percentile landmarks on a
    training cohort, then map each new image piecewise-linearly onto them.

Which one to use
----------------
* Brain T1w/T2w/FLAIR, one image at a time: :func:`normalize_whitestripe`.
  It does not depend on how much lesion, CSF or atrophy is in the mask, which
  shifts the mean and SD a plain z-score uses.
* A cohort from several scanners that must match tissue by tissue:
  :func:`fit_nyul_landmarks` on training images, then :func:`apply_nyul`.
  It corrects nonlinear (not only scale and offset) intensity differences.
* A tissue you trust in every image (contralateral NAWM, muscle):
  :func:`normalize_reference`.
* Outside the brain or as a simple baseline: :func:`normalize_zscore`
  (``robust=True``) or :func:`normalize_percentile`.

Run N4 bias-field correction first: every method here assumes one tissue has
one intensity across the image.

Every function takes a NIfTI path or array and a mask (path or array), returns
a dict with the normalized array and the parameters used, and with ``outdir``
writes ``<stem>_<method>.nii.gz`` with those parameters in the sidecar.

References
----------
Shinohara RT, Sweeney EM, Goldsmith J, et al. (2014).  Statistical
    normalization techniques for magnetic resonance imaging.  NeuroImage Clin
    6:9-19.
Nyúl LG, Udupa JK, Zhang X (2000).  New variants of a method of MRI scale
    standardization.  IEEE Trans Med Imaging 19(2):143-150.
Reinhold JC, Dewey BE, Carass A, Prince JL (2019).  Evaluating the impact of
    intensity normalization on MR image synthesis.  Proc SPIE 10949:109493H.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mri_suite.core.io import load_image, save_nifti

logger = logging.getLogger(__name__)

__all__ = [
    "normalize_zscore",
    "normalize_percentile",
    "normalize_reference",
    "normalize_whitestripe",
    "fit_nyul_landmarks",
    "apply_nyul",
]

#: Default Nyúl landmarks: 1st and 99th percentiles plus the deciles.
NYUL_PERCENTILES = (1.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 99.0)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _load(image, mask) -> tuple[np.ndarray, np.ndarray]:
    data = load_image(image, dtype=np.float64)
    if mask is None:
        m = np.isfinite(data) & (data != 0)
    else:
        m = load_image(mask, dtype=None)
        m = np.asarray(m) != 0
        if m.shape != data.shape[: m.ndim]:
            raise ValueError(f"mask shape {m.shape} does not match image {data.shape}")
        if m.ndim < data.ndim:
            m = np.broadcast_to(m[..., None], data.shape)
        m = m & np.isfinite(data)
    if m.sum() < 10:
        raise ValueError("mask has fewer than 10 voxels with finite values")
    return data, m


def _finish(image, out: np.ndarray, outdir, tag: str, params: dict) -> dict[str, Any]:
    result: dict[str, Any] = {"normalized": out.astype(np.float32), **params}
    if outdir is not None:
        if not isinstance(image, (str, Path)):
            raise ValueError("outdir needs image to be a file path (for its geometry)")
        name = Path(image).name
        stem = name[:-7] if name.endswith(".nii.gz") else Path(name).stem
        path = Path(outdir) / f"{stem}_{tag}.nii.gz"
        sidecar = {"IntensityNormalization": tag}
        sidecar.update({k: v for k, v in params.items() if not isinstance(v, np.ndarray)})
        save_nifti(result["normalized"], path, reference=image, sidecar=sidecar)
        result["normalized_path"] = str(path)
    return result


# ---------------------------------------------------------------------------
# simple scalings
# ---------------------------------------------------------------------------


def normalize_zscore(
    image: str | Path | np.ndarray,
    mask: str | Path | np.ndarray | None = None,
    robust: bool = False,
    outdir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Z-score: (I − centre) / scale, with both taken over the mask.

    Parameters
    ----------
    image : path or array
    mask : path or array, optional
        Voxels that define the statistics (default: all nonzero voxels).  The
        whole image is transformed.
    robust : bool
        Use median and 1.4826 × MAD (equal to the SD for Gaussian data), so a
        lesion or bright vessel in the mask does not shift the result.
    outdir : optional
        Write ``<stem>_zscore.nii.gz``.

    Returns
    -------
    dict
        ``normalized``, ``center``, ``scale``, ``normalized_path``.
    """
    data, m = _load(image, mask)
    v = data[m]
    if robust:
        center = float(np.median(v))
        scale = float(1.4826 * np.median(np.abs(v - center)))
    else:
        center, scale = float(v.mean()), float(v.std())
    if not scale > 0:
        raise ValueError("intensities in the mask have zero spread")
    return _finish(
        image,
        (data - center) / scale,
        outdir,
        "zscore",
        {"center": center, "scale": scale, "robust": robust},
    )


def normalize_percentile(
    image: str | Path | np.ndarray,
    mask: str | Path | np.ndarray | None = None,
    lower: float = 1.0,
    upper: float = 99.0,
    clip: bool = False,
    outdir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Linear map of the ``lower`` and ``upper`` percentiles (over the mask) to 0 and 1.

    Parameters
    ----------
    lower, upper : float
        Percentiles in [0, 100]; the defaults ignore the extreme 1 % at each end.
    clip : bool
        Clip the output to [0, 1].
    outdir : optional
        Write ``<stem>_percentile.nii.gz``.

    Returns
    -------
    dict
        ``normalized``, ``low``, ``high`` (intensities at the two percentiles).
    """
    if not 0 <= lower < upper <= 100:
        raise ValueError("need 0 ≤ lower < upper ≤ 100")
    data, m = _load(image, mask)
    low, high = (float(x) for x in np.percentile(data[m], [lower, upper]))
    if not high > low:
        raise ValueError("intensities in the mask have zero spread")
    out = (data - low) / (high - low)
    if clip:
        out = np.clip(out, 0.0, 1.0)
    return _finish(
        image, out, outdir, "percentile", {"low": low, "high": high, "lower": lower, "upper": upper}
    )


def normalize_reference(
    image: str | Path | np.ndarray,
    reference_mask: str | Path | np.ndarray,
    statistic: str = "median",
    outdir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Divide by the median (or mean) intensity of a reference tissue.

    The result is a signal-intensity ratio: 1 in the reference tissue.  It
    removes scanner gain but not an offset, so use it on images whose zero is
    meaningful (magnitude images, not already-shifted ones).

    Parameters
    ----------
    reference_mask : path or array
        e.g. normal-appearing white matter, contralateral tissue, muscle.
    statistic : {"median", "mean"}
    outdir : optional
        Write ``<stem>_refnorm.nii.gz``.

    Returns
    -------
    dict
        ``normalized``, ``reference_value``.
    """
    if statistic not in ("median", "mean"):
        raise ValueError("statistic must be 'median' or 'mean'")
    data, m = _load(image, reference_mask)
    ref = float(np.median(data[m]) if statistic == "median" else data[m].mean())
    if not ref > 0:
        raise ValueError(f"reference {statistic} is {ref:g}; need a positive value")
    return _finish(
        image, data / ref, outdir, "refnorm", {"reference_value": ref, "statistic": statistic}
    )


# ---------------------------------------------------------------------------
# WhiteStripe
# ---------------------------------------------------------------------------


def _smoothed_histogram(v: np.ndarray, nbins: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    from scipy.ndimage import gaussian_filter1d

    lo, hi = np.percentile(v, [0.1, 99.9])
    counts, edges = np.histogram(v, bins=nbins, range=(lo, hi))
    centres = (edges[:-1] + edges[1:]) / 2
    # bandwidth: Silverman's rule, in bins
    iqr = np.subtract(*np.percentile(v, [75, 25]))
    h = 0.9 * min(v.std(), iqr / 1.34) * v.size ** (-0.2)
    return centres, gaussian_filter1d(counts.astype(float), max(h / (centres[1] - centres[0]), 1.0))


def normalize_whitestripe(
    image: str | Path | np.ndarray,
    mask: str | Path | np.ndarray | None = None,
    contrast: str = "T1",
    width: float = 0.05,
    outdir: str | Path | None = None,
) -> dict[str, Any]:
    """
    WhiteStripe normalization (Shinohara et al. 2014).

    The white-matter peak of the brain histogram is found automatically: the
    highest-intensity peak on T1w (WM is brightest), the largest peak on T2w
    and FLAIR (WM is the most common tissue).  The "white stripe" is the voxels
    whose intensity quantile lies within ``width`` of that peak's quantile;
    the image is then z-scored with the stripe's mean and SD, so normal-
    appearing WM has mean 0 and SD 1 in every image.

    Parameters
    ----------
    image : path or array
        A bias-corrected brain image.
    mask : path or array, optional
        Brain mask (skull-stripped).  Default: all nonzero voxels — fine for an
        already skull-stripped image; otherwise pass a brain mask, or the
        scalp's fat peak can be taken for WM.
    contrast : {"T1", "T2", "FLAIR", "PD"}
        "T1": last peak; the others: largest peak.
    width : float
        Half-width of the stripe in quantile units (0.05 → a band holding about
        10 % of the brain voxels around the peak).
    outdir : optional
        Write ``<stem>_whitestripe.nii.gz``.

    Returns
    -------
    dict
        ``normalized``, ``center``, ``scale`` (stripe mean and SD), ``peak``
        (WM peak intensity), ``stripe_mask`` (bool array), ``normalized_path``.
    """
    from scipy.signal import find_peaks

    c = contrast.upper()
    if c not in ("T1", "T2", "FLAIR", "PD"):
        raise ValueError("contrast must be 'T1', 'T2', 'FLAIR' or 'PD'")
    if not 0 < width < 0.5:
        raise ValueError("width must be in (0, 0.5)")
    data, m = _load(image, mask)
    v = data[m]
    x, y = _smoothed_histogram(v)
    peaks, _ = find_peaks(y, prominence=0.05 * y.max())
    if peaks.size == 0:
        peaks = np.array([int(np.argmax(y))])
    if c == "T1":
        # last peak, ignoring the bright tail above the 99th percentile
        tail = np.percentile(v, 99)
        cand = peaks[x[peaks] < tail]
        pk = int(cand[-1] if cand.size else peaks[-1])
    else:
        pk = int(peaks[np.argmax(y[peaks])])
    peak = float(x[pk])
    q = float(np.mean(v < peak))
    lo, hi = np.quantile(v, [max(q - width, 0.0), min(q + width, 1.0)])
    stripe = m & (data >= lo) & (data <= hi)
    s = data[stripe]
    center, scale = float(s.mean()), float(s.std())
    if not scale > 0:
        raise ValueError("white stripe has zero spread")
    result = _finish(
        image,
        (data - center) / scale,
        outdir,
        "whitestripe",
        {"center": center, "scale": scale, "peak": peak, "contrast": c, "width": width},
    )
    result["stripe_mask"] = stripe
    return result


# ---------------------------------------------------------------------------
# Nyúl–Udupa
# ---------------------------------------------------------------------------


def _landmarks(v: np.ndarray, percentiles: Sequence[float] | np.ndarray) -> np.ndarray:
    return np.asarray(np.percentile(v, percentiles))


def fit_nyul_landmarks(
    images: Sequence[str | Path | np.ndarray],
    masks: Sequence[str | Path | np.ndarray | None] | None = None,
    percentiles: Sequence[float] = NYUL_PERCENTILES,
    standard_range: tuple[float, float] = (0.0, 100.0),
) -> dict[str, Any]:
    """
    Learn the standard histogram landmarks for Nyúl–Udupa standardization.

    Each training image's first and last percentile are mapped linearly onto
    ``standard_range``; the standard landmarks are the mean mapped positions of
    every percentile across the images (Nyúl et al. 2000).

    Parameters
    ----------
    images : sequence of paths or arrays
        Training images of one contrast, ideally from every scanner/protocol
        the model will see.
    masks : sequence, optional
        One mask per image (e.g. brain masks); default nonzero voxels.
    percentiles : sequence of float
        Increasing, in [0, 100]; the first and last set the range.  The
        default is the 1st and 99th percentiles plus the deciles.
    standard_range : (low, high)
        Output intensities of the first and last landmarks.

    Returns
    -------
    dict (JSON-serialisable; save it with the model)
        ``percentiles``, ``landmarks`` (standard scale), ``standard_range``,
        ``n_images``.
    """
    pct = np.asarray(percentiles, dtype=float)
    if pct.ndim != 1 or pct.size < 3 or np.any(np.diff(pct) <= 0) or pct[0] < 0 or pct[-1] > 100:
        raise ValueError("percentiles must be ≥ 3 increasing values in [0, 100]")
    if len(images) < 1:
        raise ValueError("need at least one training image")
    masks = [None] * len(images) if masks is None else list(masks)
    if len(masks) != len(images):
        raise ValueError("give one mask per image")
    s1, s2 = (float(x) for x in standard_range)
    if not s2 > s1:
        raise ValueError("standard_range must be increasing")
    mapped = []
    for img, msk in zip(images, masks):
        data, m = _load(img, msk)
        lm = _landmarks(data[m], pct)
        if not lm[-1] > lm[0]:
            raise ValueError("a training image has zero intensity spread in its mask")
        mapped.append(s1 + (lm - lm[0]) / (lm[-1] - lm[0]) * (s2 - s1))
    standard = np.mean(mapped, axis=0)
    return {
        "percentiles": pct.tolist(),
        "landmarks": standard.tolist(),
        "standard_range": [s1, s2],
        "n_images": len(images),
    }


def apply_nyul(
    image: str | Path | np.ndarray,
    landmarks: dict[str, Any],
    mask: str | Path | np.ndarray | None = None,
    outdir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Map an image onto the standard scale learned by :func:`fit_nyul_landmarks`.

    The image's own percentile landmarks (over ``mask``) are mapped piecewise-
    linearly onto the standard landmarks; intensities beyond the first and
    last landmarks follow the end segments' slopes.

    Parameters
    ----------
    landmarks : dict
        Output of :func:`fit_nyul_landmarks` (or the same dict read from JSON).
    mask : path or array, optional
        Where to measure the image's landmarks; the whole image is mapped.
    outdir : optional
        Write ``<stem>_nyul.nii.gz``.

    Returns
    -------
    dict
        ``normalized``, ``image_landmarks``, ``normalized_path``.
    """
    pct = np.asarray(landmarks["percentiles"], dtype=float)
    std = np.asarray(landmarks["landmarks"], dtype=float)
    if pct.shape != std.shape:
        raise ValueError("landmarks dict is inconsistent (percentiles vs landmarks)")
    data, m = _load(image, mask)
    lm = _landmarks(data[m], pct)
    # strictly increasing image landmarks are needed for interpolation; ties
    # occur only on images with large uniform regions
    lm = np.maximum.accumulate(lm + np.arange(lm.size) * 1e-9 * max(abs(lm[-1]), 1.0))
    out = np.interp(data, lm, std)
    lo_slope = (std[1] - std[0]) / (lm[1] - lm[0])
    hi_slope = (std[-1] - std[-2]) / (lm[-1] - lm[-2])
    out = np.where(data < lm[0], std[0] + (data - lm[0]) * lo_slope, out)
    out = np.where(data > lm[-1], std[-1] + (data - lm[-1]) * hi_slope, out)
    return _finish(image, out, outdir, "nyul", {"image_landmarks": lm.tolist()})
