"""
pydce.util
==========
Utility functions for image processing and parameter handling.
"""

from __future__ import annotations

__all__ = [
    "otsu",
    "determine_contrast_timepoint",
    "dictmerge",
    "pad_to_size",
    "trim_direction_matrix",
    "downsample_by_ten",
]


from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # annotations only; pyplot is imported where it is used
    import matplotlib.pyplot as plt

# ============================================================================
# Array helpers
# ============================================================================

def pad_to_size(inp, osz: tuple, pad_scalar: bool = False) -> np.ndarray:
    """
    Broadcast or pad an array to the specified shape.

    Parameters
    ----------
    inp : scalar or np.ndarray
        Input value. If scalar and pad_scalar is False, returned unchanged.
    osz : tuple
        Target shape. Must differ from inp.shape by exactly one trailing dimension.
    pad_scalar : bool
        If True, treat scalar inp as a 0-D array and broadcast it.

    Returns
    -------
    out : np.ndarray or scalar

    Raises
    ------
    ValueError
        If inp cannot be broadcast to osz.
    """
    if np.isscalar(inp) and not pad_scalar:
        return inp
    if (len(osz) == len(inp.shape) + 1) and (osz[:-1] == inp.shape):
        return np.broadcast_to(inp[..., None], inp.shape + (osz[-1],))
    raise ValueError(
        f'Input array could not be broadcast from {inp.shape} to {osz}'
    )


def trim_direction_matrix(d) -> tuple:
    """
    Trim a flattened N-D direction matrix to (N-1)×(N-1).

    Useful when extracting a 3-D direction cosine matrix from a 4-D image header.

    Parameters
    ----------
    d : array-like
        Flat direction matrix of length N².

    Returns
    -------
    tuple
        Flat (N-1)² direction matrix.
    """
    ndim = int(np.sqrt(len(d)))
    return tuple(np.array(d).reshape(ndim, ndim)[:-1, :-1].flatten())


def downsample_by_ten(im: np.ndarray) -> np.ndarray:
    """
    Downsample an image by a factor of 10 in the x and y dimensions by averaging.

    Intended for downsampling QIBA phantom datasets.

    Parameters
    ----------
    im : np.ndarray
        Image array. First two dimensions are (x, y); any trailing dimensions
        are preserved unchanged.

    Returns
    -------
    out : np.ndarray
        Downsampled array of shape (x//10, y//10, ...).
    """
    osz = (int(im.shape[0] / 10), int(im.shape[1] / 10), *im.shape[2:])
    extra_dims = im.shape[2:]
    out = np.zeros(osz)
    for x in range(0, im.shape[0], 10):
        for y in range(0, im.shape[1], 10):
            out[x // 10, y // 10] = (
                im[x:x + 10, y:y + 10]
                .reshape(100, *extra_dims)
                .mean(axis=0)
            )
    return out


# ============================================================================
# Parameter dict merging
# ============================================================================

def dictmerge(a: dict, b: dict, path: list | None = None) -> dict:
    """
    Recursively merge dictionary b into a (in-place).

    Values in b override matching values in a.  Keys present only in b are
    added to a.

    Parameters
    ----------
    a : dict
        Destination dict (modified in-place).
    b : dict
        Source dict.
    path : list or None
        Internal recursion tracker; leave as None on initial call.

    Returns
    -------
    a : dict
        The merged dictionary.
    """
    if path is None:
        path = []
    for key in b:
        if key in a and isinstance(a[key], dict) and isinstance(b[key], dict):
            dictmerge(a[key], b[key], path + [key])
        else:
            a[key] = b[key]
    return a


# ============================================================================
# Contrast arrival detection
# ============================================================================

def otsu(im: np.ndarray, nbins: int = 32) -> float:
    """
    Otsu thresholding: find the intensity threshold that maximises
    inter-class variance.

    Parameters
    ----------
    im : np.ndarray
        Image array (any shape).
    nbins : int
        Number of histogram bins. Default 32.

    Returns
    -------
    threshold : float
        Scalar threshold value.
    """
    counts, edges = np.histogram(im, bins=nbins)
    # Use bin centres (not edges) for mean calculations
    centres = (edges[:-1] + edges[1:]) / 2.0
    p = counts / float(im.size)

    fom = np.zeros(nbins - 1)
    for i in range(nbins - 1):
        r1, r2 = np.arange(i + 1), np.arange(i + 1, nbins)
        n1, n2 = counts[r1].sum(), counts[r2].sum()
        if n1 == 0 or n2 == 0:
            continue
        m1 = np.sum(counts[r1] * centres[r1]) / n1
        m2 = np.sum(counts[r2] * centres[r2]) / n2
        w1, w2 = p[r1].sum(), p[r2].sum()
        fom[i] = w1 * w2 * (m1 - m2) ** 2

    tidx = int(np.argmax(fom))
    return float(centres[tidx])


def last_baseline_index(curve) -> int:
    """
    Index of the last pre-contrast (baseline) frame of a 1-D enhancement curve.

    Finds the steepest rise, then walks back while the frame-to-frame
    increase stays above max(10 % of that rise, 3 × the baseline noise).
    Noise is the MAD of the increments before the steepest rise, so a noisy
    baseline does not pull the index back to frame 0.  The result is always
    in [0, len(curve) − 2].
    """
    y = np.asarray(curve, dtype=float).ravel()
    if y.size < 2:
        return 0
    dy = np.diff(y)
    if not np.any(np.isfinite(dy)):
        return 0
    dy = np.where(np.isfinite(dy), dy, -np.inf)
    peak = int(np.argmax(dy))
    pre = dy[:peak][np.isfinite(dy[:peak])]
    noise = 1.4826 * np.median(np.abs(pre - np.median(pre))) if pre.size >= 3 else 0.0
    thresh = max(0.1 * dy[peak], 3.0 * noise)
    i = peak
    while i > 0 and dy[i - 1] > thresh:
        i -= 1
    # dy[i] is the first rising step: frame i is the last baseline frame
    return int(i)


def determine_contrast_timepoint(
    im: np.ndarray,
    mask: np.ndarray | None = None,
    plot: bool = False,
) -> tuple[int, plt.Figure | None, plt.Axes | None]:
    """
    Estimate the frame index at which contrast agent was injected.

    Computes the mean signal over high-intensity voxels (Otsu threshold)
    and finds the frame with the largest positive first derivative.

    Parameters
    ----------
    im : np.ndarray
        4-D image array (x, y, z, t).
    mask : np.ndarray or None
        Optional boolean spatial mask. When provided, mean is computed
        over masked voxels only, bypassing Otsu thresholding.
    plot : bool
        If True, return a figure showing the normalised mean curve and
        detected contrast timepoint.

    Returns
    -------
    idx : int
        Index of the last pre-contrast (baseline) frame, always ≥ 0.
    fig : matplotlib.Figure or None
    ax  : matplotlib.Axes or None
    """
    import matplotlib.pyplot as plt  # deferred: heavy, only needed for plotting
    if mask is not None:
        m = im[mask].mean(axis=0)
    else:
        a4 = im.mean(axis=3)
        t  = otsu(a4, nbins=36)
        idx_mask = np.where(a4 > t)
        m = im[idx_mask[0], idx_mask[1], idx_mask[2], :].mean(axis=0)

    mnorm = m - m[0]
    idx   = last_baseline_index(mnorm)

    fig = ax = None
    if plot:
        fig, ax = plt.subplots(figsize=(9, 6))
        ylim = (-0.1, 1.1)
        ax.plot(mnorm / mnorm.max(), lw=2)
        ax.plot(
            np.full(100, idx),
            np.linspace(*ylim, 100),
            'r--', alpha=0.5,
        )

    return idx, fig, ax
