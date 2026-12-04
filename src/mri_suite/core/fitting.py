"""
Shared, vectorised model fits used by several mapping modules.

These are the numerical kernels only: no clipping policy, no I/O.  Each caller
applies its own physical limits, so moving a module onto a kernel here does
not change its results.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LogLinearFit:
    """Result of :func:`loglinear_r2star` for the voxels in ``index``."""

    index: np.ndarray      # flat voxel indices that were fitted
    log_s0: np.ndarray     # log signal at TE = 0
    r2star: np.ndarray     # R2* in 1/s (unclipped)
    resid_std: np.ndarray  # std of log-signal residuals (fit-quality proxy)


def loglinear_r2star(
    data: np.ndarray,
    te_s: np.ndarray,
    mask: np.ndarray | None = None,
) -> LogLinearFit:
    """
    Mono-exponential decay fit by ordinary least squares on log signal.

    Model: ``log S(TE) = log S0 - R2* * TE``, solved for every voxel at once
    with the pseudo-inverse of the design matrix ``[1, -TE]``.

    Parameters
    ----------
    data
        Signal, shape ``(..., n_echoes)``.
    te_s
        Echo times in **seconds** (length ``n_echoes``) -> R2* in 1/s.
    mask
        Boolean mask over the spatial axes; ``None`` fits every voxel.

    Only voxels inside ``mask`` whose echoes are all finite and positive are
    fitted (the same rule the per-voxel loops used); the others are absent from
    the result, so callers leave them at their fill value.
    """
    te_s = np.asarray(te_s, dtype=np.float64)
    n_echoes = te_s.size
    flat = np.asarray(data).reshape(-1, n_echoes).astype(np.float64, copy=False)
    sel = np.ones(flat.shape[0], bool) if mask is None else np.asarray(mask, bool).ravel()

    candidates = np.flatnonzero(sel)
    sig = flat[candidates]
    ok = np.all(np.isfinite(sig), axis=1) & np.all(sig > 0, axis=1)
    index = candidates[ok]
    log_sig = np.log(sig[ok])                              # (N, n_echoes)

    design = np.column_stack([np.ones(n_echoes), -te_s])   # (n_echoes, 2)
    coeffs = log_sig @ np.linalg.pinv(design).T            # (N, 2): [log S0, R2*]
    resid = log_sig - coeffs @ design.T
    return LogLinearFit(
        index=index,
        log_s0=coeffs[:, 0],
        r2star=coeffs[:, 1],
        resid_std=resid.std(axis=1),
    )
