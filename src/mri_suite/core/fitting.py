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

    index: np.ndarray  # flat voxel indices that were fitted
    log_s0: np.ndarray  # log signal at TE = 0
    r2star: np.ndarray  # R2* in 1/s (unclipped)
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

    Notes
    -----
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
    log_sig = np.log(sig[ok])  # (N, n_echoes)

    design = np.column_stack([np.ones(n_echoes), -te_s])  # (n_echoes, 2)
    coeffs = log_sig @ np.linalg.pinv(design).T  # (N, 2): [log S0, R2*]
    resid = log_sig - coeffs @ design.T
    return LogLinearFit(
        index=index,
        log_s0=coeffs[:, 0],
        r2star=coeffs[:, 1],
        resid_std=resid.std(axis=1),
    )


@dataclass(frozen=True)
class DixonAmplitudes:
    """Result of :func:`dixon_magnitude` for the voxels in ``index``."""

    index: np.ndarray  # flat voxel indices that were fitted
    in_phase: np.ndarray  # water + fat at TE = 0, from the in-phase echoes
    opposed_phase: np.ndarray  # measured opposed-phase echo (not decay-corrected)
    te_opposed_s: float  # its echo time, for the caller's R2* correction
    r2star: np.ndarray  # R2* in 1/s from the in-phase echoes (unclipped)


def dixon_magnitude(
    data: np.ndarray,
    te_s: np.ndarray,
    mask: np.ndarray | None = None,
) -> DixonAmplitudes:
    """
    In-phase and opposed-phase amplitudes for magnitude Dixon fat fraction.

    Echoes must alternate in-phase / opposed-phase, starting in phase (echo 1
    in phase, echo 2 opposed, echo 3 in phase, ...).

    * R2* comes from a log-linear fit to the **in-phase** echoes only, where
      fat and water add without interference; fitting all echoes would let the
      fat signal's in/opposed-phase oscillation bias R2*.
    * The in-phase amplitude is that fit's value at TE = 0.
    * The opposed-phase amplitude is the **measured** second echo.  Callers
      correct it for decay with their clipped R2*:
      ``op0 = opposed_phase * exp(r2star * te_opposed_s)``, and then
      ``PDFF = (in_phase - op0) / (2 * in_phase)``.

    Voxels need finite, positive in-phase echoes and a finite, non-negative
    opposed-phase echo; others are absent from the result.

    Parameters
    ----------
    data
        Magnitude signal, shape ``(..., n_echoes)`` with ``n_echoes >= 3``.
    te_s
        Echo times in seconds.
    mask
        Boolean mask over the spatial axes; ``None`` fits every voxel.
    """
    te_s = np.asarray(te_s, dtype=np.float64)
    n_echoes = te_s.size
    if n_echoes < 3:
        raise ValueError("magnitude Dixon needs at least 3 echoes (IP, OP, IP)")
    data = np.asarray(data)
    ip_fit = loglinear_r2star(data[..., 0::2], te_s[0::2], mask)
    op = data.reshape(-1, n_echoes)[ip_fit.index, 1].astype(np.float64)
    ok = np.isfinite(op) & (op >= 0)
    return DixonAmplitudes(
        index=ip_fit.index[ok],
        in_phase=np.exp(ip_fit.log_s0[ok]),
        opposed_phase=op[ok],
        te_opposed_s=float(te_s[1]),
        r2star=ip_fit.r2star[ok],
    )
