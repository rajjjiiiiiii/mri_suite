"""
Shared, vectorised model fits used by several mapping modules.

These are the numerical kernels only: no clipping policy, no I/O.  Each caller
applies its own physical limits, so moving a module onto a kernel here does
not change its results.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

#: What a per-voxel fit may raise when the data cannot be fitted (no convergence,
#: singular matrix, non-finite input). Anything else is a bug and should surface.
#: ``numpy.linalg.LinAlgError`` is a ``ValueError``.
FIT_ERRORS: tuple[type[Exception], ...] = (ValueError, RuntimeError, ArithmeticError)


def warn_failed_fits(
    logger: logging.Logger, label: str, failed: ArrayLike, consequence: str
) -> int:
    """
    Log one warning with the number of voxels whose fit gave no valid result.

    ``failed`` holds one boolean per fitted voxel and ``consequence`` says what
    their maps hold (for example ``"their maps are 0"``).  Nothing is logged when
    no voxel failed.  Returns the number of failed voxels.
    """
    flags = np.asarray(failed, dtype=bool)
    n_failed = int(np.count_nonzero(flags))
    if n_failed:
        logger.warning(
            "%s: no valid fit in %d of %d voxels; %s.", label, n_failed, flags.size, consequence
        )
    return n_failed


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
    in phase, echo 2 opposed, echo 3 in phase, ...).  With the opposite order
    the result is PDFF = 0, silently; callers should run
    :func:`check_dixon_echo_timing` (field strength known) or
    :func:`check_dixon_echo_order` (from the data) first.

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


# ── echo-order checks for closed-form magnitude Dixon ─────────────────────────
#
# Closed-form magnitude Dixon reads echoes 0, 2, 4, ... (0-based) as in phase
# and echo 1 as opposed phase.  With the opposite order it computes
# PDFF = (OP - IP) / (2 OP) < 0 in fat-containing voxels, which callers clip to
# 0, so the result is silently PDFF = 0 everywhere.  These checks make that
# failure loud.

GAMMA_HZ_PER_T = 42.577478e6  # proton gyromagnetic ratio / 2π
FAT_MAIN_PEAK_PPM = -3.4  # methylene (CH2) peak relative to water

# Echo-phase error (cycles of the fat-water beat) tolerated without a warning.
# A phase error δ makes the opposed-phase echo |W - F·e^{i2πδ}| instead of
# |W - F|; at PDFF = 0.2 that biases PDFF by about -0.006 for δ = 0.05 and
# -0.025 for δ = 0.1.  Past 0.25 cycles an echo is closer to the *other*
# condition, i.e. the echo order is wrong, and that is an error.
DIXON_TIMING_WARN_CYCLES = 0.1
DIXON_TIMING_ERROR_CYCLES = 0.25


def fat_water_shift_hz(b0_T: float, ppm: float = FAT_MAIN_PEAK_PPM) -> float:
    """Fat main-peak frequency relative to water, in Hz (negative)."""
    return ppm * 1e-6 * GAMMA_HZ_PER_T * float(b0_T)


def check_dixon_echo_timing(
    te_s: np.ndarray,
    b0_T: float,
    *,
    warn_cycles: float = DIXON_TIMING_WARN_CYCLES,
) -> None:
    """
    Check echo times against in-phase / opposed-phase timing for closed-form
    magnitude Dixon (echo 0 in phase, echo 1 opposed, alternating).

    Fat (main peak at -3.4 ppm) and water are in phase when ``|Δf|·TE`` is an
    integer and opposed when it is a half-integer (Dixon WT, Radiology
    1984;153:189-194; Hamilton G et al., NMR Biomed 2011;24:784-790 for the
    fat spectrum).  The echoes the closed-form estimate uses (0, 2, 4, ... as
    in phase and 1 as opposed phase) are checked:

    * an echo more than 0.25 cycle from its assumed condition (i.e. nearer the
      opposite one): ``ValueError`` — the order is wrong (or ``b0_T`` is), and
      the closed form would silently return PDFF ≈ 0;
    * more than ``warn_cycles`` (default 0.1 cycle = 36°) off: ``UserWarning``
      — timing only approximately right, PDFF biased low by > ~0.02.
    """
    import warnings

    te_s = np.asarray(te_s, dtype=np.float64)
    df = abs(fat_water_shift_hz(b0_T))
    cycles = df * te_s
    used = sorted(set(range(0, te_s.size, 2)) | ({1} if te_s.size > 1 else set()))
    target = np.array([0.0 if k % 2 == 0 else 0.5 for k in used])
    frac = np.mod(cycles[used] - target, 1.0)
    err = np.minimum(frac, 1.0 - frac)  # cycles from the assumed condition
    if not np.any(err > min(warn_cycles, DIXON_TIMING_ERROR_CYCLES)):
        return

    def _desc(k, c):
        nearest = "in phase" if abs(c - np.round(c)) < 0.25 else "opposed phase"
        role = "in phase" if k % 2 == 0 else "opposed phase"
        return f"echo {k} (TE={te_s[k] * 1e3:.2f} ms): {c:.2f} cycles, nearest {nearest}, used as {role}"

    table = "; ".join(_desc(k, cycles[k]) for k in used)
    period_ms = 1e3 / df
    if np.any(err > DIXON_TIMING_ERROR_CYCLES):
        raise ValueError(
            "closed-form magnitude Dixon needs echoes alternating in phase / opposed "
            f"phase starting in phase; at b0_T={b0_T:g} T (fat-water period "
            f"{period_ms:.2f} ms, in phase at n·{period_ms:.2f} ms) the echo times do "
            f"not match: {table}.  With the wrong order PDFF comes out as 0.  Reorder "
            "the echoes, check b0_T, or use fit_pdff_magnitude_multipeak / "
            "fit_pdff_complex_multipeak, which accept any echo times."
        )
    warnings.warn(
        f"magnitude Dixon echo times are only approximately in/opposed phase at "
        f"b0_T={b0_T:g} T (fat-water period {period_ms:.2f} ms; up to "
        f"{float(err.max()):.2f} cycle off): {table}.  PDFF will be biased low; "
        "fit_pdff_magnitude_multipeak models the actual echo times.",
        UserWarning,
        stacklevel=3,
    )


def check_dixon_echo_order(
    data: np.ndarray,
    te_s: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    tol: float = 0.05,
) -> None:
    """
    Warn when magnitude data look like opposed phase / in phase order.

    Without the field strength the timing cannot be checked, but the data
    show it: with the assumed order echo 1 (opposed phase, |W - F|) is darker
    than the decay curve through echoes 0 and 2 (in phase, W + F) wherever
    there is fat, and with the reversed order it is brighter.  Echo 1 is
    compared with the linear interpolation of echoes 0 and 2 at its TE;
    voxels within ``tol`` of it (no fat, or noise) do not count.  If brighter
    voxels outnumber darker ones more than 2:1, are at least 1 % of the
    fittable voxels, and the excess is beyond noise (sign test at 3 sigma, so
    at least 10 voxels), a ``UserWarning`` is issued.
    """
    import warnings

    te_s = np.asarray(te_s, dtype=np.float64)
    if te_s.size < 3:
        return
    flat = np.asarray(data).reshape(-1, np.asarray(data).shape[-1])[:, :3].astype(np.float64)
    if mask is not None:
        flat = flat[np.asarray(mask, bool).ravel()]
    ok = np.all(np.isfinite(flat), axis=1) & np.all(flat > 0, axis=1)
    s = flat[ok]
    if s.shape[0] == 0 or te_s[2] == te_s[0]:
        return
    w = (te_s[1] - te_s[0]) / (te_s[2] - te_s[0])
    # linear (chord) interpolation: for a convex decay it lies above the curve,
    # so noise and decay push echo 1 towards "darker", never "brighter"
    expected = (1.0 - w) * s[:, 0] + w * s[:, 2]
    n_bright = int(np.sum(s[:, 1] > expected * (1.0 + tol)))
    n_dark = int(np.sum(s[:, 1] < expected * (1.0 - tol)))
    # 2:1 majority, at least 1 % of voxels, and beyond noise: a sign test
    # (bright vs dark equally likely without fat) at 3 sigma
    if (
        n_bright > 2 * n_dark
        and n_bright >= 0.01 * s.shape[0]
        and n_bright - n_dark > 3.0 * np.sqrt(n_bright + n_dark)
    ):
        warnings.warn(
            f"echo 1 is brighter than the in-phase decay through echoes 0 and 2 in "
            f"{n_bright} voxels and darker in {n_dark}: the echoes look like "
            "opposed phase / in phase order, but closed-form magnitude Dixon assumes "
            "echo 0 in phase, echo 1 opposed phase.  With that order PDFF comes out "
            "as 0.  Reorder the echoes or use fit_pdff_magnitude_multipeak.",
            UserWarning,
            stacklevel=3,
        )
