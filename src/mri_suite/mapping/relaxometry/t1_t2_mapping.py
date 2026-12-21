"""
MRI Relaxometry — Unified T1 & T2 Mapping
==========================================
Pixel-wise fitting for nine acquisition models across T1 and T2/T2*.

T1 Models
---------
  Tag   | Equation
  ------|------------------------------------------------------------
  ir4   | |a(1 - b·exp(-TI/T1))| + c        (4-param magnitude IR)
  ir2   | |M0(1 - 2·exp(-TI/T1))|           (2-param ideal IR)
  sr    | M0(1 - exp(-TS/T1))               (Saturation Recovery)
  vfa   | Ernst equation, fixed TR           (Variable Flip Angle)
  ll    | |A - B·exp(-TI*/T1*)|, corrected  (Look-Locker / MOLLI)

T2 / T2* Models
---------------
  Tag   | Equation
  ------|------------------------------------------------------------
  t2se  | M0·exp(-TE/T2)                    (Single-exp SE / MSE)
  t2me  | Σ_k f_k·exp(-TE/T2_k)            (Multi-exp NNLS)
  t2s   | M0·exp(-TE/T2*) + C              (T2* GRE, optional offset)
  t2p   | M0·exp(-TPrep/T2)               (T2-prep / bSSFP)

All fitters return zeros on failure (no fallback cascade).

Quick start
-----------
    from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t1, calculate_t2

    # T1 — 4-param inversion recovery
    out = calculate_t1("sub01_IR.nii.gz", "ir4",
                       acq_params={"ti": [100, 500, 1000, 2000, 3000]})

    # T2 — single-exponential spin-echo
    out = calculate_t2("sub01_MSE.nii.gz", "t2se",
                       acq_params={"te": [10, 30, 60, 90, 120]})

    # T2 — multi-exponential NNLS
    out = calculate_t2("sub01_MSE.nii.gz", "t2me",
                       acq_params={"te": [10, 20, 30, ..., 320],
                                   "t2_grid": np.logspace(1, 3, 60)})

    # Diagnostic overlay
    from mri_suite.mapping.relaxometry.t1_t2_mapping import check_fit
    check_fit(out, x=64, y=80, z=5)
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit, nnls

from mri_suite.core.batch_fit import CHUNK_ROWS as _BATCH_ROWS
from mri_suite.core.batch_fit import (
    SOLVERS,  # noqa: F401  (re-exported)
    batch_least_squares,
)
from mri_suite.core.batch_fit import check_solver as _check_solver
from mri_suite.core.fitting import warn_failed_fits
from mri_suite.core.io import load_ants, save_nifti
from mri_suite.core.parallel import map_voxels

logger = logging.getLogger(__name__)

# ============================================================================
# ModelSpec — shared dataclass for T1 and T2 models
# ============================================================================
__all__ = [
    "calculate_t1",
    "calculate_t2",
    "calculate_t1rho",
    "calculate_t2rho",
    "check_fit",
]


@dataclass
class ModelSpec:
    """
    Self-contained description of a relaxometry model.

    fit_fn replaces curve_fit for models (e.g. NNLS) that need a
    custom solver.  When fit_fn is None, the generic curve_fit path
    is used with func / bounds / p0_fn.
    """

    name: str
    tag: str
    param_type: str  # 't1' or 't2'
    n_params: int  # free parameters (0 = variable, e.g. NNLS)
    primary_index: int  # index of T1 or T2 in popt (-1 for NNLS)
    func: Callable | None  # forward model f(x, *params)
    bounds: tuple | None  # ([lo], [hi]) for curve_fit
    p0_fn: Callable | None  # (x, signal) -> list[float]
    x_label: str  # e.g. "Echo Time TE (ms)"
    y_label: str = "Signal (a.u.)"
    correction_fn: Callable | None = None  # post-fit correction (e.g. LL)
    fit_fn: Callable | None = None  # custom solver replaces curve_fit
    # optional second start (x, signal) -> list[float]; see _fit_pixel
    restart_p0_fn: Callable | None = None

    def require_func(self) -> Callable:
        """The forward model; models fitted by a custom solver (NNLS) have none."""
        if self.func is None:
            raise ValueError(f"model {self.name!r} has no forward function (func is None)")
        return self.func

    def require_p0_fn(self) -> Callable:
        """The start-value function; models fitted by a custom solver have none."""
        if self.p0_fn is None:
            raise ValueError(f"model {self.name!r} has no start-value function (p0_fn is None)")
        return self.p0_fn


# ============================================================================
# ── T1 MODELS ────────────────────────────────────────────────────────────────
# ============================================================================

# ----------------------------------------------------------------------------
# Polarity-restoration grid start for magnitude inversion-recovery models
#
# Barral JK, Gudmundson E, Stikov N, Etezadi-Amoli M, Stoica P, Nishimura DG.
# A robust methodology for in vivo T1 mapping.  Magn Reson Med 2010;64:1057-67.
#
# A magnitude IR curve |A - B·exp(-TI/T1)| is the absolute value of a signed
# curve that is negative before its null and positive after it.  For each
# candidate null position (signs flipped on the first k samples) and each T1
# on a log grid, A and B follow from linear least squares; the best
# (k, T1, A, B) is a start that is already in the right basin, which the
# data-driven default start is not always (e.g. when a TI falls near the
# null, the curve has two plausible polarity patterns).
# ----------------------------------------------------------------------------

_IR_T1_GRID = np.geomspace(10.0, 10_000.0, 200)


def _ir_polarity_grid(ti, sig, fixed_ratio: float | None = None):
    """
    Best signed fit ``A - B·exp(-TI/T1)`` to ``sig`` with restored polarity.

    Returns ``(A, B, T1)``; with ``fixed_ratio`` the model is
    ``A·(1 - fixed_ratio·exp(-TI/T1))`` and ``B = fixed_ratio·A``.
    """
    ti = np.asarray(ti, dtype=np.float64)
    sig = np.abs(np.asarray(sig, dtype=np.float64))
    order = np.argsort(ti)
    ti, sig = ti[order], sig[order]
    n = ti.size
    e = np.exp(-ti[None, :] / _IR_T1_GRID[:, None])  # (n_t1, n)
    # sign patterns: first k samples negative, k = 0..n
    signs = np.where(np.arange(n)[None, :] < np.arange(n + 1)[:, None], -1.0, 1.0)
    y = signs * sig  # (n_k, n)
    if fixed_ratio is not None:
        g = 1.0 - fixed_ratio * e  # (n_t1, n)
        gg = np.sum(g * g, axis=1)  # (n_t1,)
        yg = np.einsum("kn,jn->kj", y, g)  # (n_k, n_t1)
        a = np.maximum(yg / np.maximum(gg, 1e-300), 0.0)
        sse = np.sum(y * y, axis=1)[:, None] - 2 * a * yg + a * a * gg[None, :]
        k, j = np.unravel_index(np.argmin(sse), sse.shape)
        return float(a[k, j]), float(fixed_ratio * a[k, j]), float(_IR_T1_GRID[j])
    # unconstrained 2x2 normal equations for y ≈ A - B·e, every (k, T1)
    s1, se, see = float(n), e.sum(axis=1), np.sum(e * e, axis=1)  # (n_t1,)
    sy = y.sum(axis=1)[:, None]  # (n_k, 1)
    sye = np.einsum("kn,jn->kj", y, e)  # (n_k, n_t1)
    det = s1 * see - se * se
    ok = det > 1e-12 * s1 * np.maximum(see, 1e-300)
    det = np.where(ok, det, 1.0)
    A = (see * sy - se * sye) / det
    B = (se * sy - s1 * sye) / det
    # a start only: clamp to A, B >= 0 and score the clamped pair exactly
    A, B = np.maximum(A, 0.0), np.maximum(B, 0.0)
    yy = np.sum(y * y, axis=1)[:, None]
    sse = yy - 2 * A * sy + 2 * B * sye + A * A * s1 - 2 * A * B * se + B * B * see
    sse = np.where(ok[None, :], sse, np.inf)
    k, jj = np.unravel_index(np.argmin(sse), sse.shape)
    return float(A[k, jj]), float(B[k, jj]), float(_IR_T1_GRID[jj])


# ----------------------------------------------------------------------------
# IR-4param:  |a(1 - b·exp(-TI/T1))| + c
# ----------------------------------------------------------------------------


def _ir4_func(ti, a, b, c, t1):
    return np.abs(a * (1.0 - b * np.exp(-ti / t1))) + c


def _ir4_p0(ti, sig):
    return [float(np.max(sig)), 2.0, float(np.min(sig)), 1000.0]


def _ir4_restart_p0(ti, sig):
    A, B, t1 = _ir_polarity_grid(ti, sig)
    b = B / A if A > 0 else 2.0
    return [A, b, 0.0, t1]


IR4 = ModelSpec(
    name="IR 4-param (magnitude + offset)",
    tag="ir4",
    param_type="t1",
    n_params=4,
    primary_index=3,
    func=_ir4_func,
    bounds=([0.0, 1.0, 0.0, 1.0], [np.inf, 2.0, np.inf, np.inf]),
    p0_fn=_ir4_p0,
    x_label="Inversion Time TI (ms)",
    restart_p0_fn=_ir4_restart_p0,
)

# ----------------------------------------------------------------------------
# IR-2param:  |M0(1 - 2·exp(-TI/T1))|
# ----------------------------------------------------------------------------


def _ir2_func(ti, m0, t1):
    return np.abs(m0 * (1.0 - 2.0 * np.exp(-ti / t1)))


def _ir2_p0(ti, sig):
    return [float(np.max(sig)), 1000.0]


def _ir2_restart_p0(ti, sig):
    A, _, t1 = _ir_polarity_grid(ti, sig, fixed_ratio=2.0)
    return [A, t1]


IR2 = ModelSpec(
    name="IR 2-param (magnitude, ideal inversion)",
    tag="ir2",
    param_type="t1",
    n_params=2,
    primary_index=1,
    func=_ir2_func,
    bounds=([0.0, 1.0], [np.inf, np.inf]),
    p0_fn=_ir2_p0,
    x_label="Inversion Time TI (ms)",
    restart_p0_fn=_ir2_restart_p0,
)

# ----------------------------------------------------------------------------
# Saturation Recovery:  M0(1 - exp(-TS/T1))
# ----------------------------------------------------------------------------


def _sr_func(ts, m0, t1):
    return m0 * (1.0 - np.exp(-ts / t1))


def _sr_p0(ts, sig):
    return [float(np.max(sig)), 1000.0]


SR = ModelSpec(
    name="Saturation Recovery",
    tag="sr",
    param_type="t1",
    n_params=2,
    primary_index=1,
    func=_sr_func,
    bounds=([0.0, 1.0], [np.inf, np.inf]),
    p0_fn=_sr_p0,
    x_label="Saturation Time TS (ms)",
)

# ----------------------------------------------------------------------------
# Variable Flip Angle (VFA / SPGR) — TR baked into closure
# ----------------------------------------------------------------------------


def _make_vfa_func(tr_ms: float) -> Callable:
    def _f(alpha_rad, m0, t1):
        e1 = np.exp(-tr_ms / t1)
        return m0 * np.sin(alpha_rad) * (1.0 - e1) / (1.0 - np.cos(alpha_rad) * e1)

    return _f


def _vfa_p0(alpha_rad, sig):
    return [float(np.max(sig)), 1000.0]


def _build_vfa_spec(tr_ms: float) -> ModelSpec:
    return ModelSpec(
        name=f"Variable Flip Angle (VFA/SPGR, TR={tr_ms:.1f} ms)",
        tag="vfa",
        param_type="t1",
        n_params=2,
        primary_index=1,
        func=_make_vfa_func(tr_ms),
        bounds=([0.0, 1.0], [np.inf, np.inf]),
        p0_fn=_vfa_p0,
        x_label="Flip Angle α (rad)",
    )


# ----------------------------------------------------------------------------
# Look-Locker / MOLLI:  |A - B·exp(-TI*/T1*)|  → T1 = T1*(B/A - 1)
# ----------------------------------------------------------------------------


def _ll_func(ti_star, A, B, t1_star):
    return np.abs(A - B * np.exp(-ti_star / t1_star))


def _ll_p0(ti_star, sig):
    return [float(np.max(sig)), 2.0 * float(np.max(sig)), 1000.0]


def _ll_restart_p0(ti_star, sig):
    A, B, t1s = _ir_polarity_grid(ti_star, sig)
    return [A, B, t1s]


def _ll_correction(popt: np.ndarray) -> float:
    A, B, t1_star = popt
    if A <= 0 or (B / A) <= 1.0:
        return 0.0
    return float(t1_star * (B / A - 1.0))


LL = ModelSpec(
    name="Look-Locker / MOLLI",
    tag="ll",
    param_type="t1",
    n_params=3,
    primary_index=2,
    func=_ll_func,
    bounds=([0.0, 0.0, 1.0], [np.inf, np.inf, np.inf]),
    p0_fn=_ll_p0,
    x_label="Apparent Inversion Time TI* (ms)",
    restart_p0_fn=_ll_restart_p0,
    correction_fn=_ll_correction,
)


# ============================================================================
# ── T2 / T2* MODELS ──────────────────────────────────────────────────────────
# ============================================================================

# ----------------------------------------------------------------------------
# T2-SE (single exponential):  M0·exp(-TE/T2)
#
# Use for spin-echo or multi-echo SE acquisitions with a single T2 component.
# Lower bound on T2 set to 1 ms; typical brain T2 ~ 50–120 ms.
# ----------------------------------------------------------------------------


def _t2se_func(te, m0, t2):
    return m0 * np.exp(-te / t2)


def _t2se_p0(te, sig):
    return [float(np.max(sig)), 80.0]


T2SE = ModelSpec(
    name="T2 Single-Exponential (SE/MSE)",
    tag="t2se",
    param_type="t2",
    n_params=2,
    primary_index=1,
    func=_t2se_func,
    bounds=([0.0, 1.0], [np.inf, np.inf]),
    p0_fn=_t2se_p0,
    x_label="Echo Time TE (ms)",
)

# ----------------------------------------------------------------------------
# T2* (GRE mono-exponential with optional constant offset):
#   S(TE) = M0·exp(-TE/T2*) + C
#
# The offset C absorbs Rician noise floor in magnitude GRE data.
# T2* in brain: ~20–50 ms at 3T; set upper bound conservatively at 500 ms.
# ----------------------------------------------------------------------------


def _t2s_func(te, m0, t2s, c):
    return m0 * np.exp(-te / t2s) + c


def _t2s_p0(te, sig):
    return [float(np.max(sig)), 30.0, float(np.min(sig))]


T2STAR = ModelSpec(
    name="T2* GRE (mono-exponential + offset)",
    tag="t2s",
    param_type="t2",
    n_params=3,
    primary_index=1,
    func=_t2s_func,
    bounds=([0.0, 1.0, 0.0], [np.inf, 500.0, np.inf]),
    p0_fn=_t2s_p0,
    x_label="Echo Time TE (ms)",
)

# ----------------------------------------------------------------------------
# T2-prep / bSSFP:  M0·exp(-TPrep/T2)
#
# Identical functional form to T2SE but acquired with a T2-preparation
# module (e.g. before a bSSFP readout).  Separate tag for clean file naming
# and distinct T2 range (tighter bounds appropriate for cardiac / brain bSSFP).
# ----------------------------------------------------------------------------


def _t2p_func(tprep, m0, t2):
    return m0 * np.exp(-tprep / t2)


def _t2p_p0(tprep, sig):
    return [float(np.max(sig)), 80.0]


T2PREP = ModelSpec(
    name="T2-prep / bSSFP",
    tag="t2p",
    param_type="t2",
    n_params=2,
    primary_index=1,
    func=_t2p_func,
    bounds=([0.0, 1.0], [np.inf, 500.0]),
    p0_fn=_t2p_p0,
    x_label="T2-prep Duration TPrep (ms)",
)

# ----------------------------------------------------------------------------
# Multi-echo T2 (NNLS):  S(TE) = Σ_k f_k · exp(-TE / T2_k)
#
# Non-negative least squares over a fixed T2 grid (default 40-point
# log-spaced 1–2000 ms).  Returns the full spectrum f_k plus summary
# statistics: mean T2 (geometric-mean of spectrum), myelin water fraction
# (MWF = integral over T2 < mwf_cutoff_ms), and intra/extracellular water
# fraction (IEWF = integral over mwf_cutoff_ms ≤ T2 < iewf_cutoff_ms).
#
# acq_params keys:
#   te             : list of echo times (ms)
#   t2_grid        : (optional) 1-D array of T2 values to solve over (ms)
#   mwf_cutoff_ms  : (optional) upper T2 for myelin water component (default 40 ms)
#   iewf_cutoff_ms : (optional) upper T2 for IE water component (default 200 ms)
#
# primary_index = -1 signals the custom fit_fn path; mean T2 is stored
# separately in the output dict as 't2' (not inside popt).
# ----------------------------------------------------------------------------

_NNLS_DEFAULT_GRID = np.logspace(np.log10(1.0), np.log10(2000.0), 40)


def _build_nnls_basis(te: np.ndarray, t2_grid: np.ndarray) -> np.ndarray:
    """Return decay basis matrix A of shape (n_te, n_t2)."""
    return np.exp(-te[:, None] / t2_grid[None, :])  # (n_te, n_t2)


def _nnls_fit_pixel(
    te: np.ndarray,
    signal: np.ndarray,
    A: np.ndarray,
    t2_grid: np.ndarray,
    mwf_cutoff: float,
    iewf_cutoff: float,
) -> dict:
    """
    NNLS fit for one voxel.

    Returns a dict with keys:
        spectrum  : (n_t2,)  fitted amplitudes f_k
        mean_t2   : geometric mean T2 (ms)
        mwf       : myelin water fraction
        iewf      : intra/extracellular water fraction
        m0        : total signal (sum of spectrum)
    """
    spectrum, _ = nnls(A, signal)
    total = spectrum.sum()

    if total <= 0:
        return {"spectrum": spectrum, "mean_t2": 0.0, "mwf": 0.0, "iewf": 0.0, "m0": 0.0}

    f = spectrum / total  # normalised fractions

    # Geometric mean T2 (avoids bias from long-T2 tails)
    log_t2_mean = np.sum(f * np.log(t2_grid)) / np.sum(f)
    mean_t2 = float(np.exp(log_t2_mean))

    mwf = float(spectrum[t2_grid < mwf_cutoff].sum() / total)
    iewf = float(spectrum[(t2_grid >= mwf_cutoff) & (t2_grid < iewf_cutoff)].sum() / total)

    return {"spectrum": spectrum, "mean_t2": mean_t2, "mwf": mwf, "iewf": iewf, "m0": float(total)}


def _build_t2me_spec(
    t2_grid: np.ndarray,
    mwf_cutoff_ms: float = 40.0,
    iewf_cutoff_ms: float = 200.0,
) -> ModelSpec:
    """
    Construct a T2ME ModelSpec with the NNLS solver baked in as fit_fn.
    fit_fn signature: (x_data, signal) -> (popt, perr, primary_value)
    """
    n_t2 = len(t2_grid)

    def _fit_fn(te: np.ndarray, signal: np.ndarray):
        A = _build_nnls_basis(te, t2_grid)
        res = _nnls_fit_pixel(te, signal, A, t2_grid, mwf_cutoff_ms, iewf_cutoff_ms)
        # Pack extra scalars into popt tail: [spectrum..., mean_t2, mwf, iewf, m0]
        popt = np.concatenate(
            [
                res["spectrum"],
                [res["mean_t2"], res["mwf"], res["iewf"], res["m0"]],
            ]
        ).astype(np.float32)
        perr = np.zeros_like(popt)  # NNLS gives no per-param uncertainty
        primary = res["mean_t2"]
        return popt, perr, primary

    return ModelSpec(
        name=f"Multi-echo T2 NNLS ({n_t2}-component grid)",
        tag="t2me",
        param_type="t2",
        n_params=n_t2 + 4,
        primary_index=-1,
        func=None,
        bounds=None,
        p0_fn=None,
        x_label="Echo Time TE (ms)",
        fit_fn=_fit_fn,
    )


# ============================================================================
# Model registry (models not needing dynamic construction)
# ============================================================================

_T1_REGISTRY: dict[str, ModelSpec] = {
    "ir4": IR4,
    "ir2": IR2,
    "sr": SR,
    "ll": LL,
}

_T2_REGISTRY: dict[str, ModelSpec] = {
    "t2se": T2SE,
    "t2s": T2STAR,
    "t2p": T2PREP,
}

_ALL_TAGS = list(_T1_REGISTRY) + list(_T2_REGISTRY) + ["vfa", "t2me"]


# ============================================================================
# Generic per-pixel fitter
# ============================================================================


def _feasible_start(p0, bounds) -> np.ndarray:
    """
    ``p0`` moved inside ``bounds``.

    ``curve_fit`` raises ``ValueError`` for a start outside the bounds, and
    :func:`_fit_pixel` used to turn that into an all-zero fit.  Data-driven
    starts can leave the bounds on ordinary noisy data: the IR-4 and T2*
    offset start ``c = min(signal)`` is negative whenever an inversion time
    lands on a voxel's signal null (or the noise floor) and Gaussian noise
    pushes a sample below zero, so those voxels came back as T1 = 0.  A start
    that was already feasible is returned unchanged.
    """
    p0 = np.asarray(p0, dtype=np.float64)
    if bounds is None:
        return p0
    lo = np.broadcast_to(np.asarray(bounds[0], dtype=np.float64), p0.shape)
    hi = np.broadcast_to(np.asarray(bounds[1], dtype=np.float64), p0.shape)
    return np.clip(p0, lo, hi)


def _sse(spec: ModelSpec, x_data, signal, p) -> float:
    with np.errstate(all="ignore"):
        r = spec.require_func()(x_data, *p) - signal
    v = float(np.sum(r * r))
    return v if np.isfinite(v) else np.inf


def _curve_fit_from(spec: ModelSpec, x_data, signal, p0):
    """``(popt, perr, sse)`` of ``curve_fit`` from ``p0``, or ``None`` on failure."""
    try:
        popt, pcov = curve_fit(
            spec.func,
            x_data,
            signal,
            p0=_feasible_start(p0, spec.bounds),
            bounds=spec.bounds,
            maxfev=5000,
        )
    except (RuntimeError, ValueError):
        return None
    perr = np.sqrt(np.diag(pcov))
    perr = np.where(np.isfinite(perr), perr, 0.0)
    return popt, perr, _sse(spec, x_data, signal, popt)


def _fit_pixel(
    spec: ModelSpec,
    x_data: np.ndarray,
    signal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Fit one voxel.  Dispatches to spec.fit_fn (custom) or curve_fit (generic).

    Returns
    -------
    popt    : (n_params,) fitted parameters
    perr    : (n_params,) 1-sigma uncertainties (zeros on failure / NNLS)
    primary : scalar T1 or T2 value in ms
    """
    if spec.fit_fn is not None:
        return spec.fit_fn(x_data, signal)

    fit = _curve_fit_from(spec, x_data, signal, spec.require_p0_fn()(x_data, signal))
    if spec.restart_p0_fn is not None:
        # Second start (magnitude IR: polarity-restoration grid).  It is only
        # fitted when it already beats the first fit's residual, i.e. when
        # the first fit failed or stopped in a worse basin, and only taken
        # when it ends clearly lower, so voxels that fit well keep their
        # result.
        p1 = _feasible_start(spec.restart_p0_fn(x_data, signal), spec.bounds)
        sse1 = _sse(spec, x_data, signal, p1)
        if fit is None or sse1 < fit[2]:
            fit2 = _curve_fit_from(spec, x_data, signal, p1)
            if fit2 is not None and (fit is None or fit2[2] < fit[2] * (1.0 - 1e-6)):
                fit = fit2
    if fit is None:
        popt = np.zeros(spec.n_params)
        perr = np.zeros(spec.n_params)
    else:
        popt, perr, _ = fit

    if spec.correction_fn is not None:
        primary = spec.correction_fn(popt)
    else:
        primary = float(popt[spec.primary_index])

    return np.asarray(popt, np.float32), np.asarray(perr, np.float32), primary


# ============================================================================
# Batched fitter (solver="batched")
# ============================================================================


def _batch_sse(spec: ModelSpec, x_data, signals, p) -> np.ndarray:
    with np.errstate(all="ignore"):
        r = spec.require_func()(x_data, *(p[:, [k]] for k in range(p.shape[1]))) - signals
    v = np.sum(r * r, axis=1)
    return np.where(np.isfinite(v), v, np.inf)


def _fit_batched(spec: ModelSpec, x_data: np.ndarray, signals: np.ndarray):
    """
    :func:`_fit_pixel` for many voxels at once with
    :func:`mri_suite.core.batch_fit.batch_least_squares`: the same starts,
    the same second-start rule and the same failure handling (zeros).

    Returns ``(popt, perr, primary)`` arrays, one row per voxel.
    """
    signals = np.asarray(signals, dtype=np.float64)
    n = signals.shape[0]
    popt = np.zeros((n, spec.n_params))
    perr = np.zeros((n, spec.n_params))
    for a in range(0, n, _BATCH_ROWS):
        sig = signals[a : a + _BATCH_ROWS]
        p0 = np.array([_feasible_start(spec.require_p0_fn()(x_data, s), spec.bounds) for s in sig])
        fit = batch_least_squares(spec.require_func(), x_data, sig, p0, spec.bounds)
        ok, sse = fit.ok, np.where(fit.ok, fit.sse, np.inf)
        p, e = fit.popt, fit.perr
        if spec.restart_p0_fn is not None:
            # same rule as _fit_pixel: refit from the second start where it
            # already beats the first fit, keep it where it ends clearly lower
            p1 = np.array(
                [_feasible_start(spec.restart_p0_fn(x_data, s), spec.bounds) for s in sig]
            )
            again = np.flatnonzero(_batch_sse(spec, x_data, sig, p1) < sse)
            if again.size:
                fit2 = batch_least_squares(
                    spec.require_func(), x_data, sig[again], p1[again], spec.bounds
                )
                take = fit2.ok & (~ok[again] | (fit2.sse < sse[again] * (1.0 - 1e-6)))
                rows = again[take]
                p[rows], e[rows], ok[rows] = fit2.popt[take], fit2.perr[take], True
        popt[a : a + _BATCH_ROWS] = np.where(ok[:, None], p, 0.0)
        perr[a : a + _BATCH_ROWS] = np.where(ok[:, None], e, 0.0)

    if spec.correction_fn is not None:
        primary = np.array([spec.correction_fn(row) for row in popt], dtype=np.float64)
    else:
        primary = popt[:, spec.primary_index].copy()
    return popt.astype(np.float32), perr.astype(np.float32), primary


# ============================================================================
# Shared I/O helpers
# ============================================================================


def _load_image(path: str):
    return load_ants(path, dtype=None)


def _load_json(path: str) -> dict:
    """Load JSON sidecar; return empty dict if absent."""
    stem = Path(path).name.split(".")[0]
    json_path = Path(path).parent / f"{stem}.json"
    if not json_path.exists():
        return {}
    with open(json_path) as fh:
        return json.load(fh)


def _save_nifti(arr, spacing, origin, out_path, base_json, overrides) -> None:
    """Write float32 NIfTI (spacing, origin and orientation) + JSON sidecar."""
    save_nifti(arr, out_path, spacing=spacing, origin=origin, sidecar={**base_json, **overrides})


# ============================================================================
# Core fitting loop (model-agnostic)
# ============================================================================


def _run_fitting(
    spec: ModelSpec,
    x_data: np.ndarray,
    im_arr: np.ndarray,
    mask: np.ndarray,
    val_max_ms: float,
    n_jobs: int | None = None,
    solver: str = "scipy",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Iterate over masked voxels and collect fitted parameters.

    Returns
    -------
    params    : (nx, ny, nz, n_params)
    errors    : (nx, ny, nz, n_params)
    val_map   : (nx, ny, nz) primary T1 or T2 map, clipped to val_max_ms
    val_std   : (nx, ny, nz) uncertainty on the primary parameter
    """
    nx, ny, nz = im_arr.shape[:3]
    params = np.zeros((nx, ny, nz, spec.n_params), dtype=np.float32)
    errors = np.zeros((nx, ny, nz, spec.n_params), dtype=np.float32)
    val_map = np.zeros((nx, ny, nz), dtype=np.float32)

    n_voxels = int(mask.sum())
    ptype = spec.param_type.upper()
    logger.info(f"[{spec.tag.upper()}] Fitting {n_voxels:,} voxels ({ptype}) …")

    if solver == "batched" and spec.fit_fn is None:
        if n_voxels:
            t0 = time.perf_counter()
            p, e, v = _fit_batched(spec, x_data, im_arr[mask])
            params[mask], errors[mask], val_map[mask] = p, e, v
            logger.info(
                "[%s] %d voxels in %.1f s (batched)",
                spec.tag.upper(),
                n_voxels,
                time.perf_counter() - t0,
            )
    else:
        fits = map_voxels(
            _fit_pixel, im_arr[mask], before=(spec, x_data), n_jobs=n_jobs, label=spec.tag.upper()
        )
        if n_voxels:
            params[mask] = np.stack([f[0] for f in fits])
            errors[mask] = np.stack([f[1] for f in fits])
            val_map[mask] = np.array([f[2] for f in fits], dtype=np.float64)

    # voxels without any signal (background) are not counted
    fitted = np.any(im_arr[mask] != 0, axis=1)
    warn_failed_fits(
        logger,
        f"{spec.tag.upper()} fit",
        np.all(params[mask][fitted] == 0, axis=1),
        f"{ptype} is 0 there",
    )

    val_map = np.clip(val_map, 0.0, val_max_ms)
    val_map[~mask] = 0.0

    # Uncertainty on primary param (index -1 → NNLS: zeros already)
    val_std = (
        errors[..., spec.primary_index]
        if spec.primary_index >= 0
        else np.zeros((nx, ny, nz), dtype=np.float32)
    )

    return params, errors, val_map, val_std


# ============================================================================
# Shared save + return helper
# ============================================================================


def _save_and_return(
    *,
    spec: ModelSpec,
    img_path: Path,
    base_json: dict,
    spacing3: tuple,
    origin3: tuple,
    outdir: str,
    val_map: np.ndarray,
    val_std: np.ndarray,
    val_max_ms: float,
    params: np.ndarray,
    errors: np.ndarray,
    x_data: np.ndarray,
    im_arr: np.ndarray,
    extra: dict | None = None,
) -> dict:
    """Build quality mask, write NIfTIs + sidecars, return result dict."""

    ptype = spec.param_type  # 't1' or 't2'
    tag = spec.tag

    qual_msk = ((val_map == 0.0) | (val_map == val_max_ms) | ~np.isfinite(val_std)).astype(
        np.float32
    )

    base_uid = base_json.get("SeriesInstanceUID", "")
    base_sop = base_json.get("SOPInstanceUID", "")
    base_desc = base_json.get("SeriesDescription", tag.upper())
    stem = img_path.name.split(".")[0]
    ext = "." + ".".join(img_path.name.split(".")[1:])

    def _out(suffix):
        return Path(outdir) / f"{stem}-{tag}{suffix}{ext}"

    _save_nifti(
        val_map,
        spacing3,
        origin3,
        _out(f"-{ptype}"),
        base_json,
        {
            "SeriesInstanceUID": f"{base_uid}.1",
            "SOPInstanceUID": f"{base_sop}.1",
            "Units": "ms",
            "SeriesDescription": f"{base_desc} [{tag.upper()} {ptype.upper()}]",
        },
    )
    _save_nifti(
        val_std,
        spacing3,
        origin3,
        _out(f"-{ptype}std"),
        base_json,
        {
            "SeriesInstanceUID": f"{base_uid}.2",
            "SOPInstanceUID": f"{base_sop}.2",
            "Units": "ms",
            "SeriesDescription": f"{base_desc} [{tag.upper()} {ptype.upper()} std]",
        },
    )
    _save_nifti(
        qual_msk,
        spacing3,
        origin3,
        _out(f"-{ptype}msk"),
        base_json,
        {
            "SeriesInstanceUID": f"{base_uid}.3",
            "SOPInstanceUID": f"{base_sop}.3",
            "Units": "UNK",
            "Modality": "RO",
            "SeriesDescription": f"{base_desc} [{tag.upper()} {ptype.upper()} mask]",
        },
    )

    # For NNLS save MWF and IEWF maps as additional outputs
    if extra:
        for i, (key, arr) in enumerate(extra.items(), start=4):
            _save_nifti(
                arr.astype(np.float32),
                spacing3,
                origin3,
                _out(f"-{key}"),
                base_json,
                {
                    "SeriesInstanceUID": f"{base_uid}.{i}",
                    "SOPInstanceUID": f"{base_sop}.{i}",
                    "Units": "fraction",
                    "SeriesDescription": f"{base_desc} [{tag.upper()} {key.upper()}]",
                },
            )

    logger.info(f"[{tag.upper()}] Done.  Outputs written to '{outdir}'.")

    result = {
        ptype: val_map,
        f"{ptype}std": val_std,
        f"{ptype}msk": qual_msk,
        "params": params,
        "errors": errors,
        "x_data": x_data,
        "im": im_arr,
        "model": spec,
    }
    if extra:
        result.update(extra)
    return result


# ============================================================================
# Public API — calculate_t1
# ============================================================================


def calculate_t1(
    input_image: str,
    model: str,
    acq_params: dict,
    outdir: str = "./",
    t1_max_ms: float = 10_000.0,
    mask: np.ndarray | None = None,
    n_jobs: int | None = None,
    solver: str = "scipy",
) -> dict:
    """
    Fit a pixel-wise T1 map from a 4-D NIfTI image.

    Parameters
    ----------
    input_image : str
        Path to 4-D NIfTI (.nii or .nii.gz).
    model : str
        'ir4' | 'ir2' | 'sr' | 'vfa' | 'll'
    acq_params : dict
        ir4 / ir2 / ll  → {'ti': [...]}           TI in ms
        sr              → {'ts': [...]}            TS in ms
        vfa             → {'fa_deg': [...],
                           'tr_ms': <float>}
    outdir : str
        Output directory (created if absent).
    t1_max_ms : float
        Upper clipping limit for T1 (ms).
    mask : np.ndarray or None
        Boolean (x, y, z).  Defaults to max(signal) > 0.

    n_jobs : int or None
        Worker processes for the voxel-wise fit (``None``: ``MRI_SUITE_N_JOBS``
        or all cores; ``1``: serial).  Results do not depend on it.
    solver : {"scipy", "batched"}
        ``"scipy"`` (default): one ``curve_fit`` per voxel.  ``"batched"``:
        all voxels at once with :func:`mri_suite.core.batch_fit.batch_least_squares`
        (much faster, in this process, ``n_jobs`` unused); same model,
        bounds and starts, results equal to ``"scipy"`` within fit tolerance
        except where a voxel's fit has more than one minimum.

    Returns
    -------
    dict with keys: 't1', 't1std', 't1msk', 'params', 'errors',
                    'x_data', 'im', 'model'
    """
    os.makedirs(outdir, exist_ok=True)
    model = model.lower()
    solver = _check_solver(solver)

    if model == "vfa":
        spec = _build_vfa_spec(float(acq_params["tr_ms"]))
        x_data = np.deg2rad(np.asarray(acq_params["fa_deg"], dtype=float))
    elif model in _T1_REGISTRY:
        spec = _T1_REGISTRY[model]
        # Key mapping: IR models use 'ti', SR uses 'ts', spin-lock accepts 'tsl' or 'ti'
        if model in ("ir4", "ir2", "ll"):
            key = "ti"
        elif model == "t1rho":
            key = "tsl" if "tsl" in acq_params else "ti"
        else:
            key = "ts"
        x_data = np.asarray(acq_params[key], dtype=float)
    else:
        raise ValueError(
            f"Unknown T1 model '{model}'. Choose from: {list(_T1_REGISTRY) + ['vfa']}."
        )

    img_path = Path(input_image)
    im, im_arr, spacing3, origin3 = _load_image(input_image)
    base_json = _load_json(input_image)
    nx, ny, nz, n_frames = im_arr.shape

    assert n_frames == len(x_data), f"acq_params length {len(x_data)} != image 4th dim {n_frames}"

    if mask is None:
        mask = im_arr.max(axis=-1) > 0

    params, errors, t1_map, t1std = _run_fitting(
        spec, x_data, im_arr, mask, t1_max_ms, n_jobs=n_jobs, solver=solver
    )

    return _save_and_return(
        spec=spec,
        img_path=img_path,
        base_json=base_json,
        spacing3=spacing3,
        origin3=origin3,
        outdir=outdir,
        val_map=t1_map,
        val_std=t1std,
        val_max_ms=t1_max_ms,
        params=params,
        errors=errors,
        x_data=x_data,
        im_arr=im_arr,
    )


# ============================================================================
# Public API — calculate_t2
# ============================================================================


def calculate_t2(
    input_image: str,
    model: str,
    acq_params: dict,
    outdir: str = "./",
    t2_max_ms: float = 2_000.0,
    mask: np.ndarray | None = None,
    n_jobs: int | None = None,
    solver: str = "scipy",
) -> dict:
    """
    Fit a pixel-wise T2 / T2* map from a 4-D NIfTI image.

    Parameters
    ----------
    input_image : str
        Path to 4-D NIfTI (.nii or .nii.gz).
    model : str
        't2se'  — Single-exponential SE / MSE
        't2s'   — T2* mono-exponential GRE (+ noise offset)
        't2p'   — T2-prep / bSSFP
        't2me'  — Multi-echo NNLS (variable component count)
    acq_params : dict
        t2se / t2s / t2p / t2me → {'te': [...]}    TE in ms
        t2me additionally accepts:
            't2_grid'        : np.ndarray of T2 values to solve over (ms)
                               Default: 40-pt log-spaced 1–2000 ms
            'mwf_cutoff_ms'  : upper T2 for myelin water (default 40 ms)
            'iewf_cutoff_ms' : upper T2 for IE water     (default 200 ms)
    outdir : str
        Output directory (created if absent).
    t2_max_ms : float
        Upper clipping limit for T2 / T2* (ms).  Default 2 000 ms.
    mask : np.ndarray or None
        Boolean (x, y, z).  Defaults to max(signal) > 0.

    n_jobs : int or None
        Worker processes for the voxel-wise fit (``None``: ``MRI_SUITE_N_JOBS``
        or all cores; ``1``: serial).  Results do not depend on it.
    solver : {"scipy", "batched"}
        ``"scipy"`` (default): one ``curve_fit`` per voxel.  ``"batched"``:
        all voxels at once with :func:`mri_suite.core.batch_fit.batch_least_squares`
        (much faster, in this process, ``n_jobs`` unused); same model,
        bounds and starts, results equal to ``"scipy"`` within fit tolerance
        except where a voxel's fit has more than one minimum.

    Returns
    -------
    dict with keys: 't2', 't2std', 't2msk', 'params', 'errors',
                    'x_data', 'im', 'model'
        t2me additionally returns: 'mwf', 'iewf'  (fraction maps)
    """
    os.makedirs(outdir, exist_ok=True)
    model = model.lower()
    solver = _check_solver(solver)

    te = np.asarray(acq_params["te"], dtype=float)

    if model == "t2me":
        t2_grid = np.asarray(acq_params.get("t2_grid", _NNLS_DEFAULT_GRID))
        mwf_cutoff_ms = float(acq_params.get("mwf_cutoff_ms", 40.0))
        iewf_cutoff_ms = float(acq_params.get("iewf_cutoff_ms", 200.0))
        spec = _build_t2me_spec(t2_grid, mwf_cutoff_ms, iewf_cutoff_ms)
    elif model in _T2_REGISTRY:
        spec = _T2_REGISTRY[model]
    else:
        raise ValueError(
            f"Unknown T2 model '{model}'. Choose from: {list(_T2_REGISTRY) + ['t2me']}."
        )

    x_data = te
    img_path = Path(input_image)
    im, im_arr, spacing3, origin3 = _load_image(input_image)
    base_json = _load_json(input_image)
    nx, ny, nz, n_frames = im_arr.shape

    assert n_frames == len(x_data), f"TE vector length {len(x_data)} != image 4th dim {n_frames}"

    if mask is None:
        mask = im_arr.max(axis=-1) > 0

    params, errors, t2_map, t2std = _run_fitting(
        spec, x_data, im_arr, mask, t2_max_ms, n_jobs=n_jobs, solver=solver
    )

    # For NNLS, extract MWF / IEWF from the packed popt tail
    extra: dict | None = None
    if model == "t2me":
        n_t2 = len(t2_grid)
        mwf = params[..., n_t2 + 1]  # packed order: spectrum, mean_t2, mwf, iewf, m0
        iewf = params[..., n_t2 + 2]
        extra = {"mwf": mwf, "iewf": iewf}

    return _save_and_return(
        spec=spec,
        img_path=img_path,
        base_json=base_json,
        spacing3=spacing3,
        origin3=origin3,
        outdir=outdir,
        val_map=t2_map,
        val_std=t2std,
        val_max_ms=t2_max_ms,
        params=params,
        errors=errors,
        x_data=x_data,
        im_arr=im_arr,
        extra=extra,
    )


# ============================================================================
# Diagnostic plot — works for all nine models
# ============================================================================


def check_fit(output: dict, x: int, y: int, z: int = 0) -> tuple:
    """
    Overlay raw data and fitted curve for a single voxel.

    For NNLS (t2me), plots both the measured echo train and the
    reconstructed signal alongside the T2 spectrum on a second axis.

    Parameters
    ----------
    output : dict returned by calculate_t1 or calculate_t2
    x, y, z : voxel indices
    """
    import matplotlib.pyplot as plt  # deferred: heavy, only needed for plotting

    spec: ModelSpec = output["model"]
    x_data = output["x_data"]
    signal = output["im"][x, y, z, :]
    popt = output["params"][x, y, z, :]
    ptype = spec.param_type.upper()
    pval = output[spec.param_type][x, y, z]

    if spec.tag == "t2me":
        # Two-panel: echo train + T2 spectrum
        n_t2 = spec.n_params - 4  # spectrum length
        spectrum = popt[:n_t2]
        t2_grid = np.logspace(np.log10(1.0), np.log10(2000.0), n_t2)  # approx

        A = _build_nnls_basis(x_data, t2_grid)
        sig_fit = A @ spectrum

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ax1.plot(x_data, signal, "ko", label="Data", zorder=3)
        ax1.plot(x_data, sig_fit, "r-", label="NNLS recon")
        ax1.set_xlabel(spec.x_label)
        ax1.set_ylabel(spec.y_label)
        ax1.set_title(f"Echo Train  —  mean T2 = {pval:.0f} ms")
        ax1.legend()

        ax2.semilogx(t2_grid, spectrum / (spectrum.sum() or 1), "b-o", ms=4)
        ax2.axvline(40, color="gray", ls="--", lw=0.8, label="MWF cutoff")
        ax2.axvline(200, color="gray", ls=":", lw=0.8, label="IEWF cutoff")
        ax2.set_xlabel("T2 (ms)")
        ax2.set_ylabel("Relative amplitude")
        ax2.set_title(f"T2 Spectrum  [{spec.name}]")
        ax2.legend(fontsize=8)

        fig.suptitle(f"Voxel ({x},{y},{z})", y=1.01)
        fig.tight_layout()
        return fig, (ax1, ax2)

    # All other models — single panel
    x_fine = np.linspace(x_data.min(), x_data.max(), 300)
    fig, ax = plt.subplots()
    ax.plot(x_data, signal, "ko", label="Data", zorder=3)
    ax.plot(x_fine, spec.require_func()(x_fine, *popt), label="Fit")
    ax.set_xlabel(spec.x_label)
    ax.set_ylabel(spec.y_label)
    ax.set_title(f"[{spec.name}]  Voxel ({x},{y},{z})  —  {ptype} = {pval:.1f} ms")
    ax.legend()
    fig.tight_layout()
    return fig, ax


# ============================================================================
# Convenience wrappers — backward-compatible with t1_mapping.py API
# ============================================================================


# T1
def calculate_t1_inv_recovery(input_image, ti, **kw):
    return calculate_t1(input_image, "ir4", {"ti": ti}, **kw)


def calculate_t1_ir2(input_image, ti, **kw):
    return calculate_t1(input_image, "ir2", {"ti": ti}, **kw)


def calculate_t1_sat_recovery(input_image, ts, **kw):
    return calculate_t1(input_image, "sr", {"ts": ts}, **kw)


def calculate_t1_vfa(input_image, fa_deg, tr_ms, **kw):
    return calculate_t1(input_image, "vfa", {"fa_deg": fa_deg, "tr_ms": tr_ms}, **kw)


def calculate_t1_look_locker(input_image, ti, **kw):
    return calculate_t1(input_image, "ll", {"ti": ti}, **kw)


# T2
def calculate_t2_se(input_image, te, **kw):
    return calculate_t2(input_image, "t2se", {"te": te}, **kw)


def calculate_t2_star(input_image, te, **kw):
    return calculate_t2(input_image, "t2s", {"te": te}, **kw)


def calculate_t2_prep(input_image, tprep, **kw):
    return calculate_t2(input_image, "t2p", {"te": tprep}, **kw)


def calculate_t2_nnls(input_image, te, t2_grid=None, **kw):
    params = {"te": te}
    if t2_grid is not None:
        params["t2_grid"] = t2_grid
    return calculate_t2(input_image, "t2me", params, **kw)


# ============================================================================
# T1rho / T2rho — spin-lock relaxometry
# ============================================================================


def _t1rho_func(tsl, m0, t1rho):
    """Mono-exponential T1rho decay: S(TSL) = M0 * exp(-TSL/T1rho)"""
    return m0 * np.exp(-tsl / t1rho)


def _t1rho_p0(tsl, sig):
    return [float(np.max(sig)), 50.0]


T1RHO = ModelSpec(
    name="T1rho (spin-lock)",
    tag="t1rho",
    param_type="t1",
    n_params=2,
    primary_index=1,
    func=_t1rho_func,
    bounds=([0.0, 1.0], [np.inf, 500.0]),
    p0_fn=_t1rho_p0,
    x_label="Spin-Lock Time TSL (ms)",
)

T2RHO = ModelSpec(
    name="T2rho (spin-lock T2)",
    tag="t2rho",
    param_type="t2",
    n_params=2,
    primary_index=1,
    func=_t1rho_func,  # same functional form
    bounds=([0.0, 1.0], [np.inf, 500.0]),
    p0_fn=_t1rho_p0,
    x_label="Spin-Lock Time TSL (ms)",
)

# Register in model registries
_T1_REGISTRY["t1rho"] = T1RHO
_T2_REGISTRY["t2rho"] = T2RHO


# Convenience wrappers
def calculate_t1rho(input_image, tsl, **kw):
    """T1rho (spin-lock relaxation) mapping. acq_params: {'tsl': [...]}"""
    return calculate_t1(input_image, "t1rho", {"ti": tsl}, **kw)


def calculate_t2rho(input_image, tsl, **kw):
    """T2rho (spin-lock T2) mapping. acq_params: {'tsl': [...]}"""
    return calculate_t2(input_image, "t2rho", {"te": tsl}, **kw)
