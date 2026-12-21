"""
Hyperpolarized 13C MRI Kinetic Modelling
=========================================
Bloch-McConnell two-site exchange modelling for hyperpolarized (HP) 13C MRI,
with emphasis on pyruvate-to-lactate exchange (kPL).

Physics background
------------------
Hyperpolarized 13C pyruvate is injected and its conversion to lactate is
monitored in vivo.  The governing ODEs (simplified Bloch-McConnell) are:

    dP/dt = -R1P * P - kPL * P
    dL/dt = -R1L * L + kPL * P

where P = pyruvate signal, L = lactate signal, R1P = 1/T1_pyr, R1L = 1/T1_lac,
and kPL is the forward exchange rate constant (s⁻¹).

No RF (flip-angle) consumption is modelled: signals are the longitudinal
magnetisations sampled at t = 0, TR, 2·TR, …

Exact discrete-time solution of the ODEs over one TR (no approximation):

    P(t+TR) = P(t) * exp(-(R1P + kPL) * TR)
    L(t+TR) = L(t) * exp(-R1L * TR)
              + kPL * P(t) * (exp(-(R1P + kPL) * TR) - exp(-R1L * TR))
                / (R1L - R1P - kPL)

Writing d = R1L - R1P - kPL, the exchange term equals
kPL * P(t) * exp(-R1L * TR) * TR * exprel(d * TR) with
exprel(x) = (exp(x) - 1) / x, which is evaluated with
``scipy.special.exprel`` so the degenerate case d → 0 (limit
kPL * P(t) * TR * exp(-R1L * TR)) is handled continuously.

The same per-TR update is used by :func:`simulate_hp_exchange` and by the
"inputless" lactate model of :func:`fit_kPL`, in which the measured pyruvate
P(t) drives the lactate prediction (Larson et al. 2018).

References
----------
Zierhut ML et al. (2010). Kinetic modeling of hyperpolarized 13C1-pyruvate
metabolism in normal rats and TRAMP mice. J Magn Reson 202(1):85-92.

Larson PEZ et al. (2018). Investigation of analysis methods for
hyperpolarized 13C-pyruvate metabolic MRI prior to clinical trials.
NMR Biomed 31(11):e3997.

Hill DK et al. (2013). Model free approach to kinetic analysis of
real-time hyperpolarized 13C magnetic resonance spectroscopy data.
PLoS One 8(9):e71996.

Quick start
-----------
    from mri_suite.mapping.hyperpolarized.hyperpolarized_mri import simulate_hp_exchange, fit_kPL
    from mri_suite.mapping.hyperpolarized.hyperpolarized_mri import compute_apparent_exchange_rate
    from mri_suite.mapping.hyperpolarized.hyperpolarized_mri import correct_t1_relaxation, HPResult

    # Simulate
    sim = simulate_hp_exchange(kPL=0.05, n_timepoints=20, tr_s=3.0)

    # Fit back
    result = fit_kPL(sim["pyruvate_signal"], sim["lactate_signal"], tr_s=3.0)
    print(result["kPL_map"])
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import curve_fit
from scipy.special import exprel

from mri_suite.core.fitting import warn_failed_fits
from mri_suite.core.io import image_geometry, save_nifti

logger = logging.getLogger(__name__)

# ============================================================================
# Public API
# ============================================================================
__all__ = [
    "simulate_hp_exchange",
    "fit_kPL",
    "compute_apparent_exchange_rate",
    "correct_t1_relaxation",
    "HPResult",
]

# Retained for backward compatibility; no longer used (the degenerate
# R1L - R1P - kPL → 0 case is handled continuously via scipy.special.exprel).
_DENOM_EPS = 1e-9


def _exchange_step_factors(
    kPL: float,
    r1p: float,
    r1l: float,
    tr_s: float,
) -> tuple[float, float, float]:
    """Exact one-TR propagators of the two-site P → L exchange ODEs.

    For dP/dt = -(R1P + kPL)·P and dL/dt = kPL·P - R1L·L, the solution
    over one interval TR is

        P(t+TR) = decay_p · P(t)
        L(t+TR) = decay_l · L(t) + gain · P(t)

    with decay_p = exp(-(R1P + kPL)·TR), decay_l = exp(-R1L·TR) and

        gain = kPL · (exp(-(R1P + kPL)·TR) - exp(-R1L·TR)) / (R1L - R1P - kPL)
             = kPL · exp(-R1L·TR) · TR · exprel((R1L - R1P - kPL)·TR),

    which is smooth (and exact) through R1L - R1P - kPL = 0
    (Zierhut et al. 2010, J Magn Reson 202:85).
    """
    d = r1l - r1p - kPL
    decay_p = float(np.exp(-(r1p + kPL) * tr_s))
    decay_l = float(np.exp(-r1l * tr_s))
    gain = float(kPL * decay_l * tr_s * exprel(d * tr_s))
    return decay_p, decay_l, gain


# ============================================================================
# I/O helpers
# ============================================================================


def _load_image(path: str) -> np.ndarray:
    """Load a NIfTI via ANTs and return a float32 numpy array (lazy import)."""
    import ants  # noqa: PLC0415 — intentionally lazy

    return ants.image_read(str(path)).numpy().astype(np.float32)


def _save_nifti(array: np.ndarray, fname: str, outdir: str, geometry=None) -> None:
    """Save *array* as *fname* in *outdir* with *geometry* (no-op when outdir is empty)."""
    if not outdir:
        return
    save_nifti(array, Path(outdir) / fname, geometry=geometry)
    logger.debug("Saved %s to %s", fname, outdir)


# ============================================================================
# Dataclass
# ============================================================================


@dataclass
class HPResult:
    """Container for a complete HP-13C kinetic modelling result.

    Attributes
    ----------
    kPL_map : np.ndarray
        Voxel-wise kPL estimates (x, y, z) or scalar for 1-D input.
    kPL_std_map : np.ndarray
        Standard deviation of the kPL fit (same shape as *kPL_map*).
    aer_map : np.ndarray or None
        Apparent exchange rate map (optional; same spatial shape).
    method : str
        Identifier for the fitting approach used.
    """

    kPL_map: np.ndarray
    kPL_std_map: np.ndarray
    aer_map: np.ndarray | None = None
    method: str = "bloch_mcconnell"


# ============================================================================
# Simulation
# ============================================================================


def simulate_hp_exchange(
    kPL: float,
    t1_pyr_s: float = 30.0,
    t1_lac_s: float = 25.0,
    n_timepoints: int = 20,
    tr_s: float = 3.0,
    m0_pyr: float = 1.0,
    m0_lac: float = 0.0,
) -> dict:
    """Simulate forward Bloch-McConnell exchange for HP 13C pyruvate → lactate.

    Uses the exact analytic solution of the two-site exchange ODEs over
    each TR interval (no RF consumption; see module docstring).

    Parameters
    ----------
    kPL : float
        Forward exchange rate constant (s⁻¹).
    t1_pyr_s : float
        Longitudinal relaxation time of pyruvate (s).
    t1_lac_s : float
        Longitudinal relaxation time of lactate (s).
    n_timepoints : int
        Number of time points (acquisitions).
    tr_s : float
        Repetition time / time step (s).
    m0_pyr : float
        Initial pyruvate magnetisation (arbitrary units).
    m0_lac : float
        Initial lactate magnetisation (arbitrary units).

    Returns
    -------
    dict
        ``pyruvate_signal`` — (n_timepoints,) array.
        ``lactate_signal``  — (n_timepoints,) array.
        ``time_s``          — (n_timepoints,) array of acquisition times.
        ``kPL``             — echo of the input kPL value.
    """
    if n_timepoints < 1:
        raise ValueError("n_timepoints must be >= 1.")
    if tr_s <= 0:
        raise ValueError("tr_s must be positive.")

    r1p = 1.0 / t1_pyr_s
    r1l = 1.0 / t1_lac_s

    pyr = np.zeros(n_timepoints, dtype=np.float64)
    lac = np.zeros(n_timepoints, dtype=np.float64)
    time = np.arange(n_timepoints, dtype=np.float64) * tr_s

    pyr[0] = float(m0_pyr)
    lac[0] = float(m0_lac)

    # Exact per-TR propagators (shared with the fit model)
    decay_p, decay_l, gain = _exchange_step_factors(kPL, r1p, r1l, tr_s)

    for t in range(n_timepoints - 1):
        pyr[t + 1] = pyr[t] * decay_p
        lac[t + 1] = lac[t] * decay_l + gain * pyr[t]

    logger.info(
        "simulate_hp_exchange: kPL=%.4f, n=%d, TR=%.2f s",
        kPL,
        n_timepoints,
        tr_s,
    )
    return {
        "pyruvate_signal": pyr.astype(np.float64),
        "lactate_signal": lac.astype(np.float64),
        "time_s": time,
        "kPL": float(kPL),
    }


# ============================================================================
# kPL fitting
# ============================================================================


def _build_lactate_model(tr_s: float, t1_pyr_s: float, t1_lac_s: float):
    """Return a callable ``model(pyruvate_signal, kPL) -> lactate_signal``.

    Inputless model (Larson et al. 2018): the measured pyruvate P(t) drives
    lactate through the exact per-TR propagator of
    :func:`_exchange_step_factors`, with L(0) = 0.
    """
    r1p = 1.0 / t1_pyr_s
    r1l = 1.0 / t1_lac_s

    def _lactate_from_kPL(pyr_signal: np.ndarray, kPL: float) -> np.ndarray:
        n = len(pyr_signal)
        _, decay_l, gain = _exchange_step_factors(float(kPL), r1p, r1l, tr_s)

        lac = np.zeros(n, dtype=np.float64)
        for t in range(n - 1):
            lac[t + 1] = lac[t] * decay_l + gain * pyr_signal[t]
        return lac

    return _lactate_from_kPL


def _fit_single_voxel(
    pyr: np.ndarray,
    lac: np.ndarray,
    tr_s: float,
    t1_pyr_s: float,
    t1_lac_s: float,
    kPL_bounds: tuple,
) -> tuple[float, float, float]:
    """Fit kPL for a single voxel.  Returns (kPL, kPL_std, r2)."""
    model = _build_lactate_model(tr_s, t1_pyr_s, t1_lac_s)

    def _model_for_curve_fit(_, kPL):  # noqa: ANN001
        return model(pyr, kPL)

    try:
        popt, pcov = curve_fit(
            _model_for_curve_fit,
            np.arange(len(lac), dtype=np.float64),  # dummy x-axis
            lac,
            p0=[0.02],
            bounds=([kPL_bounds[0]], [kPL_bounds[1]]),
            maxfev=5000,
        )
        kpl_val = float(popt[0])
        kpl_std = float(np.sqrt(np.diag(pcov)[0])) if pcov is not None else 0.0
    except (RuntimeError, ValueError):
        kpl_val = 0.0
        kpl_std = 0.0

    # R² between measured and predicted lactate
    lac_pred = model(pyr, kpl_val)
    ss_res = float(np.sum((lac - lac_pred) ** 2))
    ss_tot = float(np.sum((lac - lac.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0

    # Clamp r2 to [0, 1] for numerical stability
    r2 = float(np.clip(r2, 0.0, 1.0))

    return kpl_val, kpl_std, r2


def fit_kPL(
    pyruvate_signal: np.ndarray,
    lactate_signal: np.ndarray,
    tr_s: float,
    t1_pyr_s: float = 30.0,
    t1_lac_s: float = 25.0,
    mask: np.ndarray | None = None,
    kPL_bounds: tuple = (0.0, 1.0),
    outdir: str = "",
    geometry: Any = None,
) -> dict:
    """Fit the exchange rate constant kPL voxel-wise using scipy curve_fit.

    For 1-D input (single voxel / time-series), scalar estimates are returned.
    For 4-D input (x, y, z, n_timepoints), maps are returned.

    Parameters
    ----------
    pyruvate_signal : np.ndarray
        Observed pyruvate signal; shape (n_timepoints,) or
        (x, y, z, n_timepoints).
    lactate_signal : np.ndarray
        Observed lactate signal; same shape as *pyruvate_signal*.
    tr_s : float
        Repetition time (s).
    t1_pyr_s : float
        T1 of pyruvate (s).
    t1_lac_s : float
        T1 of lactate (s).
    mask : np.ndarray or None
        Spatial boolean mask (x, y, z); ignored for 1-D input.  Voxels
        outside the mask receive kPL=0, std=0, r2=0.
    kPL_bounds : tuple
        (lower, upper) bounds for kPL optimisation (s⁻¹).
    outdir : str
        Output directory for NIfTI saves.  Empty string disables all I/O.

    geometry : str, ImageGeometry or None
        Geometry for saved maps: a reference NIfTI path (e.g. the
        source image) or an ImageGeometry.  Without it maps are written
        with 1 mm isotropic voxels at the origin.
    Returns
    -------
    dict
        ``kPL_map``     — fitted kPL value(s).
        ``kPL_std_map`` — standard deviation of kPL estimate(s).
        ``r2_map``      — coefficient of determination R².
    """
    _geom = image_geometry(geometry)
    pyr = np.asarray(pyruvate_signal, dtype=np.float64)
    lac = np.asarray(lactate_signal, dtype=np.float64)

    if pyr.shape != lac.shape:
        raise ValueError(
            f"pyruvate_signal and lactate_signal must have the same shape; "
            f"got {pyr.shape} vs {lac.shape}."
        )

    # ---------------------------------------------------------------
    # 1-D (single voxel)
    # ---------------------------------------------------------------
    if pyr.ndim == 1:
        kpl_val, kpl_std, r2 = _fit_single_voxel(pyr, lac, tr_s, t1_pyr_s, t1_lac_s, kPL_bounds)
        warn_failed_fits(logger, "kPL fit", np.array([kpl_val == 0]), "kPL is 0 there")
        logger.info("fit_kPL (1-D): kPL=%.4f ± %.4f, R²=%.4f", kpl_val, kpl_std, r2)
        return {
            "kPL_map": kpl_val,
            "kPL_std_map": kpl_std,
            "r2_map": r2,
        }

    # ---------------------------------------------------------------
    # 4-D (spatial)
    # ---------------------------------------------------------------
    if pyr.ndim != 4:
        raise ValueError(f"pyruvate_signal must be 1-D or 4-D; got {pyr.ndim}-D.")

    nx, ny, nz, _ = pyr.shape

    if mask is None:
        mask = np.ones((nx, ny, nz), dtype=bool)

    kPL_map = np.zeros((nx, ny, nz), dtype=np.float32)
    kPL_std_map = np.zeros((nx, ny, nz), dtype=np.float32)
    r2_map = np.zeros((nx, ny, nz), dtype=np.float32)

    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                if not mask[ix, iy, iz]:
                    continue
                kpl_val, kpl_std, r2 = _fit_single_voxel(
                    pyr[ix, iy, iz, :],
                    lac[ix, iy, iz, :],
                    tr_s,
                    t1_pyr_s,
                    t1_lac_s,
                    kPL_bounds,
                )
                kPL_map[ix, iy, iz] = kpl_val
                kPL_std_map[ix, iy, iz] = kpl_std
                r2_map[ix, iy, iz] = r2

    # voxels without any lactate signal (background) are not counted
    fitted = mask.astype(bool) & np.any(lac != 0, axis=-1)
    warn_failed_fits(logger, "kPL fit", kPL_map[fitted] == 0, "kPL is 0 there")

    _save_nifti(kPL_map, "kPL_map.nii.gz", outdir, geometry=_geom)
    _save_nifti(kPL_std_map, "kPL_std_map.nii.gz", outdir, geometry=_geom)
    _save_nifti(r2_map, "r2_map.nii.gz", outdir, geometry=_geom)

    logger.info(
        "fit_kPL (4-D): mean kPL = %.4f over %d masked voxels.",
        float(np.nanmean(kPL_map[mask])),
        int(mask.sum()),
    )
    return {
        "kPL_map": kPL_map,
        "kPL_std_map": kPL_std_map,
        "r2_map": r2_map,
    }


# ============================================================================
# Apparent Exchange Rate (AER)
# ============================================================================


def compute_apparent_exchange_rate(
    pyruvate_signal: np.ndarray,
    lactate_signal: np.ndarray,
    tr_s: float,
) -> float:
    """Compute a simplified AUC-based apparent exchange rate (AER).

    The AER is defined as:

        AER = AUC(lactate) / (AUC(pyruvate) * TR)

    where the area-under-the-curve is computed with the trapezoidal rule.

    Parameters
    ----------
    pyruvate_signal : np.ndarray
        1-D observed pyruvate signal (n_timepoints,).
    lactate_signal : np.ndarray
        1-D observed lactate signal (n_timepoints,).
    tr_s : float
        Repetition time (s) — used as the uniform time step.

    Returns
    -------
    float
        Apparent exchange rate (s⁻¹).  Returns 0.0 when the pyruvate AUC
        is zero to avoid division by zero.
    """
    pyr = np.asarray(pyruvate_signal, dtype=np.float64)
    lac = np.asarray(lactate_signal, dtype=np.float64)

    if pyr.ndim != 1 or lac.ndim != 1:
        raise ValueError("pyruvate_signal and lactate_signal must be 1-D arrays.")

    auc_pyr = float(trapezoid(pyr)) * tr_s
    auc_lac = float(trapezoid(lac)) * tr_s

    if abs(auc_pyr) < 1e-12:
        logger.debug("compute_apparent_exchange_rate: pyruvate AUC ≈ 0; returning 0.")
        return 0.0

    aer = auc_lac / (auc_pyr * tr_s)
    logger.debug(
        "AER = %.4f (AUC_lac=%.4f, AUC_pyr=%.4f, TR=%.2f)",
        aer,
        auc_lac,
        auc_pyr,
        tr_s,
    )
    return float(aer)


# ============================================================================
# T1 relaxation correction
# ============================================================================


def correct_t1_relaxation(
    signal: np.ndarray,
    t1_s: float,
    tr_s: float,
) -> np.ndarray:
    """Divide out the T1 relaxation envelope from an HP signal time-series.

    The T1 decay envelope is modelled as:

        envelope(t) = exp(-t / T1)

    and the corrected signal is:

        signal_corrected(t) = signal(t) / envelope(t)

    Parameters
    ----------
    signal : np.ndarray
        1-D observed signal array of shape (n_timepoints,).
    t1_s : float
        Longitudinal relaxation time T1 (s).
    tr_s : float
        Repetition time (s); defines the time axis as t = [0, TR, 2*TR, …].

    Returns
    -------
    np.ndarray
        T1-corrected signal array; same shape as *signal*.
    """
    sig = np.asarray(signal, dtype=np.float64)
    n = sig.shape[0]
    time = np.arange(n, dtype=np.float64) * tr_s
    envelope = np.exp(-time / t1_s)
    corrected = sig / envelope  # envelope[0] == 1.0, so t=0 is unchanged
    logger.debug("correct_t1_relaxation: T1=%.2f s, TR=%.2f s, n=%d", t1_s, tr_s, n)
    return corrected.astype(np.float64)
