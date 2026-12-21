"""
pydce.aif_fitting
=================
Bi-exponential fitting of a measured or image-derived AIF, and a convenience
wrapper that slots the smoothed result back into the DCE.run() pipeline.

The bi-exponential model is:

    Cp(t) = d * (a1 * exp(-m1*(t-t0)) + a2 * exp(-m2*(t-t0)))   for t >= t0
    Cp(t) = 0                                                      for t < t0

where t0 is the bolus arrival time, d is a dose-scaling factor, a1/a2 are
amplitude coefficients, and m1/m2 are decay rate constants (s^-1).

This is identical to the `aif()` function already in models.py, so the fitted
curve is directly usable as params['AIF'] in any DCE instance.

Typical workflow
----------------
    from mri_suite.dce.aif_fitting import fit_aif, aif_from_idif

    # Option A: fit a raw IDIF timeseries you already have
    cp_fit, params, fig = fit_aif(t, cp_raw, plot=True)

    # Option B: extract IDIF from a DCEImage and fit in one call
    cp_fit, params, fig = aif_from_idif(conc, idif_mask, contrast_tp, t=t_seconds)

    # Inject into DCE pipeline
    dce_params['AIF'] = cp_fit
    dce = DCE(dce='...', vfa='...', params=dce_params)
    result = dce.run()
"""

from __future__ import annotations

__all__ = [
    "fit_aif",
    "aif_from_idif",
]


import logging
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import curve_fit, differential_evolution

from .dce import determine_contrast_index
from .models import aif as _biexp_aif

logger = logging.getLogger(__name__)

if TYPE_CHECKING:  # annotations only; pyplot is imported where it is used
    import matplotlib.pyplot as plt

# ============================================================================
# Core bi-exponential AIF fitter
# ============================================================================


def fit_aif(
    t: np.ndarray,
    cp: np.ndarray,
    contrast_index: int | None = None,
    smooth_window: int = 3,
    p0: dict | None = None,
    bounds: dict | None = None,
    use_global: bool = False,
    plot: bool = False,
) -> tuple[np.ndarray, dict, plt.Figure | None]:
    """
    Fit a bi-exponential model to a measured AIF timeseries.

    The raw curve is lightly smoothed before fitting to reduce noise-driven
    parameter instability.  The fit is initialised with a heuristic p0 derived
    from the curve itself, with an optional global search (differential
    evolution) for pathological curves that defeat local optimisation.

    Parameters
    ----------
    t : np.ndarray, shape (N,)
        Time vector in seconds.
    cp : np.ndarray, shape (N,)
        Measured plasma / blood concentration (mM).
    contrast_index : int or None
        Index of contrast arrival.  Detected automatically if None.
    smooth_window : int
        Width of uniform smoothing filter applied before fitting (frames).
        Set to 1 to disable.
    p0 : dict or None
        Override initial parameter guess.  Keys: t0, d, a1, m1, a2, m2.
    bounds : dict or None
        Override parameter bounds.  Keys same as p0.
        Each value is a (min, max) tuple.
    use_global : bool
        Run differential_evolution before local curve_fit to escape local
        minima.  Slower (~5–10 s) but more robust for noisy IDIFs.
    plot : bool
        If True, return a figure showing raw data, smoothed data, and fit.

    Returns
    -------
    cp_fitted : np.ndarray, shape (N,)
        Bi-exponential model evaluated on t with the fitted parameters.
        Ready to pass directly as params['AIF'].
    fit_params : dict
        Fitted parameter values: {t0, d, a1, m1, a2, m2, rmse, r2}.
    fig : matplotlib.Figure or None
        Diagnostic figure (None if plot=False).
    """
    import matplotlib.pyplot as plt  # deferred: heavy, only needed for plotting

    t = np.asarray(t, dtype=float)
    cp = np.asarray(cp, dtype=float)
    if t.shape != cp.shape or t.ndim != 1:
        raise ValueError(f"t and cp must be 1-D and the same length, got {t.shape} and {cp.shape}")
    bad = np.flatnonzero(~(np.isfinite(t) & np.isfinite(cp)))
    if bad.size:
        shown = ", ".join(str(i) for i in bad[:10]) + (" ..." if bad.size > 10 else "")
        raise ValueError(
            f"fit_aif: {bad.size} of {cp.size} frames have a non-finite time or concentration "
            f"(frames {shown}).  A NaN or infinite Cp usually means the signal could not be "
            "converted to concentration (for example a saturated vessel); check the IDIF, "
            "or drop those frames from t and cp."
        )

    # ── Detect contrast arrival ──────────────────────────────────────────────
    if contrast_index is None:
        contrast_index = determine_contrast_index(cp)
    t0_est = float(t[contrast_index])

    # ── Light smoothing ──────────────────────────────────────────────────────
    if smooth_window > 1:
        cp_smooth = uniform_filter1d(cp, size=smooth_window)
    else:
        cp_smooth = cp.copy()

    # ── Heuristic initial guess ──────────────────────────────────────────────
    post = cp_smooth[contrast_index:]
    peak_val = float(post.max()) if post.size > 0 else 1.0
    peak_idx = int(np.argmax(post))
    # m1: fast decay — estimate from half-life of peak-to-end drop
    if post.size > peak_idx + 1:
        tail = post[peak_idx:]
        half = np.where(tail <= peak_val / 2)[0]
        m1_est = (
            float(
                np.log(2) / (t[contrast_index + peak_idx + half[0]] - t[contrast_index + peak_idx])
            )
            if half.size > 0
            else 0.1
        )
    else:
        m1_est = 0.1
    m2_est = m1_est / 20.0  # slow washout component

    _p0_default = dict(
        t0=t0_est,
        d=1.0,
        a1=peak_val * 0.7,
        m1=m1_est,
        a2=peak_val * 0.3,
        m2=m2_est,
    )
    _bounds_default = dict(
        t0=(t[0], t[min(contrast_index + 5, len(t) - 1)]),
        d=(0.0, 10.0),
        a1=(0.0, peak_val * 5),
        m1=(1e-4, 10.0),
        a2=(0.0, peak_val * 5),
        m2=(1e-6, 1.0),
    )
    if p0:
        _p0_default.update(p0)
    if bounds:
        _bounds_default.update(bounds)

    param_order = ["t0", "d", "a1", "m1", "a2", "m2"]
    p0_arr = [_p0_default[k] for k in param_order]
    lo_arr = [_bounds_default[k][0] for k in param_order]
    hi_arr = [_bounds_default[k][1] for k in param_order]
    scipy_bounds = (lo_arr, hi_arr)

    # ── Fitting ──────────────────────────────────────────────────────────────
    def _model(t_, t0, d, a1, m1, a2, m2):
        return _biexp_aif(t_, t0, d, a1, m1, a2, m2)

    if use_global:
        de_bounds = list(zip(lo_arr, hi_arr))
        de_result = differential_evolution(
            lambda p: np.sum((_model(t, *p) - cp_smooth) ** 2),
            de_bounds,
            seed=42,
            maxiter=500,
            tol=1e-8,
            polish=True,
        )
        p0_arr = list(de_result.x)

    # The model is zero before t0, so the residual is flat in t0 between
    # samples and a single local fit can stall one frame off.  Start t0 in
    # each nearby inter-frame gap and keep the best fit.
    k0 = max(int(contrast_index), 1)
    t0_starts = [p0_arr[0]] + [
        0.5 * (t[k - 1] + t[k]) for k in range(max(k0 - 1, 1), min(k0 + 3, len(t)))
    ]
    popt, best_sse = np.asarray(p0_arr, dtype=float), np.inf
    for t0_start in t0_starts:
        start = list(p0_arr)
        start[0] = float(np.clip(t0_start, lo_arr[0], hi_arr[0]))
        try:
            cand, _ = curve_fit(
                _model,
                t,
                cp_smooth,
                p0=start,
                bounds=scipy_bounds,
                maxfev=10_000,
            )
        except RuntimeError:
            continue
        sse = float(np.sum((_model(t, *cand) - cp_smooth) ** 2))
        if sse < best_sse:
            popt, best_sse = cand, sse

    if not np.isfinite(best_sse):
        logger.warning("fit_aif: the fit did not converge; the start values are returned.")

    cp_fitted = _model(t, *popt)

    # ── Goodness of fit ──────────────────────────────────────────────────────
    residuals = cp_smooth - cp_fitted
    rmse = float(np.sqrt(np.mean(residuals**2)))
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((cp_smooth - cp_smooth.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan

    fit_params = dict(zip(param_order, popt.tolist()))
    fit_params["rmse"] = rmse
    fit_params["r2"] = r2

    # ── Optional diagnostic plot ─────────────────────────────────────────────
    fig = None
    if plot:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(t, cp, "o", ms=3, color="gray", alpha=0.6, label="Raw IDIF")
        ax.plot(t, cp_smooth, "-", lw=1, color="steelblue", label="Smoothed")
        ax.plot(t, cp_fitted, "-", lw=2, color="crimson", label="Bi-exp fit")
        ax.axvline(t0_est, color="k", ls="--", lw=0.8, alpha=0.5, label=f"t0={t0_est:.1f} s")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Cp (mM)")
        ax.set_title(f"AIF Bi-exponential Fit  —  RMSE={rmse:.4f}  R²={r2:.4f}")
        ax.legend(fontsize=8)
        fig.tight_layout()

    return cp_fitted, fit_params, fig


# ============================================================================
# Convenience wrapper: extract IDIF from DCEImage then fit
# ============================================================================


def aif_from_idif(
    dce_conc: np.ndarray,
    idif_mask: np.ndarray,
    contrast_index: int | None = None,
    smooth_window: int = 3,
    use_global: bool = False,
    plot: bool = False,
    t: np.ndarray | None = None,
) -> tuple[np.ndarray, dict, plt.Figure | None]:
    """
    Extract a mean IDIF from a concentration image and fit a bi-exponential.

    Parameters
    ----------
    dce_conc : np.ndarray, shape (N_voxels, N_timepoints) or (x, y, z, t)
        Tissue concentration array (output of DCEImage.convert().Conc).
    idif_mask : np.ndarray, shape matching dce_conc spatial dims
        Boolean mask identifying the IDIF voxels (e.g. aorta ROI).
    contrast_index : int or None
        Contrast arrival index. Auto-detected if None.
    smooth_window : int
        Smoothing filter width before fitting (frames).
    use_global : bool
        Use differential evolution for global AIF optimisation.
    plot : bool
        Return a diagnostic figure.
    t : np.ndarray or None
        Frame times in seconds.  Without it the fit runs on frame indices,
        so t0, m1 and m2 come back in frames rather than seconds (a warning
        is issued); the fitted curve itself is unaffected.

    Returns
    -------
    Same as fit_aif: (cp_fitted, fit_params, fig)
    """
    # Flatten spatial dims if 4-D
    if dce_conc.ndim == 4:
        nx, ny, nz, nt = dce_conc.shape
        conc_flat = dce_conc.reshape(-1, nt)
        mask_flat = idif_mask.reshape(-1)
    else:
        conc_flat = dce_conc
        mask_flat = idif_mask.reshape(-1)

    cp_raw = np.nanmean(conc_flat[mask_flat, :], axis=0)

    if t is None:
        import warnings

        warnings.warn(
            "aif_from_idif(): no time vector given; fitting on frame indices, "
            "so t0/m1/m2 are in frames, not seconds. Pass t= (seconds).",
            UserWarning,
            stacklevel=2,
        )
        t = np.arange(len(cp_raw), dtype=float)

    return fit_aif(
        np.asarray(t, dtype=float),
        cp_raw,
        contrast_index=contrast_index,
        smooth_window=smooth_window,
        use_global=use_global,
        plot=plot,
    )
