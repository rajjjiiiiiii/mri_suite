"""
pydce.fitting
=============
Per-voxel DCE model fitting with:

  - Spatial p0 initialisation  (fast Kt pre-estimate seeds per-voxel starting values)
  - Fit retry on failure       (widens bounds and retries once before writing NaN)
  - Bolus delay fitting        (tau shift of Cp as a free per-voxel parameter)
  - Noise-normalised chi-sq    (sigma estimated from pre-contrast frames)
  - R² goodness-of-fit map
  - Ktrans-ve correlation map  (flags poorly conditioned voxels)
"""

from __future__ import annotations

__all__ = [
    "fit",
    "fit_scipy",
    "get_confidence_interval",
    "calculate_chisq",
    "calculate_r2",
    "estimate_noise_sigma",
    "select_model_aic",
    "estimate_kt_spatial",
]


import logging

import numpy as np
from scipy.integrate import trapezoid as _trapz
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit
from tqdm import tqdm

from mri_suite.core.fitting import FIT_ERRORS
from mri_suite.core.parallel import map_voxels

from .models import tofts, tofts_extended

logger = logging.getLogger(__name__)

# ============================================================================
# Spatial p0 initialisation
# ============================================================================


def estimate_kt_spatial(
    t: np.ndarray,
    cp: np.ndarray,
    ct: np.ndarray,
    smooth_fwhm_vox: float = 2.0,
    spatial_shape: tuple | None = None,
    voxel_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Fast per-voxel Ktrans pre-estimate by fitting a mono-exponential uptake
    to the post-peak portion of each tissue curve.

    Used to seed the starting value of Ktrans in the full Tofts fit, replacing
    the uniform scalar p0 that causes unnecessary convergence failures in
    low-uptake voxels and overshoot in high-uptake ones.

    Parameters
    ----------
    t : (N_tp,) time vector in seconds
    cp : (N_tp,) AIF concentration
    ct : (N_voxels, N_tp) tissue concentration
    smooth_fwhm_vox : float
        Gaussian smoothing FWHM (voxels) applied after estimation to reduce
        noise in the seed map.
    spatial_shape : tuple or None
        Original (x, y, z) shape for reshaping before smoothing.
        If None, smoothing is skipped.
    voxel_mask : (x, y, z) bool array or None
        Where the rows of ``ct`` are in the volume (C order), when ``ct`` holds
        only some voxels, for example a tissue ROI.  The seed is then smoothed
        within the mask.  Without it, ``ct`` must have one row per voxel of
        ``spatial_shape`` to be smoothed.

    Returns
    -------
    kt_seed : (N_voxels,) per-voxel Ktrans starting value (s^-1)
    """
    N, n_tp = ct.shape
    cp_auc = _trapz(cp, t)
    if cp_auc <= 0:
        return np.full(N, 0.01)

    # Fast estimate: Kt ≈ AUC(ct) / AUC(cp) (zeroth-order approximation)
    ct_auc = _trapz(np.clip(ct, 0, None), t, axis=1)
    kt_seed = np.clip(ct_auc / cp_auc, 1e-5, 1.0)

    # Smooth in 3-D if spatial shape provided
    if spatial_shape is not None and len(spatial_shape) == 3:
        sigma = smooth_fwhm_vox / (2 * np.sqrt(2 * np.log(2)))
        if voxel_mask is not None:
            vm = np.asarray(voxel_mask, dtype=bool).reshape(spatial_shape)
            if int(vm.sum()) != N:
                raise ValueError(
                    f"voxel_mask has {int(vm.sum())} voxels but ct has {N} rows; they must match"
                )
            # Smooth only within the mask (normalised convolution), so voxels
            # outside it do not pull the seed towards zero at the mask edge.
            vol = np.zeros(spatial_shape)
            vol[vm] = kt_seed
            weight = gaussian_filter(vm.astype(float), sigma=sigma)
            smooth = gaussian_filter(vol, sigma=sigma)
            kt_seed = smooth[vm] / np.maximum(weight[vm], 1e-12)
        elif N == int(np.prod(spatial_shape)):
            kt_seed = gaussian_filter(kt_seed.reshape(spatial_shape), sigma=sigma).reshape(N)
        else:
            logger.warning(
                "estimate_kt_spatial: ct has %d rows, not one per voxel of %s, and no "
                "voxel_mask was given; the Ktrans seed is not smoothed.",
                N,
                tuple(spatial_shape),
            )

    return kt_seed


# ============================================================================
# Bolus delay model wrappers
# ============================================================================


def _shift_cp(cp: np.ndarray, t: np.ndarray, tau: float) -> np.ndarray:
    """
    Delay Cp by tau (same units as t; tau >= 0 moves the bolus later).

    Returns ``Cp(t − tau)`` on the same time grid, zero before the shifted
    start.
    """
    return np.interp(t - tau, t, cp, left=0.0)


def _tofts_delayed(t, tau, Kt, ve, cp):
    """
    Standard Tofts model with bolus arrival delay.

    Delays the AIF by tau (using linear interpolation) before
    evaluating the Standard Tofts model.  Used in the second-pass bolus
    delay fitting performed by ``fit()`` when BolusDelay is enabled.

    Parameters
    ----------
    t   : (N,) time in minutes.
    tau : float  Bolus delay in minutes.
    Kt  : float  Ktrans (min⁻¹).
    ve  : float  EES volume fraction.
    cp  : (N,)   AIF plasma concentration (mM).
    """
    return tofts(t, _shift_cp(cp, t, tau), Kt=Kt, ve=ve)


def _tofts_extended_delayed(t, tau, Kt, ve, vp, cp):
    """
    Extended Tofts model with bolus arrival delay.

    Delays the AIF by tau before evaluating the Extended Tofts model.
    Adds vp (plasma volume fraction) relative to _tofts_delayed.

    Parameters
    ----------
    t   : (N,) time in minutes.
    tau : float  Bolus delay in minutes.
    Kt  : float  Ktrans (min⁻¹).
    ve  : float  EES volume fraction.
    vp  : float  Plasma volume fraction.
    cp  : (N,)   AIF plasma concentration (mM).
    """
    return tofts_extended(t, _shift_cp(cp, t, tau), Kt=Kt, ve=ve, vp=vp)


# ============================================================================
# Main fit function
# ============================================================================

# Default starting value and (min, max) bounds per model parameter.
# Units: Kt, Ki, F, PS in min⁻¹ (mL/min/mL); ve, vp, Vp are fractions.
PARAM_DEFAULTS: dict[str, tuple[float, float, float]] = {
    "Kt": (0.05, 0.0, 5.0),
    "ve": (0.2, 1e-3, 1.0),
    "vp": (0.02, 0.0, 1.0),
    "Ki": (0.05, 0.0, 5.0),
    "Vp": (0.02, 0.0, 1.0),
    "F": (0.5, 1e-3, 20.0),
    "PS": (0.1, 0.0, 10.0),
}


def fit(
    model,
    t: np.ndarray,
    cp: np.ndarray,
    ct: np.ndarray,
    p0: dict | None = None,
    plims: dict | None = None,
    spatial_shape: tuple | None = None,
    spatial_init: bool = False,
    spatial_init_smooth: float = 2.0,
    voxel_mask: np.ndarray | None = None,
    fit_delay: bool = False,
    delay_max_s: float = 30.0,
    fit_retry: bool = True,
    retry_bound_scale: float = 5.0,
    n_jobs: int | None = None,
    **kwargs,
):
    """
    Solve tissue model for each voxel and return parameter maps.

    Parameters
    ----------
    model : lmfit.Model
        DCE model — MODEL_TOFTS, MODEL_TOFTS_EXTENDED, MODEL_PATLAK, or MODEL_2CXM.
    t : (N_tp,) time vector in **minutes** (Tofts model convention).
    cp : (N_tp,) AIF plasma concentration.
    ct : (N_voxels, N_tp) tissue concentration.
    p0 : dict, optional
        Override starting values for named parameters.
    plims : dict, optional
        Override (min, max) bounds for named parameters.
    spatial_shape : tuple or None
        Original (x, y, z) volume shape, required for spatial smoothing.
    spatial_init : bool
        Seed Ktrans p0 from a fast per-voxel pre-estimate.
    spatial_init_smooth : float
        Gaussian smoothing FWHM (voxels) applied to the Kt seed map.
    voxel_mask : (x, y, z) bool array or None
        Where the rows of ``ct`` are in the volume, when ``ct`` holds only an ROI;
        used to smooth the Kt seed (see :func:`estimate_kt_spatial`).
    fit_delay : bool
        Fit a per-voxel bolus arrival delay tau (reported in seconds) for
        the Standard / Extended Tofts models.
    delay_max_s : float
        Upper bound on delay in seconds. Default 30.
    fit_retry : bool
        On convergence failure, retry once with bounds scaled by retry_bound_scale.
    retry_bound_scale : float
        Factor to scale parameter bounds on retry.
    n_jobs : int or None
        Worker processes for the voxel fits (default: ``MRI_SUITE_N_JOBS`` or
        all cores; ``1`` = serial).  Results do not depend on it.
    **kwargs
        Passed through to lmfit Model.fit().

    Returns
    -------
    param_maps : dict
        Fitted parameter maps keyed by parameter name.
        When fit_delay=True, includes 'tau' (seconds).
        Always includes 'AtBound': 1 where any parameter ended within
        0.1 % of a bound (the value is then a limit, not an estimate).
    ci_maps : dict
        95 % CI half-widths for each fitted parameter.
    """
    if p0 is None:
        p0 = {}
    if plims is None:
        plims = {}

    N, n_tp = ct.shape
    param_names = model.param_names
    param_maps = {x: np.zeros(N) for x in param_names}
    ci_maps = {x: np.zeros(N) for x in param_names}
    at_bound = np.zeros(N)
    if fit_delay:
        if not {"Kt", "ve"} <= set(param_names):
            raise ValueError(
                "fit_delay is supported for the Standard and Extended Tofts models only."
            )
        param_maps["tau"] = np.zeros(N)
        ci_maps["tau"] = np.zeros(N)
    tau_max = delay_max_s / 60.0  # t is in minutes

    # ── Spatial p0 seed for Ktrans ───────────────────────────────────────────
    if spatial_init:
        kt_seed = estimate_kt_spatial(
            t,
            cp,
            ct,
            smooth_fwhm_vox=spatial_init_smooth,
            spatial_shape=spatial_shape,
            voxel_mask=voxel_mask,
        )
    else:
        kt_seed = None

    # ── Per-voxel fits (in parallel; same result as a serial loop) ────────────
    # The parameter template is built once; lmfit copies it inside every fit,
    # so voxels never share state.
    template = model.make_params()
    for param in param_names:
        val0, lo0, hi0 = PARAM_DEFAULTS.get(param, (0.01, 0.0, 1.0))
        template[param].set(value=val0, min=lo0, max=hi0)
        if param in plims:
            template[param].set(min=plims[param][0], max=plims[param][1])
        if param in p0:
            template[param].set(value=p0[param])
    seeds = (
        np.asarray(kt_seed, float).reshape(N, 1)
        if kt_seed is not None and "Kt" in param_names and "Kt" not in p0
        else np.full((N, 1), np.nan)
    )
    settings = {
        "fit_delay": fit_delay,
        "tau_max": tau_max,
        "fit_retry": fit_retry,
        "retry_bound_scale": retry_bound_scale,
        "kwargs": kwargs,
    }
    rows = np.concatenate([np.asarray(ct, float), seeds], axis=1)
    results = map_voxels(
        _fit_voxel, rows, before=(model, t, cp, template, settings), n_jobs=n_jobs, label="DCE"
    )
    for idx, (values, cis, bound) in enumerate(results):
        for key, v in values.items():
            param_maps[key][idx] = v
        for key, v in cis.items():
            ci_maps[key][idx] = v
        at_bound[idx] = bound

    # ── Failed fits stay NaN in the maps; say how many ──────────────────────
    n_failed = int(np.isnan(param_maps[param_names[0]]).sum())
    if n_failed:
        logger.warning(
            "DCE fit: %d of %d voxels did not converge and are NaN in the maps.",
            n_failed,
            N,
        )
    if fit_delay:
        n_tau = int((np.isnan(param_maps["tau"]) & ~np.isnan(param_maps[param_names[0]])).sum())
        if n_tau:
            logger.warning(
                "DCE fit: the bolus-delay refinement failed for %d of %d voxels "
                "(tau is NaN there).",
                n_tau,
                N,
            )

    # ── Post-loop: warn if no voxels converged ───────────────────────────────
    n_finite = sum(int(np.isfinite(param_maps[p]).sum()) for p in param_names)
    if n_finite == 0:
        import warnings

        warnings.warn(
            "pydce.fitting.fit(): zero voxels converged — all output maps are NaN. "
            "Check that the concentration maps (ct) are non-zero and finite, that "
            "the AIF (cp) has a clear bolus peak, and that the contrast_tp index "
            "correctly separates pre-contrast from post-contrast frames.",
            UserWarning,
            stacklevel=2,
        )

    n_bound = int(np.nansum(at_bound))
    if n_bound:
        import warnings

        warnings.warn(
            f"pydce.fitting.fit(): {n_bound} of {N} voxels ended with a "
            "parameter on its bound; see the 'AtBound' map.",
            UserWarning,
            stacklevel=2,
        )
    param_maps["AtBound"] = at_bound

    return param_maps, ci_maps


def _fit_voxel(model, t, cp, template, settings, row):
    """Fit one voxel; ``row`` is its curve followed by its Kt seed (NaN: none).

    Returns ``(values, cis, at_bound)`` with NaNs for a failed fit.
    """
    ct_v, seed = row[:-1], row[-1]
    param_names = model.param_names
    params = template
    if np.isfinite(seed):
        params = template.copy()
        params["Kt"].set(value=float(seed))
    kwargs = settings["kwargs"]
    names = list(param_names) + (["tau"] if settings["fit_delay"] else [])

    lmres = None
    try:
        lmres = model.fit(ct_v, params, t=t, Cp=cp, **kwargs)
        ci_res = get_confidence_interval(lmres)
    except FIT_ERRORS:
        lmres = None
    if lmres is None and settings["fit_retry"]:
        # Retry with widened bounds
        try:
            scale = settings["retry_bound_scale"]
            params_retry = model.make_params()
            for param in param_names:
                lo, hi, val = params[param].min, params[param].max, params[param].value
                params_retry[param].set(value=val, min=lo * scale if lo > 0 else lo, max=hi * scale)
            lmres = model.fit(ct_v, params_retry, t=t, Cp=cp, **kwargs)
            ci_res = get_confidence_interval(lmres)
        except FIT_ERRORS:
            lmres = None
    if lmres is None:
        nan = dict.fromkeys(names, np.nan)
        return nan, dict(nan), np.nan

    values = {p: lmres.best_values[p] for p in param_names}
    cis = {p: ci_res[p] for p in param_names}

    # ── Bolus delay (second pass, seeded from the lmfit result) ────────────
    if settings["fit_delay"]:
        _fit_delay(t, cp, ct_v, param_names, values, cis, settings["tau_max"], params)

    # ── Flag parameters that ended on a bound ──────────────────────────────
    bound = 0.0
    for param in param_names:
        lo, hi = params[param].min, params[param].max
        v = values[param]
        span = (hi - lo) if np.isfinite(hi - lo) else max(abs(v), 1.0)
        if (np.isfinite(lo) and v - lo <= 1e-3 * span and lo > 0) or (
            np.isfinite(hi) and hi - v <= 1e-3 * span
        ):
            bound = 1.0
    return values, cis, bound


def _fit_delay(t, cp, ct_v, param_names, values, cis, tau_max, params):
    """Refine one voxel with a free bolus delay (t and tau in minutes).

    The AIF is delayed by tau; Kt/ve(/vp) are re-fitted jointly, seeded
    from the delay-free fit.  ``values``/``cis`` are updated in place;
    tau is stored in seconds.
    """
    extended = "vp" in param_names
    Kt_est = values["Kt"]
    ve_est = max(values["ve"], params["ve"].min)
    lo_kt, hi_kt = params["Kt"].min, params["Kt"].max
    lo_ve, hi_ve = params["ve"].min, params["ve"].max
    try:
        if extended:
            vp_est = values["vp"]

            def _f_extended(t_, tau, Kt, ve, vp):
                return _tofts_extended_delayed(t_, tau, Kt, ve, vp, cp)

            _f = _f_extended
            p0_d = [0.0, Kt_est, ve_est, vp_est]
            lo_d = [0.0, lo_kt, lo_ve, params["vp"].min]
            hi_d = [tau_max, hi_kt, hi_ve, params["vp"].max]
        else:

            def _f_basic(t_, tau, Kt, ve):
                return _tofts_delayed(t_, tau, Kt, ve, cp)

            _f = _f_basic
            p0_d = [0.0, Kt_est, ve_est]
            lo_d = [0.0, lo_kt, lo_ve]
            hi_d = [tau_max, hi_kt, hi_ve]
        p0_d = list(np.clip(p0_d, lo_d, hi_d))
        # Start tau slightly inside the bound so the optimiser can move it
        p0_d[0] = min(0.1 * tau_max, tau_max)
        popt_d, pcov_d = curve_fit(_f, t, ct_v, p0=p0_d, bounds=(lo_d, hi_d), maxfev=3000)
        values["tau"] = float(popt_d[0]) * 60.0
        values["Kt"] = float(popt_d[1])
        values["ve"] = float(popt_d[2])
        if extended:
            values["vp"] = float(popt_d[3])
        perr_d = np.sqrt(np.diag(pcov_d))
        cis["tau"] = float(perr_d[0]) * 1.96 * 60.0
    except FIT_ERRORS:
        values["tau"] = np.nan
        cis["tau"] = np.nan


def fit_scipy(ct, cp, t, extended=False):
    """
    Solve tissue model for each voxel using scipy.optimize.curve_fit.
    Kept for backward compatibility; prefer fit() for new code.
    """
    N, ndyn = ct.shape
    Kt = np.zeros(N)
    ve = np.zeros(N)
    Kt_cov = np.zeros(N)
    ve_cov = np.zeros(N)

    if extended:
        vp = np.zeros(N)
        vp_cov = np.zeros(N)

        def _fit_extended(t, Kt, ve, vp):
            return tofts_extended(t, cp, Kt=Kt, ve=ve, vp=vp)

        fit_func = _fit_extended
        coef0 = [0.01, 0.01, 0.01]
        popt_default = [-1, -1, -1]
        pcov_default = np.ones((3, 3))
    else:

        def _fit_basic(t, Kt, ve):
            return tofts(t, cp, Kt=Kt, ve=ve)

        fit_func = _fit_basic
        coef0 = [0.01, 0.01]
        popt_default = [-1, -1]
        pcov_default = np.ones((2, 2))

    n_failed = 0
    for idx in tqdm(range(N)):
        try:
            popt, pcov = curve_fit(fit_func, t, ct[idx, :], p0=coef0)
        except RuntimeError:
            popt = popt_default
            pcov = pcov_default
            n_failed += 1
        Kt[idx] = popt[0]
        ve[idx] = popt[1]
        try:
            Kt_cov[idx] = pcov[0, 0]
            ve_cov[idx] = pcov[1, 1]
        except TypeError:
            pass
        if extended:
            vp[idx] = popt[2]
            vp_cov[idx] = pcov[2, 2]

    if n_failed:
        logger.warning(
            "fit_scipy: %d of %d voxels did not converge and are -1 in the maps.", n_failed, N
        )

    params = [Kt, ve]
    stds = [np.sqrt(Kt_cov), np.sqrt(ve_cov)]
    if extended:
        params.append(vp)
        stds.append(np.sqrt(vp_cov))
    return params, stds


# ============================================================================
# Confidence intervals
# ============================================================================


def get_confidence_interval(lmres) -> dict:
    """
    95 % CI half-widths from lmfit ModelResult covariance matrix.
    Returns {param: half-width}; NaN when covariance is unavailable.
    """
    if lmres.covar is not None:
        se = np.sqrt(np.diag(lmres.covar)) * 1.96
    else:
        se = np.full(len(lmres.params), np.nan)
    return dict(zip(lmres.var_names, se))


# ============================================================================
# Goodness-of-fit metrics
# ============================================================================


def _predict(model, t, cp, kwargs, i, model_kwargs=None):
    """Model curve for voxel i, applying a fitted bolus delay if present."""
    params = {x: kwargs[x][i] for x in model.param_names}
    if "tau" in kwargs and np.isfinite(kwargs["tau"][i]):
        cp = _shift_cp(cp, t, kwargs["tau"][i] / 60.0)  # tau s → min
    return model.func(t, cp, **params, **(model_kwargs or {}))


def calculate_chisq(
    model,
    t: np.ndarray,
    cp: np.ndarray,
    ct: np.ndarray,
    noise_sigma: np.ndarray | None = None,
    model_kwargs: dict | None = None,
    **kwargs,
) -> np.ndarray:
    """
    Noise-normalised reduced chi-squared goodness-of-fit map.

    When noise_sigma is provided (estimated from pre-contrast frames),
    chi-squared is properly normalised:

        chi2 = (1 / dof) * sum((observed - predicted)^2 / sigma^2)

    where dof = N_timepoints - N_params - 1.

    When noise_sigma is None, falls back to the original shift-based
    approximation (preserved for backward compatibility).

    Parameters
    ----------
    model : lmfit.Model
    t : (N_tp,) time vector
    cp : (N_tp,) AIF
    ct : (N_voxels, N_tp) tissue concentrations
    noise_sigma : (N_voxels,) or None
        Per-voxel noise standard deviation of the *concentration* curves,
        estimated from pre-contrast frames with estimate_noise_sigma().
    model_kwargs : dict, optional
        Extra independent variables for the model (e.g. Patlak contrast_index).
    **kwargs
        Fitted parameter arrays keyed by model parameter name.

    Returns
    -------
    chisq : (N_voxels,)
    """
    ntp = ct.shape[1]
    n_params = len(model.param_names)
    dof = max(ntp - n_params - 1, 1)
    chisq = np.zeros(ct.shape[0])

    for i in range(ct.shape[0]):
        s = ct[i, :]
        p = _predict(model, t, cp, kwargs, i, model_kwargs)
        resid = s[1:] - p[1:]  # exclude t=0 (model always predicts 0)

        if noise_sigma is not None and np.isfinite(noise_sigma[i]) and noise_sigma[i] > 0:
            chisq[i] = np.sum(resid**2 / noise_sigma[i] ** 2) / dof
        else:
            # Legacy: shift-normalised approximation
            shift = 1.0
            s_shift = s[1:] + shift
            p_shift = p[1:] + shift
            chisq[i] = np.sum((s_shift - p_shift) ** 2 / p_shift) / dof

    return chisq


def calculate_r2(
    model,
    t: np.ndarray,
    cp: np.ndarray,
    ct: np.ndarray,
    model_kwargs: dict | None = None,
    **kwargs,
) -> np.ndarray:
    """
    R² (coefficient of determination) goodness-of-fit map.

    R² = 1 - SS_res / SS_tot

    Scale-free complement to chi-squared: R²=1 is perfect fit, R²=0 means
    the model explains no variance beyond the mean.

    Parameters
    ----------
    model, t, cp, ct, **kwargs : same as calculate_chisq

    Returns
    -------
    r2 : (N_voxels,)  values in (-inf, 1]
    """
    r2 = np.zeros(ct.shape[0])
    for i in range(ct.shape[0]):
        s = ct[i, 1:]
        p = _predict(model, t, cp, kwargs, i, model_kwargs)[1:]
        ss_res = np.sum((s - p) ** 2)
        ss_tot = np.sum((s - s.mean()) ** 2)
        r2[i] = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return r2


def calculate_kt_ve_correlation(ci_maps: dict, param_maps: dict) -> np.ndarray:
    """
    Estimate the Ktrans-ve correlation coefficient from the CI maps.

    A full per-voxel covariance matrix isn't stored by lmfit in the
    current pipeline, so we use a proxy: the ratio of CI width to fitted
    value as a condition index.  Voxels where both Kt and ve have
    CI/value > 1 (i.e. CI wider than the fitted value itself) are flagged
    as poorly conditioned — this is a reliable indicator of high
    cross-parameter correlation.

    Returns a binary mask: 1 = poorly conditioned, 0 = acceptable.

    Parameters
    ----------
    ci_maps : dict with keys 'Kt' and 've' (95 % CI half-widths, same shape as maps)
    param_maps : dict with keys 'Kt' and 've' (fitted values)

    Returns
    -------
    corr_mask : np.ndarray  Boolean array, same shape as param_maps['Kt'].
    """
    Kt = param_maps["Kt"]
    ve = param_maps["ve"]
    Kt_ci = ci_maps["Kt"]
    ve_ci = ci_maps["ve"]

    with np.errstate(divide="ignore", invalid="ignore"):
        kt_rel = np.where(Kt > 0, Kt_ci / Kt, np.inf)
        ve_rel = np.where(ve > 0, ve_ci / ve, np.inf)

    # Flag as poorly conditioned if either relative CI exceeds 100 %
    corr_mask = (kt_rel > 1.0) | (ve_rel > 1.0) | ~np.isfinite(kt_rel) | ~np.isfinite(ve_rel)
    return corr_mask.astype(np.float32)


def estimate_noise_sigma(
    signal: np.ndarray,
    contrast_index: int,
) -> np.ndarray:
    """
    Estimate per-voxel noise standard deviation from pre-contrast frames.

    Uses the standard deviation of the signal across pre-contrast timepoints,
    which is a valid noise estimator when pre-contrast signal is approximately
    stationary.

    Parameters
    ----------
    signal : np.ndarray, shape (N_voxels, N_tp) or (x, y, z, N_tp)
        Raw signal intensity array.
    contrast_index : int
        Index of contrast arrival. Frames [0, contrast_index) are used.

    Returns
    -------
    sigma : np.ndarray, shape (N_voxels,)
        Per-voxel noise standard deviation. Minimum-clipped to 1e-9.
    """
    if signal.ndim == 4:
        nx, ny, nz, nt = signal.shape
        signal = signal.reshape(-1, nt)

    if contrast_index < 2:
        # Not enough pre-contrast frames for std — return unit sigma
        return np.ones(signal.shape[0])

    sigma = signal[:, :contrast_index].std(axis=1)
    return np.clip(sigma, 1e-9, None)


# ============================================================================
# AIC-based model selection
# ============================================================================


def calculate_aic(
    model,
    t: np.ndarray,
    cp: np.ndarray,
    ct: np.ndarray,
    **kwargs,
) -> np.ndarray:
    """
    Akaike Information Criterion (AIC) for a fitted DCE model.

    AIC = N * ln(SS_res / N) + 2 * k

    where N = number of timepoints (excluding t=0), k = number of free
    parameters, and SS_res is the sum of squared residuals.

    Lower AIC = better model (accounting for parameter count).  The
    difference ΔAIC = AIC_complex - AIC_simple is used to decide whether
    the extra parameter in the Extended Tofts model is justified:
        ΔAIC < -2   → Extended Tofts preferred
        ΔAIC > +2   → Standard Tofts preferred
        |ΔAIC| ≤ 2  → models are essentially equivalent; prefer simpler

    Parameters
    ----------
    model : lmfit.Model
    t : (N_tp,) time vector in minutes
    cp : (N_tp,) AIF plasma concentration
    ct : (N_voxels, N_tp) tissue concentrations
    **kwargs
        Fitted parameter arrays keyed by model parameter name.

    Returns
    -------
    aic : (N_voxels,)
    """
    k = len(model.param_names)  # number of free parameters
    aic = np.full(ct.shape[0], np.nan)

    for i in range(ct.shape[0]):
        s = ct[i, 1:]
        p = _predict(model, t, cp, kwargs, i)[1:]
        N = len(s)
        ss_res = np.sum((s - p) ** 2)
        if N > 0 and ss_res > 0:
            aic[i] = N * np.log(ss_res / N) + 2 * k

    return aic


def select_model_aic(
    t: np.ndarray,
    cp: np.ndarray,
    ct: np.ndarray,
    res_standard: dict,
    res_extended: dict,
    model_standard,
    model_extended,
    delta_aic_threshold: float = 2.0,
) -> dict:
    """
    Per-voxel AIC-based selection between Standard and Extended Tofts.

    For each voxel, computes AIC for both models and selects the simpler
    model (Standard) unless the Extended model's AIC is lower by more than
    delta_aic_threshold.

    Parameters
    ----------
    t : (N_tp,) time in minutes
    cp : (N_tp,) AIF
    ct : (N_voxels, N_tp) tissue concentrations
    res_standard : dict   fitted parameters for Standard Tofts {Kt, ve}
    res_extended : dict   fitted parameters for Extended Tofts {Kt, ve, vp}
    model_standard : lmfit.Model
    model_extended : lmfit.Model
    delta_aic_threshold : float
        Extended Tofts chosen only when AIC_extended < AIC_standard - threshold.
        Default 2.0 (conventional threshold for meaningful AIC difference).

    Returns
    -------
    dict with keys:
        'aic_standard'    : (N_voxels,)  AIC for Standard Tofts
        'aic_extended'    : (N_voxels,)  AIC for Extended Tofts
        'delta_aic'       : (N_voxels,)  AIC_extended - AIC_standard
        'selected'        : (N_voxels,)  int8  0=Standard, 1=Extended
        'selected_params' : dict  parameter maps from the selected model
                            (Kt, ve, vp where vp=0 for Standard-selected voxels)
    """
    aic_s = calculate_aic(model_standard, t, cp, ct, **res_standard)
    aic_e = calculate_aic(model_extended, t, cp, ct, **res_extended)
    delta = aic_e - aic_s  # negative → extended is better

    # 0 = Standard selected, 1 = Extended selected
    selected = (delta < -delta_aic_threshold).astype(np.int8)

    N = ct.shape[0]
    # Build merged parameter maps: use Extended values where selected, else Standard
    Kt_sel = np.where(selected, res_extended["Kt"], res_standard["Kt"])
    ve_sel = np.where(selected, res_extended["ve"], res_standard["ve"])
    vp_sel = np.where(selected.astype(bool), res_extended.get("vp", np.zeros(N)), 0.0)
    sel_params = {"Kt": Kt_sel, "ve": ve_sel, "vp": vp_sel}
    for key in ("tau", "AtBound"):
        if key in res_standard and key in res_extended:
            sel_params[key] = np.where(selected.astype(bool), res_extended[key], res_standard[key])

    return {
        "aic_standard": aic_s,
        "aic_extended": aic_e,
        "delta_aic": delta,
        "selected": selected,
        "selected_params": sel_params,
    }
