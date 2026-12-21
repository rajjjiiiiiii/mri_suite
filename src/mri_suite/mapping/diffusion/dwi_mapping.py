"""
DWI Mapping — ADC, IVIM, and DTI
==================================
Pixel-wise diffusion fitting for three models:

  Model  | Input              | Output maps
  -------|--------------------|--------------------------------------------
  adc    | b-values (s/mm²)   | ADC (mm²/s)
  ivim   | b-values (s/mm²)   | D, D*, f  (two-stage fit)
  dti    | b-values + bvecs   | MD, FA, AD, RD, tensor (6 elements)

Design notes
------------
ADC and IVIM follow the same ModelSpec / _run_fitting pattern as
t1_t2_mapping.py.  DTI is fundamentally a matrix problem (log-linear
weighted least squares per voxel) and uses a dedicated loop and solver
rather than curve_fit.

Units
-----
  ADC / D / D*  : mm²/s  (stored as-is; typical brain ADC ~0.7e-3 mm²/s)
  Diffusion tensor elements : mm²/s
  FA            : dimensionless [0, 1]
  b-values      : s/mm²
  b-vectors     : unit vectors (3,) per volume, shape (N, 3)

Quick start
-----------
    from mri_suite.mapping.diffusion.dwi_mapping import calculate_adc, calculate_ivim, calculate_dti

    # Mono-exponential ADC
    out = calculate_adc("sub01_DWI.nii.gz",
                        b_vals=[0, 500, 1000])

    # Bi-exponential IVIM (two-stage)
    out = calculate_ivim("sub01_DWI.nii.gz",
                         b_vals=[0, 10, 20, 50, 100, 200, 500, 800, 1000],
                         ivim_split_b=200)

    # DTI
    out = calculate_dti("sub01_DTI.nii.gz",
                        b_vals=[0, 0, ..., 1000, 1000, ...],
                        b_vecs=bvec_array)   # shape (N, 3)

    # Diagnostic plot (ADC / IVIM)
    from mri_suite.mapping.diffusion.dwi_mapping import check_fit
    fig, ax = check_fit(out, x=64, y=80, z=5)
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

from mri_suite.core.batch_fit import batch_least_squares, check_solver
from mri_suite.core.fitting import FIT_ERRORS, warn_failed_fits
from mri_suite.core.io import load_ants, save_nifti, to_ants
from mri_suite.core.parallel import map_voxels

logger = logging.getLogger(__name__)

# ============================================================================
# I/O helpers  (mirrors t1_t2_mapping.py conventions)
# ============================================================================
__all__ = [
    "calculate_adc",
    "calculate_ivim",
    "calculate_dti",
    "calculate_dki",
    "calculate_fwe_dti",
    "check_fit",
    "plot_dti_summary",
]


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


def _out_path(outdir: str, img_path: Path, tag: str, suffix: str) -> Path:
    stem = img_path.name.split(".")[0]
    ext = "." + ".".join(img_path.name.split(".")[1:])
    return Path(outdir) / f"{stem}-{tag}{suffix}{ext}"


def _uid(base: str, n: int) -> str:
    return f"{base}.{n}"


# ============================================================================
# ── MONO-EXPONENTIAL ADC ─────────────────────────────────────────────────────
#
#   S(b) = S0 · exp(-b · ADC)
#
# Fit in log-space (weighted linear regression) for stability, with a
# fall-through to nonlinear curve_fit for voxels where the log transform
# fails (e.g. near-zero signal at high b).
# ============================================================================


def _adc_loglin(b_vals: np.ndarray, signal: np.ndarray) -> tuple[float, float]:
    """
    Log-linear ADC fit:  ln S = ln S0 - b·ADC.
    Returns (S0, ADC).  Falls back to (0, 0) on failure.
    """
    pos = signal > 0
    if pos.sum() < 2:
        return 0.0, 0.0
    b_pos = b_vals[pos]
    ln_sig = np.log(signal[pos])
    # Weighted least squares: weight by signal magnitude
    w = signal[pos]
    W = np.diag(w)
    A = np.column_stack([np.ones_like(b_pos), -b_pos])
    try:
        coeffs, _, _, _ = np.linalg.lstsq(W @ A, W @ ln_sig, rcond=None)
        s0 = float(np.exp(coeffs[0]))
        adc = float(coeffs[1])
        if adc < 0 or not np.isfinite(adc):
            return 0.0, 0.0
        return s0, adc
    except np.linalg.LinAlgError:
        return 0.0, 0.0


def _fit_adc_pixel(
    b_vals: np.ndarray,
    signal: np.ndarray,
    adc_max: float,
) -> tuple[float, float, float]:
    """
    Returns (S0, ADC, ADC_std).
    Uses log-linear fit; ADC_std estimated via nonlinear pcov if log-lin
    succeeds, otherwise zero.
    """
    s0, adc = _adc_loglin(b_vals, signal)
    if adc <= 0 or adc > adc_max:
        return 0.0, 0.0, 0.0

    # Refine with nonlinear fit to get uncertainty estimate
    try:

        def _f(b, s0_, adc_):
            return s0_ * np.exp(-b * adc_)

        popt, pcov = curve_fit(
            _f,
            b_vals,
            signal,
            p0=[s0, adc],
            bounds=([0.0, 0.0], [np.inf, adc_max]),
            maxfev=3000,
        )
        perr = np.sqrt(np.diag(pcov))
        adc_std = float(perr[1]) if np.isfinite(perr[1]) else 0.0
        return float(popt[0]), float(popt[1]), adc_std
    except (RuntimeError, ValueError):
        return s0, adc, 0.0


def _adc_func(b: np.ndarray, s0: float, adc: float) -> np.ndarray:
    """Mono-exponential diffusion signal ``S0·exp(-b·ADC)``."""
    return s0 * np.exp(-b * adc)


def _fit_adc_batched(b_vals: np.ndarray, signals: np.ndarray, adc_max: float) -> np.ndarray:
    """
    :func:`_fit_adc_pixel` for every voxel at once (``solver="batched"``):
    the same log-linear start, bounds and failure rules.  Where the
    nonlinear refinement fails, the log-linear values are kept with
    ``ADC_std = 0``, as in :func:`_fit_adc_pixel`.

    Returns ``(n_vox, 3)``: S0, ADC, ADC_std.
    """
    n = signals.shape[0]
    out = np.zeros((n, 3))
    if n == 0:
        return out
    s0, adc = _adc_loglin_batched(b_vals, signals)
    idx = np.flatnonzero((adc > 0) & (adc <= adc_max))
    if idx.size == 0:
        return out
    out[idx, 0], out[idx, 1] = s0[idx], adc[idx]
    fit = batch_least_squares(
        _adc_func,
        b_vals,
        signals[idx],
        np.column_stack([s0[idx], adc[idx]]),
        ([0.0, 0.0], [np.inf, adc_max]),
    )
    ok = idx[fit.ok]
    out[ok, :2] = fit.popt[fit.ok]
    out[ok, 2] = fit.perr[fit.ok, 1]
    return out


def calculate_adc(
    input_image: str,
    b_vals: list[float] | np.ndarray,
    outdir: str = "./",
    adc_max: float = 4e-3,
    mask: np.ndarray | None = None,
    n_jobs: int | None = None,
    solver: str = "scipy",
) -> dict:
    """
    Mono-exponential ADC mapping:  S(b) = S0·exp(-b·ADC).

    Parameters
    ----------
    input_image : str
        4-D NIfTI, 4th dim = diffusion volumes in b-value order.
    b_vals : array-like
        b-values in s/mm², length must match 4th image dimension.
        Include at least one b=0.
    outdir : str
        Output directory.
    adc_max : float
        Upper clipping limit for ADC (mm²/s).  Default 4e-3 (4×10⁻³ mm²/s).
    mask : np.ndarray or None
        Boolean (x, y, z).  Defaults to S(b=0) > 0.

    n_jobs : int or None
        Worker processes for the voxel-wise fit (``None``: ``MRI_SUITE_N_JOBS``
        or all cores; ``1``: serial).  Results do not depend on it.
    solver : {"scipy", "batched"}
        ``"scipy"`` (default): ``curve_fit`` voxel by voxel.  ``"batched"``:
        all voxels at once with
        :func:`mri_suite.core.batch_fit.batch_least_squares`; the same
        log-linear start, bounds and failure rules, and the same maps to
        within the fit tolerance.  ``n_jobs`` is not used.

    Returns
    -------
    dict
        'adc'     : (x, y, z) ADC map (mm²/s)
        'adc_std' : (x, y, z) ADC uncertainty (mm²/s)
        'adc_msk' : (x, y, z) quality mask
        's0'      : (x, y, z) S0 map
        'b_vals'  : b-values used
        'im'      : raw image array
        'model'   : 'adc'
    """
    solver = check_solver(solver)
    os.makedirs(outdir, exist_ok=True)
    b_vals = np.asarray(b_vals, dtype=float)
    img_path = Path(input_image)
    im, im_arr, spacing3, origin3 = _load_image(input_image)
    base_json = _load_json(input_image)
    nx, ny, nz, n_vols = im_arr.shape

    assert n_vols == len(b_vals), f"b_vals length {len(b_vals)} != image 4th dim {n_vols}"

    # Default mask: use b=0 volume (lowest b)
    b0_idx = int(np.argmin(b_vals))
    if mask is None:
        mask = im_arr[..., b0_idx] > 0

    adc_map = np.zeros((nx, ny, nz), dtype=np.float32)
    adc_std = np.zeros((nx, ny, nz), dtype=np.float32)
    s0_map = np.zeros((nx, ny, nz), dtype=np.float32)

    voxels = np.argwhere(mask)
    logger.info(f"[ADC] Fitting {len(voxels):,} voxels …")

    if solver == "batched":
        fits = _fit_adc_batched(b_vals, im_arr[mask].astype(np.float64), adc_max)
    else:
        fits = np.asarray(
            map_voxels(
                _fit_adc_pixel,
                im_arr[mask],
                before=(b_vals,),
                after=(adc_max,),
                n_jobs=n_jobs,
                label="ADC",
            ),
            dtype=np.float64,
        )
    if len(voxels):
        s0_map[mask], adc_map[mask], adc_std[mask] = fits.T
        warn_failed_fits(
            logger, "ADC fit", fits[:, 1] == 0, "ADC is 0 there and adc_msk is 1 (see adc_max)"
        )
        n_no_std = int(np.count_nonzero((fits[:, 1] > 0) & (fits[:, 2] == 0)))
        if n_no_std:
            logger.warning(
                "ADC fit: no uncertainty for %d of %d voxels (the nonlinear refinement "
                "failed or its covariance is undefined); adc_std is 0 there.",
                n_no_std,
                len(voxels),
            )

    adc_map[~mask] = 0.0
    adc_msk = ((adc_map == 0.0) | (adc_map >= adc_max) | ~np.isfinite(adc_std)).astype(np.float32)

    # Save
    base_uid = base_json.get("SeriesInstanceUID", "")
    base_sop = base_json.get("SOPInstanceUID", "")
    base_desc = base_json.get("SeriesDescription", "DWI")

    for arr, suffix, n, desc, units in [
        (adc_map, "-adc", 1, f"{base_desc} [ADC]", "mm2/s"),
        (adc_std, "-adc_std", 2, f"{base_desc} [ADC std]", "mm2/s"),
        (adc_msk, "-adc_msk", 3, f"{base_desc} [ADC mask]", "UNK"),
        (s0_map, "-s0", 4, f"{base_desc} [S0]", "a.u."),
    ]:
        _save_nifti(
            arr,
            spacing3,
            origin3,
            _out_path(outdir, img_path, "adc", suffix),
            base_json,
            {
                "SeriesInstanceUID": _uid(base_uid, n),
                "SOPInstanceUID": _uid(base_sop, n),
                "Units": units,
                "SeriesDescription": desc,
            },
        )

    logger.info(f"[ADC] Done.  Outputs written to '{outdir}'.")
    return {
        "adc": adc_map,
        "adc_std": adc_std,
        "adc_msk": adc_msk,
        "s0": s0_map,
        "b_vals": b_vals,
        "im": im_arr,
        "model": "adc",
    }


# ============================================================================
# ── BI-EXPONENTIAL IVIM ──────────────────────────────────────────────────────
#
#   S(b) = S0 · [ f·exp(-b·(D + D*))  +  (1-f)·exp(-b·D) ]
#
# Two-stage fit (Jalnefjord et al. / Le Bihan):
#   Stage 1 — fit D using only high-b volumes (b ≥ split_b), where
#              pseudodiffusion contribution is negligible.
#              S_high(b) ≈ S0·(1-f)·exp(-b·D)  → log-linear for D.
#   Stage 2 — fix D, fit f and D* over all b-values via curve_fit.
#
# This two-stage approach is far more stable than fitting all three
# parameters simultaneously, which suffers from strong D/D* correlation.
# ============================================================================


def _ivim_func_fixed_D(b: np.ndarray, s0: float, f: float, d_star: float, D: float) -> np.ndarray:
    """Full IVIM model with D fixed (passed as closure arg, not fitted)."""
    return s0 * (f * np.exp(-b * (D + d_star)) + (1.0 - f) * np.exp(-b * D))


def _fit_ivim_pixel(
    b_vals: np.ndarray,
    signal: np.ndarray,
    split_b: float,
    d_max: float,
    d_star_max: float,
) -> tuple[float, float, float, float, float]:
    """
    Two-stage IVIM fit.

    Returns
    -------
    D, D_star, f, S0, D_std   (D_std from stage-1 log-linear uncertainty)
    All in mm²/s and fraction units.  Returns zeros on failure.
    """
    # ---- Stage 1: fit D at high b ----------------------------------------
    hi = b_vals >= split_b
    if hi.sum() < 2:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    s0_hi, D = _adc_loglin(b_vals[hi], signal[hi])
    if D <= 0 or D > d_max:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    # ---- Stage 2: fix D, fit S0 / f / D* over all b ---------------------
    def _f(b, s0, f, d_star):
        return _ivim_func_fixed_D(b, s0, f, d_star, D)

    s0_guess = (
        float(signal[b_vals == b_vals.min()].mean())
        if (b_vals == b_vals.min()).any()
        else float(np.max(signal))
    )
    p0 = [s0_guess, 0.1, 10e-3]
    bounds = ([0.0, 0.0, D], [np.inf, 0.7, d_star_max])

    try:
        popt, pcov = curve_fit(
            _f,
            b_vals,
            signal,
            p0=p0,
            bounds=bounds,
            maxfev=5000,
        )
        d_std = 0.0  # D fixed in stage 2; no pcov for it
        s0_fit = float(popt[0])
        f_fit = float(np.clip(popt[1], 0.0, 1.0))
        ds_fit = float(popt[2])
        return D, ds_fit, f_fit, s0_fit, d_std
    except (RuntimeError, ValueError):
        return 0.0, 0.0, 0.0, 0.0, 0.0


def _adc_loglin_batched(b_vals: np.ndarray, signals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    :func:`_adc_loglin` for every row of ``signals`` at once: the same
    signal-weighted log-linear fit over the positive samples, solved through
    its 2×2 normal equations.  Returns ``(S0, ADC)``; ``(0, 0)`` where the
    fit fails, as in :func:`_adc_loglin`.
    """
    pos = signals > 0
    w2 = np.where(pos, signals, 0.0) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        ln_s = np.log(np.where(pos, signals, 1.0))
        s_w, s_b, s_bb = w2.sum(1), (w2 * b_vals).sum(1), (w2 * b_vals**2).sum(1)
        s_y, s_by = (w2 * ln_s).sum(1), (w2 * b_vals * ln_s).sum(1)
        # minimise sum w^2 (ln S - c0 + b c1)^2 -> [[s_w, -s_b], [-s_b, s_bb]] c = [s_y, -s_by]
        det = s_w * s_bb - s_b**2
        c0 = (s_bb * s_y - s_b * s_by) / det
        adc = (s_b * s_y - s_w * s_by) / det
        s0 = np.exp(c0)
    ok = (
        (pos.sum(1) >= 2)
        & (det > 1e-12 * s_w * s_bb)
        & np.isfinite(adc)
        & np.isfinite(s0)
        & (adc >= 0)
    )
    return np.where(ok, s0, 0.0), np.where(ok, adc, 0.0)


def _fit_ivim_batched(
    b_vals: np.ndarray,
    signals: np.ndarray,
    split_b: float,
    d_max: float,
    d_star_max: float,
) -> np.ndarray:
    """
    :func:`_fit_ivim_pixel` for every voxel at once (``solver="batched"``):
    the same two stages, starts and bounds (the D* lower bound is each
    voxel's own D) and zeros wherever the per-voxel fit would fail.

    Returns ``(n_vox, 5)``: D, D_star, f, S0, D_std.
    """
    n = signals.shape[0]
    out = np.zeros((n, 5))
    hi = b_vals >= split_b
    if n == 0 or hi.sum() < 2:
        return out
    _, D = _adc_loglin_batched(b_vals[hi], signals[:, hi])
    lowest = b_vals == b_vals.min()
    s0_guess = signals[:, lowest].mean(axis=1)
    lower = np.column_stack([np.zeros(n), np.zeros(n), D])
    upper = np.tile([np.inf, 0.7, d_star_max], (n, 1))
    p0 = np.column_stack([s0_guess, np.full(n, 0.1), np.full(n, 10e-3)])
    # rows curve_fit would refuse: bad D, empty or inverted bounds, a start outside them
    go = (
        (D > 0)
        & (D <= d_max)
        & np.all(lower < upper, axis=1)
        & np.all((p0 >= lower) & (p0 <= upper), axis=1)
        & np.all(np.isfinite(signals), axis=1)
    )
    idx = np.flatnonzero(go)
    if idx.size == 0:
        return out
    fit = batch_least_squares(
        _ivim_func_fixed_D,
        b_vals,
        signals[idx],
        p0[idx],
        (lower[idx], upper[idx]),
        extra=(D[idx],),
    )
    ok = idx[fit.ok]
    popt = fit.popt[fit.ok]
    out[ok, 0] = D[ok]
    out[ok, 1] = popt[:, 2]
    out[ok, 2] = np.clip(popt[:, 1], 0.0, 1.0)
    out[ok, 3] = popt[:, 0]
    return out


def calculate_ivim(
    input_image: str,
    b_vals: list[float] | np.ndarray,
    outdir: str = "./",
    ivim_split_b: float = 200.0,
    d_max: float = 4e-3,
    d_star_max: float = 0.1,
    mask: np.ndarray | None = None,
    n_jobs: int | None = None,
    solver: str = "scipy",
) -> dict:
    """
    Bi-exponential IVIM mapping (two-stage fit).

    Parameters
    ----------
    input_image : str
        4-D NIfTI, 4th dim = diffusion volumes in b-value order.
    b_vals : array-like
        b-values in s/mm².  Recommend including b = 0, 10, 20, 50, 100,
        200, 400, 800 for reliable IVIM separation.
    outdir : str
        Output directory.
    ivim_split_b : float
        b-value threshold separating stage-1 (high-b, pure D) from stage-2
        (all b, fit f and D*).  Default 200 s/mm².
    d_max : float
        Upper clipping limit for D (mm²/s).  Default 4e-3.
    d_star_max : float
        Upper clipping limit for D* (mm²/s).  Default 0.1 (100×10⁻³).
    mask : np.ndarray or None
        Boolean (x, y, z).

    n_jobs : int or None
        Worker processes for the voxel-wise fit (``None``: ``MRI_SUITE_N_JOBS``
        or all cores; ``1``: serial).  Results do not depend on it.
    solver : {"scipy", "batched"}
        ``"scipy"`` (default): ``curve_fit`` voxel by voxel.  ``"batched"``:
        all voxels at once with
        :func:`mri_suite.core.batch_fit.batch_least_squares`; the same two
        stages, starts and bounds, and the same maps to within the fit
        tolerance.  ``n_jobs`` is not used.

    Returns
    -------
    dict
        'D'       : tissue diffusivity map (mm²/s)
        'D_star'  : pseudodiffusion coefficient map (mm²/s)
        'f'       : perfusion fraction map [0, 1]
        's0'      : S0 map
        'd_msk'   : quality mask (D)
        'b_vals'  : b-values used
        'im'      : raw image array
        'model'   : 'ivim'
    """
    solver = check_solver(solver)
    os.makedirs(outdir, exist_ok=True)
    b_vals = np.asarray(b_vals, dtype=float)
    img_path = Path(input_image)
    im, im_arr, spacing3, origin3 = _load_image(input_image)
    base_json = _load_json(input_image)
    nx, ny, nz, n_vols = im_arr.shape

    assert n_vols == len(b_vals), f"b_vals length {len(b_vals)} != image 4th dim {n_vols}"

    b0_idx = int(np.argmin(b_vals))
    if mask is None:
        mask = im_arr[..., b0_idx] > 0

    D_map = np.zeros((nx, ny, nz), dtype=np.float32)
    Ds_map = np.zeros((nx, ny, nz), dtype=np.float32)
    f_map = np.zeros((nx, ny, nz), dtype=np.float32)
    s0_map = np.zeros((nx, ny, nz), dtype=np.float32)

    voxels = np.argwhere(mask)
    logger.info(f"[IVIM] Fitting {len(voxels):,} voxels (split b={ivim_split_b} s/mm²) …")

    if solver == "batched":
        fits = _fit_ivim_batched(
            b_vals, im_arr[mask].astype(np.float64), ivim_split_b, d_max, d_star_max
        )
    else:
        fits = np.asarray(
            map_voxels(
                _fit_ivim_pixel,
                im_arr[mask],
                before=(b_vals,),
                after=(ivim_split_b, d_max, d_star_max),
                n_jobs=n_jobs,
                label="IVIM",
            ),
            dtype=np.float64,
        )
    if len(voxels):
        D_map[mask], Ds_map[mask], f_map[mask], s0_map[mask] = fits[:, :4].T
        warn_failed_fits(
            logger, "IVIM fit", fits[:, 0] == 0, "D, D*, f and S0 are 0 there and d_msk is 1"
        )

    D_map[~mask] = 0.0
    Ds_map[~mask] = 0.0
    f_map[~mask] = 0.0

    d_msk = ((D_map == 0.0) | (D_map >= d_max)).astype(np.float32)

    # Save
    base_uid = base_json.get("SeriesInstanceUID", "")
    base_sop = base_json.get("SOPInstanceUID", "")
    base_desc = base_json.get("SeriesDescription", "DWI")

    for arr, suffix, n, desc, units in [
        (D_map, "-D", 1, f"{base_desc} [IVIM D]", "mm2/s"),
        (Ds_map, "-Dstar", 2, f"{base_desc} [IVIM D*]", "mm2/s"),
        (f_map, "-f", 3, f"{base_desc} [IVIM f]", "fraction"),
        (s0_map, "-s0", 4, f"{base_desc} [S0]", "a.u."),
        (d_msk, "-d_msk", 5, f"{base_desc} [IVIM mask]", "UNK"),
    ]:
        _save_nifti(
            arr,
            spacing3,
            origin3,
            _out_path(outdir, img_path, "ivim", suffix),
            base_json,
            {
                "SeriesInstanceUID": _uid(base_uid, n),
                "SOPInstanceUID": _uid(base_sop, n),
                "Units": units,
                "SeriesDescription": desc,
            },
        )

    logger.info(f"[IVIM] Done.  Outputs written to '{outdir}'.")
    return {
        "D": D_map,
        "D_star": Ds_map,
        "f": f_map,
        "s0": s0_map,
        "d_msk": d_msk,
        "b_vals": b_vals,
        "im": im_arr,
        "model": "ivim",
    }


# ============================================================================
# ── DTI — DIFFUSION TENSOR IMAGING ───────────────────────────────────────────
#
# Signal model (log-linear):
#   ln S(b, g) = ln S0 - b · gᵀ D g
#
# where D is the symmetric 3×3 diffusion tensor, g is the unit b-vector,
# and the 7 unknowns are [ln S0, Dxx, Dyy, Dzz, Dxy, Dxz, Dyz].
#
# Solved per voxel via weighted linear least squares (WLLS):
#   A · x = y
#   A[i] = [1, -b_i·gx², -b_i·gy², -b_i·gz²,
#               -2b_i·gx·gy, -2b_i·gx·gz, -2b_i·gy·gz]
#   y[i] = ln(S_i)
#   weights = S_i  (signal-weighted; downweights low-SNR high-b volumes)
#
# Derived maps:
#   Eigenvalues λ1 ≥ λ2 ≥ λ3 of D
#   MD  = (λ1 + λ2 + λ3) / 3
#   FA  = sqrt(3/2) · sqrt(Σ(λi - MD)²) / sqrt(Σλi²)
#   AD  = λ1                (axial diffusivity)
#   RD  = (λ2 + λ3) / 2    (radial diffusivity)
#
# b=0 volumes: all b=0 volumes are averaged into a single S0 estimate
# before fitting to improve SNR.  Multiple b=0 acquisitions are supported.
# ============================================================================


def _build_dti_design(b_vals: np.ndarray, b_vecs: np.ndarray) -> np.ndarray:
    """
    Build the DTI design matrix A, shape (N_volumes, 7).

    Columns: [1, -b·gx², -b·gy², -b·gz², -2b·gx·gy, -2b·gx·gz, -2b·gy·gz]
    b=0 rows have all diffusion columns = 0, contributing only to ln S0.
    """
    N = len(b_vals)
    A = np.zeros((N, 7), dtype=np.float64)
    A[:, 0] = 1.0
    gx, gy, gz = b_vecs[:, 0], b_vecs[:, 1], b_vecs[:, 2]
    b = b_vals
    A[:, 1] = -b * gx * gx
    A[:, 2] = -b * gy * gy
    A[:, 3] = -b * gz * gz
    A[:, 4] = -2.0 * b * gx * gy
    A[:, 5] = -2.0 * b * gx * gz
    A[:, 6] = -2.0 * b * gy * gz
    return A


def _fit_dti_pixel(
    A: np.ndarray,
    signal: np.ndarray,
) -> tuple[np.ndarray, float, float, float, float, float]:
    """
    Weighted log-linear DTI fit for one voxel.

    Returns
    -------
    tensor_elements : (6,) [Dxx, Dyy, Dzz, Dxy, Dxz, Dyz]  mm²/s
    MD, FA, AD, RD  : scalar diffusion metrics  mm²/s / dimensionless
    All zero on failure.
    """
    zeros = np.zeros(6), 0.0, 0.0, 0.0, 0.0, 0.0

    # Mask out non-positive signal (log undefined)
    pos = signal > 0
    if pos.sum() < 7:  # need at least 7 measurements to fit 7 params
        return zeros

    ln_sig = np.log(signal[pos])
    Ap = A[pos]
    w = signal[pos]  # signal-weighted

    # Weighted least squares:  (AᵀWA)x = AᵀWy
    W = np.diag(w)
    try:
        AtWA = Ap.T @ W @ Ap
        AtWy = Ap.T @ (w * ln_sig)
        x, _, _, _ = np.linalg.lstsq(AtWA, AtWy, rcond=None)
    except np.linalg.LinAlgError:
        return zeros

    # Unpack: x = [lnS0, Dxx, Dyy, Dzz, Dxy, Dxz, Dyz]
    Dxx, Dyy, Dzz = x[1], x[2], x[3]
    Dxy, Dxz, Dyz = x[4], x[5], x[6]

    # Reconstruct symmetric tensor and compute eigenvalues
    D_mat = np.array(
        [
            [Dxx, Dxy, Dxz],
            [Dxy, Dyy, Dyz],
            [Dxz, Dyz, Dzz],
        ]
    )

    try:
        eigvals = np.linalg.eigvalsh(D_mat)  # sorted ascending
    except np.linalg.LinAlgError:
        return zeros

    eigvals = np.sort(eigvals)[::-1]  # descending: λ1 ≥ λ2 ≥ λ3
    l1, l2, l3 = eigvals

    # Guard: unphysical if any eigenvalue negative (non-positive-definite tensor)
    if l3 < 0:
        return zeros

    MD = float((l1 + l2 + l3) / 3.0)
    AD = float(l1)
    RD = float((l2 + l3) / 2.0)

    denom = l1**2 + l2**2 + l3**2
    if denom <= 0:
        FA = 0.0
    else:
        FA = float(
            np.sqrt(1.5)
            * np.sqrt((l1 - MD) ** 2 + (l2 - MD) ** 2 + (l3 - MD) ** 2)
            / np.sqrt(denom)
        )
    FA = float(np.clip(FA, 0.0, 1.0))

    tensor_elems = np.array([Dxx, Dyy, Dzz, Dxy, Dxz, Dyz], dtype=np.float32)
    return tensor_elems, MD, FA, AD, RD, 0.0  # last elem reserved for future use


def calculate_dti(
    input_image: str,
    b_vals: list[float] | np.ndarray,
    b_vecs: np.ndarray,
    outdir: str = "./",
    md_max: float = 4e-3,
    mask: np.ndarray | None = None,
) -> dict:
    """
    DTI fitting via weighted log-linear least squares.

    Parameters
    ----------
    input_image : str
        4-D NIfTI.  4th dim must align with b_vals / b_vecs.
        Multiple b=0 volumes are supported and averaged automatically.
    b_vals : array-like
        b-values in s/mm², shape (N,).
    b_vecs : np.ndarray
        Unit gradient directions, shape (N, 3).  b=0 rows are ignored
        in the design matrix (their columns are all zero).
        Vectors should be in the image (voxel) coordinate frame.
    outdir : str
        Output directory.
    md_max : float
        Upper clipping limit for MD, AD, RD (mm²/s).  Default 4e-3.
    mask : np.ndarray or None
        Boolean (x, y, z).  Defaults to mean(b=0 volumes) > 0.

    Returns
    -------
    dict
        'MD'      : mean diffusivity map (mm²/s)
        'FA'      : fractional anisotropy map [0, 1]
        'AD'      : axial diffusivity map (mm²/s)
        'RD'      : radial diffusivity map (mm²/s)
        'tensor'  : (x, y, z, 6) tensor elements [Dxx,Dyy,Dzz,Dxy,Dxz,Dyz]
        'dti_msk' : quality mask
        'b_vals'  : b-values used
        'b_vecs'  : b-vectors used
        'im'      : raw image array
        'model'   : 'dti'
    """
    os.makedirs(outdir, exist_ok=True)
    b_vals = np.asarray(b_vals, dtype=np.float64)
    b_vecs = np.asarray(b_vecs, dtype=np.float64)

    assert b_vecs.shape == (len(b_vals), 3), (
        f"b_vecs must be shape ({len(b_vals)}, 3), got {b_vecs.shape}"
    )

    # Normalise b-vectors (guard against unnormalised input)
    norms = np.linalg.norm(b_vecs, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    b_vecs = b_vecs / norms

    img_path = Path(input_image)
    im, im_arr, spacing3, origin3 = _load_image(input_image)
    base_json = _load_json(input_image)
    nx, ny, nz, n_vols = im_arr.shape

    assert n_vols == len(b_vals), f"b_vals length {len(b_vals)} != image 4th dim {n_vols}"
    assert n_vols >= 7, "DTI requires at least 7 volumes (1 b=0 + 6 independent directions)."

    # Build design matrix once (shared across all voxels)
    A = _build_dti_design(b_vals, b_vecs)

    # Default mask from mean b=0 signal
    b0_mask = b_vals == 0
    if mask is None:
        b0_mean = im_arr[..., b0_mask].mean(axis=-1) if b0_mask.any() else im_arr[..., 0]
        mask = b0_mean > 0

    MD_map = np.zeros((nx, ny, nz), dtype=np.float32)
    FA_map = np.zeros((nx, ny, nz), dtype=np.float32)
    AD_map = np.zeros((nx, ny, nz), dtype=np.float32)
    RD_map = np.zeros((nx, ny, nz), dtype=np.float32)
    tensor_map = np.zeros((nx, ny, nz, 6), dtype=np.float32)

    voxels = np.argwhere(mask)
    logger.info(f"[DTI] Fitting {len(voxels):,} voxels (WLLS) …")

    for idx, (x, y, z) in enumerate(voxels):
        if idx % 50_000 == 0 and idx > 0:
            logger.info(f"  {idx:,} / {len(voxels):,}")
        signal = im_arr[x, y, z, :].astype(np.float64)
        tensor_elems, MD, FA, AD, RD, _ = _fit_dti_pixel(A, signal)
        tensor_map[x, y, z] = tensor_elems
        MD_map[x, y, z] = MD
        FA_map[x, y, z] = FA
        AD_map[x, y, z] = AD
        RD_map[x, y, z] = RD

    # Clip and mask
    for arr in (MD_map, AD_map, RD_map):
        arr[:] = np.clip(arr, 0.0, md_max)
    FA_map[:] = np.clip(FA_map, 0.0, 1.0)
    for arr in (MD_map, FA_map, AD_map, RD_map):
        arr[~mask] = 0.0

    dti_msk = ((MD_map == 0.0) | (MD_map >= md_max) | (FA_map == 0.0)).astype(np.float32)

    # Save scalar maps
    base_uid = base_json.get("SeriesInstanceUID", "")
    base_sop = base_json.get("SOPInstanceUID", "")
    base_desc = base_json.get("SeriesDescription", "DTI")

    scalar_outputs = [
        (MD_map, "-MD", 1, f"{base_desc} [MD]", "mm2/s"),
        (FA_map, "-FA", 2, f"{base_desc} [FA]", "fraction"),
        (AD_map, "-AD", 3, f"{base_desc} [AD]", "mm2/s"),
        (RD_map, "-RD", 4, f"{base_desc} [RD]", "mm2/s"),
        (dti_msk, "-dti_msk", 5, f"{base_desc} [mask]", "UNK"),
    ]
    for arr, suffix, n, desc, units in scalar_outputs:
        _save_nifti(
            arr,
            spacing3,
            origin3,
            _out_path(outdir, img_path, "dti", suffix),
            base_json,
            {
                "SeriesInstanceUID": _uid(base_uid, n),
                "SOPInstanceUID": _uid(base_sop, n),
                "Units": units,
                "SeriesDescription": desc,
            },
        )

    # Save tensor as 4-D image (6 elements per voxel)
    tensor_path = _out_path(outdir, img_path, "dti", "-tensor")
    to_ants(tensor_map, spacing3, origin3).to_file(str(tensor_path))
    with open(tensor_path.with_suffix("").with_suffix(".json"), "w") as fh:
        json.dump(
            {
                **base_json,
                "SeriesInstanceUID": _uid(base_uid, 6),
                "SOPInstanceUID": _uid(base_sop, 6),
                "Units": "mm2/s",
                "SeriesDescription": f"{base_desc} [tensor Dxx Dyy Dzz Dxy Dxz Dyz]",
            },
            fh,
            indent=2,
        )

    logger.info(f"[DTI] Done.  Outputs written to '{outdir}'.")
    return {
        "MD": MD_map,
        "FA": FA_map,
        "AD": AD_map,
        "RD": RD_map,
        "tensor": tensor_map,
        "dti_msk": dti_msk,
        "b_vals": b_vals,
        "b_vecs": b_vecs,
        "im": im_arr,
        "model": "dti",
    }


# ============================================================================
# Diagnostic plots
# ============================================================================


def check_fit(
    output: dict,
    x: int,
    y: int,
    z: int = 0,
) -> tuple:
    """
    Diagnostic plot for ADC or IVIM output dicts.
    Not applicable to DTI (no scalar signal curve to plot).

    Parameters
    ----------
    output : dict returned by calculate_adc or calculate_ivim
    x, y, z : voxel indices
    """
    import matplotlib.pyplot as plt  # deferred: heavy, only needed for plotting

    model = output["model"]
    b_vals = output["b_vals"]
    signal = output["im"][x, y, z, :]

    if model == "adc":
        adc = float(output["adc"][x, y, z])
        s0 = float(output["s0"][x, y, z])
        b_fine = np.linspace(0, b_vals.max(), 300)
        fit = s0 * np.exp(-b_fine * adc)

        fig, ax = plt.subplots()
        ax.semilogy(b_vals, signal, "ko", label="Data", zorder=3)
        ax.semilogy(b_fine, fit, label=f"Fit  ADC={adc:.2e} mm²/s")
        ax.set_xlabel("b-value (s/mm²)")
        ax.set_ylabel("Signal (log scale)")
        ax.set_title(f"[ADC]  Voxel ({x},{y},{z})")
        ax.legend()
        fig.tight_layout()
        return fig, ax

    elif model == "ivim":
        D = float(output["D"][x, y, z])
        Ds = float(output["D_star"][x, y, z])
        f = float(output["f"][x, y, z])
        s0 = float(output["s0"][x, y, z])
        b_fine = np.linspace(0, b_vals.max(), 300)
        fit_full = s0 * (f * np.exp(-b_fine * (D + Ds)) + (1 - f) * np.exp(-b_fine * D))
        fit_D = s0 * (1 - f) * np.exp(-b_fine * D)

        fig, ax = plt.subplots()
        ax.semilogy(b_vals, signal, "ko", label="Data", zorder=3)
        ax.semilogy(b_fine, fit_full, label="Full IVIM fit")
        ax.semilogy(b_fine, fit_D, "--", label=f"Tissue only (D={D:.2e})")
        ax.set_xlabel("b-value (s/mm²)")
        ax.set_ylabel("Signal (log scale)")
        ax.set_title(f"[IVIM]  Voxel ({x},{y},{z})\nD={D:.2e}  D*={Ds:.2e}  f={f:.3f}")
        ax.legend()
        fig.tight_layout()
        return fig, ax

    else:
        raise ValueError(
            f"check_fit not supported for model='{model}'. "
            "For DTI, inspect the MD/FA/tensor maps directly."
        )


def plot_dti_summary(output: dict, z: int = 0) -> tuple:
    """
    Four-panel slice summary for DTI: MD, FA, AD, RD.

    Parameters
    ----------
    output : dict returned by calculate_dti
    z : slice index
    """
    import matplotlib.pyplot as plt  # deferred: heavy, only needed for plotting

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    maps = [
        (output["MD"], "MD (mm²/s)", "hot", None),
        (output["FA"], "FA", "gray", (0, 1)),
        (output["AD"], "AD (mm²/s)", "hot", None),
        (output["RD"], "RD (mm²/s)", "hot", None),
    ]
    for ax, (arr, title, cmap, clim) in zip(axes, maps):
        sl = arr[:, :, z].T
        vmin, vmax = clim if clim else (None, None)
        im = ax.imshow(sl, cmap=cmap, origin="lower", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"DTI — slice z={z}", y=1.01)
    fig.tight_layout()
    return fig, axes


# ============================================================================
# DKI — Diffusion Kurtosis Imaging
# ============================================================================


def _fit_dki_pixel(
    b_vals: np.ndarray,
    signal: np.ndarray,
    adc_max: float = 4e-3,
    k_max: float = 3.0,
) -> tuple[float, float]:
    """
    Fit DKI model to one voxel: ln(S) = ln(S0) - b*ADC + (b²*ADC²*K)/6

    Returns (ADC, K).  Falls back to ADC-only fit if DKI fails.
    """
    pos = signal > 0
    if pos.sum() < 3:
        return 0.0, 0.0

    ln_s = np.log(signal[pos])
    b = b_vals[pos]
    b2 = b**2

    # Linear DKI in log-space: y = c0 - c1*b + c2*b² where c2 = ADC²*K/6
    A = np.column_stack([np.ones_like(b), -b, b2])
    try:
        coeffs, _, _, _ = np.linalg.lstsq(A, ln_s, rcond=None)
        adc = float(coeffs[1])
        # c2 = ADC² * K / 6  →  K = 6 * c2 / ADC²
        adc = max(adc, 1e-6)
        K = float(6.0 * coeffs[2] / adc**2)
        adc = np.clip(adc, 0.0, adc_max)
        K = np.clip(K, -k_max, k_max)
        return adc, K
    except np.linalg.LinAlgError:
        return 0.0, 0.0


def calculate_dki(
    input_image: str,
    b_vals: list[float] | np.ndarray,
    outdir: str = "./",
    adc_max: float = 4e-3,
    k_max: float = 3.0,
    mask: np.ndarray | None = None,
) -> dict:
    """
    Diffusion Kurtosis Imaging (DKI) — extends ADC with kurtosis coefficient K.

    Signal model:
        ln(S/S0) = -b*ADC + (b²*ADC²*K)/6

    K > 0 indicates restricted diffusion (tissue microstructure).
    K = 0 is Gaussian diffusion (standard ADC).
    Requires at least 3 b-values including b=0.

    Parameters
    ----------
    input_image : str
        4-D NIfTI, 4th dim = DWI volumes in b-value order.
    b_vals : array-like
        b-values in s/mm².  Recommend ≥3 shells including b=0 and b≥2000.
    outdir : str
    adc_max : float   Upper clip for ADC (mm²/s).  Default 4e-3.
    k_max : float     Symmetric clip for K.  Default 3.
    mask : np.ndarray or None

    Returns
    -------
    dict: 'adc', 'K', 'mk' (mean kurtosis ≈ K for isotropic),
          'b_vals', 'im', 'model'
    """
    import json
    from pathlib import Path

    import ants
    from tqdm import tqdm

    os.makedirs(outdir, exist_ok=True)
    b_vals = np.asarray(b_vals, dtype=float)
    img_path = Path(input_image)
    im = ants.image_read(input_image)
    im_arr = im.numpy()
    spacing3 = tuple(im.spacing[:3])
    origin3 = tuple(im.origin[:3])

    nx, ny, nz, n_vols = im_arr.shape
    assert n_vols == len(b_vals)
    assert len(b_vals) >= 3, "DKI requires at least 3 b-values."

    b0_idx = int(np.argmin(b_vals))
    if mask is None:
        mask = im_arr[..., b0_idx] > 0

    N = nx * ny * nz
    adc_flat = np.zeros(N, dtype=np.float32)
    K_flat = np.zeros(N, dtype=np.float32)
    voxels = np.where(mask.ravel())[0]

    logger.info(f"[DKI] Fitting {len(voxels):,} voxels …")
    im_flat = im_arr.reshape(N, n_vols)

    for idx in tqdm(voxels):
        adc, K = _fit_dki_pixel(b_vals, im_flat[idx], adc_max, k_max)
        adc_flat[idx] = adc
        K_flat[idx] = K

    adc_map = adc_flat.reshape(nx, ny, nz)
    K_map = K_flat.reshape(nx, ny, nz)

    def _save_dki(arr, suf, desc, units):
        stem = img_path.name.split(".")[0]
        ext = "." + ".".join(img_path.name.split(".")[1:])
        out = Path(outdir) / f"{stem}-dki{suf}{ext}"
        to_ants(arr.astype(np.float32), spacing3, origin3).to_file(str(out))
        jp = out.with_suffix("").with_suffix(".json")
        jp.write_text(json.dumps({"SeriesDescription": desc, "Units": units}))

    _save_dki(adc_map, "-adc", "DKI ADC (mm2/s)", "mm2/s")
    _save_dki(K_map, "-K", "DKI Kurtosis", "dimensionless")
    _save_dki(K_map, "-MK", "DKI Mean Kurtosis", "dimensionless")

    logger.info("[DKI] Done.")
    return {"adc": adc_map, "K": K_map, "mk": K_map, "b_vals": b_vals, "im": im_arr, "model": "dki"}


# ============================================================================
# FWE-DTI — Free Water Eliminated DTI
# ============================================================================


def calculate_fwe_dti(
    input_image: str,
    b_vals: list[float] | np.ndarray,
    b_vecs: np.ndarray,
    outdir: str = "./",
    d_free: float = 3.0e-3,
    md_max: float = 4e-3,
    mask: np.ndarray | None = None,
    max_iter: int = 100,
) -> dict:
    """
    Free Water Eliminated DTI (FWE-DTI).

    Separates the free water (CSF) contribution from the tissue diffusion
    tensor using a two-compartment model:

        S(b,g) = S0 * [ f * exp(-b*d_free) + (1-f) * exp(-b * gᵀDg) ]

    f = free water fraction, D = tissue diffusion tensor.

    Fitted via iterative reweighted least squares (IRLS) alternating
    between estimating f and D.

    Parameters
    ----------
    input_image : str    4-D NIfTI.
    b_vals : (N,)        b-values in s/mm².
    b_vecs : (N, 3)      Unit gradient directions.
    outdir : str
    d_free : float       Free water diffusivity (mm²/s). Default 3e-3.
    md_max : float       Upper clip for MD (mm²/s).
    mask : np.ndarray or None
    max_iter : int       IRLS iterations. Default 100.

    Returns
    -------
    dict: 'f_free', 'MD', 'FA', 'AD', 'RD', 'tensor', 'model'
    """
    import json
    from pathlib import Path

    import ants
    from tqdm import tqdm

    os.makedirs(outdir, exist_ok=True)
    b_vals = np.asarray(b_vals, dtype=np.float64)
    b_vecs = np.asarray(b_vecs, dtype=np.float64)
    # Normalise b-vecs
    norms = np.linalg.norm(b_vecs, axis=1, keepdims=True)
    b_vecs = b_vecs / np.where(norms > 0, norms, 1.0)

    img_path = Path(input_image)
    im = ants.image_read(input_image)
    im_arr = im.numpy()
    sp3 = tuple(im.spacing[:3])
    or3 = tuple(im.origin[:3])
    nx, ny, nz, nv = im_arr.shape
    N = nx * ny * nz

    b0_mask = b_vals < 50
    if mask is None:
        b0_mean = im_arr[..., b0_mask].mean(axis=-1) if b0_mask.any() else im_arr[..., 0]
        mask = b0_mean > 0

    # Build DTI design matrix (7 params: lnS0, Dxx, Dyy, Dzz, Dxy, Dxz, Dyz)
    A = _build_dti_design(b_vals, b_vecs)

    f_flat = np.zeros(N, np.float32)
    MD_flat = np.zeros(N, np.float32)
    FA_flat = np.zeros(N, np.float32)
    AD_flat = np.zeros(N, np.float32)
    RD_flat = np.zeros(N, np.float32)
    tensor_flat = np.zeros((N, 6), np.float32)

    voxels = np.where(mask.ravel())[0]
    im_flat = im_arr.reshape(N, nv)
    s_free = np.exp(-b_vals * d_free)  # free water signal (normalised)

    logger.info(f"[FWE-DTI] Fitting {len(voxels):,} voxels (IRLS) …")
    n_failed = 0
    for idx in tqdm(voxels):
        sig = im_flat[idx].astype(np.float64)
        b0 = sig[b0_mask].mean() if b0_mask.any() else sig.max()
        if not np.isfinite(b0) or b0 <= 0:
            continue
        s_norm = sig / b0  # normalise to b=0

        # Iterative: alternate between f and D estimation
        f = 0.0
        for _ in range(max_iter):
            # Remove free water contribution
            s_tissue = np.maximum(s_norm - f * s_free, 1e-9)
            ln_st = np.log(s_tissue)

            # Fit tissue tensor via weighted LS
            pos = s_tissue > 1e-6
            if pos.sum() < 7:
                break
            Ap = A[pos]
            w = s_tissue[pos]
            try:
                x, _, _, _ = np.linalg.lstsq(
                    Ap.T @ np.diag(w) @ Ap,
                    Ap.T @ (w * ln_st[pos]),
                    rcond=None,
                )
            except np.linalg.LinAlgError:
                break

            D_mat = np.array([[x[1], x[4], x[5]], [x[4], x[2], x[6]], [x[5], x[6], x[3]]])
            s_tissue_pred = np.exp(A @ x)

            # Update f via least squares on normalised signal
            numer = np.sum(w * (s_norm[pos] - s_tissue_pred[pos]) * s_free[pos])
            denom = np.sum(w * s_free[pos] ** 2)
            f = float(np.clip(numer / max(denom, 1e-12), 0.0, 0.95))

        # Extract tensor metrics
        try:
            evals = np.sort(np.linalg.eigvalsh(D_mat))[::-1]
            l1, l2, l3 = evals
            if l3 < 0:
                continue
            MD = float((l1 + l2 + l3) / 3)
            AD = float(l1)
            RD = float((l2 + l3) / 2)
            den2 = l1**2 + l2**2 + l3**2
            FA = (
                float(
                    np.sqrt(1.5)
                    * np.sqrt((l1 - MD) ** 2 + (l2 - MD) ** 2 + (l3 - MD) ** 2)
                    / np.sqrt(den2)
                )
                if den2 > 0
                else 0
            )
            f_flat[idx] = f
            MD_flat[idx] = np.clip(MD, 0, md_max)
            FA_flat[idx] = np.clip(FA, 0, 1)
            AD_flat[idx] = np.clip(AD, 0, md_max)
            RD_flat[idx] = np.clip(RD, 0, md_max)
            tensor_flat[idx] = [x[1], x[2], x[3], x[4], x[5], x[6]]
        except FIT_ERRORS:
            n_failed += 1

    if n_failed:
        logger.warning(
            "FWE-DTI: the tensor fit failed for %d of %d voxels; their maps stay 0.",
            n_failed,
            len(voxels),
        )

    def _reshape(a):
        return a.reshape(nx, ny, nz)

    def _save_fwe(arr, suf, desc, units):
        stem = img_path.name.split(".")[0]
        ext = "." + ".".join(img_path.name.split(".")[1:])
        out = Path(outdir) / f"{stem}-fwedti{suf}{ext}"
        to_ants(arr.astype(np.float32), sp3, or3).to_file(str(out))
        out.with_suffix("").with_suffix(".json").write_text(
            json.dumps({"SeriesDescription": desc, "Units": units})
        )

    for arr, suf, desc, units in [
        (_reshape(f_flat), "-f_free", "FWE-DTI Free Water Fraction", "fraction"),
        (_reshape(MD_flat), "-MD", "FWE-DTI MD (mm2/s)", "mm2/s"),
        (_reshape(FA_flat), "-FA", "FWE-DTI FA", "dimensionless"),
        (_reshape(AD_flat), "-AD", "FWE-DTI AD (mm2/s)", "mm2/s"),
        (_reshape(RD_flat), "-RD", "FWE-DTI RD (mm2/s)", "mm2/s"),
    ]:
        _save_fwe(arr, suf, desc, units)

    logger.info("[FWE-DTI] Done.")
    return {
        "f_free": _reshape(f_flat),
        "MD": _reshape(MD_flat),
        "FA": _reshape(FA_flat),
        "AD": _reshape(AD_flat),
        "RD": _reshape(RD_flat),
        "tensor": tensor_flat.reshape(nx, ny, nz, 6),
        "b_vals": b_vals,
        "b_vecs": b_vecs,
        "im": im_arr,
        "model": "fwe_dti",
    }
