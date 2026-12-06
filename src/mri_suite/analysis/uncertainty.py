"""
Uncertainty Quantification for MRI Parameter Maps
===================================================
Bootstrap and Monte Carlo confidence intervals for MRI parameter maps.

Physics / statistics background
--------------------------------
Quantitative MRI fitting is inherently noisy: thermal noise in the scanner,
physiological motion, and model mis-specification all contribute to variability
in the estimated parameters (T1, T2, ADC, CEST amplitude, …).

Two complementary non-parametric methods are provided:

Bootstrap CI
    Resamples (signal, acquisition-variable) pairs with replacement and
    re-fits the model each time.  Makes no assumption about the noise
    distribution; suitable when the number of measurements is moderate
    (≥8 points).

Monte Carlo CI
    Adds synthetic Gaussian noise to the observed signal and re-fits.
    Requires knowledge (or a good estimate) of the noise standard deviation;
    equivalent to a parametric Monte Carlo simulation.

Gaussian error propagation
    Given per-voxel parameter maps and their standard deviations, propagates
    uncertainty through an arbitrary formula via symmetric finite differences.
    Appropriate when the formula is smooth and the uncertainties are small
    relative to the parameter values.

Quick start
-----------
    from mri_suite.analysis.uncertainty import bootstrap_parameter_ci, monte_carlo_parameter_ci
    from mri_suite.analysis.uncertainty import voxelwise_bootstrap_ci, propagate_uncertainty
    from mri_suite.analysis.uncertainty import UncertaintyResult
    import numpy as np

    # Simple monoexponential T2 decay fit
    te_values = np.array([10, 30, 60, 90, 120], dtype=float)
    signal    = 1000 * np.exp(-te_values / 80.0) + np.random.randn(5) * 5

    def fit_t2(x, y):
        # Returns T2 in the same units as x
        return 1.0 / np.polyfit(x, np.log(np.maximum(y, 1e-9)), 1)[0]

    result = bootstrap_parameter_ci(fit_t2, signal, te_values)
    print(result["estimate"], result["ci_lower"], result["ci_upper"])
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

# ============================================================================
# Public API
# ============================================================================
__all__ = [
    "bootstrap_parameter_ci",
    "monte_carlo_parameter_ci",
    "voxelwise_bootstrap_ci",
    "propagate_uncertainty",
    "UncertaintyResult",
]


# ============================================================================
# Dataclass
# ============================================================================

@dataclass
class UncertaintyResult:
    """Container for an uncertainty-quantification result.

    Attributes
    ----------
    estimate_map : np.ndarray
        Per-voxel point estimate of the fitted parameter (x, y, z).
    ci_lower_map : np.ndarray
        Lower confidence-interval bound map (x, y, z).
    ci_upper_map : np.ndarray
        Upper confidence-interval bound map (x, y, z).
    method : str
        Method used to generate the intervals: ``"bootstrap"`` or
        ``"monte_carlo"``.
    ci_level : float
        Nominal confidence level (default 0.95).
    n_iterations : int
        Number of bootstrap or Monte Carlo iterations (default 1000).
    """

    estimate_map: np.ndarray
    ci_lower_map: np.ndarray
    ci_upper_map: np.ndarray
    method: str
    ci_level: float = 0.95
    n_iterations: int = 1000


# ============================================================================
# Bootstrap confidence intervals — single voxel
# ============================================================================

def bootstrap_parameter_ci(
    fit_fn: Callable[[np.ndarray, np.ndarray], float],
    signal: np.ndarray,
    x_values: np.ndarray,
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 0,
) -> dict:
    """
    Non-parametric bootstrap confidence interval for the scalar output of
    *fit_fn* applied to a single voxel's measurements.

    The (signal, x_values) pair is resampled with replacement
    *n_bootstrap* times.  Each resample is passed to *fit_fn* to obtain a
    scalar parameter estimate.  A percentile-based CI is returned.

    Parameters
    ----------
    fit_fn : callable
        ``fit_fn(x, y) -> float`` — returns a scalar parameter estimate
        when given the acquisition variable *x* and observed signal *y*.
    signal : np.ndarray
        1-D array of shape (n_samples,) — one voxel's measured signal
        at each acquisition point.
    x_values : np.ndarray
        1-D array of shape (n_samples,) — corresponding acquisition
        variable values (e.g. TE values, b-values).
    n_bootstrap : int
        Number of bootstrap resamples (default 1000).
    ci_level : float
        Nominal confidence level in (0, 1) (default 0.95).
    seed : int
        NumPy random seed for reproducibility (default 0).

    Returns
    -------
    dict
        ``estimate``              — float, *fit_fn* on the original data.
        ``ci_lower``              — float, lower CI bound.
        ``ci_upper``              — float, upper CI bound.
        ``bootstrap_distribution`` — np.ndarray (n_bootstrap,).
        ``ci_level``              — float, echo of the input parameter.
    """
    signal   = np.asarray(signal,   dtype=np.float64)
    x_values = np.asarray(x_values, dtype=np.float64)
    n        = signal.size

    if x_values.shape != signal.shape:
        raise ValueError(
            f"signal and x_values must have the same shape; "
            f"got {signal.shape} and {x_values.shape}."
        )

    estimate = float(fit_fn(x_values, signal))

    rng      = np.random.default_rng(seed)
    boot_dist = np.empty(n_bootstrap, dtype=np.float64)

    for i in range(n_bootstrap):
        idx      = rng.integers(0, n, size=n)
        boot_dist[i] = float(fit_fn(x_values[idx], signal[idx]))

    alpha    = 1.0 - ci_level
    ci_lower = float(np.percentile(boot_dist, 100 * alpha / 2.0))
    ci_upper = float(np.percentile(boot_dist, 100 * (1.0 - alpha / 2.0)))

    logger.debug(
        "Bootstrap CI (n=%d): estimate=%.4f  [%.4f, %.4f]",
        n_bootstrap, estimate, ci_lower, ci_upper,
    )

    return {
        "estimate":               estimate,
        "ci_lower":               ci_lower,
        "ci_upper":               ci_upper,
        "bootstrap_distribution": boot_dist,
        "ci_level":               ci_level,
    }


# ============================================================================
# Monte Carlo confidence intervals — single voxel
# ============================================================================

def monte_carlo_parameter_ci(
    fit_fn: Callable[[np.ndarray, np.ndarray], float],
    signal: np.ndarray,
    x_values: np.ndarray,
    noise_std: float,
    n_mc: int = 1000,
    ci_level: float = 0.95,
    seed: int = 0,
) -> dict:
    """
    Monte Carlo confidence interval obtained by adding Gaussian noise to the
    observed signal *n_mc* times and re-fitting each noisy realisation.

    Parameters
    ----------
    fit_fn : callable
        ``fit_fn(x, y) -> float`` — scalar parameter estimator.
    signal : np.ndarray
        1-D observed signal array (n_samples,).
    x_values : np.ndarray
        1-D acquisition variable array (n_samples,).
    noise_std : float
        Standard deviation of the assumed Gaussian noise.  Must be ≥ 0.
    n_mc : int
        Number of Monte Carlo realisations (default 1000).
    ci_level : float
        Nominal confidence level in (0, 1) (default 0.95).
    seed : int
        NumPy random seed (default 0).

    Returns
    -------
    dict
        ``estimate``         — float, *fit_fn* on the original (noise-free)
                               signal.
        ``ci_lower``         — float.
        ``ci_upper``         — float.
        ``mc_distribution``  — np.ndarray (n_mc,).
        ``ci_level``         — float.
    """
    signal   = np.asarray(signal,   dtype=np.float64)
    x_values = np.asarray(x_values, dtype=np.float64)

    if x_values.shape != signal.shape:
        raise ValueError(
            f"signal and x_values must have the same shape; "
            f"got {signal.shape} and {x_values.shape}."
        )
    if noise_std < 0:
        raise ValueError(f"noise_std must be >= 0; got {noise_std}.")

    estimate = float(fit_fn(x_values, signal))

    rng     = np.random.default_rng(seed)
    mc_dist = np.empty(n_mc, dtype=np.float64)

    for i in range(n_mc):
        noisy       = signal + rng.normal(0.0, noise_std, size=signal.size)
        mc_dist[i]  = float(fit_fn(x_values, noisy))

    alpha    = 1.0 - ci_level
    ci_lower = float(np.percentile(mc_dist, 100 * alpha / 2.0))
    ci_upper = float(np.percentile(mc_dist, 100 * (1.0 - alpha / 2.0)))

    logger.debug(
        "Monte Carlo CI (n=%d, noise_std=%.4f): estimate=%.4f  [%.4f, %.4f]",
        n_mc, noise_std, estimate, ci_lower, ci_upper,
    )

    return {
        "estimate":        estimate,
        "ci_lower":        ci_lower,
        "ci_upper":        ci_upper,
        "mc_distribution": mc_dist,
        "ci_level":        ci_level,
    }


# ============================================================================
# Voxelwise bootstrap CI — 3-D image
# ============================================================================

def voxelwise_bootstrap_ci(
    fit_fn: Callable[[np.ndarray, np.ndarray], float],
    image_series: np.ndarray,
    x_values: np.ndarray,
    mask: np.ndarray,
    n_bootstrap: int = 200,
    ci_level: float = 0.95,
    seed: int = 0,
    n_jobs: int = 1,
) -> dict:
    """
    Apply :func:`bootstrap_parameter_ci` to every voxel inside *mask*.

    Voxels outside the mask are left at zero in all output maps.

    Parameters
    ----------
    fit_fn : callable
        ``fit_fn(x, y) -> float``.
    image_series : np.ndarray
        4-D array of shape (x, y, z, n_samples).
    x_values : np.ndarray
        1-D array of shape (n_samples,).
    mask : np.ndarray
        Boolean array of shape (x, y, z).
    n_bootstrap : int
        Bootstrap resamples per voxel (default 200).
    ci_level : float
        Nominal CI level (default 0.95).
    seed : int
        Base random seed; each voxel gets a derived seed for
        reproducibility (default 0).
    n_jobs : int
        Number of parallel jobs via joblib (default 1, no parallelism).
        Values > 1 require ``joblib`` to be installed.

    Returns
    -------
    dict
        ``ci_lower_map``  — np.ndarray (x, y, z).
        ``ci_upper_map``  — np.ndarray (x, y, z).
        ``ci_width_map``  — np.ndarray (x, y, z), upper − lower.
        ``estimate_map``  — np.ndarray (x, y, z).
    """
    image_series = np.asarray(image_series, dtype=np.float64)
    x_values     = np.asarray(x_values,     dtype=np.float64)
    mask         = np.asarray(mask,          dtype=bool)

    if image_series.ndim != 4:
        raise ValueError(
            f"image_series must be 4-D (x, y, z, n_samples); "
            f"got shape {image_series.shape}."
        )

    nx, ny, nz, _ = image_series.shape

    if mask.shape != (nx, ny, nz):
        raise ValueError(
            f"mask shape {mask.shape} must match spatial dims "
            f"{(nx, ny, nz)}."
        )

    estimate_map  = np.zeros((nx, ny, nz), dtype=np.float64)
    ci_lower_map  = np.zeros((nx, ny, nz), dtype=np.float64)
    ci_upper_map  = np.zeros((nx, ny, nz), dtype=np.float64)

    voxel_indices = list(zip(*np.where(mask)))

    def _process_voxel(idx_tuple):
        ix, iy, iz = idx_tuple
        vox_seed   = seed + ix * ny * nz + iy * nz + iz
        result     = bootstrap_parameter_ci(
            fit_fn, image_series[ix, iy, iz, :], x_values,
            n_bootstrap=n_bootstrap, ci_level=ci_level, seed=vox_seed,
        )
        return ix, iy, iz, result["estimate"], result["ci_lower"], result["ci_upper"]

    if n_jobs != 1:
        try:
            from joblib import Parallel, delayed
            results = Parallel(n_jobs=n_jobs)(
                delayed(_process_voxel)(idx) for idx in voxel_indices
            )
        except ImportError:
            logger.warning(
                "joblib not available; falling back to serial execution."
            )
            results = [_process_voxel(idx) for idx in voxel_indices]
    else:
        results = [_process_voxel(idx) for idx in voxel_indices]

    for ix, iy, iz, est, lo, hi in results:
        estimate_map[ix, iy, iz] = est
        ci_lower_map[ix, iy, iz] = lo
        ci_upper_map[ix, iy, iz] = hi

    ci_width_map = ci_upper_map - ci_lower_map

    logger.info(
        "Voxelwise bootstrap CI complete; %d voxels processed.",
        len(voxel_indices),
    )

    return {
        "ci_lower_map":  ci_lower_map,
        "ci_upper_map":  ci_upper_map,
        "ci_width_map":  ci_width_map,
        "estimate_map":  estimate_map,
    }


# ============================================================================
# Gaussian error propagation
# ============================================================================

def propagate_uncertainty(
    param_maps: dict[str, np.ndarray],
    param_stds: dict[str, np.ndarray],
    formula_fn: Callable[..., np.ndarray],
    mask: np.ndarray,
    n_sigma: float = 1.0,
) -> dict:
    """
    Propagate per-parameter uncertainties through an arbitrary formula using
    symmetric finite differences (first-order Gaussian error propagation).

    For each parameter *p_k* with standard deviation *σ_k*, the partial
    derivative is approximated as:

        ∂f/∂p_k ≈ (f(…, p_k + n_sigma·σ_k, …) − f(…, p_k − n_sigma·σ_k, …))
                  / (2 · n_sigma · σ_k)

    The combined output standard deviation is:

        σ_out = sqrt( Σ_k  (∂f/∂p_k)² · σ_k² )

    Voxels outside *mask* are set to 0 in both output arrays.

    Parameters
    ----------
    param_maps : dict[str, np.ndarray]
        Named parameter maps, e.g. ``{"T1": T1_map, "T2": T2_map}``.
        All arrays must have the same spatial shape.
    param_stds : dict[str, np.ndarray]
        Per-voxel standard deviations with the same keys and shapes as
        *param_maps*.
    formula_fn : callable
        ``formula_fn(**kwargs) -> np.ndarray`` where keyword argument names
        match the keys of *param_maps*.  Should broadcast over the full
        spatial shape.
    mask : np.ndarray
        Boolean array with the same spatial shape.
    n_sigma : float
        Step size for finite differences expressed as a multiple of the
        local standard deviation (default 1.0).

    Returns
    -------
    dict
        ``output``     — np.ndarray, ``formula_fn`` evaluated at the
                         nominal parameter values, zeroed outside mask.
        ``output_std`` — np.ndarray, propagated uncertainty, zeroed outside
                         mask.
    """
    if set(param_maps.keys()) != set(param_stds.keys()):
        raise ValueError(
            "param_maps and param_stds must have the same keys; "
            f"got {set(param_maps)} vs {set(param_stds)}."
        )

    mask = np.asarray(mask, dtype=bool)

    # Evaluate formula at nominal values
    nominal_output = formula_fn(**param_maps)
    variance_sum   = np.zeros_like(nominal_output, dtype=np.float64)

    for key in param_maps:
        p_nom = param_maps[key].astype(np.float64)
        sigma = param_stds[key].astype(np.float64)

        step = n_sigma * sigma

        # Build perturbed dictionaries (copy all other params at nominal value)
        params_plus  = {k: param_maps[k].copy() for k in param_maps}
        params_minus = {k: param_maps[k].copy() for k in param_maps}
        params_plus[key]  = p_nom + step
        params_minus[key] = p_nom - step

        f_plus  = formula_fn(**params_plus).astype(np.float64)
        f_minus = formula_fn(**params_minus).astype(np.float64)

        # Avoid division by zero where sigma == 0
        with np.errstate(divide="ignore", invalid="ignore"):
            partial = np.where(
                step > 0,
                (f_plus - f_minus) / (2.0 * step),
                0.0,
            )

        variance_sum += (partial * sigma) ** 2

    output_std = np.sqrt(variance_sum)

    # Zero outside mask
    output     = np.where(mask, nominal_output, 0.0)
    output_std = np.where(mask, output_std,     0.0)

    logger.info(
        "Gaussian error propagation complete; %d params, mean σ_out = %.4f.",
        len(param_maps), float(np.nanmean(output_std[mask])),
    )

    return {
        "output":     output,
        "output_std": output_std,
    }
