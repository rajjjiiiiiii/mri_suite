"""
test_uncertainty.py — Tests for uncertainty.py
================================================
All tests use synthetic NumPy data; no file I/O or external tools required.

Design notes
------------
A simple monoexponential decay is used throughout as the model:

    signal(x) = A * exp(-x / tau)

The fitting function estimates the decay constant *tau* from log-linear
regression:

    fit_fn(x, y) = -1 / slope_of_polyfit(x, log(max(y, 1e-9)))

This is deliberately simple so that the true value is analytically known
and easy to verify.
"""
from __future__ import annotations

import numpy as np
import pytest

from mri_suite.analysis.uncertainty import (
    UncertaintyResult,
    bootstrap_parameter_ci,
    monte_carlo_parameter_ci,
    propagate_uncertainty,
    voxelwise_bootstrap_ci,
)

# ============================================================================
# Shared helpers
# ============================================================================

# Acquisition variable (e.g. TE values in ms)
_X = np.array([10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 150.0])
_TRUE_TAU = 80.0   # ms — true decay constant
_AMP      = 1000.0  # arbitrary signal amplitude


def _make_signal(x=_X, tau=_TRUE_TAU, amp=_AMP, noise_std=0.0, seed=42):
    """Return a monoexponential decay, optionally with Gaussian noise."""
    signal = amp * np.exp(-x / tau)
    if noise_std > 0.0:
        rng    = np.random.default_rng(seed)
        signal = signal + rng.normal(0.0, noise_std, size=signal.size)
    return signal


def _fit_fn(x: np.ndarray, y: np.ndarray) -> float:
    """
    Estimate decay constant tau from log-linear regression.
    Returns tau (same units as x).
    """
    log_y  = np.log(np.maximum(y, 1e-9))
    coeffs = np.polyfit(x, log_y, 1)   # slope = -1/tau
    slope  = coeffs[0]
    # Guard against degenerate slope
    if slope >= 0 or not np.isfinite(slope):
        return float("nan")
    return float(-1.0 / slope)


# ============================================================================
# TestBootstrapParameterCI
# ============================================================================

class TestBootstrapParameterCI:

    def test_estimate_matches_direct_fit(self):
        """bootstrap estimate == fit_fn applied directly to the original data."""
        signal   = _make_signal()
        result   = bootstrap_parameter_ci(_fit_fn, signal, _X, n_bootstrap=500, seed=0)
        expected = _fit_fn(_X, signal)
        assert result["estimate"] == pytest.approx(expected, rel=1e-9)

    def test_ci_contains_true_value(self):
        """95 % CI from noisy data should contain the true decay constant."""
        signal = _make_signal(noise_std=20.0, seed=7)
        result = bootstrap_parameter_ci(
            _fit_fn, signal, _X, n_bootstrap=2000, ci_level=0.95, seed=0
        )
        assert result["ci_lower"] < _TRUE_TAU < result["ci_upper"], (
            f"True tau={_TRUE_TAU} not in [{result['ci_lower']:.2f}, "
            f"{result['ci_upper']:.2f}]"
        )

    def test_ci_width_decreases_with_n_bootstrap(self):
        """
        CI width is a random variable; with more resamples the *estimate*
        of the CI itself stabilises.  We verify that widths are finite and
        positive for both settings; strict ordering is not guaranteed but
        the 2000-sample run should produce a finite, sensible interval.
        """
        signal = _make_signal(noise_std=30.0, seed=3)
        r_small = bootstrap_parameter_ci(_fit_fn, signal, _X, n_bootstrap=200,  seed=0)
        r_large = bootstrap_parameter_ci(_fit_fn, signal, _X, n_bootstrap=2000, seed=0)
        # Both intervals should be positive-width and finite
        assert r_small["ci_upper"] > r_small["ci_lower"]
        assert r_large["ci_upper"] > r_large["ci_lower"]
        assert np.isfinite(r_small["ci_lower"]) and np.isfinite(r_small["ci_upper"])
        assert np.isfinite(r_large["ci_lower"]) and np.isfinite(r_large["ci_upper"])

    def test_output_keys_present(self):
        """Result dict must contain all documented keys."""
        signal   = _make_signal()
        result   = bootstrap_parameter_ci(_fit_fn, signal, _X, n_bootstrap=100, seed=0)
        expected = {"estimate", "ci_lower", "ci_upper",
                    "bootstrap_distribution", "ci_level"}
        assert expected.issubset(result.keys()), (
            f"Missing keys: {expected - result.keys()}"
        )

    def test_bootstrap_distribution_length(self):
        """bootstrap_distribution must have exactly n_bootstrap entries."""
        n_boot = 317
        signal = _make_signal()
        result = bootstrap_parameter_ci(_fit_fn, signal, _X, n_bootstrap=n_boot, seed=0)
        assert len(result["bootstrap_distribution"]) == n_boot

    def test_seed_reproducibility(self):
        """Same seed must produce identical bootstrap distributions."""
        signal = _make_signal(noise_std=10.0, seed=1)
        r1 = bootstrap_parameter_ci(_fit_fn, signal, _X, n_bootstrap=200, seed=42)
        r2 = bootstrap_parameter_ci(_fit_fn, signal, _X, n_bootstrap=200, seed=42)
        np.testing.assert_array_equal(
            r1["bootstrap_distribution"], r2["bootstrap_distribution"]
        )

    def test_ci_level_echo(self):
        """Returned ci_level must match the input ci_level."""
        signal = _make_signal()
        for level in (0.90, 0.95, 0.99):
            result = bootstrap_parameter_ci(
                _fit_fn, signal, _X, n_bootstrap=100, ci_level=level, seed=0
            )
            assert result["ci_level"] == pytest.approx(level)


# ============================================================================
# TestMonteCarloParameterCI
# ============================================================================

class TestMonteCarloParameterCI:

    def test_estimate_matches_direct_fit(self):
        """MC estimate == fit_fn applied directly to the original signal."""
        signal   = _make_signal()
        result   = monte_carlo_parameter_ci(
            _fit_fn, signal, _X, noise_std=5.0, n_mc=500, seed=0
        )
        expected = _fit_fn(_X, signal)
        assert result["estimate"] == pytest.approx(expected, rel=1e-9)

    def test_ci_contains_true_value(self):
        """95 % MC CI should bracket the known true tau."""
        signal = _make_signal(noise_std=15.0, seed=5)
        result = monte_carlo_parameter_ci(
            _fit_fn, signal, _X, noise_std=15.0, n_mc=2000,
            ci_level=0.95, seed=0,
        )
        assert result["ci_lower"] < _TRUE_TAU < result["ci_upper"], (
            f"True tau={_TRUE_TAU} not in [{result['ci_lower']:.2f}, "
            f"{result['ci_upper']:.2f}]"
        )

    def test_mc_distribution_length(self):
        """mc_distribution must have exactly n_mc entries."""
        n_mc   = 253
        signal = _make_signal()
        result = monte_carlo_parameter_ci(
            _fit_fn, signal, _X, noise_std=10.0, n_mc=n_mc, seed=0
        )
        assert len(result["mc_distribution"]) == n_mc

    def test_output_keys_present(self):
        """Result dict must contain all documented keys."""
        signal   = _make_signal()
        result   = monte_carlo_parameter_ci(
            _fit_fn, signal, _X, noise_std=5.0, n_mc=100, seed=0
        )
        expected = {"estimate", "ci_lower", "ci_upper",
                    "mc_distribution", "ci_level"}
        assert expected.issubset(result.keys()), (
            f"Missing keys: {expected - result.keys()}"
        )

    def test_higher_noise_gives_wider_ci(self):
        """CI width must increase monotonically with noise_std."""
        signal = _make_signal()
        widths = []
        for ns in (1.0, 20.0, 80.0):
            r = monte_carlo_parameter_ci(
                _fit_fn, signal, _X, noise_std=ns, n_mc=1000, seed=0
            )
            widths.append(r["ci_upper"] - r["ci_lower"])
        assert widths[0] < widths[1] < widths[2], (
            f"CI widths not monotonically increasing: {widths}"
        )

    def test_zero_noise_std_tiny_ci(self):
        """With noise_std=0 every MC realisation is identical → zero-width CI."""
        signal = _make_signal()
        result = monte_carlo_parameter_ci(
            _fit_fn, signal, _X, noise_std=0.0, n_mc=200, seed=0
        )
        # All MC samples are identical to the original estimate
        np.testing.assert_allclose(
            result["mc_distribution"],
            result["estimate"],
            rtol=1e-9,
        )

    def test_ci_level_echo(self):
        """Returned ci_level must match the input ci_level."""
        signal = _make_signal()
        for level in (0.80, 0.95):
            result = monte_carlo_parameter_ci(
                _fit_fn, signal, _X, noise_std=5.0, n_mc=100,
                ci_level=level, seed=0,
            )
            assert result["ci_level"] == pytest.approx(level)


# ============================================================================
# TestVoxelwiseBootstrapCI
# ============================================================================

class TestVoxelwiseBootstrapCI:

    # Small spatial volume to keep tests fast
    _SHAPE   = (4, 4, 3)       # (x, y, z)

    def _make_image_series(self, tau=_TRUE_TAU, noise_std=0.0, seed=0):
        """Return image_series (x, y, z, n_samples) and a full mask."""
        rng    = np.random.default_rng(seed)
        nx, ny, nz = self._SHAPE
        n      = _X.size
        series = np.zeros((nx, ny, nz, n), dtype=np.float64)
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    s = _AMP * np.exp(-_X / tau)
                    if noise_std > 0.0:
                        s = s + rng.normal(0.0, noise_std, size=n)
                    series[ix, iy, iz, :] = s
        mask = np.ones(self._SHAPE, dtype=bool)
        return series, mask

    def test_output_shapes_match_spatial_dims(self):
        """All output maps must have shape (x, y, z)."""
        series, mask = self._make_image_series()
        result = voxelwise_bootstrap_ci(
            _fit_fn, series, _X, mask, n_bootstrap=50, seed=0
        )
        for key in ("ci_lower_map", "ci_upper_map", "ci_width_map", "estimate_map"):
            assert result[key].shape == self._SHAPE, (
                f"{key} has shape {result[key].shape}, expected {self._SHAPE}"
            )

    def test_ci_width_positive_in_mask(self):
        """CI width must be strictly positive for every in-mask voxel."""
        series, mask = self._make_image_series(noise_std=15.0)
        result = voxelwise_bootstrap_ci(
            _fit_fn, series, _X, mask, n_bootstrap=100, seed=0
        )
        assert np.all(result["ci_width_map"][mask] > 0), (
            "Some in-mask voxels have non-positive CI width."
        )

    def test_outside_mask_is_zero(self):
        """All output maps must be zero for out-of-mask voxels."""
        series, _ = self._make_image_series()
        # Create a mask with a hole in the corner
        mask              = np.ones(self._SHAPE, dtype=bool)
        mask[0, 0, 0]     = False
        mask[3, 3, 2]     = False
        result = voxelwise_bootstrap_ci(
            _fit_fn, series, _X, mask, n_bootstrap=50, seed=0
        )
        for key in ("ci_lower_map", "ci_upper_map", "ci_width_map", "estimate_map"):
            assert result[key][0, 0, 0] == 0.0, (
                f"Expected 0 outside mask for {key}[0,0,0]."
            )
            assert result[key][3, 3, 2] == 0.0, (
                f"Expected 0 outside mask for {key}[3,3,2]."
            )

    def test_estimate_map_matches_direct_fit(self):
        """estimate_map values must match fit_fn applied directly to each voxel."""
        series, mask = self._make_image_series()
        result = voxelwise_bootstrap_ci(
            _fit_fn, series, _X, mask, n_bootstrap=50, seed=0
        )
        nx, ny, nz = self._SHAPE
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    if mask[ix, iy, iz]:
                        expected = _fit_fn(_X, series[ix, iy, iz, :])
                        assert result["estimate_map"][ix, iy, iz] == pytest.approx(
                            expected, rel=1e-9
                        )

    def test_output_keys_present(self):
        """Result dict must contain all four documented keys."""
        series, mask = self._make_image_series()
        result = voxelwise_bootstrap_ci(
            _fit_fn, series, _X, mask, n_bootstrap=30, seed=0
        )
        expected_keys = {"ci_lower_map", "ci_upper_map", "ci_width_map", "estimate_map"}
        assert expected_keys.issubset(result.keys())


# ============================================================================
# TestPropagateUncertainty
# ============================================================================

class TestPropagateUncertainty:

    _SP = (5, 5, 3)   # spatial shape

    def _maps(self, t1_val=800.0, t2_val=80.0):
        """Return T1 and T2 maps filled with constants."""
        T1 = np.full(self._SP, t1_val, dtype=np.float64)
        T2 = np.full(self._SP, t2_val, dtype=np.float64)
        return {"T1": T1, "T2": T2}

    def _stds(self, t1_std=0.0, t2_std=0.0):
        T1_std = np.full(self._SP, t1_std, dtype=np.float64)
        T2_std = np.full(self._SP, t2_std, dtype=np.float64)
        return {"T1": T1_std, "T2": T2_std}

    @staticmethod
    def _formula(T1, T2):
        """Synthetic formula: ratio T2/T1."""
        return T2 / T1

    def test_zero_uncertainty_gives_zero_output_std(self):
        """When all param_stds are zero, output_std must be exactly zero."""
        maps = self._maps()
        stds = self._stds(t1_std=0.0, t2_std=0.0)
        mask = np.ones(self._SP, dtype=bool)
        result = propagate_uncertainty(maps, stds, self._formula, mask)
        np.testing.assert_array_equal(result["output_std"], 0.0)

    def test_output_shape_matches_input(self):
        """output and output_std must have the same shape as the parameter maps."""
        maps = self._maps()
        stds = self._stds(t1_std=10.0, t2_std=2.0)
        mask = np.ones(self._SP, dtype=bool)
        result = propagate_uncertainty(maps, stds, self._formula, mask)
        assert result["output"].shape     == self._SP
        assert result["output_std"].shape == self._SP

    def test_larger_std_gives_larger_output_std(self):
        """Doubling the input stds must increase the output std."""
        maps = self._maps()
        mask = np.ones(self._SP, dtype=bool)
        stds_small = self._stds(t1_std=10.0, t2_std=2.0)
        stds_large = self._stds(t1_std=50.0, t2_std=10.0)
        r_small = propagate_uncertainty(maps, stds_small, self._formula, mask)
        r_large = propagate_uncertainty(maps, stds_large, self._formula, mask)
        assert np.all(r_large["output_std"][mask] > r_small["output_std"][mask])

    def test_output_values_match_formula(self):
        """output must equal formula_fn evaluated at nominal parameters."""
        maps = self._maps(t1_val=800.0, t2_val=80.0)
        stds = self._stds(t1_std=5.0, t2_std=1.0)
        mask = np.ones(self._SP, dtype=bool)
        result   = propagate_uncertainty(maps, stds, self._formula, mask)
        expected = self._formula(**maps)
        np.testing.assert_allclose(result["output"][mask], expected[mask], rtol=1e-9)

    def test_outside_mask_is_zero(self):
        """output and output_std must be 0 outside the mask."""
        maps = self._maps()
        stds = self._stds(t1_std=10.0, t2_std=2.0)
        mask = np.ones(self._SP, dtype=bool)
        mask[0, 0, 0] = False
        result = propagate_uncertainty(maps, stds, self._formula, mask)
        assert result["output"][0, 0, 0]     == 0.0
        assert result["output_std"][0, 0, 0] == 0.0


# ============================================================================
# TestUncertaintyResult
# ============================================================================

class TestUncertaintyResult:

    def _make_result(self, method="bootstrap", ci_level=0.95, n_iterations=1000):
        sp = (4, 4, 2)
        return UncertaintyResult(
            estimate_map=np.ones(sp),
            ci_lower_map=np.zeros(sp),
            ci_upper_map=np.full(sp, 2.0),
            method=method,
            ci_level=ci_level,
            n_iterations=n_iterations,
        )

    def test_dataclass_instantiation(self):
        """UncertaintyResult must instantiate without error and store arrays."""
        result = self._make_result()
        assert result.method == "bootstrap"
        assert result.estimate_map.shape == (4, 4, 2)
        np.testing.assert_array_equal(result.ci_lower_map, 0.0)
        np.testing.assert_array_equal(result.ci_upper_map, 2.0)

    def test_ci_level_field(self):
        """ci_level field must store the supplied value."""
        for level in (0.80, 0.90, 0.95, 0.99):
            result = self._make_result(ci_level=level)
            assert result.ci_level == pytest.approx(level)

    def test_method_field_monte_carlo(self):
        """method field accepts 'monte_carlo' without error."""
        result = self._make_result(method="monte_carlo")
        assert result.method == "monte_carlo"

    def test_n_iterations_field(self):
        """n_iterations field stores the supplied integer."""
        result = self._make_result(n_iterations=500)
        assert result.n_iterations == 500

    def test_ci_width_from_dataclass(self):
        """ci_upper_map - ci_lower_map == 2.0 for the default fixture."""
        result = self._make_result()
        width  = result.ci_upper_map - result.ci_lower_map
        np.testing.assert_array_equal(width, 2.0)
