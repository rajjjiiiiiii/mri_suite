"""
Tests for longitudinal.py
==========================
All tests use synthetic NumPy arrays — no real scan data or external
dependencies required.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from mri_suite.analysis.longitudinal import (
    LongitudinalResult,
    compute_annualised_rate,
    compute_jacobian_determinant,
    compute_percent_change,
    compute_zscore_change,
    longitudinal_roi_summary,
)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)


def _cube(val: float = 1.0, shape: tuple = (4, 4, 4)) -> np.ndarray:
    """Return a constant float64 array."""
    return np.full(shape, val, dtype=np.float64)


def _rand(shape: tuple = (4, 4, 4)) -> np.ndarray:
    return RNG.random(shape).astype(np.float64) + 0.1  # avoid near-zero


# ============================================================================
# TestComputePercentChange
# ============================================================================

class TestComputePercentChange:
    """≥ 5 tests for compute_percent_change."""

    def test_zero_change_gives_zero_pct(self):
        """Identical baseline and followup → all pct_change == 0."""
        arr = _rand()
        out = compute_percent_change(arr, arr.copy())
        np.testing.assert_allclose(out["pct_change"], 0.0, atol=1e-5)

    def test_known_change_exact_pct(self):
        """followup = 2 * baseline → pct_change ≈ 100 % (for large baseline)."""
        baseline = _cube(10.0)
        followup = _cube(20.0)
        out = compute_percent_change(baseline, followup, epsilon=1e-9)
        # (20 - 10) / (|10| + 1e-9) * 100 ≈ 100 %
        np.testing.assert_allclose(out["pct_change"], 100.0, rtol=1e-4)

    def test_negative_change_gives_negative_pct(self):
        """followup < baseline → pct_change < 0 everywhere."""
        baseline = _cube(10.0)
        followup = _cube(5.0)
        out = compute_percent_change(baseline, followup)
        assert np.all(out["pct_change"] < 0)

    def test_mask_restricts_mean_computation(self):
        """baseline_mean and followup_mean respect the mask."""
        shape = (6, 6, 6)
        baseline = np.ones(shape, dtype=np.float64)
        followup = np.ones(shape, dtype=np.float64) * 2.0

        # Only the first half of the first axis is "in-brain"
        mask = np.zeros(shape, dtype=bool)
        mask[:3, :, :] = True

        out = compute_percent_change(baseline, followup, mask=mask)
        assert out["baseline_mean"] == pytest.approx(1.0, rel=1e-6)
        assert out["followup_mean"] == pytest.approx(2.0, rel=1e-6)

    def test_output_keys_present(self):
        """All four required keys must be present in the output dict."""
        out = compute_percent_change(_rand(), _rand())
        for key in ("pct_change", "abs_change", "baseline_mean", "followup_mean"):
            assert key in out

    def test_abs_change_correct(self):
        """abs_change must equal followup - baseline."""
        baseline = _rand()
        followup = _rand()
        out = compute_percent_change(baseline, followup)
        np.testing.assert_allclose(out["abs_change"], followup - baseline, atol=1e-5)

    def test_shape_mismatch_raises(self):
        """Mismatched shapes must raise ValueError."""
        with pytest.raises(ValueError):
            compute_percent_change(np.ones((3, 3, 3)), np.ones((3, 3, 4)))


# ============================================================================
# TestComputeZscoreChange
# ============================================================================

class TestComputeZscoreChange:
    """≥ 4 tests for compute_zscore_change."""

    def test_zero_change_vs_normative_gives_zero_z(self):
        """change_map == normative_mean → z_map == 0 everywhere."""
        mean_map = _rand()
        std_map  = _rand() * 0.5
        out = compute_zscore_change(mean_map, mean_map, std_map)
        np.testing.assert_allclose(out["z_map"], 0.0, atol=1e-5)

    def test_two_std_gives_z_of_two(self):
        """change = normative_mean + 2*std → z = 2 everywhere."""
        mean_map = _cube(0.0)
        std_map  = _cube(1.0)
        change   = _cube(2.0)   # 2 std above mean
        out = compute_zscore_change(change, mean_map, std_map)
        np.testing.assert_allclose(out["z_map"], 2.0, atol=1e-5)

    def test_abnormal_mask_correct_threshold(self):
        """|Z| > 2 → abnormal_mask True; |Z| == 1 → False."""
        mean_map = _cube(0.0)
        std_map  = _cube(1.0)

        # All voxels have z = 3 → all abnormal
        out_high = compute_zscore_change(_cube(3.0), mean_map, std_map)
        assert np.all(out_high["abnormal_mask"])

        # All voxels have z = 1 → none abnormal
        out_low = compute_zscore_change(_cube(1.0), mean_map, std_map)
        assert not np.any(out_low["abnormal_mask"])

    def test_mask_zeros_outside(self):
        """Voxels outside the mask should have z_map == 0."""
        shape    = (4, 4, 4)
        mean_map = _cube(0.0, shape)
        std_map  = _cube(1.0, shape)
        change   = _cube(5.0, shape)  # large z without mask

        mask = np.zeros(shape, dtype=bool)
        mask[0, 0, 0] = True  # only one voxel inside

        out = compute_zscore_change(change, mean_map, std_map, mask=mask)
        # Outside voxels must be zero
        assert out["z_map"][~mask].sum() == pytest.approx(0.0)
        # Inside voxel must be non-zero
        assert out["z_map"][0, 0, 0] != pytest.approx(0.0)

    def test_output_keys_present(self):
        """All three required output keys must be present."""
        out = compute_zscore_change(_rand(), _rand(), _rand() + 0.1)
        for key in ("z_map", "abnormal_mask", "mean_z_in_mask"):
            assert key in out


# ============================================================================
# TestComputeAnnualisedRate
# ============================================================================

class TestComputeAnnualisedRate:
    """≥ 3 tests for compute_annualised_rate."""

    def test_known_rate_exact(self):
        """baseline=0, followup=10, interval=365.25 days → annual_rate=10."""
        baseline = _cube(0.0)
        followup = _cube(10.0)
        out = compute_annualised_rate(baseline, followup, interval_days=365.25)
        np.testing.assert_allclose(out["annual_rate"], 10.0, rtol=1e-4)

    def test_interval_years_correct(self):
        """interval_years should equal interval_days / 365.25."""
        out = compute_annualised_rate(_rand(), _rand(), interval_days=182.625)
        assert out["interval_years"] == pytest.approx(182.625 / 365.25, rel=1e-6)

    def test_output_keys_present(self):
        """All three required output keys must be present."""
        out = compute_annualised_rate(_rand(), _rand(), interval_days=365.25)
        for key in ("annual_rate", "annual_rate_pct", "interval_years"):
            assert key in out

    def test_negative_interval_raises(self):
        """Non-positive interval_days must raise ValueError."""
        with pytest.raises(ValueError):
            compute_annualised_rate(_rand(), _rand(), interval_days=-10.0)

    def test_zero_interval_raises(self):
        """Zero interval_days must raise ValueError."""
        with pytest.raises(ValueError):
            compute_annualised_rate(_rand(), _rand(), interval_days=0.0)

    def test_half_year_doubles_rate_vs_full_year(self):
        """Same absolute change over half the interval → double the annual rate."""
        baseline = _cube(0.0)
        followup = _cube(5.0)
        out_full = compute_annualised_rate(baseline, followup, interval_days=365.25)
        out_half = compute_annualised_rate(baseline, followup, interval_days=182.625)
        np.testing.assert_allclose(
            out_half["annual_rate"], out_full["annual_rate"] * 2, rtol=1e-4
        )


# ============================================================================
# TestComputeJacobianDeterminant
# ============================================================================

class TestComputeJacobianDeterminant:
    """≥ 4 tests for compute_jacobian_determinant."""

    def test_identity_warp_gives_one(self):
        """Zero displacement field → Jacobian = 1 everywhere (interior)."""
        shape = (8, 8, 8)
        warp  = np.zeros((*shape, 3), dtype=np.float64)
        out   = compute_jacobian_determinant(warp)
        # Interior voxels (avoid boundary effects from finite differences)
        interior = out["jacobian"][1:-1, 1:-1, 1:-1]
        np.testing.assert_allclose(interior, 1.0, atol=1e-6)

    def test_uniform_expansion_gives_correct_jacobian(self):
        """Linear warp u = alpha * r → J = (1+alpha)^3.

        For a displacement u_x = alpha * x (and similarly y, z),
        the deformation gradient is diag(1+alpha, 1+alpha, 1+alpha),
        so det = (1 + alpha)^3.
        """
        alpha = 0.1
        shape = (10, 10, 10)
        xs    = np.arange(shape[0], dtype=np.float64)
        ys    = np.arange(shape[1], dtype=np.float64)
        zs    = np.arange(shape[2], dtype=np.float64)
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

        warp       = np.zeros((*shape, 3), dtype=np.float64)
        warp[..., 0] = alpha * X
        warp[..., 1] = alpha * Y
        warp[..., 2] = alpha * Z

        out      = compute_jacobian_determinant(warp, voxel_size_mm=(1.0, 1.0, 1.0))
        interior = out["jacobian"][2:-2, 2:-2, 2:-2]
        expected = (1.0 + alpha) ** 3
        np.testing.assert_allclose(interior, expected, rtol=1e-3)

    def test_fold_mask_empty_for_identity(self):
        """Zero displacement → no voxels should be flagged as folds."""
        warp = np.zeros((6, 6, 6, 3), dtype=np.float64)
        out  = compute_jacobian_determinant(warp)
        assert not np.any(out["fold_mask"])

    def test_output_shape_matches_spatial(self):
        """All output arrays must have the same spatial shape as the input."""
        shape = (5, 7, 9)
        warp  = np.zeros((*shape, 3), dtype=np.float64)
        out   = compute_jacobian_determinant(warp)
        for key in ("jacobian", "log_jacobian", "fold_mask", "expansion_mask"):
            assert out[key].shape == shape, f"{key} shape mismatch"

    def test_invalid_warp_raises(self):
        """Warp without 3-component last axis must raise ValueError."""
        with pytest.raises(ValueError):
            compute_jacobian_determinant(np.zeros((4, 4, 4, 2)))

    def test_expansion_mask_set_for_large_expansion(self):
        """A strongly expanding warp (alpha > 0) must set expansion_mask."""
        alpha = 0.5
        shape = (8, 8, 8)
        xs    = np.arange(shape[0], dtype=np.float64)
        ys    = np.arange(shape[1], dtype=np.float64)
        zs    = np.arange(shape[2], dtype=np.float64)
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        warp       = np.zeros((*shape, 3), dtype=np.float64)
        warp[..., 0] = alpha * X
        warp[..., 1] = alpha * Y
        warp[..., 2] = alpha * Z
        out = compute_jacobian_determinant(warp)
        # Interior voxels should all be in the expansion mask (J > 1)
        assert np.any(out["expansion_mask"][2:-2, 2:-2, 2:-2])


# ============================================================================
# TestLongitudinalROISummary
# ============================================================================

class TestLongitudinalROISummary:
    """≥ 3 tests for longitudinal_roi_summary."""

    def _make_maps(self, shape=(6, 6, 6)):
        baseline = _rand(shape)
        followup = baseline + 0.5
        return baseline, followup

    def test_n_rows_equals_n_rois(self):
        """Output list length must equal the number of ROI masks supplied."""
        baseline, followup = self._make_maps()
        shape = baseline.shape
        rois  = {
            "roi_a": np.ones(shape, dtype=bool),
            "roi_b": np.ones(shape, dtype=bool),
            "roi_c": np.ones(shape, dtype=bool),
        }
        result = longitudinal_roi_summary(baseline, followup, rois, 365.25)
        assert len(result) == 3

    def test_pct_change_matches_compute_percent_change(self):
        """ROI summary pct_change must match voxel-wise function over the same mask."""
        shape    = (8, 8, 8)
        baseline = _rand(shape)
        followup = baseline * 1.1  # 10 % increase
        mask     = np.ones(shape, dtype=bool)
        rois     = {"whole": mask}

        roi_out  = longitudinal_roi_summary(baseline, followup, rois, 365.25)
        pct_out  = compute_percent_change(baseline, followup, mask=mask)

        # The ROI summary uses scalar means, so compare against the mean pct.
        # We can also verify analytically: pct ≈ 10 %.
        assert roi_out[0]["pct_change"] == pytest.approx(
            pct_out["pct_change"].mean(), rel=0.05
        )

    def test_empty_roi_handled_gracefully(self):
        """An all-False ROI mask must not raise and must return NaN fields."""
        shape    = (4, 4, 4)
        baseline = _rand(shape)
        followup = _rand(shape)
        rois     = {"empty": np.zeros(shape, dtype=bool)}
        result   = longitudinal_roi_summary(baseline, followup, rois, 365.25)
        assert len(result) == 1
        assert math.isnan(result[0]["pct_change"])
        assert math.isnan(result[0]["baseline_mean"])

    def test_roi_names_preserved(self):
        """Each result dict must carry the corresponding 'roi' name."""
        shape    = (4, 4, 4)
        baseline = _rand(shape)
        followup = _rand(shape)
        names    = ["hippo", "cortex", "thalamus"]
        rois     = {n: np.ones(shape, dtype=bool) for n in names}
        result   = longitudinal_roi_summary(baseline, followup, rois, 365.25)
        returned_names = [r["roi"] for r in result]
        assert set(returned_names) == set(names)

    def test_annual_rate_consistent_with_abs_change(self):
        """annual_rate should equal abs_change / interval_years."""
        shape    = (4, 4, 4)
        baseline = _rand(shape)
        followup = baseline + 2.0
        rois     = {"region": np.ones(shape, dtype=bool)}
        interval = 730.5  # 2 years
        result   = longitudinal_roi_summary(baseline, followup, rois, interval)
        row      = result[0]
        expected = row["abs_change"] / (interval / 365.25)
        assert row["annual_rate"] == pytest.approx(expected, rel=1e-5)


# ============================================================================
# TestLongitudinalResult
# ============================================================================

class TestLongitudinalResult:
    """≥ 2 tests for the LongitudinalResult dataclass."""

    def test_dataclass_instantiation(self):
        """LongitudinalResult must instantiate with a pct_change_map array."""
        pct_map = np.zeros((4, 4, 4), dtype=np.float32)
        result  = LongitudinalResult(pct_change_map=pct_map, interval_days=365.25)
        assert result.pct_change_map is pct_map
        assert result.interval_days == pytest.approx(365.25)

    def test_optional_fields_default_none(self):
        """z_map, jacobian_map, and roi_summary must default to None."""
        result = LongitudinalResult(pct_change_map=np.zeros((2, 2, 2)))
        assert result.z_map is None
        assert result.jacobian_map is None
        assert result.roi_summary is None

    def test_optional_fields_can_be_set(self):
        """Optional fields must accept array/list values when provided."""
        pct   = np.zeros((3, 3, 3))
        z     = np.ones((3, 3, 3))
        jac   = np.ones((3, 3, 3)) * 1.05
        roi_s = [{"roi": "test", "pct_change": -5.0}]
        result = LongitudinalResult(
            pct_change_map=pct,
            z_map=z,
            jacobian_map=jac,
            roi_summary=roi_s,
            interval_days=180.0,
        )
        assert result.z_map is z
        assert result.jacobian_map is jac
        assert result.roi_summary is roi_s
