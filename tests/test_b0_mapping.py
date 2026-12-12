"""Tests for mri_suite.mapping.fieldmaps.b0_mapping."""

from __future__ import annotations

import numpy as np
import pytest

# ============================================================================
# b0_mapping
# ============================================================================


class TestB0Mapping:
    def test_hz_to_ppm_at_3T(self):
        """1 Hz at 3T = 1/(¹H Larmor) * 1e6 ppm."""
        from mri_suite.mapping.fieldmaps.b0_mapping import hz_to_ppm

        larmor = 127.74e6
        result = hz_to_ppm(1.0, larmor)
        assert result == pytest.approx(1.0 / larmor * 1e6, rel=1e-6)

    def test_hz_to_rad_s(self):
        """1 Hz = 2π rad/s."""
        from mri_suite.mapping.fieldmaps.b0_mapping import hz_to_rad_s

        assert hz_to_rad_s(1.0) == pytest.approx(2 * np.pi, rel=1e-6)

    def test_hz_to_rad_s_array(self):
        """Vectorised: array input."""
        from mri_suite.mapping.fieldmaps.b0_mapping import hz_to_rad_s

        arr = np.array([1.0, 2.0, 0.5])
        np.testing.assert_allclose(hz_to_rad_s(arr), arr * 2 * np.pi)

    def test_laplacian_unwrap_shape(self):
        """unwrap_phase returns same shape as input."""
        from mri_suite.mapping.fieldmaps.b0_mapping import _laplacian_unwrap

        ph = np.random.default_rng(0).uniform(-np.pi, np.pi, (8, 8, 4)).astype(np.float32)
        mask = np.ones((8, 8, 4), bool)
        unw = _laplacian_unwrap(ph, mask)
        assert unw.shape == ph.shape

    def test_laplacian_unwrap_zero_outside_mask(self):
        """Voxels outside the mask must be zero after unwrapping."""
        from mri_suite.mapping.fieldmaps.b0_mapping import _laplacian_unwrap

        ph = np.ones((8, 8, 4), np.float32)
        mask = np.zeros((8, 8, 4), bool)
        mask[2:6, 2:6, :] = True
        unw = _laplacian_unwrap(ph, mask)
        assert np.all(unw[~mask] == 0.0)

    def test_b0_stats_keys(self):
        """b0_stats returns all expected keys."""
        from mri_suite.mapping.fieldmaps.b0_mapping import b0_stats

        b0 = np.random.default_rng(1).normal(0, 25, (8, 8, 4)).astype(np.float32)
        mask = np.ones((8, 8, 4), bool)
        s = b0_stats(b0, mask)
        for key in ["mean_hz", "std_hz", "peak_to_peak", "pct95_hz", "n_voxels"]:
            assert key in s, f"Missing key: {key}"

    def test_b0_stats_std_positive(self):
        """Std must be positive for a non-constant B0 field."""
        from mri_suite.mapping.fieldmaps.b0_mapping import b0_stats

        b0 = np.random.default_rng(2).normal(0, 30, (12, 12, 6)).astype(np.float32)
        mask = np.ones((12, 12, 6), bool)
        s = b0_stats(b0, mask)
        assert s["std_hz"] > 0

    def test_b0_stats_roi(self):
        """Per-ROI stats are computed when rois dict is provided."""
        from mri_suite.mapping.fieldmaps.b0_mapping import b0_stats

        b0 = np.ones((8, 8, 4), np.float32) * 10.0
        mask = np.ones((8, 8, 4), bool)
        roi = {"frontal": mask.copy(), "parietal": mask.copy()}
        s = b0_stats(b0, mask, rois=roi)
        assert "roi_stats" in s
        assert "frontal" in s["roi_stats"]
        assert abs(s["roi_stats"]["frontal"]["mean_hz"] - 10.0) < 1e-4

    def test_b0_stats_n_voxels(self):
        """n_voxels matches mask count."""
        from mri_suite.mapping.fieldmaps.b0_mapping import b0_stats

        b0 = np.random.default_rng(3).normal(0, 20, (6, 6, 3)).astype(np.float32)
        mask = np.zeros((6, 6, 3), bool)
        mask[:3, :, :] = True
        s = b0_stats(b0, mask)
        assert s["n_voxels"] == int(mask.sum())

    def test_dual_echo_gre_delta_te_validation(self, tmp_path):
        """dual_echo_gre raises ValueError when TE2 ≤ TE1."""
        import ants

        from mri_suite.mapping.fieldmaps.b0_mapping import dual_echo_gre

        arr = np.random.default_rng(4).uniform(-np.pi, np.pi, (4, 4, 2)).astype(np.float32)
        p1 = str(tmp_path / "ph1.nii.gz")
        p2 = str(tmp_path / "ph2.nii.gz")
        ants.from_numpy(arr).to_file(p1)
        ants.from_numpy(arr).to_file(p2)
        with pytest.raises(ValueError, match="TE2"):
            dual_echo_gre(p1, p2, te1_ms=9.84, te2_ms=4.92, outdir=str(tmp_path))
