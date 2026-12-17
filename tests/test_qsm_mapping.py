"""Tests for mri_suite.mapping.susceptibility.qsm_mapping."""

from __future__ import annotations

import numpy as np
import pytest

# ============================================================================
# qsm_mapping
# ============================================================================


class TestQSMMapping:
    def test_unwrap_phase_shape(self):
        """unwrap_phase returns same shape as input."""
        from mri_suite.mapping.susceptibility.qsm_mapping import unwrap_phase

        ph = np.random.default_rng(0).uniform(-np.pi, np.pi, (8, 8, 4)).astype(np.float32)
        mask = np.ones((8, 8, 4), bool)
        unw = unwrap_phase(ph, mask)
        assert unw.shape == ph.shape

    def test_unwrap_phase_zero_outside_mask(self):
        """Voxels outside mask must be zero."""
        from mri_suite.mapping.susceptibility.qsm_mapping import unwrap_phase

        ph = np.ones((8, 8, 4), np.float32) * 1.0
        mask = np.zeros((8, 8, 4), bool)
        mask[2:6, 2:6, 1:3] = True
        unw = unwrap_phase(ph, mask)
        assert np.all(unw[~mask] == 0.0)

    def test_remove_background_reduces_amplitude(self):
        """Background removal must reduce the field range (removes slow variation)."""
        from mri_suite.mapping.susceptibility.qsm_mapping import remove_background

        rng = np.random.default_rng(1)
        # Smooth background + local noise
        X, Y = np.mgrid[0:16, 0:16]
        bg = 0.5 * np.sin(X * 0.2) + 0.5 * np.cos(Y * 0.15)
        bg = np.tile(bg[:, :, None], (1, 1, 8)).astype(np.float32)
        noise = rng.normal(0, 0.05, bg.shape).astype(np.float32)
        ph = bg + noise
        mask = np.ones(ph.shape, bool)
        local = remove_background(ph, mask)
        # Local phase should have smaller std than the input (bg removed)
        assert local.std() < ph.std(), "Background removal must reduce overall std"

    def test_dipole_inversion_shape(self):
        """dipole_inversion output has same shape as input."""
        from mri_suite.mapping.susceptibility.qsm_mapping import dipole_inversion

        ph = np.random.default_rng(2).normal(0, 0.1, (8, 8, 8)).astype(np.float32)
        mask = np.ones((8, 8, 8), bool)
        chi = dipole_inversion(ph, mask, voxel_size=(2, 2, 2))
        assert chi.shape == ph.shape

    def test_dipole_inversion_finite(self):
        """dipole_inversion must produce all-finite output."""
        from mri_suite.mapping.susceptibility.qsm_mapping import dipole_inversion

        ph = np.random.default_rng(3).normal(0, 0.3, (8, 8, 8)).astype(np.float32)
        mask = np.ones((8, 8, 8), bool)
        chi = dipole_inversion(ph, mask)
        assert np.isfinite(chi).all()

    def test_dipole_inversion_zero_outside_mask(self):
        """Voxels outside mask should be zero after inversion."""
        from mri_suite.mapping.susceptibility.qsm_mapping import dipole_inversion

        ph = np.random.default_rng(4).normal(0, 0.2, (8, 8, 8)).astype(np.float32)
        mask = np.zeros((8, 8, 8), bool)
        mask[2:6, 2:6, 2:6] = True
        chi = dipole_inversion(ph, mask)
        assert np.all(chi[~mask] == 0.0)

    def test_qsm_stats_mean(self):
        """qsm_stats computes correct mean per ROI."""
        from mri_suite.mapping.susceptibility.qsm_mapping import qsm_stats

        chi = np.full((8, 8, 4), 0.05, np.float32)
        roi = {"putamen": np.ones((8, 8, 4), bool)}
        res = qsm_stats(chi, roi)
        assert abs(res["putamen"]["mean_ppm"] - 0.05) < 1e-4

    def test_qsm_stats_empty_roi(self):
        """Empty ROI returns nan mean and zero voxels."""
        from mri_suite.mapping.susceptibility.qsm_mapping import qsm_stats

        chi = np.zeros((4, 4, 2), np.float32)
        roi = {"empty": np.zeros((4, 4, 2), bool)}
        res = qsm_stats(chi, roi)
        assert res["empty"]["n_voxels"] == 0
        assert np.isnan(res["empty"]["mean_ppm"])


def _sphere(radius, chi_ppm=0.1, n=64):
    """Relative field (ppm) of a uniform sphere, from the analytic solution, B0 along z."""
    x, y, z = np.mgrid[:n, :n, :n] - n / 2.0
    r = np.sqrt(x**2 + y**2 + z**2)
    safe = np.maximum(r, 1e-6)
    field = np.where(
        r < radius, 0.0, chi_ppm / 3 * (radius / safe) ** 3 * (3 * (z / safe) ** 2 - 1)
    )
    return field, r < n * 0.42, r < radius - 1


def _phase(field_ppm, te_ms, field_t):
    """Phase (rad) of a field offset: 2π · γ · B0 · TE, with γ = 42.577 MHz/T."""
    return (2 * np.pi * 42.577 * field_t * field_ppm * te_ms * 1e-3).astype(np.float32)


class TestQSMUnits:
    """χ is in ppm: it must not depend on the echo time or the field strength."""

    @pytest.mark.parametrize(("te_ms", "field_t"), [(10.0, 3.0), (20.0, 3.0), (20.0, 1.5)])
    def test_dipole_inversion_recovers_known_chi(self, te_ms, field_t):
        from mri_suite.mapping.susceptibility.qsm_mapping import dipole_inversion

        field, mask, inside = _sphere(5)
        chi = dipole_inversion(
            _phase(field, te_ms, field_t), mask, larmor_hz=field_t * 42.577e6, echo_time_ms=te_ms
        )
        # TKD is approximate: allow 15 %
        assert chi[inside].mean() == pytest.approx(0.1, rel=0.15)

    def test_field_in_ppm_needs_no_echo_time(self):
        from mri_suite.mapping.susceptibility.qsm_mapping import dipole_inversion

        field, mask, inside = _sphere(5)
        with pytest.warns(UserWarning, match="echo_time_ms"):
            from_field = dipole_inversion(field, mask)
        from_phase = dipole_inversion(
            _phase(field, 20.0, 3.0), mask, larmor_hz=3 * 42.577e6, echo_time_ms=20.0
        )
        np.testing.assert_allclose(from_field, from_phase, atol=1e-5)

    def test_calculate_qsm_is_in_ppm(self, tmp_path):
        """The whole pipeline gives one χ for every echo time and field strength."""
        from mri_suite.core.io import save_nifti
        from mri_suite.mapping.susceptibility.qsm_mapping import calculate_qsm

        field, mask, inside = _sphere(3)
        mask_path = str(tmp_path / "mask.nii.gz")
        save_nifti(mask.astype(np.float32), mask_path, spacing=(1, 1, 1), origin=(0, 0, 0))
        means = []
        for i, (te_ms, field_t) in enumerate([(10.0, 3.0), (20.0, 3.0), (10.0, 7.0)]):
            phase = np.angle(np.exp(1j * _phase(field, te_ms, field_t))).astype(np.float32)
            path = str(tmp_path / f"phase{i}.nii.gz")
            save_nifti(phase, path, spacing=(1, 1, 1), origin=(0, 0, 0))
            res = calculate_qsm(path, te_ms, field_t, mask=mask_path, outdir=str(tmp_path / "out"))
            means.append(res["chi_ppm"][inside].mean())
        assert means[0] == pytest.approx(0.1, rel=0.2)  # small sphere: little lost to filtering
        np.testing.assert_allclose(means, means[0], rtol=0.01)

    @pytest.mark.parametrize(
        ("te_ms", "field_t"), [(0.0, 3.0), (-5.0, 3.0), (np.nan, 3.0), (20.0, 0.0)]
    )
    def test_bad_echo_time_or_field_raises(self, te_ms, field_t, tmp_path):
        from mri_suite.mapping.susceptibility.qsm_mapping import calculate_qsm

        with pytest.raises(ValueError, match="must be a positive number"):
            calculate_qsm("unused.nii.gz", te_ms, field_t, outdir=str(tmp_path))
