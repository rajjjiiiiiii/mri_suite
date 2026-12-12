"""Tests for mri_suite.mapping.susceptibility.qsm_mapping."""

from __future__ import annotations

import numpy as np

# ============================================================================
# qsm_mapping
# ============================================================================

class TestQSMMapping:

    def test_unwrap_phase_shape(self):
        """unwrap_phase returns same shape as input."""
        from mri_suite.mapping.susceptibility.qsm_mapping import unwrap_phase
        ph   = np.random.default_rng(0).uniform(-np.pi, np.pi, (8, 8, 4)).astype(np.float32)
        mask = np.ones((8, 8, 4), bool)
        unw  = unwrap_phase(ph, mask)
        assert unw.shape == ph.shape

    def test_unwrap_phase_zero_outside_mask(self):
        """Voxels outside mask must be zero."""
        from mri_suite.mapping.susceptibility.qsm_mapping import unwrap_phase
        ph   = np.ones((8, 8, 4), np.float32) * 1.0
        mask = np.zeros((8, 8, 4), bool); mask[2:6, 2:6, 1:3] = True
        unw  = unwrap_phase(ph, mask)
        assert np.all(unw[~mask] == 0.0)

    def test_remove_background_reduces_amplitude(self):
        """Background removal must reduce the field range (removes slow variation)."""
        from mri_suite.mapping.susceptibility.qsm_mapping import remove_background
        rng  = np.random.default_rng(1)
        # Smooth background + local noise
        X, Y = np.mgrid[0:16, 0:16]
        bg   = 0.5 * np.sin(X * 0.2) + 0.5 * np.cos(Y * 0.15)
        bg   = np.tile(bg[:,:,None], (1, 1, 8)).astype(np.float32)
        noise = rng.normal(0, 0.05, bg.shape).astype(np.float32)
        ph   = bg + noise
        mask = np.ones(ph.shape, bool)
        local = remove_background(ph, mask)
        # Local phase should have smaller std than the input (bg removed)
        assert local.std() < ph.std(), "Background removal must reduce overall std"

    def test_dipole_inversion_shape(self):
        """dipole_inversion output has same shape as input."""
        from mri_suite.mapping.susceptibility.qsm_mapping import dipole_inversion
        ph   = np.random.default_rng(2).normal(0, 0.1, (8, 8, 8)).astype(np.float32)
        mask = np.ones((8, 8, 8), bool)
        chi  = dipole_inversion(ph, mask, voxel_size=(2, 2, 2))
        assert chi.shape == ph.shape

    def test_dipole_inversion_finite(self):
        """dipole_inversion must produce all-finite output."""
        from mri_suite.mapping.susceptibility.qsm_mapping import dipole_inversion
        ph   = np.random.default_rng(3).normal(0, 0.3, (8, 8, 8)).astype(np.float32)
        mask = np.ones((8, 8, 8), bool)
        chi  = dipole_inversion(ph, mask)
        assert np.isfinite(chi).all()

    def test_dipole_inversion_zero_outside_mask(self):
        """Voxels outside mask should be zero after inversion."""
        from mri_suite.mapping.susceptibility.qsm_mapping import dipole_inversion
        ph   = np.random.default_rng(4).normal(0, 0.2, (8, 8, 8)).astype(np.float32)
        mask = np.zeros((8, 8, 8), bool); mask[2:6, 2:6, 2:6] = True
        chi  = dipole_inversion(ph, mask)
        assert np.all(chi[~mask] == 0.0)

    def test_qsm_stats_mean(self):
        """qsm_stats computes correct mean per ROI."""
        from mri_suite.mapping.susceptibility.qsm_mapping import qsm_stats
        chi  = np.full((8, 8, 4), 0.05, np.float32)
        roi  = {'putamen': np.ones((8, 8, 4), bool)}
        res  = qsm_stats(chi, roi)
        assert abs(res['putamen']['mean_ppm'] - 0.05) < 1e-4

    def test_qsm_stats_empty_roi(self):
        """Empty ROI returns nan mean and zero voxels."""
        from mri_suite.mapping.susceptibility.qsm_mapping import qsm_stats
        chi = np.zeros((4, 4, 2), np.float32)
        roi = {'empty': np.zeros((4, 4, 2), bool)}
        res = qsm_stats(chi, roi)
        assert res['empty']['n_voxels'] == 0
        assert np.isnan(res['empty']['mean_ppm'])
