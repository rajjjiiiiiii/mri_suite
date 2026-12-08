"""
test_new_modules.py — Tests for b0_mapping, b1_mapping, qsm_mapping, dsc_mapping
==================================================================================
All tests use synthetic data so no external tools or large files are needed.
"""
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
        ph   = np.random.default_rng(0).uniform(-np.pi, np.pi, (8, 8, 4)).astype(np.float32)
        mask = np.ones((8, 8, 4), bool)
        unw  = _laplacian_unwrap(ph, mask)
        assert unw.shape == ph.shape

    def test_laplacian_unwrap_zero_outside_mask(self):
        """Voxels outside the mask must be zero after unwrapping."""
        from mri_suite.mapping.fieldmaps.b0_mapping import _laplacian_unwrap
        ph   = np.ones((8, 8, 4), np.float32)
        mask = np.zeros((8, 8, 4), bool)
        mask[2:6, 2:6, :] = True
        unw  = _laplacian_unwrap(ph, mask)
        assert np.all(unw[~mask] == 0.0)

    def test_b0_stats_keys(self):
        """b0_stats returns all expected keys."""
        from mri_suite.mapping.fieldmaps.b0_mapping import b0_stats
        b0   = np.random.default_rng(1).normal(0, 25, (8, 8, 4)).astype(np.float32)
        mask = np.ones((8, 8, 4), bool)
        s    = b0_stats(b0, mask)
        for key in ['mean_hz', 'std_hz', 'peak_to_peak', 'pct95_hz', 'n_voxels']:
            assert key in s, f"Missing key: {key}"

    def test_b0_stats_std_positive(self):
        """Std must be positive for a non-constant B0 field."""
        from mri_suite.mapping.fieldmaps.b0_mapping import b0_stats
        b0   = np.random.default_rng(2).normal(0, 30, (12, 12, 6)).astype(np.float32)
        mask = np.ones((12, 12, 6), bool)
        s    = b0_stats(b0, mask)
        assert s['std_hz'] > 0

    def test_b0_stats_roi(self):
        """Per-ROI stats are computed when rois dict is provided."""
        from mri_suite.mapping.fieldmaps.b0_mapping import b0_stats
        b0   = np.ones((8, 8, 4), np.float32) * 10.0
        mask = np.ones((8, 8, 4), bool)
        roi  = {'frontal': mask.copy(), 'parietal': mask.copy()}
        s    = b0_stats(b0, mask, rois=roi)
        assert 'roi_stats' in s
        assert 'frontal'  in s['roi_stats']
        assert abs(s['roi_stats']['frontal']['mean_hz'] - 10.0) < 1e-4

    def test_b0_stats_n_voxels(self):
        """n_voxels matches mask count."""
        from mri_suite.mapping.fieldmaps.b0_mapping import b0_stats
        b0   = np.random.default_rng(3).normal(0, 20, (6, 6, 3)).astype(np.float32)
        mask = np.zeros((6, 6, 3), bool); mask[:3, :, :] = True
        s    = b0_stats(b0, mask)
        assert s['n_voxels'] == int(mask.sum())

    def test_dual_echo_gre_delta_te_validation(self, tmp_path):
        """dual_echo_gre raises ValueError when TE2 ≤ TE1."""
        import ants

        from mri_suite.mapping.fieldmaps.b0_mapping import dual_echo_gre
        arr  = np.random.default_rng(4).uniform(-np.pi, np.pi, (4,4,2)).astype(np.float32)
        p1 = str(tmp_path / "ph1.nii.gz"); p2 = str(tmp_path / "ph2.nii.gz")
        ants.from_numpy(arr).to_file(p1); ants.from_numpy(arr).to_file(p2)
        with pytest.raises(ValueError, match="TE2"):
            dual_echo_gre(p1, p2, te1_ms=9.84, te2_ms=4.92, outdir=str(tmp_path))


# ============================================================================
# b1_mapping
# ============================================================================

class TestB1Mapping:

    def test_apply_b1_to_fa_uniform(self):
        """apply_b1_to_fa: uniform B1=0.9 × FA=10 → 9.0."""
        from mri_suite.mapping.fieldmaps.b1_mapping import apply_b1_to_fa
        b1  = np.full((4, 4, 2), 0.9, np.float32)
        out = apply_b1_to_fa(b1, 10.0)
        np.testing.assert_allclose(out, 9.0, rtol=1e-5)

    def test_apply_b1_to_fa_spatial_variation(self):
        """apply_b1_to_fa preserves spatial variation."""
        from mri_suite.mapping.fieldmaps.b1_mapping import apply_b1_to_fa
        b1 = np.array([[[0.8, 1.0, 1.2]]]).astype(np.float32)
        out = apply_b1_to_fa(b1, 10.0)
        np.testing.assert_allclose(out.ravel(), [8.0, 10.0, 12.0], rtol=1e-5)

    def test_b1_stats_mean_at_unity(self):
        """Perfect B1 map (all ones) → mean=1.0, std≈0."""
        from mri_suite.mapping.fieldmaps.b1_mapping import b1_stats
        b1   = np.ones((8, 8, 4), np.float32)
        mask = np.ones((8, 8, 4), bool)
        s    = b1_stats(b1, mask)
        assert abs(s['mean_ratio'] - 1.0) < 1e-4
        assert s['std_ratio'] < 1e-4

    def test_b1_stats_cov(self):
        """CoV = std/mean * 100."""
        from mri_suite.mapping.fieldmaps.b1_mapping import b1_stats
        rng  = np.random.default_rng(5)
        b1   = rng.normal(1.0, 0.08, (12, 12, 6)).astype(np.float32)
        mask = np.ones((12, 12, 6), bool)
        s    = b1_stats(b1, mask)
        expected_cov = s['std_ratio'] / s['mean_ratio'] * 100.0
        assert abs(s['cov_pct'] - expected_cov) < 0.01

    def test_dam_formula_recovers_fa(self):
        """DAM arccos formula exactly recovers the true FA."""
        # If S1=1000, S2=2*S1*cos(alpha), then arccos(S2/(2*S1)) == alpha
        nominal = 60.0
        S1 = np.full((4, 4, 2), 1000.0, np.float32)
        S2 = (2.0 * S1 * np.cos(np.deg2rad(nominal))).astype(np.float32)
        ratio = S2 / (2.0 * S1)
        alpha_true = np.rad2deg(np.arccos(np.clip(ratio, -1, 1)))
        np.testing.assert_allclose(alpha_true, nominal, rtol=1e-5)

    def test_afi_formula_recovers_fa(self):
        """AFI formula exactly recovers FA for known n, T1, TR."""
        # For a given alpha and n, verify the forward model + inversion round-trips
        nominal_fa = 45.0; n = 5.0
        alpha = np.deg2rad(nominal_fa)
        # Forward AFI signal ratio (T1 → ∞ approximation: E1≈0, E2≈0)
        # r ≈ (n - 1) / (n*cos(alpha) - 1) ... actually use exact formula for E1=E2=0
        # For T1→inf: E1=exp(-TR1/T1)→1, E2→1, ratio → 1 (degenerate)
        # Use large but finite T1=3000ms, TR1=20ms, TR2=100ms
        T1 = 3000.0; TR1 = 20.0; TR2 = TR1 * n
        E1 = np.exp(-TR1 / T1); E2 = np.exp(-TR2 / T1)
        ca = np.cos(alpha)
        r = (1 - E1 + (1 - E2)*ca) / (1 - E2 + (1 - E1)*ca*E2)
        # Invert
        cos_alpha_inv = (r * n - 1) / (n - r)
        alpha_inv = np.rad2deg(np.arccos(np.clip(cos_alpha_inv, -1, 1)))
        assert abs(alpha_inv - nominal_fa) < 0.5, f"AFI inversion: {alpha_inv:.2f} ≠ {nominal_fa}"

    def test_dream_recovers_true_b1(self, tmp_path):
        """dream() recovers B1 from physically simulated FID/STE signals.

        Nehrke & Börner 2012: STE ∝ ½·sin²α, FID ∝ cos²α.
        """
        import ants

        from mri_suite.mapping.fieldmaps.b1_mapping import dream
        nominal = 60.0
        b1_true = np.ones((12, 12, 6), np.float32)
        b1_true[:6] = 0.8
        b1_true[6:] = 1.2
        alpha = np.deg2rad(nominal) * b1_true
        fid = (1000.0 * np.cos(alpha) ** 2).astype(np.float32)
        ste = (1000.0 * 0.5 * np.sin(alpha) ** 2).astype(np.float32)
        pf, ps = str(tmp_path / "fid.nii.gz"), str(tmp_path / "ste.nii.gz")
        ants.from_numpy(fid).to_file(pf)
        ants.from_numpy(ste).to_file(ps)
        mask = str(tmp_path / "mask.nii.gz")
        ants.from_numpy(np.ones_like(fid)).to_file(mask)
        out = dream(pf, ps, nominal, outdir=str(tmp_path), smooth_mm=0, mask=mask)
        np.testing.assert_allclose(out["b1_ratio"], b1_true, rtol=1e-4)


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


# ============================================================================
# dsc_mapping
# ============================================================================

class TestDSCMapping:

    def _make_dsc(self, nt=20, shape=(4, 4, 2), contrast_tp=3,
                  te_ms=30.0, dr2_peak=8.0):
        """Synthetic DSC signal: flat pre-contrast, bolus drop after contrast_tp.

        The drop starts at frame contrast_tp+1 so that S0 (computed from
        frames 0..contrast_tp inclusive) is unaffected by the bolus.
        """
        sig = np.ones((*shape, nt), np.float32) * 1000.0
        # Signal drop during bolus (frames contrast_tp+1 onward)
        for t in range(contrast_tp + 1, min(contrast_tp + 7, nt)):
            drop = dr2_peak * np.exp(-0.5 * (t - contrast_tp - 1))
            sig[..., t] = 1000.0 * np.exp(-te_ms * 1e-3 * drop)
        return sig, contrast_tp

    def test_signal_to_dr2star_shape(self):
        """signal_to_dr2star returns same shape as input."""
        from mri_suite.mapping.perfusion.dsc_mapping import signal_to_dr2star
        sig, ci = self._make_dsc()
        dr2 = signal_to_dr2star(sig, te_ms=30.0, contrast_tp=ci)
        assert dr2.shape == sig.shape

    def test_signal_to_dr2star_pre_contrast_zero(self):
        """Pre-contrast ΔR2* must be near zero."""
        from mri_suite.mapping.perfusion.dsc_mapping import signal_to_dr2star
        sig, ci = self._make_dsc()
        dr2 = signal_to_dr2star(sig, te_ms=30.0, contrast_tp=ci)
        pre = dr2[..., :ci]
        assert np.abs(pre).max() < 0.1, f"Pre-contrast ΔR2* not near zero: {pre.max():.4f}"

    def test_signal_to_dr2star_formula(self):
        """ΔR2* = -ln(S/S0) / TE; verify for known signal."""
        from mri_suite.mapping.perfusion.dsc_mapping import signal_to_dr2star
        te_ms  = 30.0; te_s = te_ms * 1e-3
        true_dr2 = 5.0
        S0  = 1000.0
        S   = S0 * np.exp(-te_s * true_dr2)
        sig = np.zeros((1, 1, 1, 6), np.float32)
        sig[0, 0, 0, :3] = S0
        sig[0, 0, 0, 3:] = S
        dr2 = signal_to_dr2star(sig, te_ms, contrast_tp=2)
        assert abs(dr2[0, 0, 0, 4] - true_dr2) < 0.01, (
            f"ΔR2* formula: got {dr2[0,0,0,4]:.4f}, expected {true_dr2}"
        )

    def test_signal_to_dr2star_nonnegative_post_contrast(self):
        """Post-contrast ΔR2* (signal drop) must be non-negative."""
        from mri_suite.mapping.perfusion.dsc_mapping import signal_to_dr2star
        sig, ci = self._make_dsc(dr2_peak=6.0)
        dr2 = signal_to_dr2star(sig, te_ms=30.0, contrast_tp=ci)
        post = dr2[..., ci:]
        assert np.all(post >= -0.01), f"Negative post-contrast ΔR2*: {post.min():.4f}"

    def test_detect_aif_voxels_count(self):
        """detect_aif_voxels selects exactly n_voxels voxels."""
        from mri_suite.mapping.perfusion.dsc_mapping import detect_aif_voxels, signal_to_dr2star
        sig, ci = self._make_dsc(shape=(8, 8, 4))
        dr2 = signal_to_dr2star(sig, 30.0, ci)
        aif_curve, aif_mask = detect_aif_voxels(dr2, ci, n_voxels=10)
        assert aif_mask.sum() == 10

    def test_detect_aif_voxels_curve_shape(self):
        """AIF curve must have the same time dimension as the input."""
        from mri_suite.mapping.perfusion.dsc_mapping import detect_aif_voxels, signal_to_dr2star
        sig, ci = self._make_dsc()
        dr2 = signal_to_dr2star(sig, 30.0, ci)
        aif_curve, _ = detect_aif_voxels(dr2, ci, n_voxels=5)
        assert aif_curve.shape == (sig.shape[-1],)

    def test_detect_aif_voxels_positive_peak(self):
        """AIF must have a positive peak post-contrast."""
        from mri_suite.mapping.perfusion.dsc_mapping import detect_aif_voxels, signal_to_dr2star
        sig, ci = self._make_dsc(dr2_peak=8.0)
        dr2 = signal_to_dr2star(sig, 30.0, ci)
        aif_curve, _ = detect_aif_voxels(dr2, ci, n_voxels=5)
        assert aif_curve[ci:].max() > 0.0

    def test_deconvolve_svd_shapes(self):
        """deconvolve_svd output shapes are correct."""
        from mri_suite.mapping.perfusion.dsc_mapping import deconvolve_svd
        nt = 20
        aif = np.exp(-0.2 * np.arange(nt, dtype=float))
        ct  = np.tile(aif * 0.5, (10, 1)).astype(np.float64)
        cbf, R = deconvolve_svd(ct, aif, dt=2.0)
        assert cbf.shape == (10,)
        assert R.shape   == (10, nt)

    def test_deconvolve_svd_cbf_positive(self):
        """CBF must be positive for a valid input concentration curve."""
        from mri_suite.mapping.perfusion.dsc_mapping import deconvolve_svd
        nt  = 20; dt = 2.0
        aif = np.exp(-0.3 * np.arange(nt, dtype=float))
        ct  = (aif * 0.4).reshape(1, nt).astype(np.float64)
        cbf, _ = deconvolve_svd(ct, aif, dt=dt)
        assert cbf[0] > 0.0

    def test_deconvolve_svd_csvd_gives_similar_result(self):
        """cSVD and SVD should give comparable CBF for a non-delayed curve."""
        from mri_suite.mapping.perfusion.dsc_mapping import deconvolve_svd
        nt  = 20; dt = 1.0
        aif = np.zeros(nt); aif[2:8] = np.hanning(6) * 5
        ct  = np.convolve(aif, np.exp(-0.2 * np.arange(nt)), mode='full')[:nt]
        ct  = ct.reshape(1, nt).astype(np.float64)
        cbf_std, _  = deconvolve_svd(ct, aif, dt, block_circulant=False)
        cbf_circ, _ = deconvolve_svd(ct, aif, dt, block_circulant=True)
        # They should agree within a factor of 2 for a non-delayed signal
        ratio = cbf_circ[0] / max(cbf_std[0], 1e-9)
        assert 0.5 < ratio < 2.0, f"cSVD/SVD ratio={ratio:.2f} — too divergent"

    def test_dsc_stats_keys(self):
        """dsc_stats returns all expected top-level keys."""
        from mri_suite.mapping.perfusion.dsc_mapping import dsc_stats
        cbf = np.random.rand(8, 8, 4).astype(np.float32) * 50
        cbv = np.random.rand(8, 8, 4).astype(np.float32) * 4
        mtt = np.random.rand(8, 8, 4).astype(np.float32) * 5
        mask = np.ones((8, 8, 4), bool)
        s = dsc_stats(cbf, cbv, mtt, mask)
        for key in ['cbf_mean', 'cbf_std', 'cbv_mean', 'cbv_std', 'mtt_mean', 'n_voxels']:
            assert key in s, f"Missing: {key}"

    def test_dsc_stats_roi(self):
        """Per-ROI stats are computed when rois provided."""
        from mri_suite.mapping.perfusion.dsc_mapping import dsc_stats
        cbf  = np.full((8, 8, 4), 55.0, np.float32)
        cbv  = np.full((8, 8, 4), 3.5, np.float32)
        mtt  = np.full((8, 8, 4), 5.0, np.float32)
        mask = np.ones((8, 8, 4), bool)
        roi  = {'tumour': mask.copy()}
        s    = dsc_stats(cbf, cbv, mtt, mask, rois=roi)
        assert 'roi_stats' in s
        assert abs(s['roi_stats']['tumour']['cbf_mean'] - 55.0) < 0.01
