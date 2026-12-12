"""Tests for mri_suite.mapping.perfusion.dsc_mapping."""

from __future__ import annotations

import numpy as np

# ============================================================================
# dsc_mapping
# ============================================================================


class TestDSCMapping:
    def _make_dsc(self, nt=20, shape=(4, 4, 2), contrast_tp=3, te_ms=30.0, dr2_peak=8.0):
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

        te_ms = 30.0
        te_s = te_ms * 1e-3
        true_dr2 = 5.0
        S0 = 1000.0
        S = S0 * np.exp(-te_s * true_dr2)
        sig = np.zeros((1, 1, 1, 6), np.float32)
        sig[0, 0, 0, :3] = S0
        sig[0, 0, 0, 3:] = S
        dr2 = signal_to_dr2star(sig, te_ms, contrast_tp=2)
        assert abs(dr2[0, 0, 0, 4] - true_dr2) < 0.01, (
            f"ΔR2* formula: got {dr2[0, 0, 0, 4]:.4f}, expected {true_dr2}"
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
        ct = np.tile(aif * 0.5, (10, 1)).astype(np.float64)
        cbf, R = deconvolve_svd(ct, aif, dt=2.0)
        assert cbf.shape == (10,)
        assert R.shape == (10, nt)

    def test_deconvolve_svd_cbf_positive(self):
        """CBF must be positive for a valid input concentration curve."""
        from mri_suite.mapping.perfusion.dsc_mapping import deconvolve_svd

        nt = 20
        dt = 2.0
        aif = np.exp(-0.3 * np.arange(nt, dtype=float))
        ct = (aif * 0.4).reshape(1, nt).astype(np.float64)
        cbf, _ = deconvolve_svd(ct, aif, dt=dt)
        assert cbf[0] > 0.0

    def test_deconvolve_svd_csvd_gives_similar_result(self):
        """cSVD and SVD should give comparable CBF for a non-delayed curve."""
        from mri_suite.mapping.perfusion.dsc_mapping import deconvolve_svd

        nt = 20
        dt = 1.0
        aif = np.zeros(nt)
        aif[2:8] = np.hanning(6) * 5
        ct = np.convolve(aif, np.exp(-0.2 * np.arange(nt)), mode="full")[:nt]
        ct = ct.reshape(1, nt).astype(np.float64)
        cbf_std, _ = deconvolve_svd(ct, aif, dt, block_circulant=False)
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
        for key in ["cbf_mean", "cbf_std", "cbv_mean", "cbv_std", "mtt_mean", "n_voxels"]:
            assert key in s, f"Missing: {key}"

    def test_dsc_stats_roi(self):
        """Per-ROI stats are computed when rois provided."""
        from mri_suite.mapping.perfusion.dsc_mapping import dsc_stats

        cbf = np.full((8, 8, 4), 55.0, np.float32)
        cbv = np.full((8, 8, 4), 3.5, np.float32)
        mtt = np.full((8, 8, 4), 5.0, np.float32)
        mask = np.ones((8, 8, 4), bool)
        roi = {"tumour": mask.copy()}
        s = dsc_stats(cbf, cbv, mtt, mask, rois=roi)
        assert "roi_stats" in s
        assert abs(s["roi_stats"]["tumour"]["cbf_mean"] - 55.0) < 0.01
