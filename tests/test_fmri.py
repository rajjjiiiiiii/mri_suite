"""
test_fmri.py — Tests for fmri_analysis.py
==========================================
All tests use synthetic data so no external tools or large files are needed.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

# ============================================================================
# Helpers
# ============================================================================

def _make_bold(shape=(8, 8, 4, 30), tr_s=2.0, rng_seed=0, tmp_path=None):
    """Create a synthetic BOLD array and optionally save as NIfTI."""
    rng  = np.random.default_rng(rng_seed)
    arr  = rng.normal(1000.0, 20.0, shape).astype(np.float32)
    if tmp_path is not None:
        import ants
        path = str(tmp_path / "bold.nii.gz")
        spacing = [2.0, 2.0, 3.0, tr_s]
        ants.from_numpy(arr, spacing=spacing).to_file(path)
        stem = "bold"
        (tmp_path / f"{stem}.json").write_text(json.dumps({
            "SeriesDescription": "BOLD",
            "RepetitionTime":    tr_s,
        }))
        return arr, path
    return arr


# ============================================================================
# canonical_hrf
# ============================================================================

class TestCanonicalHRF:

    def test_hrf_length(self):
        from mri_suite.analysis.fmri_analysis import canonical_hrf
        hrf = canonical_hrf(tr_s=2.0, duration_s=32.0)
        assert len(hrf) == 16  # ceil(32 / 2)

    def test_hrf_peak_normalised(self):
        from mri_suite.analysis.fmri_analysis import canonical_hrf
        hrf = canonical_hrf(tr_s=2.0)
        assert abs(hrf.max() - 1.0) < 1e-6

    def test_hrf_starts_near_zero(self):
        """HRF at t=0 should be close to zero (onset latency)."""
        from mri_suite.analysis.fmri_analysis import canonical_hrf
        hrf = canonical_hrf(tr_s=1.0)
        assert abs(hrf[0]) < 0.1

    def test_hrf_returns_undershoot(self):
        """Double-gamma HRF must have a negative undershoot after the peak."""
        from mri_suite.analysis.fmri_analysis import canonical_hrf
        hrf = canonical_hrf(tr_s=1.0, duration_s=32.0)
        assert hrf.min() < 0.0


# ============================================================================
# compute_tsnr
# ============================================================================

class TestComputeTSNR:

    def test_tsnr_shape(self, tmp_path):
        from mri_suite.analysis.fmri_analysis import compute_tsnr
        arr, path = _make_bold(tmp_path=tmp_path)
        out = compute_tsnr(path, outdir=str(tmp_path / "out"))
        assert out["tsnr"].shape == arr.shape[:3]

    def test_tsnr_positive(self, tmp_path):
        from mri_suite.analysis.fmri_analysis import compute_tsnr
        arr, path = _make_bold(tmp_path=tmp_path)
        out = compute_tsnr(path, outdir=str(tmp_path / "out"))
        assert out["tsnr"][out["tsnr"] > 0].min() > 0.0

    def test_tsnr_constant_series_is_zero(self, tmp_path):
        """A constant time-series (std=0) should give tSNR=0."""
        import ants

        from mri_suite.analysis.fmri_analysis import compute_tsnr
        arr = np.ones((4, 4, 2, 20), dtype=np.float32) * 500.0
        path = str(tmp_path / "const.nii.gz")
        ants.from_numpy(arr, spacing=[2., 2., 3., 2.]).to_file(path)
        (tmp_path / "const.json").write_text("{}")
        out = compute_tsnr(path, outdir=str(tmp_path / "out"))
        assert out["tsnr"].max() == 0.0

    def test_tsnr_keys(self, tmp_path):
        from mri_suite.analysis.fmri_analysis import compute_tsnr
        _, path = _make_bold(tmp_path=tmp_path)
        out = compute_tsnr(path, outdir=str(tmp_path / "out"))
        for k in ("tsnr", "mean_bold", "std_bold"):
            assert k in out


# ============================================================================
# scrub_volumes
# ============================================================================

class TestScrubVolumes:

    def test_scrub_removes_high_fd(self):
        from mri_suite.analysis.fmri_analysis import scrub_volumes
        arr = _make_bold()
        fd  = np.full(30, 0.1)
        fd[10] = 2.0   # one bad volume
        out = scrub_volumes(arr, fd, fd_thresh=0.5, min_contiguous=1)
        assert not out["keep_mask"][10]

    def test_scrub_keeps_good_volumes(self):
        from mri_suite.analysis.fmri_analysis import scrub_volumes
        arr = _make_bold()
        fd  = np.full(30, 0.1)
        out = scrub_volumes(arr, fd, fd_thresh=0.5, min_contiguous=1)
        assert out["n_censored"] == 0
        assert out["clean_bold"].shape[3] == 30

    def test_scrub_output_shape(self):
        from mri_suite.analysis.fmri_analysis import scrub_volumes
        arr = _make_bold()
        fd  = np.zeros(30)
        fd[5] = 1.0; fd[15] = 1.0
        out = scrub_volumes(arr, fd, fd_thresh=0.5, min_contiguous=1)
        assert out["clean_bold"].shape[3] == out["keep_mask"].sum()

    def test_scrub_dvars_threshold(self):
        from mri_suite.analysis.fmri_analysis import scrub_volumes
        arr   = _make_bold()
        fd    = np.full(30, 0.1)
        dvars = np.full(30, 0.5)
        dvars[20] = 5.0  # one volume exceeds DVARS threshold
        out = scrub_volumes(arr, fd, dvars, fd_thresh=0.5,
                            dvars_thresh=2.0, min_contiguous=1)
        assert not out["keep_mask"][20]

    def test_scrub_min_contiguous(self):
        """A 2-volume run between two bad volumes should be removed
        when min_contiguous=4."""
        from mri_suite.analysis.fmri_analysis import scrub_volumes
        arr = _make_bold(shape=(4, 4, 2, 20))
        fd  = np.full(20, 0.1)
        # Create a 2-vol good segment between bad ones
        fd[0] = fd[1] = fd[4] = fd[5] = 1.0
        out = scrub_volumes(arr, fd, fd_thresh=0.5, min_contiguous=4)
        # Volumes 2-3 (the short run) should also be censored
        assert not out["keep_mask"][2]
        assert not out["keep_mask"][3]


# ============================================================================
# regress_nuisance
# ============================================================================

class TestRegressNuisance:

    def test_residual_shape(self):
        from mri_suite.analysis.fmri_analysis import regress_nuisance
        arr = _make_bold()
        n_vols = arr.shape[3]
        confounds = np.random.default_rng(0).normal(0, 1, (n_vols, 3))
        out = regress_nuisance(arr, confounds)
        assert out.shape == arr.shape

    def test_removes_known_confound(self):
        """A confound that is identical to the BOLD signal should be
        largely removed from the residual."""
        from mri_suite.analysis.fmri_analysis import regress_nuisance
        n_vols  = 40
        confound = np.sin(np.linspace(0, 4 * np.pi, n_vols))
        bold     = np.zeros((4, 4, 2, n_vols), dtype=np.float32)
        # Fill all voxels with the confound signal
        bold[:] = confound
        out = regress_nuisance(bold, confound[:, np.newaxis])
        # Residual variance should be near zero
        assert out.std() < 1e-3

    def test_intercept_removed(self):
        """After regression with add_intercept=True, the mean of
        each voxel time-series should be near zero."""
        from mri_suite.analysis.fmri_analysis import regress_nuisance
        arr = _make_bold()  # mean ~1000
        out = regress_nuisance(arr, np.zeros((arr.shape[3], 1)))
        assert abs(out.mean()) < 1.0


# ============================================================================
# bandpass_filter
# ============================================================================

class TestBandpassFilter:

    def test_output_shape(self):
        from mri_suite.analysis.fmri_analysis import bandpass_filter
        arr = _make_bold(shape=(4, 4, 2, 60))
        out = bandpass_filter(arr, tr_s=2.0, low_hz=0.01, high_hz=0.10)
        assert out.shape == arr.shape

    def test_stops_low_frequency(self):
        """A 0.005 Hz signal (below the 0.01 Hz highpass cutoff) should be
        attenuated by the bandpass filter."""
        from mri_suite.analysis.fmri_analysis import bandpass_filter
        n_vols = 200; tr_s = 2.0
        t   = np.arange(n_vols) * tr_s
        sig = np.sin(2 * np.pi * 0.005 * t).astype(np.float32)
        arr = np.zeros((1, 1, 1, n_vols), np.float32) + sig
        out = bandpass_filter(arr, tr_s=tr_s, low_hz=0.01, high_hz=0.10)
        # Output variance should be much smaller than input
        assert out.var() < arr.var() * 0.1

    def test_passes_in_band_signal(self):
        """A 0.05 Hz signal (inside the band) should be largely preserved."""
        from mri_suite.analysis.fmri_analysis import bandpass_filter
        n_vols = 200; tr_s = 2.0
        t   = np.arange(n_vols) * tr_s
        sig = np.sin(2 * np.pi * 0.05 * t).astype(np.float32) * 100.0
        arr = np.zeros((1, 1, 1, n_vols), np.float32) + sig
        out = bandpass_filter(arr, tr_s=tr_s, low_hz=0.01, high_hz=0.10)
        # Output amplitude should be close to input amplitude (allow 20% loss)
        assert np.abs(out).max() > np.abs(arr).max() * 0.8

    def test_raises_on_invalid_band(self):
        from mri_suite.analysis.fmri_analysis import bandpass_filter
        arr = _make_bold(shape=(2, 2, 1, 40))
        with pytest.raises(ValueError, match="Nyquist"):
            bandpass_filter(arr, tr_s=2.0, low_hz=0.3, high_hz=0.5)


# ============================================================================
# compute_alff
# ============================================================================

class TestComputeALFF:

    def test_output_shapes(self):
        from mri_suite.analysis.fmri_analysis import compute_alff
        arr = _make_bold(shape=(6, 6, 3, 60))
        out = compute_alff(arr, tr_s=2.0)
        assert out["alff"].shape  == (6, 6, 3)
        assert out["falff"].shape == (6, 6, 3)

    def test_falff_in_zero_one(self):
        """fALFF is a fraction of total power, so must be in [0, 1]."""
        from mri_suite.analysis.fmri_analysis import compute_alff
        arr  = _make_bold(shape=(4, 4, 2, 60))
        mask = np.ones((4, 4, 2), bool)
        out  = compute_alff(arr, tr_s=2.0, mask=mask)
        vals = out["falff"][mask]
        assert vals.min() >= 0.0
        assert vals.max() <= 1.0 + 1e-6

    def test_alff_nonnegative(self):
        from mri_suite.analysis.fmri_analysis import compute_alff
        arr = _make_bold(shape=(4, 4, 2, 60))
        out = compute_alff(arr, tr_s=2.0)
        assert out["alff"].min() >= 0.0

    def test_alff_higher_for_band_signal(self):
        """A voxel with strong 0.05 Hz signal should have higher ALFF
        than a flat-spectrum noise voxel."""
        from mri_suite.analysis.fmri_analysis import compute_alff
        n  = 100; tr = 2.0
        t  = np.arange(n) * tr
        # Voxel 0: pure 0.05 Hz; Voxel 1: white noise
        arr    = np.zeros((2, 1, 1, n), np.float32)
        arr[0, 0, 0] = np.sin(2 * np.pi * 0.05 * t) * 100.0
        rng = np.random.default_rng(7)
        arr[1, 0, 0] = rng.normal(0, 5, n)
        out = compute_alff(arr, tr_s=tr)
        assert out["alff"][0, 0, 0] > out["alff"][1, 0, 0]


# ============================================================================
# compute_reho
# ============================================================================

class TestComputeReHo:

    def test_output_shape(self):
        from mri_suite.analysis.fmri_analysis import compute_reho
        arr = _make_bold(shape=(6, 6, 3, 30))
        out = compute_reho(arr, nn=7)
        assert out["reho"].shape == (6, 6, 3)

    def test_reho_in_zero_one(self):
        """Kendall's W must be in [0, 1]."""
        from mri_suite.analysis.fmri_analysis import compute_reho
        arr = _make_bold(shape=(4, 4, 2, 30))
        out = compute_reho(arr, nn=7)
        vals = out["reho"][out["reho"] > 0]
        assert vals.min() >= 0.0
        assert vals.max() <= 1.0 + 1e-6

    def test_reho_identical_timeseries_is_one(self):
        """All voxels with the same time-series → W = 1."""
        from mri_suite.analysis.fmri_analysis import compute_reho
        ts  = np.sin(np.linspace(0, 4 * np.pi, 30))
        arr = np.tile(ts, (6, 6, 3, 1)).astype(np.float32)
        out = compute_reho(arr, nn=7)
        inner = out["reho"][1:-1, 1:-1, 1:-1]
        assert np.all(inner > 0.99), f"Expected W≈1, got min={inner.min():.4f}"


# ============================================================================
# seed_correlation
# ============================================================================

class TestSeedCorrelation:

    def test_output_keys(self):
        from mri_suite.analysis.fmri_analysis import seed_correlation
        arr  = _make_bold()
        seed = np.zeros((8, 8, 4), bool); seed[3:5, 3:5, 1:3] = True
        out  = seed_correlation(arr, seed)
        assert "r_map"   in out
        assert "z_map"   in out
        assert "seed_ts" in out

    def test_r_map_range(self):
        """Pearson r values must be in [-1, 1]."""
        from mri_suite.analysis.fmri_analysis import seed_correlation
        arr  = _make_bold()
        seed = np.zeros((8, 8, 4), bool); seed[3, 3, 1] = True
        out  = seed_correlation(arr, seed, fisher_z=False)
        vals = out["r_map"]
        assert vals.min() >= -1.0 - 1e-4
        assert vals.max() <=  1.0 + 1e-4

    def test_seed_voxel_r_is_one(self):
        """A seed voxel correlated with itself should give r ≈ 1."""
        from mri_suite.analysis.fmri_analysis import seed_correlation
        arr  = _make_bold()
        seed = np.zeros((8, 8, 4), bool)
        seed[4, 4, 2] = True
        out  = seed_correlation(arr, seed, fisher_z=False)
        # The seed voxel's own correlation with the (single-voxel) seed ts ≈ 1
        assert out["r_map"][4, 4, 2] > 0.99

    def test_r_shape(self):
        from mri_suite.analysis.fmri_analysis import seed_correlation
        arr  = _make_bold(shape=(6, 6, 3, 40))
        seed = np.zeros((6, 6, 3), bool); seed[3, 3, 1] = True
        out  = seed_correlation(arr, seed)
        assert out["r_map"].shape == (6, 6, 3)

    def test_zero_variance_seed_raises(self):
        from mri_suite.analysis.fmri_analysis import seed_correlation
        arr  = np.ones((4, 4, 2, 20), np.float32) * 500.0
        seed = np.ones((4, 4, 2), bool)
        with pytest.raises(ValueError, match="zero variance"):
            seed_correlation(arr, seed)


# ============================================================================
# glm_first_level
# ============================================================================

class TestGLMFirstLevel:

    def _events(self, n_reps=2, onset_step=20.0, dur=10.0):
        return [
            {"onset_s": onset_step * (2 * i),     "duration_s": dur, "condition": "A"}
            for i in range(n_reps)
        ] + [
            {"onset_s": onset_step * (2 * i + 1), "duration_s": dur, "condition": "B"}
            for i in range(n_reps)
        ]

    def test_output_keys(self, tmp_path):
        from mri_suite.analysis.fmri_analysis import glm_first_level
        tr_s   = 2.0
        n_vols = 60
        arr, path = _make_bold(shape=(4, 4, 2, n_vols), tr_s=tr_s,
                               tmp_path=tmp_path)
        events = self._events()
        out = glm_first_level(path, events, tr_s=tr_s,
                              outdir=str(tmp_path / "glm"))
        for k in ("beta_maps", "t_maps", "z_maps", "design_matrix", "conditions"):
            assert k in out

    def test_conditions_extracted(self, tmp_path):
        from mri_suite.analysis.fmri_analysis import glm_first_level
        arr, path = _make_bold(shape=(4, 4, 2, 60), tmp_path=tmp_path)
        events = self._events()
        out = glm_first_level(path, events, tr_s=2.0,
                              outdir=str(tmp_path / "glm"))
        assert set(out["conditions"]) == {"A", "B"}

    def test_beta_map_shape(self, tmp_path):
        from mri_suite.analysis.fmri_analysis import glm_first_level
        arr, path = _make_bold(shape=(4, 4, 2, 60), tmp_path=tmp_path)
        events = self._events()
        out = glm_first_level(path, events, tr_s=2.0,
                              outdir=str(tmp_path / "glm"))
        for cond in out["conditions"]:
            assert out["beta_maps"][cond].shape == (4, 4, 2)

    def test_design_matrix_shape(self, tmp_path):
        """Design matrix should have one HRF + one deriv column per condition
        plus the intercept."""
        from mri_suite.analysis.fmri_analysis import glm_first_level
        arr, path = _make_bold(shape=(4, 4, 2, 60), tmp_path=tmp_path)
        events = self._events()   # 2 conditions
        out = glm_first_level(path, events, tr_s=2.0,
                              outdir=str(tmp_path / "glm"))
        # 1 intercept + 2 conditions × 2 (HRF + deriv) = 5 columns
        assert out["design_matrix"].shape == (60, 5)

    def test_activation_detected(self, tmp_path):
        """GLM should return a higher Z for the activated condition."""
        import ants

        from mri_suite.analysis.fmri_analysis import (
            _build_regressor,
            glm_first_level,
        )
        tr_s   = 2.0
        n_vols = 100
        # Synthesise a BOLD signal: voxel (2,2,1) responds to condition A
        arr    = np.random.default_rng(42).normal(1000., 5., (4, 4, 2, n_vols)).astype(np.float32)
        reg_A  = _build_regressor([0., 40., 80.], [10., 10., 10.], n_vols, tr_s)
        arr[2, 2, 1] += (reg_A * 50.0).astype(np.float32)
        path = str(tmp_path / "act.nii.gz")
        ants.from_numpy(arr, spacing=[2., 2., 3., tr_s]).to_file(path)
        (tmp_path / "act.json").write_text(json.dumps({"SeriesDescription": "BOLD"}))
        events = [
            {"onset_s":  0., "duration_s": 10., "condition": "A"},
            {"onset_s": 40., "duration_s": 10., "condition": "A"},
            {"onset_s": 80., "duration_s": 10., "condition": "A"},
        ]
        out = glm_first_level(path, events, tr_s=tr_s, ar1_whiten=False,
                              outdir=str(tmp_path / "glm_act"))
        z_activated  = float(out["z_maps"]["A"][2, 2, 1])
        # Compare against a corner voxel that has no added signal
        z_background = float(out["z_maps"]["A"][0, 0, 0])
        assert np.isfinite(z_activated), f"Z at activated voxel is {z_activated}"
        assert z_activated > z_background, \
            f"Activated Z={z_activated:.2f} not above background Z={z_background:.2f}"
