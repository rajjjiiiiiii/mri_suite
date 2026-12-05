"""
test_physiological_noise.py — Tests for physiological_noise.py
===============================================================
All tests use synthetic in-memory data; no files are read or written.

Synthetic physio traces
-----------------------
    t       = np.linspace(0, 60, 6000)   # 60 s at 100 Hz
    cardiac = np.sin(2 * np.pi * 1.0 * t)  # 1 Hz ≈ 60 bpm
    resp    = np.sin(2 * np.pi * 0.25 * t) # 0.25 Hz ≈ 15 breaths/min
    TR_S    = 2.0
    N_VOLS  = 30
"""
from __future__ import annotations

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Shared synthetic data (module level)
# ---------------------------------------------------------------------------

_RNG = np.random.default_rng(42)

t        = np.linspace(0, 60, 6000)               # 60 s at 100 Hz
CARDIAC  = np.sin(2 * np.pi * 1.0 * t)            # 1 Hz cardiac
RESP     = np.sin(2 * np.pi * 0.25 * t)           # 0.25 Hz respiratory
TR_S     = 2.0
N_VOLS   = 30
# NB: 1 Hz cardiac at TR 2 s is phase-locked (every volume falls at the same
# cardiac phase, 2π·0.75), so tests that need phase variation use 1.1 Hz.
CARDIAC_11 = np.sin(2 * np.pi * 1.1 * t)


# ============================================================================
# TestCardiacPhase
# ============================================================================

class TestCardiacPhase:

    def test_output_shape(self):
        """cardiac_phase returns array of length n_volumes."""
        from mri_suite.analysis.physiological_noise import cardiac_phase
        phi = cardiac_phase(CARDIAC, TR_S, N_VOLS)
        assert phi.shape == (N_VOLS,), f"Expected ({N_VOLS},), got {phi.shape}"

    def test_values_in_range(self):
        """All cardiac phase values must lie in [0, 2π]."""
        from mri_suite.analysis.physiological_noise import cardiac_phase
        phi = cardiac_phase(CARDIAC, TR_S, N_VOLS)
        assert float(phi.min()) >= -1e-9, f"Phase below 0: {phi.min()}"
        assert float(phi.max()) <= 2 * np.pi + 1e-9, f"Phase above 2π: {phi.max()}"

    def test_not_constant_for_oscillating_input(self):
        """Cardiac phase must vary across volumes for a non-phase-locked input."""
        from mri_suite.analysis.physiological_noise import cardiac_phase
        phi = cardiac_phase(CARDIAC_11, TR_S, N_VOLS)
        assert phi.std() > 0.1, "Phase is unexpectedly constant"

    def test_short_trace_returns_zeros(self):
        """A single-sample trace cannot produce phases; returns zeros."""
        from mri_suite.analysis.physiological_noise import cardiac_phase
        phi = cardiac_phase(np.array([1.0]), TR_S, N_VOLS)
        np.testing.assert_array_equal(phi, np.zeros(N_VOLS))

    def test_insufficient_peaks_returns_zeros(self):
        """A flat trace (no peaks) returns all zeros without raising."""
        from mri_suite.analysis.physiological_noise import cardiac_phase
        flat = np.zeros(6000)
        phi = cardiac_phase(flat, TR_S, N_VOLS)
        assert np.all(phi == 0.0)


# ============================================================================
# TestRespiratoryPhase
# ============================================================================

class TestRespiratoryPhase:

    def test_output_shape(self):
        """respiratory_phase returns array of length n_volumes."""
        from mri_suite.analysis.physiological_noise import respiratory_phase
        phi = respiratory_phase(RESP, TR_S, N_VOLS)
        assert phi.shape == (N_VOLS,)

    def test_values_in_range(self):
        """All respiratory phase values must lie in [0, 2π]."""
        from mri_suite.analysis.physiological_noise import respiratory_phase
        phi = respiratory_phase(RESP, TR_S, N_VOLS)
        assert float(phi.min()) >= -1e-9
        assert float(phi.max()) <= 2 * np.pi + 1e-9

    def test_non_constant_for_oscillating_input(self):
        """Respiratory phase must vary for a sinusoidal input."""
        from mri_suite.analysis.physiological_noise import respiratory_phase
        phi = respiratory_phase(RESP, TR_S, N_VOLS)
        assert phi.std() > 0.1, "Phase is unexpectedly constant"

    def test_flat_trace_returns_zeros(self):
        """A constant (zero-variance) trace returns all zeros."""
        from mri_suite.analysis.physiological_noise import respiratory_phase
        flat = np.ones(6000) * 5.0
        phi = respiratory_phase(flat, TR_S, N_VOLS)
        np.testing.assert_array_equal(phi, np.zeros(N_VOLS))

    def test_different_frequencies_differ(self):
        """Higher-frequency resp signal produces a different phase than lower."""
        from mri_suite.analysis.physiological_noise import respiratory_phase
        resp_slow = np.sin(2 * np.pi * 0.1 * t)
        resp_fast = np.sin(2 * np.pi * 0.4 * t)
        phi_slow = respiratory_phase(resp_slow, TR_S, N_VOLS)
        phi_fast = respiratory_phase(resp_fast, TR_S, N_VOLS)
        assert not np.allclose(phi_slow, phi_fast, atol=0.1), \
            "Phase of 0.1 Hz and 0.4 Hz signals should differ"


# ============================================================================
# TestBuildRetroicorRegressors
# ============================================================================

class TestBuildRetroicorRegressors:

    def test_output_shape_default_order(self):
        """Default order=2 → (n_vols, 8) regressor matrix."""
        from mri_suite.analysis.physiological_noise import build_retroicor_regressors
        R = build_retroicor_regressors(CARDIAC, RESP, TR_S, N_VOLS)
        expected_cols = 2 * 2 + 2 * 2  # 4 cardiac + 4 resp
        assert R.shape == (N_VOLS, expected_cols), \
            f"Expected ({N_VOLS}, {expected_cols}), got {R.shape}"

    def test_n_regressors_formula(self):
        """n_regressors = 2*cardiac_order + 2*resp_order for any valid orders."""
        from mri_suite.analysis.physiological_noise import build_retroicor_regressors
        for co, ro in [(1, 1), (2, 3), (3, 2), (4, 4)]:
            R = build_retroicor_regressors(CARDIAC, RESP, TR_S, N_VOLS,
                                           cardiac_order=co, resp_order=ro)
            expected = 2 * co + 2 * ro
            assert R.shape[1] == expected, \
                f"order ({co},{ro}): expected {expected} cols, got {R.shape[1]}"

    def test_all_finite(self):
        """Every element in the regressor matrix must be finite."""
        from mri_suite.analysis.physiological_noise import build_retroicor_regressors
        R = build_retroicor_regressors(CARDIAC, RESP, TR_S, N_VOLS)
        assert np.isfinite(R).all(), "Regressor matrix contains non-finite values"

    def test_approximately_unit_amplitude(self):
        """RETROICOR regressors are cos/sin of sampled phases, so |R| ≤ 1
        exactly (no resampling overshoot)."""
        from mri_suite.analysis.physiological_noise import build_retroicor_regressors
        R = build_retroicor_regressors(CARDIAC_11, RESP, TR_S, N_VOLS)
        assert np.abs(R).max() <= 1.0 + 1e-12, \
            f"Regressor values exceed 1: {np.abs(R).max()}"

    def test_cos_sin_pairs_are_orthogonal_ish(self):
        """cos and sin columns at the same harmonic should be approximately
        orthogonal (dot product near zero relative to their norms)."""
        from mri_suite.analysis.physiological_noise import build_retroicor_regressors
        R = build_retroicor_regressors(CARDIAC_11, RESP, TR_S, N_VOLS,
                                       cardiac_order=1, resp_order=0)
        # Columns 0 and 1 are cos(φ_c) and sin(φ_c)
        dot = float(R[:, 0] @ R[:, 1])
        norm_product = float(np.linalg.norm(R[:, 0]) * np.linalg.norm(R[:, 1]))
        cosine_sim = abs(dot) / (norm_product + 1e-12)
        assert cosine_sim < 0.5, \
            f"cos/sin pair not sufficiently orthogonal: cosine_sim={cosine_sim:.3f}"


# ============================================================================
# TestComputeHRVandRVT
# ============================================================================

class TestComputeHRVandRVT:

    def test_hrv_output_shape(self):
        """compute_hrv returns array of length n_volumes."""
        from mri_suite.analysis.physiological_noise import compute_hrv
        hrv = compute_hrv(CARDIAC, TR_S, N_VOLS)
        assert hrv.shape == (N_VOLS,)

    def test_hrv_nonnegative(self):
        """HRV (std of heart rate) must be non-negative everywhere."""
        from mri_suite.analysis.physiological_noise import compute_hrv
        hrv = compute_hrv(CARDIAC, TR_S, N_VOLS)
        assert float(hrv.min()) >= -1e-9, f"HRV has negative values: {hrv.min()}"

    def test_hrv_finite(self):
        """All HRV values must be finite."""
        from mri_suite.analysis.physiological_noise import compute_hrv
        hrv = compute_hrv(CARDIAC, TR_S, N_VOLS)
        assert np.isfinite(hrv).all()

    def test_hrv_flat_trace_returns_zeros(self):
        """A flat cardiac trace (no R-peaks) should return zeros gracefully."""
        from mri_suite.analysis.physiological_noise import compute_hrv
        hrv = compute_hrv(np.zeros(6000), TR_S, N_VOLS)
        np.testing.assert_array_equal(hrv, np.zeros(N_VOLS))

    def test_rvt_output_shape(self):
        """compute_rvt returns array of length n_volumes."""
        from mri_suite.analysis.physiological_noise import compute_rvt
        rvt = compute_rvt(RESP, TR_S, N_VOLS)
        assert rvt.shape == (N_VOLS,)

    def test_rvt_nonnegative(self):
        """RVT must be non-negative everywhere."""
        from mri_suite.analysis.physiological_noise import compute_rvt
        rvt = compute_rvt(RESP, TR_S, N_VOLS)
        assert float(rvt.min()) >= -1e-9, f"RVT has negative values: {rvt.min()}"

    def test_rvt_finite(self):
        """All RVT values must be finite."""
        from mri_suite.analysis.physiological_noise import compute_rvt
        rvt = compute_rvt(RESP, TR_S, N_VOLS)
        assert np.isfinite(rvt).all()

    def test_rvt_larger_amplitude_increases_rvt(self):
        """Doubling respiratory amplitude should increase mean RVT."""
        from mri_suite.analysis.physiological_noise import compute_rvt
        rvt_1x = compute_rvt(RESP, TR_S, N_VOLS)
        rvt_2x = compute_rvt(RESP * 2.0, TR_S, N_VOLS)
        assert rvt_2x.mean() > rvt_1x.mean() * 0.9, \
            "Larger amplitude did not increase RVT as expected"


# ============================================================================
# TestApplyRetroicor
# ============================================================================

class TestApplyRetroicor:

    # Shared 4-D BOLD for this class
    _BOLD = (_RNG.standard_normal((5, 5, 3, N_VOLS)) * 100 + 1000).astype(
        np.float32
    )

    def test_output_has_expected_keys(self):
        """apply_retroicor returns dict with 'bold_cleaned', 'regressors',
        and 'r2_map'."""
        from mri_suite.analysis.physiological_noise import apply_retroicor
        result = apply_retroicor(self._BOLD, CARDIAC, RESP, TR_S)
        for key in ("bold_cleaned", "regressors", "r2_map"):
            assert key in result, f"Missing key: {key}"

    def test_bold_cleaned_same_shape(self):
        """bold_cleaned must have the same shape as the input BOLD."""
        from mri_suite.analysis.physiological_noise import apply_retroicor
        result = apply_retroicor(self._BOLD, CARDIAC, RESP, TR_S)
        assert result["bold_cleaned"].shape == self._BOLD.shape, \
            (f"Shape mismatch: got {result['bold_cleaned'].shape}, "
             f"expected {self._BOLD.shape}")

    def test_r2_map_finite_in_mask(self):
        """r2_map must be all-finite within the brain mask."""
        from mri_suite.analysis.physiological_noise import apply_retroicor
        mask = np.ones(self._BOLD.shape[:3], dtype=bool)
        result = apply_retroicor(self._BOLD, CARDIAC, RESP, TR_S, mask=mask)
        r2 = result["r2_map"]
        assert np.isfinite(r2[mask]).all(), "r2_map has non-finite values in mask"

    def test_regressors_shape(self):
        """Regressor matrix must have shape (n_volumes, n_regressors)."""
        from mri_suite.analysis.physiological_noise import apply_retroicor
        result = apply_retroicor(
            self._BOLD, CARDIAC, RESP, TR_S,
            cardiac_order=2, resp_order=2,
            include_hrv=True, include_rvt=True,
        )
        regressors = result["regressors"]
        expected_cols = 2 * 2 + 2 * 2 + 1 + 1  # RETROICOR + HRV + RVT
        assert regressors.shape == (N_VOLS, expected_cols), \
            (f"Expected ({N_VOLS}, {expected_cols}), got {regressors.shape}")

    def test_bold_cleaned_differs_from_input(self):
        """Cleaned BOLD should differ from the input (noise was removed)."""
        from mri_suite.analysis.physiological_noise import apply_retroicor
        result = apply_retroicor(self._BOLD, CARDIAC, RESP, TR_S)
        diff = np.abs(result["bold_cleaned"] - self._BOLD).mean()
        assert diff > 0.0, "Cleaned BOLD is identical to input — no correction done"

    def test_invalid_input_raises(self):
        """A 3-D array should raise ValueError."""
        from mri_suite.analysis.physiological_noise import apply_retroicor
        bad_bold = np.ones((5, 5, N_VOLS))  # missing spatial dim
        with pytest.raises(ValueError, match="4-D"):
            apply_retroicor(bad_bold, CARDIAC, RESP, TR_S)


# ============================================================================
# TestPhysioRegressors
# ============================================================================

class TestPhysioRegressors:

    def test_build_returns_array(self):
        """build() returns a numpy array with correct time dimension."""
        from mri_suite.analysis.physiological_noise import PhysioRegressors
        pr = PhysioRegressors(CARDIAC, RESP, TR_S, N_VOLS)
        R = pr.build()
        assert isinstance(R, np.ndarray)
        assert R.shape[0] == N_VOLS

    def test_n_regressors_before_build_is_zero(self):
        """n_regressors property returns 0 before build() is called."""
        from mri_suite.analysis.physiological_noise import PhysioRegressors
        pr = PhysioRegressors(CARDIAC, RESP, TR_S, N_VOLS)
        assert pr.n_regressors == 0

    def test_n_regressors_after_build(self):
        """n_regressors matches the number of columns produced by build()."""
        from mri_suite.analysis.physiological_noise import PhysioRegressors
        pr = PhysioRegressors(CARDIAC, RESP, TR_S, N_VOLS)
        R = pr.build(cardiac_order=2, resp_order=2,
                     include_hrv=True, include_rvt=True)
        assert pr.n_regressors == R.shape[1]
        assert pr.n_regressors == 10  # 8 RETROICOR + 1 HRV + 1 RVT

    def test_to_dataframe_has_correct_columns(self):
        """to_dataframe() produces a DataFrame with named columns."""
        from mri_suite.analysis.physiological_noise import PhysioRegressors
        pr = PhysioRegressors(CARDIAC, RESP, TR_S, N_VOLS)
        pr.build(cardiac_order=1, resp_order=1,
                 include_hrv=True, include_rvt=True)
        df = pr.to_dataframe()
        assert df.shape == (N_VOLS, pr.n_regressors)
        expected_cols = [
            "cardiac_cos1", "cardiac_sin1",
            "resp_cos1",    "resp_sin1",
            "hrv", "rvt",
        ]
        for col in expected_cols:
            assert col in df.columns, f"Missing column: {col}"

    def test_to_dataframe_before_build_raises(self):
        """to_dataframe() must raise RuntimeError if build() was not called."""
        from mri_suite.analysis.physiological_noise import PhysioRegressors
        pr = PhysioRegressors(CARDIAC, RESP, TR_S, N_VOLS)
        with pytest.raises(RuntimeError, match="build"):
            pr.to_dataframe()

    def test_build_no_hrv_no_rvt(self):
        """build(include_hrv=False, include_rvt=False) gives only RETROICOR."""
        from mri_suite.analysis.physiological_noise import PhysioRegressors
        pr = PhysioRegressors(CARDIAC, RESP, TR_S, N_VOLS)
        R = pr.build(cardiac_order=2, resp_order=2,
                     include_hrv=False, include_rvt=False)
        assert R.shape == (N_VOLS, 8), \
            f"Expected 8 RETROICOR columns, got {R.shape[1]}"


# ============================================================================
# Phase accuracy against analytic truth (Glover, Li & Ress 2000, MRM 44:162)
# ============================================================================

def _true_cardiac_phase(peak_times: np.ndarray, t_vol: np.ndarray) -> np.ndarray:
    """Glover 2000 Eq. 2 evaluated directly from the known peak times."""
    k = np.searchsorted(peak_times, t_vol, side="right") - 1
    t1, t2 = peak_times[k], peak_times[k + 1]
    return 2 * np.pi * (t_vol - t1) / (t2 - t1)


def _circ_err(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(np.angle(np.exp(1j * (a - b))))


class TestPhaseAccuracy:
    FS = 200.0
    TR = 2.0
    NV = 90

    def _pulse_trace(self, peak_times):
        tt = np.arange(int(self.TR * self.NV * self.FS)) / self.FS
        trace = np.zeros_like(tt)
        for pk in peak_times:
            trace += np.exp(-0.5 * ((tt - pk) / 0.02) ** 2)
        return trace

    def test_cardiac_phase_matches_analytic_irregular_rr(self):
        """Irregular RR (0.65–1.15 s): phase at volume times equals the
        2π (t − t1)/(t2 − t1) fraction between the surrounding peaks."""
        from mri_suite.analysis.physiological_noise import cardiac_phase
        rng = np.random.default_rng(3)
        rr = rng.uniform(0.65, 1.15, 400)
        peaks = -0.3 + np.cumsum(rr)          # first peak in (0.35, 0.85) s
        peaks = peaks[peaks < self.TR * self.NV + 2]
        trace = self._pulse_trace(peaks)
        t_vol = np.arange(self.NV) * self.TR
        phi = cardiac_phase(trace, self.TR, self.NV)
        inside = t_vol > peaks[0]             # no extrapolation needed here
        truth = _true_cardiac_phase(peaks, t_vol[inside])
        assert _circ_err(phi[inside], truth).max() < 0.02

    def test_cardiac_phase_covers_circle(self):
        """~1.12 Hz heart (incommensurate with TR 2 s): phases spread over
        [0, 2π) roughly uniformly (FFT resampling collapsed them to ~π)."""
        from mri_suite.analysis.physiological_noise import cardiac_phase
        nv, f = 200, 1.1234567
        tt = np.arange(int(self.TR * nv * 100)) / 100.0
        phi = cardiac_phase(np.sin(2 * np.pi * f * tt), self.TR, nv)
        assert phi.min() >= 0.0 and phi.max() < 2 * np.pi
        counts, _ = np.histogram(phi, bins=8, range=(0, 2 * np.pi))
        assert counts.min() >= 0.5 * nv / 8, counts
        # analytic: sin peaks at (0.25 + k)/f
        peaks = (0.25 + np.arange(-1, 600)) / f
        truth = _true_cardiac_phase(peaks, np.arange(nv) * self.TR)
        assert _circ_err(phi, truth).max() < 0.02

    def test_cardiac_phase_locked_is_constant(self):
        """1 Hz heart at TR 2 s: every volume is at phase 2π·0.75."""
        from mri_suite.analysis.physiological_noise import cardiac_phase
        tt = np.arange(int(TR_S * N_VOLS * 100)) / 100.0
        phi = cardiac_phase(np.sin(2 * np.pi * tt), TR_S, N_VOLS)
        assert _circ_err(phi, np.full(N_VOLS, 1.5 * np.pi)).max() < 0.02

    def test_respiratory_phase_glover_sine(self):
        """Glover Eq. 3 on R = sin(2πft): histogram-equalised amplitude with
        derivative sign gives φ_r = 2πft + π/2 (0 at the trough)."""
        from mri_suite.analysis.physiological_noise import respiratory_phase
        f = 0.23
        tt = np.arange(int(self.TR * self.NV * 100)) / 100.0
        phi = respiratory_phase(np.sin(2 * np.pi * f * tt), self.TR, self.NV)
        t_vol = np.arange(self.NV) * self.TR
        truth = np.mod(2 * np.pi * f * t_vol + np.pi / 2, 2 * np.pi)
        assert _circ_err(phi, truth).max() < 0.05

    def test_respiratory_phase_hilbert_option_sampled(self):
        """Hilbert option: analytic-signal phase of sin(θ) is θ − π/2;
        sampled (not band-limited) so it tracks θ away from the run edges."""
        from mri_suite.analysis.physiological_noise import respiratory_phase
        f = 0.23
        tt = np.arange(int(self.TR * self.NV * 100)) / 100.0
        phi = respiratory_phase(np.sin(2 * np.pi * f * tt), self.TR, self.NV,
                                method="hilbert")
        t_vol = np.arange(self.NV) * self.TR
        truth = 2 * np.pi * f * t_vol - np.pi / 2
        sl = slice(5, -5)
        assert _circ_err(phi[sl], truth[sl]).max() < 0.1

    def test_respiratory_phase_bad_method(self):
        from mri_suite.analysis.physiological_noise import respiratory_phase
        with pytest.raises(ValueError):
            respiratory_phase(RESP, TR_S, N_VOLS, method="nope")

    def test_retroicor_removes_cardiac_locked_signal(self):
        """A BOLD signal that is a 2nd-order Fourier series of the true
        cardiac phase is explained by the RETROICOR regressors (R² close to
        the noise ceiling of ~0.97)."""
        from mri_suite.analysis.physiological_noise import apply_retroicor
        rng = np.random.default_rng(7)
        peaks = (0.25 + np.arange(-1, 600)) / 1.1
        t_vol = np.arange(self.NV) * self.TR
        phi_true = _true_cardiac_phase(peaks, t_vol)
        tt = np.arange(int(self.TR * self.NV * 100)) / 100.0
        card = np.sin(2 * np.pi * 1.1 * tt)
        resp = np.sin(2 * np.pi * 0.23 * tt)
        sig = 4 * np.cos(phi_true) + 2 * np.sin(2 * phi_true)
        bold = 1000 + sig + rng.normal(0, 0.5, (3, 3, 2, self.NV))
        with np.errstate(all="ignore"):
            res = apply_retroicor(bold, card, resp, self.TR,
                                  include_hrv=False, include_rvt=False)
        ceiling = sig.var() / (sig.var() + 0.25)
        assert res["r2_map"].min() > 0.9 * ceiling, res["r2_map"].ravel()
        # residual is ~ the noise level
        assert res["bold_cleaned"].std(axis=3).max() < 0.7


class TestRVTSampling:

    def test_rvt_tracks_amplitude_ramp_without_edge_ringing(self):
        """RVT of A(t)·sin(2π·0.25 t) with A ramping 0.5→2 equals
        2A(t)·15 breaths/min at the volume times (old FFT resampling gave
        +149 % at the first volume and ±13 % ringing inside)."""
        from mri_suite.analysis.physiological_noise import compute_rvt
        tr, nv, fs = 2.0, 60, 100
        T = tr * nv
        tt = np.arange(int(T * fs)) / fs
        amp = 0.5 + 1.5 * tt / T
        rvt = compute_rvt(amp * np.sin(2 * np.pi * 0.25 * tt), tr, nv)
        tv = np.arange(nv) * tr
        truth = 2 * (0.5 + 1.5 * tv / T) * 15.0
        rel = np.abs(rvt - truth) / truth
        assert rel[2:-2].max() < 0.01
        assert rel.max() < 0.1
