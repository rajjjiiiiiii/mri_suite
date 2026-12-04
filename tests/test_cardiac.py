"""
test_cardiac.py — Tests for cardiac_mapping module
===================================================
All tests use synthetic in-memory NumPy arrays.  No NIfTI files or disk I/O.
"""
from __future__ import annotations

import matplotlib
import numpy as np

matplotlib.use("Agg")   # headless backend for CI
import matplotlib.pyplot as plt

# ============================================================================
# TestFitMOLLIT1
# ============================================================================

class TestFitMOLLIT1:

    def _make_molli_signal(
        self,
        t1_true: float = 1000.0,
        shape: tuple = (4, 4, 1),
        noise_std: float = 0.0,
    ) -> tuple[np.ndarray, list[float]]:
        """Synthetic MOLLI signal with known T1.

        Uses A=1000, B=1900, T1*= t1_true / (B/A - 1) so that
        T1_corrected == t1_true.
        """
        ti_ms = [100.0, 180.0, 300.0, 500.0, 800.0, 1200.0, 2000.0]
        ti = np.array(ti_ms)
        A     = 1000.0
        B     = 1900.0
        # T1_corrected = T1* * (B/A - 1)  =>  T1* = T1_corrected / (B/A - 1)
        t1_star = t1_true / (B / A - 1.0)
        signal_1d = A - B * np.exp(-ti / t1_star)

        rng = np.random.default_rng(42)
        data = np.zeros((*shape, len(ti_ms)), dtype=np.float32)
        for idx in np.ndindex(shape):
            sig = signal_1d.copy()
            if noise_std > 0:
                sig += rng.normal(0, noise_std, sig.shape)
            data[idx] = sig.astype(np.float32)

        return data, ti_ms

    def test_known_t1_recovery(self):
        """Noiseless MOLLI fit recovers T1 within 1%."""
        from mri_suite.mapping.body.cardiac_mapping import fit_molli_t1
        t1_true = 1050.0
        data, ti_ms = self._make_molli_signal(t1_true=t1_true, shape=(2, 2, 1))
        out = fit_molli_t1(data, ti_ms, outdir="")
        t1_map = out["t1_map"]
        # All voxels should agree with the true T1
        fitted_vals = t1_map[t1_map > 0]
        assert len(fitted_vals) > 0, "No nonzero T1 values returned"
        np.testing.assert_allclose(fitted_vals, t1_true, rtol=0.01)

    def test_noisy_data_stability(self):
        """Noisy MOLLI fit stays within 5% of true T1 on average."""
        from mri_suite.mapping.body.cardiac_mapping import fit_molli_t1
        t1_true = 1000.0
        data, ti_ms = self._make_molli_signal(
            t1_true=t1_true, shape=(8, 8, 1), noise_std=20.0
        )
        out = fit_molli_t1(data, ti_ms, outdir="")
        fitted = out["t1_map"][out["t1_map"] > 0]
        assert len(fitted) > 0
        mean_err = float(np.abs(np.mean(fitted) - t1_true) / t1_true)
        assert mean_err < 0.05, f"Mean T1 error {mean_err:.3f} > 5%"

    def test_mask_restricts_fitting(self):
        """Voxels outside the mask are zero in the output."""
        from mri_suite.mapping.body.cardiac_mapping import fit_molli_t1
        data, ti_ms = self._make_molli_signal(shape=(4, 4, 1))
        mask = np.zeros((4, 4, 1), dtype=bool)
        mask[1:3, 1:3, 0] = True    # only 4 voxels active
        out = fit_molli_t1(data, ti_ms, mask=mask, outdir="")
        t1_map = out["t1_map"]
        # Voxels outside mask must be zero
        assert np.all(t1_map[~mask] == 0.0), "Outside-mask voxels are not zero"
        # Inside-mask voxels must be nonzero
        assert np.all(t1_map[mask] > 0.0), "Inside-mask voxels should be nonzero"

    def test_output_keys_present(self):
        """fit_molli_t1 returns all required keys."""
        from mri_suite.mapping.body.cardiac_mapping import fit_molli_t1
        data, ti_ms = self._make_molli_signal(shape=(2, 2, 1))
        out = fit_molli_t1(data, ti_ms, outdir="")
        for key in ["t1_map", "t1star_map", "A_map", "B_map",
                    "fit_quality_map", "method"]:
            assert key in out, f"Missing key: {key}"

    def test_t1_clipped_to_5000(self):
        """T1 map is clipped to [0, 5000] ms."""
        from mri_suite.mapping.body.cardiac_mapping import fit_molli_t1
        data, ti_ms = self._make_molli_signal(shape=(2, 2, 1))
        out = fit_molli_t1(data, ti_ms, outdir="")
        assert out["t1_map"].max() <= 5000.0
        assert out["t1_map"].min() >= 0.0

    def test_shmollie_method_label(self):
        """method='ShMOLLI' is stored in the result dict."""
        from mri_suite.mapping.body.cardiac_mapping import fit_molli_t1
        data, ti_ms = self._make_molli_signal(shape=(2, 2, 1))
        out = fit_molli_t1(data, ti_ms, outdir="", method="ShMOLLI")
        assert out["method"] == "ShMOLLI"

    def test_output_shape_matches_input(self):
        """Output maps have spatial shape matching input."""
        from mri_suite.mapping.body.cardiac_mapping import fit_molli_t1
        shape = (5, 6, 2)
        data, ti_ms = self._make_molli_signal(shape=shape)
        out = fit_molli_t1(data, ti_ms, outdir="")
        assert out["t1_map"].shape == shape


# ============================================================================
# TestFitT2Star
# ============================================================================

class TestFitT2Star:

    def _make_t2star_signal(
        self,
        t2star_true_ms: float = 30.0,
        shape: tuple = (4, 4, 1),
        s0: float = 1000.0,
    ) -> tuple[np.ndarray, list[float]]:
        """Synthetic T2* signal: S(TE) = S0 * exp(-TE * R2*)."""
        te_ms  = [1.5, 3.0, 5.0, 8.0, 12.0, 20.0]
        te_s   = np.array(te_ms) / 1000.0
        r2star = 1.0 / (t2star_true_ms / 1000.0)
        signal_1d = s0 * np.exp(-te_s * r2star)
        data = np.zeros((*shape, len(te_ms)), dtype=np.float32)
        for idx in np.ndindex(shape):
            data[idx] = signal_1d.astype(np.float32)
        return data, te_ms

    def test_known_t2star_recovery(self):
        """Noiseless T2* fit recovers T2* within 5%."""
        from mri_suite.mapping.body.cardiac_mapping import fit_t2star
        t2s_true = 25.0
        data, te_ms = self._make_t2star_signal(t2star_true_ms=t2s_true,
                                                shape=(3, 3, 1))
        out = fit_t2star(data, te_ms, outdir="")
        fitted = out["t2star_map"][out["t2star_map"] > 0]
        assert len(fitted) > 0
        np.testing.assert_allclose(fitted, t2s_true, rtol=0.05)

    def test_output_shape(self):
        """t2star_map, r2star_map, s0_map have the correct spatial shape."""
        from mri_suite.mapping.body.cardiac_mapping import fit_t2star
        shape = (4, 5, 2)
        data, te_ms = self._make_t2star_signal(shape=shape)
        out = fit_t2star(data, te_ms, outdir="")
        for key in ["t2star_map", "r2star_map", "s0_map"]:
            assert out[key].shape == shape, f"{key} shape mismatch"

    def test_all_zero_echo_gives_zeros(self):
        """All-zero signal voxels result in zero T2* (not NaN or error)."""
        from mri_suite.mapping.body.cardiac_mapping import fit_t2star
        data = np.zeros((2, 2, 1, 6), dtype=np.float32)
        te_ms = [1.5, 3.0, 5.0, 8.0, 12.0, 20.0]
        out = fit_t2star(data, te_ms, outdir="")
        assert np.all(out["t2star_map"] == 0.0)
        assert np.all(out["r2star_map"] == 0.0)

    def test_output_keys_present(self):
        """fit_t2star returns all required keys."""
        from mri_suite.mapping.body.cardiac_mapping import fit_t2star
        data, te_ms = self._make_t2star_signal()
        out = fit_t2star(data, te_ms, outdir="")
        for key in ["t2star_map", "r2star_map", "s0_map"]:
            assert key in out, f"Missing key: {key}"

    def test_r2star_t2star_consistency(self):
        """r2star_map * t2star_map ≈ 1000 where both are nonzero."""
        from mri_suite.mapping.body.cardiac_mapping import fit_t2star
        data, te_ms = self._make_t2star_signal(t2star_true_ms=40.0,
                                                shape=(2, 2, 1))
        out = fit_t2star(data, te_ms, outdir="")
        r2 = out["r2star_map"]
        t2 = out["t2star_map"]
        nonzero = (r2 > 0) & (t2 > 0)
        product = r2[nonzero] * t2[nonzero]
        np.testing.assert_allclose(product, 1000.0, rtol=0.01)


# ============================================================================
# TestComputeECV
# ============================================================================

class TestComputeECV:

    def _analytic_ecv(
        self,
        t1_pre_myo: float,
        t1_post_myo: float,
        t1_pre_blood: float,
        t1_post_blood: float,
        hct: float,
    ) -> float:
        """Compute ECV analytically (scalars, T1 in ms)."""
        dr1_myo   = 1.0 / (t1_post_myo   / 1000.0) - 1.0 / (t1_pre_myo   / 1000.0)
        dr1_blood = 1.0 / (t1_post_blood  / 1000.0) - 1.0 / (t1_pre_blood  / 1000.0)
        return (1.0 - hct) * dr1_myo / dr1_blood

    def test_known_ecv_calculation(self):
        """ECV matches analytic result for known T1 values."""
        from mri_suite.mapping.body.cardiac_mapping import compute_ecv
        pre_myo, post_myo = 1000.0, 750.0
        pre_blood, post_blood = 1600.0, 900.0
        hct = 0.45
        expected = self._analytic_ecv(pre_myo, post_myo,
                                      pre_blood, post_blood, hct)

        shape = (4, 4, 1)
        out = compute_ecv(
            np.full(shape, pre_myo),
            np.full(shape, post_myo),
            np.full(shape, pre_blood),
            np.full(shape, post_blood),
            hematocrit=hct,
        )
        ecv = out["ecv_map"]
        np.testing.assert_allclose(
            ecv, np.clip(expected, 0.0, 0.8), rtol=0.01,
            err_msg=f"Expected ECV≈{expected:.4f}"
        )

    def test_zero_hematocrit(self):
        """Hct=0 gives ECV = ΔR1_myo / ΔR1_blood (ratio = 1 × ratio)."""
        from mri_suite.mapping.body.cardiac_mapping import compute_ecv
        shape = (2, 2, 1)
        out = compute_ecv(
            np.full(shape, 1000.0),
            np.full(shape, 700.0),
            np.full(shape, 1500.0),
            np.full(shape, 800.0),
            hematocrit=0.0,
        )
        # With hct=0: ECV = 1.0 * ΔR1_myo / ΔR1_blood
        dr1_myo   = 1.0 / 0.700 - 1.0 / 1.000
        dr1_blood = 1.0 / 0.800 - 1.0 / 1.500
        expected = float(np.clip(dr1_myo / dr1_blood, 0.0, 0.8))
        np.testing.assert_allclose(out["ecv_map"], expected, rtol=0.01)

    def test_ecv_clipped_to_0_08(self):
        """ECV is always in [0, 0.8] regardless of extreme inputs."""
        from mri_suite.mapping.body.cardiac_mapping import compute_ecv
        shape = (3, 3, 1)
        # Extreme: very short post T1 → very high ΔR1_myo
        out = compute_ecv(
            np.full(shape, 1200.0),
            np.full(shape, 50.0),
            np.full(shape, 1800.0),
            np.full(shape, 200.0),
            hematocrit=0.45,
        )
        assert out["ecv_map"].max() <= 0.8
        assert out["ecv_map"].min() >= 0.0

    def test_output_keys_present(self):
        """compute_ecv returns all required keys."""
        from mri_suite.mapping.body.cardiac_mapping import compute_ecv
        shape = (2, 2, 1)
        out = compute_ecv(
            np.full(shape, 1000.0), np.full(shape, 750.0),
            np.full(shape, 1600.0), np.full(shape, 900.0),
        )
        for key in ["ecv_map", "delta_r1_myo", "delta_r1_blood"]:
            assert key in out, f"Missing key: {key}"

    def test_delta_r1_signs(self):
        """ΔR1 values are positive when post-contrast T1 < pre-contrast T1."""
        from mri_suite.mapping.body.cardiac_mapping import compute_ecv
        shape = (2, 2, 1)
        out = compute_ecv(
            np.full(shape, 1000.0), np.full(shape, 700.0),
            np.full(shape, 1600.0), np.full(shape, 900.0),
        )
        assert np.all(out["delta_r1_myo"]   > 0), "ΔR1_myo should be positive"
        assert np.all(out["delta_r1_blood"]  > 0), "ΔR1_blood should be positive"


# ============================================================================
# TestSegmentMyocardium
# ============================================================================

class TestSegmentMyocardium:

    def _uniform_t1_and_masks(
        self,
        t1_val: float = 1000.0,
        shape: tuple = (10, 10, 1),
    ) -> tuple[np.ndarray, dict]:
        """Uniform T1 map with 16 non-overlapping segment masks."""
        t1_map = np.full(shape, t1_val, dtype=np.float32)
        # Divide the 10x10 grid into 16 segments (4 rows × 4 cols = 16)
        mask_dict: dict[int, np.ndarray] = {}
        seg = 0
        for r in range(4):
            for c in range(4):
                if seg >= 16:
                    break
                m = np.zeros(shape, dtype=bool)
                r_lo, r_hi = r * 2, min(r * 2 + 2, shape[0])
                c_lo, c_hi = c * 2, min(c * 2 + 2, shape[1])
                m[r_lo:r_hi, c_lo:c_hi, :] = True
                mask_dict[seg + 1] = m
                seg += 1
        return t1_map, mask_dict

    def test_uniform_t1_all_segments_equal(self):
        """All segments return the same mean T1 for a uniform map."""
        from mri_suite.mapping.body.cardiac_mapping import segment_myocardium
        t1_map, mask_dict = self._uniform_t1_and_masks(t1_val=1050.0)
        result = segment_myocardium(t1_map, mask_dict)
        for seg_idx, val in result.items():
            assert abs(val - 1050.0) < 1e-3, (
                f"Segment {seg_idx}: {val:.2f} ≠ 1050.0"
            )

    def test_empty_segment_returns_nan(self):
        """An all-False segment mask returns NaN."""
        from mri_suite.mapping.body.cardiac_mapping import segment_myocardium
        t1_map = np.ones((4, 4, 1), dtype=np.float32) * 1000.0
        empty_mask = {1: np.zeros((4, 4, 1), dtype=bool)}
        result = segment_myocardium(t1_map, empty_mask)
        assert np.isnan(result[1]), "Empty segment should return NaN"

    def test_output_has_all_segment_keys(self):
        """Result dict has exactly the same keys as segment_mask_dict."""
        from mri_suite.mapping.body.cardiac_mapping import segment_myocardium
        t1_map, mask_dict = self._uniform_t1_and_masks()
        result = segment_myocardium(t1_map, mask_dict)
        assert set(result.keys()) == set(mask_dict.keys())

    def test_segment_mean_reflects_heterogeneous_t1(self):
        """Segments with different T1 values return correct per-segment means."""
        from mri_suite.mapping.body.cardiac_mapping import segment_myocardium
        shape = (4, 4, 1)
        t1_map = np.zeros(shape, dtype=np.float32)
        # Left half = 800 ms, right half = 1200 ms
        t1_map[:, :2, :] = 800.0
        t1_map[:, 2:, :] = 1200.0
        mask_left  = np.zeros(shape, bool); mask_left[:, :2, :]  = True
        mask_right = np.zeros(shape, bool); mask_right[:, 2:, :] = True
        result = segment_myocardium(t1_map, {1: mask_left, 2: mask_right})
        assert abs(result[1] - 800.0)  < 1e-3
        assert abs(result[2] - 1200.0) < 1e-3


# ============================================================================
# TestAHABullseye
# ============================================================================

class TestAHABullseye:

    def _make_16_vals(self, value: float = 1000.0) -> dict[int, float]:
        """Uniform 16-segment dict."""
        return {i: value for i in range(1, 17)}

    def test_runs_without_error_16_segments(self):
        """aha_bullseye completes without raising for a full 16-segment dict."""
        from mri_suite.mapping.body.cardiac_mapping import aha_bullseye
        seg_vals = self._make_16_vals(1000.0)
        fig, ax = aha_bullseye(seg_vals, title="Test T1 (ms)")
        assert fig is not None
        assert ax is not None
        plt.close(fig)

    def test_returns_fig_ax_tuple(self):
        """aha_bullseye returns a (fig, ax) tuple."""
        import matplotlib.figure

        from mri_suite.mapping.body.cardiac_mapping import aha_bullseye
        seg_vals = {i: float(900 + i * 10) for i in range(1, 17)}
        result = aha_bullseye(seg_vals)
        assert isinstance(result, tuple) and len(result) == 2
        fig, ax = result
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)

    def test_accepts_existing_axes(self):
        """aha_bullseye draws on a provided polar axis without error."""
        from mri_suite.mapping.body.cardiac_mapping import aha_bullseye
        fig_pre, ax_pre = plt.subplots(subplot_kw={"projection": "polar"})
        seg_vals = self._make_16_vals(1100.0)
        fig_out, ax_out = aha_bullseye(seg_vals, ax=ax_pre)
        assert ax_out is ax_pre
        plt.close(fig_pre)

    def test_partial_segments_handled_gracefully(self):
        """Missing segments (fewer than 16) don't crash the function."""
        from mri_suite.mapping.body.cardiac_mapping import aha_bullseye
        seg_vals = {i: float(1000 + i) for i in range(1, 10)}  # only 9 segs
        fig, ax = aha_bullseye(seg_vals)
        assert fig is not None
        plt.close(fig)


# ============================================================================
# TestCardiacResult
# ============================================================================

class TestCardiacResult:

    def _make_maps(self, shape=(4, 4, 1)):
        """Return three zero maps for instantiating CardiacResult."""
        return (
            np.zeros(shape, np.float32),
            np.zeros(shape, np.float32),
            np.zeros(shape, np.float32),
        )

    def test_dataclass_instantiation(self):
        """CardiacResult can be instantiated with the four required fields."""
        from mri_suite.mapping.body.cardiac_mapping import CardiacResult
        t1, t2s, ecv = self._make_maps()
        result = CardiacResult(t1_map=t1, t2star_map=t2s, ecv_map=ecv,
                               method="MOLLI")
        assert result.t1_map    is t1
        assert result.t2star_map is t2s
        assert result.ecv_map   is ecv

    def test_method_field_molli(self):
        """method field stores 'MOLLI' correctly."""
        from mri_suite.mapping.body.cardiac_mapping import CardiacResult
        t1, t2s, ecv = self._make_maps()
        r = CardiacResult(t1_map=t1, t2star_map=t2s, ecv_map=ecv,
                          method="MOLLI")
        assert r.method == "MOLLI"

    def test_method_field_shmollie(self):
        """method field stores 'ShMOLLI' correctly."""
        from mri_suite.mapping.body.cardiac_mapping import CardiacResult
        t1, t2s, ecv = self._make_maps()
        r = CardiacResult(t1_map=t1, t2star_map=t2s, ecv_map=ecv,
                          method="ShMOLLI")
        assert r.method == "ShMOLLI"

    def test_maps_are_numpy_arrays(self):
        """All map fields are numpy arrays."""
        from mri_suite.mapping.body.cardiac_mapping import CardiacResult
        t1, t2s, ecv = self._make_maps()
        r = CardiacResult(t1_map=t1, t2star_map=t2s, ecv_map=ecv,
                          method="MOLLI")
        for attr in ("t1_map", "t2star_map", "ecv_map"):
            assert isinstance(getattr(r, attr), np.ndarray), (
                f"{attr} should be ndarray"
            )
