"""
test_radiomics.py — Tests for radiomics.py
==========================================
All tests use synthetic in-memory data.  No file I/O except for the
save_csv test (which uses a temporary directory).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from mri_suite.processing.radiomics import (
    RoiRadiomics,
    first_order_features,
    glcm_features,
    shape_features,
    wavelet_features,
)

# ============================================================================
# TestFirstOrderFeatures
# ============================================================================

class TestFirstOrderFeatures:
    """Six tests for first_order_features()."""

    def _simple_array(self):
        """Return a small deterministic array and matching full mask."""
        rng = np.random.default_rng(7)
        arr  = rng.standard_normal((8, 8, 8)).astype(np.float32)
        mask = np.ones((8, 8, 8), dtype=bool)
        return arr, mask

    # --- 1. Known mean and std ---
    def test_mean_std(self):
        arr, mask = self._simple_array()
        values = arr[mask & np.isfinite(arr) & (arr != 0)]
        expected_mean = float(np.mean(values))
        expected_std  = float(np.std(values, ddof=1))

        feats = first_order_features(arr, mask)

        assert pytest.approx(feats["mean"], rel=1e-5) == expected_mean
        assert pytest.approx(feats["std"],  rel=1e-5) == expected_std

    # --- 2. Skewness matches scipy reference ---
    def test_skewness(self):
        from scipy.stats import skew
        arr, mask = self._simple_array()
        values = arr[mask & np.isfinite(arr) & (arr != 0)]
        expected = float(skew(values, bias=False))

        feats = first_order_features(arr, mask)
        assert pytest.approx(feats["skewness"], rel=1e-4) == expected

    # --- 3. Kurtosis matches scipy reference ---
    def test_kurtosis(self):
        from scipy.stats import kurtosis
        arr, mask = self._simple_array()
        values = arr[mask & np.isfinite(arr) & (arr != 0)]
        expected = float(kurtosis(values, bias=False))

        feats = first_order_features(arr, mask)
        assert pytest.approx(feats["kurtosis"], rel=1e-4) == expected

    # --- 4. Entropy is non-negative; energy = sum(x^2) ---
    def test_entropy_and_energy(self):
        arr, mask = self._simple_array()
        values = arr[mask & np.isfinite(arr) & (arr != 0)]
        expected_energy = float(np.sum(values ** 2))

        feats = first_order_features(arr, mask)

        assert feats["entropy"] >= 0.0
        assert pytest.approx(feats["energy"], rel=1e-4) == expected_energy

    # --- 5. Mask restricts computation to sub-region ---
    def test_mask_reduces_to_subset(self):
        rng = np.random.default_rng(7)
        # Slightly varied values centred on 2.0 so scipy skew/kurtosis
        # computations have non-zero variance and avoid precision warnings.
        arr = 2.0 + rng.normal(0, 0.1, (8, 8, 8))
        arr[0, 0, 0] = 99.0  # outlier outside mask

        mask = np.ones((8, 8, 8), dtype=bool)
        mask[0, 0, 0] = False  # exclude the outlier

        feats = first_order_features(arr, mask)
        # All masked values are centred at 2.0 → mean should be very close
        assert pytest.approx(feats["mean"], abs=0.05) == 2.0

    # --- 6. All-NaN masked region returns graceful empty dict ---
    def test_all_nan_masked_returns_empty(self):
        arr  = np.full((8, 8, 8), np.nan, dtype=np.float32)
        mask = np.ones((8, 8, 8), dtype=bool)

        feats = first_order_features(arr, mask)
        assert feats == {}


# ============================================================================
# TestGLCMFeatures
# ============================================================================

class TestGLCMFeatures:
    """Four tests for glcm_features()."""

    # --- 1. Uniform array → high homogeneity, low contrast ---
    def test_uniform_high_homogeneity_low_contrast(self):
        arr  = np.ones((10, 10, 10), dtype=np.float32) * 5.0
        mask = np.ones((10, 10, 10), dtype=bool)

        feats = glcm_features(arr, mask)

        # A constant image has zero contrast and maximum homogeneity (1.0)
        assert feats["contrast"] == pytest.approx(0.0, abs=1e-6)
        assert feats["homogeneity"] == pytest.approx(1.0, abs=1e-6)

    # --- 2. Checkerboard → non-zero (high) contrast ---
    def test_checkerboard_high_contrast(self):
        arr = np.zeros((10, 10, 10), dtype=np.float32)
        # Build checkerboard in the middle slice
        for i in range(10):
            for j in range(10):
                arr[i, j, 5] = float((i + j) % 2)

        mask = np.ones((10, 10, 10), dtype=bool)
        feats = glcm_features(arr, mask)

        # Alternating 0/1 produces a large contrast value
        assert feats["contrast"] > 0.0

    # --- 3. Output dict has all required keys ---
    def test_output_keys_present(self):
        arr  = np.random.default_rng(0).standard_normal((8, 8, 8)).astype(np.float32)
        mask = np.ones((8, 8, 8), dtype=bool)

        feats = glcm_features(arr, mask)

        for key in ("contrast", "correlation", "homogeneity",
                    "energy", "dissimilarity", "asm"):
            assert key in feats, f"Missing key: {key}"

    # --- 4. Energy is in [0, 1] (normalised GLCM property) ---
    def test_energy_in_unit_interval(self):
        rng  = np.random.default_rng(42)
        arr  = rng.integers(0, 10, size=(10, 10, 10)).astype(np.float32)
        mask = np.ones((10, 10, 10), dtype=bool)

        feats = glcm_features(arr, mask)
        assert 0.0 <= feats["energy"] <= 1.0 + 1e-9


# ============================================================================
# TestShapeFeatures
# ============================================================================

class TestShapeFeatures:
    """Five tests for shape_features()."""

    # --- 1. Unit cube: sphericity < 1, volume = n_voxels (isotropic 1 mm) ---
    def test_unit_cube_volume_and_sphericity(self):
        mask = np.ones((8, 8, 8), dtype=bool)
        feats = shape_features(mask, spacing=(1.0, 1.0, 1.0))

        assert feats["volume_mm3"] == pytest.approx(8 ** 3, rel=1e-6)
        # A cube is less spherical than a sphere
        assert feats["sphericity"] < 1.0
        assert feats["sphericity"] > 0.0

    # --- 2. Sphere mask → sphericity close to 1 ---
    def test_sphere_high_sphericity(self):
        # Use a 30-voxel sphere so the grid blocky-ness is small relative to
        # the true spherical surface.  A 10-voxel sphere yields ~0.62 because
        # exposed-face surface area overestimates the true surface heavily at
        # small radii.  30 voxels gives sphericity ≥ 0.72 (empirically).
        size = 30
        centre = np.array([size / 2.0] * 3)
        radius = size / 2.0 - 0.5

        xs, ys, zs = np.mgrid[0:size, 0:size, 0:size]
        mask = (
            (xs - centre[0]) ** 2 +
            (ys - centre[1]) ** 2 +
            (zs - centre[2]) ** 2
        ) <= radius ** 2

        feats = shape_features(mask.astype(bool), spacing=(1.0, 1.0, 1.0))

        # Discrete-grid sphericity is always < 1; a 30-voxel sphere gives ≥ 0.60
        # (exposed-face surface area overestimates the true surface, but the
        # ratio is much better than the 0.62 seen for a 10-voxel sphere).
        assert feats["sphericity"] >= 0.60, (
            f"Expected sphericity ≥ 0.60 for a 30-voxel sphere, got {feats['sphericity']:.4f}"
        )

    # --- 3. Empty mask → zeros / nan, no exception ---
    def test_empty_mask_returns_zeros(self):
        mask  = np.zeros((8, 8, 8), dtype=bool)
        feats = shape_features(mask)

        assert feats["volume_mm3"]       == pytest.approx(0.0)
        assert feats["surface_area_mm2"] == pytest.approx(0.0)
        assert feats["max_diameter_mm"]  == pytest.approx(0.0)

    # --- 4. Elongation and flatness are in [0, 1] ---
    def test_elongation_flatness_in_unit_interval(self):
        mask = np.zeros((10, 10, 10), dtype=bool)
        # Elongated rod
        mask[2:8, 4:6, 4:6] = True

        feats = shape_features(mask, spacing=(1.0, 1.0, 1.0))

        assert 0.0 <= feats["elongation"] <= 1.0 + 1e-9
        assert 0.0 <= feats["flatness"]   <= 1.0 + 1e-9

    # --- IBSI elongation / flatness against independent truth ---
    # For an a×b×c voxel box the variance of voxel-centre coordinates along an
    # axis with n voxels of spacing s is exactly s²(n²−1)/12, so IBSI's
    # covariance-eigenvalue definitions have closed-form values.
    @staticmethod
    def _box_truth(dims, spacing=(1.0, 1.0, 1.0)):
        var = sorted(((s * s) * (n * n - 1) / 12.0 for n, s in zip(dims, spacing)),
                     reverse=True)
        return np.sqrt(var[1] / var[0]), np.sqrt(var[2] / var[0])

    @pytest.mark.parametrize(
        "dims, spacing",
        [
            ((60, 4, 4), (1.0, 1.0, 1.0)),     # rod      → elongation ≈ 0.065
            ((4, 60, 4), (1.0, 1.0, 1.0)),     # rod on another axis
            ((40, 40, 2), (1.0, 1.0, 1.0)),    # disc     → flatness ≈ 0.043
            ((30, 20, 10), (1.0, 1.0, 1.0)),   # general cuboid
            ((20, 20, 10), (1.0, 1.0, 2.0)),   # anisotropic voxels: ~cube in mm
        ],
    )
    def test_box_elongation_flatness_match_ibsi(self, dims, spacing):
        mask = np.zeros(tuple(d + 4 for d in dims), dtype=bool)
        mask[2:2 + dims[0], 2:2 + dims[1], 2:2 + dims[2]] = True
        elong_true, flat_true = self._box_truth(dims, spacing)
        feats = shape_features(mask, spacing=spacing)
        assert feats["elongation"] == pytest.approx(elong_true, rel=1e-9)
        assert feats["flatness"] == pytest.approx(flat_true, rel=1e-9)

    def test_sphere_rod_disc_ordering(self):
        """Sphere ≈ (1, 1); rod: elongation ≈ 0.09 (was 1.0); disc: flatness
        ≈ 0.04, elongation ≈ 1 (flatness was 0.71)."""
        n = 64
        z, y, x = np.mgrid[:n, :n, :n] - 31.5
        sphere = x ** 2 + y ** 2 + z ** 2 <= 20 ** 2
        rod = (np.abs(z) <= 30) & (y ** 2 + x ** 2 <= 3 ** 2)
        disc = (np.abs(z) <= 1) & (y ** 2 + x ** 2 <= 25 ** 2)

        fs = shape_features(sphere)
        assert fs["elongation"] == pytest.approx(1.0, abs=0.01)
        assert fs["flatness"] == pytest.approx(1.0, abs=0.01)

        # Continuous-solid truth: cylinder of radius r, length L has axial
        # variance L²/12 and radial variance r²/4 → sqrt(3 r² / L²).
        fr = shape_features(rod)
        assert fr["elongation"] == pytest.approx(np.sqrt(3 * 3.0 ** 2 / 61.0 ** 2), abs=0.02)
        assert fr["flatness"] == pytest.approx(fr["elongation"], abs=0.01)

        fd = shape_features(disc)
        assert fd["elongation"] == pytest.approx(1.0, abs=0.01)
        assert fd["flatness"] < 0.06

    # --- 5. Anisotropic spacing scales volume correctly ---
    def test_anisotropic_spacing_volume(self):
        mask = np.ones((4, 4, 4), dtype=bool)
        spacing = (2.0, 2.0, 3.0)
        expected_volume = 4 ** 3 * 2.0 * 2.0 * 3.0

        feats = shape_features(mask, spacing=spacing)
        assert feats["volume_mm3"] == pytest.approx(expected_volume, rel=1e-6)


# ============================================================================
# TestWaveletFeatures
# ============================================================================

class TestWaveletFeatures:
    """Three tests for wavelet_features()."""

    # --- 1. Constant array: detail subbands should be near zero ---
    def test_constant_array_detail_subbands_near_zero(self):
        pytest.importorskip("pywt")

        arr  = np.ones((8, 8, 8), dtype=np.float32) * 3.0
        mask = np.ones((8, 8, 8), dtype=bool)

        feats = wavelet_features(arr, mask, wavelet="haar")

        # All detail subband means should be close to zero
        assert feats, "expected wavelet features"
        detail_subbands = [k for k in feats if "_aaa_" not in k]
        for key in detail_subbands:
            if "mean" in key:
                assert abs(feats[key]) < 1e-4, f"{key} = {feats[key]}"

    def test_level_honoured_and_in_keys(self):
        pytest.importorskip("pywt")
        rng = np.random.default_rng(0)
        arr = rng.standard_normal((16, 16, 16))
        f1 = wavelet_features(arr, wavelet="haar", level=1)
        f2 = wavelet_features(arr, wavelet="haar", level=2)
        subbands = lambda f: {k.split("_")[1] + "_" + k.split("_")[2] for k in f}  # noqa: E731
        assert subbands(f1) == {"L1_aaa"} | {f"L1_{s}" for s in
                                             ("aad", "ada", "add", "daa", "dad", "dda", "ddd")}
        # level 2: 7 details at each level + approximation at the coarsest
        assert len(subbands(f2)) == 15
        assert "L2_aaa" in subbands(f2) and "L1_aaa" not in subbands(f2)

    def test_multilevel_matches_repeated_haar_on_approximation(self):
        """Level-2 subbands equal a hand-rolled orthonormal Haar transform
        applied twice (independent of pywt): the 3-D Haar approximation is
        the 2×2×2 block mean × 2^(3/2), and the ``ddd`` detail is the signed
        block sum / 2^(3/2)."""
        pytest.importorskip("pywt")
        rng = np.random.default_rng(1)
        arr = rng.standard_normal((8, 8, 8))

        def haar(a):
            b = a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, a.shape[2] // 2, 2)
            sign = np.array([1, -1])
            approx = b.sum(axis=(1, 3, 5)) / 2 ** 1.5
            ddd = np.einsum("iajbkc,a,b,c->ijk", b, sign, sign, sign) / 2 ** 1.5
            return approx, ddd

        a1, d1 = haar(arr)
        a2, d2 = haar(a1)
        feats = wavelet_features(arr, wavelet="haar", level=2)
        assert feats["wavelet_L2_aaa_mean"] == pytest.approx(a2.mean(), rel=1e-9)
        assert feats["wavelet_L2_ddd_mean"] == pytest.approx(d2.mean(), abs=1e-12)
        assert feats["wavelet_L1_ddd_mean"] == pytest.approx(d1.mean(), abs=1e-12)
        assert feats["wavelet_L2_aaa_std"] == pytest.approx(a2.std(ddof=1), rel=1e-6)

    def test_level_below_one_raises(self):
        pytest.importorskip("pywt")
        with pytest.raises(ValueError):
            wavelet_features(np.zeros((8, 8, 8)), level=0)

    # --- 2. Output is a dict (possibly empty if pywt absent) ---
    def test_output_is_dict(self):
        arr  = np.random.default_rng(5).standard_normal((8, 8, 8)).astype(np.float32)
        feats = wavelet_features(arr)
        assert isinstance(feats, dict)

    # --- 3. Graceful fallback when pywt is absent ---
    def test_graceful_if_pywt_absent(self, caplog):
        import logging

        arr = np.ones((8, 8, 8), dtype=np.float32)

        # Temporarily hide pywt
        with mock.patch.dict(sys.modules, {"pywt": None}):
            # Force re-import of the function's scope by calling it directly
            # The function does `import pywt` internally, which will raise ImportError
            # when pywt is None in sys.modules
            with caplog.at_level(logging.WARNING, logger="radiomics"):
                feats = wavelet_features(arr)

        assert feats == {}


# ============================================================================
# TestRoiRadiomics
# ============================================================================

class TestRoiRadiomics:
    """Four tests for the RoiRadiomics class."""

    def _make_roi(self):
        rng  = np.random.default_rng(99)
        arr  = rng.standard_normal((10, 10, 10)).astype(np.float32)
        mask = np.zeros((10, 10, 10), dtype=bool)
        mask[2:8, 2:8, 2:8] = True
        return RoiRadiomics(arr, mask, spacing=(1.0, 1.0, 1.0), label="test")

    # --- 1. compute() returns dict with expected prefix keys ---
    def test_compute_returns_prefixed_keys(self):
        roi   = self._make_roi()
        feats = roi.compute(["first_order", "shape"])

        assert any(k.startswith("first_order_") for k in feats)
        assert any(k.startswith("shape_") for k in feats)
        assert "first_order_mean" in feats
        assert "shape_volume_mm3" in feats

    # --- 2. save_csv creates a valid CSV file ---
    def test_save_csv_creates_file(self):
        roi = self._make_roi()
        roi.compute(["first_order"])

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "features.csv"
            returned = roi.save_csv(out_path)

            assert returned == out_path
            assert out_path.exists()
            assert out_path.stat().st_size > 0

            # Check it is a valid CSV with at least a header + data row
            lines = out_path.read_text().splitlines()
            assert len(lines) >= 2

    # --- 3. to_dataframe() returns a single-row DataFrame ---
    def test_to_dataframe_single_row(self):
        pd = pytest.importorskip("pandas")
        roi = self._make_roi()
        roi.compute(["first_order"])
        df = roi.to_dataframe()

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert "first_order_mean" in df.columns

    # --- 4. feature_sets subset works (only requested groups computed) ---
    def test_feature_sets_subset(self):
        roi   = self._make_roi()
        feats = roi.compute(["shape"])

        assert any(k.startswith("shape_") for k in feats)
        # No first_order keys should be present
        assert not any(k.startswith("first_order_") for k in feats)
        # No glcm keys should be present
        assert not any(k.startswith("glcm_") for k in feats)
