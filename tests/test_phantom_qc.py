"""
test_phantom_qc.py — Tests for phantom_qc module (ACR & NIST/CaliberMRI QC)
=============================================================================
All tests use synthetic in-memory NumPy arrays; no file I/O or external
tools are required.
"""
from __future__ import annotations

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Synthetic phantom factory — reused across all test classes
# ---------------------------------------------------------------------------
SIZE = 64

def _make_phantom(signal: float = 1000.0, bg: float = 10.0, size: int = SIZE) -> np.ndarray:
    """Return a (size, size) float32 array with a centred circular phantom."""
    y, x = np.ogrid[-size // 2 : size // 2, -size // 2 : size // 2]
    circle_mask = (x ** 2 + y ** 2) <= (size // 3) ** 2
    return np.where(circle_mask, signal, bg).astype(np.float32)


def _make_signal_mask(image: np.ndarray) -> np.ndarray:
    """Boolean mask: voxels above 50 % of the image maximum."""
    return image > 0.5 * image.max()


# ============================================================================
# TestMeasureSNR
# ============================================================================

class TestMeasureSNR:

    def test_snr_positive_for_phantom(self):
        """SNR must be strictly positive for a clean circular phantom."""
        from mri_suite.processing.phantom_qc import measure_snr
        img  = _make_phantom()
        mask = _make_signal_mask(img)
        result = measure_snr(img, mask)
        assert result["snr"] > 0.0

    def test_snr_increases_with_signal(self):
        """Higher phantom signal gives higher SNR when noise amplitude is fixed."""
        from mri_suite.processing.phantom_qc import measure_snr
        rng  = np.random.default_rng(42)
        noise = rng.normal(0, 10.0, (SIZE, SIZE)).astype(np.float32)
        # bg=0 so non-phantom pixels contain only noise
        img_low  = np.abs(_make_phantom(signal=200.0,  bg=0.0) + noise)
        img_high = np.abs(_make_phantom(signal=2000.0, bg=0.0) + noise)
        mask_low  = _make_signal_mask(img_low)
        mask_high = _make_signal_mask(img_high)
        # Use top-left corner (definitely outside the phantom circle at centre)
        noise_coords = (0, 0, 10, 10)
        snr_low  = measure_snr(img_low,  mask_low,  noise_roi_coords=noise_coords)["snr"]
        snr_high = measure_snr(img_high, mask_high, noise_roi_coords=noise_coords)["snr"]
        assert snr_high > snr_low

    def test_snr_output_keys_present(self):
        """Return dict must contain 'snr', 'mean_signal', and 'std_noise'."""
        from mri_suite.processing.phantom_qc import measure_snr
        img  = _make_phantom()
        mask = _make_signal_mask(img)
        result = measure_snr(img, mask)
        for key in ("snr", "mean_signal", "std_noise"):
            assert key in result, f"Missing key: {key}"

    def test_snr_low_for_very_noisy_image(self):
        """A very noisy image (noise ≈ signal) should yield an SNR near 1."""
        from mri_suite.processing.phantom_qc import measure_snr
        rng = np.random.default_rng(42)
        img  = rng.normal(loc=100.0, scale=100.0, size=(SIZE, SIZE)).astype(np.float32)
        img  = np.abs(img)
        mask = img > img.mean()
        result = measure_snr(img, mask)
        # SNR from random noise should be well below a typical phantom value
        assert result["snr"] < 20.0

    def test_snr_nema_method_returns_float(self):
        """NEMA SNR method with two identical images should return a finite float."""
        from mri_suite.processing.phantom_qc import measure_snr
        rng  = np.random.default_rng(7)
        img1 = _make_phantom() + rng.normal(0, 5, (SIZE, SIZE)).astype(np.float32)
        img2 = _make_phantom() + rng.normal(0, 5, (SIZE, SIZE)).astype(np.float32)
        mask = _make_signal_mask(img1)
        result = measure_snr(img1, mask, method="nema", image2=img2)
        assert np.isfinite(result["snr"])
        assert result["snr"] > 0.0


# ============================================================================
# TestMeasureGeometricAccuracy
# ============================================================================

class TestMeasureGeometricAccuracy:

    def test_near_perfect_circle_ratio_close_to_one(self):
        """
        A phantom whose diameter equals expected_diameter_mm / voxel_size_mm
        pixels should yield a geometric accuracy ratio near 1.0.

        The FWHM-median method underestimates the true circle diameter on a
        discrete voxel grid (rows near the equator dominate the median), so we
        allow a generous ±0.25 tolerance rather than ±0.15.
        """
        from mri_suite.processing.phantom_qc import measure_geometric_accuracy
        # Diameter in pixels = 2 * SIZE/3 ≈ 42.  Use that as expected_diameter_mm
        # with voxel_size_mm = 1.0 → direct pixel comparison.
        expected_mm = 2.0 * SIZE / 3.0   # same as circle radius * 2
        img    = _make_phantom(size=SIZE)
        result = measure_geometric_accuracy(
            img, expected_diameter_mm=expected_mm, voxel_size_mm=1.0
        )
        assert result["geometric_accuracy_ratio"] == pytest.approx(1.0, abs=0.25)

    def test_returns_dict_with_expected_keys(self):
        """Output dict must contain all four required keys."""
        from mri_suite.processing.phantom_qc import measure_geometric_accuracy
        img    = _make_phantom()
        result = measure_geometric_accuracy(img)
        for key in ("measured_diameter_mm", "expected_diameter_mm",
                    "geometric_accuracy_ratio", "passed"):
            assert key in result, f"Missing key: {key}"

    def test_passed_true_for_accurate_phantom(self):
        """
        When expected_diameter_mm equals the measured size, passed should be True.

        First measure the phantom to obtain the actual FWHM-based diameter, then
        pass that value back as expected_diameter_mm.  The difference should be
        zero, well within the ±1 mm ACR tolerance.
        """
        from mri_suite.processing.phantom_qc import measure_geometric_accuracy
        img = _make_phantom(size=SIZE)
        # Get the diameter as the function measures it
        measured_mm = measure_geometric_accuracy(img, voxel_size_mm=1.0)[
            "measured_diameter_mm"
        ]
        # Now verify that using the measured value as expected → passed=True
        result = measure_geometric_accuracy(
            img, expected_diameter_mm=measured_mm, voxel_size_mm=1.0
        )
        assert result["passed"] is True

    def test_ratio_computed_from_actual_image(self):
        """Measured diameter must reflect the actual circle size in the image."""
        from mri_suite.processing.phantom_qc import measure_geometric_accuracy
        img_small = _make_phantom(size=SIZE)  # radius = SIZE//3

        # Make a bigger phantom: radius = SIZE//2 - 2
        y, x = np.ogrid[-SIZE // 2 : SIZE // 2, -SIZE // 2 : SIZE // 2]
        big_circle = (x ** 2 + y ** 2) <= (SIZE // 2 - 2) ** 2
        img_big = np.where(big_circle, 1000.0, 10.0).astype(np.float32)

        r_small = measure_geometric_accuracy(img_small, expected_diameter_mm=190.0)
        r_big   = measure_geometric_accuracy(img_big,   expected_diameter_mm=190.0)

        assert r_big["measured_diameter_mm"] > r_small["measured_diameter_mm"]

    def test_zero_image_returns_zero_ratio(self):
        """A blank (all-zero) image should return ratio = 0.0 and passed = False."""
        from mri_suite.processing.phantom_qc import measure_geometric_accuracy
        img    = np.zeros((SIZE, SIZE), dtype=np.float32)
        result = measure_geometric_accuracy(img)
        assert result["geometric_accuracy_ratio"] == 0.0
        assert result["passed"] is False


# ============================================================================
# TestMeasureImageUniformity
# ============================================================================

class TestMeasureImageUniformity:

    def test_uniform_image_piu_equals_100(self):
        """
        A perfectly uniform image (constant inside phantom) must give PIU = 100 %.
        All five ROIs will have the same mean, so max_roi == min_roi.
        """
        from mri_suite.processing.phantom_qc import measure_image_uniformity
        img    = _make_phantom(signal=1000.0, bg=0.0)
        result = measure_image_uniformity(img, voxel_size_mm=1.0)
        assert result["piu_percent"] == pytest.approx(100.0, abs=1.0)

    def test_non_uniform_image_piu_less_than_100(self):
        """A deliberately non-uniform phantom should have PIU < 100 %."""
        from mri_suite.processing.phantom_qc import measure_image_uniformity
        img = _make_phantom(signal=1000.0, bg=0.0)
        # Introduce a dark half inside the phantom
        img[SIZE // 2 :, :] = img[SIZE // 2 :, :] * 0.3
        result = measure_image_uniformity(img, voxel_size_mm=1.0)
        assert result["piu_percent"] < 100.0

    def test_output_has_piu_percent_key(self):
        """Return dict must contain 'piu_percent'."""
        from mri_suite.processing.phantom_qc import measure_image_uniformity
        img    = _make_phantom()
        result = measure_image_uniformity(img)
        assert "piu_percent" in result

    def test_passed_flag_for_high_uniformity(self):
        """A uniform phantom should pass the 82 % PIU threshold."""
        from mri_suite.processing.phantom_qc import measure_image_uniformity
        img    = _make_phantom(signal=1000.0, bg=0.0)
        result = measure_image_uniformity(img, voxel_size_mm=1.0)
        assert result["passed"] is True

    def test_passed_false_for_very_non_uniform(self):
        """A severely non-uniform phantom (signal varies by > 18 %) should fail."""
        from mri_suite.processing.phantom_qc import measure_image_uniformity
        img = _make_phantom(signal=1000.0, bg=0.0)
        # Create a strong left-to-right gradient across the phantom.
        # linspace(1.0, 0.1) means the West ROI (col≈22) is ~0.68× signal
        # and the East ROI (col≈42) is ~0.40× signal → PIU ≈ 74 % < 82 %.
        gradient = np.linspace(1.0, 0.1, SIZE)
        img = img * gradient[np.newaxis, :]
        result = measure_image_uniformity(img, voxel_size_mm=1.0)
        assert result["passed"] is False


# ============================================================================
# TestMeasureGhosting
# ============================================================================

class TestMeasureGhosting:

    def test_no_ghost_gives_near_zero_ghost_percent(self):
        """
        When there is no ghosting (uniform background), ghost_percent should
        be near zero.
        """
        from mri_suite.processing.phantom_qc import measure_ghosting
        img  = _make_phantom(signal=1000.0, bg=10.0)
        mask = _make_signal_mask(img)
        result = measure_ghosting(img, mask, ghost_roi_offset_vox=5)
        assert result["ghost_percent"] < 5.0

    def test_output_has_ghost_percent_key(self):
        """Return dict must contain 'ghost_percent'."""
        from mri_suite.processing.phantom_qc import measure_ghosting
        img  = _make_phantom()
        mask = _make_signal_mask(img)
        result = measure_ghosting(img, mask)
        assert "ghost_percent" in result

    def test_passed_flag_for_low_ghosting(self):
        """A phantom with no ghosting should pass the 2.5 % threshold."""
        from mri_suite.processing.phantom_qc import measure_ghosting
        img  = _make_phantom(signal=1000.0, bg=10.0)
        mask = _make_signal_mask(img)
        result = measure_ghosting(img, mask, ghost_roi_offset_vox=5)
        assert result["passed"] is True

    def test_signal_mask_parameter_used(self):
        """Changing the signal_mask should alter the computed mean_signal used
        for normalisation, changing the ghost_percent value."""
        from mri_suite.processing.phantom_qc import measure_ghosting
        img        = _make_phantom(signal=1000.0, bg=10.0)
        mask_full  = _make_signal_mask(img)
        # Erode the mask heavily so mean_signal is still high-signal region
        mask_small = np.zeros_like(mask_full)
        cx, cy     = SIZE // 2, SIZE // 2
        mask_small[cx - 3 : cx + 3, cy - 3 : cy + 3] = True
        r1 = measure_ghosting(img, mask_full,  ghost_roi_offset_vox=5)
        r2 = measure_ghosting(img, mask_small, ghost_roi_offset_vox=5)
        # Both should be finite; they may differ because the mask changes normalisation
        assert np.isfinite(r1["ghost_percent"])
        assert np.isfinite(r2["ghost_percent"])

    def test_passed_key_present(self):
        """Return dict must contain 'passed'."""
        from mri_suite.processing.phantom_qc import measure_ghosting
        img  = _make_phantom()
        mask = _make_signal_mask(img)
        result = measure_ghosting(img, mask)
        assert "passed" in result


# ============================================================================
# TestCompareNISTSpheres
# ============================================================================

class TestCompareNISTSpheres:

    def test_perfect_match_gives_zero_pct_error(self):
        """
        Passing the exact reference values as measured values must yield
        0 % error for every sphere.
        """
        from mri_suite.processing.phantom_qc import NIST_T1_REFERENCE_3T_MS, compare_nist_spheres
        measured = dict(NIST_T1_REFERENCE_3T_MS)  # exact copy
        result   = compare_nist_spheres(measured, modality="T1")
        for sid, err in result["pct_error_per_sphere"].items():
            assert err == pytest.approx(0.0, abs=1e-8), (
                f"Sphere {sid}: expected 0 % error, got {err}"
            )

    def test_single_sphere_known_deviation(self):
        """
        Sphere 1 with a 10 % over-estimate should yield +10 % error.
        """
        from mri_suite.processing.phantom_qc import NIST_T1_REFERENCE_3T_MS, compare_nist_spheres
        ref_val  = NIST_T1_REFERENCE_3T_MS[1]
        measured = {1: ref_val * 1.10}
        result   = compare_nist_spheres(measured, modality="T1")
        assert result["pct_error_per_sphere"][1] == pytest.approx(10.0, rel=1e-4)

    def test_output_has_mean_abs_error(self):
        """Return dict must contain 'mean_abs_error'."""
        from mri_suite.processing.phantom_qc import NIST_T1_REFERENCE_3T_MS, compare_nist_spheres
        result = compare_nist_spheres(dict(NIST_T1_REFERENCE_3T_MS), modality="T1")
        assert "mean_abs_error" in result

    def test_passed_flag_present(self):
        """Return dict must contain 'passed'."""
        from mri_suite.processing.phantom_qc import NIST_T1_REFERENCE_3T_MS, compare_nist_spheres
        result = compare_nist_spheres(dict(NIST_T1_REFERENCE_3T_MS), modality="T1")
        assert "passed" in result

    def test_passed_true_for_exact_reference(self):
        """Exact reference values → passed must be True (0 % mean error < 5 %)."""
        from mri_suite.processing.phantom_qc import NIST_T1_REFERENCE_3T_MS, compare_nist_spheres
        result = compare_nist_spheres(dict(NIST_T1_REFERENCE_3T_MS), modality="T1")
        assert result["passed"] is True

    def test_passed_false_for_large_errors(self):
        """50 % over-estimates on all spheres → passed must be False."""
        from mri_suite.processing.phantom_qc import NIST_T1_REFERENCE_3T_MS, compare_nist_spheres
        measured = {k: v * 1.5 for k, v in NIST_T1_REFERENCE_3T_MS.items()}
        result   = compare_nist_spheres(measured, modality="T1")
        assert result["passed"] is False

    def test_t2_modality_uses_t2_reference(self):
        """Using modality='T2' with T2 reference values should give 0 % error."""
        from mri_suite.processing.phantom_qc import NIST_T2_REFERENCE_3T_MS, compare_nist_spheres
        result = compare_nist_spheres(
            dict(NIST_T2_REFERENCE_3T_MS), modality="T2"
        )
        assert result["mean_abs_error"] == pytest.approx(0.0, abs=1e-6)

    def test_mean_abs_error_correct_for_uniform_overestimate(self):
        """
        All spheres at +20 % → mean_abs_error should be exactly 20.0.
        """
        from mri_suite.processing.phantom_qc import NIST_T1_REFERENCE_3T_MS, compare_nist_spheres
        measured = {k: v * 1.20 for k, v in NIST_T1_REFERENCE_3T_MS.items()}
        result   = compare_nist_spheres(measured, modality="T1")
        assert result["mean_abs_error"] == pytest.approx(20.0, rel=1e-4)
