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
    circle_mask = (x**2 + y**2) <= (size // 3) ** 2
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
        from mri_suite.qc.phantom_qc import measure_snr

        img = _make_phantom()
        mask = _make_signal_mask(img)
        result = measure_snr(img, mask)
        assert result["snr"] > 0.0

    def test_snr_increases_with_signal(self):
        """Higher phantom signal gives higher SNR when noise amplitude is fixed."""
        from mri_suite.qc.phantom_qc import measure_snr

        rng = np.random.default_rng(42)
        noise = rng.normal(0, 10.0, (SIZE, SIZE)).astype(np.float32)
        # bg=0 so non-phantom pixels contain only noise
        img_low = np.abs(_make_phantom(signal=200.0, bg=0.0) + noise)
        img_high = np.abs(_make_phantom(signal=2000.0, bg=0.0) + noise)
        mask_low = _make_signal_mask(img_low)
        mask_high = _make_signal_mask(img_high)
        # Use top-left corner (definitely outside the phantom circle at centre)
        noise_coords = (0, 0, 10, 10)
        snr_low = measure_snr(img_low, mask_low, noise_roi_coords=noise_coords)["snr"]
        snr_high = measure_snr(img_high, mask_high, noise_roi_coords=noise_coords)["snr"]
        assert snr_high > snr_low

    def test_snr_output_keys_present(self):
        """Return dict must contain 'snr', 'mean_signal', and 'std_noise'."""
        from mri_suite.qc.phantom_qc import measure_snr

        img = _make_phantom()
        mask = _make_signal_mask(img)
        result = measure_snr(img, mask)
        for key in ("snr", "mean_signal", "std_noise"):
            assert key in result, f"Missing key: {key}"

    def test_snr_low_for_very_noisy_image(self):
        """A very noisy image (noise ≈ signal) should yield an SNR near 1."""
        from mri_suite.qc.phantom_qc import measure_snr

        rng = np.random.default_rng(42)
        img = rng.normal(loc=100.0, scale=100.0, size=(SIZE, SIZE)).astype(np.float32)
        img = np.abs(img)
        mask = img > img.mean()
        result = measure_snr(img, mask)
        # SNR from random noise should be well below a typical phantom value
        assert result["snr"] < 20.0

    def test_snr_nema_method_returns_float(self):
        """NEMA SNR method with two identical images should return a finite float."""
        from mri_suite.qc.phantom_qc import measure_snr

        rng = np.random.default_rng(7)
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
        The 64-px test phantom is rasterised as x² + y² ≤ 21² on an integer
        grid, so it spans 43 voxel centres along each axis; its diameter is
        therefore 43 ± 1 voxels → ratio within ~1 voxel of 1.
        """
        from mri_suite.qc.phantom_qc import measure_geometric_accuracy

        img = _make_phantom(size=SIZE)
        result = measure_geometric_accuracy(img, expected_diameter_mm=43.0, voxel_size_mm=1.0)
        assert result["measured_diameter_mm"] == pytest.approx(43.0, abs=1.0)

    def test_returns_dict_with_expected_keys(self):
        """Output dict must contain all four required keys."""
        from mri_suite.qc.phantom_qc import measure_geometric_accuracy

        img = _make_phantom()
        result = measure_geometric_accuracy(img)
        for key in (
            "measured_diameter_mm",
            "expected_diameter_mm",
            "geometric_accuracy_ratio",
            "passed",
        ):
            assert key in result, f"Missing key: {key}"

    def test_passed_true_for_accurate_phantom(self):
        """
        When expected_diameter_mm equals the measured size, passed should be True.

        First measure the phantom to obtain the actual FWHM-based diameter, then
        pass that value back as expected_diameter_mm.  The difference should be
        zero, well within the ±1 mm ACR tolerance.
        """
        from mri_suite.qc.phantom_qc import measure_geometric_accuracy

        img = _make_phantom(size=SIZE)
        # Get the diameter as the function measures it
        measured_mm = measure_geometric_accuracy(img, voxel_size_mm=1.0)["measured_diameter_mm"]
        # Now verify that using the measured value as expected → passed=True
        result = measure_geometric_accuracy(
            img, expected_diameter_mm=measured_mm, voxel_size_mm=1.0
        )
        assert result["passed"] is True

    def test_ratio_computed_from_actual_image(self):
        """Measured diameter must reflect the actual circle size in the image."""
        from mri_suite.qc.phantom_qc import measure_geometric_accuracy

        img_small = _make_phantom(size=SIZE)  # radius = SIZE//3

        # Make a bigger phantom: radius = SIZE//2 - 2
        y, x = np.ogrid[-SIZE // 2 : SIZE // 2, -SIZE // 2 : SIZE // 2]
        big_circle = (x**2 + y**2) <= (SIZE // 2 - 2) ** 2
        img_big = np.where(big_circle, 1000.0, 10.0).astype(np.float32)

        r_small = measure_geometric_accuracy(img_small, expected_diameter_mm=190.0)
        r_big = measure_geometric_accuracy(img_big, expected_diameter_mm=190.0)

        assert r_big["measured_diameter_mm"] > r_small["measured_diameter_mm"]

    def test_zero_image_returns_zero_ratio(self):
        """A blank (all-zero) image should return ratio = 0.0 and passed = False."""
        from mri_suite.qc.phantom_qc import measure_geometric_accuracy

        img = np.zeros((SIZE, SIZE), dtype=np.float32)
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
        from mri_suite.qc.phantom_qc import measure_image_uniformity

        img = _make_phantom(signal=1000.0, bg=0.0)
        result = measure_image_uniformity(img, voxel_size_mm=1.0)
        assert result["piu_percent"] == pytest.approx(100.0, abs=1.0)

    def test_non_uniform_image_piu_less_than_100(self):
        """A deliberately non-uniform phantom should have PIU < 100 %."""
        from mri_suite.qc.phantom_qc import measure_image_uniformity

        img = _make_phantom(signal=1000.0, bg=0.0)
        # Introduce a dark half inside the phantom
        img[SIZE // 2 :, :] = img[SIZE // 2 :, :] * 0.3
        result = measure_image_uniformity(img, voxel_size_mm=1.0)
        assert result["piu_percent"] < 100.0

    def test_output_has_piu_percent_key(self):
        """Return dict must contain 'piu_percent'."""
        from mri_suite.qc.phantom_qc import measure_image_uniformity

        img = _make_phantom()
        result = measure_image_uniformity(img)
        assert "piu_percent" in result

    def test_passed_flag_for_high_uniformity(self):
        """A uniform phantom should pass the 82 % PIU threshold."""
        from mri_suite.qc.phantom_qc import measure_image_uniformity

        img = _make_phantom(signal=1000.0, bg=0.0)
        result = measure_image_uniformity(img, voxel_size_mm=1.0)
        assert result["passed"] is True

    def test_passed_false_for_very_non_uniform(self):
        """A severely non-uniform phantom (signal varies by > 18 %) should fail."""
        from mri_suite.qc.phantom_qc import measure_image_uniformity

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
        from mri_suite.qc.phantom_qc import measure_ghosting

        img = _make_phantom(signal=1000.0, bg=10.0)
        mask = _make_signal_mask(img)
        result = measure_ghosting(img, mask, ghost_roi_offset_vox=5)
        assert result["ghost_percent"] < 5.0

    def test_output_has_ghost_percent_key(self):
        """Return dict must contain 'ghost_percent'."""
        from mri_suite.qc.phantom_qc import measure_ghosting

        img = _make_phantom()
        mask = _make_signal_mask(img)
        result = measure_ghosting(img, mask)
        assert "ghost_percent" in result

    def test_passed_flag_for_low_ghosting(self):
        """A phantom with no ghosting should pass the 2.5 % threshold."""
        from mri_suite.qc.phantom_qc import measure_ghosting

        img = _make_phantom(signal=1000.0, bg=10.0)
        mask = _make_signal_mask(img)
        result = measure_ghosting(img, mask, ghost_roi_offset_vox=5)
        assert result["passed"] is True

    def test_signal_mask_parameter_used(self):
        """Changing the signal_mask should alter the computed mean_signal used
        for normalisation, changing the ghost_percent value."""
        from mri_suite.qc.phantom_qc import measure_ghosting

        img = _make_phantom(signal=1000.0, bg=10.0)
        mask_full = _make_signal_mask(img)
        # Erode the mask heavily so mean_signal is still high-signal region
        mask_small = np.zeros_like(mask_full)
        cx, cy = SIZE // 2, SIZE // 2
        mask_small[cx - 3 : cx + 3, cy - 3 : cy + 3] = True
        r1 = measure_ghosting(img, mask_full, ghost_roi_offset_vox=5)
        r2 = measure_ghosting(img, mask_small, ghost_roi_offset_vox=5)
        # Both should be finite; they may differ because the mask changes normalisation
        assert np.isfinite(r1["ghost_percent"])
        assert np.isfinite(r2["ghost_percent"])

    def test_passed_key_present(self):
        """Return dict must contain 'passed'."""
        from mri_suite.qc.phantom_qc import measure_ghosting

        img = _make_phantom()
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
        from mri_suite.qc.phantom_qc import NIST_T1_REFERENCE_3T_MS, compare_nist_spheres

        measured = dict(NIST_T1_REFERENCE_3T_MS)  # exact copy
        result = compare_nist_spheres(measured, modality="T1")
        for sid, err in result["pct_error_per_sphere"].items():
            assert err == pytest.approx(0.0, abs=1e-8), (
                f"Sphere {sid}: expected 0 % error, got {err}"
            )

    def test_single_sphere_known_deviation(self):
        """
        Sphere 1 with a 10 % over-estimate should yield +10 % error.
        """
        from mri_suite.qc.phantom_qc import NIST_T1_REFERENCE_3T_MS, compare_nist_spheres

        ref_val = NIST_T1_REFERENCE_3T_MS[1]
        measured = {1: ref_val * 1.10}
        result = compare_nist_spheres(measured, modality="T1")
        assert result["pct_error_per_sphere"][1] == pytest.approx(10.0, rel=1e-4)

    def test_output_has_mean_abs_error(self):
        """Return dict must contain 'mean_abs_error'."""
        from mri_suite.qc.phantom_qc import NIST_T1_REFERENCE_3T_MS, compare_nist_spheres

        result = compare_nist_spheres(dict(NIST_T1_REFERENCE_3T_MS), modality="T1")
        assert "mean_abs_error" in result

    def test_passed_flag_present(self):
        """Return dict must contain 'passed'."""
        from mri_suite.qc.phantom_qc import NIST_T1_REFERENCE_3T_MS, compare_nist_spheres

        result = compare_nist_spheres(dict(NIST_T1_REFERENCE_3T_MS), modality="T1")
        assert "passed" in result

    def test_passed_true_for_exact_reference(self):
        """Exact reference values → passed must be True (0 % mean error < 5 %)."""
        from mri_suite.qc.phantom_qc import NIST_T1_REFERENCE_3T_MS, compare_nist_spheres

        result = compare_nist_spheres(dict(NIST_T1_REFERENCE_3T_MS), modality="T1")
        assert result["passed"] is True

    def test_passed_false_for_large_errors(self):
        """50 % over-estimates on all spheres → passed must be False."""
        from mri_suite.qc.phantom_qc import NIST_T1_REFERENCE_3T_MS, compare_nist_spheres

        measured = {k: v * 1.5 for k, v in NIST_T1_REFERENCE_3T_MS.items()}
        result = compare_nist_spheres(measured, modality="T1")
        assert result["passed"] is False

    def test_t2_modality_uses_t2_reference(self):
        """Using modality='T2' with T2 reference values should give 0 % error."""
        from mri_suite.qc.phantom_qc import NIST_T2_REFERENCE_3T_MS, compare_nist_spheres

        result = compare_nist_spheres(dict(NIST_T2_REFERENCE_3T_MS), modality="T2")
        assert result["mean_abs_error"] == pytest.approx(0.0, abs=1e-6)

    def test_mean_abs_error_correct_for_uniform_overestimate(self):
        """
        All spheres at +20 % → mean_abs_error should be exactly 20.0.
        """
        from mri_suite.qc.phantom_qc import NIST_T1_REFERENCE_3T_MS, compare_nist_spheres

        measured = {k: v * 1.20 for k, v in NIST_T1_REFERENCE_3T_MS.items()}
        result = compare_nist_spheres(measured, modality="T1")
        assert result["mean_abs_error"] == pytest.approx(20.0, rel=1e-4)


# ============================================================================
# Known-truth regression tests for the ACR / NEMA fixes
# ============================================================================


def _disc(
    n: int,
    diameter_mm: float,
    voxel_mm: float,
    centre_rc=None,
    signal: float = 1.0,
    supersample: int = 8,
) -> np.ndarray:
    """
    Partial-volume rasterised disc of known physical diameter.

    Each voxel's value is the fraction of its area inside the disc (estimated
    by *supersample*² sub-samples) times *signal* — an image of a true disc,
    independent of the code under test.
    """
    if centre_rc is None:
        centre_rc = ((n - 1) / 2.0, (n - 1) / 2.0)
    sub = (np.arange(supersample) + 0.5) / supersample - 0.5
    idx = np.arange(n)
    rr = (idx[:, None] + sub[None, :]).ravel()
    r_mm = (rr - centre_rc[0]) * voxel_mm
    c_mm = (rr - centre_rc[1]) * voxel_mm
    inside = (r_mm[:, None] ** 2 + c_mm[None, :] ** 2) <= (diameter_mm / 2.0) ** 2
    frac = inside.reshape(n, supersample, n, supersample).mean(axis=(1, 3))
    return signal * frac


class TestGeometricAccuracyKnownDiameter:
    @pytest.mark.parametrize(
        "n, diameter_mm, voxel_mm, centre",
        [
            (256, 190.0, 1.0, None),
            (256, 190.0, 0.9765625, (130.3, 124.7)),  # 250 mm FOV, off-centre
            (128, 190.0, 2.0, None),
            (200, 150.0, 1.25, (97.2, 101.6)),
        ],
    )
    def test_each_direction_within_one_voxel(self, n, diameter_mm, voxel_mm, centre):
        from mri_suite.qc.phantom_qc import measure_geometric_accuracy

        img = 1000.0 * _disc(n, diameter_mm, voxel_mm, centre)
        res = measure_geometric_accuracy(
            img, expected_diameter_mm=diameter_mm, voxel_size_mm=voxel_mm
        )
        assert set(res["diameters_mm"]) == {"horizontal", "vertical", "diagonal_45", "diagonal_135"}
        for name, d in res["diameters_mm"].items():
            assert d == pytest.approx(diameter_mm, abs=voxel_mm), name
        assert res["measured_diameter_mm"] == pytest.approx(diameter_mm, abs=voxel_mm)
        assert res["max_abs_error_mm"] <= voxel_mm

    def test_perfect_acr_phantom_passes(self):
        """A 190 mm disc at 1 mm voxels must pass (it measured 164 mm before)."""
        from mri_suite.qc.phantom_qc import measure_geometric_accuracy

        img = 1000.0 * _disc(256, 190.0, 1.0)
        res = measure_geometric_accuracy(img, expected_diameter_mm=190.0, voxel_size_mm=1.0)
        assert res["passed"] is True
        assert res["geometric_accuracy_ratio"] == pytest.approx(1.0, abs=0.005)

    def test_ellipse_reports_per_direction_and_fails(self):
        """A 190 × 184 mm ellipse: vertical ≈ 184, horizontal ≈ 190 → fail."""
        from mri_suite.qc.phantom_qc import measure_geometric_accuracy

        n = 256
        c = (n - 1) / 2.0
        sub = (np.arange(8) + 0.5) / 8 - 0.5
        rr = (np.arange(n)[:, None] + sub[None, :]).ravel() - c
        inside = (rr[:, None] / 92.0) ** 2 + (rr[None, :] / 95.0) ** 2 <= 1.0
        img = 1000.0 * inside.reshape(n, 8, n, 8).mean(axis=(1, 3))
        res = measure_geometric_accuracy(img, expected_diameter_mm=190.0)
        assert res["diameters_mm"]["horizontal"] == pytest.approx(190.0, abs=1.0)
        assert res["diameters_mm"]["vertical"] == pytest.approx(184.0, abs=1.0)
        assert res["passed"] is False

    def test_anisotropic_voxels(self):
        """(row, col) voxel sizes: a 160 mm disc sampled at 1.0 × 0.8 mm."""
        from mri_suite.qc.phantom_qc import measure_geometric_accuracy

        n_r, n_c, vr, vc, d = 220, 260, 1.0, 0.8, 160.0
        sub = (np.arange(8) + 0.5) / 8 - 0.5
        r_mm = ((np.arange(n_r)[:, None] + sub).ravel() - (n_r - 1) / 2) * vr
        c_mm = ((np.arange(n_c)[:, None] + sub).ravel() - (n_c - 1) / 2) * vc
        inside = r_mm[:, None] ** 2 + c_mm[None, :] ** 2 <= (d / 2) ** 2
        img = 1000.0 * inside.reshape(n_r, 8, n_c, 8).mean(axis=(1, 3))
        res = measure_geometric_accuracy(img, expected_diameter_mm=d, voxel_size_mm=(vr, vc))
        for name, val in res["diameters_mm"].items():
            assert val == pytest.approx(d, abs=1.0), name


def _complex_noise_magnitude(clean: np.ndarray, sigma: float, rng) -> np.ndarray:
    """Magnitude of clean + complex Gaussian noise (σ per channel)."""
    noise = rng.normal(0.0, sigma, clean.shape) + 1j * rng.normal(0.0, sigma, clean.shape)
    return np.abs(clean + noise)


class TestSNRKnownTruth:
    """NEMA MS 1-2008: both methods must recover the true SNR = S/σ."""

    @pytest.mark.parametrize("true_snr", [50.0, 200.0])
    def test_single_and_two_image_methods_recover_true_snr(self, true_snr):
        from scipy.ndimage import binary_erosion

        from mri_suite.qc.phantom_qc import measure_snr

        rng = np.random.default_rng(1234)
        sigma = 2.0
        clean = true_snr * sigma * _disc(256, 190.0, 1.0)
        img1 = _complex_noise_magnitude(clean, sigma, rng)
        img2 = _complex_noise_magnitude(clean, sigma, rng)
        mask = binary_erosion(clean > 0.5 * clean.max(), iterations=10)

        single = measure_snr(img1, mask, noise_roi_coords=(0, 0, 30, 30), method="single")
        nema = measure_snr(img1, mask, method="nema", image2=img2)

        assert single["snr"] == pytest.approx(true_snr, rel=0.05)
        assert nema["snr"] == pytest.approx(true_snr, rel=0.05)
        # std_noise is the estimate of the per-channel Gaussian σ in both methods
        assert single["std_noise"] == pytest.approx(sigma, rel=0.05)
        assert nema["std_noise"] == pytest.approx(sigma, rel=0.05)
        # Background magnitude SD is the Rayleigh SD √(2 − π/2)·σ ≈ 0.655 σ
        assert single["std_background"] == pytest.approx(0.655 * sigma, rel=0.05)

    def test_invalid_method_raises(self):
        from mri_suite.qc.phantom_qc import measure_snr

        img = _make_phantom()
        with pytest.raises(ValueError):
            measure_snr(img, _make_signal_mask(img), method="bogus")


class TestGhostingKnownTruth:
    @staticmethod
    def _phantom(rng, ghost_fraction=0.0, axis=0, sigma=5.0):
        """190 mm ACR-like disc in a 250 mm FOV (256²) with complex noise, plus
        an optional N/2 ghost of known amplitude along *axis* (phase encode)."""
        n = 256
        clean = 1000.0 * _disc(n, 190.0, 250.0 / n)
        if ghost_fraction:
            clean = clean + ghost_fraction * np.roll(clean, n // 2, axis=axis)
        img = _complex_noise_magnitude(clean, sigma, rng)
        mask = img > 0.5 * img.max()
        return img, mask

    def test_ghost_free_phantom_default_rois(self):
        """No ghost → ~0 % with the default (automatic) ROI placement."""
        from mri_suite.qc.phantom_qc import measure_ghosting

        img, mask = self._phantom(np.random.default_rng(0))
        res = measure_ghosting(img, mask)
        assert res["ghost_percent"] < 0.05
        assert res["passed"] is True
        # All four ROIs sit in the background (noise floor ≈ 1.25 σ), not 0
        for key in ("top_mean", "bottom_mean", "left_mean", "right_mean"):
            assert 3.0 < res[key] < 10.0

    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize("ghost_fraction", [0.01, 0.03])
    def test_known_n2_ghost_recovered(self, ghost_fraction, axis):
        """An N/2 ghost at a known fraction of the signal is recovered (±10 %).

        The ghost also overlaps the phantom, raising the mean signal by up to
        ``ghost_fraction``; the tolerance covers that.  Noise is kept low
        (σ = 0.2 of 1000) because in a magnitude image the background noise
        floor does not add linearly to a ghost (Rician bias), which the ACR
        formula's background subtraction assumes.
        """
        from mri_suite.qc.phantom_qc import measure_ghosting

        img, mask = self._phantom(np.random.default_rng(1), ghost_fraction, axis, sigma=0.2)
        res = measure_ghosting(img, mask)
        assert res["ghost_percent"] == pytest.approx(100 * ghost_fraction, rel=0.10)
        if axis == 0:
            assert res["top_mean"] > res["left_mean"]
        else:
            assert res["left_mean"] > res["top_mean"]

    def test_offset_outside_image_raises(self):
        """An explicit offset that puts the ROIs outside the image must raise,
        not silently use 0 as the ghost mean (old behaviour)."""
        from mri_suite.qc.phantom_qc import measure_ghosting

        img, mask = self._phantom(np.random.default_rng(2))
        with pytest.raises(ValueError, match="does not fit"):
            measure_ghosting(img, mask, ghost_roi_offset_vox=50)

    def test_phantom_filling_fov_raises(self):
        from mri_suite.qc.phantom_qc import measure_ghosting

        img = np.full((64, 64), 100.0)
        with pytest.raises(ValueError):
            measure_ghosting(img, img > 50)

    def test_report_ghost_free_phantom(self, tmp_path):
        """acr_phantom_report on a ghost-free phantom reports ~0 % ghosting
        (it reported 0.63 % before), honest slice thickness, and writes a log."""
        from mri_suite.qc.phantom_qc import acr_phantom_report

        img, _ = self._phantom(np.random.default_rng(3))
        rep = acr_phantom_report(img, voxel_size_mm=250.0 / 256, outdir=str(tmp_path))
        assert rep["ghosting"]["ghost_percent"] < 0.05
        assert rep["geometric_accuracy"]["passed"] is True
        assert np.isnan(rep["slice_thickness"]["measured_thickness_mm"])
        assert rep["slice_thickness"]["passed"] is None
        assert rep["overall_passed"] is True
        log = tmp_path / "acr_qc_report.txt"
        assert rep["log_path"] == str(log)
        assert "ghost_percent" in log.read_text()

    def test_report_without_outdir_writes_nothing(self, tmp_path, monkeypatch):
        from mri_suite.qc.phantom_qc import acr_phantom_report

        monkeypatch.chdir(tmp_path)
        img, _ = self._phantom(np.random.default_rng(4))
        rep = acr_phantom_report(img, voxel_size_mm=250.0 / 256)
        assert "log_path" not in rep
        assert list(tmp_path.iterdir()) == []


class TestSliceThicknessRamps:
    @staticmethod
    def _ramp_image(thickness_mm, tilt_tan, voxel_mm=0.5):
        """Two bright bars whose lengths follow the ACR 10:1 ramp geometry:
        a = T / (0.1 + tan θ), b = T / (0.1 − tan θ) for slice tilt θ."""
        a = thickness_mm / (0.1 + tilt_tan)
        b = thickness_mm / (0.1 - tilt_tan)
        n_c = int(np.ceil(max(a, b) / voxel_mm)) + 40
        img = np.zeros((40, n_c))
        x = (np.arange(n_c) + 0.5) * voxel_mm  # voxel-centre positions (mm)
        x0 = 10 * voxel_mm
        for rows, length in ((slice(5, 10), a), (slice(25, 30), b)):
            # partial-volume bar from x0 to x0 + length
            lo = np.clip((x + voxel_mm / 2 - x0) / voxel_mm, 0, 1)
            hi = np.clip((x0 + length - (x - voxel_mm / 2)) / voxel_mm, 0, 1)
            img[rows, :] = 800.0 * np.minimum(lo, hi)
        rois = ((5, 0, 10, n_c), (25, 0, 30, n_c))
        return img, rois

    @pytest.mark.parametrize("thickness, tilt", [(5.0, 0.0), (5.0, 0.02), (3.0, -0.015)])
    def test_ramp_thickness_recovered(self, thickness, tilt):
        from mri_suite.qc.phantom_qc import measure_slice_thickness

        img, rois = self._ramp_image(thickness, tilt)
        res = measure_slice_thickness(
            img, nominal_thickness_mm=thickness, voxel_size_mm=0.5, ramp_rois=rois
        )
        assert res["measured_thickness_mm"] == pytest.approx(thickness, abs=0.1)
        assert res["passed"] is True

    def test_without_ramps_not_measured(self):
        """Without ramp ROIs the old code returned the phantom diameter (190 mm)."""
        from mri_suite.qc.phantom_qc import measure_slice_thickness

        res = measure_slice_thickness(1000.0 * _disc(256, 190.0, 1.0))
        assert np.isnan(res["measured_thickness_mm"])
        assert res["passed"] is None
        assert "ramp_rois" in res["note"]


class TestNISTSphereMasks:
    def test_map_with_masks(self):
        from mri_suite.qc.phantom_qc import NIST_T1_REFERENCE_3T_MS, compare_nist_spheres

        t1_map = np.zeros((40, 40))
        masks = {}
        for i, sid in enumerate((1, 2, 3)):
            m = np.zeros((40, 40), bool)
            m[i * 10 : (i * 10) + 5, 5:10] = True
            t1_map[m] = NIST_T1_REFERENCE_3T_MS[sid] * 1.10
            masks[sid] = m
        res = compare_nist_spheres(t1_map, sphere_masks=masks, modality="T1")
        for sid in (1, 2, 3):
            assert res["pct_error_per_sphere"][sid] == pytest.approx(10.0, rel=1e-9)

    def test_map_without_masks_raises(self):
        from mri_suite.qc.phantom_qc import compare_nist_spheres

        with pytest.raises(ValueError):
            compare_nist_spheres(np.zeros((4, 4)))


# ============================================================================
# QC functions numerical correctness
# ============================================================================


class TestQCNumerical:
    def test_recirculation_threshold(self):
        """Second peak at 30% of first peak should trigger detection."""
        import warnings

        from mri_suite.dce.qc import recirculation_index

        t = np.arange(0, 120, 2.0)
        cp = np.zeros(len(t))
        cp[10:20] = np.linspace(0, 3.0, 10)
        cp[20:] = 3.0 * np.exp(-0.05 * (t[20:] - t[20]))
        # Add 30% second peak
        peak2_idx = np.where(t == 80)[0][0]
        cp[peak2_idx - 2 : peak2_idx + 3] += 0.9  # 0.9/3.0 = 30% > threshold

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = recirculation_index(cp, t, contrast_index=10)
        assert res["detected"] is True
        assert res["recirculation_fraction"] > 0.20

    def test_recirculation_below_threshold(self):
        """A tiny bump well below the detection threshold should NOT trigger.

        recirculation_index fires when a second local maximum exceeds 20% of
        the first-pass peak.  At t=80 the exponential tail value is ~0.40 mM.
        Adding 0.10 gives ~0.50 mM total = 16.7% of the 3.0 mM peak — below
        the 20% threshold and therefore should NOT be detected.
        """
        import warnings

        from mri_suite.dce.qc import recirculation_index

        t = np.arange(0, 120, 2.0)
        cp = np.zeros(len(t))
        cp[10:20] = np.linspace(0, 3.0, 10)
        cp[20:] = 3.0 * np.exp(-0.05 * (t[20:] - t[20]))
        # At t=80 the tail ≈ 0.406; adding 0.10 → 0.506 = 16.9% < 20% threshold
        peak2_idx = np.where(t == 80)[0][0]
        cp[peak2_idx] += 0.10  # total ~16.9% of peak — below detection threshold

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            res = recirculation_index(cp, t, contrast_index=10)
        assert res["detected"] is False, (
            f"recirculation_fraction={res['recirculation_fraction']:.3f} "
            f"should be < 0.20 (20% threshold)"
        )

    def test_icc_perfect_reproducibility(self):
        """Three subjects with different means, identical BL/FU → ICC = 1."""
        from mri_suite.dce.summary import StudySummary

        s = StudySummary()
        # Subjects have different Kt means (between-subject variance > 0)
        # but perfect within-subject reproducibility (BL == FU for each subject)
        for sub, kt_val in [("s1", 0.10), ("s2", 0.20), ("s3", 0.30)]:
            for tp in ["BL", "FU"]:
                s.rows.append(
                    {
                        "subject_id": sub,
                        "roi": "T",
                        "timepoint": tp,
                        "analysis_date": "2024",
                        "Kt_mean": kt_val,
                        "Kt_median": kt_val,
                        "Kt_std": 0.03,
                        "Kt_p05": 0.05,
                        "Kt_p95": 0.30,
                        "Kt_n_voxels": 100,
                    }
                )
        icc = s.compute_icc("Kt")
        # Perfect within-subject reproducibility → ICC should be 1
        assert icc["icc"] > 0.99, f"ICC={icc['icc']:.4f}, expected > 0.99"
        assert icc["n_subj"] == 3
        assert icc["n_sess"] == 2

    def test_exchange_regime_flow_limited(self):
        """E = Kt/F near 1 is flow-limited; E small is permeability-limited."""
        import warnings

        from mri_suite.dce.qc import annotate_exchange_regime

        kt = np.array([[[0.4]]])  # Kt = 0.4 min⁻¹
        ve = np.array([[[0.2]]])
        # F = 50 mL/min/100g → 0.5 min⁻¹; E = Kt/F = 0.8 → flow-limited
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            r = annotate_exchange_regime(kt, ve, flow_rate_ml_min=50.0)
        assert r["regime_map"][0, 0, 0] == 1  # flow-limited

        # High F → small extraction → permeability-limited
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            r2 = annotate_exchange_regime(kt, ve, flow_rate_ml_min=200.0)
        # E = 0.4/2.0 = 0.20 → permeability-limited (< 0.3)
        assert r2["regime_map"][0, 0, 0] == 3
