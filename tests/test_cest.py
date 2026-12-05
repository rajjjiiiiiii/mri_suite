"""
test_cest.py — Tests for cest_mapping
======================================
All tests use synthetic data so no external tools or large files are needed.
"""
from __future__ import annotations

import numpy as np

# ============================================================================
# Helpers shared across test classes
# ============================================================================

_SHAPE  = (8, 8, 5)          # (x, y, z)
_NOFF   = 20
_OFFSETS = np.linspace(-6.0, 6.0, _NOFF)   # ppm


def _lorentzian_voxel(offsets, A=0.8, dw=1.5, center=0.0):
    """Single Lorentzian dip centred at *center*."""
    half = (dw / 2.0) ** 2
    return 1.0 - A * half / ((offsets - center) ** 2 + half)


def _make_zspec(shape=_SHAPE, offsets=_OFFSETS, A=0.8, dw=1.5, center=0.0,
                noise=0.0, rng=None):
    """
    Return a synthetic 4-D Z-spectrum (already normalised, i.e. S/S0).
    Optionally adds Gaussian noise.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    z_vox = _lorentzian_voxel(offsets, A=A, dw=dw, center=center)
    z     = np.broadcast_to(z_vox, shape + (len(offsets),)).copy().astype(np.float32)
    if noise > 0:
        z += rng.normal(0, noise, z.shape).astype(np.float32)
        z  = np.clip(z, 0.0, 1.0)
    return z


def _make_cest_series(shape=_SHAPE, offsets=_OFFSETS, s0_val=1000.0,
                      A=0.8, dw=1.5, center=0.0):
    """Return (cest_4d, s0) as float32 arrays."""
    z   = _make_zspec(shape, offsets, A=A, dw=dw, center=center)
    s0  = np.full(shape, s0_val, dtype=np.float32)
    return (z * s0[..., np.newaxis]).astype(np.float32), s0


# ============================================================================
# TestComputeZSpectrum
# ============================================================================

class TestComputeZSpectrum:

    def test_output_shape_correct(self):
        """z_spectrum has shape (x, y, z, n_offsets)."""
        from mri_suite.mapping.exchange.cest_mapping import compute_zspectrum
        data, s0 = _make_cest_series()
        out = compute_zspectrum(data, s0, _OFFSETS)
        assert out["z_spectrum"].shape == _SHAPE + (_NOFF,)

    def test_values_in_unit_interval(self):
        """Z-spectrum values must lie in [0, 1]."""
        from mri_suite.mapping.exchange.cest_mapping import compute_zspectrum
        data, s0 = _make_cest_series()
        out = compute_zspectrum(data, s0, _OFFSETS)
        z = out["z_spectrum"]
        assert float(z.min()) >= 0.0
        assert float(z.max()) <= 1.0 + 1e-6

    def test_s0_none_uses_max(self):
        """With s0_image=None the function uses the voxel-wise max."""
        from mri_suite.mapping.exchange.cest_mapping import compute_zspectrum
        data, s0 = _make_cest_series()
        out_with    = compute_zspectrum(data, s0,   _OFFSETS)
        out_without = compute_zspectrum(data, None, _OFFSETS)
        # Both should produce spectra in [0,1]; max-based S0 recovers same shape
        assert out_without["z_spectrum"].shape == out_with["z_spectrum"].shape
        # S0 from max ≥ true S0 everywhere (max ≥ mean), so Z ≤ 1
        z = out_without["z_spectrum"]
        assert float(z.max()) <= 1.0 + 1e-6

    def test_mask_zeros_outside(self):
        """Voxels outside the mask are set to zero."""
        from mri_suite.mapping.exchange.cest_mapping import compute_zspectrum
        data, s0 = _make_cest_series()
        mask = np.zeros(_SHAPE, dtype=bool)
        mask[2:6, 2:6, :] = True
        out = compute_zspectrum(data, s0, _OFFSETS, mask=mask)
        z   = out["z_spectrum"]
        assert np.all(z[~mask] == 0.0)


# ============================================================================
# TestCorrectB0WASSR
# ============================================================================

class TestCorrectB0WASSR:

    def test_recovers_known_shift(self):
        """
        A Z-spectrum with a Lorentzian minimum at +0.5 ppm should yield
        b0_shift_ppm ≈ 0.5 ppm (within 0.1 ppm).
        """
        from mri_suite.mapping.exchange.cest_mapping import correct_b0_wassr
        known_shift = 0.5   # ppm
        z = _make_zspec(center=known_shift)
        out = correct_b0_wassr(z, _OFFSETS)
        b0  = out["b0_shift_ppm"]
        # All in-brain voxels should recover the shift
        np.testing.assert_allclose(b0, known_shift, atol=0.1)

    def test_centred_spectrum_zero_shift(self):
        """A spectrum already centred at 0 ppm → shift ≈ 0."""
        from mri_suite.mapping.exchange.cest_mapping import correct_b0_wassr
        z   = _make_zspec(center=0.0)
        out = correct_b0_wassr(z, _OFFSETS)
        np.testing.assert_allclose(out["b0_shift_ppm"], 0.0, atol=0.1)

    def test_output_shape_preserved(self):
        """z_corrected has the same shape as z_spectrum input."""
        from mri_suite.mapping.exchange.cest_mapping import correct_b0_wassr
        z   = _make_zspec()
        out = correct_b0_wassr(z, _OFFSETS)
        assert out["z_corrected"].shape == z.shape

    def test_corrected_minimum_near_zero_ppm(self):
        """After correction the Z-minimum is at the 0-ppm offset."""
        from mri_suite.mapping.exchange.cest_mapping import correct_b0_wassr
        shift = 0.8   # ppm
        z     = _make_zspec(center=shift)
        out   = correct_b0_wassr(z, _OFFSETS)
        z_corr = out["z_corrected"]
        # Pick one representative voxel
        z_vox  = z_corr[0, 0, 0, :]
        min_off = _OFFSETS[np.argmin(z_vox)]
        assert abs(min_off) < 0.5   # minimum within ±0.5 ppm of 0


# ============================================================================
# TestComputeMTRAsym
# ============================================================================

class TestComputeMTRAsym:

    def _symmetric_zspec(self):
        """Z-spectrum symmetric around 0: Z(-ω) = Z(+ω)."""
        return _make_zspec(center=0.0, A=0.8, dw=2.0)

    def _asymmetric_zspec(self):
        """Z-spectrum with extra dip at +3.5 ppm (amide pool)."""
        offsets = _OFFSETS
        z_vox   = (
            _lorentzian_voxel(offsets, A=0.8, dw=2.0, center=0.0)   # water
            - 0.03 * ((0.5) ** 2) / ((offsets - 3.5) ** 2 + (0.5) ** 2)  # amide dip
        )
        z_vox = np.clip(z_vox, 0.0, 1.0).astype(np.float32)
        return np.broadcast_to(z_vox, _SHAPE + (len(offsets),)).copy()

    def test_symmetric_mtr_asym_near_zero(self):
        """Symmetric Z-spectrum → MTR_asym ≈ 0 everywhere."""
        from mri_suite.mapping.exchange.cest_mapping import compute_mtr_asym
        z   = self._symmetric_zspec()
        out = compute_mtr_asym(z, _OFFSETS, target_ppm=3.5)
        np.testing.assert_allclose(out["mtr_asym_map"], 0.0, atol=1e-4)

    def test_asymmetric_mtr_asym_positive(self):
        """
        Extra dip at +3.5 ppm (amide pool) makes Z(+3.5) < Z(-3.5),
        so MTR_asym = Z(-3.5) - Z(+3.5) > 0.
        """
        from mri_suite.mapping.exchange.cest_mapping import compute_mtr_asym
        z   = self._asymmetric_zspec()
        out = compute_mtr_asym(z, _OFFSETS, target_ppm=3.5)
        assert float(out["mtr_asym_map"].mean()) > 0.0

    def test_output_shape(self):
        """mtr_asym_map has spatial shape (x, y, z)."""
        from mri_suite.mapping.exchange.cest_mapping import compute_mtr_asym
        z   = _make_zspec()
        out = compute_mtr_asym(z, _OFFSETS)
        assert out["mtr_asym_map"].shape == _SHAPE

    def test_apt_map_equals_mtr_asym_map(self):
        """apt_map and mtr_asym_map must contain identical values."""
        from mri_suite.mapping.exchange.cest_mapping import compute_mtr_asym
        z   = _make_zspec()
        out = compute_mtr_asym(z, _OFFSETS)
        np.testing.assert_array_equal(out["apt_map"], out["mtr_asym_map"])


# ============================================================================
# TestFitLorentzian
# ============================================================================

class TestFitLorentzian:

    def test_single_pool_recovers_amplitude_and_width(self):
        """
        A synthetic single-Lorentzian at 0 ppm must be recovered within
        10 % relative error on amplitude and FWHM.
        """
        from mri_suite.mapping.exchange.cest_mapping import fit_lorentzian
        A_true, dw_true = 0.7, 2.0
        z = _make_zspec(A=A_true, dw=dw_true, center=0.0)
        out = fit_lorentzian(z, _OFFSETS, pool_centers_ppm=[0.0])

        A_fit  = float(out["amplitude_water"][0, 0, 0])
        dw_fit = float(out["width_water"][0, 0, 0])

        assert abs(A_fit  - A_true)  / A_true  < 0.10, f"Amplitude off: {A_fit}"
        assert abs(dw_fit - dw_true) / dw_true < 0.10, f"Width off: {dw_fit}"

    def test_three_pool_model_has_amplitude_water_key(self):
        """3-pool fit output contains 'amplitude_water' key."""
        from mri_suite.mapping.exchange.cest_mapping import fit_lorentzian
        z   = _make_zspec()
        out = fit_lorentzian(z, _OFFSETS, pool_centers_ppm=[0.0, 3.5, -3.5])
        assert "amplitude_water" in out
        assert "amplitude_amide" in out
        assert "amplitude_noe"   in out

    def test_z_fit_shape_matches_input(self):
        """z_fit must have the same shape as the input z_spectrum."""
        from mri_suite.mapping.exchange.cest_mapping import fit_lorentzian
        z   = _make_zspec()
        out = fit_lorentzian(z, _OFFSETS)
        assert out["z_fit"].shape == z.shape

    def test_fit_residual_finite(self):
        """fit_residual must be finite for all in-mask voxels."""
        from mri_suite.mapping.exchange.cest_mapping import fit_lorentzian
        z    = _make_zspec()
        mask = np.ones(_SHAPE, dtype=bool)
        out  = fit_lorentzian(z, _OFFSETS, mask=mask)
        assert np.all(np.isfinite(out["fit_residual"][mask]))


# ============================================================================
# TestCESTIntegration
# ============================================================================

class TestCESTIntegration:

    def _run_pipeline(self, center=0.0):
        """Run compute → b0-correct → apt_weighted and return all outputs."""
        from mri_suite.mapping.exchange.cest_mapping import (
            CESTResult,
            compute_mtr_asym,
            compute_zspectrum,
            correct_b0_wassr,
            fit_lorentzian,
        )
        data, s0 = _make_cest_series(center=center)

        zout  = compute_zspectrum(data, s0, _OFFSETS)
        b0out = correct_b0_wassr(zout["z_spectrum"], _OFFSETS)
        mtr   = compute_mtr_asym(b0out["z_corrected"], _OFFSETS)
        lfit  = fit_lorentzian(zout["z_spectrum"], _OFFSETS)

        result = CESTResult(
            z_spectrum      = zout["z_spectrum"],
            z_corrected     = b0out["z_corrected"],
            b0_shift_ppm    = b0out["b0_shift_ppm"],
            mtr_asym_map    = mtr["mtr_asym_map"],
            apt_map         = mtr["apt_map"],
            lorentzian_fits = lfit,
        )
        return result

    def test_full_pipeline_runs_on_synthetic_data(self):
        """End-to-end pipeline completes without error on 8×8×5×20 data."""
        result = self._run_pipeline(center=0.0)
        assert result.z_spectrum.shape   == _SHAPE + (_NOFF,)
        assert result.z_corrected.shape  == _SHAPE + (_NOFF,)
        assert result.mtr_asym_map.shape == _SHAPE

    def test_cest_result_has_expected_fields(self):
        """CESTResult dataclass exposes all documented attributes."""
        result = self._run_pipeline()
        expected_fields = {
            "z_spectrum", "z_corrected", "b0_shift_ppm",
            "mtr_asym_map", "apt_map", "lorentzian_fits",
        }
        for fld in expected_fields:
            assert hasattr(result, fld), f"Missing field: {fld}"
        assert isinstance(result.lorentzian_fits, dict)

    def test_b0_wassr_recovers_known_shift(self):
        """
        WASSR correction should estimate B0 shift close to the known offset.

        We build a pure Lorentzian spectrum whose minimum is at +0.8 ppm and
        verify that correct_b0_wassr returns a mean b0_shift_ppm within
        ±0.5 ppm of the true shift (limited by the 20-point offset grid).
        """
        from mri_suite.mapping.exchange.cest_mapping import correct_b0_wassr

        true_shift = 0.8   # ppm
        z_vox = _lorentzian_voxel(_OFFSETS, A=0.8, dw=2.0, center=true_shift)
        z_vox = np.clip(z_vox, 0.0, 1.0).astype(np.float32)
        z_shifted = np.broadcast_to(z_vox, _SHAPE + (_NOFF,)).copy()

        b0out = correct_b0_wassr(z_shifted, _OFFSETS)
        mean_shift = float(b0out["b0_shift_ppm"].mean())

        assert abs(mean_shift - true_shift) < 0.5, (
            f"WASSR should recover ~{true_shift} ppm shift, got {mean_shift:.3f} ppm"
        )
