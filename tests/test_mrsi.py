"""
Tests for mrsi_mapping.py
=========================
All tests use purely synthetic NumPy data — no file I/O, no ANTs.
"""

from __future__ import annotations

import numpy as np
import pytest

from mri_suite.mapping.spectroscopy.mrsi_mapping import (
    MRSIResult,
    apodise_fid,
    compute_metabolite_maps,
    correct_frequency_reference,
    fid_to_spectrum,
    hz_to_ppm,
    integrate_peak,
)

# ============================================================================
# Helpers
# ============================================================================

RNG = np.random.default_rng(42)


def _make_sinusoid_fid(
    freq_hz: float,
    n: int = 256,
    dwell: float = 1e-3,
    amplitude: float = 1.0,
) -> np.ndarray:
    """Single-frequency complex FID: amplitude * exp(2πi·freq_hz·t)."""
    t = np.arange(n) * dwell
    return amplitude * np.exp(2j * np.pi * freq_hz * t)


def _make_spectrum_with_metabolites(
    nx: int = 4,
    ny: int = 4,
    nz: int = 1,
    n_freq: int = 512,
    carrier_mhz: float = 127.7,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a synthetic 4-D magnitude spectrum with known NAA, Cr, Cho peaks
    placed at the correct ppm positions.
    """
    dwell = 1e-3
    sw_hz = 1.0 / dwell
    freq_hz = np.fft.fftshift(np.fft.fftfreq(n_freq, d=dwell))
    ppm = hz_to_ppm(freq_hz, carrier_mhz)

    # Build a spectrum as sum of Lorentzians at metabolite centres
    def lorentz(f: np.ndarray, f0: float, amp: float, fwhm: float) -> np.ndarray:
        return amp * (fwhm / 2) ** 2 / ((f - f0) ** 2 + (fwhm / 2) ** 2)

    base = (
        lorentz(ppm, 2.01, 2.0, 0.05)   # NAA
        + lorentz(ppm, 3.02, 1.5, 0.04)  # Cr
        + lorentz(ppm, 3.22, 1.0, 0.04)  # Cho
        + lorentz(ppm, 4.70, 5.0, 0.06)  # water
    ).astype(np.float64)

    # Tile to (nx, ny, nz, n_freq) with small noise
    spec = np.tile(base, (nx, ny, nz, 1))
    spec += RNG.standard_normal(spec.shape) * 0.02
    spec = np.abs(spec)

    return spec.astype(np.float32), ppm.astype(np.float64)


# ============================================================================
# TestApodiseFID
# ============================================================================

class TestApodiseFID:
    """Tests for apodise_fid."""

    def test_output_shape_preserved(self):
        """apodise_fid must return an array with the same shape as input."""
        fid = RNG.standard_normal((3, 4, 128)) + 1j * RNG.standard_normal((3, 4, 128))
        out = apodise_fid(fid, dwell_time_s=1e-3, lb_hz=5.0)
        assert out.shape == fid.shape

    def test_zero_lb_returns_original(self):
        """With lb_hz=0.0 the window is all-ones; output must equal input."""
        fid = RNG.standard_normal((64,)) + 1j * RNG.standard_normal((64,))
        out = apodise_fid(fid, dwell_time_s=1e-3, lb_hz=0.0)
        np.testing.assert_allclose(np.abs(out), np.abs(fid), rtol=1e-10)

    def test_exponential_decay_reduces_late_samples(self):
        """
        The apodisation window < 1 for t > 0, so late-time samples must
        be attenuated relative to early samples.
        """
        n = 256
        fid = np.ones(n, dtype=np.complex128)   # constant |fid|=1
        out = apodise_fid(fid, dwell_time_s=1e-3, lb_hz=10.0)
        # First sample unchanged (t=0 → exp(0)=1); last sample smaller
        assert abs(out[0]) == pytest.approx(1.0, rel=1e-9)
        assert abs(out[-1]) < abs(out[0])

    def test_broadband_decay_over_spatial_batch(self):
        """Window applied identically across all spatial voxels."""
        fid = np.ones((5, 5, 128), dtype=np.complex128)
        out = apodise_fid(fid, dwell_time_s=2e-3, lb_hz=3.0)
        # All spatial slices should have the same time profile
        for ix in range(5):
            for iy in range(5):
                np.testing.assert_allclose(
                    np.abs(out[ix, iy, :]),
                    np.abs(out[0, 0, :]),
                    rtol=1e-10,
                )


# ============================================================================
# TestFIDToSpectrum
# ============================================================================

class TestFIDToSpectrum:
    """Tests for fid_to_spectrum."""

    def test_output_shapes_consistent(self):
        """Returned spectrum and freq_hz must share the last axis length."""
        fid = _make_sinusoid_fid(100.0, n=128, dwell=1e-3)
        spectrum, freq_hz = fid_to_spectrum(fid, dwell_time_s=1e-3)
        assert spectrum.shape[-1] == freq_hz.shape[0]
        assert spectrum.shape[-1] == 128  # no zero-fill

    def test_single_frequency_peaks_at_correct_bin(self):
        """
        A pure sinusoid at freq_hz=100 Hz must produce a peak in the
        spectrum within a few bins of that frequency.
        """
        f0 = 100.0
        dwell = 1e-3
        n = 512
        fid = _make_sinusoid_fid(f0, n=n, dwell=dwell)
        spectrum, freq_hz = fid_to_spectrum(fid, dwell_time_s=dwell)
        peak_freq = freq_hz[np.argmax(np.abs(spectrum))]
        # Frequency resolution = 1/(n*dwell) = ~1.95 Hz → allow 3 bins
        bin_size = 1.0 / (n * dwell)
        assert abs(peak_freq - f0) <= 3 * bin_size

    def test_zerofill_doubles_spectrum_length(self):
        """n_zerofill=1 must at least double the spectral length."""
        fid = _make_sinusoid_fid(50.0, n=64, dwell=1e-3)
        spec_no_zf, _ = fid_to_spectrum(fid, dwell_time_s=1e-3, n_zerofill=0)
        spec_zf, _ = fid_to_spectrum(fid, dwell_time_s=1e-3, n_zerofill=1)
        assert spec_zf.shape[-1] >= 2 * spec_no_zf.shape[-1]

    def test_apodisation_broadens_peak(self):
        """
        Apodisation (lb_hz>0) should broaden the spectral peak FWHM
        compared to no apodisation.
        """
        f0 = 80.0
        dwell = 2e-3
        n = 256
        fid = _make_sinusoid_fid(f0, n=n, dwell=dwell)

        spec_raw, freq_hz = fid_to_spectrum(fid, dwell_time_s=dwell, apodise_hz=0.0)
        spec_apo, _ = fid_to_spectrum(fid, dwell_time_s=dwell, apodise_hz=20.0)

        def fwhm(spec: np.ndarray) -> float:
            mag = np.abs(spec)
            half = mag.max() / 2.0
            above = np.where(mag >= half)[0]
            return float(above[-1] - above[0]) if above.size > 1 else 0.0

        assert fwhm(spec_apo) >= fwhm(spec_raw)

    def test_spatial_batch_shape(self):
        """fid_to_spectrum handles 4-D input (x, y, z, time)."""
        fid = (
            RNG.standard_normal((3, 3, 2, 64))
            + 1j * RNG.standard_normal((3, 3, 2, 64))
        )
        spectrum, freq_hz = fid_to_spectrum(fid, dwell_time_s=1e-3, n_zerofill=0)
        assert spectrum.shape == (3, 3, 2, 64)
        assert freq_hz.shape == (64,)


# ============================================================================
# TestHzToPPM
# ============================================================================

class TestHzToPPM:
    """Tests for hz_to_ppm."""

    def test_zero_offset_maps_to_water_ppm(self):
        """0 Hz offset (carrier frequency) should map to water_ref_ppm=4.7."""
        ppm = hz_to_ppm(np.array([0.0]), carrier_freq_mhz=127.7, water_ref_ppm=4.7)
        assert ppm[0] == pytest.approx(4.7)

    def test_positive_offset_maps_correctly(self):
        """A positive Hz offset increases the ppm value."""
        carrier = 127.7  # MHz
        delta_hz = 127.7  # exactly 1 ppm above carrier
        ppm = hz_to_ppm(np.array([delta_hz]), carrier_freq_mhz=carrier)
        assert ppm[0] == pytest.approx(4.7 + 1.0, rel=1e-6)

    def test_linear_relationship(self):
        """Output must be a linear (affine) function of input Hz."""
        carrier = 63.87  # 1.5 T
        freq = np.linspace(-500, 500, 200)
        ppm = hz_to_ppm(freq, carrier_freq_mhz=carrier)
        # Fit a line; residuals should be negligible
        coeffs = np.polyfit(freq, ppm, 1)
        residuals = ppm - np.polyval(coeffs, freq)
        assert np.max(np.abs(residuals)) < 1e-10

    def test_different_field_strengths(self):
        """Carrier frequency scales with field; 1 ppm offset in Hz scales too."""
        for carrier, expected_1ppm_hz in [(63.87, 63.87), (127.74, 127.74), (297.22, 297.22)]:
            ppm = hz_to_ppm(np.array([expected_1ppm_hz]), carrier_freq_mhz=carrier)
            assert ppm[0] == pytest.approx(4.7 + 1.0, rel=1e-5)


# ============================================================================
# TestIntegratePeak
# ============================================================================

class TestIntegratePeak:
    """Tests for integrate_peak."""

    def test_all_zero_spectrum_gives_zero(self):
        """A zero spectrum must produce zero integral everywhere."""
        ppm = np.linspace(0, 5, 256)
        spec = np.zeros((4, 4, 1, 256))
        result = integrate_peak(spec, ppm, 1.8, 2.2)
        assert result.shape == (4, 4, 1)
        np.testing.assert_allclose(result, 0.0)

    def test_constant_spectrum_gives_width_times_height(self):
        """
        A constant spectrum of value C over [lo, hi] ppm should give
        integral ≈ C * (hi - lo) by the trapezoid rule.
        """
        ppm = np.linspace(0.0, 5.0, 1000)
        lo, hi = 2.0, 3.0
        amplitude = 3.5
        spec = np.full(len(ppm), amplitude)
        result = float(integrate_peak(spec, ppm, lo, hi))
        expected = amplitude * (hi - lo)
        # The trapezoid rule on a finite grid has a small discretisation error;
        # allow 1 % relative tolerance.
        assert result == pytest.approx(expected, rel=0.01)

    def test_narrow_window_less_than_wide_window(self):
        """Integrating over a narrow window gives less than a wide window."""
        ppm = np.linspace(0.0, 5.0, 500)
        spec = np.ones((2, 2, 500))
        wide = integrate_peak(spec, ppm, 1.0, 4.0)
        narrow = integrate_peak(spec, ppm, 2.0, 3.0)
        assert np.all(wide > narrow)

    def test_window_outside_ppm_range_returns_zero(self):
        """A window entirely outside the ppm axis returns a zero map."""
        ppm = np.linspace(0.0, 5.0, 256)
        spec = np.ones((3, 256))
        result = integrate_peak(spec, ppm, 6.0, 7.0)   # outside
        np.testing.assert_allclose(result, 0.0)


# ============================================================================
# TestCorrectFrequencyReference
# ============================================================================

class TestCorrectFrequencyReference:
    """Tests for correct_frequency_reference."""

    def _make_spec_with_water_at(self, water_ppm: float, n: int = 512) -> tuple:
        ppm = np.linspace(0.5, 5.5, n)
        spec = np.exp(-((ppm - water_ppm) ** 2) / (2 * 0.05 ** 2))
        return spec, ppm

    @staticmethod
    def _fid_spectrum(drift_hz: float, n: int = 1024, dwell: float = 5e-4,
                      carrier_mhz: float = 127.7):
        """Complex spectrum from an FID whose water (4.7 ppm) and NAA
        (2.01 ppm) resonances are both offset by a known B0 drift.

        drift_hz is an integer multiple of the bin width SW/N so the
        expected corrected position is exactly representable.
        """
        t = np.arange(n) * dwell
        f_water = 0.0 + drift_hz                      # 4.7 ppm == 0 Hz
        f_naa = (2.01 - 4.7) * carrier_mhz + drift_hz
        fid = (5.0 * np.exp(2j * np.pi * f_water * t)
               + 1.0 * np.exp(2j * np.pi * f_naa * t)) * np.exp(-t / 0.08)
        spec, freq = fid_to_spectrum(fid, dwell_time_s=dwell)
        return spec, hz_to_ppm(freq, carrier_mhz), carrier_mhz, 1.0 / (n * dwell)

    @pytest.mark.parametrize("drift_bins", [-12, -6, 0, 7, 13])  # within water window
    def test_known_drift_is_removed(self, drift_bins):
        """Peaks offset by a known drift return to their true ppm on the
        returned (fixed, monotonic) axis; independent truth is the FID
        built without drift."""
        spec_true, ppm_true, carrier, bin_hz = self._fid_spectrum(0.0)
        spec_drift, ppm, _, _ = self._fid_spectrum(drift_bins * bin_hz)

        corr, ppm_out = correct_frequency_reference(spec_drift, ppm)

        # Axis unchanged and monotonic (previously it was rolled).
        np.testing.assert_array_equal(ppm_out, ppm)
        assert np.all(np.diff(ppm_out) > 0)
        # Water at 4.7 ppm on the returned axis
        assert ppm_out[np.argmax(np.abs(corr))] == pytest.approx(4.7, abs=bin_hz / carrier)
        # Whole spectrum (incl. NAA) equals the drift-free spectrum
        np.testing.assert_allclose(corr, spec_true, atol=1e-9 * np.abs(spec_true).max())
        naa = (ppm_out > 1.8) & (ppm_out < 2.2)
        naa_ppm = ppm_out[naa][np.argmax(np.abs(corr[naa]))]
        assert naa_ppm == pytest.approx(
            ppm_true[naa][np.argmax(np.abs(spec_true[naa]))], abs=1e-12,
        )

    def test_water_peak_shifted_to_4_7(self):
        """Water placed at 4.85 ppm is read at ~4.7 ppm on the returned axis."""
        spec, ppm = self._make_spec_with_water_at(4.85)
        shifted_spec, out_ppm = correct_frequency_reference(spec, ppm)
        bin_size = float(ppm[1] - ppm[0])
        assert out_ppm[int(np.argmax(shifted_spec))] == pytest.approx(4.7, abs=bin_size)
        assert np.all(np.diff(out_ppm) > 0), "ppm axis must stay monotonic"

    def test_multivoxel_and_custom_reference(self):
        """Shift applied to every voxel; reference_ppm is honoured."""
        spec, ppm = self._make_spec_with_water_at(4.6)
        spec3 = np.tile(spec, (2, 3, 1))
        out, out_ppm = correct_frequency_reference(spec3, ppm, reference_ppm=4.8)
        bin_size = float(ppm[1] - ppm[0])
        for v in out.reshape(-1, out.shape[-1]):
            assert out_ppm[int(np.argmax(v))] == pytest.approx(4.8, abs=bin_size)

    def test_no_shift_when_water_already_at_4_7(self):
        """If the water peak is already at 4.7 ppm, the spectrum should not change."""
        spec, ppm = self._make_spec_with_water_at(4.7)
        shifted_spec, shifted_ppm = correct_frequency_reference(spec, ppm)
        np.testing.assert_allclose(shifted_spec, spec, rtol=1e-9)

    def test_output_shapes_preserved(self):
        """Output shapes must match input shapes."""
        spec, ppm = self._make_spec_with_water_at(4.75)
        shifted_spec, shifted_ppm = correct_frequency_reference(spec, ppm)
        assert shifted_spec.shape == spec.shape
        assert shifted_ppm.shape == ppm.shape


# ============================================================================
# TestComputeMetaboliteMaps
# ============================================================================

class TestComputeMetaboliteMaps:
    """Tests for compute_metabolite_maps."""

    @pytest.fixture(scope="class")
    def mrsi_data(self):
        spec, ppm = _make_spectrum_with_metabolites(nx=4, ny=4, nz=2)
        mask = np.ones((4, 4, 2), dtype=bool)
        return spec, ppm, mask

    def test_output_keys_present(self, mrsi_data):
        """All expected map and ratio keys must be present in the result."""
        spec, ppm, mask = mrsi_data
        result = compute_metabolite_maps(spec, ppm, mask=mask, outdir="")
        for name in ("NAA", "Cr", "Cho"):
            assert f"{name}_map" in result, f"Missing key: {name}_map"
        for ratio in ("NAA_Cr_ratio", "Cho_Cr_ratio"):
            assert ratio in result, f"Missing key: {ratio}"

    def test_ratios_are_finite_in_mask(self, mrsi_data):
        """Ratio maps must be finite (no NaN/Inf) within the mask."""
        spec, ppm, mask = mrsi_data
        result = compute_metabolite_maps(spec, ppm, mask=mask, outdir="")
        for key in ("NAA_Cr_ratio", "Cho_Cr_ratio"):
            assert np.all(np.isfinite(result[key][mask])), \
                f"Non-finite values in {key}"

    def test_mask_zeros_outside(self, mrsi_data):
        """Voxels outside the mask must be zero in all output maps."""
        spec, ppm, _ = mrsi_data
        # Mask with only the top-left 2×2×1 cube active
        mask = np.zeros((4, 4, 2), dtype=bool)
        mask[:2, :2, 0] = True
        result = compute_metabolite_maps(spec, ppm, mask=mask, outdir="")
        for key in ("NAA_map", "Cr_map", "NAA_Cr_ratio"):
            outside = result[key][~mask]
            np.testing.assert_allclose(
                outside, 0.0, atol=1e-6,
                err_msg=f"Expected zeros outside mask in {key}",
            )

    def test_naa_cr_ratio_nonzero_for_realistic_spectrum(self, mrsi_data):
        """NAA/Cr ratio should be strictly positive for a spectrum with both peaks."""
        spec, ppm, mask = mrsi_data
        result = compute_metabolite_maps(spec, ppm, mask=mask, outdir="")
        assert np.any(result["NAA_Cr_ratio"][mask] > 0.0)

    def test_custom_metabolites(self):
        """Passing a custom metabolite dict must use those windows."""
        spec, ppm = _make_spectrum_with_metabolites()
        custom = {"NAA": (1.8, 2.2), "Cr": (2.9, 3.1)}
        result = compute_metabolite_maps(spec, ppm, metabolites=custom, outdir="")
        assert "NAA_map" in result
        assert "Cr_map" in result
        assert "NAA_Cr_ratio" in result
        # mI should NOT be present when not requested
        assert "mI_map" not in result

    def test_invalid_reference_raises(self):
        """Specifying a reference not in metabolites must raise ValueError."""
        spec, ppm = _make_spectrum_with_metabolites()
        with pytest.raises(ValueError, match="reference metabolite"):
            compute_metabolite_maps(
                spec, ppm,
                metabolites={"NAA": (1.8, 2.2), "Cr": (2.9, 3.1)},
                reference="water",
                outdir="",
            )

    def test_complex_input_integrated_in_magnitude(self):
        """A complex (phase-rotated) spectrum must give the same maps as its
        magnitude, matching the analytic Lorentzian area.  Previously the
        imaginary part was silently dropped (a 90°-phased peak gave 0)."""
        ppm = np.linspace(0.0, 5.0, 20001)
        hw = 0.02  # Lorentzian half-width (ppm)

        def lor(x0, amp):
            return amp * hw ** 2 / ((ppm - x0) ** 2 + hw ** 2)

        def area(x0, amp, lo, hi):  # analytic integral over [lo, hi]
            return amp * hw * (np.arctan((hi - x0) / hw) - np.arctan((lo - x0) / hw))

        mag = lor(2.0, 2.0) + lor(3.0, 1.0)
        spec = np.zeros((2, 1, 1, ppm.size), dtype=np.complex128)
        spec[0, 0, 0] = mag * np.exp(1j * np.pi / 2)   # purely imaginary
        spec[1, 0, 0] = mag * np.exp(1j * 0.7)
        mets = {"NAA": (1.8, 2.2), "Cr": (2.8, 3.2)}
        out = compute_metabolite_maps(spec, ppm, metabolites=mets, reference="Cr")
        naa_true = area(2.0, 2.0, 1.8, 2.2) + area(3.0, 1.0, 1.8, 2.2)
        cr_true = area(3.0, 1.0, 2.8, 3.2) + area(2.0, 2.0, 2.8, 3.2)
        np.testing.assert_allclose(out["NAA_map"].ravel(), naa_true, rtol=1e-4)
        np.testing.assert_allclose(out["Cr_map"].ravel(), cr_true, rtol=1e-4)
        np.testing.assert_allclose(
            out["NAA_Cr_ratio"].ravel(), naa_true / cr_true, rtol=1e-4,
        )

    def test_ppm_axis_echoed_in_result(self, mrsi_data):
        """Result dict must include the 'ppm_axis' key."""
        spec, ppm, mask = mrsi_data
        result = compute_metabolite_maps(spec, ppm, mask=mask, outdir="")
        assert "ppm_axis" in result
        np.testing.assert_array_equal(result["ppm_axis"], ppm)

    def test_output_spatial_shape(self, mrsi_data):
        """All map values must have shape (x, y, z) matching the input."""
        spec, ppm, mask = mrsi_data
        result = compute_metabolite_maps(spec, ppm, mask=mask, outdir="")
        for key, val in result.items():
            if key == "ppm_axis":
                continue
            assert val.shape == (4, 4, 2), \
                f"Map {key} has shape {val.shape}, expected (4, 4, 2)"


# ============================================================================
# TestMRSIResult
# ============================================================================

class TestMRSIResult:
    """Tests for the MRSIResult dataclass."""

    def _make_result(self) -> MRSIResult:
        nx, ny, nz = 4, 4, 2
        naa_cr = RNG.random((nx, ny, nz)).astype(np.float32)
        cho_cr = RNG.random((nx, ny, nz)).astype(np.float32)
        maps = {"NAA_map": naa_cr, "Cr_map": np.ones((nx, ny, nz), np.float32)}
        ppm = np.linspace(0.5, 5.5, 512)
        return MRSIResult(
            naa_cr_ratio=naa_cr,
            cho_cr_ratio=cho_cr,
            metabolite_maps=maps,
            ppm_axis=ppm,
        )

    def test_dataclass_instantiation(self):
        """MRSIResult should instantiate without errors."""
        result = self._make_result()
        assert result is not None
        assert hasattr(result, "naa_cr_ratio")
        assert hasattr(result, "cho_cr_ratio")
        assert hasattr(result, "metabolite_maps")
        assert hasattr(result, "ppm_axis")

    def test_ppm_axis_stored(self):
        """ppm_axis must be stored and retrievable as set."""
        ppm = np.linspace(0.5, 5.5, 256)
        result = MRSIResult(
            naa_cr_ratio=np.zeros((2, 2, 1)),
            cho_cr_ratio=np.zeros((2, 2, 1)),
            metabolite_maps={},
            ppm_axis=ppm,
        )
        np.testing.assert_array_equal(result.ppm_axis, ppm)

    def test_metabolite_maps_dict(self):
        """metabolite_maps must be a dict and contain inserted keys."""
        result = self._make_result()
        assert isinstance(result.metabolite_maps, dict)
        assert "NAA_map" in result.metabolite_maps
        assert "Cr_map" in result.metabolite_maps

    def test_shapes_consistent(self):
        """naa_cr_ratio and cho_cr_ratio must have the same shape."""
        result = self._make_result()
        assert result.naa_cr_ratio.shape == result.cho_cr_ratio.shape
