"""Tests for mri_suite.mapping.diffusion.dwi_mapping."""

from __future__ import annotations

import json

import ants
import numpy as np


def _make_nifti(arr, tmp_path, name="test.nii.gz"):
    path = str(tmp_path / name)
    ants.from_numpy(arr.astype(np.float32)).to_file(path)
    stem = name.split(".")[0]
    (tmp_path / f"{stem}.json").write_text(
        json.dumps(
            {
                "SeriesInstanceUID": "1.2.3.4.5",
                "SOPInstanceUID": "1.2.3.4.6",
                "SeriesDescription": "TEST",
            }
        )
    )
    return path


# ============================================================================
# DKI ground truth
# ============================================================================


class TestDKI:
    def test_dki_recovers_adc_and_kurtosis(self, tmp_path):
        from mri_suite.mapping.diffusion.dwi_mapping import calculate_dki

        b_vals = np.array([0.0, 500.0, 1000.0, 2000.0, 3000.0])
        true_adc = 0.8e-3
        true_K = 1.0
        # DKI signal: ln(S/S0) = -b*ADC + b²*ADC²*K/6
        s0 = 1000.0
        signal = s0 * np.exp(-b_vals * true_adc + b_vals**2 * true_adc**2 * true_K / 6.0)
        im_arr = np.tile(signal, (4, 4, 1, 1))
        path = _make_nifti(im_arr, tmp_path, "dki.nii.gz")

        out = calculate_dki(path, b_vals, outdir=str(tmp_path / "out"))

        adc_vals = out["adc"][out["adc"] > 0]
        K_vals = out["K"][out["adc"] > 0]
        assert np.allclose(adc_vals, true_adc, rtol=0.05), (
            f"DKI ADC error: {adc_vals.mean():.2e} vs {true_adc:.2e}"
        )
        assert np.allclose(K_vals, true_K, atol=0.15), (
            f"DKI K error: {K_vals.mean():.2f} vs {true_K:.2f}"
        )

    def test_dki_k_zero_gives_adc_only(self, tmp_path):
        """When K=0, DKI should recover the same ADC as mono-exponential."""
        from mri_suite.mapping.diffusion.dwi_mapping import calculate_adc, calculate_dki

        b_vals = np.array([0.0, 500.0, 1000.0, 2000.0])
        true_adc = 0.7e-3
        signal = 800.0 * np.exp(-b_vals * true_adc)
        im_arr = np.tile(signal, (3, 3, 1, 1))

        path = _make_nifti(im_arr, tmp_path, "dki0.nii.gz")
        out_dki = calculate_dki(path, b_vals, outdir=str(tmp_path / "dki"))
        out_adc = calculate_adc(path, b_vals, outdir=str(tmp_path / "adc"))

        adc_dki = out_dki["adc"][out_dki["adc"] > 0].mean()
        adc_adc = out_adc["adc"][out_adc["adc"] > 0].mean()
        assert abs(adc_dki - adc_adc) / adc_adc < 0.05
