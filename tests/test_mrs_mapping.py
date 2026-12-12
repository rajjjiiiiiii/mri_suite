"""Tests for mri_suite.mapping.spectroscopy.mrs_mapping."""

from __future__ import annotations

import numpy as np

# ============================================================================
# MRS ground truth
# ============================================================================

class TestMRS:

    def test_synthetic_basis_fitting(self):
        from mri_suite.mapping.spectroscopy.mrs_mapping import fit_mrs_spectrum

        sw_hz = 2000.0
        N     = 1024
        t     = np.arange(N) / sw_hz
        sf    = 127.74e6   # 3T

        # Build a synthetic FID with known NAA:Cr:Cho = 2:1:0.5
        known = {"NAA": 2.0, "Cr": 1.0, "Cho": 0.5}
        fid   = np.zeros(N, dtype=complex)
        peak_ppm = {"NAA": 2.01, "Cr": 3.03, "Cho": 3.20}
        lw_hz = 5.0
        for met, amp in known.items():
            freq_hz = (peak_ppm[met] - 4.7) * sf / 1e6
            fid    += amp * np.exp(2j * np.pi * freq_hz * t) * np.exp(-np.pi * lw_hz * t)

        result = fit_mrs_spectrum(fid, header={"sw_hz": sw_hz, "B0_T": 3.0})
        conc   = result["concentrations"]

        # Check relative ratios (absolute scales are arbitrary)
        assert conc["NAA"] > conc["Cr"] > conc["Cho"], \
            f"Ratio order wrong: {conc}"

    def test_ratios_computed(self):
        from mri_suite.mapping.spectroscopy.mrs_mapping import fit_mrs_spectrum

        sw_hz = 2000.0
        N = 512
        t = np.arange(N) / sw_hz
        sf = 127.74e6

        fid = np.zeros(N, dtype=complex)
        for ppm, amp in [(2.01, 2.0), (3.03, 1.0), (3.20, 0.5)]:
            freq_hz = (ppm - 4.7) * sf / 1e6
            fid += amp * np.exp(2j * np.pi * freq_hz * t) * np.exp(-np.pi * 5.0 * t)

        result = fit_mrs_spectrum(fid, header={"sw_hz": sw_hz, "B0_T": 3.0})
        assert "NAA/Cr" in result["ratios"]
        assert np.isfinite(result["ratios"]["NAA/Cr"])
