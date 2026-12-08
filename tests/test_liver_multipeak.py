"""
Liver multi-peak fat model: compute_pdff_dixon(fat_model="multi_peak") and the
Hamilton 2011 liver fat spectrum (FAT_PEAKS_LIVER).

Ground truth: signals simulated from the published spectrum (Hamilton et al.,
NMR Biomed 2011;24:784, Table 3), with R2* decay, a field offset and a receive
phase, then fitted.
"""
from __future__ import annotations

import numpy as np
import pytest

from mri_suite.mapping.body import pdff_mapping as P
from mri_suite.mapping.body.liver_mapping import compute_pdff_dixon

TE_MS = [1.2, 2.2, 3.2, 4.2, 5.2, 6.2]

# Hamilton 2011 Table 3: (% of total fat signal, observed ppm)
HAMILTON_TABLE3 = [(8.8, 0.90), (70.0, 1.30), (12.0, 2.10), (0.6, 2.75), (3.9, 4.20), (4.7, 5.30)]


def _simulate(pdff, b0=3.0, r2=50.0, f_hz=20.0, sigma=0.0, seed=0, shape=(6, 6, 2)):
    te = np.asarray(TE_MS) / 1000
    psi = P._fat_phasor(te, P.FAT_PEAKS_LIVER, b0)
    s = ((1 - pdff) + pdff * psi) * np.exp((-r2 + 2j * np.pi * f_hz) * te) * np.exp(0.4j)
    s = np.broadcast_to(1000 * s, (*shape, te.size)).copy()
    if sigma:
        rng = np.random.default_rng(seed)
        s = s + sigma * (rng.standard_normal(s.shape) + 1j * rng.standard_normal(s.shape))
    return s


def test_fat_peaks_liver_matches_hamilton_table3():
    hz_per_ppm = 42.577 * 3.0
    amps = [a for a, _ in P.FAT_PEAKS_LIVER]
    assert sum(amps) == pytest.approx(1.0, abs=1e-9)
    for (amp, hz), (pct, ppm) in zip(P.FAT_PEAKS_LIVER, HAMILTON_TABLE3):
        assert amp == pytest.approx(pct / 100, abs=1e-9)
        assert hz / hz_per_ppm == pytest.approx(ppm - 4.70, abs=1e-9)


def test_fat_peaks_7_is_deprecated_alias():
    with pytest.warns(DeprecationWarning, match="FAT_PEAKS_LIVER"):
        old = P.FAT_PEAKS_7
    assert old == P.FAT_PEAKS_LIVER


@pytest.mark.parametrize("pdff", [0.05, 0.2, 0.4, 0.8])
def test_multi_peak_complex_recovers_pdff(pdff):
    out = compute_pdff_dixon(_simulate(pdff), TE_MS, fat_model="multi_peak", outdir="")
    np.testing.assert_allclose(out["pdff_map"], pdff, atol=1e-3)
    np.testing.assert_allclose(out["r2star_map"], 50.0, atol=0.5)
    np.testing.assert_allclose(out["field_map_hz"], 20.0, atol=0.5)


def test_multi_peak_complex_at_1_5t_and_with_noise():
    out = compute_pdff_dixon(_simulate(0.2, b0=1.5), TE_MS, b0_T=1.5,
                             fat_model="multi_peak", outdir="")
    np.testing.assert_allclose(out["pdff_map"], 0.2, atol=1e-3)
    noisy = _simulate(0.2, sigma=10.0, seed=3)        # SNR 100 at TE 0
    out = compute_pdff_dixon(noisy, TE_MS, fat_model="multi_peak", outdir="")
    assert abs(np.median(out["pdff_map"]) - 0.2) < 0.01


@pytest.mark.parametrize("pdff", [0.05, 0.2, 0.4])
def test_multi_peak_magnitude_recovers_pdff_below_half(pdff):
    out = compute_pdff_dixon(np.abs(_simulate(pdff)), TE_MS, fat_model="multi_peak", outdir="")
    np.testing.assert_allclose(out["pdff_map"], pdff, atol=1e-3)
    assert np.all(out["field_map_hz"] == 0)


def test_single_peak_underestimates_real_liver_fat():
    data = _simulate(0.4)
    single = compute_pdff_dixon(data, TE_MS, outdir="")["pdff_map"].mean()
    multi = compute_pdff_dixon(data, TE_MS, fat_model="multi_peak", outdir="")["pdff_map"].mean()
    assert single < 0.35 and abs(multi - 0.4) < 1e-3


def test_custom_spectrum_and_mask():
    mask = np.zeros((6, 6, 2), dtype=bool)
    mask[1:4, 1:4] = True
    out = compute_pdff_dixon(_simulate(0.3), TE_MS, fat_model=list(P.FAT_PEAKS_LIVER),
                             mask=mask, outdir="")
    np.testing.assert_allclose(out["pdff_map"][mask], 0.3, atol=1e-3)
    assert np.all(out["pdff_map"][~mask] == 0)


def test_bad_fat_model_rejected():
    with pytest.raises(ValueError, match="fat_model"):
        compute_pdff_dixon(_simulate(0.2), TE_MS, fat_model="seven_peak", outdir="")
    with pytest.raises(ValueError):
        compute_pdff_dixon(_simulate(0.2), TE_MS, fat_model=[(-1.0, -400.0)], outdir="")


def test_multi_peak_magnitude_needs_three_echoes():
    data = np.abs(_simulate(0.2))[..., :2]
    with pytest.raises(ValueError, match="3 echoes"):
        compute_pdff_dixon(data, TE_MS[:2], fat_model="multi_peak", outdir="")


def test_multi_peak_writes_maps(tmp_path):
    compute_pdff_dixon(_simulate(0.2), TE_MS, fat_model="multi_peak", outdir=str(tmp_path))
    assert (tmp_path / "pdff_map.nii.gz").exists()
    assert (tmp_path / "field_map_hz.nii.gz").exists()
