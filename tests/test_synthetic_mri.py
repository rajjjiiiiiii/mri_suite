"""Tests for mri_suite.simulation.synthetic_mri."""

from __future__ import annotations

from pathlib import Path

import ants
import numpy as np
import pytest

# ============================================================================
# Synthetic MRI ground truth
# ============================================================================


class TestSyntheticMRI:
    def _make_uniform_maps(self, T1=1000.0, T2=80.0, PD=1000.0, shape=(4, 4, 2)):
        """Return uniform (T1, T2, PD) arrays."""
        return (
            np.full(shape, T1, dtype=np.float32),
            np.full(shape, T2, dtype=np.float32),
            np.full(shape, PD, dtype=np.float32),
        )

    def _make_syn(self, T1=1000.0, T2=80.0, PD=1000.0):
        from mri_suite.simulation.synthetic_mri import SyntheticMRI

        T1m, T2m, PDm = self._make_uniform_maps(T1, T2, PD)
        return SyntheticMRI(T1=T1m, T2=T2m, PD=PDm)

    def test_se_signal_formula(self):
        """SE signal should match PD*(1-exp(-TR/T1))*exp(-TE/T2) exactly."""
        T1, T2, PD = 1000.0, 80.0, 1000.0
        TR, TE = 5000.0, 10.0
        syn = self._make_syn(T1, T2, PD)
        img = syn.synthesise("SE", TR=TR, TE=TE, normalise=False)

        expected = PD * (1 - np.exp(-TR / T1)) * np.exp(-TE / T2)
        assert np.allclose(img, expected, rtol=1e-5), (
            f"SE signal error: {img.mean():.2f} vs {expected:.2f}"
        )

    def test_ir_nulls_target_at_ti_null(self):
        """IR signal should be near zero at T1_null when TI = T1*ln(2)."""
        T1, T2, PD = 1000.0, 80.0, 1000.0
        syn = self._make_syn(T1, T2, PD)

        TI_null = T1 * np.log(2.0)
        img = syn.synthesise("IR", TR=10000.0, TE=10.0, TI=TI_null, normalise=False)
        # Signal should be very close to zero at null point
        assert img.mean() < PD * 0.01, f"IR not nulled: mean signal = {img.mean():.1f}"

    def test_flair_csf_nulled(self):
        """FLAIR auto-TI should suppress CSF (T1~4500ms) relative to WM."""
        from mri_suite.simulation.synthetic_mri import TISSUE_RELAXATION, SyntheticMRI

        T1_csf, T2_csf = TISSUE_RELAXATION["CSF"]
        T1_wm, T2_wm = TISSUE_RELAXATION["WhiteMatter"]

        csf_T1 = np.full((3, 3, 1), T1_csf, dtype=np.float32)
        csf_T2 = np.full((3, 3, 1), T2_csf, dtype=np.float32)
        wm_T1 = np.full((3, 3, 1), T1_wm, dtype=np.float32)
        wm_T2 = np.full((3, 3, 1), T2_wm, dtype=np.float32)
        PD = np.full((3, 3, 1), 1000.0, dtype=np.float32)

        syn_csf = SyntheticMRI(T1=csf_T1, T2=csf_T2, PD=PD)
        syn_wm = SyntheticMRI(T1=wm_T1, T2=wm_T2, PD=PD)

        flair_csf = syn_csf.synthesise("FLAIR", TR=9000.0, TE=90.0, normalise=False)
        flair_wm = syn_wm.synthesise("FLAIR", TR=9000.0, TE=90.0, normalise=False)

        # CSF should be suppressed relative to WM
        assert flair_csf.mean() < flair_wm.mean() * 0.3, (
            f"FLAIR CSF not suppressed: CSF={flair_csf.mean():.1f}, WM={flair_wm.mean():.1f}"
        )

    def test_gre_ernst_angle_maximises_signal(self):
        """GRE signal should peak at the Ernst angle: cos(FA_Ernst) = exp(-TR/T1)."""
        T1, T2, PD = 1000.0, 50.0, 1000.0
        TR, TE = 100.0, 5.0
        syn = self._make_syn(T1, T2, PD)

        # Ernst angle for T1=1000, TR=100
        fa_ernst = np.degrees(np.arccos(np.exp(-TR / T1)))

        signals = {}
        for fa in [5, 10, 20, fa_ernst, 40, 60, 90]:
            img = syn.synthesise("GRE", TR=TR, TE=TE, FA=fa, normalise=False)
            signals[fa] = float(img.mean())

        # Signal at Ernst angle should be maximum (within ±5°)
        fa_max = max(signals, key=signals.get)
        assert abs(fa_max - fa_ernst) < 10.0, (
            f"Peak signal at FA={fa_max:.1f}°, expected Ernst angle={fa_ernst:.1f}°"
        )

    def test_t1_contrast_ordering(self):
        """T1w (short TR) should rank WM > GM > CSF by signal intensity."""
        from mri_suite.simulation.synthetic_mri import TISSUE_RELAXATION, SyntheticMRI

        tissues = {
            "WM": TISSUE_RELAXATION["WhiteMatter"],
            "GM": TISSUE_RELAXATION["GrayMatter"],
            "CSF": TISSUE_RELAXATION["CSF"],
        }
        signals = {}
        for name, (T1, T2) in tissues.items():
            syn = SyntheticMRI(
                T1=np.full((2, 2, 1), T1, dtype=np.float32),
                T2=np.full((2, 2, 1), T2, dtype=np.float32),
                PD=np.full((2, 2, 1), 1000.0, dtype=np.float32),
            )
            img = syn.synthesise("SE", TR=600.0, TE=10.0, normalise=False)
            signals[name] = float(img.mean())

        assert signals["WM"] > signals["GM"] > signals["CSF"], (
            f"T1w contrast order wrong: {signals}"
        )

    def test_t2_contrast_ordering(self):
        """T2w (long TE) should rank CSF > GM ≈ WM by signal intensity."""
        from mri_suite.simulation.synthetic_mri import TISSUE_RELAXATION, SyntheticMRI

        tissues = {
            "WM": TISSUE_RELAXATION["WhiteMatter"],
            "GM": TISSUE_RELAXATION["GrayMatter"],
            "CSF": TISSUE_RELAXATION["CSF"],
        }
        signals = {}
        for name, (T1, T2) in tissues.items():
            syn = SyntheticMRI(
                T1=np.full((2, 2, 1), T1, dtype=np.float32),
                T2=np.full((2, 2, 1), T2, dtype=np.float32),
                PD=np.full((2, 2, 1), 1000.0, dtype=np.float32),
            )
            img = syn.synthesise("SE", TR=5000.0, TE=90.0, normalise=False)
            signals[name] = float(img.mean())

        assert signals["CSF"] > signals["GM"], f"T2w: CSF should be brighter than GM: {signals}"
        assert signals["CSF"] > signals["WM"], f"T2w: CSF should be brighter than WM: {signals}"

    def test_null_ti_csf(self):
        """null_ti('CSF') should give TI ≈ T1_csf * ln(2) for long TR."""
        from mri_suite.simulation.synthetic_mri import TISSUE_RELAXATION, SyntheticMRI

        T1_csf = TISSUE_RELAXATION["CSF"][0]
        syn = SyntheticMRI(
            T1=np.ones((2, 2, 1), dtype=np.float32) * T1_csf,
            T2=np.ones((2, 2, 1), dtype=np.float32) * 2000.0,
            PD=np.ones((2, 2, 1), dtype=np.float32) * 1000.0,
        )
        TI_null = syn.null_ti("CSF", TR=50000.0)  # very long TR → TI ≈ T1*ln(2)
        expected = T1_csf * np.log(2.0)
        assert abs(TI_null - expected) / expected < 0.01, (
            f"null_ti error: {TI_null:.1f} vs {expected:.1f}"
        )

    def test_write_standard_contrasts(self, tmp_path):
        """write_standard_contrasts should produce at least 5 files."""
        import warnings

        from mri_suite.simulation.synthetic_mri import SyntheticMRI

        syn = SyntheticMRI(
            T1=np.full((4, 4, 2), 1000.0, dtype=np.float32),
            T2=np.full((4, 4, 2), 80.0, dtype=np.float32),
            PD=np.full((4, 4, 2), 1000.0, dtype=np.float32),
        )
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            out = syn.write_standard_contrasts(str(tmp_path), subject_id="01")

        # DWI will be skipped (no ADC); others should be written
        assert len(out) >= 5, f"Expected ≥5 outputs, got {len(out)}: {list(out)}"
        for name, path in out.items():
            assert Path(path).exists(), f"{name} not written: {path}"
            jp = Path(path).with_suffix("").with_suffix(".json")
            assert jp.exists(), f"JSON sidecar missing for {name}"

    def test_from_maps_nifti(self, tmp_path):
        """from_maps should load NIfTIs and build a valid SyntheticMRI."""
        from mri_suite.simulation.synthetic_mri import SyntheticMRI

        T1m = np.full((4, 4, 2), 1000.0, dtype=np.float32)
        T2m = np.full((4, 4, 2), 80.0, dtype=np.float32)
        PDm = np.full((4, 4, 2), 1000.0, dtype=np.float32)

        t1p = str(tmp_path / "T1.nii.gz")
        t2p = str(tmp_path / "T2.nii.gz")
        pdp = str(tmp_path / "PD.nii.gz")
        for arr, path in [(T1m, t1p), (T2m, t2p), (PDm, pdp)]:
            ants.from_numpy(arr).to_file(path)

        syn = SyntheticMRI.from_maps(t1p, t2p, pdp)
        assert syn.T1.shape == (4, 4, 2)
        assert np.allclose(syn.T1, 1000.0)
        assert "t1_source" in syn.meta


# --- T1 from magnitude inversion recovery ------------------------------------


def _ir_se_signals(t1, tis, t2=60.0, tr=8000.0, pd=1000.0):
    """Textbook signals of two spin echoes and one inversion recovery per TI."""
    acq = [{"TE": 20.0, "TR": tr, "TI": -1.0}, {"TE": 80.0, "TR": tr, "TI": -1.0}]
    acq += [{"TE": 20.0, "TR": tr, "TI": ti} for ti in tis]
    signal = []
    for p in acq:
        s = pd * np.exp(-p["TE"] / t2)
        if p["TI"] > 0:
            s *= abs(1 - 2 * np.exp(-p["TI"] / t1) + np.exp(-tr / t1))
        else:
            s *= 1 - np.exp(-tr / t1)
        signal.append(s)
    return np.array(signal), acq


@pytest.mark.parametrize(
    "tis",
    [
        (300.0, 900.0, 2500.0),  # was about 1280 ms for every T1 above 1400 ms
        (300.0, 2500.0, 4000.0),
        (100.0, 400.0, 900.0, 2000.0, 4000.0),
        (400.0, 1200.0),  # two TIs: the spin echoes choose between exact solutions
    ],
)
@pytest.mark.parametrize("t1", [250.0, 500.0, 900.0, 1300.0, 1400.0, 2200.0, 3000.0, 4200.0])
def test_t1_does_not_depend_on_where_the_null_falls(t1, tis):
    from mri_suite.simulation.synthetic_mri import _fit_t1_t2_pd_pixel

    signal, acq = _ir_se_signals(t1, tis)
    got_t1, got_t2, _ = _fit_t1_t2_pd_pixel(signal, acq)
    assert got_t1 == pytest.approx(t1, rel=0.01)
    assert got_t2 == pytest.approx(60.0, rel=0.01)


def test_t1_with_noise_is_within_a_few_percent():
    from mri_suite.simulation.synthetic_mri import _fit_t1_t2_pd_pixel

    rng = np.random.default_rng(0)
    truth = rng.uniform(400, 4000, 150)
    got = []
    for t1 in truth:
        signal, acq = _ir_se_signals(t1, (300.0, 900.0, 2500.0))
        noisy = np.abs(signal + rng.normal(0, 7.0, signal.size))  # SNR about 100
        got.append(_fit_t1_t2_pd_pixel(noisy, acq)[0])
    err = np.abs(np.array(got) / truth - 1)
    assert np.median(err) < 0.02
    assert np.mean(err > 0.1) < 0.05


def test_ir_t1_fit_returns_none_when_it_cannot_fit(monkeypatch):
    from mri_suite.simulation import synthetic_mri as sm

    ti, tr = np.array([300.0, 900.0, 2500.0]), np.full(3, 8000.0)
    assert sm._fit_ir_t1(ti, tr, np.array([1.0, np.nan, 2.0]), 1.0) is None

    def fail(*args, **kwargs):
        raise RuntimeError("no convergence")

    monkeypatch.setattr(sm, "curve_fit", fail)
    assert sm._fit_ir_t1(ti, tr, np.array([1.0, 2.0, 3.0]), 1.0) is None
