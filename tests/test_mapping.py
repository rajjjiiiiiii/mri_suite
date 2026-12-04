"""
Smoke tests for mri-mapping modules.
Run with:  uv run pytest
"""

import numpy as np
import pytest

# ============================================================================
# Helpers — synthetic data generators
# ============================================================================

def _make_ir4_signal(ti, a=1000, b=2.0, c=10, t1=800):
    return np.abs(a * (1 - b * np.exp(-ti / t1))) + c


def _make_t2se_signal(te, m0=1000, t2=80):
    return m0 * np.exp(-te / t2)


def _make_adc_signal(b_vals, s0=1000, adc=0.8e-3):
    return s0 * np.exp(-b_vals * adc)


def _make_ivim_signal(b_vals, s0=1000, f=0.15, D=0.8e-3, Ds=15e-3):
    return s0 * (f * np.exp(-b_vals * (D + Ds)) + (1 - f) * np.exp(-b_vals * D))


def _make_mock_nifti(arr, tmp_path, name="test.nii.gz"):
    """Write a numpy array as a NIfTI + JSON sidecar using antspyx."""
    import json

    import ants
    path = str(tmp_path / name)
    ants.from_numpy(arr.astype(np.float32)).to_file(path)
    stem = name.split(".")[0]
    json_path = tmp_path / f"{stem}.json"
    json_path.write_text(json.dumps({
        "SeriesInstanceUID": "1.2.3.4.5",
        "SOPInstanceUID":    "1.2.3.4.6",
        "SeriesDescription": "TEST",
    }))
    return path


# ============================================================================
# T1 / T2 — t1_t2_mapping
# ============================================================================

class TestT1Mapping:

    def test_ir4_synthetic(self, tmp_path):
        """IR-4param fit on noise-free synthetic data should recover T1."""
        from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t1

        ti = np.array([100., 300., 600., 1000., 1500., 2000., 3000.])
        nx, ny, nz = 4, 4, 1
        true_t1 = 800.0

        signal = _make_ir4_signal(ti)
        im_arr = np.tile(signal, (nx, ny, nz, 1))
        path   = _make_mock_nifti(im_arr, tmp_path, "ir4.nii.gz")

        out = calculate_t1(path, "ir4", {"ti": ti},
                           outdir=str(tmp_path / "ir4_out"))

        t1_vals = out["t1"][out["t1"] > 0]
        assert len(t1_vals) > 0, "No valid T1 values fitted"
        assert np.allclose(t1_vals, true_t1, rtol=0.05), (
            f"T1 error too large: mean={t1_vals.mean():.1f} ms, expected {true_t1} ms"
        )

    def test_ir2_synthetic(self, tmp_path):
        from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t1

        ti = np.array([100., 500., 1000., 2000., 3000.])
        signal = np.abs(1000.0 * (1 - 2 * np.exp(-ti / 900.0)))
        im_arr = np.tile(signal, (3, 3, 1, 1))
        path   = _make_mock_nifti(im_arr, tmp_path, "ir2.nii.gz")

        out = calculate_t1(path, "ir2", {"ti": ti},
                           outdir=str(tmp_path / "ir2_out"))
        assert out["t1"].shape == (3, 3, 1)
        assert out["t1"].max() > 0

    def test_sr_synthetic(self, tmp_path):
        from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t1

        ts     = np.array([200., 500., 1000., 2000., 4000.])
        signal = 800.0 * (1 - np.exp(-ts / 1200.0))
        im_arr = np.tile(signal, (3, 3, 1, 1))
        path   = _make_mock_nifti(im_arr, tmp_path, "sr.nii.gz")

        out = calculate_t1(path, "sr", {"ts": ts},
                           outdir=str(tmp_path / "sr_out"))
        assert out["t1"].max() > 0

    def test_unknown_model_raises(self, tmp_path):


        from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t1
        arr  = np.ones((2, 2, 1, 3), dtype=np.float32)
        path = _make_mock_nifti(arr, tmp_path, "dummy.nii.gz")
        with pytest.raises(ValueError, match="Unknown T1 model"):
            calculate_t1(path, "xyz", {"ti": [100, 500, 1000]},
                         outdir=str(tmp_path))


class TestT2Mapping:

    def test_t2se_synthetic(self, tmp_path):
        from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t2

        te      = np.array([10., 30., 60., 90., 120., 150.])
        true_t2 = 80.0
        signal  = _make_t2se_signal(te, t2=true_t2)
        im_arr  = np.tile(signal, (4, 4, 1, 1))
        path    = _make_mock_nifti(im_arr, tmp_path, "t2se.nii.gz")

        out = calculate_t2(path, "t2se", {"te": te},
                           outdir=str(tmp_path / "t2se_out"))

        t2_vals = out["t2"][out["t2"] > 0]
        assert np.allclose(t2_vals, true_t2, rtol=0.05), (
            f"T2 error: mean={t2_vals.mean():.1f} ms, expected {true_t2} ms"
        )

    def test_t2star_synthetic(self, tmp_path):
        from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t2

        te     = np.array([3., 9., 18., 30., 45.])
        signal = 900.0 * np.exp(-te / 35.0) + 5.0
        im_arr = np.tile(signal, (3, 3, 1, 1))
        path   = _make_mock_nifti(im_arr, tmp_path, "t2s.nii.gz")

        out = calculate_t2(path, "t2s", {"te": te},
                           outdir=str(tmp_path / "t2s_out"))
        assert out["t2"].max() > 0

    def test_t2me_nnls(self, tmp_path):
        from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t2

        te     = np.arange(10, 330, 10, dtype=float)
        signal = _make_t2se_signal(te, t2=80)
        im_arr = np.tile(signal, (3, 3, 1, 1))
        path   = _make_mock_nifti(im_arr, tmp_path, "t2me.nii.gz")

        out = calculate_t2(path, "t2me",
                           {"te": te,
                            "t2_grid": np.logspace(np.log10(1), np.log10(2000), 30)},
                           outdir=str(tmp_path / "t2me_out"))
        assert "mwf"  in out
        assert "iewf" in out
        assert out["t2"].max() > 0

    def test_unknown_t2_model_raises(self, tmp_path):
        from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t2
        arr  = np.ones((2, 2, 1, 3), dtype=np.float32)
        path = _make_mock_nifti(arr, tmp_path, "dummy2.nii.gz")
        with pytest.raises(ValueError, match="Unknown T2 model"):
            calculate_t2(path, "nope", {"te": [10, 30, 60]},
                         outdir=str(tmp_path))


# ============================================================================
# DWI — dwi_mapping
# ============================================================================

class TestDWIMapping:

    def test_adc_synthetic(self, tmp_path):
        from mri_suite.mapping.diffusion.dwi_mapping import calculate_adc

        b_vals   = np.array([0., 500., 1000.])
        true_adc = 0.8e-3
        signal   = _make_adc_signal(b_vals, adc=true_adc)
        im_arr   = np.tile(signal, (4, 4, 1, 1))
        path     = _make_mock_nifti(im_arr, tmp_path, "adc.nii.gz")

        out = calculate_adc(path, b_vals, outdir=str(tmp_path / "adc_out"))

        adc_vals = out["adc"][out["adc"] > 0]
        assert np.allclose(adc_vals, true_adc, rtol=0.05), (
            f"ADC error: mean={adc_vals.mean():.2e}, expected {true_adc:.2e}"
        )

    def test_ivim_synthetic(self, tmp_path):
        from mri_suite.mapping.diffusion.dwi_mapping import calculate_ivim

        b_vals = np.array([0., 10., 20., 50., 100., 200., 400., 800., 1000.])
        signal = _make_ivim_signal(b_vals)
        im_arr = np.tile(signal, (3, 3, 1, 1))
        path   = _make_mock_nifti(im_arr, tmp_path, "ivim.nii.gz")

        out = calculate_ivim(path, b_vals,
                             ivim_split_b=200,
                             outdir=str(tmp_path / "ivim_out"))
        assert out["D"].max()     > 0
        assert out["D_star"].max() > 0
        assert out["f"].max()     > 0

    def test_dti_synthetic(self, tmp_path):
        from mri_suite.mapping.diffusion.dwi_mapping import calculate_dti

        rng    = np.random.default_rng(42)
        n_dirs = 30
        b0s    = 6

        # Random unit gradient directions
        dirs   = rng.standard_normal((n_dirs, 3))
        dirs  /= np.linalg.norm(dirs, axis=1, keepdims=True)
        b_vecs = np.vstack([np.zeros((b0s, 3)), dirs])
        b_vals = np.concatenate([np.zeros(b0s), np.full(n_dirs, 1000.0)])

        # Simple isotropic tensor: D = ADC·I
        adc    = 0.8e-3
        signal = np.exp(-b_vals * adc)
        signal[:b0s] = 1.0
        im_arr = np.tile(signal, (3, 3, 1, 1))
        path   = _make_mock_nifti(im_arr, tmp_path, "dti.nii.gz")

        out = calculate_dti(path, b_vals, b_vecs,
                            outdir=str(tmp_path / "dti_out"))

        md_vals = out["MD"][out["MD"] > 0]
        assert np.allclose(md_vals, adc, rtol=0.10), (
            f"MD error: mean={md_vals.mean():.2e}, expected {adc:.2e}"
        )
        fa_vals = out["FA"][out["MD"] > 0]
        # Isotropic tensor → FA should be near 0
        assert fa_vals.mean() < 0.15, (
            f"FA for isotropic tensor should be ~0, got {fa_vals.mean():.3f}"
        )

    def test_dti_too_few_volumes_raises(self, tmp_path):
        from mri_suite.mapping.diffusion.dwi_mapping import calculate_dti

        b_vals = np.array([0., 1000., 1000., 1000.])
        b_vecs = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], dtype=float)
        im_arr = np.ones((2, 2, 1, 4), dtype=np.float32)
        path   = _make_mock_nifti(im_arr, tmp_path, "dti_short.nii.gz")

        with pytest.raises(AssertionError, match="at least 7 volumes"):
            calculate_dti(path, b_vals, b_vecs, outdir=str(tmp_path))


# ============================================================================
# NODDI — noddi_mapping
# ============================================================================

class TestNODDI:

    @pytest.fixture(scope="class")
    def noddi_protocol(self):
        """Minimal multi-shell protocol for NODDI tests."""
        rng    = np.random.default_rng(0)
        n_dirs = 15
        dirs   = rng.standard_normal((n_dirs * 2, 3))
        dirs  /= np.linalg.norm(dirs, axis=1, keepdims=True)

        b_vecs = np.vstack([
            np.zeros((3, 3)),              # b=0
            dirs[:n_dirs],                 # shell 1: b=1000
            dirs[n_dirs:],                 # shell 2: b=2000
        ])
        b_vals = np.concatenate([
            np.zeros(3),
            np.full(n_dirs, 1000.0),
            np.full(n_dirs, 2000.0),
        ])
        return b_vals, b_vecs

    def test_dictionary_builds(self, noddi_protocol):
        from mri_suite.mapping.diffusion.noddi_mapping import NODDIModel

        b_vals, b_vecs = noddi_protocol
        model = NODDIModel(n_odi=5, n_ficvf=5)
        model.build(b_vals, b_vecs, verbose=False)

        assert model.dictionary.shape == (len(b_vals), 25)
        assert model._built

    def test_single_shell_raises(self, tmp_path):
        import numpy as np

        from mri_suite.mapping.diffusion.noddi_mapping import calculate_noddi

        b_vals = np.array([0., 0., 1000., 1000., 1000.])
        b_vecs = np.zeros((5, 3))
        b_vecs[2:] = np.array([[1,0,0],[0,1,0],[0,0,1]])
        im_arr = np.ones((2, 2, 1, 5), dtype=np.float32)
        path   = _make_mock_nifti(im_arr, tmp_path, "noddi_ss.nii.gz")

        with pytest.raises(ValueError, match="Multi-shell"):
            calculate_noddi(path, b_vals, b_vecs,
                            outdir=str(tmp_path))

    def test_noddi_output_keys(self, tmp_path, noddi_protocol):
        from mri_suite.mapping.diffusion.noddi_mapping import NODDIModel, calculate_noddi

        b_vals, b_vecs = noddi_protocol
        model = NODDIModel(n_odi=4, n_ficvf=4)
        model.build(b_vals, b_vecs, verbose=False)

        # Flat synthetic signal (all ones — just checks pipeline runs)
        im_arr = np.ones((3, 3, 1, len(b_vals)), dtype=np.float32)
        path   = _make_mock_nifti(im_arr, tmp_path, "noddi.nii.gz")

        out = calculate_noddi(path, b_vals, b_vecs, model=model,
                              outdir=str(tmp_path / "noddi_out"),
                              verbose=False)

        for key in ("ficvf", "ODI", "fiso", "noddi_msk"):
            assert key in out, f"Missing key: {key}"
            assert out[key].shape == (3, 3, 1)
