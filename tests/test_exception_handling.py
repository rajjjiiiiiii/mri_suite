"""Failed fits stay visible: NaN (or 0) in the result and one logged warning."""

from __future__ import annotations

import json
import logging

import ants
import numpy as np
import pytest


def _nifti(arr, tmp_path, name):
    path = str(tmp_path / name)
    ants.from_numpy(np.asarray(arr, dtype=np.float32)).to_file(path)
    stem = name.split(".")[0]
    (tmp_path / f"{stem}.json").write_text(
        json.dumps({"SeriesInstanceUID": "1.2.3", "SOPInstanceUID": "1.2.4"})
    )
    return path


# --- DCE fit ---------------------------------------------------------------


def test_dce_fit_failure_is_nan_and_warned(caplog):
    from mri_suite.dce.fitting import fit
    from mri_suite.dce.models import MODEL_TOFTS, tofts

    t = np.linspace(0, 5, 40)
    cp = 5.0 * t * np.exp(-1.2 * t)
    good = tofts(t, cp, Kt=0.15, ve=0.3)
    ct = np.stack([good, good * 1.1, np.full_like(good, np.nan)])
    with caplog.at_level(logging.WARNING, logger="mri_suite.dce.fitting"):
        maps, _ = fit(MODEL_TOFTS, t, cp, ct, n_jobs=1)
    assert np.isnan(maps["Kt"][2])
    assert np.isfinite(maps["Kt"][:2]).all()
    assert any("1 of 3 voxels did not converge" in m for m in caplog.messages)


# --- VFA T1 ----------------------------------------------------------------


def test_vfa_failure_is_nan_and_warned(caplog):
    from mri_suite.dce.t1 import calculate_t1_from_vfa

    angles = np.array([2.0, 5.0, 10.0, 15.0])
    tr, t1 = 5.0, 1000.0
    e1 = np.exp(-tr / t1)
    a = np.deg2rad(angles)
    sig = 1000.0 * (1 - e1) * np.sin(a) / (1 - e1 * np.cos(a))
    im = np.tile(sig, (2, 2, 1, 1)).astype(float)
    im[0, 0, 0, 1] = np.nan  # one bad echo: not skipped, cannot be fitted
    with caplog.at_level(logging.WARNING, logger="mri_suite.dce.t1"):
        r10, _ = calculate_t1_from_vfa(im, angles, tr)
    assert np.isnan(r10[0, 0, 0])
    assert np.isfinite(r10[1, 1, 0])
    assert any("1 of 4 voxels failed" in m for m in caplog.messages)


# --- FWE-DTI ---------------------------------------------------------------


def _fwe_inputs(tmp_path):
    rng = np.random.default_rng(1)
    b_vals = np.array([0.0] + [1000.0] * 12)
    vecs = rng.normal(size=(13, 3))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs[0] = 0
    adc = np.einsum("ij,j,ij->i", vecs, [1.2e-3, 0.8e-3, 0.5e-3], vecs)
    sig = 1000.0 * np.exp(-b_vals * adc)
    path = _nifti(np.tile(sig, (2, 2, 1, 1)), tmp_path, "fwe.nii.gz")
    return path, b_vals, vecs, np.ones((2, 2, 1), bool)


def test_fwe_dti_failure_stays_zero_and_warned(tmp_path, caplog, monkeypatch):
    from mri_suite.mapping.diffusion.dwi_mapping import calculate_fwe_dti

    path, b_vals, vecs, mask = _fwe_inputs(tmp_path)
    real = np.linalg.eigvalsh
    calls = {"n": 0}

    def flaky(a):
        calls["n"] += 1
        if calls["n"] == 1:
            raise np.linalg.LinAlgError("Eigenvalues did not converge")
        return real(a)

    monkeypatch.setattr(np.linalg, "eigvalsh", flaky)
    with caplog.at_level(logging.WARNING, logger="mri_suite.mapping.diffusion.dwi_mapping"):
        out = calculate_fwe_dti(path, b_vals, vecs, outdir=str(tmp_path / "o"), mask=mask)
    assert out["MD"][0, 0, 0] == 0
    assert out["MD"][1, 1, 0] > 0
    assert any("failed for 1 of 4 voxels" in m for m in caplog.messages)


def test_fwe_dti_nan_voxel_does_not_inherit_a_neighbour_tensor(tmp_path, monkeypatch):
    from mri_suite.mapping.diffusion import dwi_mapping

    path, b_vals, vecs, mask = _fwe_inputs(tmp_path)
    real_read = ants.image_read

    def read_with_nan(p):
        img = real_read(p)
        arr = img.numpy()
        arr[1, 0, 0, :] = np.nan
        return ants.from_numpy(arr, spacing=img.spacing, origin=img.origin)

    monkeypatch.setattr(ants, "image_read", read_with_nan)
    out = dwi_mapping.calculate_fwe_dti(path, b_vals, vecs, outdir=str(tmp_path / "o"), mask=mask)
    assert out["MD"][1, 0, 0] == 0
    assert out["MD"][0, 0, 0] > 0


# --- save fallbacks --------------------------------------------------------


@pytest.mark.parametrize(
    ("module", "func"),
    [
        ("mri_suite.mapping.body.pdff_mapping", "_save"),
        ("mri_suite.mapping.body.liver_mapping", "_save_nifti"),
        ("mri_suite.mapping.body.cardiac_mapping", "_save_nifti"),
    ],
)
def test_save_failure_is_logged_not_raised(module, func, tmp_path, caplog):
    import importlib

    save = getattr(importlib.import_module(module), func)
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("a file where a directory is needed")
    with caplog.at_level(logging.WARNING, logger=module):
        save(np.zeros((2, 2, 2), np.float32), str(blocker), "map.nii.gz")
    assert any("Could not save map.nii.gz" in m for m in caplog.messages)


# --- other narrowed handlers ----------------------------------------------


def test_dicom_get_tag_returns_default_when_value_unreadable():
    from mri_suite.io.dicom_bridge import _get_tag

    class Broken:
        @property
        def EchoTime(self):
            raise ValueError("cannot convert")

    assert _get_tag(Broken(), "EchoTime", default=-1) == -1
    assert _get_tag({"EchoTime": 5}, "EchoTime") == 5


def test_feret_diameters_of_collinear_points():
    from mri_suite.clinical.intracranial_tumor import _feret_diameters

    ij = np.array([[0, 0], [1, 1], [2, 2], [3, 3]])
    span, width = _feret_diameters(ij, np.array([1.0, 1.0]))
    assert span == pytest.approx(np.hypot(3, 3) + 1.0)
    assert width == pytest.approx(1.0)


def test_cli_dti_unreadable_bvals_exits_with_message(tmp_path, capsys):
    import argparse

    from mri_suite.__main__ import _run_dti

    args = argparse.Namespace(
        input="x.nii.gz",
        bvals=str(tmp_path / "missing.bval"),
        bvecs=str(tmp_path / "missing.bvec"),
    )
    with pytest.raises(SystemExit) as exc:
        _run_dti(args)
    assert exc.value.code == 1
    assert "could not load bvals" in capsys.readouterr().err


def test_cli_dti_unreadable_bvecs_exits_with_message(tmp_path, capsys):
    import argparse

    from mri_suite.__main__ import _run_dti

    bvals = tmp_path / "a.bval"
    bvals.write_text("0 1000 1000")
    args = argparse.Namespace(
        input="x.nii.gz", bvals=str(bvals), bvecs=str(tmp_path / "missing.bvec")
    )
    with pytest.raises(SystemExit) as exc:
        _run_dti(args)
    assert exc.value.code == 1
    assert "could not load bvecs" in capsys.readouterr().err


# --- voxel-wise maps: failed fits are counted ------------------------------


def _fail_on_call(monkeypatch, module, name, n_fail, exc):
    """Make call number ``n_fail`` (from 0) of ``module.name`` raise ``exc``."""
    real, calls = getattr(module, name), iter(range(10**6))

    def fake(*args, **kwargs):
        if next(calls) == n_fail:
            raise exc("forced failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, fake)


def _failure_messages(caplog):
    return [m for m in caplog.messages if "no valid fit" in m]


def test_warn_failed_fits_counts_and_is_quiet_without_failures(caplog):
    from mri_suite.core.fitting import warn_failed_fits

    log = logging.getLogger("mri_suite.test")
    with caplog.at_level(logging.WARNING, logger="mri_suite.test"):
        assert warn_failed_fits(log, "X fit", [False, False], "they are 0") == 0
        assert warn_failed_fits(log, "X fit", np.array([], bool), "they are 0") == 0
        assert not caplog.messages
        assert warn_failed_fits(log, "X fit", [True, False, True], "they are 0") == 2
    assert caplog.messages == ["X fit: no valid fit in 2 of 3 voxels; they are 0."]


def test_cest_failure_is_nan_not_the_start_values(caplog):
    from mri_suite.mapping.exchange.cest_mapping import fit_lorentzian

    w = np.linspace(-5, 5, 31)
    z = np.tile(1 - 0.8 / (1 + w**2), (3, 1, 1, 1))
    good = fit_lorentzian(z[:1], w, n_jobs=1)
    assert not _failure_messages(caplog)
    z[1, 0, 0, 15] = np.nan
    out = fit_lorentzian(z, w, n_jobs=1)
    for key in ("amplitude_water", "amplitude_amide", "width_noe", "fit_residual"):
        assert np.isnan(out[key][1, 0, 0]), key
        assert out[key][0, 0, 0] == good[key][0, 0, 0], key
        assert np.isfinite(out[key][2, 0, 0]), key
    assert np.isnan(out["z_fit"][1]).all()
    assert len(_failure_messages(caplog)) == 1
    assert "1 of 3 voxels" in _failure_messages(caplog)[0]


@pytest.mark.parametrize("solver", ["scipy", "batched"])
def test_adc_and_ivim_count_voxels_without_a_fit(solver, tmp_path, caplog):
    from mri_suite.mapping.diffusion.dwi_mapping import calculate_adc, calculate_ivim

    b = np.array([0, 20, 50, 100, 200, 400, 800.0])
    sig = 1000 * (0.1 * np.exp(-b * 0.021) + 0.9 * np.exp(-b * 1e-3))
    im = np.tile(sig, (2, 2, 1, 1))
    im[0, 0, 0] = 500 + b  # rises with b: no positive ADC
    path = _nifti(im, tmp_path, "dwi.nii.gz")
    adc = calculate_adc(path, b, outdir=str(tmp_path), n_jobs=1, solver=solver)
    ivim = calculate_ivim(path, b, outdir=str(tmp_path), n_jobs=1, solver=solver)
    assert adc["adc"][0, 0, 0] == 0 and adc["adc_msk"][0, 0, 0] == 1
    assert ivim["D"][0, 0, 0] == 0 and (ivim["D"] > 0).sum() == 3
    msgs = _failure_messages(caplog)
    assert [m.split(":")[0] for m in msgs] == ["ADC fit", "IVIM fit"]
    assert all("1 of 4 voxels" in m for m in msgs)


def test_adc_warns_when_the_refinement_fails(tmp_path, caplog, monkeypatch):
    from mri_suite.mapping.diffusion import dwi_mapping

    b = np.array([0, 200, 500, 1000.0])
    path = _nifti(np.tile(1000 * np.exp(-b * 1e-3), (2, 2, 1, 1)), tmp_path, "adc.nii.gz")
    _fail_on_call(monkeypatch, dwi_mapping, "curve_fit", 0, RuntimeError)
    out = dwi_mapping.calculate_adc(path, b, outdir=str(tmp_path), n_jobs=1)
    np.testing.assert_allclose(out["adc"], 1e-3, rtol=1e-4)
    assert any("no uncertainty for" in m for m in caplog.messages)


@pytest.mark.parametrize("solver", ["scipy", "batched"])
def test_molli_counts_failures_but_not_background(solver, caplog):
    from mri_suite.mapping.body.cardiac_mapping import fit_molli_t1

    ti = np.array([100, 180, 260, 1000, 1900, 2800, 3700.0])
    im = np.tile(100 - 190 * np.exp(-ti / 1000), (2, 2, 1, 1))
    im[0, 0, 0] = 0  # background
    fit_molli_t1(im, ti, outdir="", n_jobs=1, solver=solver)
    assert not _failure_messages(caplog)
    im[0, 1, 0, 2] = np.nan
    out = fit_molli_t1(im, ti, outdir="", n_jobs=1, solver=solver)
    assert out["t1_map"][0, 1, 0] == 0
    assert "1 of 3 voxels" in _failure_messages(caplog)[0]


def test_t2_counts_failures(tmp_path, caplog, monkeypatch):
    from mri_suite.mapping.relaxometry import t1_t2_mapping

    te = [10.0, 30.0, 60.0, 100.0]
    path = _nifti(np.tile(1000 * np.exp(-np.array(te) / 80), (2, 2, 1, 1)), tmp_path, "t2.nii.gz")
    _fail_on_call(monkeypatch, t1_t2_mapping, "curve_fit", 0, RuntimeError)
    out = t1_t2_mapping.calculate_t2(path, "t2se", {"te": te}, outdir=str(tmp_path), n_jobs=1)
    assert (out["t2"] == 0).sum() == 1
    assert "T2SE fit: no valid fit in 1 of 4 voxels" in _failure_messages(caplog)[0]


def test_qmt_counts_failures(tmp_path, caplog, monkeypatch):
    from mri_suite.mapping.exchange import mt_mapping

    path = _nifti(np.tile([0.4, 0.6, 0.8, 0.95, 1.0], (2, 2, 1, 1)) * 1000, tmp_path, "qmt.nii.gz")
    _fail_on_call(monkeypatch, mt_mapping, "curve_fit", 0, RuntimeError)
    out = mt_mapping.calculate_qmt(
        path, [5, 10, 30, 100, 1000], 127.74e6, outdir=str(tmp_path), n_jobs=1
    )
    assert (out["F"] == 0).sum() == 1
    assert "1 of 4 voxels" in _failure_messages(caplog)[0]


def test_multi_ti_asl_counts_failures(tmp_path, caplog, monkeypatch):
    from mri_suite.mapping.perfusion import asl_mapping

    ti = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    dm = asl_mapping._pcasl_signal(ti, 60.0, 1.0, 1.8, 1.65, 0.85, 1000.0, 0.9)
    im = np.tile(dm, (2, 2, 1, 1))
    im[1, 1, 0] = 0  # no signal: not fitted, not counted
    path = _nifti(im, tmp_path, "asl.nii.gz")
    m0 = _nifti(np.full((2, 2, 1), 1000.0), tmp_path, "m0.nii.gz")
    _fail_on_call(monkeypatch, asl_mapping, "curve_fit", 0, RuntimeError)
    params = {"ti_s": ti, "tau_s": 1.8, "t1b_s": 1.65, "m0_image": m0}
    asl_mapping.calculate_cbf(path, "multi", params, outdir=str(tmp_path), n_jobs=1)
    assert "1 of 3 voxels" in _failure_messages(caplog)[0]


@pytest.mark.parametrize("kind", ["magnitude", "complex"])
def test_multipeak_pdff_counts_failures(kind, caplog, monkeypatch):
    import scipy.optimize

    from mri_suite.mapping.body import pdff_mapping as pm

    te = np.array([2.3, 3.45, 4.6, 5.75, 6.9, 8.05])
    psi = pm._fat_phasor(te / 1000, pm.FAT_PEAKS_LIVER, 1.5)
    sig = (800 + 200 * psi) * np.exp(-40 * te / 1000)
    im = np.tile(np.abs(sig) if kind == "magnitude" else sig, (2, 2, 1, 1))
    fit = getattr(pm, f"fit_pdff_{kind}_multipeak")
    _fail_on_call(monkeypatch, scipy.optimize, "least_squares", 0, ValueError)
    out = fit(im, te, b0_T=1.5, n_jobs=1, outdir="")
    assert (out.water_map == 0).sum() == 1
    assert "1 of 4 voxels" in _failure_messages(caplog)[0]


def test_kpl_counts_failures(caplog):
    from mri_suite.mapping.hyperpolarized.hyperpolarized_mri import fit_kPL, simulate_hp_exchange

    sim = simulate_hp_exchange(kPL=0.03, tr_s=3.0, n_timepoints=20)
    pyr = np.tile(sim["pyruvate_signal"], (3, 1, 1, 1))
    lac = np.tile(sim["lactate_signal"], (3, 1, 1, 1))
    lac[0] = 0  # no lactate: background, not counted
    lac[1, 0, 0, 3] = np.nan
    out = fit_kPL(pyr, lac, tr_s=3.0)
    assert out["kPL_map"][1, 0, 0] == 0
    assert "1 of 2 voxels" in _failure_messages(caplog)[0]


# --- synthetic MRI ---------------------------------------------------------


def _synthetic_inputs(tmp_path, n_ti):
    acq = [{"TR": 8000.0, "TE": 20.0}, {"TR": 8000.0, "TE": 80.0}]
    acq += [{"TR": 8000.0, "TE": 20.0, "TI": ti} for ti in (300.0, 2500.0, 4000.0)[:n_ti]]
    paths = []
    for i, p in enumerate(acq):
        s = 1000 * np.exp(-p["TE"] / 60)
        if "TI" in p:
            s *= abs(1 - 2 * np.exp(-p["TI"] / 1400) + np.exp(-p["TR"] / 1400))
        paths.append(_nifti(np.full((2, 2, 1), s), tmp_path, f"c{i}.nii.gz"))
    return paths, acq


@pytest.mark.parametrize("stage", ["T2", "T1"])
def test_synthetic_mri_failure_is_zero_not_the_assumed_values(stage, tmp_path, caplog, monkeypatch):
    from mri_suite.simulation import synthetic_mri

    paths, acq = _synthetic_inputs(tmp_path, 3)
    if stage == "T2":  # the first voxel's first fit
        _fail_on_call(monkeypatch, synthetic_mri, "curve_fit", 0, RuntimeError)
    else:
        real, results = synthetic_mri._fit_ir_t1, iter([None])
        monkeypatch.setattr(
            synthetic_mri, "_fit_ir_t1", lambda *a: next(results, "fit") and real(*a)
        )
    syn = synthetic_mri.SyntheticMRI.from_acquisition(paths, acq, outdir=str(tmp_path / "q"))
    for m in (syn.T1, syn.T2, syn.PD):
        assert m.flat[0] == 0
    np.testing.assert_allclose(syn.T1.flat[1:], 1400, rtol=0.02)
    np.testing.assert_allclose(syn.T2.flat[1:], 60, rtol=0.02)
    assert "1 of 4 voxels" in _failure_messages(caplog)[0]
    assert not any("assumed" in m for m in caplog.messages)


def test_synthetic_mri_warns_when_t1_is_assumed(tmp_path, caplog):
    from mri_suite.simulation.synthetic_mri import SyntheticMRI

    paths, acq = _synthetic_inputs(tmp_path, 1)
    syn = SyntheticMRI.from_acquisition(paths, acq, outdir=str(tmp_path / "q"))
    np.testing.assert_array_equal(syn.T1, 1000.0)
    assert sum("T1 = 1000 ms is assumed" in m for m in caplog.messages) == 1
    assert not any("T2 = 80 ms" in m for m in caplog.messages)


# --- start values and sentinels in DCE -------------------------------------


def test_fit_aif_warns_when_it_returns_the_start_values(caplog, monkeypatch):
    from mri_suite.dce import aif_fitting

    def fail(*args, **kwargs):
        raise RuntimeError("no convergence")

    t = np.linspace(0, 5, 60)
    cp = np.where(t > 0.5, 5 * np.exp(-(t - 0.5)), 0.0)
    monkeypatch.setattr(aif_fitting, "curve_fit", fail)
    aif_fitting.fit_aif(t, cp)
    assert any("did not converge" in m for m in caplog.messages)


def test_fit_scipy_counts_failures(caplog, monkeypatch):
    from mri_suite.dce import fitting
    from mri_suite.dce.models import tofts

    t = np.linspace(0, 5, 40)
    cp = 5.0 * t * np.exp(-1.2 * t)
    ct = np.tile(tofts(t, cp, Kt=0.15, ve=0.3), (3, 1))
    _fail_on_call(monkeypatch, fitting, "curve_fit", 0, RuntimeError)
    (kt, _), _ = fitting.fit_scipy(ct, cp, t)
    assert kt[0] == -1
    assert any("1 of 3 voxels did not converge" in m for m in caplog.messages)


# --- DICOM spacing ---------------------------------------------------------


@pytest.mark.parametrize("missing", [(), ("PixelSpacing",), ("PixelSpacing", "SliceThickness")])
def test_dicom_missing_spacing_is_warned(missing, tmp_path, caplog):
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

    from mri_suite.io.dicom_bridge import read_dicom_series

    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = MRImageStorage
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.SeriesInstanceUID = "1.2.3.4"
    ds.InstanceNumber, ds.Rows, ds.Columns = 1, 4, 4
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit, ds.PixelRepresentation, ds.SamplesPerPixel = 15, 0, 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelData = np.full((4, 4), 100, np.uint16).tobytes()
    ds.PixelSpacing, ds.SliceThickness = [0.5, 0.5], 3.0
    for tag in missing:
        delattr(ds, tag)
    ds.save_as(str(tmp_path / "a.dcm"), enforce_file_format=True)

    spacing = read_dicom_series(tmp_path)["spacing_mm"]
    in_plane = 1.0 if "PixelSpacing" in missing else 0.5
    assert spacing == (in_plane, in_plane, 1.0 if "SliceThickness" in missing else 3.0)
    warned = [m for m in caplog.messages if "is assumed" in m]
    assert len(warned) == len(missing)
    assert all("1.2.3.4" in m and tag in m for m, tag in zip(warned, missing))
