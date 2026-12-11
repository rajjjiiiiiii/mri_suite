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
