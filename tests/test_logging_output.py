"""Library code reports progress through ``logging``, not ``print``."""

from __future__ import annotations

import json
import logging

import ants
import numpy as np


def _nifti(arr, tmp_path, name):
    path = str(tmp_path / name)
    ants.from_numpy(np.asarray(arr, dtype=np.float32)).to_file(path)
    stem = name.split(".")[0]
    (tmp_path / f"{stem}.json").write_text(
        json.dumps({"SeriesInstanceUID": "1.2.3", "SOPInstanceUID": "1.2.4"})
    )
    return path


def test_dki_logs_progress_not_stdout(tmp_path, caplog, capsys):
    from mri_suite.mapping.diffusion.dwi_mapping import calculate_dki

    b = np.array([0.0, 500.0, 1000.0, 2000.0, 3000.0])
    signal = 1000.0 * np.exp(-b * 0.8e-3 + b**2 * 0.8e-3**2 * 1.0 / 6.0)
    path = _nifti(np.tile(signal, (3, 3, 1, 1)), tmp_path, "dki.nii.gz")
    with caplog.at_level(logging.INFO, logger="mri_suite.mapping.diffusion.dwi_mapping"):
        calculate_dki(path, b, outdir=str(tmp_path / "out"))
    assert "[DKI] Done." in caplog.messages
    assert "[DKI]" not in capsys.readouterr().out


def test_qmt_logs_done_not_stdout(tmp_path, caplog, capsys):
    from mri_suite.mapping.exchange.mt_mapping import _qmt_model, calculate_qmt

    ppm = [1, 2, 3, 5, 8, 12, 20, 35, 50, 1000]
    b0 = 127.74e6
    off = np.array(ppm) * b0 / 1e6
    z = _qmt_model(off, 0.12, 10.0, 11e-6, 1.0, 0.03, 500.0)
    img = np.tile(1000 * z / z[-1], (2, 2, 1, 1))
    path = _nifti(img, tmp_path, "mt.nii.gz")
    with caplog.at_level(logging.INFO, logger="mri_suite.mapping.exchange.mt_mapping"):
        calculate_qmt(path, ppm, b0, outdir=str(tmp_path / "out"), n_jobs=1)
    assert "[qMT] Done." in caplog.messages
    assert "[qMT]" not in capsys.readouterr().out


def test_synthetic_mri_logs_done_not_stdout(tmp_path, caplog, capsys):
    from mri_suite.simulation.synthetic_mri import SyntheticMRI

    shape = (2, 2, 1)
    acq = [
        {"type": "se", "TR": 5000.0, "TE": 20.0},
        {"type": "se", "TR": 5000.0, "TE": 80.0},
        {"type": "ir", "TR": 5000.0, "TE": 10.0, "TI": 400.0},
    ]
    rng = np.random.default_rng(0)
    paths = [
        _nifti(rng.uniform(200, 800, shape), tmp_path, f"c{i}.nii.gz") for i in range(len(acq))
    ]
    with caplog.at_level(logging.INFO, logger="mri_suite.simulation.synthetic_mri"):
        SyntheticMRI.from_acquisition(paths, acq, outdir=str(tmp_path / "q"))
    assert "[SyntheticMRI] Done." in caplog.messages
    assert "[SyntheticMRI]" not in capsys.readouterr().out
