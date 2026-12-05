"""core.parallel: voxel-wise maps give the same results serially and in parallel."""

from __future__ import annotations

import numpy as np
import pytest

from mri_suite.core import parallel
from mri_suite.core.parallel import map_voxels, resolve_n_jobs


def _make_affine():
    # nested, so worker processes receive it by value (they cannot import the
    # test module itself under pytest's importlib mode)
    def affine(a, signal, b):
        return float(a * signal.sum() + b), int(signal.argmax())

    return affine


_affine = _make_affine()


@pytest.fixture
def signals():
    return np.random.default_rng(0).normal(size=(500, 7))


def test_resolve_n_jobs(monkeypatch):
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: 8)
    monkeypatch.delenv(parallel.ENV_VAR, raising=False)
    assert resolve_n_jobs() == 8
    assert resolve_n_jobs(1) == 1
    assert resolve_n_jobs(3) == 3
    assert resolve_n_jobs(64) == 8
    assert resolve_n_jobs(-2) == 7
    assert resolve_n_jobs(0) == 1
    monkeypatch.setenv(parallel.ENV_VAR, "2")
    assert resolve_n_jobs() == 2
    assert resolve_n_jobs(4) == 4  # argument beats environment


def test_serial_matches_comprehension(signals):
    expected = [_affine(2.0, s, 1.0) for s in signals]
    assert map_voxels(_affine, signals, before=(2.0,), after=(1.0,), n_jobs=1) == expected


def test_parallel_matches_serial_in_order(signals):
    serial = map_voxels(_affine, signals, before=(2.0,), after=(1.0,), n_jobs=1)
    par = map_voxels(_affine, signals, before=(2.0,), after=(1.0,), n_jobs=2, min_parallel=0)
    assert par == serial


def test_parallel_accepts_closures(signals):
    scale = 3.0
    out = map_voxels(lambda s: scale * s.sum(), signals, n_jobs=2, min_parallel=0)
    assert np.allclose(out, scale * signals.sum(axis=1))


def test_small_jobs_stay_serial(signals, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("joblib should not be used below min_parallel")

    monkeypatch.setattr("joblib.Parallel", boom)
    assert len(map_voxels(_affine, signals[:10], before=(1,), after=(0,), n_jobs=4)) == 10


def test_empty_input():
    assert (
        map_voxels(_affine, np.empty((0, 4)), before=(1,), after=(0,), n_jobs=2, min_parallel=0)
        == []
    )


@pytest.mark.slow
def test_adc_map_does_not_depend_on_n_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(parallel, "DEFAULT_MIN_PARALLEL", 0)
    from mri_suite.core.io import ImageGeometry, save_nifti
    from mri_suite.mapping.diffusion.dwi_mapping import calculate_adc

    rng = np.random.default_rng(1)
    b = np.array([0, 250, 500, 1000.0])
    adc = rng.uniform(0.5e-3, 2.5e-3, (12, 12, 4))
    img = 1000 * np.exp(-b * adc[..., None]) + rng.normal(0, 5, adc.shape + (b.size,))
    path = tmp_path / "dwi.nii.gz"
    save_nifti(img, path, geometry=ImageGeometry((2, 2, 3)), provenance=False)

    one = calculate_adc(str(path), list(b), outdir=str(tmp_path / "one"), n_jobs=1)
    two = calculate_adc(str(path), list(b), outdir=str(tmp_path / "two"), n_jobs=2)
    for key, value in one.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, two[key])
