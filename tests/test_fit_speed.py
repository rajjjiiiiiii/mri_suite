"""
Faster fits give the same numbers.

- the O(N) Tofts convolution equals the (N-1)^2 decay-matrix form it replaced;
- the vectorised qMT super-Lorentzian equals the per-offset loop it replaced;
- DCE, qMT, CEST Lorentzian and ASL multi-TI maps do not depend on ``n_jobs``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from mri_suite.core import parallel
from mri_suite.core.io import ImageGeometry, save_nifti


def _decay_matrix_reference(t, cp, K):
    """The convolution as computed before 4.1 (explicit decay matrix)."""
    t, cp = np.asarray(t, float), np.asarray(cp, float)
    out = np.zeros(t.size)
    dt = np.diff(t)
    c0, c1 = cp[:-1], cp[1:]
    x = K * dt
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        E = np.exp(-x)
        small = np.abs(x) < 1e-6
        g = np.where(
            small,
            dt * (c0 + c1) / 2.0,
            (c1 - (c1 - c0) * (1.0 - E) / np.where(small, 1.0, x) - c0 * E)
            / np.where(small, 1.0, K),
        )
        tau = t[1:, None] - t[None, 1:]
        decay = np.where(tau >= 0, np.exp(-K * np.maximum(tau, 0.0)), 0.0)
    out[1:] = (decay * g[None, :]).sum(axis=1)
    return out


@pytest.mark.parametrize("K", [0.0, 1e-9, 0.01, 0.7, 5.0, 80.0, 2000.0])
def test_tofts_convolution_matches_decay_matrix(K):
    from mri_suite.dce.models import _convolve_decay

    rng = np.random.default_rng(3)
    t = np.cumsum(rng.uniform(0.02, 0.2, 90))  # irregular sampling, minutes
    cp = rng.uniform(0, 6, t.size)
    np.testing.assert_allclose(
        _convolve_decay(t, cp, K), _decay_matrix_reference(t, cp, K), rtol=1e-12, atol=1e-300
    )
    assert _convolve_decay(t[:1], cp[:1], K).tolist() == [0.0]


def test_super_lorentzian_matches_per_offset_loop():
    from mri_suite.mapping.exchange.mt_mapping import _super_lorentzian

    theta = np.linspace(0, np.pi / 2, 200)
    cos2 = np.cos(theta) ** 2

    def loop(offsets, t2f):
        out = np.zeros(len(offsets))
        for i, df in enumerate(offsets):
            denom = np.abs(3 * cos2 - 1.0)
            safe = denom > 1e-6
            with np.errstate(divide="ignore", invalid="ignore"):
                gauss = np.where(
                    safe,
                    np.sqrt(2.0 / np.pi)
                    * t2f
                    / denom
                    * np.exp(-2.0 * (2 * np.pi * df * t2f / denom) ** 2),
                    0.0,
                )
            out[i] = np.sum(gauss * np.sin(theta) * (theta[1] - theta[0])) * 2.0
        return out

    offsets = np.array([0.0, -200.0, 128.0, 640.0, 6400.0, 1.3e5])
    for t2f in (1e-7, 1.2e-5, 5e-5):
        np.testing.assert_array_equal(_super_lorentzian(offsets, t2f), loop(offsets, t2f))


@pytest.fixture
def force_parallel(monkeypatch):
    # small test images would otherwise always run serially
    monkeypatch.setattr(parallel, "DEFAULT_MIN_PARALLEL", 0)


def _assert_same(one, two):
    keys = [k for k, v in one.items() if isinstance(v, np.ndarray)]
    assert keys
    for key in keys:
        np.testing.assert_array_equal(one[key], two[key], err_msg=key)


@pytest.mark.slow
@pytest.mark.parametrize("extended", [False, True])
def test_dce_fit_does_not_depend_on_n_jobs(force_parallel, extended):
    from mri_suite.dce import models
    from mri_suite.dce.fitting import fit

    rng = np.random.default_rng(5)
    t = np.arange(40) * 6.0 / 60  # minutes
    tt = np.clip(t - 0.5, 0, None)
    cp = 5 * tt * np.exp(-tt / 0.2) / 0.2 + 0.6 * (1 - np.exp(-tt / 0.6))
    n = 24
    kt, ve, vp = rng.uniform(0.05, 0.5, n), rng.uniform(0.1, 0.5, n), rng.uniform(0, 0.06, n)
    if extended:
        ct = np.stack([models.tofts_extended(t, cp, a, b, c) for a, b, c in zip(kt, ve, vp)])
    else:
        ct = np.stack([models.tofts(t, cp, a, b) for a, b in zip(kt, ve)])
    ct += rng.normal(0, 0.01, ct.shape)
    ct[3] = np.nan  # a voxel that cannot be fitted stays NaN
    model = models.MODEL_TOFTS_EXTENDED if extended else models.MODEL_TOFTS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        maps1, ci1 = fit(model, t, cp, ct, fit_delay=True, spatial_init=True, n_jobs=1)
        maps2, ci2 = fit(model, t, cp, ct, fit_delay=True, spatial_init=True, n_jobs=2)
    _assert_same(maps1, maps2)
    _assert_same(ci1, ci2)
    assert np.isnan(maps1["Kt"][3]) and np.isnan(maps1["AtBound"][3])
    good = np.isfinite(maps1["Kt"])
    np.testing.assert_allclose(maps1["Kt"][good], kt[good], rtol=0.2, atol=0.02)


def _write(path, arr):
    save_nifti(
        np.asarray(arr, np.float32), path, geometry=ImageGeometry((2, 2, 3)), provenance=False
    )
    return str(path)


@pytest.mark.slow
def test_qmt_does_not_depend_on_n_jobs(tmp_path, force_parallel):
    from mri_suite.mapping.exchange.mt_mapping import _qmt_model, calculate_qmt

    rng = np.random.default_rng(6)
    ppm = [1, 2, 3, 5, 8, 12, 20, 35, 50, 1000]
    b0 = 127.74e6
    off = np.array(ppm) * b0 / 1e6
    shape = (3, 3, 2)
    n = int(np.prod(shape))
    z = np.stack(
        [
            _qmt_model(off, f, k, t2, 1.0, 0.03, 500.0)
            for f, k, t2 in zip(
                rng.uniform(0.08, 0.2, n), rng.uniform(2, 30, n), rng.uniform(9e-6, 14e-6, n)
            )
        ]
    )
    img = (1000 * z / z[:, -1:] + rng.normal(0, 3, z.shape)).reshape(shape + (off.size,))
    img[0, 0, 0] = 0  # no signal: not fitted
    path = _write(tmp_path / "mt.nii.gz", img)
    one = calculate_qmt(path, ppm, b0, outdir=str(tmp_path / "a"), n_jobs=1)
    two = calculate_qmt(path, ppm, b0, outdir=str(tmp_path / "b"), n_jobs=2)
    _assert_same(one, two)
    assert one["F"][0, 0, 0] == 0 and np.all(one["F"][one["F"] > 0] >= 0.01)


@pytest.mark.slow
def test_cest_lorentzian_does_not_depend_on_n_jobs(force_parallel):
    from mri_suite.mapping.exchange.cest_mapping import fit_lorentzian

    rng = np.random.default_rng(7)
    w = np.array([-6.0, -5, -4, -3.5, -3, -2, -1, 0, 1, 2, 3, 3.5, 4, 5, 6])
    shape = (3, 3, 2)

    def lor(a, fw, c):
        h = (fw / 2) ** 2
        return a * h / ((w - c) ** 2 + h)

    z = np.stack(
        [
            1 - lor(rng.uniform(0.7, 0.9), 2.0, 0) - lor(0.04, 1.5, 3.5) - lor(0.05, 3.0, -3.5)
            for _ in range(int(np.prod(shape)))
        ]
    ).reshape(shape + (w.size,))
    z += rng.normal(0, 0.005, z.shape)
    z[1, 1, 1] = np.nan  # used to stop the whole map with a ValueError
    one = fit_lorentzian(z, w, n_jobs=1)
    two = fit_lorentzian(z, w, n_jobs=2)
    _assert_same(one, two)
    # the voxel that cannot be fitted is NaN, not the start values (0.5 and 1.0)
    assert np.isnan(one["amplitude_water"][1, 1, 1]) and np.isnan(one["width_water"][1, 1, 1])
    assert 0.6 < one["amplitude_water"][0, 0, 0] < 1.0


@pytest.mark.slow
def test_asl_multi_ti_does_not_depend_on_n_jobs(tmp_path, force_parallel):
    from mri_suite.mapping.perfusion.asl_mapping import _pcasl_signal, calculate_cbf

    rng = np.random.default_rng(8)
    ti = np.array([2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 4.5])
    shape = (3, 3, 2)
    m0 = rng.uniform(1500, 2500, shape)
    cbf, att = rng.uniform(20, 90, shape), rng.uniform(0.7, 1.8, shape)
    dm = np.stack(
        [
            _pcasl_signal(ti, c, a, 1.8, 1.65, 0.85, m, 0.9)
            for c, a, m in zip(cbf.ravel(), att.ravel(), m0.ravel())
        ]
    ).reshape(shape + (ti.size,))
    dm += rng.normal(0, 0.2, dm.shape)
    acq = {
        "ti_s": ti.tolist(),
        "tau_s": 1.8,
        "t1b_s": 1.65,
        "m0_image": _write(tmp_path / "m0.nii.gz", m0),
    }
    path = _write(tmp_path / "asl.nii.gz", dm)
    one = calculate_cbf(path, "multi", acq, outdir=str(tmp_path / "a"), n_jobs=1)
    two = calculate_cbf(path, "multi", acq, outdir=str(tmp_path / "b"), n_jobs=2)
    _assert_same(one, two)
    np.testing.assert_allclose(one["cbf"], cbf, rtol=0.15)
