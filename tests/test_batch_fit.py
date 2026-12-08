"""
The batched Levenberg-Marquardt solver (``solver="batched"``).

- ``batch_least_squares`` reaches the same minimum as ``curve_fit``, with the
  same standard errors, and respects bounds;
- T1/T2 maps fitted with ``solver="batched"`` equal the default scipy maps
  within fit tolerance;
- an unknown solver is refused, and NNLS (t2me) keeps its own solver.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import curve_fit

from mri_suite.core.batch_fit import batch_least_squares
from mri_suite.core.io import ImageGeometry, save_nifti


def _exp_offset(x, a, t, c):
    return a * np.exp(-x / t) + c


def _write(arr, path):
    save_nifti(
        np.asarray(arr, np.float32), str(path), geometry=ImageGeometry((1, 1, 1)), provenance=False
    )
    return str(path)


def test_matches_curve_fit_minimum_and_errors():
    rng = np.random.default_rng(0)
    x = np.linspace(5, 200, 12)
    n = 200
    truth = np.column_stack(
        [rng.uniform(500, 1500, n), rng.uniform(20, 120, n), rng.uniform(0, 50, n)]
    )
    y = _exp_offset(x, truth[:, [0]], truth[:, [1]], truth[:, [2]])
    y = y + rng.normal(0, 10, y.shape)
    p0 = np.tile([1000.0, 50.0, 10.0], (n, 1))
    bounds = ([0, 1, 0], [np.inf, 500, np.inf])

    fit = batch_least_squares(_exp_offset, x, y, p0, bounds)
    assert fit.ok.all()

    ref_p, ref_e, ref_sse = [], [], []
    for i in range(n):
        p, cov = curve_fit(_exp_offset, x, y[i], p0=p0[i], bounds=bounds, maxfev=10_000)
        ref_p.append(p)
        ref_e.append(np.sqrt(np.diag(cov)))
        ref_sse.append(np.sum((_exp_offset(x, *p) - y[i]) ** 2))
    ref_p, ref_e, ref_sse = map(np.asarray, (ref_p, ref_e, ref_sse))

    # never a worse minimum than curve_fit, and the same one almost always
    assert np.all(fit.sse <= ref_sse * (1 + 1e-6))
    # an offset on its bound is 0 here and ~1e-11 in curve_fit: compare against a floor
    rel = np.abs(fit.popt - ref_p) / np.maximum(np.abs(ref_p), 1e-3)
    assert np.median(rel) < 1e-5
    assert np.mean(rel.max(axis=1) < 1e-3) > 0.98
    np.testing.assert_allclose(np.median(fit.perr / ref_e, axis=0), 1.0, rtol=1e-3)


def test_bounds_are_respected():
    x = np.linspace(5, 200, 10)
    # a rising curve: the unbounded fit wants a negative amplitude
    y = np.tile(100 - 80 * np.exp(-x / 40), (5, 1))
    fit = batch_least_squares(
        _exp_offset, x, y, np.tile([50.0, 30.0, 10.0], (5, 1)), ([0, 1, 0], [np.inf, 500, np.inf])
    )
    assert np.all(fit.popt >= [0, 1, 0])
    assert np.all(fit.popt[:, 1] <= 500)


def test_bad_rows_do_not_spoil_good_ones():
    x = np.linspace(5, 200, 10)
    y = np.tile(_exp_offset(x, 1000.0, 60.0, 5.0), (3, 1))
    y[1] = np.nan
    fit = batch_least_squares(_exp_offset, x, y, np.tile([800.0, 40.0, 1.0], (3, 1)))
    assert not fit.ok[1]
    assert fit.ok[[0, 2]].all()
    np.testing.assert_allclose(fit.popt[[0, 2]], [[1000.0, 60.0, 5.0]] * 2, rtol=1e-6)


def _t1_phantom(model, rng):
    t1 = rng.uniform(300, 2500, (8, 8, 2))
    if model == "vfa":
        fa = np.array([2.0, 5.0, 10.0, 15.0, 20.0])
        tr = 15.0
        e1 = np.exp(-tr / t1)[..., None]
        a = np.deg2rad(fa)
        sig = 1000 * np.sin(a) * (1 - e1) / (1 - np.cos(a) * e1)
        return t1, sig, {"fa_deg": fa.tolist(), "tr_ms": tr}, 5.0
    ti = np.array([100.0, 250.0, 500.0, 900.0, 1500.0, 2500.0, 4000.0])
    if model == "sr":
        sig = 1000 * (1 - np.exp(-ti / t1[..., None]))
        return t1, sig, {"ts": ti.tolist()}, 10.0
    sig = np.abs(1000 * (1 - 2 * np.exp(-ti / t1[..., None])))
    return t1, sig, {"ti": ti.tolist()}, 10.0


@pytest.mark.parametrize("model", ["ir4", "ir2", "sr", "vfa"])
def test_t1_batched_equals_scipy(tmp_path, model):
    from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t1

    rng = np.random.default_rng(1)
    t1, sig, acq, noise = _t1_phantom(model, rng)
    path = _write(sig + rng.normal(0, noise, sig.shape), tmp_path / f"{model}.nii.gz")
    ref = calculate_t1(path, model, acq, outdir=str(tmp_path / "a"), n_jobs=1)
    new = calculate_t1(path, model, acq, outdir=str(tmp_path / "b"), solver="batched")
    assert np.all(new["t1"] > 0)
    rel = np.abs(new["t1"] - ref["t1"]) / ref["t1"]
    assert np.median(rel) < 1e-4
    assert np.mean(rel < 1e-3) > 0.97
    np.testing.assert_allclose(np.median(new["t1"] / t1), np.median(ref["t1"] / t1), rtol=1e-3)


@pytest.mark.parametrize("model", ["t2se", "t2s"])
def test_t2_batched_equals_scipy(tmp_path, model):
    from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t2

    rng = np.random.default_rng(2)
    t2 = rng.uniform(20, 150, (8, 8, 2))
    te = np.array([10.0, 20.0, 35.0, 50.0, 70.0, 100.0, 140.0])
    sig = 1000 * np.exp(-te / t2[..., None]) + 20
    path = _write(sig + rng.normal(0, 5, sig.shape), tmp_path / f"{model}.nii.gz")
    ref = calculate_t2(path, model, {"te": te.tolist()}, outdir=str(tmp_path / "a"), n_jobs=1)
    new = calculate_t2(
        path, model, {"te": te.tolist()}, outdir=str(tmp_path / "b"), solver="batched"
    )
    rel = np.abs(new["t2"] - ref["t2"]) / ref["t2"]
    assert np.median(rel) < 1e-4
    assert np.mean(rel < 1e-3) > 0.97


def test_unknown_solver_is_refused(tmp_path):
    from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t1

    with pytest.raises(ValueError, match="solver"):
        calculate_t1(str(tmp_path / "x.nii.gz"), "ir4", {"ti": [1, 2]}, solver="lm")


def test_nnls_model_keeps_its_own_solver(tmp_path, monkeypatch):
    from mri_suite.mapping.relaxometry import t1_t2_mapping as m

    def boom(*a, **k):
        raise AssertionError("t2me must not use the batched curve fitter")

    monkeypatch.setattr(m, "_fit_batched", boom)
    te = np.arange(10.0, 330.0, 10.0)
    sig = 1000 * (0.2 * np.exp(-te / 15) + 0.8 * np.exp(-te / 80))
    path = _write(np.broadcast_to(sig, (2, 2, 1, te.size)), tmp_path / "mse.nii.gz")
    out = m.calculate_t2(
        path, "t2me", {"te": te.tolist()}, outdir=str(tmp_path / "o"), n_jobs=1, solver="batched"
    )
    assert np.all(np.isfinite(out["t2"]))
