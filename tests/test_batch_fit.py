"""
The batched Levenberg-Marquardt solver (``solver="batched"``).

- ``batch_least_squares`` reaches the same minimum as ``curve_fit``, with the
  same standard errors, and respects bounds;
- the solver honours per-row bounds, and chunking does not change results;
- T1/T2, MOLLI, ADC and IVIM maps fitted with ``solver="batched"`` equal the
  default scipy maps within fit tolerance, with zeros in the same voxels;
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


# --- per-row bounds, chunking, MOLLI and IVIM (4.2) -------------------------


def test_per_row_bounds_and_chunks():
    rng = np.random.default_rng(4)
    x = np.linspace(5, 200, 10)
    n = 60
    y = _exp_offset(x, 1000.0, rng.uniform(30, 90, (n, 1)), 5.0) + rng.normal(0, 5, (n, 10))
    p0 = np.tile([800.0, 50.0, 1.0], (n, 1))
    t_max = rng.uniform(20, 60, n)  # some rows cap T below its true value
    lower = np.zeros((n, 3))
    upper = np.column_stack([np.full(n, np.inf), t_max, np.full(n, np.inf)])
    fit = batch_least_squares(_exp_offset, x, y, p0, (lower, upper))
    assert np.all(fit.popt[:, 1] <= t_max)
    assert np.any(np.isclose(fit.popt[:, 1], t_max, rtol=1e-6))  # some rows sit on their cap
    chunked = batch_least_squares(_exp_offset, x, y, p0, (lower, upper), chunk_rows=7)
    for field in ("popt", "perr", "sse", "converged", "n_iter"):
        np.testing.assert_array_equal(getattr(chunked, field), getattr(fit, field))


def test_check_solver():
    from mri_suite.core.batch_fit import check_solver

    assert check_solver("Batched") == "batched"
    with pytest.raises(ValueError, match="solver"):
        check_solver("lm")


def test_molli_batched_equals_scipy():
    from mri_suite.mapping.body.cardiac_mapping import fit_molli_t1

    rng = np.random.default_rng(5)
    shape = (12, 12, 1)
    t1 = rng.uniform(400, 2000, shape)
    a = rng.uniform(500, 1500, shape)
    b = a * rng.uniform(1.6, 2.0, shape)
    ti = np.array([100, 180, 260, 1100, 1180, 1260, 2100, 3100, 4100], float)
    sig = a[..., None] - b[..., None] * np.exp(-ti * (b / a - 1)[..., None] / t1[..., None])
    sig = sig + rng.normal(0, 10, sig.shape)
    sig[0, 0] = 0.0  # no signal: zeros from both
    ref = fit_molli_t1(sig, ti, outdir="", n_jobs=1)
    new = fit_molli_t1(sig, ti, outdir="", solver="batched")
    for key in ("t1_map", "t1star_map", "A_map", "B_map", "fit_quality_map"):
        np.testing.assert_allclose(new[key], ref[key], rtol=1e-4, atol=1e-6, err_msg=key)
    with pytest.raises(ValueError, match="solver"):
        fit_molli_t1(sig, ti, outdir="", solver="lm")


def test_adc_loglin_batched_equals_per_voxel():
    from mri_suite.mapping.diffusion.dwi_mapping import _adc_loglin, _adc_loglin_batched

    rng = np.random.default_rng(6)
    b = np.array([200.0, 400, 600, 800])
    sig = 800 * np.exp(-b * rng.uniform(0.5e-3, 3e-3, (50, 1))) + rng.normal(0, 5, (50, 4))
    sig[0] = -1.0  # no positive samples
    sig[1, 1:] = -1.0  # one positive sample
    sig[2] = 800 * np.exp(b * 1e-3)  # rising: negative ADC
    s0, adc = _adc_loglin_batched(b, sig)
    ref = np.array([_adc_loglin(b, s) for s in sig])
    np.testing.assert_allclose(s0, ref[:, 0], rtol=1e-9)
    np.testing.assert_allclose(adc, ref[:, 1], rtol=1e-9)
    assert np.all(ref[:3] == 0)


def test_ivim_batched_equals_scipy(tmp_path):
    from mri_suite.mapping.diffusion.dwi_mapping import calculate_ivim

    rng = np.random.default_rng(7)
    shape = (12, 12, 1)
    bv = np.array([0, 10, 20, 50, 100, 200, 400, 600, 800], float)
    d = rng.uniform(0.7e-3, 2.5e-3, shape)[..., None]
    ds = rng.uniform(8e-3, 60e-3, shape)[..., None]
    f = rng.uniform(0.05, 0.3, shape)[..., None]
    sig = 1000 * (f * np.exp(-bv * (d + ds)) + (1 - f) * np.exp(-bv * d))
    sig = sig + rng.normal(0, 8, sig.shape)
    sig[0, 0] = 1000 * np.exp(-bv * 6e-3)  # D above d_max: zeros from both
    path = _write(sig, tmp_path / "ivim.nii.gz")
    mask = np.ones(shape, bool)
    ref = calculate_ivim(path, bv, outdir=str(tmp_path / "a"), n_jobs=1, mask=mask)
    new = calculate_ivim(path, bv, outdir=str(tmp_path / "b"), solver="batched", mask=mask)
    assert ref["D"][0, 0, 0] == new["D"][0, 0, 0] == 0.0
    for key in ("D", "D_star", "f", "s0"):
        a, b = ref[key], new[key]
        assert np.array_equal(a == 0, b == 0), key
        rel = np.abs(b - a) / np.maximum(np.abs(a), 1e-12)
        assert np.median(rel) < 1e-4, key
        assert np.mean(rel < 1e-3) > 0.97, key


def test_adc_batched_equals_scipy(tmp_path):
    from mri_suite.mapping.diffusion.dwi_mapping import calculate_adc

    rng = np.random.default_rng(8)
    shape = (12, 12, 1)
    bv = np.array([0, 50, 100, 200, 400, 600, 800, 1000], float)
    adc = rng.uniform(0.3e-3, 3e-3, shape)[..., None]
    sig = 1000 * np.exp(-bv * adc) + rng.normal(0, 10, shape + (bv.size,))
    sig[0, 0] = 1000 * np.exp(-bv * 6e-3)  # ADC above adc_max: zeros from both
    sig[0, 1] = 1000 * np.exp(bv * 1e-3)  # rising: zeros from both
    path = _write(sig, tmp_path / "dwi.nii.gz")
    mask = np.ones(shape, bool)
    ref = calculate_adc(path, bv, outdir=str(tmp_path / "a"), n_jobs=1, mask=mask)
    new = calculate_adc(path, bv, outdir=str(tmp_path / "b"), solver="batched", mask=mask)
    assert np.all(ref["adc"][0, :2] == 0) and np.all(new["adc"][0, :2] == 0)
    for key in ("adc", "s0", "adc_std", "adc_msk"):
        np.testing.assert_allclose(new[key], ref[key], rtol=1e-4, atol=1e-12, err_msg=key)
    with pytest.raises(ValueError, match="solver"):
        calculate_adc(path, bv, outdir=str(tmp_path / "c"), solver="lm")


def test_adc_failed_refinement_keeps_log_linear_values():
    """A NaN sample: the nonlinear refinement fails in both paths."""
    import warnings

    from mri_suite.mapping.diffusion.dwi_mapping import _fit_adc_batched, _fit_adc_pixel

    bv = np.array([0, 50, 100, 200, 400, 600, 800, 1000], float)
    sig = np.tile(1000 * np.exp(-bv * 1e-3), (3, 1))
    sig[1, 3] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = np.array([_fit_adc_pixel(bv, s, 4e-3) for s in sig])
    new = _fit_adc_batched(bv, sig, 4e-3)
    assert ref[1, 2] == new[1, 2] == 0.0 and ref[1, 1] > 0
    np.testing.assert_allclose(new, ref, rtol=1e-6, atol=1e-12)
