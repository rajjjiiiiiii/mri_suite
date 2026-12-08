"""
Ground-truth tests for the DCE correctness review.

Each test checks a result against an independent reference (an ODE solve,
a closed form, or a synthetic acquisition with known parameters) and fails
on the code as it was before the review.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from mri_suite.dce import fitting, models
from mri_suite.dce.aif import population_aif

# ── helpers ──────────────────────────────────────────────────────────────────

def _parker_cp(t_min, t_arrival_min, hct=0.45):
    """Parker plasma AIF anchored at t_arrival_min, zero up to it (t in min)."""
    cb = population_aif(np.clip(t_min - t_arrival_min, 0.0, None))
    return np.where(t_min > t_arrival_min, cb, 0.0) / (1 - hct)


def _ode(t, cp, rhs, n_state):
    """Solve a linear compartment ODE driven by a piecewise-linear cp."""
    def f(tt, y):
        return rhs(np.interp(tt, t, cp), y)
    sol = solve_ivp(f, (t[0], t[-1]), np.zeros(n_state), t_eval=t,
                    rtol=1e-10, atol=1e-12, max_step=np.min(np.diff(t)) / 4)
    return sol.y


T_MIN = np.arange(0, 6, 5 / 60)                       # 5 s frames, minutes
CP = _parker_cp(T_MIN, T_MIN[5])


# ── kinetic models vs ODE ────────────────────────────────────────────────────

def test_tofts_matches_ode_on_nonuniform_grid():
    t = np.sort(np.concatenate([np.linspace(0, 6, 40), [0.33, 0.41, 0.47]]))
    cp = _parker_cp(t, 0.3)
    Kt, ve = 0.3, 0.25
    y = _ode(t, cp, lambda c, s: [Kt * c - Kt / ve * s[0]], 1)[0]
    np.testing.assert_allclose(models.tofts(t, cp, Kt=Kt, ve=ve), y, atol=1e-6)


def test_2cxm_matches_ode():
    Fp, PS, ve, vp = 0.6, 0.15, 0.25, 0.05

    def rhs(c, s):
        cpl, ce = s[0] / vp, s[1] / ve
        return [Fp * (c - cpl) - PS * (cpl - ce), PS * (cpl - ce)]

    y = _ode(T_MIN, CP, rhs, 2)
    ref = y[0] + y[1]
    out = models.twocompartment(T_MIN, CP, F=Fp, PS=PS, ve=ve, vp=vp)
    np.testing.assert_allclose(out, ref, atol=1e-6)


def test_biexp_aif_zero_before_arrival():
    t = np.linspace(0, 60, 31)
    cp = models.aif(t, 20.0, 1.0, 5.0, 0.05, 1.0, 0.005)
    assert np.all(cp[t < 20] == 0)
    assert cp[t >= 20][0] > 0


def test_patlak_contrast_index_is_not_a_fitted_parameter():
    assert models.MODEL_PATLAK.param_names == ['Ki', 'Vp']


# ── fitting ──────────────────────────────────────────────────────────────────

def test_fit_recovers_ktrans_above_one():
    ct = models.tofts(T_MIN, CP, Kt=1.5, ve=0.4)[None]
    pm, _ = fitting.fit(models.MODEL_TOFTS, T_MIN, CP, ct)
    assert pm['Kt'][0] == pytest.approx(1.5, rel=1e-3)
    assert pm['ve'][0] == pytest.approx(0.4, rel=1e-3)
    assert pm['AtBound'][0] == 0


def test_fit_flags_parameters_on_a_bound():
    ct = models.tofts(T_MIN, CP, Kt=0.5, ve=0.6)[None]
    with pytest.warns(UserWarning, match='AtBound'):
        pm, _ = fitting.fit(models.MODEL_TOFTS, T_MIN, CP, ct,
                            plims={'ve': (1e-3, 0.3)})
    assert pm['AtBound'][0] == 1


def test_fit_recovers_bolus_delay_in_seconds():
    cp_late = fitting._shift_cp(CP, T_MIN, 10 / 60)
    ct = models.tofts(T_MIN, cp_late, Kt=0.2, ve=0.3)[None]
    pm, _ = fitting.fit(models.MODEL_TOFTS, T_MIN, CP, ct, fit_delay=True)
    assert pm['tau'][0] == pytest.approx(10.0, abs=0.1)
    assert pm['Kt'][0] == pytest.approx(0.2, rel=1e-2)
    # goodness of fit uses the delayed AIF
    r2 = fitting.calculate_r2(models.MODEL_TOFTS, T_MIN, CP, ct, **pm)
    assert r2[0] > 0.9999


def test_shift_cp_delays_rather_than_advances():
    shifted = fitting._shift_cp(CP, T_MIN, 2 * (T_MIN[1] - T_MIN[0]))
    np.testing.assert_allclose(shifted[2:], CP[:-2], atol=1e-12)
    assert np.all(shifted[:2] == 0)


def test_patlak_fit_uses_contrast_index():
    ci = 5
    ct = models.patlak(T_MIN, CP, Ki=0.05, Vp=0.03, contrast_index=ci)[None]
    pm, _ = fitting.fit(models.MODEL_PATLAK, T_MIN, CP, ct, contrast_index=ci)
    assert pm['Ki'][0] == pytest.approx(0.05, rel=1e-4)
    assert pm['Vp'][0] == pytest.approx(0.03, rel=1e-4)


# ── units ────────────────────────────────────────────────────────────────────

def test_tr_and_t1_units_normalised_to_seconds():
    from mri_suite.dce.classes import DCEImage, VFAImage, _t1_seconds
    arr = np.ones((2, 2, 1, 4))
    assert DCEImage(arr, TR=5.0).TR == pytest.approx(0.005)
    assert DCEImage(arr, TR=0.005).TR == pytest.approx(0.005)
    assert VFAImage(arr, TR=4.0, FlipAngle=[2, 5, 10, 15]).TR == pytest.approx(0.004)
    assert _t1_seconds(1400) == pytest.approx(1.4)
    assert _t1_seconds(1.4) == pytest.approx(1.4)


def test_acquisition_time_parsing():
    from mri_suite.dce.classes import _acq_time_seconds
    assert _acq_time_seconds('101530.5') == pytest.approx(36930.5)
    assert _acq_time_seconds('10:15:30.5') == pytest.approx(36930.5)
    assert _acq_time_seconds(None) is None


# ── end-to-end pipeline on a synthetic 3-D acquisition ───────────────────────

def _synthetic_dce(model='Standard'):
    from mri_suite.dce.classes import DCE, DCEImage
    from mri_suite.dce.params import init_params

    n_tp, fd, ci = 60, 5.0, 4
    t = np.arange(n_tp) * fd
    hct, r, T10, tr_ms, fa = 0.45, 4.5, 1.2, 5.0, 15.0
    cp = _parker_cp(t / 60, t[ci] / 60, hct)
    Kt = np.array([0.1, 0.25, 0.5, 1.2]).reshape(2, 2, 1)
    ve = np.array([0.2, 0.3, 0.4, 0.5]).reshape(2, 2, 1)
    if model == 'Patlak':
        ct = np.stack([models.patlak(t / 60, cp, Ki=k, Vp=0.02, contrast_index=ci)
                       for k in Kt.ravel()])
    else:
        ct = np.stack([models.tofts(t / 60, cp, Kt=k, ve=v)
                       for k, v in zip(Kt.ravel(), ve.ravel())])
    R1 = 1 / T10 + r * ct
    th, TR = np.deg2rad(fa), tr_ms / 1000
    E = np.exp(-TR * R1)
    S = 1000 * np.sin(th) * (1 - E) / (1 - np.cos(th) * E)

    params = init_params()
    params.update(Model=model, AIF='Parker', PreContrastIndex=ci,
                  FrameDuration=fd, Hematocrit=hct, Relaxivity=r)
    params['FixedT1'].update(enabled=True, Tissue=T10 * 1000)   # ms
    params['MotionCorrection']['enabled'] = False
    img = DCEImage.from_array(S.reshape(2, 2, 1, n_tp), TR=tr_ms, FlipAngle=fa)
    return DCE(img, params=params), Kt, ve


def test_pipeline_recovers_ktrans_ve_on_3d_volume():
    dce, Kt, ve = _synthetic_dce('Standard')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = dce.run()
    np.testing.assert_allclose(res.maps['Kt'], Kt, rtol=1e-2)
    np.testing.assert_allclose(res.maps['ve'], ve, rtol=1e-2)
    np.testing.assert_allclose(res.maps['kep'], Kt / ve, rtol=2e-2)
    assert 'KtveCondMask' in res.maps


def test_pipeline_patlak_runs_without_kt_ve():
    dce, Kt, _ = _synthetic_dce('Patlak')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = dce.run()
    np.testing.assert_allclose(res.maps['Ki'], Kt, rtol=2e-2)
    assert 'kep' not in res.maps


# ── signal conversion, baseline, iAUGC ───────────────────────────────────────

def test_spgr_inversion_returns_nan_when_saturated():
    from mri_suite.dce.dce import convert_signal_to_r1
    s = np.array([[100.0, 100.0, 1e6]])
    r1 = convert_signal_to_r1(s, 100.0, 1.0, np.deg2rad(15), 0.005)
    assert np.isfinite(r1[0, 0]) and np.isnan(r1[0, 2])


def test_contrast_index_robust_to_noisy_baseline():
    from mri_suite.dce.dce import determine_contrast_index
    from mri_suite.dce.util import last_baseline_index
    rng = np.random.default_rng(0)
    y = np.r_[np.full(10, 100.0), 100 + 50 * (1 - np.exp(-np.arange(30) / 3))]
    y = y + rng.normal(0, 1.0, y.size)
    assert determine_contrast_index(y) in (8, 9, 10)
    assert last_baseline_index(np.r_[0.0, 5.0, 5.0]) == 0


def test_iaugc_includes_final_frame():
    from mri_suite.dce.dce import calculate_iaugcbn
    t = np.arange(11, dtype=float)
    cp = np.ones_like(t)
    ct = t[None, :]                       # ∫0..3 t dt / ∫0..3 1 dt = 4.5 / 3
    out = calculate_iaugcbn(t, cp, ct, ti=0, tf=3, contrast_index=0)
    assert out[0] == pytest.approx(1.5)


def test_convert_dce_to_conc_inclusive_baseline_and_3d_r10():
    from mri_suite.dce.dce import convert_dce_to_conc
    s = np.full((2, 2, 1, 6), 100.0)
    s[..., 2:] = 150.0                     # frames 0,1 baseline; index 1
    r10 = np.full((2, 2, 1), 1 / 1.2)
    ct = convert_dce_to_conc(s, 1, r10, np.deg2rad(15), 0.005, 4.5, 0.0)
    assert ct.shape == s.shape
    np.testing.assert_allclose(ct[..., :2], 0.0, atol=1e-12)
    assert np.all(ct[..., 2:] > 0)


# ── QC, T1, summary, IO, CLI, QIBA ───────────────────────────────────────────

def test_exchange_regime_labels():
    from mri_suite.dce.qc import annotate_exchange_regime
    kt = np.full((1, 1, 1), 0.1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        low_e = annotate_exchange_regime(kt, kt, flow_rate_ml_min=100.0)  # E = 0.1
    assert low_e['regime_map'][0, 0, 0] == 3       # permeability-limited


def test_roi_erosion_keeps_single_slice_roi():
    from mri_suite.dce.qc import erode_roi_mask
    mask = np.zeros((7, 7, 1), dtype=bool)
    mask[1:6, 1:6, 0] = True
    eroded = erode_roi_mask(mask, erosion_voxels=1)
    assert eroded.sum() == 9
    with pytest.raises(ValueError):
        erode_roi_mask(np.ones((1, 1, 1), dtype=bool), erosion_voxels=1)


def test_vfa_t1_handles_nan_and_empty_voxels():
    from mri_suite.dce.t1 import calculate_t1_from_vfa
    fa = np.array([2.0, 5.0, 10.0, 15.0])
    T1, TR = 1.0, 0.005
    E = np.exp(-TR / T1)
    th = np.deg2rad(fa)
    sig = 1000 * np.sin(th) * (1 - E) / (1 - np.cos(th) * E)
    im = np.tile(sig, (3, 1, 1, 1)).reshape(3, 1, 1, 4)
    im[1] = 0.0
    im[2, 0, 0, 1] = np.nan
    r10, s0 = calculate_t1_from_vfa(im, fa, TR)
    assert r10[0, 0, 0] == pytest.approx(1.0, rel=1e-6)
    assert np.isnan(r10[1, 0, 0]) and np.isnan(r10[2, 0, 0])


def test_summary_keeps_zero_estimates_and_counts_failures():
    from mri_suite.dce.summary import _roi_stats
    arr = np.array([0.0, 0.2, np.nan, 0.4, 0.0])
    mask = np.array([True, True, True, True, False])
    st = _roi_stats(arr, mask)
    assert st['n_voxels'] == 3 and st['n_failed'] == 1
    assert st['mean'] == pytest.approx(0.2)


def test_nifti_write_4d(tmp_path):
    from mri_suite.dce.io import nifti_read, nifti_write
    arr = np.random.default_rng(1).random((3, 4, 2, 5)).astype(np.float32)
    info = {'Spacing': [1.0, 2.0, 3.0], 'Origin': [0.0, 0.0, 0.0],
            'Direction': tuple(np.eye(3).ravel())}
    out = tmp_path / 'bins.nii.gz'
    nifti_write(str(out), arr, info)
    back, _ = nifti_read(str(out), orient=None)
    assert back.shape == arr.shape


def test_cli_option_parsing():
    from mri_suite.dce.cli import _parse_options
    assert _parse_options(['verbose=false', 'aff_sampling=32']) == {
        'verbose': False, 'aff_sampling': 32}
    assert _parse_options(['verbose', 'true']) == {'verbose': True}


def test_qiba_v9_sets_model():
    from mri_suite.dce.qiba import QIBAParameters
    assert QIBAParameters('9').Model == 'Standard'
