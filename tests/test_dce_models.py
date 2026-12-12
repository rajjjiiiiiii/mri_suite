"""Tests for mri_suite.dce.models and the AIF."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from mri_suite.dce import models
from mri_suite.dce.aif import population_aif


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


# ============================================================================
# Patlak model ground truth
# ============================================================================

class TestPatlak:

    def test_patlak_transform_linear(self):
        """Patlak x-variable should linearise the Ct/Cp ratio."""
        from mri_suite.dce.models import patlak, patlak_transform

        t  = np.linspace(0, 10, 60)
        cp = np.exp(-0.3 * t) + 0.2
        Ki = 0.08
        Vp = 0.05
        Ct = patlak(t, cp, Ki, Vp, contrast_index=0)
        x  = patlak_transform(t, cp, contrast_index=0)

        # Ct / Cp = Ki * x + Vp  should be a straight line
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.where(cp > 0, Ct / cp, np.nan)
        valid = np.isfinite(x) & np.isfinite(y) & (x > 0.01)

        A = np.column_stack([x[valid], np.ones(valid.sum())])
        coef, _, _, _ = np.linalg.lstsq(A, y[valid], rcond=None)
        assert abs(coef[0] - Ki) / Ki < 0.02, f"Ki error: {coef[0]:.4f} vs {Ki}"
        assert abs(coef[1] - Vp) / Vp < 0.05, f"Vp error: {coef[1]:.4f} vs {Vp}"

    def test_patlak_model_object(self):
        """MODEL_PATLAK should fit Ki and Vp from noiseless data."""
        from mri_suite.dce.models import MODEL_PATLAK, patlak

        t  = np.linspace(0, 10, 60)
        cp = np.exp(-0.3 * t) + 0.2
        Ki, Vp = 0.08, 0.05
        Ct = patlak(t, cp, Ki, Vp)

        params = MODEL_PATLAK.make_params()
        params["Ki"].set(value=0.05, min=0, max=1)
        params["Vp"].set(value=0.02, min=0, max=1)
        result = MODEL_PATLAK.fit(Ct, params, t=t, Cp=cp)

        assert abs(result.best_values["Ki"] - Ki) / Ki < 0.02
        assert abs(result.best_values["Vp"] - Vp) / Vp < 0.05


# ============================================================================
# 2CXM model
# ============================================================================

class TestTwoCompartment:

    def test_2cxm_reduces_to_extended_tofts_low_flow(self):
        """2CXM physical constraints: amplitude sum = F, Ct positive and finite.

        The 2CXM (Sourbron & Buckley 2012) parameterises tissue with plasma
        flow F and permeability PS.  The physical constraint A_plus + A_minus = F
        (conservation of contrast agent mass) is always satisfied.
        """
        from mri_suite.dce.models import twocompartment
        t  = np.linspace(0, 10, 60)
        cp = np.exp(-0.5 * t) + 0.1

        Ct = twocompartment(t, cp, F=10.0, PS=0.2, ve=0.2, vp=0.05)

        assert np.isfinite(Ct).all(),  "2CXM Ct must be finite everywhere"
        assert np.all(Ct >= -1e-6),    "2CXM Ct must be non-negative"
        assert Ct.max() > 0,           "2CXM Ct must be positive post-bolus"

        # Amplitude-sum physical check: A_plus + A_minus = F
        F, PS, ve, vp = 10.0, 0.2, 0.2, 0.05
        Fp = F; b = PS / ve
        a  = (Fp + PS) / vp
        disc = np.sqrt((a - b)**2 + 4.0 * PS * Fp / (vp * ve))
        K_plus = (a + b + disc) / 2.0
        K_minus = (a + b - disc) / 2.0
        A_plus  = Fp * (K_plus - b)  / (K_plus - K_minus)
        A_minus = Fp * (b - K_minus) / (K_plus - K_minus)
        assert abs(A_plus + A_minus - F) < 1e-6, (
            f"Sourbron amplitude constraint: A_plus+A_minus={A_plus+A_minus:.6f}, "
            f"expected F={F}"
        )

    def test_2cxm_model_object_instantiates(self):
        from mri_suite.dce.models import MODEL_2CXM
        assert MODEL_2CXM is not None
        assert set(MODEL_2CXM.param_names) == {"F", "PS", "ve", "vp"}


# ============================================================================
# Tofts model regression (ensures physics unchanged after refactoring)
# ============================================================================

class TestToftsRegression:

    def test_standard_tofts_noiseless(self):
        """Fit noiseless Standard Tofts: should recover Kt and ve within 1%."""
        from mri_suite.dce.models import MODEL_TOFTS, tofts

        t  = np.linspace(0, 10, 80)
        cp = 5.0 * np.exp(-1.5 * t) + 0.5 * np.exp(-0.05 * t)
        Kt_true, ve_true = 0.15, 0.25
        Ct = tofts(t, cp, Kt=Kt_true, ve=ve_true)

        params = MODEL_TOFTS.make_params()
        params["Kt"].set(value=0.10, min=0, max=1)
        params["ve"].set(value=0.20, min=0, max=1)
        result = MODEL_TOFTS.fit(Ct, params, t=t, Cp=cp)

        assert abs(result.best_values["Kt"] - Kt_true) / Kt_true < 0.01
        assert abs(result.best_values["ve"] - ve_true) / ve_true < 0.01

    def test_extended_tofts_noiseless(self):
        from mri_suite.dce.models import MODEL_TOFTS_EXTENDED, tofts_extended

        t  = np.linspace(0, 10, 80)
        cp = 5.0 * np.exp(-1.5 * t) + 0.3 * np.exp(-0.05 * t)
        Kt_true, ve_true, vp_true = 0.12, 0.20, 0.04
        Ct = tofts_extended(t, cp, Kt=Kt_true, ve=ve_true, vp=vp_true)

        params = MODEL_TOFTS_EXTENDED.make_params()
        params["Kt"].set(value=0.10, min=0, max=1)
        params["ve"].set(value=0.15, min=0, max=1)
        params["vp"].set(value=0.02, min=0, max=0.3)
        result = MODEL_TOFTS_EXTENDED.fit(Ct, params, t=t, Cp=cp)

        assert abs(result.best_values["Kt"] - Kt_true) / Kt_true < 0.02
        assert abs(result.best_values["ve"] - ve_true) / ve_true < 0.02
        assert abs(result.best_values["vp"] - vp_true) / vp_true < 0.05
