"""Tests for mri_suite.dce.fitting."""

from __future__ import annotations

import numpy as np
import pytest

from mri_suite.dce import fitting, models
from mri_suite.dce.aif import population_aif


def _parker_cp(t_min, t_arrival_min, hct=0.45):
    """Parker plasma AIF anchored at t_arrival_min, zero up to it (t in min)."""
    cb = population_aif(np.clip(t_min - t_arrival_min, 0.0, None))
    return np.where(t_min > t_arrival_min, cb, 0.0) / (1 - hct)


T_MIN = np.arange(0, 6, 5 / 60)                       # 5 s frames, minutes
CP = _parker_cp(T_MIN, T_MIN[5])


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
