"""Tests for DCE signal-to-concentration conversion and T1 handling."""

from __future__ import annotations

import numpy as np
import pytest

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
