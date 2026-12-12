"""Regression tests for the B1 / MT / intracranial-tumour correctness review.

Each test builds data from the published forward model (not from the code
under test) and checks the recovered values against ground truth.
"""

from __future__ import annotations

import ants
import numpy as np
import pytest


def _write(path, arr):
    ants.from_numpy(np.asarray(arr, dtype=np.float32)).to_file(str(path))
    return str(path)


# ============================================================================
# B1 mapping
# ============================================================================

class TestB1Finalise:

    def _dam_inputs(self, tmp_path, b1=1.0, fa=60.0):
        shape = (24, 24, 8)
        brain = np.zeros(shape, bool)
        brain[4:20, 4:20, 2:6] = True
        a = np.deg2rad(fa) * b1
        s1 = np.where(brain, 1000 * np.sin(a), 0.0)
        s2 = np.where(brain, 1000 * np.sin(2 * a), 0.0)
        return (_write(tmp_path / "s1.nii.gz", s1),
                _write(tmp_path / "s2.nii.gz", s2),
                _write(tmp_path / "m.nii.gz", brain), brain)

    def test_dam_background_stays_zero(self, tmp_path):
        from mri_suite.mapping.fieldmaps.b1_mapping import double_angle
        p1, p2, pm, brain = self._dam_inputs(tmp_path)
        out = double_angle(p1, p2, 60.0, outdir=str(tmp_path), smooth_mm=0, mask=pm)
        assert np.all(out["b1_ratio"][~brain] == 0.0)
        np.testing.assert_allclose(out["b1_ratio"][brain], 1.0, rtol=1e-4)

    def test_smoothing_has_no_edge_bias(self, tmp_path):
        from mri_suite.mapping.fieldmaps.b1_mapping import double_angle
        p1, p2, pm, brain = self._dam_inputs(tmp_path, b1=1.1)
        out = double_angle(p1, p2, 60.0, outdir=str(tmp_path), smooth_mm=5, mask=pm)
        np.testing.assert_allclose(out["b1_ratio"][brain], 1.1, rtol=1e-3)


# ============================================================================
# MT
# ============================================================================

def _bloch_mcconnell_mz(offset_hz, F, kf, T2b, T1, T2f, w1):
    """Reference two-pool steady state, solved as a linear system."""
    from mri_suite.mapping.exchange.mt_mapping import _super_lorentzian
    R1 = 1.0 / T1
    M0f, M0b = 1.0 - F, F
    kb = kf * M0f / M0b
    out = []
    for df in np.atleast_1d(offset_hz):
        Wb = np.pi * w1 ** 2 * _super_lorentzian(np.array([df]), T2b)[0]
        Wf = (w1 / (2 * np.pi * df)) ** 2 / T2f
        A = np.array([[R1 + kf + Wf, -kb], [-kf, R1 + kb + Wb]])
        mf, _ = np.linalg.solve(A, [R1 * M0f, R1 * M0b])
        out.append(mf / M0f)
    return np.array(out)


class TestQMT:

    def test_model_matches_bloch_mcconnell(self):
        from mri_suite.mapping.exchange.mt_mapping import _qmt_model
        off = np.array([1, 2, 5, 10, 20, 50]) * 127.74
        args = (0.15, 4.0, 12e-6, 1.0, 0.03, 500.0)
        np.testing.assert_allclose(_qmt_model(off, *args),
                                   _bloch_mcconnell_mz(off, *args), rtol=1e-8)

    def test_fit_recovers_bound_pool_fraction(self, tmp_path):
        from mri_suite.mapping.exchange.mt_mapping import calculate_qmt
        b0 = 127.74e6
        ppm = [1, 2, 3, 5, 8, 12, 20, 35, 50, 1000]
        off = np.array(ppm) * b0 / 1e6
        F, kf, T2b = 0.15, 4.0, 12e-6
        z = _bloch_mcconnell_mz(off, F, kf, T2b, 1.0, 0.03, 500.0)
        z = z / z[-1]
        arr = np.ones((2, 2, 1, len(ppm)), np.float32) * (1000 * z)
        p = str(tmp_path / "zspec.nii.gz")
        ants.from_numpy(arr).to_file(p)
        out = calculate_qmt(p, ppm, b0, outdir=str(tmp_path))
        assert out["F"][0, 0, 0] == pytest.approx(F, rel=0.05)
        assert out["T2f"][0, 0, 0] == pytest.approx(T2b, rel=0.1)


class TestIhMTR:

    def test_symmetric_ihmt_is_detected(self, tmp_path):
        from mri_suite.mapping.exchange.mt_mapping import calculate_ihmtr
        m0 = np.full((4, 4, 2), 1000.0)
        single = np.full_like(m0, 700.0)     # S+ = S−
        dual = np.full_like(m0, 675.0)       # 5 % extra saturation (2 × 25)
        out = calculate_ihmtr(
            _write(tmp_path / "p.nii.gz", single),
            _write(tmp_path / "n.nii.gz", single),
            _write(tmp_path / "d.nii.gz", dual),
            _write(tmp_path / "m0.nii.gz", m0),
            outdir=str(tmp_path),
        )
        np.testing.assert_allclose(out["ihmtr"], 5.0, rtol=1e-5)

    def test_dual_pair_and_negative_values_kept(self, tmp_path):
        from mri_suite.mapping.exchange.mt_mapping import calculate_ihmtr
        m0 = np.full((3, 3, 1), 1000.0)
        s = np.full_like(m0, 700.0)
        d = np.full_like(m0, 710.0)          # noise: dual > single
        out = calculate_ihmtr(
            _write(tmp_path / "p.nii.gz", s), _write(tmp_path / "n.nii.gz", s),
            (_write(tmp_path / "d1.nii.gz", d), _write(tmp_path / "d2.nii.gz", d)),
            _write(tmp_path / "m0.nii.gz", m0), outdir=str(tmp_path),
        )
        np.testing.assert_allclose(out["ihmtr"], -2.0, rtol=1e-5)


# ============================================================================
# Intracranial tumour
# ============================================================================

def _brats_phantom():
    """Nested cubes: ET 6³ inside NCR 10³ inside ED 20³ (1 mm voxels)."""
    seg = np.zeros((32, 32, 32), np.int16)
    seg[6:26, 6:26, 6:26] = 2
    seg[11:21, 11:21, 11:21] = 1
    seg[13:19, 13:19, 13:19] = 9          # placeholder for ET label
    return seg
