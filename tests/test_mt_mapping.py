"""Tests for mri_suite.mapping.exchange.mt_mapping."""

from __future__ import annotations

import json

import ants
import numpy as np
import pytest


def _write(path, arr):
    ants.from_numpy(np.asarray(arr, dtype=np.float32)).to_file(str(path))
    return str(path)


def _bloch_mcconnell_mz(offset_hz, F, kf, T2b, T1, T2f, w1):
    """Reference two-pool steady state, solved as a linear system."""
    from mri_suite.mapping.exchange.mt_mapping import _super_lorentzian

    R1 = 1.0 / T1
    M0f, M0b = 1.0 - F, F
    kb = kf * M0f / M0b
    out = []
    for df in np.atleast_1d(offset_hz):
        Wb = np.pi * w1**2 * _super_lorentzian(np.array([df]), T2b)[0]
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
        np.testing.assert_allclose(
            _qmt_model(off, *args), _bloch_mcconnell_mz(off, *args), rtol=1e-8
        )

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
        single = np.full_like(m0, 700.0)  # S+ = S−
        dual = np.full_like(m0, 675.0)  # 5 % extra saturation (2 × 25)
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
        d = np.full_like(m0, 710.0)  # noise: dual > single
        out = calculate_ihmtr(
            _write(tmp_path / "p.nii.gz", s),
            _write(tmp_path / "n.nii.gz", s),
            (_write(tmp_path / "d1.nii.gz", d), _write(tmp_path / "d2.nii.gz", d)),
            _write(tmp_path / "m0.nii.gz", m0),
            outdir=str(tmp_path),
        )
        np.testing.assert_allclose(out["ihmtr"], -2.0, rtol=1e-5)


def _make_nifti(arr, tmp_path, name="test.nii.gz"):
    path = str(tmp_path / name)
    ants.from_numpy(arr.astype(np.float32)).to_file(path)
    stem = name.split(".")[0]
    (tmp_path / f"{stem}.json").write_text(
        json.dumps(
            {
                "SeriesInstanceUID": "1.2.3.4.5",
                "SOPInstanceUID": "1.2.3.4.6",
                "SeriesDescription": "TEST",
            }
        )
    )
    return path


# ============================================================================
# MTR ground truth
# ============================================================================


class TestMT:
    def test_mtr_formula(self, tmp_path):
        from mri_suite.mapping.exchange.mt_mapping import calculate_mtr

        m0_val = 1000.0
        msat_val = 800.0
        expected_mtr = (m0_val - msat_val) / m0_val * 100.0  # 20%

        m0 = np.full((4, 4, 1), m0_val, dtype=np.float32)
        msat = np.full((4, 4, 1), msat_val, dtype=np.float32)

        on_path = _make_nifti(msat, tmp_path, "mt_on.nii.gz")
        off_path = _make_nifti(m0, tmp_path, "mt_off.nii.gz")

        out = calculate_mtr(on_path, off_path, outdir=str(tmp_path / "out"))
        mtr = out["mtr"][out["mtr"] > 0]
        assert np.allclose(mtr, expected_mtr, atol=0.1)
