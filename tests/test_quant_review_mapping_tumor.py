"""Regression tests for the B1 / MT / intracranial-tumour correctness review.

Each test builds data from the published forward model (not from the code
under test) and checks the recovered values against ground truth.
"""

from __future__ import annotations

import warnings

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


class TestBratsConventions:

    @pytest.mark.parametrize("et_label,convention", [(4, "brats2021"), (3, "brats2023")])
    def test_subregion_volumes(self, tmp_path, et_label, convention):
        from mri_suite.clinical.intracranial_tumor import TumorMasks
        seg = _brats_phantom()
        seg[seg == 9] = et_label
        p = _write(tmp_path / "seg.nii.gz", seg)
        for conv in ("auto", convention):
            tm = TumorMasks.from_brats_seg(p, convention=conv)
            assert tm.volume_mm3("ET") == pytest.approx(216.0)
            assert tm.volume_mm3("TC") == pytest.approx(1000.0)
            assert tm.volume_mm3("WT") == pytest.approx(8000.0)

    def test_no_et_case(self, tmp_path):
        from mri_suite.clinical.intracranial_tumor import TumorMasks
        seg = _brats_phantom()
        seg[seg == 9] = 1
        tm = TumorMasks.from_brats_seg(_write(tmp_path / "s.nii.gz", seg))
        assert tm.volume_mm3("ET") == 0.0
        assert tm.volume_mm3("TC") == pytest.approx(1000.0)
        assert tm.volume_mm3("WT") == pytest.approx(8000.0)


class TestBidimMeasurement:

    def test_slice_extent_is_ignored(self):
        from mri_suite.clinical.intracranial_tumor import TumorMasks
        yy, xx = np.mgrid[:64, :64] - 31.5
        disc = xx ** 2 + yy ** 2 <= 10.0 ** 2          # 20 mm diameter
        et = np.zeros((64, 64, 60), bool)
        et[..., 5:55] = disc[..., None]                 # 50 mm tall
        tm = TumorMasks(et, et, et)
        ld, pd = tm.bidim_diameters_mm()
        assert ld == pytest.approx(20.0, rel=0.06)
        assert pd == pytest.approx(20.0, rel=0.06)

    def test_oblique_lesion(self):
        from mri_suite.clinical.intracranial_tumor import TumorMasks
        yy, xx = np.mgrid[:96, :96] - 47.5
        c = s = np.sqrt(0.5)
        xr, yr = xx * c + yy * s, -xx * s + yy * c
        ell = (xr / 20.0) ** 2 + (yr / 4.0) ** 2 <= 1   # 40 × 8 mm at 45°
        et = np.zeros((96, 96, 3), bool)
        et[..., 1] = ell
        ld, pd = TumorMasks(et, et, et).bidim_diameters_mm()
        assert ld == pytest.approx(40.0, rel=0.05)
        assert pd == pytest.approx(8.0, rel=0.15)


class TestRANOAssessor:

    def _assess(self, criteria, rows, **kw):
        from mri_suite.clinical.intracranial_tumor import RANOAssessor
        ra = RANOAssessor("s", criteria=criteria)
        for tp, data in rows:
            ra.add_timepoint(tp, **data, **kw)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = ra.assess()
        return res, [str(x.message) for x in w]

    def test_rano_bm_uses_sum_of_longest_diameters(self):
        # LD −20 % → SD under RANO-BM (threshold −30 % on LD)
        res, _ = self._assess("RANO_BM", [
            ("BL", {"sum_longest_diam_mm": 30.0}),
            ("W8", {"sum_longest_diam_mm": 24.0}),
            ("W16", {"sum_longest_diam_mm": 20.0}),   # −33 % → PR
        ])
        assert [r["response"] for r in res] == ["SD", "PR"]
        assert res[0]["metric"] == "sum_longest_diam_mm"

    def test_volume_fallback_uses_volumetric_thresholds(self):
        res, warns = self._assess("RANO2010", [
            ("BL", {"et_volume_mm3": 1000.0}),
            ("W8", {"et_volume_mm3": 450.0}),    # −55 % volume → SD
            ("W16", {"et_volume_mm3": 585.0}),   # +30 % from nadir → SD
        ])
        assert [r["response"] for r in res] == ["SD", "SD"]
        assert any("VOLUMETRIC" in w for w in warns)

    def test_non_measurable_baseline(self):
        res, warns = self._assess("RANO2010", [
            ("BL", {"bidim_product_mm2": 25.0, "min_perp_diam_mm": 5.0}),
            ("W8", {"bidim_product_mm2": 36.0, "min_perp_diam_mm": 6.0}),
        ])
        assert res[0]["response"] == "NonMeasurable"
        assert res[0]["measurable_baseline"] is False
        assert any("measurable" in w for w in warns)

    def test_cr_requires_off_steroids(self):
        rows = [("BL", {"bidim_product_mm2": 400.0}),
                ("W8", {"bidim_product_mm2": 0.0})]
        res_on, _ = self._assess("RANO2010", rows, steroids_stable=True)
        assert res_on[0]["response"] == "PR"
        res_off, _ = self._assess("RANO2010", rows, off_steroids=True)
        assert res_off[0]["response"] == "CR"

    def test_rano2010_thresholds_unchanged(self):
        res, _ = self._assess("RANO2010", [
            ("BL", {"bidim_product_mm2": 400.0}),
            ("W8", {"bidim_product_mm2": 200.0}),   # −50 % → PR
            ("W16", {"bidim_product_mm2": 250.0}),  # +25 % from nadir → PD
        ])
        assert [r["response"] for r in res] == ["PR", "PD"]
