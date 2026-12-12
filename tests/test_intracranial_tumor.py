"""Tests for mri_suite.clinical.intracranial_tumor."""

from __future__ import annotations

import warnings

import ants
import numpy as np
import pytest

# ============================================================================
# intracranial_tumor — stateless helpers and TumorMasks
# ============================================================================


class TestVolumeFromMask:
    def test_zero_mask(self):
        from mri_suite.clinical.intracranial_tumor import volume_from_mask

        mask = np.zeros((5, 5, 5), dtype=bool)
        assert volume_from_mask(mask, (1.0, 1.0, 1.0)) == 0.0

    def test_unit_voxels(self):
        from mri_suite.clinical.intracranial_tumor import volume_from_mask

        mask = np.ones((4, 4, 4), dtype=bool)
        assert volume_from_mask(mask, (1.0, 1.0, 1.0)) == pytest.approx(64.0)

    def test_anisotropic_spacing(self):
        from mri_suite.clinical.intracranial_tumor import volume_from_mask

        mask = np.ones((2, 2, 2), dtype=bool)
        # 8 voxels × (1 × 2 × 3) mm³ = 48 mm³
        assert volume_from_mask(mask, (1.0, 2.0, 3.0)) == pytest.approx(48.0)

    def test_partial_mask(self):
        from mri_suite.clinical.intracranial_tumor import volume_from_mask

        mask = np.zeros((10, 10, 10), dtype=bool)
        mask[:3, :3, :3] = True  # 27 voxels
        assert volume_from_mask(mask, (1.0, 1.0, 1.0)) == pytest.approx(27.0)


class TestDiameterFromMask:
    def test_empty_mask_returns_zero(self):
        from mri_suite.clinical.intracranial_tumor import diameter_from_mask

        mask = np.zeros((5, 5, 5), dtype=bool)
        assert diameter_from_mask(mask, (1.0, 1.0, 1.0)) == 0.0

    def test_single_voxel(self):
        from mri_suite.clinical.intracranial_tumor import diameter_from_mask

        mask = np.zeros((5, 5, 5), dtype=bool)
        mask[2, 2, 2] = True
        assert diameter_from_mask(mask, (1.0, 1.0, 1.0)) == pytest.approx(1.0)

    def test_longest_axis_selected(self):
        from mri_suite.clinical.intracranial_tumor import diameter_from_mask

        mask = np.zeros((10, 10, 10), dtype=bool)
        mask[:8, 0, 0] = True  # 8 voxels along axis 0 → 8 mm
        mask[0, :3, 0] = True  # 3 voxels along axis 1 → 3 mm
        assert diameter_from_mask(mask, (1.0, 1.0, 1.0)) == pytest.approx(8.0)

    def test_specific_axis(self):
        from mri_suite.clinical.intracranial_tumor import diameter_from_mask

        mask = np.zeros((5, 5, 5), dtype=bool)
        mask[:4, :2, :1] = True
        # axis=1: 2 voxels × 2 mm = 4 mm
        assert diameter_from_mask(mask, (1.0, 2.0, 1.0), axis=1) == pytest.approx(4.0)


class TestHotspotMask:
    def test_output_shape_matches_input(self):
        from mri_suite.clinical.intracranial_tumor import hotspot_mask

        param = np.random.default_rng(0).random((5, 5, 5))
        roi = np.ones((5, 5, 5), dtype=bool)
        out = hotspot_mask(param, roi, percentile=90.0)
        assert out.shape == param.shape

    def test_hotspot_is_subset_of_roi(self):
        from mri_suite.clinical.intracranial_tumor import hotspot_mask

        param = np.arange(27, dtype=float).reshape(3, 3, 3)
        roi = np.zeros((3, 3, 3), dtype=bool)
        roi[:2, :, :] = True
        out = hotspot_mask(param, roi, percentile=90.0)
        assert np.all(out[~roi] == 0)

    def test_empty_roi_returns_zeros(self):
        from mri_suite.clinical.intracranial_tumor import hotspot_mask

        param = np.ones((4, 4, 4))
        roi = np.zeros((4, 4, 4), dtype=bool)
        out = hotspot_mask(param, roi)
        assert not np.any(out)

    def test_percentile_90_selects_top_10_pct(self):
        from mri_suite.clinical.intracranial_tumor import hotspot_mask

        param = np.arange(100, dtype=float).reshape(10, 10, 1)
        roi = np.ones((10, 10, 1), dtype=bool)
        out = hotspot_mask(param, roi, percentile=90.0)
        # top 10% of 100 = 10 voxels (values 90–99)
        assert out.sum() == pytest.approx(10, abs=2)


class TestNawmReference:
    def test_median_of_nawm(self):
        from mri_suite.clinical.intracranial_tumor import nawm_reference

        param = np.array([1.0, 2.0, 3.0, 4.0, 5.0]).reshape(5, 1, 1)
        nawm = np.ones((5, 1, 1), dtype=bool)
        assert nawm_reference(param, nawm, stat="median") == pytest.approx(3.0)

    def test_mean_of_nawm(self):
        from mri_suite.clinical.intracranial_tumor import nawm_reference

        param = np.array([2.0, 4.0]).reshape(2, 1, 1)
        nawm = np.ones((2, 1, 1), dtype=bool)
        assert nawm_reference(param, nawm, stat="mean") == pytest.approx(3.0)

    def test_empty_nawm_returns_nan_with_warning(self):
        from mri_suite.clinical.intracranial_tumor import nawm_reference

        param = np.ones((3, 3, 3))
        nawm = np.zeros((3, 3, 3), dtype=bool)
        with pytest.warns(UserWarning):
            result = nawm_reference(param, nawm)
        assert np.isnan(result)


class TestClassifyPseudoprogression:
    def test_no_biomarkers_returns_insufficient(self):
        from mri_suite.clinical.intracranial_tumor import classify_pseudoprogression

        out = classify_pseudoprogression()
        assert out["classification"] == "Insufficient_data"
        assert out["votes_psp"] == 0
        assert out["votes_tp"] == 0

    def test_low_rcbv_votes_psp(self):
        from mri_suite.clinical.intracranial_tumor import classify_pseudoprogression

        # rCBV < 1.47 → PsP
        out = classify_pseudoprogression(rcbv_et=0.8)
        assert out["biomarker_calls"]["rCBV"] == "PsP"

    def test_high_rcbv_votes_tp(self):
        from mri_suite.clinical.intracranial_tumor import classify_pseudoprogression

        # rCBV >= 1.47 → TP
        out = classify_pseudoprogression(rcbv_et=2.5)
        assert out["biomarker_calls"]["rCBV"] == "TP"

    def test_high_adc_votes_psp(self):
        from mri_suite.clinical.intracranial_tumor import classify_pseudoprogression

        # ADC >= 1.24e-3 → PsP
        out = classify_pseudoprogression(adc_et_mm2s=1.5e-3)
        assert out["biomarker_calls"]["ADC"] == "PsP"

    def test_low_adc_votes_tp(self):
        from mri_suite.clinical.intracranial_tumor import classify_pseudoprogression

        # ADC <= 1.00e-3 → TP
        out = classify_pseudoprogression(adc_et_mm2s=0.8e-3)
        assert out["biomarker_calls"]["ADC"] == "TP"

    def test_unanimous_psp_high_confidence(self):
        from mri_suite.clinical.intracranial_tumor import classify_pseudoprogression

        out = classify_pseudoprogression(rcbv_et=0.5, adc_et_mm2s=1.5e-3)
        assert out["classification"] == "PsP"
        assert out["confidence"] == "high"
        assert out["votes_psp"] == 2

    def test_unanimous_tp_high_confidence(self):
        from mri_suite.clinical.intracranial_tumor import classify_pseudoprogression

        out = classify_pseudoprogression(rcbv_et=2.5, adc_et_mm2s=0.8e-3)
        assert out["classification"] == "TP"
        assert out["confidence"] == "high"

    def test_result_has_required_keys(self):
        from mri_suite.clinical.intracranial_tumor import classify_pseudoprogression

        out = classify_pseudoprogression(rcbv_et=1.0)
        for key in (
            "classification",
            "confidence",
            "votes_psp",
            "votes_tp",
            "biomarker_calls",
            "rationale",
        ):
            assert key in out

    def test_volume_change_post_rt_window(self):
        from mri_suite.clinical.intracranial_tumor import classify_pseudoprogression

        # vol_change<=10% at <=12 wks → PsP
        out = classify_pseudoprogression(vol_change_pct=5.0, weeks_post_rt=8.0)
        assert out["biomarker_calls"]["vol_change"] == "PsP"

    def test_volume_change_ignored_outside_rt_window(self):
        from mri_suite.clinical.intracranial_tumor import classify_pseudoprogression

        # >12 weeks: no vol_change biomarker call
        out = classify_pseudoprogression(vol_change_pct=5.0, weeks_post_rt=20.0)
        assert "vol_change" not in out["biomarker_calls"]


class TestTumorMasks:
    def _make_masks(self):
        et = np.zeros((5, 5, 5), dtype=bool)
        tc = np.zeros((5, 5, 5), dtype=bool)
        wt = np.zeros((5, 5, 5), dtype=bool)
        et[2, 2, 2] = True
        tc[1:4, 1:4, 1:4] = True
        wt[:, :, :] = True
        return et, tc, wt

    def test_ptoe_is_wt_minus_tc(self):
        from mri_suite.clinical.intracranial_tumor import TumorMasks

        et, tc, wt = self._make_masks()
        tm = TumorMasks(et, tc, wt)
        expected = wt & ~tc
        np.testing.assert_array_equal(tm.PTOE, expected)

    def test_nec_is_tc_minus_et(self):
        from mri_suite.clinical.intracranial_tumor import TumorMasks

        et, tc, wt = self._make_masks()
        tm = TumorMasks(et, tc, wt)
        expected = tc & ~et
        np.testing.assert_array_equal(tm.NEC, expected)

    def test_volume_mm3_et(self):
        from mri_suite.clinical.intracranial_tumor import TumorMasks

        et, tc, wt = self._make_masks()
        tm = TumorMasks(et, tc, wt, spacing=(1.0, 1.0, 1.0))
        # ET has 1 voxel
        assert tm.volume_mm3("ET") == pytest.approx(1.0)

    def test_max_diameter_wt(self):
        from mri_suite.clinical.intracranial_tumor import TumorMasks

        et, tc, wt = self._make_masks()
        tm = TumorMasks(et, tc, wt, spacing=(1.0, 1.0, 1.0))
        # WT is 5×5×5 → max diameter = 5 mm
        assert tm.max_diameter_mm("WT") == pytest.approx(5.0)

    def test_summary_has_all_regions(self):
        from mri_suite.clinical.intracranial_tumor import TumorMasks

        et, tc, wt = self._make_masks()
        tm = TumorMasks(et, tc, wt)
        s = tm.summary()
        for region in ("ET", "TC", "WT", "PTOE", "NEC"):
            assert f"vol_mm3_{region}" in s
            assert f"max_diam_mm_{region}" in s

    def test_get_unknown_region_raises(self):
        from mri_suite.clinical.intracranial_tumor import TumorMasks

        et, tc, wt = self._make_masks()
        tm = TumorMasks(et, tc, wt)
        with pytest.raises(KeyError, match="Unknown region"):
            tm.get("INVALID")

    def test_bidim_product_et(self):
        from mri_suite.clinical.intracranial_tumor import TumorMasks

        # Axial ellipse with semi-axes 20 × 10 mm → diameters 40 × 20 mm
        yy, xx = np.mgrid[:96, :96] - 47.5
        disc = (xx / 20.0) ** 2 + (yy / 10.0) ** 2 <= 1
        et = np.zeros((96, 96, 5), dtype=bool)
        et[..., 1:4] = disc[..., None]
        tm = TumorMasks(et, et.copy(), et.copy(), spacing=(1.0, 1.0, 1.0))
        assert tm.bidim_product_mm2("ET") == pytest.approx(800.0, rel=0.05)


class TestComputeRcbvRatio:
    def test_normalises_by_nawm_median(self):
        from mri_suite.clinical.intracranial_tumor import compute_rcbv_ratio

        cbv = np.ones((3, 3, 3)) * 2.0
        nawm = np.ones((3, 3, 3), dtype=bool)
        roi = np.ones((3, 3, 3), dtype=bool)
        rcbv = compute_rcbv_ratio(cbv, nawm, roi)
        np.testing.assert_allclose(rcbv, 1.0)

    def test_zero_nawm_returns_raw_with_warning(self):
        from mri_suite.clinical.intracranial_tumor import compute_rcbv_ratio

        cbv = np.ones((3, 3, 3))
        nawm = np.zeros((3, 3, 3), dtype=bool)  # empty → ref=nan
        roi = np.ones((3, 3, 3), dtype=bool)
        with pytest.warns(UserWarning):
            rcbv = compute_rcbv_ratio(cbv, nawm, roi)
        np.testing.assert_array_equal(rcbv, cbv)


def _write(path, arr):
    ants.from_numpy(np.asarray(arr, dtype=np.float32)).to_file(str(path))
    return str(path)


def _brats_phantom():
    """Nested cubes: ET 6³ inside NCR 10³ inside ED 20³ (1 mm voxels)."""
    seg = np.zeros((32, 32, 32), np.int16)
    seg[6:26, 6:26, 6:26] = 2
    seg[11:21, 11:21, 11:21] = 1
    seg[13:19, 13:19, 13:19] = 9  # placeholder for ET label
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
        disc = xx**2 + yy**2 <= 10.0**2  # 20 mm diameter
        et = np.zeros((64, 64, 60), bool)
        et[..., 5:55] = disc[..., None]  # 50 mm tall
        tm = TumorMasks(et, et, et)
        ld, pd = tm.bidim_diameters_mm()
        assert ld == pytest.approx(20.0, rel=0.06)
        assert pd == pytest.approx(20.0, rel=0.06)

    def test_oblique_lesion(self):
        from mri_suite.clinical.intracranial_tumor import TumorMasks

        yy, xx = np.mgrid[:96, :96] - 47.5
        c = s = np.sqrt(0.5)
        xr, yr = xx * c + yy * s, -xx * s + yy * c
        ell = (xr / 20.0) ** 2 + (yr / 4.0) ** 2 <= 1  # 40 × 8 mm at 45°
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
        res, _ = self._assess(
            "RANO_BM",
            [
                ("BL", {"sum_longest_diam_mm": 30.0}),
                ("W8", {"sum_longest_diam_mm": 24.0}),
                ("W16", {"sum_longest_diam_mm": 20.0}),  # −33 % → PR
            ],
        )
        assert [r["response"] for r in res] == ["SD", "PR"]
        assert res[0]["metric"] == "sum_longest_diam_mm"

    def test_volume_fallback_uses_volumetric_thresholds(self):
        res, warns = self._assess(
            "RANO2010",
            [
                ("BL", {"et_volume_mm3": 1000.0}),
                ("W8", {"et_volume_mm3": 450.0}),  # −55 % volume → SD
                ("W16", {"et_volume_mm3": 585.0}),  # +30 % from nadir → SD
            ],
        )
        assert [r["response"] for r in res] == ["SD", "SD"]
        assert any("VOLUMETRIC" in w for w in warns)

    def test_non_measurable_baseline(self):
        res, warns = self._assess(
            "RANO2010",
            [
                ("BL", {"bidim_product_mm2": 25.0, "min_perp_diam_mm": 5.0}),
                ("W8", {"bidim_product_mm2": 36.0, "min_perp_diam_mm": 6.0}),
            ],
        )
        assert res[0]["response"] == "NonMeasurable"
        assert res[0]["measurable_baseline"] is False
        assert any("measurable" in w for w in warns)

    def test_cr_requires_off_steroids(self):
        rows = [("BL", {"bidim_product_mm2": 400.0}), ("W8", {"bidim_product_mm2": 0.0})]
        res_on, _ = self._assess("RANO2010", rows, steroids_stable=True)
        assert res_on[0]["response"] == "PR"
        res_off, _ = self._assess("RANO2010", rows, off_steroids=True)
        assert res_off[0]["response"] == "CR"

    def test_rano2010_thresholds_unchanged(self):
        res, _ = self._assess(
            "RANO2010",
            [
                ("BL", {"bidim_product_mm2": 400.0}),
                ("W8", {"bidim_product_mm2": 200.0}),  # −50 % → PR
                ("W16", {"bidim_product_mm2": 250.0}),  # +25 % from nadir → PD
            ],
        )
        assert [r["response"] for r in res] == ["PR", "PD"]
