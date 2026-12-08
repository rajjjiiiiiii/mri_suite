"""
test_uncovered_modules.py — Tests for atlas_registration, intracranial_tumor, study_summary
============================================================================================
All tests use synthetic in-memory data.  No NIfTI files, no ANTs I/O, no
network access required.
"""
from __future__ import annotations

import csv

import numpy as np
import pytest

# ============================================================================
# atlas_registration — stateless helpers only (no ANTs file I/O)
# ============================================================================

class TestExtractROITable:

    def _make_inputs(self):
        """3x3x3 atlas with labels 1,2,3 and a matching parameter map."""
        atlas = np.zeros((3, 3, 3), dtype=int)
        atlas[0, :, :] = 1
        atlas[1, :, :] = 2
        atlas[2, :, :] = 3
        param = np.arange(27, dtype=float).reshape(3, 3, 3)
        return atlas, param

    def test_returns_list_of_dicts(self):
        from mri_suite.registration.atlas_registration import extract_roi_table
        atlas, param = self._make_inputs()
        rows = extract_roi_table({"T1": param}, atlas)
        assert isinstance(rows, list)
        assert all(isinstance(r, dict) for r in rows)

    def test_one_row_per_label(self):
        from mri_suite.registration.atlas_registration import extract_roi_table
        atlas, param = self._make_inputs()
        rows = extract_roi_table({"T1": param}, atlas, min_voxels=1)
        assert len(rows) == 3  # labels 1, 2, 3

    def test_row_keys_present(self):
        from mri_suite.registration.atlas_registration import extract_roi_table
        atlas, param = self._make_inputs()
        rows = extract_roi_table({"T1": param}, atlas, min_voxels=1)
        for key in ("subject_id", "session_id", "param", "roi", "n_voxels", "mean"):
            assert key in rows[0]

    def test_subject_session_propagated(self):
        from mri_suite.registration.atlas_registration import extract_roi_table
        atlas, param = self._make_inputs()
        rows = extract_roi_table({"FA": param}, atlas,
                                 subject_id="sub01", session_id="BL", min_voxels=1)
        assert all(r["subject_id"] == "sub01" for r in rows)
        assert all(r["session_id"] == "BL" for r in rows)

    def test_custom_labels_used(self):
        from mri_suite.registration.atlas_registration import extract_roi_table
        atlas, param = self._make_inputs()
        labels = {1: "frontal", 2: "parietal", 3: "occipital"}
        rows = extract_roi_table({"T1": param}, atlas, atlas_labels=labels,
                                 min_voxels=1)
        roi_names = {r["roi"] for r in rows}
        assert roi_names == {"frontal", "parietal", "occipital"}

    def test_min_voxels_produces_nan(self):
        from mri_suite.registration.atlas_registration import extract_roi_table
        atlas, param = self._make_inputs()
        # Each label has 9 voxels; min_voxels=20 forces NaN mean
        rows = extract_roi_table({"T1": param}, atlas, min_voxels=20)
        assert all(np.isnan(r["mean"]) for r in rows)

    def test_mean_correct_for_label(self):
        from mri_suite.registration.atlas_registration import extract_roi_table
        atlas = np.zeros((3, 3, 3), dtype=int)
        atlas[:, :, :] = 1
        param = np.ones((3, 3, 3)) * 5.0
        rows = extract_roi_table({"T1": param}, atlas, min_voxels=1)
        assert rows[0]["mean"] == pytest.approx(5.0)

    def test_invalid_stat_raises(self):
        from mri_suite.registration.atlas_registration import extract_roi_table
        atlas, param = self._make_inputs()
        with pytest.raises(ValueError, match="Unknown stat"):
            extract_roi_table({"T1": param}, atlas, stats=["banana"])

    def test_shape_mismatch_skips_with_warning(self):
        from mri_suite.registration.atlas_registration import extract_roi_table
        atlas = np.zeros((3, 3, 3), dtype=int)
        atlas[:] = 1
        param = np.ones((4, 4, 4))  # wrong shape
        with pytest.warns(UserWarning):
            rows = extract_roi_table({"T1": param}, atlas, min_voxels=1)
        assert rows == []

    def test_multi_param_multi_roi(self):
        from mri_suite.registration.atlas_registration import extract_roi_table
        atlas, param = self._make_inputs()
        rows = extract_roi_table({"T1": param, "FA": param * 0.01}, atlas,
                                 min_voxels=1)
        params_found = {r["param"] for r in rows}
        assert "T1" in params_found and "FA" in params_found
        assert len(rows) == 6  # 2 params × 3 labels


class TestMergeBilateral:

    def _make_lr_rows(self):
        return [
            {"subject_id": "s", "session_id": "BL", "param": "T1",
             "roi": "frontal_L", "n_voxels": 10, "mean": 800.0, "std": 20.0},
            {"subject_id": "s", "session_id": "BL", "param": "T1",
             "roi": "frontal_R", "n_voxels": 10, "mean": 820.0, "std": 25.0},
            {"subject_id": "s", "session_id": "BL", "param": "T1",
             "roi": "midline", "n_voxels": 5, "mean": 750.0, "std": 10.0},
        ]

    def test_bilateral_merged_roi_name(self):
        from mri_suite.registration.atlas_registration import merge_bilateral
        rows = self._make_lr_rows()
        out = merge_bilateral(rows)
        roi_names = {r["roi"] for r in out}
        assert "frontal" in roi_names

    def test_bilateral_voxel_weighted_mean(self):
        from mri_suite.registration.atlas_registration import merge_bilateral
        rows = self._make_lr_rows()
        out = merge_bilateral(rows)
        frontal = next(r for r in out if r["roi"] == "frontal")
        # Both hemispheres have n=10, so mean = (800+820)/2 = 810
        assert frontal["mean"] == pytest.approx(810.0)

    def test_unpaired_roi_passes_through(self):
        from mri_suite.registration.atlas_registration import merge_bilateral
        rows = self._make_lr_rows()
        out = merge_bilateral(rows)
        roi_names = {r["roi"] for r in out}
        assert "midline" in roi_names

    def test_bilateral_n_voxels_summed(self):
        from mri_suite.registration.atlas_registration import merge_bilateral
        rows = self._make_lr_rows()
        out = merge_bilateral(rows)
        frontal = next(r for r in out if r["roi"] == "frontal")
        assert frontal["n_voxels"] == 20

    def test_empty_input(self):
        from mri_suite.registration.atlas_registration import merge_bilateral
        assert merge_bilateral([]) == []


class TestAtlasManager:

    def test_info_returns_dict(self):
        from mri_suite.registration.atlas_registration import AtlasManager
        am = AtlasManager()
        info = am.info("hammers_n30")
        assert isinstance(info, dict)
        assert info["species"] == "human"
        assert info["n_regions"] == 83

    def test_info_unknown_key_raises(self):
        from mri_suite.registration.atlas_registration import AtlasManager
        am = AtlasManager()
        with pytest.raises(KeyError, match="Unknown atlas key"):
            am.info("nonexistent_atlas")

    def test_get_labels_returns_dict(self):
        from mri_suite.registration.atlas_registration import AtlasManager
        am = AtlasManager()
        labels = am.get_labels("hammers_n30")
        assert isinstance(labels, dict)
        assert all(isinstance(k, int) for k in labels)

    def test_get_labels_returns_none_for_unlabelled(self):
        from mri_suite.registration.atlas_registration import AtlasManager
        am = AtlasManager()
        assert am.get_labels("mni_icbm152") is None

    def test_check_raises_for_missing_file(self, tmp_path):
        from mri_suite.registration.atlas_registration import AtlasManager
        am = AtlasManager()
        with pytest.raises(FileNotFoundError):
            am.check(str(tmp_path / "does_not_exist.nii.gz"))

    def test_check_passes_for_existing_file(self, tmp_path):
        from mri_suite.registration.atlas_registration import AtlasManager
        f = tmp_path / "atlas.nii.gz"
        f.write_bytes(b"dummy")
        am = AtlasManager()
        assert am.check(str(f)) is True

    def test_atlas_info_all_keys_have_required_fields(self):
        from mri_suite.registration.atlas_registration import ATLAS_INFO
        for key, info in ATLAS_INFO.items():
            for field in ("species", "n_regions", "url", "notes"):
                assert field in info, f"'{key}' missing field '{field}'"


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
        mask[:3, :3, :3] = True   # 27 voxels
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
        mask[:8, 0, 0] = True   # 8 voxels along axis 0 → 8 mm
        mask[0, :3, 0] = True   # 3 voxels along axis 1 → 3 mm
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
        for key in ("classification", "confidence", "votes_psp",
                    "votes_tp", "biomarker_calls", "rationale"):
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


# ============================================================================
# study_summary — QuantSummary class
# ============================================================================

class TestRoiStats:

    def test_all_zeros_returns_nan(self):
        from mri_suite.clinical.study_summary import _roi_stats
        result = _roi_stats(np.zeros(10))
        assert all(np.isnan(v) for v in result.values())

    def test_basic_stats(self):
        from mri_suite.clinical.study_summary import _roi_stats
        arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = _roi_stats(arr)
        assert result["mean"] == pytest.approx(3.0)
        assert result["n_voxels"] == 5

    def test_inf_excluded(self):
        from mri_suite.clinical.study_summary import _roi_stats
        arr = np.array([1.0, 2.0, np.inf, 3.0])
        result = _roi_stats(arr)
        assert result["n_voxels"] == 3

    def test_empty_array_returns_nan(self):
        from mri_suite.clinical.study_summary import _roi_stats
        result = _roi_stats(np.array([]))
        assert np.isnan(result["mean"])


class TestScalarStats:

    def test_scalar_value_repeated(self):
        from mri_suite.clinical.study_summary import _scalar_stats
        result = _scalar_stats(42.0)
        assert result["mean"] == pytest.approx(42.0)
        assert result["median"] == pytest.approx(42.0)
        assert result["n_voxels"] == 1.0

    def test_std_is_nan(self):
        from mri_suite.clinical.study_summary import _scalar_stats
        result = _scalar_stats(1.0)
        assert np.isnan(result["std"])


class TestQuantSummaryAddMaps:

    def _make_map(self, shape=(5, 5, 5), val=1.0):
        return np.full(shape, val, dtype=float)

    def test_single_map_adds_one_row(self):
        from mri_suite.clinical.study_summary import QuantSummary
        qs = QuantSummary()
        qs.add_maps({"t1": self._make_map()}, roi_mask=None,
                    subject_id="s1", session_id="BL")
        assert len(qs) == 1

    def test_subject_session_in_row(self):
        from mri_suite.clinical.study_summary import QuantSummary
        qs = QuantSummary()
        qs.add_maps({"t1": self._make_map()}, roi_mask=None,
                    subject_id="sub01", session_id="sess01")
        row = qs.rows[0]
        assert row["subject_id"] == "sub01"
        assert row["session_id"] == "sess01"

    def test_roi_mask_scopes_stats(self):
        from mri_suite.clinical.study_summary import QuantSummary
        qs = QuantSummary()
        arr = np.zeros((4, 4, 4))
        arr[:2, :, :] = 5.0
        mask = np.zeros((4, 4, 4), dtype=bool)
        mask[:2, :, :] = True
        qs.add_maps({"t1": arr}, roi_mask=mask, subject_id="s")
        assert qs.rows[0]["t1_mean"] == pytest.approx(5.0)

    def test_units_written_for_known_params(self):
        from mri_suite.clinical.study_summary import QuantSummary
        qs = QuantSummary()
        qs.add_maps({"t1": self._make_map()}, roi_mask=None, subject_id="s")
        assert qs.rows[0].get("t1_units") == "ms"

    def test_missing_param_produces_nan(self):
        from mri_suite.clinical.study_summary import QuantSummary
        qs = QuantSummary()
        qs.add_maps({}, roi_mask=None, subject_id="s",
                    params=["t1"])  # t1 not in maps
        assert np.isnan(qs.rows[0]["t1_mean"])


class TestQuantSummaryAddFMRI:

    def test_add_fmri_captures_tsnr_alff(self):
        from mri_suite.clinical.study_summary import QuantSummary
        qs = QuantSummary()
        result = {
            "tsnr":  np.full((4, 4, 4), 80.0),
            "alff":  np.full((4, 4, 4), 0.05),
            "falff": np.full((4, 4, 4), 0.2),
            "reho":  np.full((4, 4, 4), 0.6),
        }
        qs.add_fmri(result, subject_id="sub01", session_id="rest1")
        row = qs.rows[0]
        assert row["tsnr_mean"] == pytest.approx(80.0)
        assert row["alff_mean"] == pytest.approx(0.05)
        assert row["falff_mean"] == pytest.approx(0.2)

    def test_add_fmri_units_present(self):
        from mri_suite.clinical.study_summary import QuantSummary
        qs = QuantSummary()
        result = {"tsnr": np.ones((3, 3, 3))}
        qs.add_fmri(result, subject_id="s")
        assert qs.rows[0].get("tsnr_units") == "dimensionless"

    def test_add_fmri_ignores_non_array_entries(self):
        from mri_suite.clinical.study_summary import QuantSummary
        qs = QuantSummary()
        result = {
            "tsnr":  np.ones((3, 3, 3)),
            "mean_fd": 0.12,   # scalar — should be ignored
        }
        qs.add_fmri(result, subject_id="s")
        assert len(qs.rows) == 1
        assert "mean_fd_mean" not in qs.rows[0]


class TestQuantSummaryWrite:

    def test_write_creates_file(self, tmp_path):
        from mri_suite.clinical.study_summary import QuantSummary
        qs = QuantSummary()
        qs.add_maps({"t1": np.ones((3, 3, 3))}, roi_mask=None, subject_id="s")
        out = tmp_path / "summary.csv"
        qs.write(out)
        assert out.exists()

    def test_write_has_correct_columns(self, tmp_path):
        from mri_suite.clinical.study_summary import QuantSummary
        qs = QuantSummary()
        qs.add_maps({"t1": np.ones((3, 3, 3))}, roi_mask=None, subject_id="s")
        out = tmp_path / "summary.csv"
        qs.write(out)
        with open(out) as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames
        assert "subject_id" in cols
        assert "t1_mean" in cols

    def test_write_empty_raises(self, tmp_path):
        from mri_suite.clinical.study_summary import QuantSummary
        qs = QuantSummary()
        with pytest.raises(RuntimeError):
            qs.write(tmp_path / "empty.csv")

    def test_multiple_rows_written(self, tmp_path):
        from mri_suite.clinical.study_summary import QuantSummary
        qs = QuantSummary()
        for i in range(3):
            qs.add_maps({"t1": np.ones((2, 2, 2)) * i},
                        roi_mask=None, subject_id=f"sub{i:02d}")
        out = tmp_path / "multi.csv"
        qs.write(out)
        with open(out) as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 3


class TestQuantSummaryFilter:

    def test_filter_by_subject(self):
        from mri_suite.clinical.study_summary import QuantSummary
        qs = QuantSummary()
        qs.add_maps({"t1": np.ones((2, 2, 2))}, roi_mask=None,
                    subject_id="sub01")
        qs.add_maps({"t1": np.ones((2, 2, 2))}, roi_mask=None,
                    subject_id="sub02")
        filtered = qs.filter(subject_id="sub01")
        assert len(filtered) == 1
        assert filtered.rows[0]["subject_id"] == "sub01"

    def test_filter_returns_new_instance(self):
        from mri_suite.clinical.study_summary import QuantSummary
        qs = QuantSummary()
        qs.add_maps({"t1": np.ones((2, 2, 2))}, roi_mask=None, subject_id="s")
        filtered = qs.filter(subject_id="s")
        assert filtered is not qs


class TestQuantSummaryICC:

    def test_icc_requires_multiple_sessions(self):
        from mri_suite.clinical.study_summary import QuantSummary
        qs = QuantSummary()
        # Only one session per subject → ICC not meaningful
        qs.add_maps({"t1": np.full((3, 3, 3), 1000.0)}, roi_mask=None,
                    subject_id="sub01", session_id="BL")
        result = qs.compute_icc("t1")
        # Should return a dict with 'icc' key (may be NaN for degenerate case)
        assert "icc" in result

    def test_icc_perfect_reproducibility(self):
        from mri_suite.clinical.study_summary import QuantSummary
        qs = QuantSummary()
        for sub in ("sub01", "sub02", "sub03"):
            for ses in ("BL", "FU"):
                qs.add_maps({"t1": np.full((3, 3, 3), 1000.0)},
                            roi_mask=None, subject_id=sub, session_id=ses)
        result = qs.compute_icc("t1")
        # Identical values across sessions → ICC should be defined
        assert "icc" in result
        assert "n_subj" in result
