"""Tests for mri_suite.registration.atlas_registration."""

from __future__ import annotations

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
        rows = extract_roi_table(
            {"FA": param}, atlas, subject_id="sub01", session_id="BL", min_voxels=1
        )
        assert all(r["subject_id"] == "sub01" for r in rows)
        assert all(r["session_id"] == "BL" for r in rows)

    def test_custom_labels_used(self):
        from mri_suite.registration.atlas_registration import extract_roi_table

        atlas, param = self._make_inputs()
        labels = {1: "frontal", 2: "parietal", 3: "occipital"}
        rows = extract_roi_table({"T1": param}, atlas, atlas_labels=labels, min_voxels=1)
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
        rows = extract_roi_table({"T1": param, "FA": param * 0.01}, atlas, min_voxels=1)
        params_found = {r["param"] for r in rows}
        assert "T1" in params_found and "FA" in params_found
        assert len(rows) == 6  # 2 params × 3 labels


class TestMergeBilateral:
    def _make_lr_rows(self):
        return [
            {
                "subject_id": "s",
                "session_id": "BL",
                "param": "T1",
                "roi": "frontal_L",
                "n_voxels": 10,
                "mean": 800.0,
                "std": 20.0,
            },
            {
                "subject_id": "s",
                "session_id": "BL",
                "param": "T1",
                "roi": "frontal_R",
                "n_voxels": 10,
                "mean": 820.0,
                "std": 25.0,
            },
            {
                "subject_id": "s",
                "session_id": "BL",
                "param": "T1",
                "roi": "midline",
                "n_voxels": 5,
                "mean": 750.0,
                "std": 10.0,
            },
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
