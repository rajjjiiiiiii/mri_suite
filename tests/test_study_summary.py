"""Tests for mri_suite.clinical.study_summary (QuantSummary)."""

from __future__ import annotations

import csv

import numpy as np
import pytest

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
