"""Tests for mri_suite.io.bids_output."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# ============================================================================
# BIDS output
# ============================================================================


class TestBIDS:
    def test_bids_filename_format(self, tmp_path):
        from mri_suite.io.bids_output import BIDSWriter

        writer = BIDSWriter(str(tmp_path / "bids"))
        arr = np.ones((4, 4, 3), dtype=np.float32)
        p = writer.write_map(
            arr,
            spacing=(1.5, 1.5, 4.0),
            origin=(0, 0, 0),
            subject_id="01",
            suffix="Ktmap",
            session_id="BL",
            space="individual",
            desc="Tofts",
        )
        fname = Path(p).name
        assert "sub-01" in fname
        assert "ses-BL" in fname
        assert "Ktmap" in fname
        assert fname.endswith(".nii.gz")

    def test_bids_json_sidecar_written(self, tmp_path):
        from mri_suite.io.bids_output import BIDSWriter

        writer = BIDSWriter(str(tmp_path / "bids"))
        arr = np.zeros((4, 4, 2), dtype=np.float32)
        p = writer.write_map(
            arr,
            (1, 1, 1),
            (0, 0, 0),
            subject_id="02",
            suffix="MDmap",
            meta={"Units": "mm2/s"},
        )
        jp = Path(p).with_suffix("").with_suffix(".json")
        assert jp.exists()
        sidecar = json.loads(jp.read_text())
        assert sidecar["Units"] == "mm2/s"
        assert "GeneratedBy" in sidecar

    def test_dataset_description(self, tmp_path):
        from mri_suite.io.bids_output import BIDSWriter

        writer = BIDSWriter(str(tmp_path / "bids"))
        p = writer.write_dataset_description(
            name="Test Dataset",
            authors=["Smith, J."],
        )
        assert Path(p).exists()
        desc = json.loads(Path(p).read_text())
        assert desc["Name"] == "Test Dataset"
        assert desc["BIDSVersion"] == "1.8.0"
