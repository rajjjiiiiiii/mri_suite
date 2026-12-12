"""Tests for mri_suite.segmentation.segmentation_ml that need no antspynet weights."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import ants
import numpy as np
import pytest

# ============================================================================
# segmentation_ml tests (pure logic — no antspynet weights needed)
# ============================================================================

class TestSegmentationML:
    """
    Tests for segmentation_ml.py that do not require antspynet weights.
    They verify the module structure, ATROPOS_LABELS, DEEPFLASH_LABELS,
    TUMOR_LABELS constants, and the _require_antspynet error path.
    """

    def test_atropos_labels_complete(self):
        """ATROPOS_LABELS must have 7 entries (0–6)."""
        from mri_suite.segmentation.segmentation_ml import ATROPOS_LABELS
        assert len(ATROPOS_LABELS) == 7
        assert ATROPOS_LABELS[0] == "background"
        assert ATROPOS_LABELS[3] == "WM"
        assert ATROPOS_LABELS[2] == "cortical_GM"

    def test_atropos_wm_label_constant(self):
        from mri_suite.segmentation.segmentation_ml import ATROPOS_LABELS, ATROPOS_WM_LABEL
        assert ATROPOS_LABELS[ATROPOS_WM_LABEL] == "WM"

    def test_deepflash_labels_nonempty(self):
        from mri_suite.segmentation.segmentation_ml import DEEPFLASH_LABELS
        assert len(DEEPFLASH_LABELS) >= 8
        assert DEEPFLASH_LABELS[0] == "background"
        # Key subfields must be present
        label_vals = list(DEEPFLASH_LABELS.values())
        assert any("entorhinal" in v.lower() for v in label_vals)
        assert any("CA1" in v or "ca1" in v.lower() for v in label_vals)

    def test_tumor_labels_three_regions(self):
        from mri_suite.segmentation.segmentation_ml import TUMOR_LABELS
        assert TUMOR_LABELS[0] == "background"
        assert "enhancing" in TUMOR_LABELS[1].lower()
        assert "core"      in TUMOR_LABELS[2].lower()
        assert "whole"     in TUMOR_LABELS[3].lower()

    def test_wmh_model_list(self):
        from mri_suite.segmentation.segmentation_ml import WMH_MODELS
        for m in ["sysu", "hypermapp3r", "shiva", "antsxnet"]:
            assert m in WMH_MODELS

    def test_require_antspynet_raises_import_error(self, monkeypatch):
        """_require_antspynet must raise ImportError with helpful message."""
        import builtins
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "antspynet":
                raise ImportError("No module named 'antspynet'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)

        # Clear cached import if present
        import sys
        sys.modules.pop("antspynet", None)

        from mri_suite.segmentation.segmentation_ml import _require_antspynet
        with pytest.raises(ImportError, match="antspynet"):
            _require_antspynet()

    def test_out_helper_correct_path(self, tmp_path):
        """_out() should build a correctly formed output path."""
        from mri_suite.segmentation.segmentation_ml import _out
        src    = str(tmp_path / "sub01_T1w.nii.gz")
        result = _out(str(tmp_path), src, "brain_mask")
        assert "brain_mask" in result
        assert result.endswith(".nii.gz")
        assert "sub01_T1w" in result

    def test_load_save_roundtrip(self, tmp_path):
        """_load and _save should roundtrip a numpy array."""
        from mri_suite.segmentation.segmentation_ml import _load, _save
        arr = np.random.default_rng(0).uniform(0, 1, (8, 8, 4)).astype(np.float32)
        path = str(tmp_path / "test.nii.gz")
        ants.from_numpy(arr).to_file(path)
        _, loaded_arr, sp, or_ = _load(path)
        assert np.allclose(loaded_arr, arr, atol=1e-5)

        out_path = str(tmp_path / "saved.nii.gz")
        _save(arr * 2, sp, or_, out_path, {"test": True})
        _, saved_arr, _, _ = _load(out_path)
        assert np.allclose(saved_arr, arr * 2, atol=1e-5)
        assert (tmp_path / "saved.json").exists()

    def test_save_writes_json_sidecar(self, tmp_path):
        """_save must write a JSON sidecar alongside every NIfTI."""
        from mri_suite.segmentation.segmentation_ml import _save
        arr  = np.zeros((4, 4, 2), dtype=np.float32)
        path = str(tmp_path / "out.nii.gz")
        ants.from_numpy(arr).to_file(path)   # create first
        _save(arr, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), path,
              {"Method": "test", "Value": 42})
        jp = tmp_path / "out.json"
        assert jp.exists()
        data = json.loads(jp.read_text())
        assert data["Method"] == "test"
        assert data["Value"] == 42

    def test_segment_brain_result_keys(self, monkeypatch):
        """segment_brain must return a dict with all required keys."""
        # Patch antspynet so the function runs without real weights
        import sys
        import types
        fake_apn = types.ModuleType("antspynet")
        fake_prob = ants.from_numpy(np.ones((4, 4, 2), dtype=np.float32) * 0.9)
        fake_apn.brain_extraction = lambda im, modality, verbose: fake_prob
        sys.modules["antspynet"] = fake_apn

        from importlib import reload

        import mri_suite.segmentation.segmentation_ml as sml
        reload(sml)

        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "T1.nii.gz")
            ants.from_numpy(np.ones((4, 4, 2), dtype=np.float32) * 500).to_file(path)
            result = sml.segment_brain(path, modality="t1", outdir=tmp)

        for key in ["brain_mask", "masked_image", "probability_map",
                    "mask_path", "masked_path"]:
            assert key in result, f"Missing key: {key}"
        assert result["brain_mask"].dtype == bool
        assert result["brain_mask"].shape == (4, 4, 2)
        assert result["brain_mask"].all()   # all > 0.5 since prob = 0.9
