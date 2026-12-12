"""segment_rodent_brain: the rat Otsu fallback works without ANTsPyNet."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from mri_suite.core.io import ImageGeometry, save_nifti
from mri_suite.segmentation.segmentation_ml import segment_rodent_brain


@pytest.fixture
def rat_image(tmp_path):
    """An ellipsoidal 'brain' (signal 800) in a darker 'head' (signal 200), with noise."""
    shape = (48, 48, 32)
    g = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    r2 = g[0] ** 2 + g[1] ** 2 + g[2] ** 2
    brain = r2 <= 0.6**2
    head = r2 <= 0.85**2
    img = np.where(brain, 800.0, np.where(head, 200.0, 0.0))
    img += np.random.default_rng(0).normal(0, 10, shape)
    path = tmp_path / "rat_T2w.nii.gz"
    save_nifti(
        np.abs(img).astype(np.float32),
        path,
        geometry=ImageGeometry((0.2, 0.2, 0.2)),
        provenance=False,
    )
    return path, brain, head


def test_rat_fallback_runs_without_antspynet(rat_image, tmp_path, monkeypatch):
    """Regression: the rat branch required ANTsPyNet before reaching its Otsu fallback."""
    import mri_suite.segmentation.segmentation_ml.rodent as rodent

    def no_antspynet():
        raise ImportError("antspynet is not installed")

    monkeypatch.setattr(rodent, "_require_antspynet", no_antspynet)
    path, brain, head = rat_image
    with pytest.warns(UserWarning, match="No ANTsPyNet rat brain model"):
        out = segment_rodent_brain(str(path), species="rat", outdir=str(tmp_path / "o"))
    assert out["method"] == "otsu_fallback"
    mask = out["brain_mask"]
    # A rough mask (Otsu, eroded by two voxels): inside the head, covering most of the brain.
    assert mask.any()
    assert not mask[~head].any()
    assert mask[brain].mean() > 0.5
    assert out["mask_path"] is not None


@pytest.mark.skipif(importlib.util.find_spec("antspynet") is not None, reason="antspynet installed")
def test_mouse_still_needs_antspynet(rat_image):
    path, _, _ = rat_image
    with pytest.raises(ImportError, match="antspynet"):
        segment_rodent_brain(str(path), species="mouse")
