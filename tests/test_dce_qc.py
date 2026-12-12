"""Tests for mri_suite.dce.qc."""

from __future__ import annotations

import numpy as np
import pytest


def test_roi_erosion_keeps_single_slice_roi():
    from mri_suite.dce.qc import erode_roi_mask

    mask = np.zeros((7, 7, 1), dtype=bool)
    mask[1:6, 1:6, 0] = True
    eroded = erode_roi_mask(mask, erosion_voxels=1)
    assert eroded.sum() == 9
    with pytest.raises(ValueError):
        erode_roi_mask(np.ones((1, 1, 1), dtype=bool), erosion_voxels=1)
