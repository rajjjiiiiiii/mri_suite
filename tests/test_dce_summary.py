"""Tests for mri_suite.dce.summary."""

from __future__ import annotations

import numpy as np
import pytest


def test_summary_keeps_zero_estimates_and_counts_failures():
    from mri_suite.dce.summary import _roi_stats

    arr = np.array([0.0, 0.2, np.nan, 0.4, 0.0])
    mask = np.array([True, True, True, True, False])
    st = _roi_stats(arr, mask)
    assert st["n_voxels"] == 3 and st["n_failed"] == 1
    assert st["mean"] == pytest.approx(0.2)
