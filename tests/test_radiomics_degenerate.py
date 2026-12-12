"""shape_features() on degenerate masks: no exception, no RuntimeWarning."""

from __future__ import annotations

import logging
import math
import warnings

import numpy as np
import pytest

from mri_suite.analysis.radiomics import shape_features

SHAPE_KEYS = {
    "volume_mm3",
    "surface_area_mm2",
    "sphericity",
    "elongation",
    "flatness",
    "max_diameter_mm",
    "minor_axis_mm",
    "least_axis_mm",
}


def _mask(*voxels):
    m = np.zeros((6, 6, 6), bool)
    for v in voxels:
        m[v] = True
    return m


AXIS_FEATURES = ("elongation", "flatness", "minor_axis_mm", "least_axis_mm")


def _assert_axis_features_are_nan_and_warned(features, caplog):
    assert set(features) == SHAPE_KEYS
    assert all(math.isnan(features[k]) for k in AXIS_FEATURES)
    assert any("fewer than two dimensions" in m for m in caplog.messages)


def _run(mask, spacing, caplog):
    with caplog.at_level(logging.WARNING, logger="mri_suite.analysis.radiomics"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return shape_features(mask, spacing=spacing)


def test_single_voxel_axis_features_are_nan_and_warned(caplog):
    f = _run(_mask((2, 2, 2)), (1.0, 1.0, 1.0), caplog)
    _assert_axis_features_are_nan_and_warned(f, caplog)
    assert f["volume_mm3"] == 1.0
    assert f["max_diameter_mm"] == 0.0


def test_two_voxels_axis_features_are_nan_and_warned(caplog):
    f = _run(_mask((2, 2, 2), (2, 2, 3)), (1.0, 1.0, 2.0), caplog)
    _assert_axis_features_are_nan_and_warned(f, caplog)
    assert f["volume_mm3"] == 4.0
    assert f["max_diameter_mm"] == pytest.approx(2.0)


def test_collinear_voxels_axis_features_are_nan_and_warned(caplog):
    f = _run(_mask((1, 2, 2), (2, 2, 2), (3, 2, 2)), (1.0, 1.0, 1.0), caplog)
    _assert_axis_features_are_nan_and_warned(f, caplog)
    assert f["max_diameter_mm"] == pytest.approx(2.0)


def test_diagonal_collinear_voxels_are_also_degenerate(caplog):
    f = _run(_mask((1, 1, 1), (2, 2, 2), (3, 3, 3)), (1.0, 2.0, 3.0), caplog)
    _assert_axis_features_are_nan_and_warned(f, caplog)


def test_planar_mask_is_not_degenerate(caplog):
    """A one-slice ROI is flat, not undefined: flatness is 0 and nothing is warned."""
    m = np.zeros((6, 6, 6), bool)
    m[1:5, 1:5, 3] = True
    f = _run(m, (1.0, 1.0, 1.0), caplog)
    assert f["flatness"] == 0.0
    assert f["least_axis_mm"] == 0.0
    assert f["elongation"] == pytest.approx(1.0)
    assert not any("fewer than two dimensions" in m for m in caplog.messages)


def test_solid_mask_does_not_warn(caplog):
    m = np.zeros((6, 6, 6), bool)
    m[1:5, 1:5, 1:5] = True
    f = _run(m, (1.0, 1.0, 1.0), caplog)
    assert all(math.isfinite(f[k]) for k in AXIS_FEATURES)
    assert not caplog.messages


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_spacing_returns_nan_and_warns(bad, caplog):
    mask = np.zeros((5, 5, 5), bool)
    mask[1:4, 1:4, 1:4] = True
    with caplog.at_level(logging.WARNING, logger="mri_suite.analysis.radiomics"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            f = shape_features(mask, spacing=(bad, 1.0, 1.0))
    assert set(f) == SHAPE_KEYS
    assert all(math.isnan(v) for v in f.values())
    assert any("non-finite voxel spacing" in m for m in caplog.messages)


def test_empty_mask_is_unchanged():
    f = shape_features(np.zeros((4, 4, 4), bool), spacing=(1.0, 1.0, 1.0))
    assert f["volume_mm3"] == 0.0
    assert math.isnan(f["sphericity"])


def test_runtime_warning_from_mri_suite_is_an_error():
    """pyproject turns a RuntimeWarning raised from mri_suite code into an error."""
    with pytest.raises(RuntimeWarning):
        warnings.warn_explicit(
            "invalid value encountered in divide",
            RuntimeWarning,
            filename="mri_suite/fake.py",
            lineno=1,
            module="mri_suite.fake",
        )
