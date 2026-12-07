"""
Fallback object/brain masks now use ``preprocessing.spatial.foreground_mask``.

Each call site is checked on a synthetic head (bright scalp, dark skull,
brain with dark ventricles, Rician noise in air filling ~75 % of the field of
view) against the masks it built before 3.3, which thresholded at a fixed
percentile of the nonzero voxels.  The new mask must be at least as close
(Dice) to the true head — and, for the brain-ish masks, to the true brain.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage


def _phantom(shape=(64, 64, 40), sigma=0.04, seed=0):
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    r = np.sqrt((x / 0.75) ** 2 + (y / 0.85) ** 2 + (z / 0.8) ** 2)
    head, brain = r < 1.0, r < 0.85
    vent = (x / 0.18) ** 2 + (y / 0.35) ** 2 + (z / 0.3) ** 2 < 1
    img = np.zeros(shape)
    img[head] = 0.9  # scalp
    img[(r >= 0.85) & (r < 0.92)] = 0.08  # skull: dark
    img[brain] = 0.7
    img[vent] = 0.12  # ventricles: dark
    mag = np.hypot(img + rng.normal(0, sigma, shape), rng.normal(0, sigma, shape))
    return mag.astype(np.float32), head, brain


def _dice(a, b):
    return 2 * np.sum(a & b) / (a.sum() + b.sum())


def _largest(m):
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == sizes.argmax()


# --- the masks each call site built before 3.3 ------------------------------


def _old_b0(a):
    return _largest(ndimage.binary_fill_holes(a > np.percentile(a[a > 0], 20)))


def _old_segmentation(a):
    m = _largest(ndimage.binary_fill_holes(a > np.percentile(a[a > 0], 25)))
    return ndimage.binary_erosion(m, np.ones((3, 3, 3), bool), iterations=2)


def _old_aria(a):
    st = ndimage.generate_binary_structure(3, 1)
    m = ndimage.binary_fill_holes(a > np.percentile(a[a > 0], 10))
    return _largest(ndimage.binary_erosion(m, st, iterations=3))


def _old_n4(a):
    return ndimage.binary_fill_holes(a > np.percentile(a[a > 0], 10))


@pytest.fixture(scope="module")
def phantom():
    return _phantom()


def _assert_not_worse(new, old, *truths):
    for truth in truths:
        assert _dice(new, truth) >= _dice(old, truth)


def test_b0_make_mask(phantom):
    from mri_suite.mapping.fieldmaps.b0_mapping import _make_mask

    img, head, _ = phantom
    new = _make_mask(img)
    _assert_not_worse(new, _old_b0(img), head)
    assert _dice(new, head) > 0.98


def test_segmentation_otsu_brain_mask(phantom):
    from mri_suite.segmentation.segmentation_ml import _otsu_brain_mask

    img, head, brain = phantom
    new = _otsu_brain_mask(img)
    _assert_not_worse(new, _old_segmentation(img), head, brain)


def test_aria_make_brain_mask(phantom):
    from mri_suite.clinical.aria_analysis import ARIAAnalysis

    img, head, brain = phantom
    new = ARIAAnalysis._make_brain_mask(None, img)
    _assert_not_worse(new, _old_aria(img), head, brain)
    assert _dice(new, brain) > 0.9


def test_n4_fallback_mask(phantom, tmp_path, monkeypatch):
    import ants

    from mri_suite.core.io import to_ants
    from mri_suite.preprocessing import corrections_mri

    img, head, _ = phantom
    path = tmp_path / "t1w.nii.gz"
    to_ants(img).to_file(str(path))

    seen = {}

    def fake_n4(image, mask=None, **kwargs):
        seen["mask"] = mask.numpy() > 0
        return image

    monkeypatch.setattr(ants, "n4_bias_field_correction", fake_n4)
    corrections_mri.correct_bias_field(str(path), outdir=str(tmp_path), return_field=False)
    new = seen["mask"]
    _assert_not_worse(new, _old_n4(img), head)
    assert _dice(new, head) > 0.98


def test_mask_keeps_edge_slices():
    """An object filling the field of view in z keeps its first and last slices."""
    from mri_suite.mapping.fieldmaps.b0_mapping import _make_mask

    rng = np.random.default_rng(1)
    a = np.abs(rng.normal(0, 0.05, (40, 40, 10))).astype(np.float32)
    a[10:30, 10:30, :] = 1.0
    m = _make_mask(a)
    assert m[..., 0].sum() == m[..., -1].sum() == 400
