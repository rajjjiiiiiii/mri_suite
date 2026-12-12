"""correct_bias_field (N4): known-answer tests on an image with a known multiplicative bias."""

from __future__ import annotations

import ants
import numpy as np
import pytest

from mri_suite.core.io import ImageGeometry, save_nifti
from mri_suite.preprocessing.corrections_mri import correct_bias_field

SHAPE = (32, 32, 16)
GEOM = ImageGeometry((1.0, 1.0, 1.0))


@pytest.fixture
def biased(tmp_path):
    """A uniform object (signal 500) times a smooth bias rising from 0.7 to 1.3 across x."""
    grids = np.meshgrid(*[np.linspace(-1, 1, n) for n in SHAPE], indexing="ij")
    obj = (grids[0] ** 2 + grids[1] ** 2 + grids[2] ** 2) <= 0.8**2
    bias = 1.0 + 0.3 * grids[0]
    rng = np.random.default_rng(0)
    img = np.where(obj, 500.0 * bias * (1 + 0.01 * rng.standard_normal(SHAPE)), 0.0)
    path = tmp_path / "biased.nii.gz"
    mask = tmp_path / "mask.nii.gz"
    save_nifti(img.astype(np.float32), path, geometry=GEOM, provenance=False)
    save_nifti(obj.astype(np.float32), mask, geometry=GEOM, provenance=False)
    return path, mask, obj, img


def _cov(a, mask):
    v = a[mask]
    return float(v.std() / v.mean())


def _run(path, mask, outdir, **kw):
    return correct_bias_field(str(path), outdir=str(outdir), mask=str(mask), shrink_factor=2, **kw)


@pytest.mark.parametrize("return_field", [True, False])
def test_corrected_image_removes_the_bias(biased, tmp_path, return_field):
    path, mask, obj, img = biased
    out = _run(path, mask, tmp_path / "o", return_field=return_field)
    corrected = ants.image_read(out["corrected_image"]).numpy()
    # The corrected image keeps the signal scale (about 500), it is not a field near 1 ...
    assert np.median(corrected[obj]) > 100
    # ... and is much flatter than the input inside the object (CoV 0.17 -> < 0.04).
    assert _cov(corrected, obj) < 0.25 * _cov(img, obj)
    assert ("bias_field" in out) is return_field


def test_corrected_image_is_the_same_with_and_without_the_field(biased, tmp_path):
    path, mask, _, _ = biased
    a = ants.image_read(_run(path, mask, tmp_path / "a")["corrected_image"]).numpy()
    b = ants.image_read(
        _run(path, mask, tmp_path / "b", return_field=False)["corrected_image"]
    ).numpy()
    np.testing.assert_array_equal(a, b)


def test_bias_field_is_a_smooth_factor_that_follows_the_simulated_bias(biased, tmp_path):
    path, mask, obj, img = biased
    out = _run(path, mask, tmp_path / "o")
    field = ants.image_read(out["bias_field"]).numpy()
    corrected = ants.image_read(out["corrected_image"]).numpy()
    # The field is a multiplicative factor around 1, not an image ...
    assert 0.3 < np.median(field[obj]) < 3.0
    # ... inside the mask the input is the corrected image times the field ...
    np.testing.assert_allclose(corrected[obj] * field[obj], img[obj], rtol=1e-4)
    # ... and it rises along x like the simulated bias (N4 finds it up to a constant).
    xs = [i for i in range(SHAPE[0]) if obj[i].any()]
    profile = np.array([field[i][obj[i]].mean() for i in xs])
    assert np.corrcoef(xs, profile)[0, 1] > 0.99
