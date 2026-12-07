"""Intensity normalization and spatial tools, checked against synthetic data with known answers."""

from __future__ import annotations

import ants
import nibabel as nib
import numpy as np
import pytest

from mri_suite.core.io import save_nifti
from mri_suite.preprocessing.normalization import (
    apply_nyul,
    fit_nyul_landmarks,
    normalize_percentile,
    normalize_reference,
    normalize_whitestripe,
    normalize_zscore,
)
from mri_suite.preprocessing.spatial import (
    crop_to_mask,
    foreground_mask,
    otsu_threshold,
    pad_image,
    reorient_image,
    resample_image,
    unwrap_phase,
)

# ---------------------------------------------------------------------------
# synthetic brain: CSF / GM / WM labels in a sphere
# ---------------------------------------------------------------------------

SHAPE = (48, 48, 32)
CSF, GM, WM = 1, 2, 3


def _labels(seed=0):
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*(np.linspace(-1, 1, s) for s in SHAPE), indexing="ij")
    brain = x**2 + y**2 + z**2 < 0.85**2
    field = gaussian_filter(rng.normal(size=SHAPE), 2.0)
    lab = np.zeros(SHAPE, np.int8)
    q1, q2 = np.quantile(field[brain], [0.15, 0.55])  # 15 % CSF, 40 % GM, 45 % WM
    lab[brain & (field < q1)] = CSF
    lab[brain & (field >= q1) & (field < q2)] = GM
    lab[brain & (field >= q2)] = WM
    return lab


LABELS = _labels()
BRAIN = LABELS > 0


def _image(means, sd=4.0, seed=1):
    rng = np.random.default_rng(seed)
    img = np.zeros(SHAPE)
    for lab, mu in means.items():
        img[LABELS == lab] = mu
    return np.where(BRAIN, img + rng.normal(0, sd, SHAPE), 0.0)


T1 = {CSF: 30.0, GM: 70.0, WM: 100.0}
T2 = {CSF: 160.0, GM: 95.0, WM: 70.0}


# --- simple scalings ---------------------------------------------------------


def test_zscore_and_robust_zscore():
    img = _image(T1)
    out = normalize_zscore(img, BRAIN)["normalized"]
    assert out[BRAIN].mean() == pytest.approx(0, abs=1e-5)
    assert out[BRAIN].std() == pytest.approx(1, abs=1e-5)
    lesion = img.copy()
    lesion[BRAIN & (np.arange(SHAPE[0])[:, None, None] < 16)] = 400.0  # big bright lesion
    plain = normalize_zscore(lesion, BRAIN)
    robust = normalize_zscore(lesion, BRAIN, robust=True)
    ref = normalize_zscore(img, BRAIN, robust=True)
    # the robust centre moves far less than the mean
    assert abs(robust["center"] - ref["center"]) < abs(plain["center"] - ref["center"]) / 3


def test_percentile_maps_percentiles_to_0_and_1():
    img = _image(T1)
    r = normalize_percentile(img, BRAIN, lower=2, upper=98)
    lo, hi = np.percentile(r["normalized"][BRAIN], [2, 98])
    assert (lo, hi) == (pytest.approx(0, abs=1e-5), pytest.approx(1, abs=1e-5))
    c = normalize_percentile(img, BRAIN, clip=True)["normalized"]
    assert c.min() >= 0 and c.max() <= 1
    with pytest.raises(ValueError, match="lower < upper"):
        normalize_percentile(img, BRAIN, lower=50, upper=10)


def test_reference_tissue_ratio_is_gain_invariant():
    img = _image(T1)
    wm = LABELS == WM
    a = normalize_reference(img, wm)["normalized"]
    b = normalize_reference(3.7 * img, wm)["normalized"]
    np.testing.assert_allclose(a, b, rtol=1e-5)
    assert np.median(a[wm]) == pytest.approx(1.0, abs=1e-6)
    assert np.median(a[LABELS == GM]) == pytest.approx(0.70, abs=0.01)


def test_mask_errors():
    img = _image(T1)
    with pytest.raises(ValueError, match="fewer than 10"):
        normalize_zscore(img, np.zeros(SHAPE, bool))
    with pytest.raises(ValueError, match="does not match"):
        normalize_zscore(img, np.ones((4, 4, 4), bool))


# --- WhiteStripe ---------------------------------------------------------------


@pytest.mark.parametrize("contrast,means", [("T1", T1), ("T2", T2), ("FLAIR", T2)])
def test_whitestripe_finds_white_matter(contrast, means):
    img = _image(means)
    r = normalize_whitestripe(img, BRAIN, contrast=contrast)
    stripe = r["stripe_mask"]
    assert stripe.sum() > 0.05 * BRAIN.sum()
    assert np.mean(LABELS[stripe] == WM) > 0.95  # the stripe is white matter
    assert r["peak"] == pytest.approx(means[WM], abs=3.0)
    wm = r["normalized"][LABELS == WM]
    assert abs(np.median(wm)) < 0.25  # WM centred at 0


def test_whitestripe_removes_scanner_scale_and_offset():
    img = _image(T1)
    a = normalize_whitestripe(img, BRAIN)["normalized"]
    b = normalize_whitestripe(2.5 * img + 40.0, BRAIN)["normalized"]
    np.testing.assert_allclose(a[BRAIN], b[BRAIN], atol=1e-4)


def test_whitestripe_ignores_bright_tail_on_t1():
    img = _image(T1)
    # a small very bright region (e.g. fat, enhancing vessel) above the WM peak
    img[BRAIN & (LABELS == GM) & (np.arange(SHAPE[2]) < 3)] = 300.0
    r = normalize_whitestripe(img, BRAIN, contrast="T1")
    assert r["peak"] == pytest.approx(T1[WM], abs=3.0)


def test_whitestripe_errors():
    img = _image(T1)
    with pytest.raises(ValueError, match="contrast"):
        normalize_whitestripe(img, BRAIN, contrast="DWI")
    with pytest.raises(ValueError, match="width"):
        normalize_whitestripe(img, BRAIN, width=0.7)


# --- Nyúl–Udupa ------------------------------------------------------------------


def _scanner(img, a, gamma, b):
    """A monotonic, nonlinear 'scanner' intensity response."""
    return a * np.clip(img, 0, None) ** gamma + b * (img > 0)


def test_nyul_matches_tissues_across_nonlinear_scanners():
    base = [_image(T1, seed=s) for s in range(4)]
    train = [
        _scanner(base[0], 1.0, 1.0, 0.0),
        _scanner(base[1], 0.02, 2.0, 10.0),
        _scanner(base[2], 8.0, 0.6, 0.0),
    ]
    lm = fit_nyul_landmarks(train, [BRAIN] * 3)
    assert lm["n_images"] == 3 and len(lm["landmarks"]) == len(lm["percentiles"])
    new = _scanner(base[3], 0.3, 1.5, 25.0)  # unseen scanner
    ref = apply_nyul(train[0], lm, BRAIN)["normalized"]
    out = apply_nyul(new, lm, BRAIN)["normalized"]
    for lab in (CSF, GM, WM):
        before = abs(np.median(new[LABELS == lab]) - np.median(train[0][LABELS == lab]))
        after = abs(np.median(out[LABELS == lab]) - np.median(ref[LABELS == lab]))
        assert after < 2.5  # on a 0–100 scale
        assert after < before / 10


def test_nyul_landmarks_roundtrip_json_and_errors(tmp_path):
    import json

    lm = fit_nyul_landmarks([_image(T1)], [BRAIN])
    again = json.loads(json.dumps(lm))
    out = apply_nyul(_image(T1), again, BRAIN)["normalized"]
    lo, hi = np.percentile(out[BRAIN], [1, 99])
    assert (lo, hi) == (pytest.approx(0, abs=0.5), pytest.approx(100, abs=0.5))
    with pytest.raises(ValueError, match="increasing"):
        fit_nyul_landmarks([_image(T1)], percentiles=(50, 10, 90))
    with pytest.raises(ValueError, match="one mask per image"):
        fit_nyul_landmarks([_image(T1)], [BRAIN, BRAIN])


def test_normalization_writes_nifti_with_parameters(tmp_path):
    import json

    src = save_nifti(_image(T1), tmp_path / "t1.nii.gz", spacing=(1.0, 1.0, 2.0), provenance=False)
    r = normalize_whitestripe(str(src), BRAIN, outdir=tmp_path)
    assert r["normalized_path"].endswith("t1_whitestripe.nii.gz")
    side = json.loads((tmp_path / "t1_whitestripe.json").read_text())
    assert side["IntensityNormalization"] == "whitestripe"
    assert side["center"] == pytest.approx(r["center"])
    assert ants.image_read(r["normalized_path"]).spacing == (1.0, 1.0, 2.0)
    with pytest.raises(ValueError, match="file path"):
        normalize_zscore(_image(T1), BRAIN, outdir=tmp_path)


# ---------------------------------------------------------------------------
# spatial
# ---------------------------------------------------------------------------


def _world(path):
    """Voxel → RAS world (nibabel convention) of a written NIfTI."""
    return nib.load(str(path)).affine


def _ramp_image(direction=None):
    arr = np.zeros((20, 16, 12), np.float32)
    img = ants.from_numpy(
        arr,
        spacing=(1.0, 1.5, 2.0),
        origin=(5.0, -3.0, 7.0),
        direction=np.eye(3) if direction is None else direction,
    )
    idx = np.indices(arr.shape).reshape(3, -1).T
    pts = np.array(
        [ants.transform_index_to_physical_point(img, tuple(int(i) for i in p)) for p in idx]
    )
    vals = (pts[:, 0] + 2 * pts[:, 1] - 0.5 * pts[:, 2]).reshape(arr.shape)
    return ants.from_numpy(
        vals.astype(np.float32), spacing=img.spacing, origin=img.origin, direction=img.direction
    )


def _ramp_value(img, idx):
    p = ants.transform_index_to_physical_point(img, tuple(int(i) for i in idx))
    return p[0] + 2 * p[1] - 0.5 * p[2]


def test_resample_to_voxel_size_keeps_physical_values(tmp_path):
    img = _ramp_image()
    path = tmp_path / "ramp.nii.gz"
    img.to_file(str(path))
    r = resample_image(str(path), voxel_size=2.0, outdir=tmp_path)
    assert r["geometry"].spacing == (2.0, 2.0, 2.0)
    assert r["resampled"].shape == (10, 12, 12)
    out = ants.image_read(r["resampled_path"])
    for idx in [(2, 3, 4), (5, 5, 5), (7, 8, 3)]:  # interior voxels
        assert out.numpy()[idx] == pytest.approx(_ramp_value(out, idx), abs=1e-3)


def test_resample_onto_reference_and_labels():
    img = _ramp_image()
    small = ants.resample_image(img, (2.0, 2.0, 2.0), False, 0)
    back = resample_image(small, reference=img)
    assert back["resampled"].shape == img.shape
    assert back["geometry"].spacing == img.spacing
    lab = ants.from_numpy((np.indices(img.shape)[0] // 5).astype(np.float32), spacing=img.spacing)
    out = resample_image(lab, voxel_size=0.7, interpolation="label")["resampled"]
    assert set(np.unique(out)) <= {0.0, 1.0, 2.0, 3.0}
    with pytest.raises(ValueError, match="exactly one"):
        resample_image(img)
    with pytest.raises(ValueError, match="interpolation"):
        resample_image(img, voxel_size=1.0, interpolation="cubic")


def test_resample_4d_series():
    arr = np.random.default_rng(0).random((10, 10, 6, 3)).astype(np.float32)
    img = ants.from_numpy(arr, spacing=(1.0, 1.0, 1.0, 1.0))
    out = resample_image(img, voxel_size=2.0)["resampled"]
    assert out.shape == (5, 5, 3, 3)


@pytest.mark.parametrize("code", ["RAS", "LPS", "LIA", "PSR"])
def test_reorient_axis_codes_and_physical_positions(tmp_path, code):
    d = np.array([[0, 0, 1], [-1, 0, 0], [0, 1, 0]], float)  # an oblique-free odd layout
    img = _ramp_image(direction=d)
    src = tmp_path / "in.nii.gz"
    img.to_file(str(src))
    r = reorient_image(str(src), code, outdir=tmp_path)
    assert "".join(nib.aff2axcodes(_world(r["reoriented_path"]))) == code
    # each voxel keeps its world position: the ramp is a function of position
    out = ants.image_read(r["reoriented_path"])
    for idx in [(0, 0, 0), (3, 7, 2), (5, 1, 9)]:
        if all(i < n for i, n in zip(idx, out.shape)):
            assert out.numpy()[idx] == pytest.approx(_ramp_value(out, idx), abs=1e-3)
    assert r["orientation"] == "".join(nib.aff2axcodes(_world(src)))
    with pytest.raises(ValueError, match="one letter"):
        reorient_image(str(src), "RRS")


def test_crop_and_pad_restore_grid_and_world_positions(tmp_path):
    rng = np.random.default_rng(3)
    arr = np.zeros(SHAPE, np.float32)
    mask = np.zeros(SHAPE, bool)
    mask[10:30, 5:20, 8:25] = True
    arr[mask] = rng.random(mask.sum())
    src = save_nifti(
        arr,
        tmp_path / "img.nii.gz",
        spacing=(0.8, 0.9, 2.0),
        origin=(10.0, 20.0, -5.0),
        provenance=False,
    )
    c = crop_to_mask(str(src), mask, margin=2, outdir=tmp_path)
    assert c["bbox"] == ((8, 32), (3, 22), (6, 27))
    assert c["cropped"].shape == (24, 19, 21)
    # voxel 0 of the crop sits where voxel bbox-start sat in the original
    a0, a1 = _world(src), _world(c["cropped_path"])
    np.testing.assert_allclose(a1 @ [0, 0, 0, 1], a0 @ [8, 3, 6, 1], atol=1e-4)
    p = pad_image(c["cropped_path"], c["restore_pad"], outdir=tmp_path)
    np.testing.assert_array_equal(p["padded"], arr)
    np.testing.assert_allclose(_world(p["padded_path"]), a0, atol=1e-4)
    # arrays carry geometry explicitly
    p2 = pad_image(c["cropped"], c["restore_pad"], geometry=c["geometry"])
    np.testing.assert_allclose(p2["geometry"].origin, (10.0, 20.0, -5.0), atol=1e-5)


def test_crop_margin_clips_and_errors():
    mask = np.zeros(SHAPE, bool)
    mask[0:3, 0:3, 0:3] = True
    c = crop_to_mask(np.ones(SHAPE, np.float32), mask, margin=5)
    assert c["bbox"] == ((0, 8), (0, 8), (0, 8))
    with pytest.raises(ValueError, match="empty"):
        crop_to_mask(np.ones(SHAPE), np.zeros(SHAPE, bool))
    with pytest.raises(ValueError, match="pad_width"):
        pad_image(np.ones((4, 4, 4)), ((1, 1), (1, 1)))


def test_otsu_threshold_between_modes():
    rng = np.random.default_rng(4)
    lo, hi = rng.normal(10, 2, 5000), rng.normal(100, 10, 3000)
    t = otsu_threshold(np.concatenate([lo, hi]))
    # every cut in the gap is equally good; it must separate the two classes
    assert np.mean(lo > t) + np.mean(hi < t) < 0.002
    with pytest.raises(ValueError, match="distinct"):
        otsu_threshold(np.ones(10))


def test_foreground_mask_keeps_dark_interior_drops_specks(tmp_path):
    x, y, z = np.meshgrid(*(np.linspace(-1, 1, s) for s in SHAPE), indexing="ij")
    head = x**2 + y**2 + z**2 < 0.8**2
    ventricle = x**2 + (y / 0.5) ** 2 + z**2 < 0.25**2
    truth = np.where(head, 500.0, 0.0)
    truth[ventricle] = 15.0  # darker than air's noise-floor threshold
    truth[2:4, 2:4, 2:4] = 600.0  # bright speck outside the head
    rng = np.random.default_rng(5)
    img = np.abs(truth + rng.normal(0, 20, SHAPE) + 1j * rng.normal(0, 20, SHAPE))
    src = save_nifti(img, tmp_path / "head.nii.gz", provenance=False)
    r = foreground_mask(str(src), outdir=tmp_path)
    m = r["mask"]
    dice = 2 * (m & head).sum() / (m.sum() + head.sum())
    assert dice > 0.98
    assert m[ventricle].all()
    assert not m[2:4, 2:4, 2:4].any()
    assert nib.load(r["mask_path"]).get_data_dtype() == np.uint8
    eroded = foreground_mask(img, erosion=2)["mask"]
    assert eroded.sum() < m.sum()


def test_foreground_mask_keeps_object_touching_volume_edge():
    img = np.zeros((40, 40, 10))
    img[10:30, 10:30, :] = 100.0  # fills z completely (thin-slab acquisition)
    img += np.random.default_rng(7).normal(0, 1, img.shape) ** 2
    for closing in (0, 1, 3):
        m = foreground_mask(img, closing=closing)["mask"]
        assert m.sum(axis=(0, 1)).tolist() == [400] * 10


# --- phase unwrapping ----------------------------------------------------------


def _smooth_phase(shape, amp=12.0):
    grids = np.meshgrid(*(np.linspace(-1, 1, s) for s in shape), indexing="ij")
    r2 = sum(g**2 for g in grids)
    return amp * r2 + 3.0 * grids[0]  # spans several 2π


@pytest.mark.parametrize("shape", [(64, 48), (40, 40, 20)])
def test_unwrap_phase_recovers_smooth_phase_exactly(shape):
    true = _smooth_phase(shape)
    wrapped = np.angle(np.exp(1j * true))
    assert np.ptp(true) > 4 * np.pi
    u = unwrap_phase(wrapped).astype(float)
    d = u - true
    k = np.round(d.mean() / (2 * np.pi))
    np.testing.assert_allclose(d, 2 * np.pi * k, atol=1e-4)


def test_unwrap_phase_with_noise_and_mask():
    shape = (40, 40, 20)
    true = _smooth_phase(shape)
    rng = np.random.default_rng(6)
    noisy = np.angle(np.exp(1j * (true + rng.normal(0, 0.4, shape))))
    x, y, z = np.indices(shape)
    mask = (x - 20) ** 2 + (y - 20) ** 2 < 15**2
    u = unwrap_phase(noisy, mask=mask).astype(float)
    assert np.all(u[~mask] == 0)
    d = (u - true)[mask]
    d -= 2 * np.pi * np.round(np.median(d) / (2 * np.pi))
    assert np.mean(np.abs(d) > np.pi) < 0.001  # no voxel lands on the wrong wrap
    smooth = unwrap_phase(noisy, congruent=False).astype(float)
    e = smooth - true
    assert np.all(np.abs(e - np.median(e)) < np.pi)  # no region off by a wrap


def test_unwrap_phase_errors():
    with pytest.raises(ValueError, match="2-D or 3-D"):
        unwrap_phase(np.zeros(10))
    with pytest.raises(ValueError, match="mask shape"):
        unwrap_phase(np.zeros((4, 4)), mask=np.ones((3, 3), bool))


def test_b0_and_qsm_now_unwrap():
    """Both used to return the wrapped phase unchanged."""
    from mri_suite.mapping.fieldmaps.b0_mapping import _laplacian_unwrap
    from mri_suite.mapping.susceptibility.qsm_mapping import unwrap_phase as qsm_unwrap

    true = _smooth_phase((40, 40, 20))
    wrapped = np.angle(np.exp(1j * true))
    mask = np.ones(true.shape, bool)
    for f in (lambda p: _laplacian_unwrap(p, mask), lambda p: qsm_unwrap(p, mask)):
        d = f(wrapped) - true
        assert np.ptp(d) < 1e-3


def test_dual_echo_b0_map_beyond_the_wrap_limit(tmp_path):
    from mri_suite.mapping.fieldmaps.b0_mapping import dual_echo_gre

    shape = (40, 40, 16)
    te1, te2 = 4.92, 7.38  # ms; wraps beyond ±203 Hz
    grids = np.meshgrid(*(np.linspace(-1, 1, s) for s in shape), indexing="ij")
    b0 = 500.0 * grids[0] + 300.0 * grids[1] ** 2  # Hz, up to ±800
    ph = [np.angle(np.exp(1j * 2 * np.pi * b0 * te * 1e-3)) for te in (te1, te2)]
    p1 = save_nifti(ph[0], tmp_path / "ph1.nii.gz", provenance=False)
    p2 = save_nifti(ph[1], tmp_path / "ph2.nii.gz", provenance=False)
    r = dual_echo_gre(str(p1), str(p2), te1, te2, outdir=str(tmp_path), smooth_mm=0)
    d = r["b0_hz"] - b0
    step = 1 / ((te2 - te1) * 1e-3)  # one wrap, in Hz
    d -= step * np.round(np.median(d) / step)
    assert np.abs(d).max() < 1.0
