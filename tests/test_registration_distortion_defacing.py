"""Template registration transforms, EPI distortion correction and defacing — known answers."""

from __future__ import annotations

import json

import ants
import nibabel as nib
import numpy as np
import pytest
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from mri_suite.preprocessing.corrections_mri import correct_b0_distortion
from mri_suite.preprocessing.defacing import deface_image
from mri_suite.preprocessing.distortion import (
    correct_distortion_fieldmap,
    correct_distortion_syn,
    fieldmap_to_displacement,
)
from mri_suite.registration.registration import (
    apply_transform,
    register_longitudinal,
    register_to_template,
)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _grid(shape):
    return np.meshgrid(*[np.arange(n, dtype=float) for n in shape], indexing="ij")


def _blob_head(shape, cx, cy, cz, r):
    x, y, z = _grid(shape)
    out = np.where(((x - cx) / r) ** 2 + ((y - cy) / (r * 1.2)) ** 2 + ((z - cz) / r) ** 2 < 1, 100.0, 0.0)
    out += np.where(((x - cx - 4) / 6) ** 2 + ((y - cy) / 8) ** 2 + ((z - cz) / 6) ** 2 < 1, 80.0, 0.0)
    return out.astype(np.float32)


def _save(arr, path, affine):
    nib.save(nib.Nifti1Image(np.asarray(arr, dtype=np.float32), affine), str(path))
    return str(path)


def _distort(truth: np.ndarray, shift_vox: np.ndarray, fine: int = 8) -> np.ndarray:
    """Forward EPI model along axis 1: signal at y lands at y + shift(y).

    Rendered by splatting sub-voxel samples, so intensity piles up and thins
    out exactly as in a real acquisition (which the Jacobian has to undo).
    """
    nx, ny, nz = truth.shape
    x, y, z = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    out = np.zeros(truth.shape)
    for k in range(fine):
        yy = y + (k + 0.5) / fine - 0.5
        val = map_coordinates(truth, [x, yy, z], order=1)
        sh = map_coordinates(shift_vox, [x, yy, z], order=1)
        yd = yy + sh
        y0 = np.floor(yd).astype(int)
        fr = yd - y0
        for yi, wt in ((y0, 1 - fr), (y0 + 1, fr)):
            ok = (yi >= 0) & (yi < ny)
            np.add.at(out, (x[ok], yi[ok], z[ok]), (val * wt / fine)[ok])
    return out


# ---------------------------------------------------------------------------
# registration: saved transforms must reproduce the registration
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def template_pair(tmp_path_factory):
    d = tmp_path_factory.mktemp("reg")
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    shape = (40, 48, 40)
    tpl = _save(_blob_head(shape, 20, 24, 20, 13), d / "tpl.nii.gz", aff)
    sub = _save(_blob_head(shape, 23, 21, 18, 10.5), d / "sub_T1w.nii.gz", aff)
    return d, tpl, sub


def test_template_composite_transform_reproduces_registration(template_pair):
    # Before the fix only the SyN warp was saved (without the affine), renamed
    # to .h5, so ANTs could not read it: reapplying gave corr 0.72.
    d, tpl, sub = template_pair
    r = register_to_template(sub, tpl, str(d / "out"), subject_id="01")
    warped = ants.image_read(r["warped_image"]).numpy()
    again = ants.image_read(apply_transform(sub, r["composite_transform"], tpl, str(d / "out"))).numpy()
    assert np.abs(again - warped).max() < 0.01 * warped.max()
    # The inverse maps the template back onto the subject.
    back = ants.image_read(apply_transform(tpl, r["inverse_transform"], sub, str(d / "out"),
                                           suffix="inv")).numpy()
    subj = ants.image_read(sub).numpy()
    assert np.corrcoef(back.ravel(), subj.ravel())[0, 1] > 0.95


def test_template_registration_passes_moving_mask(template_pair, monkeypatch):
    # The mask used to be passed as ``moving_image_mask``, which ANTs ignores.
    d, tpl, sub = template_pair
    mask = _save((ants.image_read(sub).numpy() > 0).astype(np.float32), d / "mask.nii.gz",
                 np.diag([2.0, 2.0, 2.0, 1.0]))
    seen = {}
    real = ants.registration

    def spy(**kw):
        seen.update(kw)
        return real(**kw)

    monkeypatch.setattr(ants, "registration", spy)
    register_to_template(sub, tpl, str(d / "outm"), subject_id="01",
                         type_of_transform="Affine", moving_mask=mask)
    assert "moving_mask" in seen and "moving_image_mask" not in seen
    assert seen["moving_mask"].sum() > 0


@pytest.mark.parametrize("kind", ["Rigid", "SyN"])
def test_longitudinal_transform_reproduces_registration(template_pair, kind):
    d, tpl, sub = template_pair
    r = register_longitudinal(tpl, sub, str(d / f"long{kind}"), subject_id="01",
                              type_of_transform=kind)
    reg = ants.image_read(r["registered_followup"]).numpy()
    again = ants.image_read(apply_transform(sub, r["transform"], tpl, str(d / f"long{kind}"))).numpy()
    assert np.abs(again - reg).max() < 0.01 * reg.max()


# ---------------------------------------------------------------------------
# distortion: field map
# ---------------------------------------------------------------------------

_TRT = 0.05


def _fm_phantom(shape=(40, 48, 8)):
    x, y, z = _grid(shape)
    cx, cy = shape[0] / 2, shape[1] / 2
    truth = np.where(((x - cx) / 13) ** 2 + ((y - cy) / 17) ** 2 < 1, 100.0, 0.0) \
        * (1 + 0.3 * np.sin(x / 3.0) * np.cos(y / 4.0))
    field_hz = 60 * np.exp(-((x - cx) ** 2 + (y - cy + 10) ** 2) / 70.0)
    return truth, field_hz, y


def test_fieldmap_to_displacement_follows_direction_and_polarity():
    f = ants.from_numpy(np.full((4, 5, 3), 20.0, dtype=np.float32), spacing=(2.0, 3.0, 4.0),
                        direction=np.diag([-1.0, -1.0, 1.0]))
    field, shift = fieldmap_to_displacement(f, "j", 0.05)
    assert np.allclose(shift, 1.0)                     # 20 Hz × 50 ms = 1 voxel
    disp = field.numpy()
    assert np.allclose(disp[..., 1], -3.0)             # +j is world −y here, 3 mm voxels
    assert np.allclose(disp[..., [0, 2]], 0.0)
    _, shift_rev = fieldmap_to_displacement(f, "j-", 0.05)
    assert np.allclose(shift_rev, -1.0)
    with pytest.raises(ValueError, match="phase_encoding_dir"):
        fieldmap_to_displacement(f, "y", 0.05)


@pytest.mark.parametrize("pe,diag", [("j", (2, 2, 2)), ("j-", (2, 2, 2)), ("j", (-2, -2, 2))])
def test_fieldmap_correction_recovers_truth(tmp_path, pe, diag):
    # The old code made the displacement 500× too large and saved it as a
    # plain 4-D image ANTs never applied, so nothing changed (error 3.56 → 3.56).
    truth, fhz, y = _fm_phantom()
    sign = -1 if pe.endswith("-") else 1
    dist = _distort(truth, sign * fhz * _TRT)
    aff = np.diag([*diag, 1.0])
    epi = _save(np.stack([dist, 0.5 * dist], -1), tmp_path / "epi.nii.gz", aff)
    fm = _save(fhz * 2 * np.pi, tmp_path / "fm.nii.gz", aff)           # rad/s
    r = correct_distortion_fieldmap(epi, fm, pe, _TRT, outdir=str(tmp_path / "o"))
    m = (truth > 0) & (y > 4) & (y < truth.shape[1] - 5)
    err = lambda a: np.abs(a - truth)[m].mean()  # noqa: E731
    assert r["max_shift_vox"] == pytest.approx(3.0, rel=0.01)
    assert err(r["corrected"][..., 0]) < 0.25 * err(dist)
    assert np.allclose(r["corrected"][..., 1], 0.5 * r["corrected"][..., 0], atol=1e-3)
    no_jac = correct_distortion_fieldmap(epi, fm, pe, _TRT, jacobian=False)
    assert err(r["corrected"][..., 0]) < 0.5 * err(no_jac["corrected"][..., 0])
    side = json.loads((tmp_path / "o" / "epi_sdc.json").read_text())
    assert side["B0DistortionCorrection"] == "Fieldmap"


def test_fieldmap_on_another_grid_is_resampled(tmp_path):
    truth, fhz, y = _fm_phantom()
    dist = _distort(truth, fhz * _TRT)
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    epi = _save(dist, tmp_path / "epi.nii.gz", aff)
    aff2 = np.diag([4.0, 4.0, 4.0, 1.0])
    aff2[:3, 3] = 1.0                                   # voxel centres of 2×2 blocks
    fm = _save(fhz[::2, ::2, ::2], tmp_path / "fm.nii.gz", aff2)
    r = correct_distortion_fieldmap(epi, fm, "j", _TRT, fieldmap_units="Hz")
    m = (truth > 0) & (y > 4) & (y < truth.shape[1] - 5)
    assert r["corrected"].shape == truth.shape
    assert np.abs(r["corrected"] - truth)[m].mean() < 0.35 * np.abs(dist - truth)[m].mean()


def test_zero_field_is_identity(tmp_path):
    truth, _, _ = _fm_phantom()
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    epi = _save(truth, tmp_path / "epi.nii.gz", aff)
    fm = _save(np.zeros_like(truth), tmp_path / "fm.nii.gz", aff)
    r = correct_distortion_fieldmap(epi, fm, "j", _TRT)
    assert np.allclose(r["corrected"], truth, atol=1e-3)


def test_correct_b0_distortion_methods(tmp_path):
    truth, fhz, _ = _fm_phantom()
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    epi = _save(_distort(truth, fhz * _TRT), tmp_path / "dwi.nii.gz", aff)
    fm = _save(fhz * 2 * np.pi, tmp_path / "fm.nii.gz", aff)
    r = correct_b0_distortion(epi, str(tmp_path / "o"), method="fieldmap", fieldmap=fm,
                              total_readout_time=_TRT)
    out = ants.image_read(r["corrected_image"]).numpy()
    assert r["method"] == "fieldmap" and not np.allclose(out, ants.image_read(epi).numpy())
    with pytest.raises(ValueError, match="t1w"):
        correct_b0_distortion(epi, str(tmp_path / "o"), method="syn")
    with pytest.raises(ValueError, match="'syn'"):
        correct_b0_distortion(epi, str(tmp_path / "o"), method="synb0")


# ---------------------------------------------------------------------------
# distortion: fieldmap-less SyN
# ---------------------------------------------------------------------------


def _syn_head(shape=(56, 64, 24)):
    x, y, z = _grid(shape)
    head = ((x - 28) / 22) ** 2 + ((y - 32) / 27) ** 2 + ((z - 12) / 14) ** 2 < 1
    brain = ((x - 28) / 18) ** 2 + ((y - 32) / 23) ** 2 + ((z - 12) / 11) ** 2 < 1
    vent = (((x - 24) / 3) ** 2 + ((y - 32) / 8) ** 2 + ((z - 12) / 4) ** 2 < 1) \
        | (((x - 32) / 3) ** 2 + ((y - 32) / 8) ** 2 + ((z - 12) / 4) ** 2 < 1)
    gm = brain & ~(((x - 28) / 15) ** 2 + ((y - 32) / 20) ** 2 + ((z - 12) / 8.5) ** 2 < 1)

    def img(scalp, wm, g, csf):
        a = np.zeros(shape)
        a[head], a[brain], a[gm], a[vent] = scalp, wm, g, csf
        return a

    return img(60, 100, 70, 20), img(30, 60, 80, 150), brain, (x, y, z)


@pytest.fixture(scope="module")
def syn_case(tmp_path_factory):
    d = tmp_path_factory.mktemp("syn")
    t1, t2, brain, (x, y, z) = _syn_head()
    fhz = 60 * np.exp(-((x - 28) ** 2 + (y - 10) ** 2) / 100.0)
    rng = np.random.default_rng(0)
    epi = _distort(t2, fhz * _TRT) + rng.normal(0, 2, t2.shape)
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    epi_p = _save(np.stack([epi, 0.6 * epi], -1), d / "epi.nii.gz", aff)
    t1_p = _save(t1, d / "t1.nii.gz", aff)
    r = correct_distortion_syn(epi_p, t1_p, "j", total_readout_time=_TRT, outdir=str(d / "o"))
    return r, t2, epi, fhz, brain


def test_syn_sdc_recovers_shift_along_pe_only(syn_case):
    r, t2, epi, fhz, brain = syn_case
    s_true = fhz * _TRT
    err = np.abs(r["shift_vox"] - s_true)[brain]
    assert err.mean() < 0.35 and np.percentile(err, 95) < 0.9
    assert np.corrcoef(r["shift_vox"][brain], s_true[brain])[0, 1] > 0.9
    warp = nib.load(r["warp_path"]).get_fdata().squeeze()
    assert np.abs(warp[..., [0, 2]]).max() == 0.0          # restricted to the PE axis
    assert r["fieldmap_hz"][brain].max() == pytest.approx(60, rel=0.3)


def test_syn_sdc_reduces_image_error(syn_case):
    r, t2, epi, _, brain = syn_case
    c = r["corrected"]
    assert c.shape == (*t2.shape, 2)
    err = lambda a: np.abs(a - t2)[brain].mean()  # noqa: E731
    assert err(c[..., 0]) < 0.7 * err(epi)
    assert np.allclose(c[..., 1], 0.6 * c[..., 0], rtol=1e-3, atol=1e-2)
    side = json.loads(open(r["corrected_path"].replace(".nii.gz", ".json")).read())
    assert side["B0DistortionCorrection"].startswith("SyN-SDC")


def test_syn_sdc_leaves_undistorted_epi_nearly_alone(tmp_path):
    t1, t2, brain, _ = _syn_head()
    rng = np.random.default_rng(1)
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    epi = _save(t2 + rng.normal(0, 2, t2.shape), tmp_path / "epi.nii.gz", aff)
    t1_p = _save(t1, tmp_path / "t1.nii.gz", aff)
    r = correct_distortion_syn(epi, t1_p, "j")
    assert np.abs(r["shift_vox"][brain]).max() < 0.6
    assert r["fieldmap_hz"] is None                        # no readout time given


# ---------------------------------------------------------------------------
# defacing
# ---------------------------------------------------------------------------


def _face_phantom(affine, shape):
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    w = ijk @ affine[:3, :3].T + affine[:3, 3]           # RAS mm
    X, Y, Z = w[..., 0], w[..., 1], w[..., 2]             # Y anterior, Z superior
    head = (X / 75) ** 2 + (Y / 95) ** 2 + (Z / 90) ** 2 < 1
    brain = (X / 62) ** 2 + ((Y + 5) / 78) ** 2 + ((Z - 15) / 62) ** 2 < 1
    face = ((X / 12) ** 2 + ((Y - 95) / 18) ** 2 + ((Z + 25) / 20) ** 2 < 1) \
        | ((X / 30) ** 2 + ((Y - 70) / 20) ** 2 + ((Z + 80) / 18) ** 2 < 1)   # nose, chin
    img = np.zeros(shape)
    img[head | face] = 50
    img[brain] = 100
    return img, brain, face, w


def _centred(A, shape):
    A = np.array(A, dtype=float)
    A[:3, 3] = -A[:3, :3] @ (np.array(shape) / 2)
    return A


@pytest.mark.parametrize("name,A,shape", [
    ("RAS", np.diag([2.0, 2.0, 2.0, 1.0]), (100, 120, 110)),
    ("LAS", np.diag([-2.0, 2.0, 2.0, 1.0]), (100, 120, 110)),
    ("permuted anisotropic", [[0, 0, -1.5, 0], [-1, 0, 0, 0], [0, -3, 0, 0], [0, 0, 0, 1]],
     (190, 60, 133)),
])
def test_deface_removes_face_keeps_brain(tmp_path, name, A, shape):
    A = _centred(A, shape)
    img, brain, face, w = _face_phantom(A, shape)
    p = _save(img, tmp_path / "head.nii.gz", A)
    m = _save(brain, tmp_path / "brain.nii.gz", A)
    r = deface_image(p, m, buffer_mm=10, outdir=str(tmp_path / "o"))
    out = nib.load(r["defaced_path"]).get_fdata()
    assert np.array_equal(out[brain], img[brain])
    assert (out[face] == 0).all()
    removed = r["removed"] & (img > 0)
    assert cKDTree(w[brain]).query(w[removed])[0].min() >= 10.0
    assert np.allclose(r["plane_normal"], [0, -1, -1] / np.sqrt(2), atol=0.15)
    side = json.loads((tmp_path / "o" / "head_defaced.json").read_text())
    assert side["Defacing"]["BufferMM"] == 10.0
    assert nib.load(r["mask_path"]).get_fdata().sum() == r["removed"].sum()


def test_deface_4d_with_mask_on_another_grid(tmp_path):
    shape = (100, 120, 110)
    A = _centred(np.diag([2.0, 2.0, 2.0, 1.0]), shape)
    img, brain, face, _ = _face_phantom(A, shape)
    p = _save(np.stack([img, 2 * img], -1), tmp_path / "head4d.nii.gz", A)
    A1 = _centred(np.diag([1.0, 1.0, 1.0, 1.0]), (200, 240, 220))
    _, brain1, _, _ = _face_phantom(A1, (200, 240, 220))
    m = _save(brain1, tmp_path / "brain1mm.nii.gz", A1)
    r = deface_image(p, m, outdir=str(tmp_path / "o"))
    out = nib.load(r["defaced_path"]).get_fdata()
    assert out.shape == (*shape, 2)
    assert np.array_equal(out[..., 1][brain], 2 * img[brain])
    assert (out[..., 1][face] == 0).all()


def test_deface_input_errors(tmp_path, monkeypatch):
    shape = (40, 48, 44)
    A = _centred(np.diag([5.0, 5.0, 5.0, 1.0]), shape)
    img, brain, _, _ = _face_phantom(A, shape)
    p = _save(img, tmp_path / "head.nii.gz", A)
    with pytest.raises(ValueError, match="empty"):
        deface_image(p, np.zeros(shape, bool))
    with pytest.raises(ValueError, match="shape"):
        deface_image(p, np.ones((3, 3, 3), bool))

    import mri_suite.segmentation.segmentation_ml as seg

    def no_antspynet(*a, **k):
        raise ImportError("No module named 'antspynet'")

    monkeypatch.setattr(seg, "segment_brain_mask", no_antspynet)
    with pytest.raises(ImportError, match="brain_mask"):
        deface_image(p)
