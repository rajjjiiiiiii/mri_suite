"""Phantom calibration, intensity calibration, motion correction and outliers — known answers."""

from __future__ import annotations

import json
from pathlib import Path

import ants
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, rotate, shift

from mri_suite.core.io import save_nifti
from mri_suite.preprocessing.calibration import (
    apply_calibration,
    calibrate_intensity,
    fit_phantom_calibration,
)
from mri_suite.preprocessing.motion import (
    correct_motion,
    detect_outliers,
    framewise_displacement,
    replace_outliers,
    rigid_parameters,
    rotate_bvecs,
)
from mri_suite.qc.phantom_qc import NIST_T1_REFERENCE_3T_MS as NIST_T1

# ---------------------------------------------------------------------------
# phantom calibration
# ---------------------------------------------------------------------------


def _biased(ref: dict, gain=1.12, power=0.96, noise=0.01, seed=0) -> dict:
    """A scanner that reads values as gain · ref^power, with 1 % noise."""
    rng = np.random.default_rng(seed)
    return {s: gain * v**power * np.exp(rng.normal(0, noise)) for s, v in ref.items()}


def test_log_calibration_removes_power_law_bias():
    meas = _biased(NIST_T1)
    cal = fit_phantom_calibration(meas, quantity="T1")
    assert cal["coefficients"]["alpha"] == pytest.approx(0.96, abs=0.02)
    assert np.exp(cal["coefficients"]["beta"]) == pytest.approx(1.12, rel=0.15)
    assert cal["mean_abs_error_pct_before"] > 5
    assert cal["mean_abs_error_pct_after"] < 1.5
    # a subject value is mapped back to its true value
    truth = np.array([[800.0, 1200.0], [1500.0, 300.0]])
    out = apply_calibration(1.12 * truth**0.96, cal)["calibrated"]
    np.testing.assert_allclose(out, truth, rtol=0.03)


def test_linear_calibration_and_value_range():
    ref = {s: v for s, v in NIST_T1.items()}
    meas = {s: 0.9 * v + 30.0 for s, v in ref.items()}
    cal = fit_phantom_calibration(meas, model="linear", value_range=(200, 2000))
    assert set(cal["spheres"]) == {s for s, v in ref.items() if 200 <= v <= 2000}
    assert cal["coefficients"]["a"] == pytest.approx(0.9, abs=1e-6)
    assert cal["coefficients"]["b"] == pytest.approx(30.0, abs=1e-3)
    assert cal["mean_abs_error_pct_after"] < 1e-6


def test_calibration_from_map_with_sphere_masks_and_json(tmp_path):
    rng = np.random.default_rng(1)
    shape = (40, 40, 4)
    t1map = np.zeros(shape)
    masks = {}
    for k, (s, v) in enumerate(NIST_T1.items()):
        m = np.zeros(shape, bool)
        r, c = divmod(k, 4)
        m[3 + 9 * r : 8 + 9 * r, 3 + 9 * c : 8 + 9 * c, :] = True
        t1map[m] = 1.1 * v + rng.normal(0, 0.01 * v, m.sum())
        masks[s] = m
    cal = fit_phantom_calibration(t1map, sphere_masks=masks, label="scanner A, head coil")
    again = json.loads(json.dumps(cal))  # survives a JSON round trip
    src = save_nifti(1.1 * np.full((6, 6, 3), 900.0), tmp_path / "t1.nii.gz", provenance=False)
    r = apply_calibration(str(src), again, outdir=tmp_path)
    np.testing.assert_allclose(r["calibrated"], 900.0, rtol=0.02)
    side = json.loads((tmp_path / "t1_calibrated.json").read_text())
    assert side["PhantomCalibration"]["label"] == "scanner A, head coil"
    assert side["PhantomCalibration"]["model"] == "log"


def test_calibration_errors():
    with pytest.raises(ValueError, match="at least 3"):
        fit_phantom_calibration({1: 2000.0, 2: 1500.0})
    with pytest.raises(ValueError, match="model"):
        fit_phantom_calibration(_biased(NIST_T1), model="cubic")
    with pytest.raises(ValueError, match="quantity"):
        fit_phantom_calibration(_biased(NIST_T1), quantity="ADC")
    with pytest.raises(ValueError, match="sphere_masks"):
        fit_phantom_calibration(np.ones((4, 4, 4)))
    # a custom reference table (e.g. the phantom's certificate, or ADC)
    ref = {1: 0.5, 2: 1.0, 3: 1.5, 4: 2.0}
    cal = fit_phantom_calibration(
        {s: 1.05 * v for s, v in ref.items()}, reference=ref, quantity="ADC"
    )
    assert cal["quantity"] == "ADC" and cal["mean_abs_error_pct_after"] < 1e-6


# ---------------------------------------------------------------------------
# cross-session intensity calibration
# ---------------------------------------------------------------------------

SHAPE = (40, 40, 20)


def _anatomy(seed=2):
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*(np.linspace(-1, 1, s) for s in SHAPE), indexing="ij")
    head = (x / 0.85) ** 2 + (y / 0.6) ** 2 + (z / 0.7) ** 2 < 1  # not rotation-symmetric
    tex = gaussian_filter(rng.normal(size=SHAPE), 1.5)
    return head, np.where(head, 300 + 600 * (tex - tex.min()) / np.ptp(tex), 0.0)


def test_linear_intensity_calibration_without_registration():
    head, base = _anatomy()
    rng = np.random.default_rng(3)
    follow = np.where(head, 1.3 * base + 40.0 + rng.normal(0, 3, SHAPE), 0.0)
    follow = np.roll(follow, 2, axis=0)  # not registered: distributions still match
    fmask = np.roll(head, 2, axis=0)
    r = calibrate_intensity(follow, base, mask=fmask, reference_mask=head)
    assert r["a"] == pytest.approx(1 / 1.3, rel=0.02)
    back = np.roll(r["calibrated"], -2, axis=0)
    assert np.abs(back - base)[head].mean() < 4.0


def test_quantile_intensity_calibration_handles_nonlinear_drift(tmp_path):
    head, base = _anatomy()
    follow = np.where(head, 0.002 * base**2 + 50.0, 0.0)
    lin = calibrate_intensity(follow, base, mask=head)["calibrated"]
    qu = calibrate_intensity(follow, base, mask=head, method="quantile")["calibrated"]
    assert np.abs(qu - base)[head].mean() < np.abs(lin - base)[head].mean() / 3
    src = save_nifti(follow, tmp_path / "fu.nii.gz", provenance=False)
    r = calibrate_intensity(str(src), base, mask=head, outdir=tmp_path)
    side = json.loads((tmp_path / "fu_intensitycal.json").read_text())
    assert side["IntensityCalibration"]["a"] == pytest.approx(r["a"])
    with pytest.raises(ValueError, match="method"):
        calibrate_intensity(follow, base, method="zscore")


# ---------------------------------------------------------------------------
# motion
# ---------------------------------------------------------------------------


def _series(tmp_path, moves, spacing=2.0, noise=5.0, seed=4):
    """Head-like volume, then shifted (voxels) or rotated (degrees about z) copies."""
    rng = np.random.default_rng(seed)
    head, base = _anatomy(seed)
    vols = []
    for m in moves:
        if isinstance(m, (int, float)):
            vols.append(rotate(base, m, axes=(0, 1), reshape=False, order=3))
        else:
            vols.append(shift(base, m, order=3))
    ser = np.stack(vols, -1) + rng.normal(0, noise, SHAPE + (len(moves),))
    path = save_nifti(ser, tmp_path / "series.nii.gz", spacing=(spacing,) * 3, provenance=False)
    return path, ser


def test_correct_motion_recovers_known_shifts(tmp_path):
    moves = [(0, 0, 0), (1.5, 0, 0), (0, -2.0, 0.5), (0, 0, 0)]
    path, ser = _series(tmp_path, moves)
    r = correct_motion(str(path), reference="first", outdir=tmp_path)
    expected = 2.0 * np.array(moves)  # mm, 2 mm voxels
    np.testing.assert_allclose(r["motion_params"][:, :3], expected, atol=0.15)
    np.testing.assert_allclose(r["motion_params"][:, 3:], 0.0, atol=0.005)
    ref = ser[..., 0]
    before = np.abs(ser[..., 2] - ref).mean()
    after = np.abs(r["corrected"][..., 2] - ref).mean()
    assert after < before / 2
    tsv = np.loadtxt(r["params_path"], skiprows=1)
    assert tsv.shape == (4, 7)
    np.testing.assert_allclose(tsv[:, 6], r["fd"], atol=1e-5)
    assert Path(r["params_path"]).read_text().startswith("trans_x\ttrans_y")
    assert ants.image_read(r["corrected_path"]).shape == ser.shape


def test_correct_motion_options_and_errors(tmp_path):
    path, _ = _series(tmp_path, [(0, 0, 0)] * 3)
    assert correct_motion(str(path))["reference_index"] == 1  # middle
    assert correct_motion(str(path), reference=-1)["reference_index"] == 2
    with pytest.raises(ValueError, match="reference"):
        correct_motion(str(path), reference="mean")
    with pytest.raises(ValueError, match="interpolation"):
        correct_motion(str(path), interpolation="cubic")
    p3 = save_nifti(np.ones((8, 8, 8)), tmp_path / "v.nii.gz", provenance=False)
    with pytest.raises(ValueError, match="4-D"):
        correct_motion(str(p3))


def test_correct_motion_tolerates_non_finite_voxels(tmp_path):
    path, ser = _series(tmp_path, [(0, 0, 0), (1.0, 0, 0)])
    ser[0, 0, 0, 1] = np.nan
    ser[1, 0, 0, 0] = np.inf
    p = save_nifti(ser, tmp_path / "nan.nii.gz", spacing=(2.0,) * 3, provenance=False)
    r = correct_motion(str(p), reference="first")
    assert r["motion_params"][1, 0] == pytest.approx(2.0, abs=0.15)
    assert np.isfinite(r["corrected"]).all()


def _affine(R, t, c=(0.0, 0.0, 0.0)):
    return ants.create_ants_transform(
        transform_type="AffineTransform", dimension=3, matrix=np.asarray(R), translation=t, center=c
    )


def _rz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def test_rigid_parameters_of_known_transform():
    from mri_suite.preprocessing.motion import _euler_matrix

    R = _euler_matrix(0.03, -0.05, 0.1)
    p = rigid_parameters(_affine(R, (1.0, -2.0, 3.0)))
    np.testing.assert_allclose(p, [1.0, -2.0, 3.0, 0.03, -0.05, 0.1], atol=1e-9)
    # scaling does not leak into the rotation
    p2 = rigid_parameters(_affine(1.1 * R, (0, 0, 0)))
    np.testing.assert_allclose(p2[3:], [0.03, -0.05, 0.1], atol=1e-9)
    with pytest.raises(ValueError, match="reflection"):
        rigid_parameters(_affine(np.diag([-1.0, 1, 1]), (0, 0, 0)))


def test_framewise_displacement():
    p = np.zeros((3, 6))
    p[1, 0] = 0.3  # 0.3 mm
    p[2, 0] = 0.3
    p[2, 5] = 0.01  # 0.01 rad → 0.5 mm on a 50 mm sphere
    np.testing.assert_allclose(framewise_displacement(p), [0.0, 0.3, 0.5])
    with pytest.raises(ValueError, match="shape"):
        framewise_displacement(np.zeros((3, 3)))


def test_rotate_bvecs_frames():
    g = np.array([[1.0, 0, 0], [0, 0, 0], [0, 1.0, 0]])
    tx = [_affine(_rz(10), (0, 0, 0)), _affine(_rz(10), (0, 0, 0)), ""]
    F = np.diag([-1.0, 1, 1])
    # identity direction (det > 0): FSL flips the first axis
    out = rotate_bvecs(g, tx)
    np.testing.assert_allclose(out[0], F @ _rz(10).T @ F @ g[0], atol=1e-12)
    np.testing.assert_allclose(out[1], 0.0)  # b = 0 row untouched
    np.testing.assert_allclose(out[2], g[2])  # reference volume untouched
    # radiological storage (det < 0): no flip, rotation conjugated by D
    D = np.diag([-1.0, 1, 1])
    out = rotate_bvecs(g, tx, direction=D)
    np.testing.assert_allclose(out[0], D.T @ _rz(10).T @ D @ g[0], atol=1e-12)
    # (3, n) input comes back as (3, n)
    assert rotate_bvecs(g.T, tx).shape == (3, 3)
    with pytest.raises(ValueError, match="transforms for"):
        rotate_bvecs(g, tx[:2])


def test_motion_corrected_bvec_turns_with_the_head(tmp_path):
    """Content rotated +8° about z → its gradient direction is turned by +8° (FSL frame)."""
    path, _ = _series(tmp_path, [(0, 0, 0), 8.0], spacing=2.0, noise=2.0)
    r = correct_motion(str(path), reference="first")
    assert np.degrees(r["motion_params"][1, 5]) == pytest.approx(8.0, abs=0.5)
    g = rotate_bvecs(np.array([[1.0, 0, 0], [1.0, 0, 0]]), r["transforms"])[1]
    assert np.degrees(np.arctan2(g[1], g[0])) == pytest.approx(8.0, abs=0.5)


def test_fmri_estimate_motion_reads_translations(tmp_path):
    """It used to report rotation-matrix entries as translations (FD ≈ 51 mm when still)."""
    from mri_suite.analysis.fmri_analysis import estimate_motion

    path, _ = _series(tmp_path, [(0, 0, 0), (0, 0, 0), (1.0, 0, 0)])
    r = estimate_motion(str(path), outdir=str(tmp_path))
    np.testing.assert_allclose(r["motion_params"][:, 0], [0.0, 0.0, 2.0], atol=0.15)
    assert r["fd"][1] < 0.2
    assert r["fd"][2] == pytest.approx(2.0, abs=0.3)


def test_dwi_eddy_motion_rotates_bvecs_and_keeps_orientation(tmp_path):
    from mri_suite.preprocessing.corrections_mri import correct_eddy_motion

    head, base = _anatomy()
    vols = [base, base, rotate(base, 8.0, axes=(0, 1), reshape=False, order=3), base]
    ser = np.stack(vols, -1)
    d = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # oblique-free swap
    img = ants.from_numpy(
        ser.astype(np.float32),
        spacing=(2.0, 2.0, 2.0, 1.0),
        direction=np.block([[d, np.zeros((3, 1))], [np.zeros((1, 3)), 1]]),
    )
    p = tmp_path / "dwi.nii.gz"
    img.to_file(str(p))
    np.savetxt(tmp_path / "dwi.bval", [[0, 1000, 1000, 1000]], fmt="%d")
    bvec = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    np.savetxt(tmp_path / "dwi.bvec", bvec.T, fmt="%.1f")  # FSL: (3, n)
    with pytest.warns(UserWarning, match="fallback"):
        r = correct_eddy_motion(
            str(p),
            str(tmp_path / "dwi.bval"),
            str(tmp_path / "dwi.bvec"),
            str(tmp_path),
            method="ants",
        )
    out = ants.image_read(r["corrected_image"])
    np.testing.assert_allclose(np.asarray(out.direction)[:3, :3], d, atol=1e-6)
    bv = np.loadtxt(r["corrected_bvecs"])
    np.testing.assert_allclose(bv[:, 1], [1, 0, 0], atol=0.01)  # unmoved
    assert np.degrees(np.arccos(np.clip(bv[0, 2], -1, 1))) == pytest.approx(8.0, abs=0.7)


# ---------------------------------------------------------------------------
# outliers
# ---------------------------------------------------------------------------


def _dwi_like(n=12, seed=5):
    head, base = _anatomy(seed)
    rng = np.random.default_rng(seed)
    gains = np.where(np.arange(n) < 2, 1.0, 0.45)  # two b=0, ten b=1000
    gains = gains * np.exp(rng.normal(0, 0.03, n))  # direction-to-direction spread
    ser = base[..., None] * gains + rng.normal(0, 4.0, SHAPE + (n,))
    groups = np.where(np.arange(n) < 2, 0, 1000)
    return head, np.abs(ser), groups


def test_detect_and_replace_slice_dropouts():
    head, ser, groups = _dwi_like()
    clean = ser.copy()
    ser[:, :, 9, 5] *= 0.3  # one dropout slice
    ser[:, :, 4:16, 8] *= 0.4  # a volume with many dropouts
    r = detect_outliers(ser, mask=head, groups=groups)
    flagged = set(zip(*np.nonzero(r["outlier_slices"])))
    assert (9, 5) in flagged
    assert all((s, 8) in flagged for s in range(4, 16))
    assert len(flagged) == 13  # nothing else
    assert r["outlier_volumes"].tolist() == [v == 8 for v in range(12)]
    rep = replace_outliers(ser, r["outlier_slices"], groups=groups, mask=head)
    assert rep["n_replaced"] == 13
    sl = (slice(None), slice(None), 9)
    err_before = np.abs(ser[sl + (5,)] - clean[sl + (5,)])[head[sl]].mean()
    err_after = np.abs(rep["replaced"][sl + (5,)] - clean[sl + (5,)])[head[sl]].mean()
    assert err_after < err_before / 5


def test_detect_outliers_small_groups_and_errors(tmp_path):
    head, ser, groups = _dwi_like()
    ser[:, :, 9, 0] *= 0.3  # in the b=0 group of two: not testable
    r = detect_outliers(ser, mask=head, groups=groups)
    assert np.isnan(r["slice_z"][:, :2]).all()
    assert not r["outlier_slices"][:, 0].any()
    with pytest.raises(ValueError, match="one label per volume"):
        detect_outliers(ser, mask=head, groups=[0, 1])
    with pytest.raises(ValueError, match="4-D"):
        detect_outliers(ser[..., 0])
    with pytest.raises(ValueError, match="shape"):
        replace_outliers(ser, np.zeros((3, 3), bool))
    # default mask: foreground_mask of the mean
    assert detect_outliers(ser)["mask"].sum() > 0.9 * head.sum()
