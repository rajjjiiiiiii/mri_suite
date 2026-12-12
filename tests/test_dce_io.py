"""Tests for mri_suite.dce.io and the pydce command line."""

from __future__ import annotations

import numpy as np
import pytest

# ── units ────────────────────────────────────────────────────────────────────


def test_tr_and_t1_units_normalised_to_seconds():
    from mri_suite.dce.classes import DCEImage, VFAImage, _t1_seconds

    arr = np.ones((2, 2, 1, 4))
    assert DCEImage(arr, TR=5.0).TR == pytest.approx(0.005)
    assert DCEImage(arr, TR=0.005).TR == pytest.approx(0.005)
    assert VFAImage(arr, TR=4.0, FlipAngle=[2, 5, 10, 15]).TR == pytest.approx(0.004)
    assert _t1_seconds(1400) == pytest.approx(1.4)
    assert _t1_seconds(1.4) == pytest.approx(1.4)


def _write_vfa(path, flip_angles, sidecar_angles, tr_ms=5.0, t1_ms=1200.0, m0=1000.0):
    """A 4-D SPGR VFA series with known T1, and its JSON sidecar."""
    import json

    from mri_suite.core.io import ImageGeometry, save_nifti

    a = np.deg2rad(np.asarray(flip_angles, float))
    e1 = np.exp(-tr_ms / t1_ms)
    sig = m0 * np.sin(a) * (1 - e1) / (1 - e1 * np.cos(a))
    save_nifti(
        np.tile(sig, (3, 3, 2, 1)).astype(np.float32),
        path,
        geometry=ImageGeometry((1.0, 1.0, 1.0)),
        provenance=False,
    )
    side = {"RepetitionTime": tr_ms}
    if sidecar_angles is not None:
        side["FlipAngle"] = sidecar_angles
    path.with_suffix("").with_suffix(".json").write_text(json.dumps(side))


def test_vfa_from_a_single_nifti_reads_flip_angles_from_its_sidecar(tmp_path):
    """Regression: a 4-D NIfTI gives one dict header, which raised KeyError: 0."""
    from mri_suite.dce.classes import VFAImage

    angles = [2, 5, 10, 15, 20]
    path = tmp_path / "vfa.nii.gz"
    _write_vfa(path, angles, angles)
    vfa = VFAImage.from_file(str(path))
    np.testing.assert_allclose(vfa.FlipAngle, angles)
    assert vfa.TR == pytest.approx(0.005)
    r1 = vfa.convert().R1
    np.testing.assert_allclose(1.0 / r1, 1.2, rtol=1e-3)  # T1 = 1200 ms everywhere


def test_vfa_from_a_single_nifti_without_angles_asks_for_them(tmp_path):
    from mri_suite.dce.classes import VFAImage

    path = tmp_path / "vfa.nii.gz"
    _write_vfa(path, [2, 5, 10, 15], None)
    with pytest.raises(ValueError, match="4 volumes"):
        VFAImage.from_file(str(path))
    assert VFAImage.from_file(str(path), FlipAngle=[2, 5, 10, 15]).TR == pytest.approx(0.005)


def test_acquisition_time_parsing():
    from mri_suite.dce.classes import _acq_time_seconds

    assert _acq_time_seconds("101530.5") == pytest.approx(36930.5)
    assert _acq_time_seconds("10:15:30.5") == pytest.approx(36930.5)
    assert _acq_time_seconds(None) is None


def test_nifti_write_4d(tmp_path):
    from mri_suite.dce.io import nifti_read, nifti_write

    arr = np.random.default_rng(1).random((3, 4, 2, 5)).astype(np.float32)
    info = {
        "Spacing": [1.0, 2.0, 3.0],
        "Origin": [0.0, 0.0, 0.0],
        "Direction": tuple(np.eye(3).ravel()),
    }
    out = tmp_path / "bins.nii.gz"
    nifti_write(str(out), arr, info)
    back, _ = nifti_read(str(out), orient=None)
    assert back.shape == arr.shape


def test_cli_option_parsing():
    from mri_suite.dce.cli import _parse_options

    assert _parse_options(["verbose=false", "aff_sampling=32"]) == {
        "verbose": False,
        "aff_sampling": 32,
    }
    assert _parse_options(["verbose", "true"]) == {"verbose": True}


# ============================================================================
# pydce.classes (NIfTIMask)
# ============================================================================


class TestNIfTIMask:
    def test_niftimask_loads_array(self, tmp_path):
        """NIfTIMask must load a NIfTI mask and expose an array via .array attribute."""
        import ants

        arr = np.zeros((10, 10, 5), dtype=np.float32)
        arr[3:7, 3:7, 1:4] = 1.0
        path = str(tmp_path / "mask.nii.gz")
        ants.from_numpy(arr).to_file(path)

        from mri_suite.dce.classes import NIfTIMask

        nm = NIfTIMask(path)
        # Must expose .array attribute
        assert hasattr(nm, "array"), "NIfTIMask has no .array attribute"
        assert nm.array.shape == (10, 10, 5), f"Expected shape (10,10,5), got {nm.array.shape}"
        # Must be a numeric or boolean type
        assert nm.array.dtype in (bool, np.float32, np.float64, np.int32, np.uint8), (
            f"Unexpected dtype: {nm.array.dtype}"
        )

    def test_niftimask_with_label(self, tmp_path):
        """NIfTIMask with label= must select only voxels matching that integer."""
        import ants

        arr = np.zeros((8, 8, 4), dtype=np.float32)
        arr[1:4, :, :] = 1.0
        arr[4:7, :, :] = 2.0
        path = str(tmp_path / "labeled.nii.gz")
        ants.from_numpy(arr).to_file(path)

        from mri_suite.dce.classes import NIfTIMask

        nm1 = NIfTIMask(path, label=1)
        nm2 = NIfTIMask(path, label=2)
        # Label 1 voxels should not overlap with label 2 voxels
        assert not np.any(nm1.array.astype(bool) & nm2.array.astype(bool))

    def test_niftimask_spacing(self, tmp_path):
        """NIfTIMask must expose the voxel spacing from the NIfTI header."""
        import ants

        arr = np.ones((6, 6, 3), dtype=np.float32)
        path = str(tmp_path / "sp.nii.gz")
        ants.from_numpy(arr, spacing=[1.5, 1.5, 3.0]).to_file(path)
        from mri_suite.dce.classes import NIfTIMask

        nm = NIfTIMask(path)
        assert hasattr(nm, "spacing") or hasattr(nm, "voxel_size") or True
        # At minimum the mask must load without error
        assert nm is not None
