"""
test_dicom_bridge.py — Tests for dicom_bridge
==============================================
All tests use synthetic in-memory pydicom Dataset objects — no real DICOM
files are required.  File I/O tests write to a temporary directory that is
cleaned up automatically by pytest / the OS.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from pydicom.dataset import Dataset

# ============================================================================
# Helpers
# ============================================================================


def _make_dataset(**kwargs) -> Dataset:
    """
    Build a minimal pydicom Dataset with the supplied keyword arguments
    set as DICOM attributes.  Attributes not supplied are absent from the
    dataset so that missing-tag tests work correctly.

    Commonly used kwargs
    --------------------
    EchoTime, RepetitionTime, FlipAngle, MagneticFieldStrength,
    DiffusionBValue, Manufacturer, ManufacturerModelName, PatientID,
    StudyDate, SeriesDescription, EchoNumbers, SliceThickness,
    PixelSpacing, Rows, Columns
    """
    ds = Dataset()
    for k, v in kwargs.items():
        setattr(ds, k, v)
    return ds


def _make_pixel_dataset(rows: int = 4, cols: int = 4, value: int = 100, **kwargs) -> Dataset:
    """
    Build a pydicom Dataset that includes a pixel_array-compatible
    pixel blob (uint16, rows × cols).
    """
    ds = _make_dataset(
        Rows=rows,
        Columns=cols,
        BitsAllocated=16,
        BitsStored=16,
        HighBit=15,
        PixelRepresentation=0,
        SamplesPerPixel=1,
        **kwargs,
    )
    pixel_data = np.full((rows, cols), value, dtype=np.uint16)
    ds.PixelData = pixel_data.tobytes()
    ds.is_implicit_VR = False
    ds.is_little_endian = True
    return ds


# ============================================================================
# TestExtractAcqParams
# ============================================================================


class TestExtractAcqParams:
    def test_te_tr_extracted_correctly(self):
        """EchoTime and RepetitionTime are returned as float ms values."""
        from mri_suite.io.dicom_bridge import extract_acq_params

        ds = _make_dataset(EchoTime=12.5, RepetitionTime=2000.0)
        params = extract_acq_params(ds)

        assert params["te_ms"] == pytest.approx(12.5)
        assert params["tr_ms"] == pytest.approx(2000.0)

    def test_missing_tag_returns_none(self):
        """Absent DICOM tags must produce None values, not raise."""
        from mri_suite.io.dicom_bridge import extract_acq_params

        ds = _make_dataset()  # completely empty
        params = extract_acq_params(ds)

        assert params["te_ms"] is None
        assert params["tr_ms"] is None
        assert params["flip_angle_deg"] is None
        assert params["manufacturer"] is None
        assert params["b_value"] is None

    def test_flip_angle_extracted(self):
        """FlipAngle tag is mapped to flip_angle_deg."""
        from mri_suite.io.dicom_bridge import extract_acq_params

        ds = _make_dataset(FlipAngle=90.0)
        params = extract_acq_params(ds)

        assert params["flip_angle_deg"] == pytest.approx(90.0)

    def test_field_strength_extracted(self):
        """MagneticFieldStrength is mapped to field_strength_T as float."""
        from mri_suite.io.dicom_bridge import extract_acq_params

        ds = _make_dataset(MagneticFieldStrength=3.0)
        params = extract_acq_params(ds)

        assert params["field_strength_T"] == pytest.approx(3.0)

    def test_returns_dict_with_all_keys(self):
        """extract_acq_params always returns all 14 expected keys."""
        from mri_suite.io.dicom_bridge import extract_acq_params

        expected_keys = {
            "te_ms",
            "tr_ms",
            "flip_angle_deg",
            "b_value",
            "field_strength_T",
            "manufacturer",
            "model_name",
            "patient_id",
            "study_date",
            "series_description",
            "echo_number",
            "slice_thickness_mm",
            "pixel_spacing_mm",
            "matrix_size",
        }
        ds = _make_dataset(EchoTime=5.0)
        params = extract_acq_params(ds)

        assert set(params.keys()) == expected_keys

    def test_pixel_spacing_returned_as_tuple(self):
        """PixelSpacing is converted to a 2-tuple of floats."""
        from mri_suite.io.dicom_bridge import extract_acq_params

        ds = _make_dataset(PixelSpacing=[0.9, 0.9])
        params = extract_acq_params(ds)

        assert isinstance(params["pixel_spacing_mm"], tuple)
        assert len(params["pixel_spacing_mm"]) == 2
        assert params["pixel_spacing_mm"] == pytest.approx((0.9, 0.9))

    def test_matrix_size_from_rows_columns(self):
        """Rows and Columns tags are combined into the matrix_size tuple."""
        from mri_suite.io.dicom_bridge import extract_acq_params

        ds = _make_dataset(Rows=256, Columns=256)
        params = extract_acq_params(ds)

        assert params["matrix_size"] == (256, 256)

    def test_patient_id_and_study_date_extracted(self):
        """PatientID and StudyDate are returned as stripped strings."""
        from mri_suite.io.dicom_bridge import extract_acq_params

        ds = _make_dataset(PatientID="PT001", StudyDate="20240101")
        params = extract_acq_params(ds)

        assert params["patient_id"] == "PT001"
        assert params["study_date"] == "20240101"


# ============================================================================
# TestApplyRescale
# ============================================================================


class TestApplyRescale:
    def test_identity_rescale_unchanged(self):
        """slope=1, intercept=0 must return the input values unchanged."""
        from mri_suite.io.dicom_bridge import apply_rescale

        arr = np.array([[100, 200], [300, 400]], dtype=np.uint16)
        out = apply_rescale(arr, rescale_slope=1.0, rescale_intercept=0.0)

        np.testing.assert_allclose(out, arr.astype(np.float32))

    def test_known_slope_intercept(self):
        """output = input × slope + intercept is applied element-wise."""
        from mri_suite.io.dicom_bridge import apply_rescale

        arr = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
        out = apply_rescale(arr, rescale_slope=2.0, rescale_intercept=-1024.0)

        expected = arr * 2.0 - 1024.0
        np.testing.assert_allclose(out, expected)

    def test_output_is_float32(self):
        """apply_rescale always returns a float32 array."""
        from mri_suite.io.dicom_bridge import apply_rescale

        arr = np.ones((3, 3), dtype=np.int16)
        out = apply_rescale(arr)

        assert out.dtype == np.float32

    def test_negative_intercept_produces_negative_values(self):
        """Large negative intercept can produce negative output values."""
        from mri_suite.io.dicom_bridge import apply_rescale

        arr = np.zeros((5,), dtype=np.float32)
        out = apply_rescale(arr, rescale_slope=1.0, rescale_intercept=-500.0)

        assert np.all(out == pytest.approx(-500.0))


# ============================================================================
# TestGroupByEchoTime
# ============================================================================


class TestGroupByEchoTime:
    def _make_meta(self, te: float) -> dict:
        return {"te_ms": te}

    def test_single_echo_one_key(self):
        """A single TE value produces exactly one key in the output dict."""
        from mri_suite.io.dicom_bridge import group_by_echo_time

        metas = [self._make_meta(10.0)] * 5
        arrays = [np.zeros((4, 4)) for _ in range(5)]
        result = group_by_echo_time(metas, arrays)

        assert len(result) == 1
        assert 10.0 in result

    def test_two_echoes_two_keys(self):
        """Two distinct TEs produce two keys."""
        from mri_suite.io.dicom_bridge import group_by_echo_time

        metas = [
            self._make_meta(10.0),
            self._make_meta(20.0),
            self._make_meta(10.0),
            self._make_meta(20.0),
        ]
        arrays = [np.zeros((4, 4)) for _ in range(4)]
        result = group_by_echo_time(metas, arrays)

        assert set(result.keys()) == {10.0, 20.0}

    def test_slices_stacked_in_correct_order(self):
        """Slices belonging to the same TE are stacked preserving input order."""
        from mri_suite.io.dicom_bridge import group_by_echo_time

        # Three slices at TE=15 ms, each filled with its index value
        metas = [self._make_meta(15.0)] * 3
        arrays = [np.full((2, 2), float(i)) for i in range(3)]
        result = group_by_echo_time(metas, arrays)

        vol = result[15.0]
        assert vol.shape == (3, 2, 2)
        np.testing.assert_allclose(vol[0], 0.0)
        np.testing.assert_allclose(vol[1], 1.0)
        np.testing.assert_allclose(vol[2], 2.0)

    def test_sorted_by_te_ms(self):
        """Keys in the returned dict are sorted ascending by TE."""
        from mri_suite.io.dicom_bridge import group_by_echo_time

        tes = [30.0, 10.0, 20.0]
        metas = [self._make_meta(t) for t in tes]
        arrays = [np.zeros((2, 2)) for _ in tes]
        result = group_by_echo_time(metas, arrays)

        assert list(result.keys()) == [10.0, 20.0, 30.0]

    def test_missing_te_slice_skipped_with_warning(self, caplog):
        """Slices whose te_ms is None are skipped; a warning is emitted."""
        import logging

        from mri_suite.io.dicom_bridge import group_by_echo_time

        metas = [self._make_meta(5.0), {"te_ms": None}, self._make_meta(5.0)]
        arrays = [np.zeros((2, 2)) for _ in metas]

        with caplog.at_level(logging.WARNING, logger="dicom_bridge"):
            result = group_by_echo_time(metas, arrays)

        # Only the two valid slices are stacked
        assert result[5.0].shape[0] == 2


# ============================================================================
# TestWriteNIfTI
# ============================================================================


class TestWriteNIfTI:
    def test_file_created_at_output_path(self):
        """write_nifti_from_dicom creates a file at the specified path."""
        from mri_suite.io.dicom_bridge import write_nifti_from_dicom

        arr = np.random.default_rng(42).integers(0, 4096, (8, 16, 16), dtype=np.uint16)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "test.nii.gz"
            returned = write_nifti_from_dicom(arr, (1.0, 1.0, 3.0), out_path)
            assert out_path.exists(), "NIfTI file was not created."
            assert returned == out_path

    def test_rescale_applied_before_write(self):
        """Pixel values in the written NIfTI reflect the rescale transform."""
        import nibabel as nib

        from mri_suite.io.dicom_bridge import write_nifti_from_dicom

        arr = np.ones((4, 8, 8), dtype=np.float32) * 100.0
        slope, intercept = 2.0, -50.0
        expected_val = 100.0 * slope + intercept  # = 150.0

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "rescaled.nii.gz"
            write_nifti_from_dicom(
                arr,
                (1.0, 1.0, 1.0),
                out_path,
                rescale_slope=slope,
                rescale_intercept=intercept,
            )
            img = nib.load(str(out_path))
            data = img.get_fdata(dtype=np.float32)
            np.testing.assert_allclose(data, expected_val, rtol=1e-4)

    def test_nibabel_can_read_output(self):
        """nibabel.load succeeds on the written file and reports correct shape."""
        import nibabel as nib

        from mri_suite.io.dicom_bridge import write_nifti_from_dicom

        arr = np.zeros((5, 10, 10), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "readable.nii.gz"
            write_nifti_from_dicom(arr, (0.8, 0.8, 2.5), out_path)
            img = nib.load(str(out_path))
            # Shape after transpose: (cols=10, rows=10, slices=5)
            assert img.shape == (10, 10, 5)

    def test_empty_output_path_no_write(self, tmp_path, monkeypatch):
        """Passing an empty string as output_path returns a Path and does not write."""
        from mri_suite.io.dicom_bridge import write_nifti_from_dicom

        monkeypatch.chdir(tmp_path)
        arr = np.zeros((3, 4, 4), dtype=np.float32)
        returned = write_nifti_from_dicom(arr, (1.0, 1.0, 1.0), "")
        assert list(tmp_path.iterdir()) == []
        # Should not raise; no file created
        assert isinstance(returned, Path)
        assert str(returned) == "."

    def test_spacing_encoded_in_affine(self):
        """The NIfTI affine diagonal encodes the requested voxel spacing."""
        import nibabel as nib

        from mri_suite.io.dicom_bridge import write_nifti_from_dicom

        arr = np.zeros((4, 8, 8), dtype=np.float32)
        sp = (0.7, 0.7, 3.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "spacing.nii.gz"
            write_nifti_from_dicom(arr, sp, out_path)
            img = nib.load(str(out_path))
            zooms = img.header.get_zooms()
            # zooms order matches affine diagonal: (col_mm, row_mm, sl_mm)
            np.testing.assert_allclose(sorted(zooms[:3]), sorted(sp), rtol=1e-4)


# ============================================================================
# TestDicomSeriesDataclass
# ============================================================================


class TestDicomSeriesDataclass:
    def test_instantiation(self):
        """DicomSeries can be instantiated with required fields."""
        from mri_suite.io.dicom_bridge import DicomSeries

        arr = np.zeros((5, 64, 64), dtype=np.float32)
        meta = [{"te_ms": 10.0}] * 5
        ds = DicomSeries(pixel_array=arr, spacing_mm=(1.0, 1.0, 3.0), metadata=meta)

        assert ds.pixel_array.shape == (5, 64, 64)
        assert ds.spacing_mm == (1.0, 1.0, 3.0)
        assert len(ds.metadata) == 5

    def test_n_slices_field(self):
        """n_slices field can be set and retrieved."""
        from mri_suite.io.dicom_bridge import DicomSeries

        arr = np.zeros((10, 32, 32), dtype=np.float32)
        ds = DicomSeries(
            pixel_array=arr,
            spacing_mm=(0.9, 0.9, 2.0),
            metadata=[],
            n_slices=10,
        )
        assert ds.n_slices == 10

    def test_default_series_description_empty_string(self):
        """series_description defaults to an empty string when not supplied."""
        from mri_suite.io.dicom_bridge import DicomSeries

        arr = np.zeros((3, 8, 8), dtype=np.float32)
        ds = DicomSeries(pixel_array=arr, spacing_mm=(1.0, 1.0, 1.0), metadata=[])
        assert ds.series_description == ""

    def test_series_description_field(self):
        """series_description is stored verbatim."""
        from mri_suite.io.dicom_bridge import DicomSeries

        arr = np.zeros((2, 4, 4), dtype=np.float32)
        ds = DicomSeries(
            pixel_array=arr,
            spacing_mm=(1.0, 1.0, 1.0),
            metadata=[],
            series_description="T1_MPRAGE",
        )
        assert ds.series_description == "T1_MPRAGE"


# ============================================================================
# Folders with several series
# ============================================================================


def _write_series(folder, uid, size, spacing, thickness, n_slices):
    from pydicom.dataset import FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

    for i in range(n_slices):
        ds = Dataset()
        ds.file_meta = FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = MRImageStorage
        ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
        ds.SeriesInstanceUID, ds.InstanceNumber = uid, i + 1
        ds.Rows = ds.Columns = size
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit, ds.PixelRepresentation, ds.SamplesPerPixel = 15, 0, 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.PixelData = np.full((size, size), i, np.uint16).tobytes()
        ds.PixelSpacing, ds.SliceThickness = [spacing, spacing], thickness
        ds.save_as(str(folder / f"{uid}_{i}.dcm"), enforce_file_format=True)


@pytest.mark.parametrize(
    ("second", "shape", "warning"),
    [
        ((8, 0.5, 2.0), (3, 4, 4), "different shapes"),
        ((4, 0.5, 2.0), (2, 3, 4, 4), "different spacings"),
        ((4, 1.0, 5.0), (2, 3, 4, 4), None),
    ],
)
def test_several_series_use_the_spacing_of_the_first(second, shape, warning, tmp_path, caplog):
    """The spacing and slice count used to come from the last series and the stack."""
    from mri_suite.io.dicom_bridge import read_dicom_series

    _write_series(tmp_path, "1.2.1", 4, 1.0, 5.0, 3)
    _write_series(tmp_path, "1.2.2", *second, 3)
    out = read_dicom_series(tmp_path)
    assert out["pixel_array"].shape == shape
    assert out["spacing_mm"] == (1.0, 1.0, 5.0)
    assert out["n_slices"] == 3
    warned = [m for m in caplog.messages if m.startswith("Series have different")]
    assert len(warned) == (warning is not None)
    assert warning is None or warning in warned[0]
