"""
DICOM Bridge — Conversion and Metadata Extraction
===================================================
Utilities for reading DICOM series, extracting acquisition parameters,
applying DICOM rescale transforms, grouping multi-echo data, and writing
NIfTI files from DICOM pixel data.

Physics background
------------------
DICOM stores raw integer pixel values (stored values, SV).  The linear
relationship to physical units (Hounsfield units for CT, arbitrary signal
units for MRI) is encoded in two tags:

    RescaleSlope     (0028,1053)
    RescaleIntercept (0028,1052)

    output = SV × slope + intercept

For MRI the "output" is typically in scanner-specific units; for CT it is
Hounsfield units (HU).

Multi-echo acquisitions (e.g. T2 mapping) store separate series — or
separate instances within one series — that share the same spatial geometry
but differ in echo time (TE, tag 0018,0081).  Grouping by TE and stacking
the 2-D slices into 3-D volumes is a common preprocessing step.

The NIfTI affine encodes voxel size and image orientation.  When orientation
information is not available from the DICOM header we construct a simple
diagonal affine from the PixelSpacing and SliceThickness tags.

Quick start
-----------
    from mri_suite.io.dicom_bridge import read_dicom_series, extract_acq_params
    from mri_suite.io.dicom_bridge import apply_rescale, group_by_echo_time
    from mri_suite.io.dicom_bridge import write_nifti_from_dicom, DicomSeries

    # Read a whole directory of .dcm files
    result = read_dicom_series("/path/to/dicoms")
    vol    = result["pixel_array"]          # float32 array

    # Extract acquisition parameters from the first file
    params = extract_acq_params(result["metadata"][0])
    print(params["te_ms"], params["tr_ms"])

    # Write a NIfTI
    out = write_nifti_from_dicom(vol, result["spacing_mm"], "out.nii.gz")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# ============================================================================
# Public API
# ============================================================================
__all__ = [
    "read_dicom_series",
    "extract_acq_params",
    "apply_rescale",
    "group_by_echo_time",
    "write_nifti_from_dicom",
    "DicomSeries",
]

# Tags we always try to pull from every DICOM instance
_STANDARD_TAGS = [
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
]


# ============================================================================
# Dataclass
# ============================================================================


@dataclass
class DicomSeries:
    """Container for a stacked DICOM series.

    Attributes
    ----------
    pixel_array : np.ndarray
        Stacked pixel data, shape (slices, rows, cols) or (series, slices,
        rows, cols).  dtype is float32 after conversion.
    spacing_mm : tuple
        (row_spacing_mm, col_spacing_mm, slice_spacing_mm).
    metadata : list[dict]
        One metadata dict per DICOM file (output of :func:`extract_acq_params`).
    series_description : str
        SeriesDescription tag from the first file, or empty string.
    n_slices : int
        Number of slices (first spatial dimension of pixel_array).
    """

    pixel_array: np.ndarray
    spacing_mm: tuple
    metadata: list[dict]
    series_description: str = ""
    n_slices: int = 0


# ============================================================================
# I/O helpers
# ============================================================================


def _save_nifti(
    img,  # nibabel NIfTI image object
    output_path: str | Path,
) -> Path:
    """
    Save *img* to *output_path*.

    This is a no-op when ``output_path == ""``; the caller is responsible for
    constructing the image object regardless, so unit tests can pass an empty
    string to skip disk I/O entirely.
    """
    output_path = Path(output_path)
    if str(output_path) == "":
        logger.debug("_save_nifti: empty output_path — skipping write.")
        return output_path
    import nibabel as nib  # noqa: PLC0415

    nib.save(img, str(output_path))
    logger.debug("NIfTI written to %s.", output_path)
    return output_path


def _get_tag(dataset, tag_name: str, default=None):
    """
    Safely retrieve a tag from a pydicom Dataset or a plain dict.

    Returns *default* (``None``) if the tag is absent or cannot be read.
    """
    try:
        if isinstance(dataset, dict):
            return dataset.get(tag_name, default)
        val = getattr(dataset, tag_name, default)
        return val
    except (AttributeError, KeyError, ValueError, TypeError, NotImplementedError):
        # pydicom raises these for a missing tag or a value it cannot convert.
        return default


# ============================================================================
# Core functions
# ============================================================================


def read_dicom_series(
    dicom_dir: str | Path,
    sort_by: str = "InstanceNumber",
) -> dict:
    """
    Read all ``.dcm`` files in *dicom_dir*, sort by the DICOM tag *sort_by*,
    and stack into a 3-D array ``(slices × rows × cols)``.

    If the directory contains multiple series (detected by unique
    SeriesInstanceUID values) the function stacks each independently and
    returns a 4-D array ``(n_series × slices_per_series × rows × cols)``.
    When a file cannot be read it is silently skipped with a warning.

    Parameters
    ----------
    dicom_dir : str or Path
        Directory containing ``.dcm`` files.  All ``*.dcm`` files are loaded
        (non-recursive).
    sort_by : str
        DICOM tag name used to sort instances within each series.  Typical
        choices: ``"InstanceNumber"`` (default), ``"SliceLocation"``.

    Returns
    -------
    dict
        ``pixel_array``  — float32 ndarray, shape ``(slices, rows, cols)``
                           or ``(n_series, slices, rows, cols)``.
        ``n_slices``     — total number of slices in the first series (int).
        ``series_uid``   — SeriesInstanceUID string, or list of strings when
                           multiple series are present.
        ``metadata``     — list of dicts (one per file) from
                           :func:`extract_acq_params`.
        ``spacing_mm``   — ``(row, col, slice)`` pixel spacing tuple; slice
                           spacing estimated from SliceThickness of the first
                           file.  A missing or unreadable value is taken
                           as 1.0 mm, with a logged warning.  With several
                           series it is the spacing of the first one, and a
                           warning is logged when the others differ.
    """
    import pydicom  # noqa: PLC0415

    dicom_dir = Path(dicom_dir)
    dcm_files = sorted(dicom_dir.glob("*.dcm"))
    if not dcm_files:
        dcm_files = sorted(dicom_dir.glob("*.DCM"))

    datasets: list = []
    for fpath in dcm_files:
        try:
            ds = pydicom.dcmread(str(fpath), force=True)
            datasets.append(ds)
        # pydicom raises assorted types on a damaged file; skip it and say so.
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipping %s: %s", fpath.name, exc)

    if not datasets:
        raise ValueError(f"No readable DICOM files found in {dicom_dir}.")

    logger.info("Loaded %d DICOM files from %s.", len(datasets), dicom_dir)

    # ------------------------------------------------------------------
    # Group by SeriesInstanceUID
    # ------------------------------------------------------------------
    series_map: dict[str, list] = {}
    for ds in datasets:
        uid = str(getattr(ds, "SeriesInstanceUID", "unknown"))
        series_map.setdefault(uid, []).append(ds)

    # ------------------------------------------------------------------
    # Sort each series and stack pixel arrays
    # ------------------------------------------------------------------
    def _sort_key(ds):
        val = getattr(ds, sort_by, None)
        try:
            return float(val)
        except (TypeError, ValueError):
            return 0.0

    series_volumes = []
    series_uids = []
    all_metadata = []
    series_spacings = []

    for uid, group in series_map.items():
        group_sorted = sorted(group, key=_sort_key)
        arrays = []
        for ds in group_sorted:
            try:
                arr = ds.pixel_array.astype(np.float32)
            # Decoders raise assorted types; one bad instance is skipped and logged.
            except Exception as exc:  # noqa: BLE001
                logger.warning("pixel_array failed for one instance: %s", exc)
                continue
            arrays.append(arr)
            all_metadata.append(extract_acq_params(ds))

        if not arrays:
            continue

        vol = np.stack(arrays, axis=0)  # (slices, rows, cols)
        series_volumes.append(vol)
        series_uids.append(uid)

        # Extract spacing from the first dataset in this series
        first_ds = group_sorted[0]
        try:
            ps = first_ds.PixelSpacing  # [row_mm, col_mm]
            row_mm = float(ps[0])
            col_mm = float(ps[1])
        except (AttributeError, IndexError, TypeError, ValueError):
            row_mm, col_mm = 1.0, 1.0
            logger.warning(
                "Series %s has no usable PixelSpacing; 1.0 x 1.0 mm is assumed. "
                "Voxel sizes and volumes from it will be wrong.",
                uid,
            )
        try:
            sl_mm = float(first_ds.SliceThickness)
        except (AttributeError, TypeError, ValueError):
            sl_mm = 1.0
            logger.warning(
                "Series %s has no usable SliceThickness; 1.0 mm is assumed. "
                "Voxel sizes and volumes from it will be wrong.",
                uid,
            )
        series_spacings.append((row_mm, col_mm, sl_mm))

    if not series_volumes:
        raise ValueError("No pixel data could be extracted from DICOM files.")

    # The first series is the one returned (alone or first in the stack), so the
    # spacing and slice count are its own.
    spacing_mm = series_spacings[0]
    n_slices = int(series_volumes[0].shape[0])

    if len(series_volumes) == 1:
        pixel_array = series_volumes[0]
        series_uid_out: str | list[str] = series_uids[0]
    else:
        # Attempt to stack if shapes agree; otherwise keep list
        shapes = [v.shape for v in series_volumes]
        if len(set(shapes)) == 1:
            pixel_array = np.stack(series_volumes, axis=0)
            if not np.allclose(series_spacings, spacing_mm, rtol=1e-3):
                logger.warning(
                    "Series have different spacings %s mm; spacing_mm is that of the first "
                    "series (%s) and is wrong for the others. Read them from separate folders.",
                    series_spacings,
                    series_uids[0],
                )
        else:
            logger.warning("Series have different shapes %s; returning first series only.", shapes)
            pixel_array = series_volumes[0]
        series_uid_out = series_uids

    logger.info("Stacked pixel array shape: %s, spacing: %s mm.", pixel_array.shape, spacing_mm)

    return {
        "pixel_array": pixel_array,
        "n_slices": n_slices,
        "series_uid": series_uid_out,
        "metadata": all_metadata,
        "spacing_mm": spacing_mm,
    }


# ============================================================================
# Parameter extraction
# ============================================================================


def extract_acq_params(
    dicom_dataset,
) -> dict:
    """
    Extract standard acquisition parameters from a DICOM dataset or tag dict.

    Accepts either a ``pydicom.Dataset`` object or a plain ``dict`` whose keys
    are the DICOM attribute names (as returned by pydicom, e.g.
    ``"EchoTime"``).  All missing tags are stored as ``None`` rather than
    raising.

    Parameters
    ----------
    dicom_dataset : pydicom.Dataset or dict
        Source of DICOM tag values.

    Returns
    -------
    dict
        Flat dict with the following keys (value is ``None`` if the tag is
        absent):

        ==================  ========================  ====================
        Key                 DICOM tag                 Type when present
        ==================  ========================  ====================
        te_ms               EchoTime                  float
        tr_ms               RepetitionTime            float
        flip_angle_deg      FlipAngle                 float
        b_value             DiffusionBValue           float
        field_strength_T    MagneticFieldStrength     float
        manufacturer        Manufacturer              str
        model_name          ManufacturerModelName     str
        patient_id          PatientID                 str
        study_date          StudyDate                 str
        series_description  SeriesDescription         str
        echo_number         EchoNumbers               int
        slice_thickness_mm  SliceThickness            float
        pixel_spacing_mm    PixelSpacing              tuple(float, float)
        matrix_size         Rows × Columns            tuple(int, int)
        ==================  ========================  ====================
    """

    def _float(attr):
        val = _get_tag(dicom_dataset, attr)
        if val is None:
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    def _int(attr):
        val = _get_tag(dicom_dataset, attr)
        if val is None:
            return None
        try:
            return int(val)
        except (TypeError, ValueError):
            return None

    def _str(attr):
        val = _get_tag(dicom_dataset, attr)
        if val is None:
            return None
        return str(val).strip()

    # PixelSpacing is a pydicom DSfloat sequence [row, col]
    ps_raw = _get_tag(dicom_dataset, "PixelSpacing")
    if ps_raw is not None:
        try:
            pixel_spacing: tuple | None = (float(ps_raw[0]), float(ps_raw[1]))
        except (IndexError, TypeError, ValueError):
            pixel_spacing = None
    else:
        pixel_spacing = None

    # matrix_size from Rows × Columns
    rows = _int("Rows")
    cols = _int("Columns")
    matrix_size: tuple | None = (rows, cols) if (rows is not None and cols is not None) else None

    result = {
        "te_ms": _float("EchoTime"),
        "tr_ms": _float("RepetitionTime"),
        "flip_angle_deg": _float("FlipAngle"),
        "b_value": _float("DiffusionBValue"),
        "field_strength_T": _float("MagneticFieldStrength"),
        "manufacturer": _str("Manufacturer"),
        "model_name": _str("ManufacturerModelName"),
        "patient_id": _str("PatientID"),
        "study_date": _str("StudyDate"),
        "series_description": _str("SeriesDescription"),
        "echo_number": _int("EchoNumbers"),
        "slice_thickness_mm": _float("SliceThickness"),
        "pixel_spacing_mm": pixel_spacing,
        "matrix_size": matrix_size,
    }

    logger.debug(
        "extract_acq_params: te=%.1f ms, tr=%.1f ms",
        result["te_ms"] or 0.0,
        result["tr_ms"] or 0.0,
    )
    return result


# ============================================================================
# Rescale transform
# ============================================================================


def apply_rescale(
    pixel_array: np.ndarray,
    rescale_slope: float = 1.0,
    rescale_intercept: float = 0.0,
) -> np.ndarray:
    """
    Apply the DICOM linear rescale transform.

        output = pixel_array × rescale_slope + rescale_intercept

    This converts stored integer pixel values to meaningful physical units
    (Hounsfield units for CT; scanner-dependent signal units for MRI).

    Parameters
    ----------
    pixel_array : np.ndarray
        Raw pixel data (any numeric dtype).
    rescale_slope : float
        RescaleSlope tag value (default 1.0 — identity).
    rescale_intercept : float
        RescaleIntercept tag value (default 0.0 — no offset).

    Returns
    -------
    np.ndarray
        float32 array with the rescale applied.
    """
    arr = np.asarray(pixel_array, dtype=np.float32)
    out = arr * float(rescale_slope) + float(rescale_intercept)
    logger.debug(
        "apply_rescale: slope=%.4f intercept=%.4f, out range [%.2f, %.2f].",
        rescale_slope,
        rescale_intercept,
        float(out.min()),
        float(out.max()),
    )
    return out.astype(np.float32)


# ============================================================================
# Echo-time grouping
# ============================================================================


def group_by_echo_time(
    metadata_list: list[dict],
    pixel_arrays: list[np.ndarray],
) -> dict[float, np.ndarray]:
    """
    Group 2-D slices by echo time (TE) and stack into 3-D volumes.

    Slices for which ``te_ms`` is ``None`` are silently skipped with a
    warning.  Within each TE group the slices are returned in the order they
    appear in *metadata_list* / *pixel_arrays* (preserve acquisition order).

    Parameters
    ----------
    metadata_list : list[dict]
        List of dicts as returned by :func:`extract_acq_params`, one per
        2-D slice.
    pixel_arrays : list[np.ndarray]
        Corresponding 2-D (rows × cols) pixel arrays.

    Returns
    -------
    dict[float, np.ndarray]
        ``{te_ms: volume}`` mapping, sorted by TE in ascending order.
        Each volume has shape ``(n_slices_at_te, rows, cols)``.
    """
    if len(metadata_list) != len(pixel_arrays):
        raise ValueError(
            f"metadata_list ({len(metadata_list)}) and pixel_arrays "
            f"({len(pixel_arrays)}) must have the same length."
        )

    groups: dict[float, list[np.ndarray]] = {}
    for meta, arr in zip(metadata_list, pixel_arrays):
        te = meta.get("te_ms") if isinstance(meta, dict) else None
        if te is None:
            logger.warning("Skipping slice with missing te_ms.")
            continue
        te_key = float(te)
        groups.setdefault(te_key, []).append(np.asarray(arr, dtype=np.float32))

    result: dict[float, np.ndarray] = {}
    for te_key in sorted(groups.keys()):
        slices = groups[te_key]
        result[te_key] = np.stack(slices, axis=0)
        logger.debug(
            "TE %.2f ms: %d slices stacked into shape %s.",
            te_key,
            len(slices),
            result[te_key].shape,
        )

    logger.info("group_by_echo_time: %d TE groups found: %s.", len(result), list(result.keys()))
    return result


# ============================================================================
# NIfTI output
# ============================================================================


def write_nifti_from_dicom(
    pixel_array: np.ndarray,
    spacing_mm: tuple,
    output_path: str | Path,
    rescale_slope: float = 1.0,
    rescale_intercept: float = 0.0,
) -> Path:
    """
    Write a NIfTI file from DICOM pixel data.

    The rescale transform is applied before writing.  A diagonal affine matrix
    is constructed from *spacing_mm*; the image is placed at the origin with
    no rotation (suitable when full orientation information is unavailable).

    Parameters
    ----------
    pixel_array : np.ndarray
        DICOM pixel array, any shape and numeric dtype.
    spacing_mm : tuple
        Voxel dimensions ``(row_mm, col_mm, slice_mm)``.  Extra elements are
        ignored; missing elements default to 1.0 mm.
    output_path : str or Path
        Destination file path (e.g. ``"out.nii.gz"``).  An empty string
        constructs the image but skips writing (useful for testing).
    rescale_slope : float
        Applied before writing (default 1.0).
    rescale_intercept : float
        Applied before writing (default 0.0).

    Returns
    -------
    Path
        Resolved *output_path* (even when writing was skipped).
    """
    import nibabel as nib  # noqa: PLC0415

    # Apply rescale
    data = apply_rescale(pixel_array, rescale_slope, rescale_intercept)

    # NIfTI convention: axes are (x=cols, y=rows, z=slices) but we keep the
    # DICOM (slices, rows, cols) order and transpose to (cols, rows, slices)
    # so that nibabel produces an image consistent with scanner orientation.
    if data.ndim == 3:
        nii_data = data.transpose(2, 1, 0)  # (cols, rows, slices)
    elif data.ndim == 4:
        nii_data = data.transpose(3, 2, 1, 0)  # (cols, rows, slices, vols)
    else:
        nii_data = data  # pass-through for unusual dims

    # Build diagonal affine from spacing
    sp = list(spacing_mm) + [1.0, 1.0]  # pad to at least 3 elements
    row_mm, col_mm, sl_mm = float(sp[0]), float(sp[1]), float(sp[2])
    affine = np.diag([col_mm, row_mm, sl_mm, 1.0]).astype(np.float64)

    img = nib.Nifti1Image(nii_data, affine=affine)
    img.header.set_xyzt_units("mm", "sec")

    # Path("") becomes ".", so the empty-string check must run before the
    # conversion or nibabel writes a stray "..nii" in the working directory.
    skip_write = str(output_path) == ""
    output_path = Path(output_path)
    if not skip_write:
        _save_nifti(img, output_path)

    logger.info(
        "write_nifti_from_dicom: shape %s → %s, spacing %s mm.",
        pixel_array.shape,
        output_path.name or "<no write>",
        spacing_mm,
    )
    return output_path
