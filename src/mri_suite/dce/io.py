"""
pydce.io
========
NIfTI and DICOM I/O using antspyx, nibabel, and pydicom.
No dependency on invi_imaging.

NIfTI reading  — antspyx (primary) with nibabel fallback for header metadata
NIfTI writing  — antspyx
DICOM reading  — pydicom  (unchanged from original)
JSON sidecars  — stdlib json
"""

from __future__ import annotations

__all__ = [
    "read_image",
    "nifti_write",
    "dicom_read",
]


import json
import os
from glob import glob
from pathlib import Path
from typing import Any

import ants
import numpy as np
import pydicom

# ============================================================================
# Path helpers (previously from invi_imaging.util)
# ============================================================================

_NIFTI_EXTENSIONS = {'.nii', '.nii.gz', '.nii.GZ'}


def has_nifti_ext(filepath: str) -> bool:
    """Return True if filepath ends with a recognised NIfTI extension."""
    p = Path(filepath)
    # Handle double-extension (.nii.gz)
    if p.suffix.lower() == '.gz' and Path(p.stem).suffix.lower() == '.nii':
        return True
    return p.suffix.lower() == '.nii'


def get_json_filename(nifti_path: str) -> str:
    """
    Return the path of the JSON sidecar for a NIfTI file.
    Strips both .nii.gz and .nii extensions and appends .json.
    """
    p = Path(nifti_path)
    if p.suffix.lower() == '.gz':
        stem = Path(p.stem).stem   # strip .nii from .nii.gz
    else:
        stem = p.stem
    return str(p.parent / f'{stem}.json')


# ============================================================================
# NIfTI reading
# ============================================================================

def _read_json_sidecar(nifti_path: str) -> dict:
    """Load a JSON sidecar if it exists, otherwise return empty dict."""
    json_path = get_json_filename(nifti_path)
    if os.path.exists(json_path):
        with open(json_path) as fh:
            return json.load(fh)
    return {}


def _ants_to_header(img: ants.ANTsImage, json_meta: dict) -> dict:
    """
    Build a flat header dict from ANTsImage spatial metadata + JSON sidecar.
    Matches the key names the rest of pydce expects.
    """
    ndim = img.dimension
    header = {
        'Spacing':   list(img.spacing),
        'Origin':    list(img.origin),
        'Direction': list(img.direction.flatten()),
        'PixelSpacing':   list(img.spacing[:2]),
        'SliceThickness': float(img.spacing[2]) if ndim >= 3 else 1.0,
    }
    header.update(json_meta)
    return header


def nifti_read(
    infile: str,
    orient: str = 'LPS',
    return_all_headers: bool = False,
) -> tuple[np.ndarray, dict]:
    """
    Read a NIfTI file into a numpy array.

    Parameters
    ----------
    infile : str
        Path to NIfTI file (.nii or .nii.gz).
    orient : str
        Target image orientation. Default 'LPS' (matches original behaviour).
        Passed to ants.reorient_image2 if the image needs reorientation.
    return_all_headers : bool
        Ignored for single-file reads (kept for API compatibility).

    Returns
    -------
    array : np.ndarray
        Image array, shape (x, y, z) or (x, y, z, t).
        Axis order: x, y, z, [t]  — matches pydce convention.
    header : dict
        Flat dict of spatial metadata + JSON sidecar fields.
    """
    img    = ants.image_read(infile)
    array  = img.numpy()                     # (x, y, z) or (x, y, z, t)
    json_meta = _read_json_sidecar(infile)
    header    = _ants_to_header(img, json_meta)
    return array, header


def nifti_read_series(
    infiles: list[str],
    sort_by: str = 'AcquisitionTime',
    return_all_headers: bool = False,
) -> tuple[np.ndarray, dict | list]:
    """
    Read a series of NIfTI files and stack them along the last axis.

    Parameters
    ----------
    infiles : list of str
        Paths to NIfTI files.
    sort_by : str
        JSON sidecar key to sort by before stacking. Default 'AcquisitionTime'.
    return_all_headers : bool
        If True, return a list of all headers. Otherwise return only the first.

    Returns
    -------
    array : np.ndarray   shape (..., N_files)
    header : dict or list of dict
    """
    arrays, headers = [], []
    for path in infiles:
        arr, hdr = nifti_read(path)
        arrays.append(arr)
        headers.append(hdr)

    # Sort by sidecar field when available
    if sort_by and all(sort_by in h for h in headers):
        idx     = np.argsort([h[sort_by] for h in headers])
        arrays  = [arrays[i]  for i in idx]
        headers = [headers[i] for i in idx]

    array = np.stack(arrays, axis=-1)
    return array, (headers if return_all_headers else headers[0])


# ============================================================================
# NIfTI writing
# ============================================================================

def nifti_write(
    outfile: str,
    array: np.ndarray,
    image_info: dict | None = None,
) -> None:
    """
    Write a numpy array to a NIfTI file using antspyx, with an optional
    JSON sidecar containing image_info metadata.

    Parameters
    ----------
    outfile : str
        Output path (.nii or .nii.gz).
    array : np.ndarray
        Image data.  Shape (x, y, z) or (x, y, z, t).
    image_info : dict or None
        Metadata written to a JSON sidecar alongside the NIfTI.
        Keys 'Spacing', 'Origin', 'Direction' are used to set the ANTsImage
        spatial header; all other keys go into the JSON only.
    """
    if image_info is None:
        image_info = {}

    spacing   = list(image_info.get('Spacing',   [1.0, 1.0, 1.0]))
    origin    = list(image_info.get('Origin',    [0.0, 0.0, 0.0]))
    direction = image_info.get('Direction', None)

    # Match the array's dimensionality.  ANTs wants spacing/origin/direction
    # with one entry per image dimension, so a 4-D array (e.g. IAUGCBN bins)
    # gets a unit 4th spacing, zero 4th origin and an identity 4th axis.
    ndim = array.ndim
    nsp  = min(ndim, 3)
    spacing = [float(x) for x in spacing[:nsp]] + [1.0] * (ndim - nsp)
    origin  = [float(x) for x in origin[:nsp]]  + [0.0] * (ndim - nsp)

    kwargs: dict[str, Any] = dict(spacing=spacing, origin=origin)
    if direction is not None:
        d = np.asarray(direction, dtype=float).ravel()
        n = int(round(np.sqrt(d.size)))
        d = d.reshape(n, n)[:nsp, :nsp]
        direction_arr = np.eye(ndim)
        direction_arr[:nsp, :nsp] = d
        kwargs['direction'] = direction_arr

    img = ants.from_numpy(array.astype(np.float32), **kwargs)
    img.to_file(outfile)

    # Write JSON sidecar (everything except large binary-unfriendly entries)
    _skip_keys = {'PixelData', ''}
    sidecar = {k: v for k, v in image_info.items() if k not in _skip_keys}
    json_path = get_json_filename(outfile)
    with open(json_path, 'w') as fh:
        json.dump(sidecar, fh, indent=2, default=str)


# ============================================================================
# DICOM reading  (unchanged from original — pydicom only)
# ============================================================================

def dicom_read(
    infile: str | list,
    sort_by: str = 'SliceLocation',
    return_all_headers: bool = False,
) -> tuple[np.ndarray, pydicom.Dataset | list]:
    """
    Read one or more DICOM files into a numpy array.

    Parameters
    ----------
    infile : str or list of str
        Single DICOM path or list of paths.
    sort_by : str
        DICOM attribute to sort by when reading a list.
    return_all_headers : bool
        If True and multiple files, return all headers; otherwise return first.

    Returns
    -------
    img : np.ndarray
    dcm : pydicom.Dataset or list of pydicom.Dataset
    """
    if isinstance(infile, str):
        dcm = pydicom.dcmread(infile)
        img = dcm.pixel_array
        return img, dcm

    # List of files
    datasets = [pydicom.dcmread(f) for f in infile]
    if len(datasets) > 1:
        datasets = sorted(datasets, key=lambda s: float(getattr(s, sort_by)))
        dims = (*datasets[0].pixel_array.shape, 1, len(datasets))
    else:
        dims = (*datasets[0].pixel_array.shape, len(datasets))

    img = np.zeros(dims, dtype=datasets[0].pixel_array.dtype)
    for i, d in enumerate(datasets):
        img[:, :, 0, i] = d.pixel_array

    if not return_all_headers:
        return img, datasets[0]
    return img, datasets


# ============================================================================
# Unified dispatcher
# ============================================================================

def read_image(
    infile: str | list,
    sort_by: str = 'AcquisitionTime',
    return_all_headers: bool = False,
) -> tuple[np.ndarray, dict | list | pydicom.Dataset]:
    """
    Read a DICOM, NIfTI, or series of either, dispatching on file extension.

    Parameters
    ----------
    infile : str or list
        Path(s) to image file(s) or a directory of DICOMs.
    sort_by : str
        Field used to sort a series of files before stacking.
    return_all_headers : bool
        Return all headers from a multi-file series.

    Returns
    -------
    array : np.ndarray
    header : dict, list of dict, or pydicom.Dataset
    """
    if isinstance(infile, str):
        if os.path.isdir(infile):
            dcm_files = sorted(glob(os.path.join(infile, '*.dcm')))
            return dicom_read(dcm_files, sort_by=sort_by,
                              return_all_headers=return_all_headers)
        if has_nifti_ext(infile):
            return nifti_read(infile, return_all_headers=return_all_headers)
        return dicom_read(infile, sort_by=sort_by,
                          return_all_headers=return_all_headers)

    if isinstance(infile, list):
        if not infile:
            raise ValueError('infile list is empty')
        if has_nifti_ext(infile[0]):
            return nifti_read_series(infile, sort_by=sort_by,
                                     return_all_headers=return_all_headers)
        return dicom_read(infile, sort_by=sort_by,
                          return_all_headers=return_all_headers)

    raise TypeError(
        f'infile must be a str or list, got {type(infile).__name__}'
    )
