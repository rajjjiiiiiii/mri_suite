"""Synthetic inputs for example 29 (DICOM bridge): three small classic per-slice DICOM series.

Writes ``dicom/sub01_mGRE`` (6 echoes x 6 slices, all in one series), ``dicom/sub01_T1w`` and
``dicom/sub01_FLAIR`` (one echo, 6 slices each) below ``data_dir``.  No patient data: every
identifier is made up.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

from .common import add_noise, tissue_maps

ROWS = COLS = 32
N_SLICES = 6
SLICE_MM, PIXEL_MM = 3.0, 1.5
TES_MGRE = [4.0, 9.0, 14.0, 19.0, 24.0, 29.0]


def _write_series(out_dir: Path, volumes: dict[float, np.ndarray], *, name: str, tr: float, fa: float, slope: float, intercept: float) -> None:
    """``volumes``: {TE (ms): (x, y, z) float array of true signal}; stored as uint16 = (signal - intercept) / slope."""
    out_dir.mkdir(parents=True, exist_ok=True)
    series_uid, study_uid = generate_uid(), generate_uid()
    instance = 0
    for echo_no, (te, vol) in enumerate(sorted(volumes.items()), start=1):
        stored = np.clip(np.round((vol - intercept) / slope), 0, 65535).astype(np.uint16)
        for k in range(N_SLICES):
            instance += 1
            meta = FileMetaDataset()
            meta.MediaStorageSOPClassUID = MRImageStorage
            meta.MediaStorageSOPInstanceUID = generate_uid()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            ds = FileDataset(str(out_dir / f"e{echo_no:02d}_s{k + 1:02d}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
            ds.SOPClassUID, ds.SOPInstanceUID = MRImageStorage, meta.MediaStorageSOPInstanceUID
            ds.Modality = "MR"
            ds.PatientID, ds.PatientName = "SYNTHETIC01", "Synthetic^Example"
            ds.StudyDate = "20240101"
            ds.StudyInstanceUID, ds.SeriesInstanceUID = study_uid, series_uid
            ds.SeriesDescription = name
            ds.Manufacturer, ds.ManufacturerModelName = "Synthetic", "Generator"
            ds.MagneticFieldStrength = 3.0
            ds.EchoTime, ds.RepetitionTime, ds.FlipAngle = te, tr, fa
            ds.EchoNumbers = echo_no
            ds.InstanceNumber = instance
            ds.SliceThickness = SLICE_MM
            ds.SliceLocation = k * SLICE_MM
            ds.ImagePositionPatient = [0.0, 0.0, k * SLICE_MM]
            ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
            ds.PixelSpacing = [PIXEL_MM, PIXEL_MM]
            ds.Rows, ds.Columns = ROWS, COLS
            ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
            ds.BitsAllocated = ds.BitsStored = 16
            ds.HighBit, ds.PixelRepresentation = 15, 0
            ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
            ds.PixelData = np.ascontiguousarray(stored[:, :, k]).tobytes()
            ds.save_as(str(out_dir / f"e{echo_no:02d}_s{k + 1:02d}.dcm"), enforce_file_format=True)


def make(data_dir) -> None:
    root = Path(data_dir) / "dicom"
    m = tissue_maps((ROWS, COLS, N_SLICES), seed=29)
    brain = m["brain"]
    t2star = np.where(brain, 0.45 * m["t2"], 1.0)    # ms; about 30-40 ms in brain
    s0 = m["m0"]

    mgre = {te: add_noise(s0 * np.exp(-te / t2star), 3.0, seed=int(te)) * brain for te in TES_MGRE}
    _write_series(root / "sub01_mGRE", mgre, name="sub01_mGRE", tr=40.0, fa=15.0, slope=0.5, intercept=0.0)

    t1w = {3.0: add_noise(s0 * (0.4 + 0.6 * (m["wm"] * 1.0 + m["gm"] * 0.7 + m["csf"] * 0.2)), 3.0, seed=2) * brain}
    _write_series(root / "sub01_T1w", t1w, name="sub01_T1w", tr=2000.0, fa=8.0, slope=1.0, intercept=0.0)

    flair = {90.0: add_noise(s0 * (m["wm"] * 0.5 + m["gm"] * 0.7 + m["csf"] * 0.05), 3.0, seed=3) * brain}
    _write_series(root / "sub01_FLAIR", flair, name="sub01_FLAIR", tr=9000.0, fa=90.0, slope=1.0, intercept=0.0)
