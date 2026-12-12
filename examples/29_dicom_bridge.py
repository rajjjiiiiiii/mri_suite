"""
Example 29 — DICOM to NIfTI Bridge (dicom_bridge.py)
=====================================================
Reading multi-echo GRE DICOM series, extracting acquisition parameters,
applying DICOM rescaling, grouping echoes, and writing NIfTI outputs for
downstream T2* fitting.

Pipeline stages
---------------
  1.  Read a multi-echo DICOM series directory → DicomSeries dataclass
  2.  Extract acquisition parameters: TE, TR, flip angle, field strength
  3.  Group slices by echo time → multi-echo volume dictionary
  4.  Apply RescaleSlope / RescaleIntercept to recover physical signal units
  5.  Write each echo as a separate 3-D NIfTI file
  6.  Stack all echoes into a 4-D NIfTI for T2* fitting
  7.  DicomSeries dataclass inspection and metadata export
  8.  Batch conversion: loop over multiple DICOM series directories

Physics background
------------------
  Multi-echo GRE (mGRE) sequence:
    A single RF excitation is followed by N gradient echoes read out at echo
    times TE_1, TE_2, …, TE_N.  The signal at each echo decays as:
      S(TE) = S0 · exp(−TE / T2*)
    where T2* (ms) combines spin–spin relaxation (T2) and susceptibility-
    induced field inhomogeneity (T2'):  1/T2* = 1/T2 + 1/T2'.

    Multi-echo acquisitions provide the TE series needed for voxelwise T2*
    mapping, R2* = 1/T2* mapping (used in iron and myelin quantification), and
    QSM (quantitative susceptibility mapping).

  DICOM pixel data rescaling (PS 3.3 §C.7.6.3.1.4):
    Stored pixel values P are converted to output values U via:
      U = RescaleSlope × P + RescaleIntercept
    For magnitude images U is the MR signal in arbitrary units; for phase
    images RescaleSlope/Intercept map the stored integer to radians or milliradians
    depending on vendor convention.  Always apply rescaling before any
    quantitative analysis.

  DICOM series organisation for mGRE:
    Each DICOM file corresponds to one slice at one echo time.  Files from all
    echoes are stored in a single directory (common vendor behaviour on Siemens,
    GE, Philips).  The EchoTime tag (0018,0081) distinguishes echoes; ImagePosition
    and SliceLocation tags identify spatial position.  Sorting by (EchoTime,
    SliceLocation) builds the correctly ordered 4-D array.

  Field-of-view and NIfTI affine:
    A scanner-registered NIfTI affine is built from the DICOM
    ImageOrientationPatient, ImagePositionPatient, and PixelSpacing tags.
    mri_suite's write_nifti_from_dicom does NOT do this: it writes a diagonal
    affine from PixelSpacing / SliceThickness only (origin 0, no rotation),
    which is fine for voxel-wise fitting but not for cross-modality
    registration — use dcm2niix for that.

Analysis notes
--------------
  - Always apply RescaleSlope / RescaleIntercept before any quantitative
    analysis; raw stored pixel values are integers and not in physical units.
  - Sort DICOM slices by (EchoTime, SliceLocation) — not by InstanceNumber
    which may not be monotonically ordered across echoes on all vendors.
  - Verify the NIfTI affine against known FOV / voxel size after conversion;
    use nibabel's nib.aff2axcodes() to confirm orientation (RAS / LAS / etc.).
  - For phase images, check the RescaleSlope and Intercept carefully: vendors
    differ in whether phase is stored in radians, milliradians, or scaled
    integers; incorrect interpretation causes QSM / B0 map errors.
  - Multi-echo stacks must have consistent slice positions across all echoes;
    minor patient motion between echoes (rare but possible on long TR sequences)
    introduces echo-to-echo misalignment — inspect the header positions.
  - Batch conversion loops should validate that all expected echo times are
    present for each subject before proceeding to T2* fitting; missing echoes
    cause silent bias in multi-parameter fits.

Data requirements
-----------------
  - DICOM_DIR    = "data/dicom/sub01_mGRE/"       # directory of .dcm files
  - OUTDIR       = "./nifti_output/"
  - SERIES_DIRS  = ["data/dicom/sub01_mGRE/",
                     "data/dicom/sub01_T1w/",
                     "data/dicom/sub01_FLAIR/"]

Expected outputs
----------------
  nifti_output/
    sub01_mGRE_echo01_TE2p38ms.nii.gz    — first echo volume
    sub01_mGRE_echo02_TE4p76ms.nii.gz
    sub01_mGRE_echo03_TE7p14ms.nii.gz
    sub01_mGRE_echo04_TE9p52ms.nii.gz
    sub01_mGRE_4D_allEchoes.nii.gz       — (x, y, z, n_echo) 4-D volume
    sub01_mGRE_4D_allEchoes.json         — BIDS sidecar with echo times
    sub01_mGRE_4D.nii.gz                 — step-8 batch copy of the mGRE series
    sub01_T1w.nii.gz
    sub01_FLAIR.nii.gz
    series_manifest.json                 — metadata for all converted series
"""

from __future__ import annotations

import json
import logging
import os
import numpy as np
import pydicom

from mri_suite.io.dicom_bridge import (
    read_dicom_series,
    extract_acq_params,
    apply_rescale,
    group_by_echo_time,
    write_nifti_from_dicom,
    DicomSeries,
)

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths — replace with real files / directories
# ─────────────────────────────────────────────────────────────────────────────

DICOM_DIR   = "data/dicom/sub01_mGRE/"     # directory containing .dcm files
OUTDIR      = "./nifti_output/"

# Series directories for the batch conversion in step 8
SERIES_DIRS = [
    "data/dicom/sub01_mGRE/",
    "data/dicom/sub01_T1w/",
    "data/dicom/sub01_FLAIR/",
]

SUBJECT_ID = "sub01"

os.makedirs(OUTDIR, exist_ok=True)


def first_header(dicom_dir: str) -> pydicom.Dataset:
    """Header (no pixel data) of the first .dcm file in *dicom_dir*."""
    first = sorted(f for f in os.listdir(dicom_dir) if f.lower().endswith(".dcm"))[0]
    return pydicom.dcmread(os.path.join(dicom_dir, first), stop_before_pixels=True)


def read_rescale_tags(ds: pydicom.Dataset) -> tuple[float, float]:
    """RescaleSlope / RescaleIntercept of one DICOM header.

    mri_suite's extract_acq_params does not return the rescale tags and
    read_dicom_series returns stored (un-rescaled) values, so the tags are
    read here with pydicom.  This assumes one slope/intercept for the whole
    series; some vendors (e.g. Philips) can vary them per slice.
    """
    return (float(getattr(ds, "RescaleSlope", 1.0)),
            float(getattr(ds, "RescaleIntercept", 0.0)))


def slices_of(pixel_array: np.ndarray) -> list[np.ndarray]:
    """Flatten a (slices, rows, cols) or (n_series, slices, rows, cols) array
    into a list of 2-D slices, in the same order as the metadata list."""
    return list(pixel_array.reshape(-1, *pixel_array.shape[-2:]))


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Read a multi-echo DICOM series directory
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. Read DICOM series directory")
print("=" * 60)

# read_dicom_series loads all *.dcm files in the directory (non-recursive),
# sorts each series by one DICOM tag (sort_by, default InstanceNumber) and
# returns a dict:
#   pixel_array  (slices, rows, cols) stored values as float32, or
#                (n_series, slices, rows, cols) when several series are found
#   metadata     one extract_acq_params() dict per slice, same order
#   spacing_mm   (row, col, slice) from PixelSpacing / SliceThickness
#   series_uid, n_slices
# Sorting by SliceLocation keeps each echo's slices in spatial order; the
# echoes are separated by TE in step 3.
#
# Vendor notes:
#   Siemens: mosaic / enhanced (multi-frame) DICOM is not demosaiced by
#            mri_suite — convert those with dcm2niix instead.
#   GE:      classic per-slice DICOM files; separate series per echo
#            (returned as a 4-D (n_series, …) array).
#   Philips: per-slice, but all echoes in one series directory (most common).

series_dict = read_dicom_series(DICOM_DIR, sort_by="SliceLocation")

# Wrap the result in the DicomSeries dataclass for structured access
series = DicomSeries(
    pixel_array        = series_dict["pixel_array"],
    spacing_mm         = series_dict["spacing_mm"],
    metadata           = series_dict["metadata"],
    series_description = series_dict["metadata"][0]["series_description"] or "",
    n_slices           = series_dict["n_slices"],
)

echo_times_ms = sorted({m["te_ms"] for m in series.metadata if m["te_ms"] is not None})

print(f"\n  Series loaded from: {DICOM_DIR}")
print(f"  Number of DICOM files read: {len(series.metadata)}")
print(f"  Pixel array shape:          {series.pixel_array.shape}"
      f"  (slices, rows, cols)  or  (series, slices, rows, cols)")
print(f"  Unique echo times found:    {len(echo_times_ms)}")
print(f"  Echo times (ms):            {[f'{te:.2f}' for te in echo_times_ms]}")
print(f"  Number of slices (stacked): {series.n_slices}  (all echoes together)")
print(f"  Slice thickness (mm):       {series.spacing_mm[2]:.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Extract acquisition parameters
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. Extract acquisition parameters")
print("=" * 60)

# extract_acq_params reads DICOM tags from one pydicom Dataset (or a dict
# keyed by DICOM attribute names) into a flat dict.  read_dicom_series has
# already run it on every file (series.metadata); here it is called on the
# first file's header directly:
#   EchoTime        (0018,0081)  → te_ms
#   RepetitionTime  (0018,0080)  → tr_ms
#   FlipAngle       (0018,1314)  → flip_angle_deg
#   MagneticFieldStrength (0018,0087) → field_strength_T
#   Manufacturer    (0008,0070)
#   PixelSpacing    (0028,0030)  → pixel_spacing_mm (in-plane resolution)
#   SliceThickness  (0018,0050)  → slice_thickness_mm (through-plane)
# Missing tags come back as None.  TE is per file, so the echo list and
# spacing are derived from all files; the rescale tags are read separately.

header0    = first_header(DICOM_DIR)
acq_params = extract_acq_params(header0)          # same as series.metadata[0]
rescale_slope, rescale_intercept = read_rescale_tags(header0)
echo_spacing_ms = float(np.diff(echo_times_ms).mean()) if len(echo_times_ms) > 1 else 0.0

print(f"\n  Acquisition parameters:")
print(f"    Manufacturer:      {acq_params['manufacturer']}")
print(f"    Field strength:    {acq_params['field_strength_T']:.1f} T")
print(f"    TR:                {acq_params['tr_ms']:.1f} ms")
print(f"    Flip angle:        {acq_params['flip_angle_deg']:.1f} °")
print(f"    First TE:          {echo_times_ms[0]:.2f} ms")
print(f"    Last TE:           {echo_times_ms[-1]:.2f} ms")
print(f"    ΔTE (echo spacing):{echo_spacing_ms:.2f} ms")
print(f"    In-plane res.:     {acq_params['pixel_spacing_mm'][0]:.2f} × "
      f"{acq_params['pixel_spacing_mm'][1]:.2f} mm")
print(f"    Slice thickness:   {acq_params['slice_thickness_mm']:.2f} mm")
print(f"    Matrix:            {acq_params['matrix_size']}")
print(f"    RescaleSlope:      {rescale_slope}")
print(f"    RescaleIntercept:  {rescale_intercept}")

# Warn if field strength is unexpected
if acq_params["field_strength_T"] not in [1.5, 3.0, 7.0]:
    print(f"\n  Note: non-standard field strength {acq_params['field_strength_T']} T "
          f"— verify T2* reference values.")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Group slices by echo time → multi-echo volume dict
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. Group slices by echo time")
print("=" * 60)

# group_by_echo_time takes the per-slice metadata list and the matching list
# of 2-D slices and returns, sorted by TE:
#   { te_ms (float): 3-D float32 array (slices, rows, cols) }
# Slices keep the order they were given in (here: sorted by SliceLocation).

echo_volumes = group_by_echo_time(series.metadata, slices_of(series.pixel_array))

print(f"\n  Echo volumes grouped:")
for te_ms, vol in sorted(echo_volumes.items()):
    print(f"    TE = {te_ms:6.2f} ms  →  shape {vol.shape}  "
          f"dtype {vol.dtype}  "
          f"[min={vol.min()}  max={vol.max()}]")

# Basic sanity checks
n_echoes     = len(echo_volumes)
te_list      = sorted(echo_volumes.keys())
first_vol    = echo_volumes[te_list[0]]
vol_shape_3d = first_vol.shape

print(f"\n  Total echoes: {n_echoes}")
print(f"  Volume shape: {vol_shape_3d}  (slices, rows, cols)")
assert all(echo_volumes[te].shape == vol_shape_3d for te in te_list), \
    "Echo volumes have inconsistent shapes — check DICOM sorting."
print(f"  All echoes have consistent shape. OK.")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Apply RescaleSlope / RescaleIntercept
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. Apply DICOM rescaling (slope / intercept)")
print("=" * 60)

# apply_rescale converts raw stored integers to physical units:
#   output = slope × pixel_value + intercept     (always returns float32)
# For magnitude images this yields MR signal in arbitrary (but consistent) units.
# For phase images in Siemens format: slope=1/4096, intercept=0 → radians/1000.

rescaled_volumes = {}
for te_ms, raw_vol in sorted(echo_volumes.items()):
    rescaled_volumes[te_ms] = apply_rescale(
        pixel_array       = raw_vol,
        rescale_slope     = rescale_slope,
        rescale_intercept = rescale_intercept,
    )

# Verify rescaling changed the values
te0    = te_list[0]
raw0   = echo_volumes[te0].astype(np.float64)
resc0  = rescaled_volumes[te0]
print(f"\n  Raw pixel range (TE={te0:.2f} ms):      "
      f"[{raw0.min():.0f},  {raw0.max():.0f}]")
print(f"  Rescaled signal range (same echo): "
      f"[{resc0.min():.2f},  {resc0.max():.2f}]")
print(f"  Rescale applied: slope={rescale_slope}  "
      f"intercept={rescale_intercept}")

# Signal decay check — mean signal should decrease monotonically with TE
mean_signals = [rescaled_volumes[te].mean() for te in te_list]
is_monotone  = all(mean_signals[i] >= mean_signals[i+1]
                   for i in range(len(mean_signals)-1))
print(f"\n  Mean signal per echo:")
for te, s in zip(te_list, mean_signals):
    print(f"    TE={te:6.2f} ms  → mean signal = {s:.2f}")
print(f"\n  Monotone decay: {'YES — consistent with T2* decay' if is_monotone else 'NO — check echo ordering or sequence'}")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Write each echo as a separate NIfTI file
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. Write per-echo NIfTI files")
print("=" * 60)

# write_nifti_from_dicom transposes (slices, rows, cols) to NIfTI
# (cols, rows, slices) and writes a diagonal affine built from spacing_mm
# only — origin at 0 and no rotation.  ImageOrientationPatient /
# ImagePositionPatient are not used, so the result is not registered to
# scanner space; use dcm2niix when exact orientation matters.
# It can also apply slope/intercept itself (rescale_slope=,
# rescale_intercept=); the volumes here were already rescaled in step 4.

echo_nifti_paths = {}
for echo_idx, te_ms in enumerate(te_list, start=1):
    te_tag   = f"TE{te_ms:.2f}ms".replace(".", "p")
    out_name = f"{SUBJECT_ID}_mGRE_echo{echo_idx:02d}_{te_tag}.nii.gz"
    out_path = os.path.join(OUTDIR, out_name)

    write_nifti_from_dicom(
        pixel_array = rescaled_volumes[te_ms],
        spacing_mm  = series.spacing_mm,
        output_path = out_path,
    )
    echo_nifti_paths[te_ms] = out_path
    print(f"  Echo {echo_idx:02d}  TE={te_ms:.2f} ms  →  {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Stack all echoes into a 4-D NIfTI for T2* fitting
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. Stack echoes into 4-D NIfTI")
print("=" * 60)

# write_nifti_from_dicom takes a 4-D (n_echo, slices, rows, cols) array and
# writes it as NIfTI (cols, rows, slices, n_echo) — echo on the last axis.
# TE values should be stored in a companion JSON sidecar following BIDS
# convention: "EchoTime" key in the .json file.

stack_4d = np.stack(
    [rescaled_volumes[te] for te in te_list],
    axis=0,
).astype(np.float32)   # (n_echo, slices, rows, cols)

print(f"\n  4-D stack shape: {stack_4d.shape}  dtype: {stack_4d.dtype}")
print(f"  Written as (x, y, z, n_echo); echo axis = 3 in the NIfTI")
print(f"  Expected T2* fitting input for: t2star_mapping.py")

nifti_4d_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_mGRE_4D_allEchoes.nii.gz")
write_nifti_from_dicom(
    pixel_array = stack_4d,
    spacing_mm  = series.spacing_mm,
    output_path = nifti_4d_path,
)
print(f"\n  4-D NIfTI saved: {nifti_4d_path}")

# Write BIDS-style JSON sidecar with TE values
sidecar = {
    "Modality":        "MR",
    "MagneticFieldStrength": acq_params["field_strength_T"],
    "RepetitionTime":  acq_params["tr_ms"] / 1000.0,   # BIDS uses seconds
    "FlipAngle":       acq_params["flip_angle_deg"],
    "EchoTime":        [te / 1000.0 for te in te_list], # BIDS uses seconds
    "EchoNumber":      list(range(1, n_echoes + 1)),
    "Manufacturer":    acq_params["manufacturer"],
}
sidecar_path = nifti_4d_path.replace(".nii.gz", ".json")
with open(sidecar_path, "w") as fh:
    json.dump(sidecar, fh, indent=2)
print(f"  BIDS sidecar JSON saved: {sidecar_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  DicomSeries dataclass inspection and metadata export
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. DicomSeries dataclass inspection")
print("=" * 60)

# DicomSeries holds the stacked pixel data, spacing, per-slice metadata,
# series description and slice count.  Patient / study fields live in the
# metadata dicts; the SeriesInstanceUID is in the read_dicom_series result.

print(f"\n  DicomSeries attributes:")
print(f"    .series_description:  {series.series_description}")
print(f"    .n_slices:            {series.n_slices}")
print(f"    .pixel_array.shape:   {series.pixel_array.shape}")
print(f"    .spacing_mm:          {[f'{v:.3f}' for v in series.spacing_mm]}")
print(f"    .metadata:            {len(series.metadata)} dicts, keys "
      f"{list(series.metadata[0].keys())[:4]} …")
print(f"  From the read result / metadata:")
print(f"    series_uid:           {series_dict['series_uid']}")
print(f"    patient_id:           {acq_params['patient_id']}")
print(f"    study_date:           {acq_params['study_date']}")
print(f"    echo times (ms):      {[f'{t:.2f}' for t in te_list]}")

# Export minimal manifest JSON for the converted series
manifest_entry = {
    "subject_id":        SUBJECT_ID,
    "series_uid":        series_dict["series_uid"],
    "series_description":series.series_description,
    "study_date":        acq_params["study_date"],
    "field_strength_T":  acq_params["field_strength_T"],
    "tr_ms":             acq_params["tr_ms"],
    "flip_angle_deg":    acq_params["flip_angle_deg"],
    "echo_times_ms":     te_list,
    "n_echoes":          n_echoes,
    "volume_shape_slices_rows_cols": list(vol_shape_3d),
    "nifti_4d":          nifti_4d_path,
    "nifti_echoes":      {f"{te:.2f}ms": p for te, p in echo_nifti_paths.items()},
}

print(f"\n  Manifest entry keys: {list(manifest_entry.keys())}")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  Batch conversion: loop over multiple series directories
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. Batch DICOM-to-NIfTI conversion")
print("=" * 60)

# Converts each series directory in SERIES_DIRS, writing NIfTI files to OUTDIR
# named after the directory (which already carries the subject ID).
# Multi-echo series are stacked into 4-D; single-echo series produce one 3-D file.

manifest_all = []

for dicom_dir in SERIES_DIRS:
    series_name = os.path.basename(dicom_dir.rstrip("/"))
    print(f"\n  Processing: {dicom_dir}")

    # ── Load series ───────────────────────────────────────────────────────
    ser       = read_dicom_series(dicom_dir, sort_by="SliceLocation")
    params    = ser["metadata"][0]                 # extract_acq_params output
    slope, intercept = read_rescale_tags(first_header(dicom_dir))
    echo_vols = group_by_echo_time(ser["metadata"], slices_of(ser["pixel_array"]))
    te_keys   = sorted(echo_vols.keys())

    print(f"    Files:   {len(ser['metadata'])}   "
          f"Echoes: {len(te_keys)}   "
          f"Slices/echo: {echo_vols[te_keys[0]].shape[0]}   "
          f"B0: {params['field_strength_T']} T")

    # ── Rescale and write ─────────────────────────────────────────────────
    # (write_nifti_from_dicom applies slope / intercept itself)
    if len(te_keys) > 1:
        # Multi-echo → 4-D NIfTI
        stack = np.stack([echo_vols[te] for te in te_keys], axis=0)
        out_path = os.path.join(OUTDIR, f"{series_name}_4D.nii.gz")
        write_nifti_from_dicom(
            pixel_array       = stack,
            spacing_mm        = ser["spacing_mm"],
            output_path       = out_path,
            rescale_slope     = slope,
            rescale_intercept = intercept,
        )
        print(f"    → 4-D NIfTI: {out_path}  shape={stack.shape}")
    else:
        # Single echo → 3-D NIfTI
        out_path = os.path.join(OUTDIR, f"{series_name}.nii.gz")
        write_nifti_from_dicom(
            pixel_array       = echo_vols[te_keys[0]],
            spacing_mm        = ser["spacing_mm"],
            output_path       = out_path,
            rescale_slope     = slope,
            rescale_intercept = intercept,
        )
        print(f"    → 3-D NIfTI: {out_path}  shape={echo_vols[te_keys[0]].shape}")

    manifest_all.append({
        "series_dir":        dicom_dir,
        "series_name":       series_name,
        "n_files":           len(ser["metadata"]),
        "n_echoes":          len(te_keys),
        "echo_times_ms":     te_keys,
        "field_strength_T":  params["field_strength_T"],
        "tr_ms":             params["tr_ms"],
        "flip_angle_deg":    params["flip_angle_deg"],
        "output_nifti":      out_path,
    })

# Write consolidated manifest
manifest_path = os.path.join(OUTDIR, "series_manifest.json")
with open(manifest_path, "w") as fh:
    json.dump(manifest_all, fh, indent=2)
print(f"\n  Batch complete.  {len(manifest_all)} series converted.")
print(f"  Manifest saved: {manifest_path}")

print(f"\nAll outputs written to: {OUTDIR}")
