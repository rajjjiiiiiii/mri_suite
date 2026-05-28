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
    The NIfTI s-form affine is built from the DICOM ImageOrientationPatient,
    ImagePositionPatient, and PixelSpacing tags, ensuring millimetre-accurate
    spatial registration with other modalities.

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
    sub01_mGRE_echo01_TE2.38ms.nii.gz    — first echo volume
    sub01_mGRE_echo02_TE4.76ms.nii.gz
    sub01_mGRE_echo03_TE7.14ms.nii.gz
    sub01_mGRE_echo04_TE9.52ms.nii.gz
    sub01_mGRE_4D_allEchoes.nii.gz       — (x, y, z, n_echo) 4-D volume
    sub01_T1w.nii.gz
    sub01_FLAIR.nii.gz
    series_manifest.json                 — metadata for all converted series
"""

from __future__ import annotations

import os
import json
import numpy as np
import matplotlib.pyplot as plt

from mri_suite.io.dicom_bridge import (
    read_dicom_series,
    extract_acq_params,
    apply_rescale,
    group_by_echo_time,
    write_nifti_from_dicom,
    DicomSeries,
)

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


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Read a multi-echo DICOM series directory
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. Read DICOM series directory")
print("=" * 60)

# read_dicom_series loads all .dcm files in the directory, sorts them by
# (EchoTime, SliceLocation / ImagePositionPatient), and returns a DicomSeries
# dataclass containing the raw pixel array, affine, and metadata list.
#
# Vendor notes:
#   Siemens: stores mosaic slices in enhanced DICOM (one file per volume);
#            read_dicom_series detects and demosaics automatically.
#   GE:      classic per-slice DICOM files; separate series per echo.
#   Philips: per-slice, but all echoes in one series directory (most common).

series = read_dicom_series(DICOM_DIR, recursive=False)

print(f"\n  Series loaded from: {DICOM_DIR}")
print(f"  Number of DICOM files read: {series.n_files}")
print(f"  Pixel array shape:          {series.pixel_array.shape}"
      f"  (slices, rows, cols)  or  (echoes, slices, rows, cols)")
print(f"  Unique echo times found:    {len(series.echo_times_ms)}")
print(f"  Echo times (ms):            {[f'{te:.2f}' for te in series.echo_times_ms]}")
print(f"  Number of slices:           {series.n_slices}")
print(f"  Slice thickness (mm):       {series.slice_thickness_mm:.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Extract acquisition parameters
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. Extract acquisition parameters")
print("=" * 60)

# extract_acq_params reads DICOM tags from the representative file:
#   EchoTime        (0018,0081)  → TE in ms
#   RepetitionTime  (0018,0080)  → TR in ms
#   FlipAngle       (0018,1314)  → α in degrees
#   MagneticFieldStrength (0018,0087) → B0 in Tesla
#   Manufacturer    (0008,0070)
#   PixelSpacing    (0028,0030)  → in-plane resolution (mm)
#   SliceThickness  (0050,0018)  → through-plane resolution (mm)

acq_params = extract_acq_params(series)

print(f"\n  Acquisition parameters:")
print(f"    Manufacturer:      {acq_params['manufacturer']}")
print(f"    Field strength:    {acq_params['field_strength_T']:.1f} T")
print(f"    TR:                {acq_params['tr_ms']:.1f} ms")
print(f"    Flip angle:        {acq_params['flip_angle_deg']:.1f} °")
print(f"    First TE:          {acq_params['te_ms'][0]:.2f} ms")
print(f"    Last TE:           {acq_params['te_ms'][-1]:.2f} ms")
print(f"    ΔTE (echo spacing):{acq_params['echo_spacing_ms']:.2f} ms")
print(f"    In-plane res.:     {acq_params['pixel_spacing_mm'][0]:.2f} × "
      f"{acq_params['pixel_spacing_mm'][1]:.2f} mm")
print(f"    Slice thickness:   {acq_params['slice_thickness_mm']:.2f} mm")
print(f"    Matrix:            {acq_params['matrix_size']}")
print(f"    RescaleSlope:      {acq_params['rescale_slope']}")
print(f"    RescaleIntercept:  {acq_params['rescale_intercept']}")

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

# group_by_echo_time partitions the DicomSeries pixel array into a dict:
#   { te_ms (float): 3-D array (x, y, z) of dtype uint16 or int16 }
# Slices within each TE group are sorted by ImagePositionPatient z-coordinate.

echo_volumes = group_by_echo_time(series)   # dict: te_ms → (x, y, z) raw array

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
print(f"  Volume shape: {vol_shape_3d}  (x, y, z)")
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
#   output = slope × pixel_value + intercept
# For magnitude images this yields MR signal in arbitrary (but consistent) units.
# For phase images in Siemens format: slope=1/4096, intercept=0 → radians/1000.

rescaled_volumes = {}
for te_ms, raw_vol in sorted(echo_volumes.items()):
    rescaled_volumes[te_ms] = apply_rescale(
        pixel_array      = raw_vol,
        rescale_slope    = acq_params["rescale_slope"],
        rescale_intercept= acq_params["rescale_intercept"],
        output_dtype     = np.float32,
    )

# Verify rescaling changed the values
te0    = te_list[0]
raw0   = echo_volumes[te0].astype(np.float64)
resc0  = rescaled_volumes[te0]
print(f"\n  Raw pixel range (TE={te0:.2f} ms):      "
      f"[{raw0.min():.0f},  {raw0.max():.0f}]")
print(f"  Rescaled signal range (same echo): "
      f"[{resc0.min():.2f},  {resc0.max():.2f}]")
print(f"  Rescale applied: slope={acq_params['rescale_slope']}  "
      f"intercept={acq_params['rescale_intercept']}")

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

# write_nifti_from_dicom uses the DICOM affine (built from
# ImageOrientationPatient × ImagePositionPatient × PixelSpacing) to set
# the NIfTI s-form, ensuring correct spatial registration with other sequences.

echo_nifti_paths = {}
for echo_idx, te_ms in enumerate(te_list, start=1):
    te_tag   = f"TE{te_ms:.2f}ms".replace(".", "p")
    out_name = f"{SUBJECT_ID}_mGRE_echo{echo_idx:02d}_{te_tag}.nii.gz"
    out_path = os.path.join(OUTDIR, out_name)

    write_nifti_from_dicom(
        pixel_array = rescaled_volumes[te_ms],
        series      = series,
        out_path    = out_path,
        affine_type = "sform",     # use s-form (preferred for analysis)
    )
    echo_nifti_paths[te_ms] = out_path
    print(f"  Echo {echo_idx:02d}  TE={te_ms:.2f} ms  →  {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Stack all echoes into a 4-D NIfTI for T2* fitting
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. Stack echoes into 4-D NIfTI")
print("=" * 60)

# The 4-D array has shape (x, y, z, n_echo); the 4th dimension is echo index.
# TE values should be stored in the NIfTI header or a companion JSON sidecar
# following BIDS convention: "EchoTime" key in the .json file.

import ants

stack_4d = np.stack(
    [rescaled_volumes[te] for te in te_list],
    axis=-1,
).astype(np.float32)   # (x, y, z, n_echo)

print(f"\n  4-D stack shape: {stack_4d.shape}  dtype: {stack_4d.dtype}")
print(f"  Echo axis index: 3  (last axis = echo)")
print(f"  Expected T2* fitting input for: t2star_mapping.py")

# Write 4-D NIfTI using the single-echo image as geometry reference
ref_img_1echo = ants.image_read(echo_nifti_paths[te_list[0]])

# Build 4-D with ants (spacing includes echo dimension set to TE spacing)
spacing_4d = (*ref_img_1echo.spacing[:3], float(acq_params["echo_spacing_ms"]))
origin_4d  = (*ref_img_1echo.origin[:3],  0.0)

img_4d = ants.from_numpy(
    stack_4d,
    origin    = origin_4d,
    spacing   = spacing_4d,
    direction = np.pad(
        ref_img_1echo.direction[:3, :3],
        ((0, 1), (0, 1)),
        mode="constant",
    ) + np.diag([0, 0, 0, 1]).astype(float),
)

nifti_4d_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_mGRE_4D_allEchoes.nii.gz")
ants.image_write(img_4d, nifti_4d_path)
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

# DicomSeries provides structured access to DICOM metadata, pixel data,
# and derived geometric information.

print(f"\n  DicomSeries attributes:")
print(f"    .series_uid:          {series.series_uid}")
print(f"    .series_description:  {series.series_description}")
print(f"    .patient_id:          {series.patient_id}")
print(f"    .study_date:          {series.study_date}")
print(f"    .n_files:             {series.n_files}")
print(f"    .n_slices:            {series.n_slices}")
print(f"    .n_echoes:            {series.n_echoes}")
print(f"    .echo_times_ms:       {[f'{t:.2f}' for t in series.echo_times_ms]}")
print(f"    .pixel_array.shape:   {series.pixel_array.shape}")
print(f"    .affine:              shape {series.affine.shape}  (4×4 mm affine)")
print(f"    .voxel_size_mm:       {[f'{v:.3f}' for v in series.voxel_size_mm]}")

# Export minimal manifest JSON for the converted series
manifest_entry = {
    "subject_id":        SUBJECT_ID,
    "series_uid":        series.series_uid,
    "series_description":series.series_description,
    "study_date":        series.study_date,
    "field_strength_T":  acq_params["field_strength_T"],
    "tr_ms":             acq_params["tr_ms"],
    "flip_angle_deg":    acq_params["flip_angle_deg"],
    "echo_times_ms":     te_list,
    "n_echoes":          n_echoes,
    "volume_shape_xyz":  list(vol_shape_3d),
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

# Converts each series directory in SERIES_DIRS, writing NIfTI files to OUTDIR.
# Multi-echo series are stacked into 4-D; single-echo series produce one 3-D file.

manifest_all = []

for dicom_dir in SERIES_DIRS:
    series_name = os.path.basename(dicom_dir.rstrip("/"))
    print(f"\n  Processing: {dicom_dir}")

    # ── Load series ───────────────────────────────────────────────────────
    ser  = read_dicom_series(dicom_dir, recursive=False)
    params = extract_acq_params(ser)
    echo_vols = group_by_echo_time(ser)
    te_keys   = sorted(echo_vols.keys())

    print(f"    Files:   {ser.n_files}   "
          f"Echoes: {len(te_keys)}   "
          f"Slices: {ser.n_slices}   "
          f"B0: {params['field_strength_T']} T")

    # ── Rescale and write ─────────────────────────────────────────────────
    rescaled = {
        te: apply_rescale(
            vol,
            rescale_slope    = params["rescale_slope"],
            rescale_intercept= params["rescale_intercept"],
            output_dtype     = np.float32,
        )
        for te, vol in echo_vols.items()
    }

    if len(te_keys) > 1:
        # Multi-echo → 4-D NIfTI
        stack = np.stack([rescaled[te] for te in te_keys], axis=-1).astype(np.float32)
        out_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_{series_name}_4D.nii.gz")
        write_nifti_from_dicom(
            pixel_array = stack,
            series      = ser,
            out_path    = out_path,
            affine_type = "sform",
        )
        print(f"    → 4-D NIfTI: {out_path}  shape={stack.shape}")
    else:
        # Single echo → 3-D NIfTI
        out_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_{series_name}.nii.gz")
        write_nifti_from_dicom(
            pixel_array = rescaled[te_keys[0]],
            series      = ser,
            out_path    = out_path,
            affine_type = "sform",
        )
        print(f"    → 3-D NIfTI: {out_path}  shape={rescaled[te_keys[0]].shape}")

    manifest_all.append({
        "series_dir":        dicom_dir,
        "series_name":       series_name,
        "n_files":           ser.n_files,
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
