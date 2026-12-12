"""
Example 23 — Phantom QC Pipeline (phantom_qc.py)
=================================================
Complete ACR phantom quality control pipeline: SNR, geometric accuracy, image
uniformity, ghosting, NIST sphere T1/T2 reference measurements, and
longitudinal QC trend tracking.

Pipeline stages
---------------
  1.  Load ACR phantom slice + signal mask
  2.  SNR measurement (single-acquisition + NEMA two-image method)
  3.  Geometric accuracy (4 diameters through the phantom centroid)
  4.  Image uniformity (PIU — 5-ROI method)
  5.  Ghosting measurement (ACR percent-signal ghosting, 2.5 % threshold)
  6.  Full ACR composite report with overall pass/fail (PhantomQCResult)
  7.  NIST T1 sphere comparison (12 spheres, built-in 3T reference values)
  8.  QC trend plot (multi-session longitudinal QC tracking)

Physics background
------------------
  Signal-to-Noise Ratio (SNR, NEMA MS 1-2008):
  Both methods estimate mean_signal / σ, where σ is the Gaussian noise SD of
  each complex channel.
    Single image: noise from a signal-free background ROI.  Magnitude noise
    there is Rayleigh distributed with SD = 0.655 · σ, so
      SNR = 0.655 · mean_signal / SD_background
    Two images (difference method): two identical acquisitions subtracted
    inside the signal ROI; the difference has SD = √2 · σ (no Rayleigh
    factor — the signal region is high-SNR), so
      SNR = √2 · mean_signal / SD(image1 − image2)

  Percent Image Uniformity (PIU — ACR criterion):
      PIU = 100 · (1 − (S_max − S_min) / (S_max + S_min))
  Measured across five circular ROIs (centre + N/S/E/W).
  ACR pass criterion: PIU ≥ 87.5 % for 1.5T; ≥ 82 % for 3T.

  Ghosting (ACR percent-signal ghosting):
      Ghost % = 100 · |((top + bottom) − (left + right)) / (2 · S)|
  with top/bottom/left/right the means of four elongated background ROIs
  just outside the phantom and S the mean phantom signal.  Ghosts along the
  phase-encode axis (either image axis) lift one pair above the other; the
  noise floor, present in all four, cancels.
  ACR pass criterion: ghosting < 2.5 %.

  Geometric accuracy:
      Diameter error = |measured_diameter − nominal_diameter|
  Diameters are measured along four lines through the phantom centroid
  (horizontal, vertical, both diagonals) at half the mean phantom signal.
  ACR pass criterion: every diameter within ±2 mm of 190 mm (the library
  default tolerance_mm is a stricter 1 mm, so pass tolerance_mm=2.0).

  NIST T1 references (3T, CaliberMRI System Phantom, built into mri_suite as
  NIST_T1_REFERENCE_3T_MS):
      Sphere:   1    2     3     4    5    6    7    8    9   10   11   12
      T1 (ms): 1989 1454  984   706  496  351  247  175  124  88   63   45

Analysis notes
--------------
  - Perform ACR phantom QC weekly for clinical scanners; daily for research
    protocols where quantitative measurements are primary endpoints.
  - SNR should be measured in a uniform slice (ACR slice 7 for brain protocols);
    always quote the measurement method (single-image ROI or NEMA two-image):
    both estimate mean/σ, but the single-image value is biased by anything
    in the background ROI (ghosts, filtering, parallel-imaging noise
    amplification that varies across the FOV).
  - NIST sphere T1/T2 measurements are temperature-sensitive (≈ 2–3 %/°C);
    always record phantom temperature and apply the manufacturer calibration
    curves before comparing to nominal reference values.
  - Geometric accuracy failures (> 2 mm) most commonly arise from gradient
    scaling drift; report to the service engineer immediately — gradient errors
    affect all quantitative maps relying on b-value or TE accuracy.
  - Longitudinal QC trend tracking is more sensitive than single-
    timepoint pass/fail; a consistent 5 % SNR drift over 3 months warrants
    shimming or coil element inspection even if still within spec.
  - PIU < 87.5 % (1.5T) or < 82 % (3T) often indicates coil coupling problems
    or receiver gain instability; check before attributing to B1 variation.

Data requirements
-----------------
  - ACR_SLICE  : "data/phantom_acr_slice5.nii.gz"          — 2D/3D NIfTI
                 (needs background on all four sides for the ghosting ROIs)
  - ACR_REP    : "data/phantom_acr_slice5_rep2.nii.gz"     — repeat acquisition
  - SIG_MASK   : "data/phantom_acr_signal_mask.nii.gz"     — phantom ROI
  - NIST_T1    : "data/phantom_nist_t1_map.nii.gz"         — T1 map over phantom
  - NIST_MASKS : ["data/phantom_sphere_{i:02d}_mask.nii.gz" for i in 1..12]
  - OUTDIR     : "./phantom_qc/"

Expected outputs
----------------
  - phantom_qc/acr_report.txt             — ACR pass/fail text report
  - phantom_qc/acr_qc_report.txt          — acr_phantom_report's own log
  - phantom_qc/nist_sphere_report.txt     — NIST T1 comparison table
  - phantom_qc/qc_trend.png              — longitudinal SNR/PIU/geom/ghost trends
  - phantom_qc/<SCANNER>_qc_summary.csv  — QuantSummary CSV (all sessions)
"""

from __future__ import annotations

import logging
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless — no display required
import matplotlib.pyplot as plt

from mri_suite.qc.phantom_qc import (
    # Individual measurements
    measure_snr,
    measure_geometric_accuracy,
    measure_image_uniformity,
    measure_ghosting,
    # NIST sphere comparison
    compare_nist_spheres,
    # Composite ACR report
    acr_phantom_report,
    # Data structure
    PhantomQCResult,
    # Reference table
    NIST_T1_REFERENCE_3T_MS,
)
from mri_suite.clinical.study_summary import QuantSummary

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths — replace with real files
# ─────────────────────────────────────────────────────────────────────────────

# ACR large phantom, slice 5 (central slice for most ACR QC measurements)
ACR_SLICE = "data/phantom_acr_slice5.nii.gz"

# Repeat acquisition for NEMA two-image SNR
ACR_REP   = "data/phantom_acr_slice5_rep2.nii.gz"

# Phantom signal region mask (interior of the phantom excluding walls)
SIG_MASK  = "data/phantom_acr_signal_mask.nii.gz"

# T1 map acquired over the NIST/CaliberMRI phantom (e.g. MOLLI or IR-SE)
NIST_T1   = "data/phantom_nist_t1_map.nii.gz"

# Per-sphere binary masks for the 12 NIST T1 spheres
NIST_MASKS = [f"data/phantom_sphere_{i:02d}_mask.nii.gz" for i in range(1, 13)]

OUTDIR    = "./phantom_qc/"
SCANNER   = "Skyra_3T_A123"   # scanner identifier for longitudinal tracking
SESSION   = "2026-05-21"       # acquisition date

# ACR phantom nominal dimensions
ACR_DIAMETER_MM  = 190.0  # mm — nominal phantom diameter
ACR_FIELD_STRENGTH = 3.0  # T

# NIST CaliberMRI T1 reference values at 3T (ms) — the library's table, so the
# printed reference matches what compare_nist_spheres compares against
NIST_T1_REF_MS = np.array([NIST_T1_REFERENCE_3T_MS[i] for i in range(1, 13)],
                          dtype=np.float32)

os.makedirs(OUTDIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load ACR phantom slice and signal mask
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. Load ACR phantom slice and signal mask")
print("=" * 60)

import ants

# Load ACR slice — may be 2D (x, y) or 3D (x, y, 1); squeeze to 2D
acr_img    = ants.image_read(ACR_SLICE)
acr_arr    = acr_img.numpy().squeeze()              # float32, (x, y)
acr_rep    = ants.image_read(ACR_REP).numpy().squeeze()  # second acquisition

sig_mask   = ants.image_read(SIG_MASK).numpy().squeeze().astype(bool)

vox_mm     = float(acr_img.spacing[0])   # mm/pixel (isotropic in-plane assumed)

print(f"\n  ACR slice shape:     {acr_arr.shape}")
print(f"  Voxel spacing:       {vox_mm} mm")
print(f"  Signal mask voxels:  {sig_mask.sum()}")
print(f"  Signal range:        {acr_arr[sig_mask].min():.0f} – "
      f"{acr_arr[sig_mask].max():.0f}  a.u.")
print(f"  Mean signal (ROI):   {acr_arr[sig_mask].mean():.1f}  a.u.")

# Background noise ROI: 15×15 pixel corner, top-left of the image.  This is
# the raw SD of the (Rayleigh) magnitude background, not σ.
noise_roi  = acr_arr[:15, :15]
noise_std  = noise_roi.std()
print(f"  Background SD (corner): {noise_std:.2f}  a.u.")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  SNR measurement — single-acquisition + NEMA two-image methods
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. SNR measurement")
print("=" * 60)

# Single-acquisition SNR: SNR = 0.655 · mean_signal / SD_background
# Two-image SNR:          SNR = √2 · mean_signal / SD(img1 − img2)
# Both estimate mean_signal / σ; std_noise in the result is that σ.  The
# difference method needs no background ROI, so it is immune to ghosts or
# filtering in the background.  measure_snr does one method per call.
#
# ACR pass criterion for SNR depends on the scanner and coil type;
# a typical acceptance range for a 3T body coil is SNR ≥ 70.

snr_single_out = measure_snr(
    acr_arr,
    sig_mask,
    noise_roi_coords = (0, 0, 15, 15),   # (r0, c0, r1, c1) — same corner as above
    method           = "single",
)
snr_nema_out = measure_snr(
    acr_arr,
    sig_mask,
    method = "nema",
    image2 = acr_rep,                    # repeat acquisition
)

snr_single = snr_single_out["snr"]          # single-acquisition SNR
snr_nema   = snr_nema_out["snr"]            # two-image SNR
snr_mean   = snr_single_out["mean_signal"]  # mean signal in ROI

print(f"\n  SNR (single-acq):    {snr_single:.1f}")
print(f"  SNR (NEMA 2-image):  {snr_nema:.1f}")
print(f"  Signal mean:         {snr_mean:.1f}  a.u.")
print(f"  σ (single):  {snr_single_out['std_noise']:.2f} a.u.  "
      f"(background SD {snr_single_out['std_background']:.2f} / 0.655)")
print(f"  σ (2-image): {snr_nema_out['std_noise']:.2f} a.u.  "
      f"(difference SD {snr_nema_out['std_difference']:.2f} / √2)")
print(f"  The two σ estimates should agree within a few %; a much larger")
print(f"  background σ points to ghosting or structured noise in the corner.")

snr_pass_threshold = 70.0
snr_status = "PASS" if snr_nema >= snr_pass_threshold else "FAIL"
print(f"\n  ACR SNR criterion (≥ {snr_pass_threshold:.0f}):  {snr_status}  "
      f"(NEMA SNR = {snr_nema:.1f})")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Geometric accuracy — diameters through the centroid
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. Geometric accuracy — diameter measurement")
print("=" * 60)

# measure_geometric_accuracy segments the phantom at half its mean signal
# (the ACR display level), finds the centroid and measures the diameter along
# four lines through it — horizontal, vertical and both diagonals, as in the
# ACR slice-5 test — with sub-voxel threshold crossings.  It derives its own
# phantom mask from the image.
#
# ACR pass criterion: every diameter within ±2 mm of 190 mm nominal.  The
# function's default tolerance_mm is 1.0, so pass the ACR value explicitly.

geom_out = measure_geometric_accuracy(
    acr_arr,
    expected_diameter_mm = ACR_DIAMETER_MM,
    voxel_size_mm        = vox_mm,
    tolerance_mm         = 2.0,          # ACR guidance
)

measured_diam = geom_out["measured_diameter_mm"]   # mean of the 4 diameters
max_error     = geom_out["max_abs_error_mm"]       # worst direction
geom_pass     = geom_out["passed"]

print(f"\n  Nominal diameter:  {ACR_DIAMETER_MM:.0f} mm")
print(f"  Phantom centroid:  row {geom_out['centroid_rc'][0]:.1f}, "
      f"col {geom_out['centroid_rc'][1]:.1f}")
for direction, d_mm in geom_out["diameters_mm"].items():
    print(f"    {direction:<13} {d_mm:6.1f} mm  ({d_mm - ACR_DIAMETER_MM:+.1f})")
print(f"  Mean diameter:     {measured_diam:.1f} mm  "
      f"(ratio {geom_out['geometric_accuracy_ratio']:.4f})")

print(f"\n  Max diameter error: {max_error:.1f} mm")
print(f"  ACR criterion (±2 mm): {'PASS' if geom_pass else 'FAIL'}")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Image uniformity — PIU (5-ROI method)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. Image uniformity — PIU (5-ROI method)")
print("=" * 60)

# PIU = 100 · (1 − (S_max − S_min) / (S_max + S_min))
# Five circular ROIs: centre + N + S + E + W (the off-centre ROIs sit at half
# the phantom radius from the image centre).  S_max and S_min are the
# highest and lowest mean ROI signals among the five.
#
# 1.5T pass criterion: PIU ≥ 87.5 %
# 3T pass criterion:   PIU ≥ 82.0 %  (more lenient due to B₁⁺ inhomogeneity)

piu_out = measure_image_uniformity(
    acr_arr,
    roi_radius_mm = np.sqrt(100.0 / np.pi),   # 1-cm² ROIs (radius ≈ 5.6 mm)
    voxel_size_mm = vox_mm,
)

piu      = piu_out["piu_percent"]
roi_max  = piu_out["max_roi_mean"]
roi_min  = piu_out["min_roi_mean"]

piu_thresh = 82.0 if ACR_FIELD_STRENGTH >= 2.5 else 87.5
piu_status = "PASS" if piu >= piu_thresh else "FAIL"

print(f"\n  PIU: {piu:.1f} %")
print(f"  S_max: {roi_max:.1f}   S_min: {roi_min:.1f}")
print(f"  ACR criterion (≥ {piu_thresh:.1f} % at {ACR_FIELD_STRENGTH:.1f}T):  "
      f"{piu_status}")

# Inhomogeneity fraction: voxels deviating > 10 % from median
median_sig = np.median(acr_arr[sig_mask])
inhom_frac = (np.abs(acr_arr[sig_mask] - median_sig) / median_sig > 0.10).mean()
print(f"\n  Voxels > 10% from median signal: {100*inhom_frac:.1f}%  "
      f"(B₁⁺ field inhomogeneity indicator)")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Ghosting measurement (phase-encode direction)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. Ghosting — ACR percent-signal ghosting")
print("=" * 60)

# Ghost % = 100 · |((top + bottom) − (left + right)) / (2 · S)|
# Four elongated ROIs (≈ 4:1, length 0.375 × and thickness 0.094 × the
# phantom extent, ≈ 71 × 18 mm on the ACR phantom) are placed automatically,
# centred in the gap between the phantom and each image edge.  The
# phase-encode direction can be either image axis.  measure_ghosting raises
# ValueError if an ROI does not fit (phantom fills the FOV); pass
# ghost_roi_offset_vox only to override the automatic placement.
#
# ACR pass criterion: ghosting < 2.5 %.
# Common causes of ghosting: respiratory motion, eddy currents, EPI N/2 ghost,
# gradient non-linearity.

ghost_out = measure_ghosting(acr_arr, sig_mask)

ghost_pct  = ghost_out["ghost_percent"]          # already in %
ghost_pass = ghost_out["passed"]

print(f"\n  ROI means (a.u.): top {ghost_out['top_mean']:.2f}  "
      f"bottom {ghost_out['bottom_mean']:.2f}  "
      f"left {ghost_out['left_mean']:.2f}  right {ghost_out['right_mean']:.2f}")
print(f"  Phantom mean S:   {ghost_out['mean_signal']:.1f}")
for name, (r0, r1, c0, c1) in ghost_out["rois"].items():
    print(f"    {name:<6} ROI rows {r0}:{r1}  cols {c0}:{c1}")
print(f"  Ghosting: {ghost_pct:.2f}%")
print(f"  ACR criterion (< 2.5%): {'PASS' if ghost_pass else 'FAIL'}")

if ghost_pct > 5.0:
    print(f"\n  WARNING: ghosting {ghost_pct:.1f}% >> 2.5%. "
          f"Possible EPI N/2 ghost or motion artefact.")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Full ACR composite report with overall pass/fail
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. ACR composite report")
print("=" * 60)

# acr_phantom_report runs the ACR measurements on one slice with default
# settings (its own 50 %-threshold signal mask, single-image SNR from the
# bottom-left 20 × 20 corner, default ROI sizes, automatic ghost ROIs) and
# returns a nested dict.  The overall decision requires geometric accuracy
# (library default ±1 mm — stricter than the ACR ±2 mm used in step 3),
# PIU (> 82 %) and ghosting (< 2.5 %) to pass; SNR is reported, not judged.
# Slice thickness needs the two ramps of ACR slice 1, so on this slice it is
# reported as nan with a note (measure_slice_thickness(slice1,
# ramp_rois=(top_ramp_box, bottom_ramp_box)) measures it).
# With outdir it also writes a text log, acr_qc_report.txt (report["log_path"]).
# PhantomQCResult.from_report flattens it into a small dataclass.

acr_report = acr_phantom_report(acr_arr, voxel_size_mm=vox_mm, outdir=OUTDIR)
acr_result = PhantomQCResult.from_report(acr_report)
thick      = acr_report["slice_thickness"]

print(f"\n  {acr_result!r}")
print(f"\n  ACR QC Summary (library defaults):")
print(f"    SNR (single):   {acr_result.snr:.1f}")
print(f"    Geom ratio:     {acr_result.geometric_accuracy_ratio:.4f}   "
      f"[{'PASS' if acr_report['geometric_accuracy']['passed'] else 'FAIL'}]")
print(f"    PIU:            {acr_result.piu_percent:.1f} %   "
      f"[{'PASS' if acr_report['image_uniformity']['passed'] else 'FAIL'}]")
print(f"    Ghosting:       {acr_result.ghost_percent:.2f} %   "
      f"[{'PASS' if acr_report['ghosting']['passed'] else 'FAIL'}]")
print(f"    Slice thickness: {thick['measured_thickness_mm']:.2f} mm   "
      f"({thick.get('note', 'measured')})")
print(f"\n  OVERALL: {'PASS' if acr_result.overall_passed else 'FAIL'}")
print(f"  Library log: {acr_report['log_path']}")

# Combined report: this script's settings (ACR ±2 mm, two-image SNR) next to
# the library defaults
acr_report_lines = [
    f"ACR Phantom QC — {SCANNER}  {SESSION}",
    "=" * 60,
    "Section-by-section measurements (this script):",
    f"  SNR single-image:   {snr_single:.1f}",
    f"  SNR two-image:      {snr_nema:.1f}   [{snr_status}, ≥ {snr_pass_threshold:.0f}]",
    f"  Diameter (mean):    {measured_diam:.1f} mm   max error {max_error:.1f} mm   "
    f"[{'PASS' if geom_pass else 'FAIL'}, ±2 mm]",
    f"  PIU:                {piu:.1f} %   [{piu_status}, ≥ {piu_thresh:.1f} %]",
    f"  Ghosting:           {ghost_pct:.2f} %   "
    f"[{'PASS' if ghost_pass else 'FAIL'}, < 2.5 %]",
    "",
    "acr_phantom_report (library defaults):",
    f"  SNR:                {acr_result.snr:.1f}",
    f"  Geometric ratio:    {acr_result.geometric_accuracy_ratio:.4f}",
    f"  PIU:                {acr_result.piu_percent:.1f} %",
    f"  Ghosting:           {acr_result.ghost_percent:.2f} %",
    f"  Slice thickness:    {thick['measured_thickness_mm']:.2f} mm "
    f"({thick.get('note', 'measured')})",
    f"  Overall:            {'PASS' if acr_result.overall_passed else 'FAIL'}",
    "",
]
acr_report_path = os.path.join(OUTDIR, "acr_report.txt")
with open(acr_report_path, "w") as fh:
    fh.write("\n".join(acr_report_lines))
print(f"\n  ACR report saved: {acr_report_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  NIST T1 sphere comparison (12 spheres, CaliberMRI values)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. NIST T1 sphere comparison — CaliberMRI System Phantom")
print("=" * 60)

# The NIST/CaliberMRI phantom contains 14-sphere T1 and T2 arrays; the first
# 12 T1 spheres (2 s down to ~45 ms) are measured here.
# compare_nist_spheres takes the T1 map plus a {sphere_id: mask} dict,
# averages the finite voxels of each sphere (returned as
# measured_per_sphere), and computes the % error against its built-in 3T
# reference table.  (A {sphere_id: measured_T1_ms} dict also works.)  Its own
# pass flag is mean |error| < 5 %; the per-sphere ±10 % band below is this
# script's.

nist_t1_img = ants.image_read(NIST_T1)
nist_t1_arr = nist_t1_img.numpy()   # T1 map over the NIST phantom (ms)

sphere_masks = {
    i: ants.image_read(path).numpy().astype(bool)
    for i, path in enumerate(NIST_MASKS, start=1)
}
nist_out = compare_nist_spheres(nist_t1_arr, sphere_masks=sphere_masks,
                                field_T=ACR_FIELD_STRENGTH, modality="T1")

ACCEPT_PCT    = 10.0                                            # ±10 % per sphere
measured_t1   = np.array([nist_out["measured_per_sphere"][i] for i in range(1, 13)])
pct_error     = np.array([nist_out["pct_error_per_sphere"][i] for i in range(1, 13)])
sphere_pass   = np.abs(pct_error) <= ACCEPT_PCT

print(f"\n  {'Sph':>4}  {'Ref T1 (ms)':>12}  {'Meas T1 (ms)':>13}  "
      f"{'Error (%)':>10}  Status")
print("  " + "─" * 58)

n_pass_nist = 0
for i in range(12):
    status = "PASS" if sphere_pass[i] else "FAIL"
    if sphere_pass[i]:
        n_pass_nist += 1
    print(f"  {i+1:>4}  {NIST_T1_REF_MS[i]:>10.0f}ms  "
          f"{measured_t1[i]:>11.0f}ms  "
          f"{pct_error[i]:>+9.1f}%   {status}")

print(f"\n  Spheres passing ±10%: {n_pass_nist} / 12")
print(f"  Mean |error|:  {nist_out['mean_abs_error']:.1f}%   "
      f"(library criterion < 5 %: {'PASS' if nist_out['passed'] else 'FAIL'})")
print(f"  Max  |error|:  {np.abs(pct_error).max():.1f}%  "
      f"(sphere {np.argmax(np.abs(pct_error))+1})")

# Write NIST report
nist_report_lines = [
    f"NIST Sphere T1 Comparison — {SCANNER}  {SESSION}",
    "=" * 60,
    f"Reference: mri_suite NIST_T1_REFERENCE_3T_MS (CaliberMRI System Phantom, 3T)",
    f"Acceptance: ±10 % per sphere",
    "",
    f"  {'Sph':>4}  {'Ref (ms)':>10}  {'Meas (ms)':>11}  {'Error (%)':>10}  Status",
    "  " + "─" * 55,
]
for i in range(12):
    nist_report_lines.append(
        f"  {i+1:>4}  {NIST_T1_REF_MS[i]:>9.0f}ms  "
        f"{measured_t1[i]:>9.0f}ms  "
        f"{pct_error[i]:>+9.1f}%   "
        f"{'PASS' if sphere_pass[i] else 'FAIL'}"
    )
nist_report_lines += [
    "",
    f"Spheres passing: {n_pass_nist}/12   "
    f"Mean |error|: {nist_out['mean_abs_error']:.1f}%",
]
nist_report_path = os.path.join(OUTDIR, "nist_sphere_report.txt")
with open(nist_report_path, "w") as fh:
    fh.write("\n".join(nist_report_lines))
print(f"\n  NIST report saved: {nist_report_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  QC trend plot + QuantSummary — multi-session longitudinal tracking
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. Longitudinal QC trend + QuantSummary")
print("=" * 60)

# Simulate a longitudinal QC database (6 months of weekly scans).
# In practice this is loaded from a lab PACS database or CSV log.

rng = np.random.default_rng(seed=42)
n_sessions = 26   # ~6 months of weekly acquisitions
sim_dates  = [f"{2025 if m >= 11 else 2026}-{m:02d}-{d:02d}" for m, d in
              [(11, 1), (11, 8), (11, 15), (11, 22), (11, 29),
               (12, 6), (12, 13), (12, 20), (12, 27),
               (1, 3), (1, 10), (1, 17), (1, 24), (1, 31),
               (2, 7), (2, 14), (2, 21), (2, 28),
               (3, 7), (3, 14), (3, 21), (3, 28),
               (4, 4), (4, 11), (4, 18), (5, 21)]][:n_sessions]

# Simulate realistic scanner drift: gradual SNR decline + occasional spikes
trend_snr  = 95.0 + rng.normal(0, 2.0, n_sessions) + np.linspace(0, -5, n_sessions)
trend_piu  = 88.0 + rng.normal(0, 0.8, n_sessions)
trend_geom = 0.3  + rng.normal(0, 0.15, n_sessions)
trend_ghost = 0.8 + rng.normal(0, 0.1, n_sessions)

# Inject a simulated RF coil fault at session 18
trend_snr[18]  -= 12.0
trend_piu[18]  -= 6.0

# Current session measured values
trend_snr[-1]  = snr_nema
trend_piu[-1]  = piu
trend_geom[-1] = max_error
trend_ghost[-1] = ghost_pct

# ── Trend plots ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)

# Control limits: mean ± 2 SD computed from all-but-last session
def plot_trend(ax, dates, values, label, threshold, thresh_dir="above",
               color="steelblue", ylabel=""):
    x = np.arange(len(dates))
    baseline = values[:-1]
    mu, sd = baseline.mean(), baseline.std()
    ax.plot(x, values, "o-", color=color, lw=1.2, ms=5, label=label)
    ax.axhline(mu,         color="grey",   ls="-",  lw=0.7, label=f"Mean {mu:.1f}")
    ax.axhline(mu + 2*sd,  color="orange", ls="--", lw=0.7, label=f"+2SD {mu+2*sd:.1f}")
    ax.axhline(mu - 2*sd,  color="orange", ls="--", lw=0.7, label=f"−2SD {mu-2*sd:.1f}")
    if threshold is not None:
        ax.axhline(threshold, color="red", ls=":",  lw=1.0,
                   label=f"ACR limit {threshold}")
    ax.scatter([x[-1]], [values[-1]], color="red", s=60, zorder=5,
               label="Today")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7, ncol=2)
    ax.set_xticks(x[::4])
    ax.set_xticklabels([dates[i] for i in x[::4]], rotation=35, ha="right",
                       fontsize=7)

plot_trend(axes[0, 0], sim_dates, trend_snr, "SNR",
           threshold=70.0, thresh_dir="below",
           color="steelblue", ylabel="NEMA SNR")
axes[0, 0].set_title("SNR (NEMA two-image method)")

plot_trend(axes[0, 1], sim_dates, trend_piu, "PIU",
           threshold=82.0, thresh_dir="below",
           color="seagreen", ylabel="PIU (%)")
axes[0, 1].set_title(f"Percent Image Uniformity (≥82% at {ACR_FIELD_STRENGTH}T)")

plot_trend(axes[1, 0], sim_dates, trend_geom, "Geom error",
           threshold=2.0, thresh_dir="above",
           color="coral", ylabel="Max diameter error (mm)")
axes[1, 0].set_title("Geometric accuracy (|Δdiameter| mm)")

plot_trend(axes[1, 1], sim_dates, trend_ghost, "Ghost ratio",
           threshold=2.5, thresh_dir="above",
           color="mediumpurple", ylabel="Ghost ratio (%)")
axes[1, 1].set_title("Ghosting ratio (%)")

fig.suptitle(f"{SCANNER} — ACR Phantom QC Trends  (session: {SESSION})",
             fontsize=12)
fig.tight_layout()
trend_path = os.path.join(OUTDIR, "qc_trend.png")
fig.savefig(trend_path, dpi=150)
plt.close(fig)
print(f"\n  QC trend plot saved: {trend_path}")

# ── QuantSummary — accumulate all sessions ──────────────────────────────────
qs = QuantSummary()

# Today's session: add_phantom_qc takes the measurement dicts as returned.
# Merging them gives one row with snr (two-image), piu_percent,
# geometric_max_error_mm (from max_abs_error_mm), measured_diameter_mm,
# geometric_accuracy_ratio, ghost_percent and nist_mean_abs_error (from
# mean_abs_error).  (The nested acr_phantom_report dict can be passed as is
# too — qs.add_phantom_qc(acr_report) — but it carries the library-default
# single-image SNR and ±1 mm geometry decision.)
today_pass = (snr_nema >= snr_pass_threshold and piu >= piu_thresh
              and geom_pass and ghost_pass)

for sess_i, sess_date in enumerate(sim_dates[:-1]):
    # Earlier sessions come from the QC log as plain scalars — one row each
    qs.add_phantom_qc(
        {
            "snr":                 float(trend_snr[sess_i]),
            "piu_percent":         float(trend_piu[sess_i]),
            "ghost_percent":       float(trend_ghost[sess_i]),
            "geometric_max_error_mm": float(trend_geom[sess_i]),
            "nist_mean_abs_error": float(nist_out["mean_abs_error"]),
        },
        subject_id = SCANNER,
        session_id = sess_date,
        roi_label  = "phantom_acr",
        extra_cols = {
            "snr_method":   "two-image",
            "overall_pass": bool(trend_snr[sess_i] >= snr_pass_threshold and
                                 trend_piu[sess_i] >= piu_thresh and
                                 trend_geom[sess_i] <= 2.0 and
                                 trend_ghost[sess_i] < 2.5),
        },
    )

qs.add_phantom_qc(
    {**snr_nema_out, **piu_out, **geom_out, **ghost_out, **nist_out},
    subject_id = SCANNER,
    session_id = SESSION,
    roi_label  = "phantom_acr",
    extra_cols = {"snr_method":   "two-image",
                  "overall_pass": today_pass},
)

print(repr(qs))
qs_csv = qs.write(os.path.join(OUTDIR, f"{SCANNER}_qc_summary.csv"))
print(f"\n  QuantSummary CSV: {qs_csv}")
print(f"  Total sessions tracked: {len(sim_dates)}")

# Control chart alert: flag if current session > mean ± 3 SD
for metric, values, label in [
    ("SNR",      trend_snr,   "snr_nema"),
    ("PIU",      trend_piu,   "piu_percent"),
]:
    mu_ctrl = values[:-1].mean()
    sd_ctrl = values[:-1].std()
    if abs(values[-1] - mu_ctrl) > 3 * sd_ctrl:
        print(f"\n  CONTROL CHART ALERT: {metric} = {values[-1]:.1f} "
              f"is > 3SD from baseline ({mu_ctrl:.1f} ± {sd_ctrl:.1f}).  "
              f"Investigate scanner immediately.")
    else:
        print(f"  {metric} within control limits: "
              f"{values[-1]:.1f}  (baseline {mu_ctrl:.1f} ± {sd_ctrl:.1f})")

print(f"\nAll outputs in: {OUTDIR}")
