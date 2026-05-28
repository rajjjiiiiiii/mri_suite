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
  3.  Geometric accuracy (FWHM-based diameter measurement)
  4.  Image uniformity (PIU — 5-ROI method)
  5.  Ghosting measurement (phase-encode direction, 2.5 % threshold)
  6.  Full ACR composite report with overall pass/fail
  7.  NIST T1/T2 sphere comparison (12 spheres, CaliberMRI reference values)
  8.  QC trend plot (multi-session longitudinal QC tracking)

Physics background
------------------
  Signal-to-Noise Ratio (SNR):
      SNR = mean_signal_ROI / std_noise_ROI
  The background noise is measured in a corner ROI far from the phantom.
  NEMA MS 1-2008 two-image method:
      SNR_NEMA = √2 · mean_signal / std(image1 − image2)
  The √2 factor accounts for the subtraction noise amplification.

  Percent Image Uniformity (PIU — ACR criterion):
      PIU = 100 · (1 − (S_max − S_min) / (S_max + S_min))
  Measured across five 1-cm² ROIs (centre + four quadrants).
  ACR pass criterion: PIU ≥ 87.5 % for 1.5T; ≥ 82 % for 3T.

  Ghosting ratio:
      Ghost ratio = (S_ghost − S_noise) / (2 · S_signal)
  where S_ghost is measured in phase-encode ghost ROIs superior/inferior
  to the phantom.  ACR pass criterion: ghost ratio < 2.5 %.

  Geometric accuracy:
      Diameter error = |measured_diameter − nominal_diameter|
  Measured via FWHM of profiles across the phantom edge.
  ACR pass criterion: diameter within ±2 mm of 190 mm for ACR phantom.

  NIST T1 references (3T, 20 °C, CaliberMRI System Phantom):
      Sphere:   1    2     3     4    5    6    7    8    9   10   11   12
      T1 (ms): 2035 1447  984   706  496  351  247  175  126  89   62   44

  CEM43 (Cumulative Equivalent Minutes at 43 °C) lethal threshold = 240 min.
  At 3T SAR limits constrain heating to CEM43 << 1 at standard protocols.

Analysis notes
--------------
  - Perform ACR phantom QC weekly for clinical scanners; daily for research
    protocols where quantitative measurements are primary endpoints.
  - SNR should be measured in a uniform slice (ACR slice 7 for brain protocols);
    always quote the measurement method (single-image ROI or NEMA two-image)
    since the two methods give different values by a factor of ~√2.
  - NIST sphere T1/T2 measurements are temperature-sensitive (≈ 2–3 %/°C);
    always record phantom temperature and apply the manufacturer calibration
    curves before comparing to nominal reference values.
  - Geometric accuracy failures (> 2 mm) most commonly arise from gradient
    scaling drift; report to the service engineer immediately — gradient errors
    affect all quantitative maps relying on b-value or TE accuracy.
  - Longitudinal QC trend tracking (QCTrend) is more sensitive than single-
    timepoint pass/fail; a consistent 5 % SNR drift over 3 months warrants
    shimming or coil element inspection even if still within spec.
  - PIU < 87.5 % (1.5T) or < 82 % (3T) often indicates coil coupling problems
    or receiver gain instability; check before attributing to B1 variation.

Data requirements
-----------------
  - ACR_SLICE  : "data/phantom_acr_slice5.nii.gz"          — 2D/3D NIfTI
  - ACR_REP    : "data/phantom_acr_slice5_rep2.nii.gz"     — repeat acquisition
  - SIG_MASK   : "data/phantom_acr_signal_mask.nii.gz"     — phantom ROI
  - NIST_T1    : "data/phantom_nist_t1_map.nii.gz"         — T1 map over phantom
  - NIST_MASKS : ["data/phantom_sphere_{i:02d}_mask.nii.gz" for i in 1..12]
  - OUTDIR     : "./phantom_qc/"

Expected outputs
----------------
  - phantom_qc/acr_report.txt             — ACR pass/fail text report
  - phantom_qc/nist_sphere_report.txt     — NIST T1 comparison table
  - phantom_qc/snr_trend.png             — longitudinal SNR trend plot
  - phantom_qc/piu_trend.png             — longitudinal PIU trend plot
  - phantom_qc/qc_summary.csv            — QuantSummary CSV (all sessions)
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless — no display required
import matplotlib.pyplot as plt

from mri_suite.processing.phantom_qc import (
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
)
from mri_suite.clinical.study_summary import QuantSummary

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

# NIST CaliberMRI T1 reference values at 3T, 20 °C (ms)
NIST_T1_REF_MS = np.array([2035, 1447, 984, 706, 496, 351, 247, 175, 126, 89, 62, 44],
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

vox_mm     = np.array(acr_img.spacing[:2], dtype=np.float32)   # mm/pixel

print(f"\n  ACR slice shape:     {acr_arr.shape}")
print(f"  Voxel spacing:       {vox_mm} mm")
print(f"  Signal mask voxels:  {sig_mask.sum()}")
print(f"  Signal range:        {acr_arr[sig_mask].min():.0f} – "
      f"{acr_arr[sig_mask].max():.0f}  a.u.")
print(f"  Mean signal (ROI):   {acr_arr[sig_mask].mean():.1f}  a.u.")

# Background noise ROI: 15×15 pixel corner, top-left of the image
noise_roi  = acr_arr[:15, :15]
noise_std  = noise_roi.std()
print(f"  Noise std (corner):  {noise_std:.2f}  a.u.")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  SNR measurement — single-acquisition + NEMA two-image methods
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. SNR measurement")
print("=" * 60)

# Single-acquisition SNR: SNR = mean_signal / std_noise_background
# NEMA two-image: SNR_NEMA = √2 · mean_signal / std(img1 − img2)
# The NEMA method is independent of background noise corrections for Rician
# bias at low SNR.  At SNR >> 5 both methods agree to within a few percent.
#
# ACR pass criterion for SNR depends on the scanner and coil type;
# a typical acceptance range for a 3T body coil is SNR ≥ 70.

snr_out = measure_snr(
    image         = acr_arr,
    signal_mask   = sig_mask,
    rep_image     = acr_rep,
    noise_roi_size = 15,    # pixel side length for corner background ROI
)

snr_single = snr_out["snr_single"]    # single-acquisition SNR
snr_nema   = snr_out["snr_nema"]      # NEMA two-image SNR
snr_mean   = snr_out["signal_mean"]   # mean signal in ROI
snr_noise  = snr_out["noise_std"]     # background noise std

print(f"\n  SNR (single-acq):    {snr_single:.1f}")
print(f"  SNR (NEMA 2-image):  {snr_nema:.1f}")
print(f"  Signal mean:         {snr_mean:.1f}  a.u.")
print(f"  Noise std:           {snr_noise:.2f}  a.u.")

snr_pass_threshold = 70.0
snr_status = "PASS" if snr_nema >= snr_pass_threshold else "FAIL"
print(f"\n  ACR SNR criterion (≥ {snr_pass_threshold:.0f}):  {snr_status}  "
      f"(NEMA SNR = {snr_nema:.1f})")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Geometric accuracy — FWHM-based diameter measurement
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. Geometric accuracy — diameter measurement")
print("=" * 60)

# measure_geometric_accuracy fits a Gaussian or edge-detection profile across
# the phantom boundary in four cardinal directions (left-right, superior-inferior,
# diagonal 45°, diagonal 135°) and estimates the inner diameter via FWHM.
#
# ACR pass criterion: all measured diameters within ±2 mm of 190 mm nominal.

geom_out = measure_geometric_accuracy(
    image          = acr_arr,
    signal_mask    = sig_mask,
    vox_spacing_mm = vox_mm,
    nominal_mm     = ACR_DIAMETER_MM,
    method         = "FWHM",
)

diameters   = geom_out["diameters_mm"]     # dict: direction → measured mm
max_error   = geom_out["max_error_mm"]     # largest deviation from nominal

print(f"\n  Nominal diameter: {ACR_DIAMETER_MM:.0f} mm")
print(f"\n  {'Direction':<20}  {'Measured (mm)':>14}  {'Error (mm)':>11}")
print("  " + "─" * 50)
for direction, diam in diameters.items():
    err = diam - ACR_DIAMETER_MM
    flag = " ✗" if abs(err) > 2.0 else ""
    print(f"  {direction:<20}  {diam:>12.1f}mm  {err:>+10.1f}mm{flag}")

geom_pass = max_error <= 2.0
print(f"\n  Max diameter error: {max_error:.1f} mm")
print(f"  ACR criterion (±2 mm): {'PASS' if geom_pass else 'FAIL'}")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Image uniformity — PIU (5-ROI method)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. Image uniformity — PIU (5-ROI method)")
print("=" * 60)

# PIU = 100 · (1 − (S_max − S_min) / (S_max + S_min))
# Five 1-cm² circular ROIs: centre + top + bottom + left + right.
# S_max and S_min are the highest and lowest mean ROI signals among the five.
#
# 1.5T pass criterion: PIU ≥ 87.5 %
# 3T pass criterion:   PIU ≥ 82.0 %  (more lenient due to B₁⁺ inhomogeneity)

piu_out = measure_image_uniformity(
    image          = acr_arr,
    signal_mask    = sig_mask,
    vox_spacing_mm = vox_mm,
    roi_area_cm2   = 1.0,        # 1-cm² ROIs
    n_rois         = 5,          # centre + four cardinal
)

piu        = piu_out["piu_percent"]
roi_means  = piu_out["roi_means"]
roi_pos    = piu_out["roi_positions"]   # (n_rois, 2) pixel coords

piu_thresh = 82.0 if ACR_FIELD_STRENGTH >= 2.5 else 87.5
piu_status = "PASS" if piu >= piu_thresh else "FAIL"

print(f"\n  PIU: {piu:.1f} %")
print(f"  ROI means: {[f'{m:.1f}' for m in roi_means]}")
print(f"  S_max: {max(roi_means):.1f}   S_min: {min(roi_means):.1f}")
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
print("5. Ghosting — phase-encode ghost ratio")
print("=" * 60)

# Ghost ratio = (S_ghost_mean − S_noise_mean) / (2 · S_signal_mean)
# Ghost ROIs are 10×10-pixel areas superior and inferior to the phantom,
# placed in the phase-encoding direction at the same frequency-encode
# position as the phantom centre.
#
# ACR pass criterion: ghost ratio < 2.5 % (i.e. 0.025).
# Common causes of ghosting: respiratory motion, eddy currents, EPI N/2 ghost,
# gradient non-linearity.

ghost_out = measure_ghosting(
    image          = acr_arr,
    signal_mask    = sig_mask,
    phase_direction = "col",    # "row" or "col" — phase-encode axis
    ghost_roi_size  = 10,       # pixel side length for ghost ROI
)

ghost_ratio   = ghost_out["ghost_ratio"]
ghost_mean_s  = ghost_out["ghost_signal_mean"]
ghost_noise   = ghost_out["noise_mean"]

ghost_pass = ghost_ratio < 0.025
print(f"\n  Ghost ratio: {100*ghost_ratio:.2f}%")
print(f"  Ghost ROI mean signal: {ghost_mean_s:.2f}  a.u.")
print(f"  Background noise mean: {ghost_noise:.2f}  a.u.")
print(f"  ACR criterion (< 2.5%): {'PASS' if ghost_pass else 'FAIL'}")

if ghost_ratio > 0.05:
    print(f"\n  WARNING: ghost ratio {100*ghost_ratio:.1f}% >> 2.5%. "
          f"Possible EPI N/2 ghost or motion artefact.")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Full ACR composite report with overall pass/fail
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. ACR composite report")
print("=" * 60)

# acr_phantom_report assembles all measurements into a PhantomQCResult
# dataclass and produces an overall pass/fail decision.  All four ACR criteria
# must pass for an overall PASS.

acr_result = acr_phantom_report(
    image          = acr_arr,
    rep_image      = acr_rep,
    signal_mask    = sig_mask,
    vox_spacing_mm = vox_mm,
    nominal_diam_mm = ACR_DIAMETER_MM,
    field_strength  = ACR_FIELD_STRENGTH,
    phase_direction = "col",
    scanner_id      = SCANNER,
    session_date    = SESSION,
)

print(f"\n  {acr_result!r}")
print(f"\n  ACR QC Summary:")
print(f"    SNR (NEMA):     {acr_result.snr_nema:.1f}   "
      f"[{acr_result.snr_status}]")
print(f"    Max geom error: {acr_result.max_geom_error_mm:.1f} mm  "
      f"[{acr_result.geom_status}]")
print(f"    PIU:            {acr_result.piu_percent:.1f} %   "
      f"[{acr_result.piu_status}]")
print(f"    Ghost ratio:    {100*acr_result.ghost_ratio:.2f} %   "
      f"[{acr_result.ghost_status}]")
print(f"\n  OVERALL: {acr_result.overall_status}")

# Write ACR report to file
acr_report_path = os.path.join(OUTDIR, "acr_report.txt")
with open(acr_report_path, "w") as fh:
    fh.write(acr_result.to_report_text())
print(f"\n  ACR report saved: {acr_report_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  NIST T1/T2 sphere comparison (12 spheres, CaliberMRI values)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. NIST T1 sphere comparison — CaliberMRI System Phantom")
print("=" * 60)

# The NIST/CaliberMRI phantom contains 14 spheres arranged in two rows.
# Row 1 (spheres 1–7): varying T1 from 2035 to 247 ms.
# Row 2 (spheres 8–14 / T2 array): not measured here.
# compare_nist_spheres extracts the mean T1 within each sphere mask and
# computes % error relative to CaliberMRI reference values (provided for 3T
# at the certified phantom temperature, typically 20 °C).
#
# Acceptance criterion: measured T1 within ±10 % of reference for all spheres.

nist_t1_img = ants.image_read(NIST_T1)
nist_t1_arr = nist_t1_img.numpy()   # T1 map over the NIST phantom (ms)

sphere_masks = [
    ants.image_read(path).numpy().astype(bool) for path in NIST_MASKS
]

nist_out = compare_nist_spheres(
    t1_map         = nist_t1_arr,
    sphere_masks   = sphere_masks,
    reference_t1   = NIST_T1_REF_MS,
    acceptance_pct = 10.0,    # ±10 % acceptance band
)

measured_t1   = nist_out["measured_t1_ms"]    # (12,) mean T1 per sphere
pct_error     = nist_out["percent_error"]      # (12,) signed % error
sphere_pass   = nist_out["sphere_pass"]        # (12,) bool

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
print(f"  Mean |error|:  {np.abs(pct_error).mean():.1f}%")
print(f"  Max  |error|:  {np.abs(pct_error).max():.1f}%  "
      f"(sphere {np.argmax(np.abs(pct_error))+1})")

# Write NIST report
nist_report_lines = [
    f"NIST Sphere T1 Comparison — {SCANNER}  {SESSION}",
    "=" * 60,
    f"Reference: CaliberMRI System Phantom, 3T, 20°C",
    f"Acceptance: ±10 %",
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
    f"Mean |error|: {np.abs(pct_error).mean():.1f}%",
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
sim_dates  = [f"2025-{m:02d}-{d:02d}" for m, d in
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
trend_ghost[-1] = 100 * ghost_ratio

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

for sess_i, sess_date in enumerate(sim_dates):
    qs.add_maps(
        maps = {
            "acr_signal": acr_arr,
        },
        roi_mask   = sig_mask,
        subject_id = SCANNER,
        session_id = sess_date,
        roi_label  = "phantom_acr",
        extra_cols = {
            "snr_nema":         float(trend_snr[sess_i]),
            "piu_percent":      float(trend_piu[sess_i]),
            "max_geom_error_mm": float(trend_geom[sess_i]),
            "ghost_ratio_pct":  float(trend_ghost[sess_i]),
            "nist_mean_abs_err_pct": float(np.abs(pct_error).mean()),
            "overall_pass": (trend_snr[sess_i] >= 70.0 and
                             trend_piu[sess_i] >= 82.0 and
                             trend_geom[sess_i] <= 2.0 and
                             trend_ghost[sess_i] <= 2.5),
        },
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
