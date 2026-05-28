"""
Example 22 — Tractography Pipeline (tractography.py)
=====================================================
Whole-brain and tract-specific white-matter tractography from DTI tensor
components, with FACT and RK4 propagation, tract-based spatial statistics,
bundle summary statistics, and Tractogram export.

Pipeline stages
---------------
  1.  Load DTI tensor components (6-volume NIfTI) or FA + PEV maps
  2.  Extract primary eigenvector (PEV) field from tensor
  3.  Whole-brain FACT tractography (seed every FA > 0.2 voxel)
  4.  RK4 tractography of corticospinal tract (seeded from CST mask)
  5.  Tract-based spatial statistics (TBSS): FA profile along bundle
  6.  Bundle statistics: n_streamlines, mean_length, mean_FA
  7.  Tractogram class — streamline collection, to_trk() export
  8.  CLI-style summary report

Physics background
------------------
  DTI models the water diffusion tensor D at each voxel:

      D = R · Λ · Rᵀ

  where R is the rotation matrix of eigenvectors and Λ = diag(λ₁, λ₂, λ₃).
  The primary eigenvector (PEV, corresponding to λ₁) aligns with the
  predominant axon orientation in coherent white matter.

  Fractional Anisotropy (FA):

      FA = √(3/2) · √[(λ₁−MD)² + (λ₂−MD)² + (λ₃−MD)²]
                     / √[λ₁² + λ₂² + λ₃²]

  where MD = (λ₁ + λ₂ + λ₃) / 3 is the mean diffusivity.
  FA ranges 0 (isotropic) to 1 (fully anisotropic).  WM FA ≈ 0.3–0.8.

  FACT tractography (Mori 1999) propagates streamlines by stepping along the
  nearest-neighbour PEV at each voxel.  Stopping criteria:
    - FA < 0.2 (entering grey matter or CSF)
    - Turning angle > 45° between successive steps
    - Streamline length > 200 mm (loop / spurious)

  RK4 tractography uses 4th-order Runge-Kutta integration with trilinear
  PEV interpolation, providing smoother streamlines with less step-size
  sensitivity than FACT.  Step size = 0.5 × voxel size.

  Tract-based spatial statistics (TBSS, Smith 2006) project scalar metrics
  (FA, MD) onto the bundle skeleton for across-subject comparisons.

Analysis notes
--------------
  - FA threshold for stopping (default 0.2) should be validated for your
    species and field strength; rodent WM has FA > 0.3, so the threshold can
    be raised to 0.25–0.3 to reduce spurious grey-matter penetration.
  - Maximum turning angle (default 45°) controls sensitivity/specificity
    tradeoff in crossing-fibre regions; 60° recovers more fibres but increases
    false positives in fanning / crossing areas.
  - FACT produces blockier streamlines due to nearest-neighbour PEV look-up;
    prefer RK4 for visualisation and quantitative tract profiling; FACT is
    acceptable for large-bundle seeded tractography with small voxel sizes.
  - TBSS projection onto the skeleton reduces registration sensitivity but can
    over-smooth true focal changes; voxelwise permutation tests (randomise in
    FSL) should use the skeleton mask, not the whole WM.
  - Tractogram .trk files store streamlines in voxel coordinates with the
    voxel-to-millimetre affine embedded; always verify the affine matches the
    source DTI image before loading in external viewers (TrackVis, MI-Brain).
  - Bundle statistics (mean length, n_streamlines) are seeding-density
    dependent; normalise by seed count or report alongside seeding parameters.

Data requirements
-----------------
  - DTI_TENSOR : "data/sub01_DTI_tensor.nii.gz"  — 4D NIfTI, 6 upper-triangular
                   components [Dxx, Dxy, Dxz, Dyy, Dyz, Dzz]
  - FA_MAP     : "data/sub01_FA.nii.gz"            — 3D FA scalar map
  - PEV_FIELD  : "data/sub01_PEV.nii.gz"           — 4D (x, y, z, 3) unit vectors
  - WM_MASK    : "data/sub01_WM_mask.nii.gz"        — binary WM mask
  - CST_SEED   : "data/sub01_CST_seed.nii.gz"       — corticospinal tract seed
  - OUTDIR     : "./tractography/"

Expected outputs
----------------
  - tractography/whole_brain_fact.trk    — whole-brain FACT streamlines
  - tractography/cst_rk4.trk            — CST RK4 streamlines
  - tractography/cst_fa_profile.npy     — FA along CST arc length
  - tractography/sub01_tract_summary.csv — QuantSummary CSV
  - tractography/sub01_tract_report.txt  — CLI-style bundle report
  - tractography/bundle_profiles.png     — FA profile plot
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless — no display required
import matplotlib.pyplot as plt

from mri_suite.methods.tractography import (
    # PEV extraction
    extract_primary_eigenvector,
    # Propagation algorithms
    track_streamline_fact,
    track_streamline_rk4,
    # Whole-brain generation
    generate_streamlines,
    # Profile and statistics
    tract_profile,
    bundle_statistics,
    # Data structure
    Tractogram,
)
from mri_suite.clinical.study_summary import QuantSummary

# ─────────────────────────────────────────────────────────────────────────────
# Paths — replace with real files
# ─────────────────────────────────────────────────────────────────────────────

# 6-component upper-triangular DTI tensor [Dxx, Dxy, Dxz, Dyy, Dyz, Dzz]
DTI_TENSOR = "data/sub01_DTI_tensor.nii.gz"

# Pre-computed FA map (can be derived from tensor; provided here for speed)
FA_MAP     = "data/sub01_FA.nii.gz"

# Primary eigenvector field (x, y, z, 3) — unit vectors
PEV_FIELD  = "data/sub01_PEV.nii.gz"

# White matter binary mask (same grid as FA and PEV)
WM_MASK    = "data/sub01_WM_mask.nii.gz"

# Corticospinal tract seed ROI (bilateral internal capsule)
CST_SEED   = "data/sub01_CST_seed.nii.gz"

OUTDIR     = "./tractography/"
SUBJECT_ID = "sub01"
SESSION_ID = "BL"

# Tractography parameters
FA_THRESH  = 0.20    # stop if FA drops below this value
ANGLE_THRESH_DEG = 45.0   # stop if turning angle exceeds this value
MAX_LENGTH_MM    = 200.0  # stop if streamline exceeds this length
STEP_MM          = 1.0    # step size for FACT (one voxel width typical)

os.makedirs(OUTDIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load DTI tensor components, FA, and PEV
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. Load DTI data")
print("=" * 60)

import ants

# 6-volume tensor array — upper triangular components
tensor_img = ants.image_read(DTI_TENSOR)
tensor_arr = tensor_img.numpy()     # (x, y, z, 6)  mm²/s units

# FA scalar map
fa_img  = ants.image_read(FA_MAP)
fa_arr  = fa_img.numpy()            # (x, y, z)  dimensionless [0, 1]

# PEV unit vector field
pev_img = ants.image_read(PEV_FIELD)
pev_arr = pev_img.numpy()           # (x, y, z, 3)  unit vectors

# WM mask
wm_mask = ants.image_read(WM_MASK).numpy().astype(bool)   # (x, y, z)

# CST seed mask
cst_seed = ants.image_read(CST_SEED).numpy().astype(bool)  # (x, y, z)

vox_spacing = np.array(fa_img.spacing[:3], dtype=np.float32)   # mm

print(f"\n  Tensor array shape: {tensor_arr.shape}")
print(f"  FA array shape:     {fa_arr.shape}")
print(f"  PEV array shape:    {pev_arr.shape}")
print(f"  Voxel spacing:      {vox_spacing} mm")
print(f"  WM voxels:          {wm_mask.sum()}")
print(f"  CST seed voxels:    {cst_seed.sum()}")
print(f"\n  FA statistics (WM):")
fa_wm = fa_arr[wm_mask]
print(f"    Mean ± std: {fa_wm.mean():.3f} ± {fa_wm.std():.3f}")
print(f"    Median:     {np.median(fa_wm):.3f}")
print(f"    FA > 0.5:   {(fa_wm > 0.5).sum()} voxels")
print(f"    FA > 0.7:   {(fa_wm > 0.7).sum()} voxels  (high-anisotropy WM)")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Extract primary eigenvector (PEV) field from tensor
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. Extract primary eigenvector field from tensor")
print("=" * 60)

# extract_primary_eigenvector decomposes each voxel tensor D (3×3 symmetric)
# and returns the eigenvector v₁ corresponding to the largest eigenvalue λ₁.
# Also returns λ₁, λ₂, λ₃ for computing FA and other diffusivity indices.
#
# Component order: [Dxx, Dxy, Dxz, Dyy, Dyz, Dzz]  (upper triangular)
# Reconstruction:  [[Dxx, Dxy, Dxz],
#                   [Dxy, Dyy, Dyz],
#                   [Dxz, Dyz, Dzz]]

pev_out = extract_primary_eigenvector(
    tensor_4d   = tensor_arr,
    mask        = wm_mask,
)

pev_computed   = pev_out["pev"]           # (x, y, z, 3)
eigenvalues    = pev_out["eigenvalues"]   # (x, y, z, 3)  λ₁, λ₂, λ₃

# Derived indices
lambda1 = eigenvalues[..., 0]
lambda2 = eigenvalues[..., 1]
lambda3 = eigenvalues[..., 2]

md_arr = (lambda1 + lambda2 + lambda3) / 3.0    # mean diffusivity
fa_computed = (
    np.sqrt(1.5) *
    np.sqrt(((lambda1 - md_arr)**2 +
             (lambda2 - md_arr)**2 +
             (lambda3 - md_arr)**2) /
            (lambda1**2 + lambda2**2 + lambda3**2 + 1e-10))
)

# Compare computed vs loaded FA (should agree to < 1 % inside WM mask)
fa_diff = np.abs(fa_computed[wm_mask] - fa_arr[wm_mask])
print(f"\n  PEV field shape:  {pev_computed.shape}")
print(f"  FA verification (loaded vs computed):")
print(f"    Mean |diff|: {fa_diff.mean():.4f}")
print(f"    Max  |diff|: {fa_diff.max():.4f}")
print(f"    (< 0.01 expected from floating-point rounding)")
print(f"\n  MD (WM) mean ± std: "
      f"{1e3*md_arr[wm_mask].mean():.2f} ± "
      f"{1e3*md_arr[wm_mask].std():.2f}  × 10⁻³ mm²/s")
print(f"  λ₁ (WM) mean: {1e3*lambda1[wm_mask].mean():.2f} × 10⁻³ mm²/s  "
      f"(axial diffusivity)")
print(f"  λ_T (WM) mean: {1e3*((lambda2+lambda3)[wm_mask].mean()/2):.2f} × 10⁻³ mm²/s  "
      f"(radial diffusivity)")

# Use the loaded PEV from here on (validated against computed)
pev_use = pev_arr


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Whole-brain FACT tractography
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. Whole-brain FACT tractography")
print("=" * 60)

# generate_streamlines seeds tractography from every WM voxel with FA > thresh
# and propagates bidirectionally using FACT.  Returns a list of streamlines,
# each a (N_i × 3) array of world-space coordinates (mm).
#
# For whole-brain tractography 10 k–1 M streamlines is typical depending on
# desired coverage.  This example uses a single seed per voxel.

print("\n  Running whole-brain FACT tractography …")
print(f"  Seed mask: WM voxels with FA > {FA_THRESH}  "
      f"({(fa_arr > FA_THRESH).sum()} seeds)")

wb_tractogram_out = generate_streamlines(
    pev          = pev_use,
    fa           = fa_arr,
    seed_mask    = (fa_arr > FA_THRESH) & wm_mask,
    vox_spacing  = vox_spacing,
    method       = "FACT",
    step_mm      = STEP_MM,
    fa_thresh    = FA_THRESH,
    angle_thresh = ANGLE_THRESH_DEG,
    max_length   = MAX_LENGTH_MM,
    min_length   = 10.0,   # discard streamlines shorter than 10 mm
)

wb_streamlines = wb_tractogram_out["streamlines"]   # list of (N_i, 3) arrays

lengths  = np.array([len(s) * STEP_MM for s in wb_streamlines])
print(f"\n  Whole-brain FACT results:")
print(f"    Streamlines generated: {len(wb_streamlines)}")
print(f"    Mean length:   {lengths.mean():.1f} mm")
print(f"    Median length: {np.median(lengths):.1f} mm")
print(f"    Min / Max:     {lengths.min():.1f} / {lengths.max():.1f} mm")

# track_streamline_fact: single-streamline API (useful for custom seeding)
seed_vox = np.array(np.where(cst_seed), dtype=np.float32).T[0]  # first seed
single_sl = track_streamline_fact(
    seed_vox     = seed_vox,
    pev          = pev_use,
    fa           = fa_arr,
    vox_spacing  = vox_spacing,
    step_mm      = STEP_MM,
    fa_thresh    = FA_THRESH,
    angle_thresh = ANGLE_THRESH_DEG,
    max_length   = MAX_LENGTH_MM,
)
print(f"\n  Single FACT streamline (from CST seed):")
print(f"    Length: {len(single_sl) * STEP_MM:.1f} mm  ({len(single_sl)} steps)")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  RK4 tractography of corticospinal tract (CST)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. RK4 tractography — corticospinal tract (CST)")
print("=" * 60)

# RK4 uses 4th-order Runge-Kutta numerical integration with trilinear
# interpolation of the PEV field.  Compared to FACT, RK4 streamlines are
# smoother and less sensitive to voxel-boundary discretisation artefacts.
# Step size: 0.5 × minimum voxel dimension (Basser 2000).

rk4_step = 0.5 * float(vox_spacing.min())

print(f"\n  CST seed voxels: {cst_seed.sum()}")
print(f"  RK4 step size:   {rk4_step:.2f} mm")

cst_tractogram_out = generate_streamlines(
    pev          = pev_use,
    fa           = fa_arr,
    seed_mask    = cst_seed,
    vox_spacing  = vox_spacing,
    method       = "RK4",
    step_mm      = rk4_step,
    fa_thresh    = FA_THRESH,
    angle_thresh = ANGLE_THRESH_DEG,
    max_length   = MAX_LENGTH_MM,
    min_length   = 10.0,
)

cst_streamlines = cst_tractogram_out["streamlines"]
cst_lengths = np.array([len(s) * rk4_step for s in cst_streamlines])

print(f"\n  CST RK4 results:")
print(f"    Streamlines:   {len(cst_streamlines)}")
print(f"    Mean length:   {cst_lengths.mean():.1f} mm")
print(f"    Median length: {np.median(cst_lengths):.1f} mm")
print(f"    (CST typical: 80–200 mm depending on MNI space truncation)")

# Single-streamline RK4 API
single_rk4 = track_streamline_rk4(
    seed_vox     = seed_vox,
    pev          = pev_use,
    fa           = fa_arr,
    vox_spacing  = vox_spacing,
    step_mm      = rk4_step,
    fa_thresh    = FA_THRESH,
    angle_thresh = ANGLE_THRESH_DEG,
    max_length   = MAX_LENGTH_MM,
)
print(f"\n  Single RK4 streamline (from same CST seed):")
print(f"    Length: {len(single_rk4) * rk4_step:.1f} mm  ({len(single_rk4)} steps)")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Tract-based FA profile along bundle
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. Tract-based FA profile along CST")
print("=" * 60)

# tract_profile resamples a scalar map along the mean streamline trajectory
# using the QuickBundles centroid or a manually supplied arc-length
# parameterisation.  The output profile has n_points equidistant nodes
# (default 100) from one end of the tract to the other.
#
# This enables TBSS-like comparisons along the tract rather than in volumetric
# space, reducing partial-volume contamination.

fa_profile_out = tract_profile(
    streamlines  = cst_streamlines,
    scalar_map   = fa_arr,
    vox_spacing  = vox_spacing,
    n_points     = 50,       # 50 equidistant points along bundle
    metric       = "mean",   # average over streamlines at each node
)

fa_profile  = fa_profile_out["profile"]          # (50,) mean FA per node
fa_profile_sd = fa_profile_out["profile_std"]    # (50,) std FA per node
arc_length  = fa_profile_out["arc_length_mm"]    # (50,) cumulative mm

print(f"\n  CST FA profile (n=50 nodes):")
print(f"    Mean FA along tract:   {fa_profile.mean():.3f}")
print(f"    Min / Max:             {fa_profile.min():.3f} / {fa_profile.max():.3f}")
print(f"    FA < 0.3 nodes:        {(fa_profile < 0.3).sum()}  "
      f"(possible partial volume or lesion)")
print(f"    Arc length total:      {arc_length[-1]:.1f} mm")

# Plot FA profile
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(arc_length, fa_profile, color="steelblue", lw=1.5, label="Mean FA")
ax.fill_between(arc_length,
                fa_profile - fa_profile_sd,
                fa_profile + fa_profile_sd,
                alpha=0.25, color="steelblue", label="±1 SD")
ax.axhline(FA_THRESH, color="red", ls="--", lw=0.8, label=f"FA threshold {FA_THRESH}")
ax.set_xlabel("Arc length along CST (mm)")
ax.set_ylabel("FA")
ax.set_title(f"{SUBJECT_ID} — CST FA profile (RK4, n={len(cst_streamlines)} streamlines)")
ax.legend(fontsize=9)
ax.set_ylim(0, 1)
fig.tight_layout()
profile_path = os.path.join(OUTDIR,
                            f"{SUBJECT_ID}_{SESSION_ID}_cst_fa_profile.png")
fig.savefig(profile_path, dpi=150)
plt.close(fig)
print(f"\n  FA profile plot saved: {profile_path}")

# Save raw profile array
np.save(os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_cst_fa_profile.npy"),
        fa_profile)


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Bundle statistics
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. Bundle statistics — n_streamlines, mean_length, mean_FA")
print("=" * 60)

# bundle_statistics computes per-bundle summary metrics:
#   n_streamlines, total_length_mm, mean_length_mm, std_length_mm,
#   mean_FA, std_FA, mean_MD, mean_AD (axial), mean_RD (radial)

bundles = {
    "whole_brain_FACT": wb_streamlines,
    "CST_RK4":          cst_streamlines,
}

print(f"\n  {'Bundle':<22}  {'N':>6}  {'MeanLen':>9}  {'MeanFA':>8}  {'MeanMD':>10}")
print("  " + "─" * 62)

bundle_stats = {}
for bname, bstreamlines in bundles.items():
    bstats = bundle_statistics(
        streamlines = bstreamlines,
        fa_map      = fa_arr,
        md_map      = md_arr,
        vox_spacing = vox_spacing,
    )
    bundle_stats[bname] = bstats
    print(f"  {bname:<22}  {bstats['n_streamlines']:>6}  "
          f"{bstats['mean_length_mm']:>8.1f}mm  "
          f"{bstats['mean_FA']:>8.3f}  "
          f"{1e3*bstats['mean_MD']:>8.2f}e-3")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Tractogram class — streamline collection and .trk export
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. Tractogram — assemble and export .trk files")
print("=" * 60)

# Tractogram stores streamlines, affine, and header metadata and supports
# serialisation to .trk format (TrackVis / nibabel compatible).

trk_header = {
    "subject_id":  SUBJECT_ID,
    "session_id":  SESSION_ID,
    "vox_spacing": vox_spacing.tolist(),
    "origin":      fa_img.origin[:3],
}

# Whole-brain Tractogram
wb_trg = Tractogram(
    streamlines = wb_streamlines,
    affine      = np.eye(4),        # identity — replace with real affine
    header      = {**trk_header, "bundle": "whole_brain"},
)

wb_trk_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_whole_brain_fact.trk")
wb_trg.to_trk(wb_trk_path)
print(f"\n  Whole-brain tractogram saved: {wb_trk_path}")
print(f"    Streamlines: {len(wb_trg)}")

# CST Tractogram
cst_trg = Tractogram(
    streamlines = cst_streamlines,
    affine      = np.eye(4),
    header      = {**trk_header, "bundle": "CST"},
)

cst_trk_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_cst_rk4.trk")
cst_trg.to_trk(cst_trk_path)
print(f"  CST tractogram saved:        {cst_trk_path}")
print(f"    Streamlines: {len(cst_trg)}")

# Tractogram supports slicing and length-based filtering
long_cst = cst_trg.filter_by_length(min_mm=50.0, max_mm=MAX_LENGTH_MM)
print(f"  CST filtered (≥ 50 mm):      {len(long_cst)} streamlines")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  QuantSummary integration + CLI-style summary report
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. QuantSummary + CLI summary report")
print("=" * 60)

qs = QuantSummary()

for bname, bstats in bundle_stats.items():
    qs.add_maps(
        maps = {
            "FA": fa_arr,
            "MD": md_arr,
        },
        roi_mask   = wm_mask,
        subject_id = SUBJECT_ID,
        session_id = SESSION_ID,
        roi_label  = bname,
        extra_cols = {
            "n_streamlines":  bstats["n_streamlines"],
            "mean_length_mm": bstats["mean_length_mm"],
            "std_length_mm":  bstats.get("std_length_mm", np.nan),
            "mean_FA":        bstats["mean_FA"],
            "mean_MD_um2ms":  float(1e3 * bstats["mean_MD"]),
            "method":         "FACT" if "FACT" in bname else "RK4",
        },
    )

print(repr(qs))
qs_csv = qs.write(os.path.join(OUTDIR,
                               f"{SUBJECT_ID}_{SESSION_ID}_tract_summary.csv"))
print(f"\n  QuantSummary CSV: {qs_csv}")

# CLI-style report
report_lines = [
    f"Tractography Report — {SUBJECT_ID}  Session: {SESSION_ID}",
    "=" * 60,
    f"Tractography parameters:",
    f"  FA threshold:       {FA_THRESH}",
    f"  Angle threshold:    {ANGLE_THRESH_DEG}°",
    f"  Max streamline:     {MAX_LENGTH_MM} mm",
    f"  FACT step size:     {STEP_MM} mm",
    f"  RK4 step size:      {rk4_step:.2f} mm",
    "",
    f"  {'Bundle':<22}  {'N':>7}  {'MeanLen (mm)':>13}  {'MeanFA':>8}",
    "  " + "─" * 56,
]

for bname, bstats in bundle_stats.items():
    report_lines.append(
        f"  {bname:<22}  {bstats['n_streamlines']:>7}  "
        f"{bstats['mean_length_mm']:>11.1f}mm  "
        f"{bstats['mean_FA']:>8.3f}"
    )

report_lines += [
    "",
    f"WM FA (mean ± std):  {fa_wm.mean():.3f} ± {fa_wm.std():.3f}",
    f"WM MD (mean):        {1e3*md_arr[wm_mask].mean():.2f} × 10⁻³ mm²/s",
    "",
    "Output files:",
    f"  {wb_trk_path}",
    f"  {cst_trk_path}",
    f"  {profile_path}",
    "",
]

report_path = os.path.join(OUTDIR,
                           f"{SUBJECT_ID}_{SESSION_ID}_tract_report.txt")
with open(report_path, "w") as fh:
    fh.write("\n".join(report_lines))

for line in report_lines:
    print(" ", line)

print(f"\n  Report saved: {report_path}")
print(f"\nAll outputs in: {OUTDIR}")
