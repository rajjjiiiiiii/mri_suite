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
  5.  Along-tract FA profile (arc-length resampling per streamline)
  6.  Bundle statistics: n_streamlines, mean_length, mean_FA
  7.  Tractogram class — streamline collection, length filter, to_trk() export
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

  Along-tract profiling samples a scalar map (FA, MD) at equally spaced
  arc-length positions along each streamline, so bundles can be compared
  node-by-node across subjects (in the spirit of TBSS, Smith 2006, which
  instead projects onto a WM skeleton).

  Streamline coordinates in mri_suite are "voxel mm": voxel index × voxel
  size, with the origin at voxel (0, 0, 0) — not scanner world coordinates.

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
  - Along-tract profiles depend on consistent streamline orientation; flip
    streamlines so they all run in the same direction before averaging.
  - .trk files embed a voxel-to-RAS affine; always verify it matches the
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
  - tractography/sub01_BL_whole_brain_fact.trk — whole-brain FACT streamlines
  - tractography/sub01_BL_cst_rk4.trk          — CST RK4 streamlines
  - tractography/sub01_BL_cst_fa_profile.npy   — FA along CST arc length
  - tractography/sub01_BL_cst_fa_profile.png   — FA profile plot
  - tractography/sub01_BL_tract_summary.csv    — QuantSummary CSV
  - tractography/sub01_BL_tract_report.txt     — CLI-style bundle report
"""

from __future__ import annotations

import logging
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless — no display required
import matplotlib.pyplot as plt

from mri_suite.analysis.tractography import (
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

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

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

vox_spacing = np.array(fa_img.spacing[:3], dtype=np.float64)   # mm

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
# and returns the unit eigenvector v₁ of the largest eigenvalue λ₁, shape
# (x, y, z, 3).  Voxels whose largest eigenvalue is ≤ 0 get a zero vector.
#
# Component order: [Dxx, Dxy, Dxz, Dyy, Dyz, Dzz]  (upper triangular)
# Reconstruction:  [[Dxx, Dxy, Dxz],
#                   [Dxy, Dyy, Dyz],
#                   [Dxz, Dyz, Dzz]]

pev_computed = extract_primary_eigenvector(tensor_arr)     # (x, y, z, 3)

# The function returns only the PEV.  For MD / FA / AD / RD we need the
# eigenvalues, so decompose the same 3×3 tensors here with numpy.
Dxx, Dxy, Dxz, Dyy, Dyz, Dzz = np.moveaxis(tensor_arr.astype(np.float64), -1, 0)
D_mat = np.stack([np.stack([Dxx, Dxy, Dxz], -1),
                  np.stack([Dxy, Dyy, Dyz], -1),
                  np.stack([Dxz, Dyz, Dzz], -1)], -2)       # (x, y, z, 3, 3)
eigenvalues = np.linalg.eigvalsh(D_mat)[..., ::-1]          # λ₁ ≥ λ₂ ≥ λ₃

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

# Compare computed vs loaded PEV (sign is arbitrary, so use |cos|)
pev_agree = np.abs((pev_computed * pev_arr).sum(axis=-1))[wm_mask]
print(f"  PEV agreement |cos(angle)| (WM) — median: {np.median(pev_agree):.4f}")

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

# generate_streamlines tracks bidirectionally from each seed point (given in
# voxel-mm coordinates) using FACT or RK4.  Returns a list of streamlines,
# each an (N_i × 3) array of voxel-mm coordinates; seeds that fail a
# stopping criterion are dropped.  Tracking keyword arguments are passed
# through to track_streamline_fact / track_streamline_rk4.
#
# For whole-brain tractography 10 k–1 M streamlines is typical depending on
# desired coverage.  This example uses a single seed per voxel (seeds run in
# a serial Python loop, so expect minutes on a full-resolution brain).

wb_seed_mask = (fa_arr > FA_THRESH) & wm_mask
seeds_mm = np.argwhere(wb_seed_mask) * vox_spacing          # voxel centres, mm

TRACK_KW = dict(
    voxel_size          = tuple(vox_spacing),
    fa_threshold        = FA_THRESH,
    angle_threshold_deg = ANGLE_THRESH_DEG,
    max_length_mm       = MAX_LENGTH_MM,
    brain_mask          = wm_mask,
)


def sl_length_mm(sl: np.ndarray) -> float:
    """Arc length of one streamline in mm."""
    return float(np.linalg.norm(np.diff(sl, axis=0), axis=1).sum())


print("\n  Running whole-brain FACT tractography …")
print(f"  Seed mask: WM voxels with FA > {FA_THRESH}  "
      f"({len(seeds_mm)} seeds)")

wb_all = generate_streamlines(pev_use, fa_arr, seeds_mm,
                              method="fact", step_mm=STEP_MM, **TRACK_KW)

# There is no minimum-length option; discard streamlines shorter than 10 mm
wb_streamlines = Tractogram(wb_all).filter_by_length(
    min_mm=10.0, max_mm=MAX_LENGTH_MM).streamlines

lengths = np.array([sl_length_mm(s) for s in wb_streamlines])
print(f"\n  Whole-brain FACT results:")
print(f"    Streamlines generated: {len(wb_all)}  "
      f"(≥ 10 mm kept: {len(wb_streamlines)})")
if len(lengths):
    print(f"    Mean length:   {lengths.mean():.1f} mm")
    print(f"    Median length: {np.median(lengths):.1f} mm")
    print(f"    Min / Max:     {lengths.min():.1f} / {lengths.max():.1f} mm")

# track_streamline_fact: single-streamline API (useful for custom seeding)
seed_mm = np.argwhere(cst_seed)[0] * vox_spacing             # first CST seed
single_sl = track_streamline_fact(pev_use, fa_arr, seed_mm,
                                  step_mm=STEP_MM, **TRACK_KW)
print(f"\n  Single FACT streamline (from CST seed):")
if single_sl is None:
    print("    Seed failed a stopping criterion — no streamline.")
else:
    print(f"    Length: {sl_length_mm(single_sl):.1f} mm  ({len(single_sl)} points)")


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
cst_seeds_mm = np.argwhere(cst_seed) * vox_spacing

print(f"\n  CST seed voxels: {cst_seed.sum()}")
print(f"  RK4 step size:   {rk4_step:.2f} mm")

cst_all = generate_streamlines(pev_use, fa_arr, cst_seeds_mm,
                               method="rk4", step_mm=rk4_step, **TRACK_KW)
cst_streamlines = Tractogram(cst_all).filter_by_length(
    min_mm=10.0, max_mm=MAX_LENGTH_MM).streamlines
cst_lengths = np.array([sl_length_mm(s) for s in cst_streamlines])

print(f"\n  CST RK4 results:")
print(f"    Streamlines:   {len(cst_streamlines)}")
if len(cst_lengths):
    print(f"    Mean length:   {cst_lengths.mean():.1f} mm")
    print(f"    Median length: {np.median(cst_lengths):.1f} mm")
print(f"    (CST typical: 80–200 mm depending on MNI space truncation)")

# Single-streamline RK4 API
single_rk4 = track_streamline_rk4(pev_use, fa_arr, seed_mm,
                                  step_mm=rk4_step, **TRACK_KW)
print(f"\n  Single RK4 streamline (from same CST seed):")
if single_rk4 is None:
    print("    Seed failed a stopping criterion — no streamline.")
else:
    print(f"    Length: {sl_length_mm(single_rk4):.1f} mm  ({len(single_rk4)} points)")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Tract-based FA profile along bundle
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. Tract-based FA profile along CST")
print("=" * 60)

# tract_profile resamples ONE streamline to n_points equally spaced
# arc-length positions (default 100) and samples the scalar map there
# (nearest neighbour).  A bundle profile is the node-wise mean / std over
# streamlines, after flipping them to a common orientation.
#
# This enables along-tract comparisons rather than in volumetric space,
# reducing partial-volume contamination.

N_NODES = 50

if not cst_streamlines:
    raise SystemExit("No CST streamlines — check the seed mask and FA threshold.")

ref_dir = cst_streamlines[0][-1] - cst_streamlines[0][0]
aligned = [s if np.dot(s[-1] - s[0], ref_dir) >= 0 else s[::-1]
           for s in cst_streamlines]

profiles = np.stack([
    tract_profile(s, fa_arr, voxel_size=tuple(vox_spacing), n_points=N_NODES)
    for s in aligned
])                                                    # (n_streamlines, 50)

fa_profile    = profiles.mean(axis=0)                 # (50,) mean FA per node
fa_profile_sd = profiles.std(axis=0)                  # (50,) std FA per node
arc_length    = np.linspace(0.0, cst_lengths.mean(), N_NODES)  # (50,) mm

print(f"\n  CST FA profile (n={N_NODES} nodes):")
print(f"    Mean FA along tract:   {fa_profile.mean():.3f}")
print(f"    Min / Max:             {fa_profile.min():.3f} / {fa_profile.max():.3f}")
print(f"    FA < 0.3 nodes:        {(fa_profile < 0.3).sum()}  "
      f"(possible partial volume or lesion)")
print(f"    Arc length (mean):     {arc_length[-1]:.1f} mm")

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
#   n_streamlines, mean_length_mm, std_length_mm, total_length_mm,
#   mean_fa, std_fa  (FA sampled at every streamline point)
# It takes one scalar map; passing the MD map instead gives mean MD
# (still reported under the 'mean_fa' key).

bundles = {
    "whole_brain_FACT": wb_streamlines,
    "CST_RK4":          cst_streamlines,
}

print(f"\n  {'Bundle':<22}  {'N':>6}  {'MeanLen':>9}  {'MeanFA':>8}  {'MeanMD':>10}")
print("  " + "─" * 62)

bundle_stats = {}
for bname, bstreamlines in bundles.items():
    bstats = bundle_statistics(bstreamlines, fa_arr,
                               voxel_size=tuple(vox_spacing))
    bstats["mean_md"] = bundle_statistics(bstreamlines, md_arr,
                                          voxel_size=tuple(vox_spacing))["mean_fa"]
    bundle_stats[bname] = bstats
    print(f"  {bname:<22}  {bstats['n_streamlines']:>6}  "
          f"{bstats['mean_length_mm']:>8.1f}mm  "
          f"{bstats['mean_fa']:>8.3f}  "
          f"{1e3*bstats['mean_md']:>8.2f}e-3")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Tractogram class — streamline collection and .trk export
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. Tractogram — assemble and export .trk files")
print("=" * 60)

# Tractogram stores streamlines plus a free-form metadata dict and supports
# length / FA filtering and serialisation to .trk (via nibabel.streamlines).
#
# Streamline points are voxel-mm (index × spacing, origin at voxel 0).
# to_trk(path, affine=..., voxel_size=..., reference_shape=...) maps them to
# RAS+ world mm through the reference image's voxel → RAS affine,
#     ras = affine @ [p / voxel_size, 1],
# and stores that affine in the .trk header, so TrackVis / DIPY / MRtrix
# overlay the streamlines on the FA map.  Tractogram.from_trk() inverts the
# mapping and returns voxel-mm points again.
#
# ANTs reports LPS geometry, so take the RAS affine from the NIfTI header.
import nibabel as nib

fa_affine = nib.load(FA_MAP).affine            # voxel index → RAS+ mm
trk_kwargs = dict(
    affine          = fa_affine,
    voxel_size      = tuple(vox_spacing),
    reference_shape = fa_arr.shape,
)

trk_meta = {
    "subject_id":  SUBJECT_ID,
    "session_id":  SESSION_ID,
    "vox_spacing": vox_spacing.tolist(),
    "origin":      list(fa_img.origin[:3]),
}

# Whole-brain Tractogram
wb_trg = Tractogram(wb_streamlines, metadata={**trk_meta, "bundle": "whole_brain"})

wb_trk_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_whole_brain_fact.trk")
wb_trg.to_trk(wb_trk_path, **trk_kwargs)
print(f"\n  Whole-brain tractogram saved: {wb_trk_path}")
print(f"    Streamlines: {wb_trg.n_streamlines}")

# CST Tractogram
cst_trg = Tractogram(cst_streamlines, metadata={**trk_meta, "bundle": "CST"})

cst_trk_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_cst_rk4.trk")
cst_trg.to_trk(cst_trk_path, **trk_kwargs)
print(f"  CST tractogram saved:        {cst_trk_path}")
print(f"    Streamlines: {cst_trg.n_streamlines}")

# Round trip: read the .trk back into voxel-mm coordinates
cst_back = Tractogram.from_trk(cst_trk_path, voxel_size=tuple(vox_spacing))
max_err = max(
    (float(np.abs(a - b).max())
     for a, b in zip(cst_trg.streamlines, cst_back.streamlines)),
    default=0.0,
)
print(f"  Round trip (from_trk):       {cst_back.n_streamlines} streamlines, "
      f"max |Δ| = {max_err:.2e} mm (float32 storage)")

# Tractogram supports length-based (and FA-based) filtering
long_cst = cst_trg.filter_by_length(min_mm=50.0, max_mm=MAX_LENGTH_MM)
print(f"  CST filtered (≥ 50 mm):      {long_cst.n_streamlines} streamlines")
high_fa_cst = cst_trg.filter_by_fa(fa_arr, tuple(vox_spacing), min_fa=0.4)
print(f"  CST filtered (mean FA ≥ 0.4): {high_fa_cst.n_streamlines} streamlines")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  QuantSummary integration + CLI-style summary report
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. QuantSummary + CLI summary report")
print("=" * 60)


def bundle_mask(streamlines: list[np.ndarray]) -> np.ndarray:
    """Voxels visited by at least one streamline."""
    m = np.zeros(fa_arr.shape, dtype=bool)
    for s in streamlines:
        idx = np.clip(np.rint(s / vox_spacing).astype(int), 0,
                      np.array(fa_arr.shape) - 1)
        m[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return m


qs = QuantSummary()

# add_tractography accepts both result shapes:
#   - the bundle_statistics() dict (streamline-weighted scalars): columns
#     fa_bundle (mean_fa), md_bundle (mean_md), length_mm (mean_length_mm,
#     with std_length_mm as its _std), n_streamlines, total_length_mm;
#   - 3-D FA / MD maps plus a roi_mask: voxelwise statistics over the voxels
#     the bundle visits (each voxel counted once, regardless of how many
#     streamlines pass through it).
for bname, bstats in bundle_stats.items():
    method = "FACT" if "FACT" in bname else "RK4"
    qs.add_tractography(
        bstats,                                     # includes mean_md
        subject_id = SUBJECT_ID,
        session_id = SESSION_ID,
        roi_label  = bname,
        extra_cols = {"method": method},
    )
    qs.add_tractography(
        {"FA": fa_arr, "MD": md_arr},
        roi_mask   = bundle_mask(bundles[bname]),   # voxels the bundle visits
        subject_id = SUBJECT_ID,
        session_id = SESSION_ID,
        roi_label  = f"{bname}_voxels",
        extra_cols = {"method": method},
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
        f"{bstats['mean_fa']:>8.3f}"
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
