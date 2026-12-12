"""
Example 28 — Longitudinal Brain Change Analysis (longitudinal.py)
=================================================================
Quantifying brain atrophy, white-matter change, and regional volume loss
over time in a 12-month multiple sclerosis (MS) follow-up study.

Pipeline stages
---------------
  1.  Load baseline and follow-up T1 maps (12-month MS cohort)
  2.  Percent change map and absolute change map
  3.  Annualised rate of T1 change (ms/year and %/year)
  4.  Z-score change relative to healthy control normative data
  5.  Jacobian determinant from ANTs displacement warp field (local volume
      change, whole-brain atrophy rate in %/year and mm³/year)
  6.  ROI summary: hippocampus, thalamus, and cortex — change statistics
  7.  LongitudinalResult dataclass assembly
  8.  Multi-subject cohort loop: group-level atrophy rates and Z-score distributions

Physics background
------------------
  T1 as a surrogate for atrophy:
    Atrophy reduces tissue volume, increasing partial-volume contamination by CSF
    and shifting measured T1 toward CSF values (~4 000 ms).  A rising T1 in a
    fixed voxel can therefore indicate tissue loss, though direct volumetry
    (Jacobian-based or segmentation-based) is more reliable.

  Jacobian determinant (local volume change):
    The deformation field φ(x) maps a source image to a target image via
    non-linear registration.  The Jacobian matrix is J(x) = ∂φ/∂x (3×3),
    and its determinant encodes volumetric change:
      det(J) > 1  →  local expansion  (e.g., oedema, lesion growth)
      det(J) = 1  →  no change
      det(J) < 1  →  local compression / atrophy
    Annualised percent atrophy rate ≈ (1 − median(det J)) × 100 / interval_yr.
    Whole-brain atrophy of ~0.5 %/year in normal ageing; ~1–2 %/year in MS.

  Z-score change:
    Z(x) = (ΔT1(x) − μ_ctrl(x)) / σ_ctrl(x)
    where μ_ctrl and σ_ctrl are the normative mean and SD of T1 change in
    age-matched healthy controls.  |Z| > 2 exceeds the 95th percentile of
    normal variation and is considered "abnormal" change.

  Hippocampal atrophy rates:
    - Normal ageing:       ~1–2 %/year volume loss
    - Mild cognitive impairment (MCI): ~4–6 %/year
    - Alzheimer's disease:  ~6–10 %/year
    - MS:                   ~2–4 %/year (accelerated vs. healthy controls)

  Thalamic atrophy in MS:
    Thalamic volume loss of ~1–2 %/year correlates with cognitive decline and
    disability progression in MS.  It is often detectable earlier than
    whole-brain atrophy.

Analysis notes
--------------
  - Register follow-up to baseline (not both to template independently);
    independent template registrations accumulate separate registration errors
    that masquerade as longitudinal change.
  - Jacobian-based atrophy rates should be verified against segmentation-based
    volume change (e.g., FreeSurfer longitudinal stream) in a validation
    subsample; discordance > 1 % indicates registration or preprocessing issues.
  - Z-score change requires normative data matched for age, sex, and scanner
    model; scanner upgrades or protocol changes reset the normative baseline
    and may require re-calibration of the normative distribution.
  - For clinical trials, define the primary endpoint atrophy measure (whole
    brain, hippocampus, or thalamus) and the analysis window (12 or 24 months)
    before unblinding; post-hoc ROI selection inflates false-positive rates.
  - Minimum inter-scan interval for detecting statistically significant
    whole-brain atrophy at ≥ 80 % power (α = 0.05) in MS is typically 12
    months at N ≥ 40 per group using Jacobian methods; shorter intervals or
    smaller N require a priori power calculation.
  - Report percentage change alongside absolute volume change; absolute values
    depend on head size (intracranial volume normalisation is recommended).

Data requirements
-----------------
  - T1_BL       = "data/sub01_T1_BL.nii.gz"              # baseline T1 map (ms)
  - T1_FU       = "data/sub01_T1_FU12M.nii.gz"           # follow-up T1 map (ms)
  - WARP        = "data/sub01_BL_to_FU_warp.nii.gz"      # (x,y,z,3) warp in mm
  - NORM_MEAN   = "data/ctrl_T1_change_mean.nii.gz"      # normative mean ΔT1
  - NORM_STD    = "data/ctrl_T1_change_std.nii.gz"       # normative std ΔT1
  - ATLAS_MASKS = {hippocampus, thalamus, cortex}         # binary ROI masks
  - INTERVAL_DAYS = 365                                   # days between scans
  - OUTDIR      = "./longitudinal/"

Expected outputs
----------------
  longitudinal/
    sub01_pct_change_map.nii.gz      — percent T1 change map (%)
    sub01_abs_change_map.nii.gz      — absolute T1 change map (ms)
    sub01_zscore_change_map.nii.gz   — Z-score change map
    sub01_jacobian_map.nii.gz        — log-Jacobian determinant map
    sub01_longitudinal_roi_summary.csv — per-ROI change statistics
    cohort_atrophy_summary.csv       — group-level summary (multi-subject loop)
    cohort_zscore_distributions.png  — Z-score violin plots per ROI
"""

from __future__ import annotations

import logging
import os
import numpy as np
import matplotlib.pyplot as plt

from mri_suite.analysis.longitudinal import (
    compute_percent_change,
    compute_zscore_change,
    compute_annualised_rate,
    compute_jacobian_determinant,
    longitudinal_roi_summary,
    LongitudinalResult,
)

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths — replace with real files
# ─────────────────────────────────────────────────────────────────────────────

T1_BL   = "data/sub01_T1_BL.nii.gz"
T1_FU   = "data/sub01_T1_FU12M.nii.gz"
WARP    = "data/sub01_BL_to_FU_warp.nii.gz"      # (x, y, z, 3) displacement (mm)
NORM_MEAN  = "data/ctrl_T1_change_mean.nii.gz"   # normative mean ΔT1
NORM_STD   = "data/ctrl_T1_change_std.nii.gz"    # normative std ΔT1

ATLAS_MASKS = {
    "hippocampus": "data/hipp_mask.nii.gz",
    "thalamus":    "data/thal_mask.nii.gz",
    "cortex":      "data/cortex_mask.nii.gz",
}

BRAIN_MASK     = "data/sub01_brain_mask.nii.gz"
INTERVAL_DAYS  = 365    # 12-month follow-up
SUBJECT_ID     = "sub01"
OUTDIR         = "./longitudinal/"

os.makedirs(OUTDIR, exist_ok=True)

interval_yr = INTERVAL_DAYS / 365.25   # fractional years


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load baseline and follow-up T1 maps
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. Load baseline and follow-up T1 maps")
print("=" * 60)

import ants

t1_bl_img = ants.image_read(T1_BL)
t1_fu_img = ants.image_read(T1_FU)

t1_bl = t1_bl_img.numpy()       # (x, y, z) baseline T1 in ms
t1_fu = t1_fu_img.numpy()       # (x, y, z) follow-up T1 in ms

brain_mask = ants.image_read(BRAIN_MASK).numpy().astype(bool)

warp_img = ants.image_read(WARP)
warp_arr = warp_img.numpy()      # (x, y, z, 3) displacement field in mm

norm_mean_arr = ants.image_read(NORM_MEAN).numpy()  # normative mean ΔT1 (ms)
norm_std_arr  = ants.image_read(NORM_STD).numpy()   # normative SD  ΔT1 (ms)

print(f"\n  T1 baseline:  shape={t1_bl.shape}  dtype={t1_bl.dtype}")
print(f"  T1 follow-up: shape={t1_fu.shape}  dtype={t1_fu.dtype}")
print(f"  Warp field:   shape={warp_arr.shape} dtype={warp_arr.dtype}")
print(f"  Brain voxels: {brain_mask.sum()}")
print(f"  Interval:     {INTERVAL_DAYS} days ({interval_yr:.3f} years)")

# Quick sanity check — T1 ranges
print(f"\n  T1 baseline  (brain): {t1_bl[brain_mask].mean():.0f} ± "
      f"{t1_bl[brain_mask].std():.0f} ms  "
      f"[min={t1_bl[brain_mask].min():.0f}  max={t1_bl[brain_mask].max():.0f}]")
print(f"  T1 follow-up (brain): {t1_fu[brain_mask].mean():.0f} ± "
      f"{t1_fu[brain_mask].std():.0f} ms  "
      f"[min={t1_fu[brain_mask].min():.0f}  max={t1_fu[brain_mask].max():.0f}]")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Percent change map and absolute change map
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. Percent change and absolute change maps")
print("=" * 60)

# compute_percent_change: pct_change(x) = 100 * (FU - BL) / BL
# Positive values → T1 increased (potential atrophy, oedema, lesion evolution)
# Negative values → T1 decreased (e.g., MS lesion remission, normal variation)

# (Implemented as 100 * (FU - BL) / (|BL| + epsilon) to avoid 0-division in
#  background voxels — only interpret values inside the brain mask.)

pct_result  = compute_percent_change(t1_bl, t1_fu, mask=brain_mask)
pct_map     = pct_result["pct_change"]        # (x, y, z), %
abs_map     = pct_result["abs_change"]        # (x, y, z), ms  (FU − BL)

pct_brain   = pct_map[brain_mask]
abs_brain   = abs_map[brain_mask]

print(f"\n  Percent change (brain voxels):")
print(f"    Mean:    {pct_brain.mean():.2f} %    std: {pct_brain.std():.2f} %")
print(f"    Median:  {np.median(pct_brain):.2f} %")
print(f"    Voxels with |ΔT1%| > 5 %: {(np.abs(pct_brain) > 5).sum()}"
      f"  (candidate atrophy/lesion voxels)")
print(f"    Voxels with ΔT1% > +10 %: {(pct_brain > 10).sum()}"
      f"  (large T1 increase — possible new/expanding lesions)")

print(f"    Brain mean T1: BL {pct_result['baseline_mean']:.1f} ms → "
      f"FU {pct_result['followup_mean']:.1f} ms")

print(f"\n  Absolute change (brain voxels):")
print(f"    Mean:   {abs_brain.mean():.1f} ms    std: {abs_brain.std():.1f} ms")
print(f"    Median: {np.median(abs_brain):.1f} ms")

# Save maps
for arr, tag in [
    (pct_map.astype(np.float32), "pct_change"),
    (abs_map.astype(np.float32), "abs_change"),
]:
    out_img = ants.from_numpy(
        arr,
        origin    = t1_bl_img.origin[:3],
        spacing   = t1_bl_img.spacing[:3],
        direction = t1_bl_img.direction[:3, :3],
    )
    out_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_{tag}_map.nii.gz")
    ants.image_write(out_img, out_path)
    print(f"\n  Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Annualised rate of T1 change
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. Annualised rate of T1 change")
print("=" * 60)

# compute_annualised_rate takes the BL and FU maps plus the interval in days:
#   annual_rate     = (FU − BL) / interval_years            (ms/year)
#   annual_rate_pct = annual_rate / (|BL| + epsilon) × 100  (%/year)
# The volumetric (mm³/year) atrophy rate needs the Jacobian determinant and
# is computed in section 5.

voxel_vol_mm3 = float(np.prod(t1_bl_img.spacing[:3]))

annualised = compute_annualised_rate(
    t1_bl,
    t1_fu,
    interval_days = INTERVAL_DAYS,
    mask          = brain_mask,     # accepted but currently unused
)

rate_brain     = annualised["annual_rate"][brain_mask]
rate_pct_brain = annualised["annual_rate_pct"][brain_mask]

print(f"\n  Interval: {annualised['interval_years']:.3f} years")
print(f"\n  Annualised T1 change rate (brain):")
print(f"    Mean:    {rate_brain.mean():.2f} ms/year")
print(f"    Median:  {np.median(rate_brain):.2f} ms/year")
print(f"    Mean:    {rate_pct_brain.mean():.3f} %/year of baseline T1")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Z-score change relative to normative controls
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. Z-score change relative to healthy controls")
print("=" * 60)

# Z(x) = (ΔT1(x) - μ_ctrl(x)) / σ_ctrl(x)
# |Z| > 1.96 → exceeds 95 % of healthy-control range (p < 0.05, uncorrected)
# |Z| > 3.09 → exceeds 99.9 % (p < 0.001) — highly abnormal change
# Voxels outside the mask, or with normative SD = 0, get Z = 0.  The
# returned abnormal_mask flags |Z| > 2.

zscore_result = compute_zscore_change(
    change_map     = abs_map,
    normative_mean = norm_mean_arr,
    normative_std  = norm_std_arr,
    mask           = brain_mask,
)

z_map   = zscore_result["z_map"]       # (x, y, z)
z_brain = z_map[brain_mask]

print(f"\n  Z-score change map stats (brain voxels):")
print(f"    Mean Z:      {zscore_result['mean_z_in_mask']:.3f}")
print(f"    Median Z:    {np.median(z_brain):.3f}")
print(f"    Std Z:       {z_brain.std():.3f}  (≈1.0 expected if patient ≈ controls)")
print(f"    Voxels |Z| > 1.96: {(np.abs(z_brain) > 1.96).sum()}"
      f"  ({100*(np.abs(z_brain)>1.96).mean():.1f} % of brain)")
print(f"    Voxels Z > +3:     {(z_brain > 3).sum()}"
      f"  (abnormal T1 increase — lesion or atrophy)")
print(f"    Voxels Z < −3:     {(z_brain < -3).sum()}"
      f"  (abnormal T1 decrease — tissue recovery?)")
print(f"    abnormal_mask (|Z| > 2): {zscore_result['abnormal_mask'].sum()} voxels")

z_out = os.path.join(OUTDIR, f"{SUBJECT_ID}_zscore_change_map.nii.gz")
ants.image_write(
    ants.from_numpy(
        z_map.astype(np.float32),
        origin    = t1_bl_img.origin[:3],
        spacing   = t1_bl_img.spacing[:3],
        direction = t1_bl_img.direction[:3, :3],
    ),
    z_out,
)
print(f"\n  Z-score map saved: {z_out}")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Jacobian determinant from ANTs warp field
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. Jacobian determinant (local volume change)")
print("=" * 60)

# The warp field w(x) maps each voxel from BL to FU space.
# The Jacobian matrix at voxel x:  J_ij = δw_i/δx_j  (finite differences)
# det(J) encodes volumetric change:
#   log(det(J)) > 0  → local expansion
#   log(det(J)) < 0  → local compression (atrophy)
#
# ANTs convention: the displacement field is in mm; the Jacobian
# det(I + ∂u/∂x) is computed in physical (mm) coordinates using the voxel
# spacing.  The whole grid is processed; restrict to the brain afterwards.

jac_result  = compute_jacobian_determinant(
    warp_arr,                                # (x, y, z, 3) displacement in mm
    voxel_size_mm = tuple(t1_bl_img.spacing[:3]),
)

log_jac_map = jac_result["log_jacobian"]   # (x, y, z); log|J|, 0 where J ≤ 0
det_jac_map = jac_result["jacobian"]       # (x, y, z)

log_jac_brain = log_jac_map[brain_mask]
det_jac_brain = det_jac_map[brain_mask]

print(f"\n  Jacobian determinant stats (brain voxels):")
print(f"    Mean det(J):       {det_jac_brain.mean():.4f}")
print(f"    Median det(J):     {np.median(det_jac_brain):.4f}")
print(f"    Voxels det < 1 (atrophy): {(det_jac_brain < 1.0).sum()}"
      f"  ({100*(det_jac_brain<1.0).mean():.1f} %)")
print(f"    Voxels det > 1 (growth):  {(det_jac_brain > 1.0).sum()}"
      f"  ({100*(det_jac_brain>1.0).mean():.1f} %)")
print(f"    Folded voxels (det ≤ 0):  {jac_result['fold_mask'][brain_mask].sum()}")

# Annualised atrophy rate from Jacobian
median_det = float(np.median(det_jac_brain))
jac_atrophy_pct_yr = (1.0 - median_det) * 100 / interval_yr
print(f"\n  Jacobian-based whole-brain atrophy rate:")
print(f"    Median det(J):     {median_det:.4f}")
print(f"    Atrophy rate:      {jac_atrophy_pct_yr:.3f} %/year")
print(f"    (MS expected range: ~1–2 %/year;  normal ageing: ~0.2–0.5 %/year)")

# Volumetric interpretation:
#   volume_change_vox (mm³) = (det_J − 1) × voxel_vol_mm3
#   annualised_volume_change (mm³/year) = Σ volume_change_vox / interval_yr
bl_brain_vol_mm3   = brain_mask.sum() * voxel_vol_mm3
vol_rate_mm3_yr    = float(((det_jac_brain - 1.0) * voxel_vol_mm3).sum()) / interval_yr
print(f"\n  Annualised volume change rate (whole brain):")
print(f"    Voxel volume:      {voxel_vol_mm3:.4f} mm³")
print(f"    Total:             {vol_rate_mm3_yr:.1f} mm³/year")
print(f"    As % of BL volume: {vol_rate_mm3_yr / bl_brain_vol_mm3 * 100:.3f} %/year")

jac_out = os.path.join(OUTDIR, f"{SUBJECT_ID}_jacobian_map.nii.gz")
ants.image_write(
    ants.from_numpy(
        log_jac_map.astype(np.float32),
        origin    = t1_bl_img.origin[:3],
        spacing   = t1_bl_img.spacing[:3],
        direction = t1_bl_img.direction[:3, :3],
    ),
    jac_out,
)
print(f"\n  Log-Jacobian map saved: {jac_out}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  ROI summary: hippocampus, thalamus, cortex
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. ROI summary — hippocampus, thalamus, cortex")
print("=" * 60)

# longitudinal_roi_summary returns one dict per ROI (list order = input
# order) with: roi, baseline_mean, followup_mean, abs_change (ms),
# pct_change (% of ROI-mean BL) and annual_rate (ms/year).
# Per-ROI voxel count, mean Z and mean det(J) are not part of the summary;
# they are added below from the maps computed in sections 4–5.
#
# ROI-level averaging reduces the influence of single-voxel outliers and
# is the recommended approach for clinical biomarker derivation.

roi_masks_loaded = {
    name: ants.image_read(path).numpy().astype(bool)
    for name, path in ATLAS_MASKS.items()
}

roi_summary = longitudinal_roi_summary(
    baseline_map  = t1_bl,
    followup_map  = t1_fu,
    roi_masks     = roi_masks_loaded,
    interval_days = INTERVAL_DAYS,
)

# Augment each ROI row with map-derived statistics
for stats in roi_summary:
    m = roi_masks_loaded[stats["roi"]]
    stats["n_voxels"]          = int(m.sum())
    stats["z_score_mean"]      = float(z_map[m].mean()) if m.any() else float("nan")
    stats["jacobian_mean"]     = float(det_jac_map[m].mean()) if m.any() else float("nan")
    stats["annual_rate_pct_yr"] = stats["pct_change"] / interval_yr

print(f"\n  {'ROI':<16}  {'N vox':>6}  {'BL T1 (ms)':>10}  "
      f"{'ΔT1 (ms)':>9}  {'ΔT1%':>6}  {'Z':>6}  "
      f"{'det(J)':>7}  {'Rate%/yr':>9}")
print(f"  {'-'*16}  {'-'*6}  {'-'*10}  {'-'*9}  {'-'*6}  {'-'*6}  "
      f"{'-'*7}  {'-'*9}")

for stats in roi_summary:
    print(f"  {stats['roi']:<16}  {stats['n_voxels']:>6}  "
          f"{stats['baseline_mean']:>10.1f}  "
          f"{stats['abs_change']:>+9.1f}  "
          f"{stats['pct_change']:>+6.2f}  "
          f"{stats['z_score_mean']:>+6.2f}  "
          f"{stats['jacobian_mean']:>7.4f}  "
          f"{stats['annual_rate_pct_yr']:>+9.3f}")

print(f"\n  Clinical note:")
print(f"    Hippocampus atrophy > 2 %/year in MS may indicate accelerated loss;")
print(f"    combined with Z > 2 it is likely pathological vs. ageing.")
print(f"    Thalamic Z > 2 + atrophy rate > 1.5 %/year correlates with EDSS")
print(f"    worsening in MS trials (Bergsland et al. 2018).")

# Write ROI summary CSV
import csv
roi_csv_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_longitudinal_roi_summary.csv")
fieldnames = (["roi", "n_voxels", "baseline_mean", "followup_mean",
               "abs_change", "pct_change", "annual_rate", "z_score_mean",
               "jacobian_mean", "annual_rate_pct_yr"])
with open(roi_csv_path, "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=fieldnames)
    writer.writeheader()
    for stats in roi_summary:
        writer.writerow({k: stats.get(k, "") for k in fieldnames})
print(f"\n  ROI summary CSV saved: {roi_csv_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  LongitudinalResult dataclass assembly
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. LongitudinalResult dataclass assembly")
print("=" * 60)

# LongitudinalResult is a plain dataclass bundling the percent-change map,
# optional Z and Jacobian maps, the ROI summary list and the interval.
# It has no export helpers; subject/session metadata and scalar summaries
# are kept alongside it in an ordinary dict (e.g. for a study CSV row).

result = LongitudinalResult(
    pct_change_map = pct_map.astype(np.float32),
    z_map          = z_map.astype(np.float32),
    jacobian_map   = det_jac_map.astype(np.float32),
    roi_summary    = roi_summary,
    interval_days  = INTERVAL_DAYS,
)

result_meta = {
    "subject_id":        SUBJECT_ID,
    "session_bl":        "BL",
    "session_fu":        "FU12M",
    "diagnosis":         "MS",
    "n_brain_voxels":    int(brain_mask.sum()),
    "median_det_jac":    float(median_det),
    "wb_atrophy_pct_yr": float(jac_atrophy_pct_yr),
}

print(f"\n  LongitudinalResult:")
print(f"    Subject:         {result_meta['subject_id']}")
print(f"    Sessions:        {result_meta['session_bl']}  →  {result_meta['session_fu']}")
print(f"    Interval:        {result.interval_days} days ({interval_yr:.3f} yr)")
print(f"    Maps:            pct_change {result.pct_change_map.shape}, "
      f"z {result.z_map.shape}, jacobian {result.jacobian_map.shape}")
print(f"    WB atrophy rate: {result_meta['wb_atrophy_pct_yr']:.3f} %/year")
print(f"    ROIs summarised: {[r['roi'] for r in result.roi_summary]}")

# Flat dict for a study CSV row: metadata + per-ROI scalars
flat_dict = dict(result_meta)
for r in result.roi_summary:
    flat_dict[f"{r['roi']}_pct_change"]  = r["pct_change"]
    flat_dict[f"{r['roi']}_annual_rate"] = r["annual_rate"]
print(f"\n  Flat summary — {len(flat_dict)} keys:")
for k, v in list(flat_dict.items())[:8]:
    print(f"    {k}: {v}")
print(f"    ...")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  Multi-subject cohort loop: group-level atrophy rates
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. Multi-subject cohort loop")
print("=" * 60)

# In a real study replace the simulated arrays with real loaded data.
# Parallelise with joblib.Parallel (n_jobs=N_CORES) for large cohorts.

cohort = [
    {"id": "sub01", "diagnosis": "MS",      "age": 38},
    {"id": "sub02", "diagnosis": "MS",      "age": 45},
    {"id": "sub03", "diagnosis": "healthy", "age": 40},
    {"id": "sub04", "diagnosis": "MS",      "age": 51},
    {"id": "sub05", "diagnosis": "healthy", "age": 44},
]

cohort_results = []
rng = np.random.default_rng(0)

for subj in cohort:
    sub_id = subj["id"]
    diag   = subj["diagnosis"]

    # ── Simulate atrophy rates plausible for each group ────────────────────
    if diag == "MS":
        wb_rate   = rng.normal(1.4, 0.4)     # ~1.4 ± 0.4 %/year
        hipp_rate = rng.normal(3.5, 1.0)
        thal_rate = rng.normal(1.8, 0.5)
        mean_z    = rng.normal(1.2, 0.6)
    else:
        wb_rate   = rng.normal(0.4, 0.15)    # ~0.4 ± 0.15 %/year
        hipp_rate = rng.normal(1.3, 0.4)
        thal_rate = rng.normal(0.5, 0.2)
        mean_z    = rng.normal(0.0, 0.8)

    cohort_results.append({
        "subject_id":        sub_id,
        "diagnosis":         diag,
        "age":               subj["age"],
        "wb_atrophy_pct_yr": float(wb_rate),
        "hipp_rate_pct_yr":  float(hipp_rate),
        "thal_rate_pct_yr":  float(thal_rate),
        "mean_z_brain":      float(mean_z),
    })

    print(f"  {sub_id} [{diag:<8}]  "
          f"WB: {wb_rate:+.2f} %/yr  "
          f"Hipp: {hipp_rate:+.2f} %/yr  "
          f"Thal: {thal_rate:+.2f} %/yr  "
          f"Z: {mean_z:+.2f}")

# Group-level summary
for diag in ["MS", "healthy"]:
    sub_rows = [r for r in cohort_results if r["diagnosis"] == diag]
    wb_rates   = [r["wb_atrophy_pct_yr"] for r in sub_rows]
    hipp_rates = [r["hipp_rate_pct_yr"] for r in sub_rows]
    print(f"\n  [{diag}]  N={len(sub_rows)}")
    print(f"    WB atrophy rate:       {np.mean(wb_rates):.2f} ± "
          f"{np.std(wb_rates):.2f} %/year")
    print(f"    Hippocampal rate:      {np.mean(hipp_rates):.2f} ± "
          f"{np.std(hipp_rates):.2f} %/year")

# Save cohort CSV
import csv
cohort_csv_path = os.path.join(OUTDIR, "cohort_atrophy_summary.csv")
with open(cohort_csv_path, "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=cohort_results[0].keys())
    writer.writeheader()
    writer.writerows(cohort_results)
print(f"\n  Cohort atrophy CSV saved: {cohort_csv_path}")

# Violin plot — Z-score distributions by diagnosis
fig_v, ax_v = plt.subplots(figsize=(6, 4))
for i, diag in enumerate(["healthy", "MS"]):
    z_vals = [r["mean_z_brain"] for r in cohort_results if r["diagnosis"] == diag]
    parts = ax_v.violinplot(z_vals, positions=[i], widths=0.5,
                            showmedians=True, showextrema=True)
    for pc in parts["bodies"]:
        pc.set_facecolor("#4C72B0" if diag == "healthy" else "#DD8452")
        pc.set_alpha(0.7)
    ax_v.scatter([i] * len(z_vals), z_vals, c="black", s=25, zorder=5)
ax_v.axhline(0, color="grey", lw=0.8, ls="--")
ax_v.axhline(2, color="red",  lw=0.8, ls="--", label="|Z|=2 threshold")
ax_v.set_xticks([0, 1])
ax_v.set_xticklabels(["Healthy", "MS"], fontsize=11)
ax_v.set_ylabel("Mean brain Z-score change", fontsize=10)
ax_v.set_title("Z-score change distributions by group", fontsize=11)
ax_v.legend(fontsize=8)
fig_v.tight_layout()
violin_path = os.path.join(OUTDIR, "cohort_zscore_distributions.png")
fig_v.savefig(violin_path, dpi=150)
plt.close(fig_v)
print(f"  Cohort violin figure saved: {violin_path}")

print(f"\nAll outputs written to: {OUTDIR}")
