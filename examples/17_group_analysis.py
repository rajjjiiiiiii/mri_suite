"""
Example 17 — Voxelwise Group Analysis (group_analysis.py)
==========================================================
Voxelwise and ROI-level statistical comparison of quantitative T1 maps
between a healthy control group and MS patients, with rigorous multiple-
comparison correction, non-parametric permutation testing, TFCE enhancement,
longitudinal paired-change analysis, and ROI-level group comparisons.

Pipeline stages
---------------
  1.  Load group T1 maps — controls (N=20) vs MS patients (N=20)
  2.  Voxelwise independent-samples (pooled-variance) t-test with Cohen's d
  3.  BH FDR correction + Bonferroni comparison
  4.  Max-T permutation test (N=1000 permutations) — FWER-corrected threshold
  5.  TFCE (Threshold-Free Cluster Enhancement) of the t-map
  6.  Paired change analysis — baseline vs 12-month follow-up
  7.  ROI group comparison (hippocampal T1: group effect, and group × session
      via the per-subject change)
  8.  GroupAnalysis class, NIfTI export and clinical summary report

Physics background
------------------
  Quantitative T1 (longitudinal relaxation time, ms) reflects tissue water
  content, myelin density, and iron concentration.  In multiple sclerosis,
  normal-appearing white matter (NAWM) exhibits elevated T1 compared to
  healthy controls, indicating diffuse microstructural damage beyond focal
  lesions (Filippi 2000).  Cortical T1 prolongation correlates with cortical
  demyelination and neurodegeneration (Weiskopf 2021).

  Voxelwise t-test (Student, pooled variance — as used by voxelwise_ttest):
    t = (μ₁ - μ₂) / [s_p · sqrt(1/n₁ + 1/n₂)]
    s_p² = [(n₁-1)s₁² + (n₂-1)s₂²] / (n₁ + n₂ - 2),   df = n₁ + n₂ - 2

  Cohen's d:
    d = (μ₁ - μ₂) / s_p
    |d| < 0.2 negligible, 0.2–0.5 small, 0.5–0.8 medium, > 0.8 large.

  BH FDR (Benjamini & Hochberg 1995): orders p-values p_(1) ≤ … ≤ p_(m) and
  rejects H_(i) if p_(i) ≤ (i/m) · q.  Controls the expected proportion of
  false discoveries at level q (``alpha`` argument, default 0.05).

  Max-T permutation (Nichols & Holmes 2002): under n_perms random group-label
  shuffles the maximum |t| over the mask is recorded, giving a null
  distribution of maxima.  Its 95th percentile is a single threshold that
  controls FWER at α=0.05; equivalently each voxel gets
    p_FWER(v) = (1 + #{perms: max_null ≥ |t_obs(v)|}) / (1 + n_perms).
  The test is two-sided by default (``alternative="greater"``/``"less"``
  record max t / max −t instead).

  TFCE (Smith & Nichols 2009):
    TFCE(p) = ∫₀^t h^H · e(h)^E dh   (default H=2, E=0.5)
  where e(h) is the spatial extent of the supra-threshold cluster at height h.
  TFCE combines cluster extent and peak height without an arbitrary cluster-
  forming threshold, conferring sensitivity advantages over both uncorrected
  peak-height and cluster-extent testing.

Analysis notes
--------------
  - Voxelwise analysis requires all maps to be registered to a common space
    (e.g. MNI152 1 mm) before calling these functions.
  - Mask the analysis to a brain or tissue mask to reduce the number of
    comparisons and stabilise FDR estimates.
  - N=1000 permutations is sufficient for α=0.05 (SE ≈ 0.007); use N≥5000
    for α=0.001 level testing.
  - TFCE is computationally intensive; chunk the volume or use GPU if N>10000
    voxels in the mask.
  - All voxelwise functions expect subject-stacked maps shaped (X, Y, Z, N)
    — subjects on the LAST axis.
  - Despite its name, ``roi_mixed_effects`` does not fit a random-effects
    model: it averages each subject's ``{param}_mean`` across sessions and
    runs a Welch t-test between the two groups.
"""

from __future__ import annotations

import glob
import logging
import zlib
import os
import numpy as np
import matplotlib.pyplot as plt

from mri_suite.analysis.group_analysis import (
    # Voxelwise statistics
    voxelwise_ttest,
    permutation_test,
    # Multiple-comparison correction
    fdr_correction,
    # TFCE
    tfce,
    # Longitudinal change
    voxelwise_paired_change,
    # ROI group comparison + effect-size labels
    roi_mixed_effects,
    effect_size_interpretation,
    # High-level pipeline class
    GroupAnalysis,
)
from mri_suite.clinical.study_summary import QuantSummary

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths — replace with real files
# ─────────────────────────────────────────────────────────────────────────────

# Directories containing per-subject T1 maps (MNI152 space, 2 mm isotropic)
CTRL_T1_DIR  = "data/controls/T1/"        # 20 NIfTI files
MS_T1_DIR    = "data/ms/T1/"              # 20 NIfTI files

# Brain mask (same grid as T1 maps)
BRAIN_MASK   = "data/group/MNI_brain_mask_2mm.nii.gz"

# Hippocampal ROI mask for mixed-effects analysis
HIPPO_MASK   = "data/group/MNI_hippocampus_bilateral_2mm.nii.gz"

OUTDIR       = "./group_stats/"
N_PERMS      = 1000   # permutation test iterations
FDR_Q        = 0.05   # BH FDR level

os.makedirs(OUTDIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load group T1 maps
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. Load group T1 maps (controls N=20, MS N=20)")
print("=" * 60)

import ants

brain_mask = ants.image_read(BRAIN_MASK).numpy().astype(bool)

def _load_group(directory: str, n_expected: int) -> np.ndarray:
    """Load all NIfTI T1 maps in *directory*; return (X, Y, Z, N) array."""
    paths = sorted(glob.glob(os.path.join(directory, "*.nii.gz")))
    if len(paths) == 0:
        # ── Simulate N=n_expected subjects when real data is absent ──
        rng = np.random.default_rng(zlib.crc32(str(directory).encode()))
        baseline_t1 = 800.0 if "control" in directory.lower() else 900.0
        return (rng.normal(baseline_t1, 80.0, (30, 30, 30, n_expected))
                .astype(np.float32))
    arrs = [ants.image_read(p).numpy().astype(np.float32) for p in paths]
    return np.stack(arrs, axis=-1)    # (X, Y, Z, N) — subjects last

ctrl_maps = _load_group(CTRL_T1_DIR, 20)   # (X, Y, Z, 20)
ms_maps   = _load_group(MS_T1_DIR,   20)   # (X, Y, Z, 20)

*vol_shape, n_ctrl = ctrl_maps.shape
n_ms               = ms_maps.shape[-1]

# Adapt brain mask to simulation volume if necessary
if brain_mask.shape != tuple(vol_shape):
    brain_mask = np.ones(vol_shape, dtype=bool)
    print(f"  [Note] Using all-voxels brain mask (simulation mode).")

n_vox = brain_mask.sum()

print(f"\n  Controls: N={n_ctrl}  volume shape: {vol_shape}")
print(f"  MS:       N={n_ms}    volume shape: {list(ms_maps.shape[:3])}")
print(f"  Brain mask voxels: {n_vox:,}")

# Group mean T1 (brain)
ctrl_mean_T1 = ctrl_maps[brain_mask].mean()      # (n_vox, N) → scalar
ms_mean_T1   = ms_maps[brain_mask].mean()
delta_T1     = ms_mean_T1 - ctrl_mean_T1

print(f"\n  Group mean T1 (brain ROI):")
print(f"    Controls:  {ctrl_mean_T1:.1f} ms  (std={ctrl_maps[brain_mask].std():.1f} ms)")
print(f"    MS:        {ms_mean_T1:.1f} ms  (std={ms_maps[brain_mask].std():.1f} ms)")
print(f"    Δ(MS-CTRL): {delta_T1:+.1f} ms  "
      f"({'T1 prolongation in MS — consistent with myelin/tissue damage' if delta_T1 > 0 else 'T1 shorter in MS'})")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Voxelwise Welch t-test with Cohen's d
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. Voxelwise t-test + Cohen's d")
print("=" * 60)

# voxelwise_ttest returns t-map, p-map, Cohen's d map and the df.
# The unpaired test uses the pooled-variance (Student) t-test, which assumes
# equal group variances; with balanced groups (N=20 vs 20) it is robust to
# moderate variance differences.  Statistics are group_a − group_b, so MS is
# passed first to make positive values mean "MS > CTRL".
#
# Cohen's d is computed per voxel using the pooled SD estimator:
#   d(v) = (μ_MS(v) - μ_CTRL(v)) / s_p(v)

ttest_out = voxelwise_ttest(
    ms_maps,                     # group_a: (X, Y, Z, N_a)
    ctrl_maps,                   # group_b: (X, Y, Z, N_b)
    brain_mask,
    paired      = False,
    alternative = "two-sided",
)

t_map   = ttest_out["t_map"]        # (X, Y, Z)
p_map   = ttest_out["p_map"]
d_map   = ttest_out["cohen_d_map"]  # signed Cohen's d (positive = MS > CTRL)

# Summary statistics across masked voxels
t_brain = t_map[brain_mask]
d_brain = d_map[brain_mask]

print(f"\n  t-map (brain):")
print(f"    Max t:    {t_brain.max():.3f}  Min t: {t_brain.min():.3f}")
print(f"    Voxels |t| > 3.5: {(np.abs(t_brain) > 3.5).sum():,}  "
      f"(df={ttest_out['df']:.0f})")

print(f"\n  Cohen's d (brain):")
print(f"    Mean |d|:    {np.abs(d_brain).mean():.4f}")
print(f"    Voxels |d| > 0.8 (large effect): {(np.abs(d_brain) > 0.8).sum():,}")
print(f"    Voxels d > 0 (MS > CTRL T1):     {(d_brain > 0).sum():,}  "
      f"({(d_brain > 0).sum()/n_vox*100:.1f}% of brain)")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  BH FDR correction and Bonferroni comparison
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. Multiple-comparison correction: FDR vs Bonferroni")
print("=" * 60)

# Benjamini–Hochberg FDR (controls expected proportion of false discoveries)
fdr_out = fdr_correction(p_map=p_map, mask=brain_mask, alpha=FDR_Q, method="bh")

# Bonferroni (controls FWER by scaling α by number of tests)
bonf_out    = fdr_correction(p_map=p_map, mask=brain_mask, alpha=0.05,
                             method="bonferroni")
bonf_thresh = bonf_out["threshold"]          # = 0.05 / n_vox

n_sig_fdr   = fdr_out["significant_mask"].sum()
n_sig_bonf  = bonf_out["significant_mask"].sum()
n_sig_unc   = (p_map[brain_mask] < 0.001).sum()

print(f"\n  Number of brain voxels tested: {n_vox:,}")
print(f"\n  Uncorrected p < 0.001:  {n_sig_unc:,}  ({n_sig_unc/n_vox*100:.2f}%)")
print(f"  BH FDR q={FDR_Q}:        {n_sig_fdr:,}  ({n_sig_fdr/n_vox*100:.2f}%)")
print(f"  Bonferroni α={bonf_thresh:.2e}: {n_sig_bonf:,}  "
      f"({n_sig_bonf/n_vox*100:.2f}%)")

print(f"\n  FDR adaptive threshold:  p ≤ {fdr_out['threshold']:.6f}")
print(f"  FDR is less conservative than Bonferroni: "
      f"{'Yes' if n_sig_fdr >= n_sig_bonf else 'No (unusual — check data)'}")
print(f"\n  BH FDR is recommended for exploratory voxelwise analyses where some")
print(f"  false positives are acceptable; Bonferroni is preferred for targeted")
print(f"  a-priori ROI hypotheses requiring strict FWER control.")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Max-T permutation test (FWER-corrected)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print(f"4. Max-T permutation test (N={N_PERMS} permutations, FWER α=0.05)")
print("=" * 60)

# Under H₀ the group labels are exchangeable.  Each permutation shuffles
# the N1+N2 = 40 subject labels and recomputes the voxelwise (pooled-variance)
# t-statistic.  The null distribution of the max |t| across voxels is
# returned as perm_out["max_null_distribution"]; its 95th percentile is a
# single threshold controlling FWER at α=0.05.  The test is two-sided
# (alternative="two-sided", the default), so it detects MS ≠ CTRL in either
# direction; pass alternative="greater" for the one-sided MS > CTRL test.
#
# Returned maps:
#   p_fwer / p_perm     — max-T FWER-corrected p-values (identical)
#   p_uncorrected       — per-voxel permutation p-values (no correction)
#   significant_mask    — p_fwer < alpha

print(f"\n  Running {N_PERMS} permutations — may take several minutes ...")
perm_out = permutation_test(
    ms_maps,                     # group_a
    ctrl_maps,                   # group_b
    brain_mask,
    n_perms = N_PERMS,
    seed    = 42,
    stat    = "t",
    alternative = "two-sided",
    alpha   = 0.05,
)

max_null      = perm_out["max_null_distribution"]   # (n_perms,) max |t|
t_thresh_fwer = float(np.percentile(max_null, 95))  # 95th pctile of max-|t| null
n_sig_perm    = int(perm_out["significant_mask"][brain_mask].sum())
t_obs_brain   = perm_out["t_obs"][brain_mask]
p_fwer_brain  = perm_out["p_fwer"][brain_mask]
n_unc_perm    = int((perm_out["p_uncorrected"][brain_mask] < 0.05).sum())

print(f"\n  Max-|T| null distribution (N={N_PERMS} perms):")
print(f"    5th  percentile: {np.percentile(max_null, 5):.3f}")
print(f"    95th percentile: {t_thresh_fwer:.3f}  ← FWER-corrected |t| threshold")
print(f"    99th percentile: {np.percentile(max_null, 99):.3f}")
print(f"\n  Observed max |t| in brain: {np.abs(t_obs_brain).max():.3f}")
print(f"  Significant voxels (FWER p < 0.05): {n_sig_perm:,}  "
      f"({n_sig_perm/n_vox*100:.2f}%)")
print(f"  Min FWER-corrected p: {p_fwer_brain.min():.4f}  "
      f"(floor = 1/(1+N) = {1/(1+N_PERMS):.4f})")
print(f"  Uncorrected permutation p < 0.05: {n_unc_perm:,} voxels")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  TFCE enhancement of the permutation t-map
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. TFCE — Threshold-Free Cluster Enhancement")
print("=" * 60)

# TFCE integrates spatial support over a range of thresholds, rewarding
# voxels that belong to large, tall clusters.  Combined with permutation
# testing it provides valid FWER correction without an arbitrary cluster-
# forming threshold.
#
# TFCE(p) = ∫₀^{t(p)} e(h)^E · h^H dh   (default: E=0.5, H=2)
# Integration is approximated by discrete steps Δh.  Only positive t-values
# are scored (MS > CTRL here); pass -t_map to score the opposite tail.
#
# mri_suite's tfce() returns the TFCE score map only.  permutation_test()
# does not build a TFCE null distribution, so TFCE-based FWER thresholds are
# not available from the library; the map is reported descriptively.

tfce_map = tfce(
    t_map,
    brain_mask,
    E  = 0.5,
    H  = 2.0,
    dh = 0.1,    # step size for numerical integration of t
)                # → np.ndarray (X, Y, Z)

tfce_brain = tfce_map[brain_mask]

print(f"\n  TFCE map (brain):")
print(f"    Mean:  {tfce_brain.mean():.3f}")
print(f"    Max:   {tfce_brain.max():.3f}")
print(f"    Min:   {tfce_brain.min():.3f}")
print(f"    Voxels with TFCE > 0: {(tfce_brain > 0).sum():,}")
print(f"\n  TFCE typically detects more voxels than max-T when the true effect")
print(f"  is spatially extended (e.g. NAWM T1 changes in MS); FWER control")
print(f"  requires a permutation null of max-TFCE (Smith 2009).")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Paired change analysis — baseline vs 12-month follow-up
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. Paired change analysis — BL vs 12-month FU (MS cohort)")
print("=" * 60)

# Paired t-test: tests H₀: mean(FU_i - BL_i) = 0 at every voxel (two-sided).
# This is equivalent to a one-sample t-test on the difference maps.
#
# The effect of within-subject correlation is automatically handled by the
# paired design (difference maps have no group covariance structure).

# Simulate 12-month follow-up T1 maps (slight increase over baseline):
rng_fu = np.random.default_rng(99)
ms_fu_maps = (ms_maps
              + rng_fu.normal(25.0, 15.0, ms_maps.shape).astype(np.float32))

change_out = voxelwise_paired_change(
    baseline     = ms_maps,     # (X, Y, Z, N)
    followup     = ms_fu_maps,  # (X, Y, Z, N)
    mask         = brain_mask,
)

delta_map   = change_out["mean_change_map"]  # mean(FU - BL) per voxel
t_change    = change_out["t_map"]
p_change    = change_out["p_map"]

# FDR correct the longitudinal change map
fdr_change = fdr_correction(p_map=p_change, mask=brain_mask, alpha=FDR_Q)

print(f"\n  T1 change BL → FU12 (brain):")
print(f"    Mean ΔT1:  {delta_map[brain_mask].mean():+.2f} ms  "
      f"(positive = T1 increasing, i.e. worsening microstructure)")
print(f"    Std  ΔT1:  {delta_map[brain_mask].std():.2f} ms")
print(f"    Max  ΔT1:  {delta_map[brain_mask].max():+.2f} ms")
print(f"    Min  ΔT1:  {delta_map[brain_mask].min():+.2f} ms")
print(f"\n  Paired t-map:")
print(f"    Max |t|:  {np.abs(t_change[brain_mask]).max():.3f}")
print(f"    Significant voxels (FDR q={FDR_Q}): "
      f"{fdr_change['significant_mask'].sum():,}")
print(f"\n  Clinical note: progressive T1 increase in NAWM over 12 months")
print(f"  correlates with EDSS worsening and is a candidate endpoint for")
print(f"  neuroprotection trials (Weiskopf 2021, Tofts 2003).")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  ROI linear mixed-effects model (hippocampal T1, group × session)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. ROI group comparison — hippocampal T1, group and group × session")
print("=" * 60)

# The full mixed-effects model would be:
#   T1_ijk = β₀ + β₁ · Group_i + β₂ · Session_j + β₃ · (Group×Session)_ij
#            + u_i + ε_ijk
#
# mri_suite's roi_mixed_effects() does NOT fit this model.  It averages each
# subject's "{param}_mean" over sessions and runs a Welch t-test between the
# two groups (beta = later-sorted group − first-sorted group, here ms − control).
# Two calls cover the key questions:
#   (a) Group main effect  — param = per-session hippocampal T1
#   (b) Group × Session    — param = per-subject change FU12 − BL; with two
#       sessions, the group difference in change equals the interaction β₃.

# Load hippocampal mask (or simulate with a sub-region of brain mask)
try:
    hippo_mask = ants.image_read(HIPPO_MASK).numpy().astype(bool)
    if hippo_mask.shape != tuple(vol_shape):
        raise ValueError("Shape mismatch")
except Exception:
    # Simulate: use a small central ROI
    ctr = [v // 2 for v in vol_shape]
    hippo_mask = np.zeros(vol_shape, dtype=bool)
    r = max(3, vol_shape[0] // 6)
    hippo_mask[ctr[0]-r:ctr[0]+r, ctr[1]-r:ctr[1]+r, ctr[2]-r:ctr[2]+r] = True
    hippo_mask &= brain_mask
    print(f"  [Note] Simulated hippocampal ROI ({hippo_mask.sum()} voxels).")

# Build data rows in QuantSummary.rows format: one row per subject × session
# with a "{param}_mean" column, plus one change row per subject.
records        = []   # hippo_T1_mean per session
change_records = []   # hippo_dT1_mean = FU12 − BL per subject
for i in range(n_ctrl):
    arr_bl = ctrl_maps[..., i]
    # Simulate 12-month follow-up for controls (minimal change)
    rng_c = np.random.default_rng(i)
    arr_fu = arr_bl + rng_c.normal(5.0, 10.0, arr_bl.shape).astype(np.float32)
    bl, fu = float(arr_bl[hippo_mask].mean()), float(arr_fu[hippo_mask].mean())
    records.append({"subject_id": f"ctrl{i:02d}", "group": "control",
                    "session_id": "BL",   "hippo_T1_mean": bl})
    records.append({"subject_id": f"ctrl{i:02d}", "group": "control",
                    "session_id": "FU12", "hippo_T1_mean": fu})
    change_records.append({"subject_id": f"ctrl{i:02d}", "group": "control",
                           "session_id": "FU12-BL", "hippo_dT1_mean": fu - bl})

for i in range(n_ms):
    arr_bl = ms_maps[..., i]
    arr_fu = ms_fu_maps[..., i]
    bl, fu = float(arr_bl[hippo_mask].mean()), float(arr_fu[hippo_mask].mean())
    records.append({"subject_id": f"ms{i:02d}", "group": "ms",
                    "session_id": "BL",   "hippo_T1_mean": bl})
    records.append({"subject_id": f"ms{i:02d}", "group": "ms",
                    "session_id": "FU12", "hippo_T1_mean": fu})
    change_records.append({"subject_id": f"ms{i:02d}", "group": "ms",
                           "session_id": "FU12-BL", "hippo_dT1_mean": fu - bl})

group_out = roi_mixed_effects(records,        param="hippo_T1")
inter_out = roi_mixed_effects(change_records, param="hippo_dT1")

def _stars(p: float) -> str:
    return "***" if p < 0.001 else ("**" if p < 0.01
                                    else ("*" if p < 0.05 else "ns"))

print(f"\n  Per-subject means, Welch t-test (ms − control):")
for effect, out in [("group (mean over sessions)", group_out),
                    ("group × session (ΔT1)",      inter_out)]:
    print(f"    {effect:<27s}: β={out['beta']:+7.2f} ms  SE={out['se']:.2f}  "
          f"t={out['t']:+.3f}  p={out['p']:.4f} {_stars(out['p'])}  "
          f"d={out['cohen_d']:+.2f} ({out['effect_size_interpretation']})")
print(f"    N: control={group_out['n_group0']}  ms={group_out['n_group1']}")
print(f"  (Random-effect variances / ICC are not estimated by roi_mixed_effects.)")

gi_b   = inter_out["beta"]
gi_p   = inter_out["p"]
print(f"\n  Group × Session interaction: β={gi_b:+.2f} ms  p={gi_p:.4f}")
print(f"  Interpretation: {'MS patients show significantly faster hippocampal T1' if gi_p < 0.05 else 'No significant differential change between groups'}")
print(f"  increase over 12 months (consistent with accelerated neurodegeneration)."
      if gi_p < 0.05 else "")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  Effect-size interpretation and clinical report
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. GroupAnalysis class, NIfTI export and clinical summary report")
print("=" * 60)

# The GroupAnalysis class stores named groups against one mask and wraps
# the t-test (run_ttest) and permutation test (run_permutation).
# write_results() saves the most recent t-test's t_map / p_map as NIfTI
# (requires ANTs); pass a reference image so the maps keep its geometry.
# FDR, TFCE, paired change and ROI tests remain separate functions.

ga = GroupAnalysis(mask=brain_mask, n_perms=N_PERMS)
ga.add_group("MS",       ms_maps)
ga.add_group("Controls", ctrl_maps)
ga_ttest = ga.run_ttest("MS", "Controls")     # same as section 2

ref_geom = BRAIN_MASK if os.path.exists(BRAIN_MASK) else None
nifti_paths = ga.write_results(OUTDIR, geometry=ref_geom)

mean_d = float(d_map[brain_mask].mean())

print(f"\n  === Clinical Group Analysis Report ===")
print(f"\n  Study:        MS patients vs healthy controls")
print(f"  N (controls): {n_ctrl}   N (MS): {n_ms}")
print(f"  Outcome:      Whole-brain T1 map (2mm MNI space)")
print(f"\n  Key findings:")
print(f"    Mean brain T1 — Controls: {ctrl_mean_T1:.1f} ms,"
      f"  MS: {ms_mean_T1:.1f} ms  (ΔT1 = {delta_T1:+.1f} ms)")
print(f"    Significant voxels (BH FDR q={FDR_Q}):       {n_sig_fdr:,}")
print(f"    Significant voxels (FWER permutation):  {n_sig_perm:,}")
print(f"    Mean Cohen's d in brain: {mean_d:+.2f} "
      f"({effect_size_interpretation(mean_d)})")
print(f"\n  Longitudinal change (MS, BL→FU12):")
print(f"    Mean ΔT1: {delta_map[brain_mask].mean():+.2f} ms")
print(f"    Significant voxels (FDR): {fdr_change['significant_mask'].sum():,}")
print(f"\n  Hippocampal ROI (per-subject Welch test):")
print(f"    Group × Session: β={gi_b:+.2f} ms  p={gi_p:.4f}")
print(f"\n  Recommendation: whole-brain T1 prolongation in MS NAWM and progressive")
print(f"  hippocampal T1 increase over 12 months are robust imaging biomarkers")
print(f"  suitable as secondary endpoints in neuroprotection clinical trials.")
print(f"\n  t-map saved to: {nifti_paths['t_map']}")
print(f"  p-map saved to: {nifti_paths['p_map']}")


# ─────────────────────────────────────────────────────────────────────────────
# QuantSummary integration
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("QuantSummary — group-level statistics")
print("=" * 60)

qs = QuantSummary()

# One row per group summarising the group-mean T1 map over the brain mask.
# QuantSummary has no group-specific method; add_maps() with the group label
# as the row ID does the job.
for grp_label, grp_maps in [("control", ctrl_maps), ("ms", ms_maps)]:
    qs.add_maps(
        maps       = {"t1": grp_maps.mean(axis=-1)},
        roi_mask   = brain_mask,
        subject_id = f"group_{grp_label}",
        roi_label  = "brain",
        extra_cols = {"group": grp_label, "n_subjects": grp_maps.shape[-1],
                      "modality": "T1_map_ms", "space": "MNI152_2mm"},
    )

qs_csv = qs.write(os.path.join(OUTDIR, "group_t1_summary.csv"))
print(f"\n  QuantSummary CSV: {qs_csv}")


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation — group mean T1 difference map
# ─────────────────────────────────────────────────────────────────────────────

diff_map   = ms_maps.mean(axis=-1) - ctrl_maps.mean(axis=-1)
mid_z      = vol_shape[2] // 2

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

titles   = ["Controls — mean T1", "MS — mean T1", "MS − Controls (ΔT1)"]
maps_vis = [ctrl_maps.mean(axis=-1), ms_maps.mean(axis=-1), diff_map]
cmaps    = ["gray", "gray", "RdBu_r"]
vlims    = [(600, 1200), (600, 1200), (-200, 200)]

for ax, title, arr, cmap, vl in zip(axes, titles, maps_vis, cmaps, vlims):
    im = ax.imshow(arr[:, :, mid_z].T, cmap=cmap,
                   vmin=vl[0], vmax=vl[1], origin="lower", aspect="equal")
    plt.colorbar(im, ax=ax, label="T1 (ms)" if "Δ" not in title else "ΔT1 (ms)")
    ax.set_title(title, fontsize=10)
    ax.axis("off")

fig.suptitle("Group T1 Comparison — MS vs Controls", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "group_T1_comparison.png"), dpi=150)
plt.close(fig)
print(f"\n  Group comparison figure saved.")


# ─────────────────────────────────────────────────────────────────────────────
# Multi-subject cohort loop skeleton
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("Multi-subject cohort loop skeleton")
print("=" * 60)

# In a real pipeline the per-subject T1 maps would be read from BIDS
# derivatives and stacked here before calling GroupAnalysis.  The per-subject
# QuantSummary rows can be fed straight into roi_mixed_effects().

cohort_meta = [
    {"id": f"ctrl{i:02d}", "group": "control",
     "t1_path": f"data/controls/T1/ctrl{i:02d}_T1.nii.gz"} for i in range(20)
] + [
    {"id": f"ms{i:02d}",   "group": "ms",
     "t1_path": f"data/ms/T1/ms{i:02d}_T1.nii.gz"}        for i in range(20)
]

print(f"  Cohort: {len(cohort_meta)} subjects  "
      f"({sum(s['group']=='control' for s in cohort_meta)} controls, "
      f"{sum(s['group']=='ms' for s in cohort_meta)} MS)")

cohort_qs = QuantSummary()
for subj in cohort_meta:
    # ── In practice: load real T1 map ──
    # t1_arr_i = ants.image_read(subj['t1_path']).numpy().astype(np.float32)
    rng_s = np.random.default_rng(zlib.crc32(str(subj["id"]).encode()))
    t1_arr_i = rng_s.normal(820.0 if subj["group"] == "control" else 920.0,
                            70.0, vol_shape).astype(np.float32)
    cohort_qs.add_maps(
        maps       = {"t1": t1_arr_i},
        roi_mask   = brain_mask,
        subject_id = subj["id"],
        session_id = "BL",
        roi_label  = "brain",
        extra_cols = {"group": subj["group"], "modality": "T1_map_ms"},
    )
    print(f"  {subj['id']:8s} ({subj['group']:7s}): "
          f"mean T1={t1_arr_i[brain_mask].mean():.1f} ms  "
          f"std={t1_arr_i[brain_mask].std():.1f} ms")

cohort_csv = cohort_qs.write(os.path.join(OUTDIR, "cohort_subject_T1_summary.csv"))
print(f"\n  Cohort QuantSummary: {len(cohort_qs)} rows → {cohort_csv}")

cohort_roi = roi_mixed_effects(cohort_qs.rows, param="t1")
print(f"  Brain T1, ms − control: β={cohort_roi['beta']:+.1f} ms  "
      f"p={cohort_roi['p']:.2e}  d={cohort_roi['cohen_d']:+.2f} "
      f"({cohort_roi['effect_size_interpretation']})")

print(f"\nAll outputs in: {OUTDIR}")
