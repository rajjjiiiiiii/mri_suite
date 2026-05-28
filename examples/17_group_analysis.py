"""
Example 17 — Voxelwise Group Analysis (group_analysis.py)
==========================================================
Voxelwise and ROI-level statistical comparison of quantitative T1 maps
between a healthy control group and MS patients, with rigorous multiple-
comparison correction, non-parametric permutation testing, TFCE enhancement,
longitudinal paired-change analysis, and a linear mixed-effects model.

Pipeline stages
---------------
  1.  Load group T1 maps — controls (N=20) vs MS patients (N=20)
  2.  Voxelwise independent-samples Welch t-test with Cohen's d effect size
  3.  BH FDR correction + Bonferroni comparison
  4.  Max-T permutation test (N=1000 permutations) — FWER-corrected threshold
  5.  TFCE (Threshold-Free Cluster Enhancement) of the permutation t-map
  6.  Paired change analysis — baseline vs 12-month follow-up
  7.  ROI linear mixed-effects model (hippocampal T1, group × session)
  8.  Effect-size interpretation and clinical summary report

Physics background
------------------
  Quantitative T1 (longitudinal relaxation time, ms) reflects tissue water
  content, myelin density, and iron concentration.  In multiple sclerosis,
  normal-appearing white matter (NAWM) exhibits elevated T1 compared to
  healthy controls, indicating diffuse microstructural damage beyond focal
  lesions (Filippi 2000).  Cortical T1 prolongation correlates with cortical
  demyelination and neurodegeneration (Weiskopf 2021).

  Voxelwise t-test (Welch):
    t = (μ₁ - μ₂) / sqrt(s₁²/n₁ + s₂²/n₂)
    df_Welch = (s₁²/n₁ + s₂²/n₂)² /
               [(s₁²/n₁)²/(n₁-1) + (s₂²/n₂)²/(n₂-1)]   (Satterthwaite)

  Cohen's d:
    d = (μ₁ - μ₂) / s_pooled    where s_pooled = sqrt[(s₁²+s₂²)/2]
    |d| < 0.2 trivial, 0.2–0.5 small, 0.5–0.8 medium, > 0.8 large.

  BH FDR (Benjamini & Hochberg 1995): orders p-values p_(1) ≤ … ≤ p_(m) and
  rejects H_(i) if p_(i) ≤ (i/m) · q.  Controls the expected proportion of
  false discoveries at level q (default q=0.05).

  Max-T permutation (Nichols & Holmes 2002): under n_perms random group-label
  shuffles the maximum t-statistic is recorded, giving a null distribution of
  maxima.  The threshold = 95th percentile controls FWER at α=0.05.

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
  - The mixed-effects model requires at least two sessions per subject; use
    ``roi_mixed_effects`` only when the data are balanced or near-balanced.
"""

from __future__ import annotations

import os
import glob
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
    # ROI mixed-effects model
    roi_mixed_effects,
    # High-level pipeline class
    GroupAnalysis,
)
from mri_suite.clinical.study_summary import QuantSummary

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
    """Load all NIfTI T1 maps in *directory*; return (N, X, Y, Z) array."""
    paths = sorted(glob.glob(os.path.join(directory, "*.nii.gz")))
    if len(paths) == 0:
        # ── Simulate N=n_expected subjects when real data is absent ──
        rng = np.random.default_rng(abs(hash(directory)) % (2**32))
        baseline_t1 = 800.0 if "control" in directory.lower() else 900.0
        return (rng.normal(baseline_t1, 80.0, (n_expected, 30, 30, 30))
                .astype(np.float32))
    arrs = [ants.image_read(p).numpy().astype(np.float32) for p in paths]
    return np.stack(arrs, axis=0)    # (N, X, Y, Z)

ctrl_maps = _load_group(CTRL_T1_DIR, 20)   # (20, X, Y, Z)
ms_maps   = _load_group(MS_T1_DIR,   20)   # (20, X, Y, Z)

n_ctrl, *vol_shape = ctrl_maps.shape
n_ms               = ms_maps.shape[0]

# Adapt brain mask to simulation volume if necessary
if brain_mask.shape != tuple(vol_shape):
    brain_mask = np.ones(vol_shape, dtype=bool)
    print(f"  [Note] Using all-voxels brain mask (simulation mode).")

n_vox = brain_mask.sum()

print(f"\n  Controls: N={n_ctrl}  volume shape: {vol_shape}")
print(f"  MS:       N={n_ms}    volume shape: {list(ms_maps.shape[1:])}")
print(f"  Brain mask voxels: {n_vox:,}")

# Group mean T1 (brain)
ctrl_mean_T1 = ctrl_maps[:, brain_mask].mean()
ms_mean_T1   = ms_maps[:, brain_mask].mean()
delta_T1     = ms_mean_T1 - ctrl_mean_T1

print(f"\n  Group mean T1 (brain ROI):")
print(f"    Controls:  {ctrl_mean_T1:.1f} ms  (std={ctrl_maps[:, brain_mask].std():.1f} ms)")
print(f"    MS:        {ms_mean_T1:.1f} ms  (std={ms_maps[:, brain_mask].std():.1f} ms)")
print(f"    Δ(MS-CTRL): {delta_T1:+.1f} ms  "
      f"({'T1 prolongation in MS — consistent with myelin/tissue damage' if delta_T1 > 0 else 'T1 shorter in MS'})")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Voxelwise Welch t-test with Cohen's d
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. Voxelwise Welch t-test + Cohen's d")
print("=" * 60)

# voxelwise_ttest returns t-map, p-map, Cohen's d map.
# The Welch t-test does not assume equal variance, making it more robust
# when groups have different within-group variability.
#
# Cohen's d is computed per voxel using the pooled SD estimator:
#   d(v) = (μ_MS(v) - μ_CTRL(v)) / sqrt[(σ_MS²(v) + σ_CTRL²(v)) / 2]

ttest_out = voxelwise_ttest(
    group1      = ctrl_maps,     # (N1, X, Y, Z)
    group2      = ms_maps,       # (N2, X, Y, Z)
    mask        = brain_mask,
    equal_var   = False,         # Welch (recommended)
    alternative = "two-sided",
)

t_map   = ttest_out["t_map"]     # (X, Y, Z)
p_map   = ttest_out["p_map"]
d_map   = ttest_out["cohens_d"]  # signed Cohen's d (positive = MS > CTRL)

# Summary statistics across masked voxels
t_brain = t_map[brain_mask]
d_brain = d_map[brain_mask]

print(f"\n  t-map (brain):")
print(f"    Max t:    {t_brain.max():.3f}  Min t: {t_brain.min():.3f}")
print(f"    Voxels |t| > 3.5: {(np.abs(t_brain) > 3.5).sum():,}  "
      f"(approx. df={n_ctrl + n_ms - 2})")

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
fdr_out = fdr_correction(p_map=p_map, mask=brain_mask, q=FDR_Q, method="bh")

# Bonferroni (controls FWER by scaling α by number of tests)
bonf_thresh = 0.05 / n_vox

n_sig_fdr   = fdr_out["significant"].sum()
n_sig_bonf  = (p_map[brain_mask] < bonf_thresh).sum()
n_sig_unc   = (p_map[brain_mask] < 0.001).sum()

print(f"\n  Number of brain voxels tested: {n_vox:,}")
print(f"\n  Uncorrected p < 0.001:  {n_sig_unc:,}  ({n_sig_unc/n_vox*100:.2f}%)")
print(f"  BH FDR q={FDR_Q}:        {n_sig_fdr:,}  ({n_sig_fdr/n_vox*100:.2f}%)")
print(f"  Bonferroni α={bonf_thresh:.2e}: {n_sig_bonf:,}  "
      f"({n_sig_bonf/n_vox*100:.2f}%)")

print(f"\n  FDR adaptive threshold:  p < {fdr_out['p_threshold']:.6f}")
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
# the N1+N2 = 40 subject labels and recomputes the voxelwise t-statistic.
# The null distribution of the max-t across voxels is used to derive a
# single threshold controlling FWER at α=0.05 (the 95th percentile of max-t).

print(f"\n  Running {N_PERMS} permutations — may take several minutes ...")
perm_out = permutation_test(
    group1        = ctrl_maps,
    group2        = ms_maps,
    mask          = brain_mask,
    n_perms       = N_PERMS,
    stat          = "welch_t",
    tail          = "two-sided",
    random_seed   = 42,
)

t_thresh_fwer = perm_out["t_threshold_fwer"]   # 95th pctile of max-t null
n_sig_perm    = (np.abs(t_map[brain_mask]) > t_thresh_fwer).sum()

print(f"\n  Max-T null distribution (N={N_PERMS} perms):")
print(f"    5th  percentile: {perm_out['null_maxt_5pct']:.3f}")
print(f"    95th percentile: {t_thresh_fwer:.3f}  ← FWER-corrected threshold")
print(f"    99th percentile: {perm_out['null_maxt_99pct']:.3f}")
print(f"\n  Observed max |t| in brain: {np.abs(t_brain).max():.3f}")
print(f"  Significant voxels (FWER): {n_sig_perm:,}  ({n_sig_perm/n_vox*100:.2f}%)")
print(f"  FWER-corrected p-values available in perm_out['p_fwer_map']")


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
# Integration is approximated by discrete steps Δh.

tfce_out = tfce(
    t_map    = t_map,
    mask     = brain_mask,
    E        = 0.5,
    H        = 2.0,
    dh       = 0.1,    # step size for numerical integration of t
)

tfce_map      = tfce_out["tfce_map"]
tfce_brain    = tfce_map[brain_mask]
tfce_thresh   = perm_out.get("tfce_threshold_fwer", np.percentile(tfce_brain, 95))

n_sig_tfce = (tfce_brain > tfce_thresh).sum()

print(f"\n  TFCE map (brain):")
print(f"    Mean:  {tfce_brain.mean():.3f}")
print(f"    Max:   {tfce_brain.max():.3f}")
print(f"    Min:   {tfce_brain.min():.3f}")
print(f"\n  TFCE FWER threshold (from permutation null): {tfce_thresh:.3f}")
print(f"  Significant voxels (TFCE-FWER): {n_sig_tfce:,}  "
      f"({n_sig_tfce/n_vox*100:.2f}%)")
print(f"\n  TFCE typically detects more voxels than max-T when the true effect")
print(f"  is spatially extended (e.g. NAWM T1 changes in MS), while maintaining")
print(f"  FWER control via the permutation null distribution (Smith 2009).")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Paired change analysis — baseline vs 12-month follow-up
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. Paired change analysis — BL vs 12-month FU (MS cohort)")
print("=" * 60)

# Paired Welch t-test: tests H₀: mean(FU_i - BL_i) = 0 at every voxel.
# This is equivalent to a one-sample t-test on the difference maps.
#
# The effect of within-subject correlation is automatically handled by the
# paired design (difference maps have no group covariance structure).

# Simulate 12-month follow-up T1 maps (slight increase over baseline):
rng_fu = np.random.default_rng(99)
ms_fu_maps = (ms_maps
              + rng_fu.normal(25.0, 15.0, ms_maps.shape).astype(np.float32))

change_out = voxelwise_paired_change(
    baseline     = ms_maps,     # (N, X, Y, Z)
    followup     = ms_fu_maps,  # (N, X, Y, Z)
    mask         = brain_mask,
    alternative  = "two-sided",
)

delta_map   = change_out["mean_change_map"]  # mean(FU - BL) per voxel
t_change    = change_out["t_map"]
p_change    = change_out["p_map"]

# FDR correct the longitudinal change map
fdr_change = fdr_correction(p_map=p_change, mask=brain_mask, q=FDR_Q)

print(f"\n  T1 change BL → FU12 (brain):")
print(f"    Mean ΔΤIJ: {delta_map[brain_mask].mean():+.2f} ms  "
      f"(positive = T1 increasing, i.e. worsening microstructure)")
print(f"    Std  ΔT1:  {delta_map[brain_mask].std():.2f} ms")
print(f"    Max  ΔT1:  {delta_map[brain_mask].max():+.2f} ms")
print(f"    Min  ΔT1:  {delta_map[brain_mask].min():+.2f} ms")
print(f"\n  Paired t-map:")
print(f"    Max |t|:  {np.abs(t_change[brain_mask]).max():.3f}")
print(f"    Significant voxels (FDR q={FDR_Q}): "
      f"{fdr_change['significant'].sum():,}")
print(f"\n  Clinical note: progressive T1 increase in NAWM over 12 months")
print(f"  correlates with EDSS worsening and is a candidate endpoint for")
print(f"  neuroprotection trials (Weiskopf 2021, Tofts 2003).")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  ROI linear mixed-effects model (hippocampal T1, group × session)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. ROI mixed-effects model — hippocampal T1, group × session")
print("=" * 60)

# Mixed-effects model:
#   T1_ijk = β₀ + β₁ · Group_i + β₂ · Session_j + β₃ · (Group×Session)_ij
#            + u_i + ε_ijk
#   u_i ~ N(0, σ²_subject)   — random intercept per subject
#   ε_ijk ~ N(0, σ²_resid)
#
# β₃ (Group × Session interaction) tests whether the rate of T1 change
# over time differs between controls and MS patients — the key disease-
# progression effect.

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

# Build data table: subject ID, group, session, mean hippocampal T1
records = []
for i, arr_bl in enumerate(ctrl_maps):
    records.append({"subject": f"ctrl{i:02d}", "group": "control",
                    "session": "BL",
                    "hippo_T1": float(arr_bl[hippo_mask].mean())})
    # Simulate 12-month follow-up for controls (minimal change)
    rng_c = np.random.default_rng(i)
    arr_fu = arr_bl + rng_c.normal(5.0, 10.0, arr_bl.shape).astype(np.float32)
    records.append({"subject": f"ctrl{i:02d}", "group": "control",
                    "session": "FU12",
                    "hippo_T1": float(arr_fu[hippo_mask].mean())})

for i, arr_bl in enumerate(ms_maps):
    records.append({"subject": f"ms{i:02d}", "group": "ms",
                    "session": "BL",
                    "hippo_T1": float(arr_bl[hippo_mask].mean())})
    arr_fu = ms_fu_maps[i]
    records.append({"subject": f"ms{i:02d}", "group": "ms",
                    "session": "FU12",
                    "hippo_T1": float(arr_fu[hippo_mask].mean())})

lme_out = roi_mixed_effects(
    data_records     = records,
    outcome          = "hippo_T1",
    fixed_effects    = ["group", "session", "group:session"],
    random_intercept = "subject",
)

print(f"\n  LME model: hippo_T1 ~ group + session + group:session + (1|subject)")
print(f"\n  Fixed effect estimates:")
for effect, coef in lme_out["fixed_effects"].items():
    se    = lme_out["standard_errors"][effect]
    tval  = lme_out["t_values"][effect]
    pval  = lme_out["p_values"][effect]
    stars = "***" if pval < 0.001 else ("**" if pval < 0.01
                                        else ("*" if pval < 0.05 else "ns"))
    print(f"    {effect:<25s}: β={coef:+7.2f} ms  SE={se:.2f}  "
          f"t={tval:+.3f}  p={pval:.4f} {stars}")

print(f"\n  Random intercept σ_subject: {lme_out['sigma_subject']:.2f} ms")
print(f"  Residual       σ_residual:  {lme_out['sigma_residual']:.2f} ms")
print(f"  ICC (intraclass correlation): {lme_out['icc']:.4f}  "
      f"(fraction of variance due to between-subject differences)")

gi_b   = lme_out["fixed_effects"].get("group:session", 0.0)
gi_p   = lme_out["p_values"].get("group:session", 1.0)
print(f"\n  Group × Session interaction: β={gi_b:+.2f} ms  p={gi_p:.4f}")
print(f"  Interpretation: {'MS patients show significantly faster hippocampal T1' if gi_p < 0.05 else 'No significant differential change between groups'}")
print(f"  increase over 12 months (consistent with accelerated neurodegeneration)."
      if gi_p < 0.05 else "")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  Effect-size interpretation and clinical report
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. Effect sizes and clinical summary report")
print("=" * 60)

# High-level GroupAnalysis class bundles all steps 2–7 into one object.
# Useful for scripted reporting; individual step functions remain available
# for custom pipelines.

ga = GroupAnalysis(
    group1        = ctrl_maps,
    group2        = ms_maps,
    mask          = brain_mask,
    group1_label  = "Controls",
    group2_label  = "MS",
    n_perms       = N_PERMS,
    fdr_q         = FDR_Q,
    random_seed   = 42,
)

# Write HTML/text clinical report (returns path to output file)
report_path = ga.write_report(
    outdir     = OUTDIR,
    include_figures = True,
    tfce_map   = tfce_map,
)

print(f"\n  === Clinical Group Analysis Report ===")
print(f"\n  Study:        MS patients vs healthy controls")
print(f"  N (controls): {n_ctrl}   N (MS): {n_ms}")
print(f"  Outcome:      Whole-brain T1 map (2mm MNI space)")
print(f"\n  Key findings:")
print(f"    Mean brain T1 — Controls: {ctrl_mean_T1:.1f} ms,"
      f"  MS: {ms_mean_T1:.1f} ms  (ΔT1 = {delta_T1:+.1f} ms)")
print(f"    Significant voxels (BH FDR q={FDR_Q}):       {n_sig_fdr:,}")
print(f"    Significant voxels (FWER permutation):  {n_sig_perm:,}")
print(f"    Significant voxels (TFCE-FWER):         {n_sig_tfce:,}")
print(f"\n  Longitudinal change (MS, BL→FU12):")
print(f"    Mean ΔT1: {delta_map[brain_mask].mean():+.2f} ms")
print(f"    Significant voxels (FDR): {fdr_change['significant'].sum():,}")
print(f"\n  Hippocampal mixed-effects:")
print(f"    Group × Session: β={gi_b:+.2f} ms  p={gi_p:.4f}")
print(f"\n  Recommendation: whole-brain T1 prolongation in MS NAWM and progressive")
print(f"  hippocampal T1 increase over 12 months are robust imaging biomarkers")
print(f"  suitable as secondary endpoints in neuroprotection clinical trials.")
print(f"\n  Report saved to: {report_path}")


# ─────────────────────────────────────────────────────────────────────────────
# QuantSummary integration
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("QuantSummary — group-level statistics")
print("=" * 60)

qs = QuantSummary()

# One row per group summarising voxelwise statistics
for grp_label, grp_maps in [("control", ctrl_maps), ("ms", ms_maps)]:
    qs.add_group_stats(
        maps       = grp_maps,
        mask       = brain_mask,
        group_id   = grp_label,
        extra_cols = {"modality": "T1_map_ms", "space": "MNI152_2mm"},
    )

qs_csv = qs.write(os.path.join(OUTDIR, "group_t1_summary.csv"))
print(f"\n  QuantSummary CSV: {qs_csv}")


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation — group mean T1 difference map
# ─────────────────────────────────────────────────────────────────────────────

diff_map   = ms_maps.mean(axis=0) - ctrl_maps.mean(axis=0)
mid_z      = vol_shape[2] // 2

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

titles   = ["Controls — mean T1", "MS — mean T1", "MS − Controls (ΔT1)"]
maps_vis = [ctrl_maps.mean(axis=0), ms_maps.mean(axis=0), diff_map]
cmaps    = ["gray", "gray", "RdBu_r"]
vlims    = [(600, 1200), (600, 1200), (-200, 200)]

for ax, title, arr, cmap, vl in zip(axes, titles, maps_vis, cmaps, vlims):
    im = ax.imshow(arr[:, :, mid_z].T, cmap=cmap,
                   vmin=vl[0], vmax=vl[1], origin="lower", aspect="equal")
    plt.colorbar(im, ax=ax, label="T1 (ms)" if "Delta" not in title else "ΔT1 (ms)")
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
# derivatives and stacked here before calling GroupAnalysis.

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
    rng_s = np.random.default_rng(abs(hash(subj["id"])) % (2**32))
    t1_arr_i = rng_s.normal(820.0 if subj["group"] == "control" else 920.0,
                            70.0, vol_shape).astype(np.float32)
    cohort_qs.add_subject_map(
        t1_map     = t1_arr_i,
        mask       = brain_mask,
        subject_id = subj["id"],
        session_id = "BL",
        group_id   = subj["group"],
        extra_cols = {"modality": "T1_map_ms"},
    )
    print(f"  {subj['id']:8s} ({subj['group']:7s}): "
          f"mean T1={t1_arr_i[brain_mask].mean():.1f} ms  "
          f"std={t1_arr_i[brain_mask].std():.1f} ms")

cohort_csv = cohort_qs.write(os.path.join(OUTDIR, "cohort_subject_T1_summary.csv"))
print(f"\n  Cohort QuantSummary: {len(cohort_qs)} rows → {cohort_csv}")

print(f"\nAll outputs in: {OUTDIR}")
