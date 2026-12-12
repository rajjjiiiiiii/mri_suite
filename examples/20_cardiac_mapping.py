"""
Example 20 — Cardiac Mapping Pipeline (cardiac_mapping.py)
===========================================================
Complete quantitative cardiac MRI pipeline from MOLLI inversion-recovery
series through ECV mapping, AHA 16-segment parcellation, and clinical
reporting.

Pipeline stages
---------------
  1.  Load MOLLI series (4-D, 7 TI images) + TI values
  2.  MOLLI T1 fitting → T1* map, corrected T1 map, method='MOLLI'
  3.  ShMOLLI-labelled fit on a subset of TIs — comparison
  4.  Multi-echo T2* fitting → T2* map, R2* map
  5.  ECV calculation (pre/post gadolinium T1 + haematocrit)
  6.  AHA 16-segment statistics (from a segment label map) → segment means
  7.  AHA bullseye polar plot (headless Agg backend)
  8.  CardiacResult dataclass assembly
  9.  Clinical report — segment T1 values vs normative ranges

Physics background
------------------
  MOLLI T1 fitting uses the three-parameter inversion-recovery model:

      S(TI) = A − B · exp(−TI / T1*)

  where T1* is the apparent (fitted) T1.  The corrected (true) T1 is:

      T1_corrected = T1* · (B / A − 1)

  This correction accounts for the incomplete magnetisation recovery between
  heartbeats in the MOLLI scheme (Messroghli 2004).

  ShMOLLI (Piechnik 2010) uses a subset of TIs with conditional fitting to
  allow accurate T1 mapping at short T1 values (e.g. post-contrast myocardium).
  fit_molli_t1(method="ShMOLLI") only labels the result: it runs the same
  three-parameter fit as MOLLI, without ShMOLLI's conditional TI rejection.

  The model is fitted to SIGNED signal (no magnitude), so the input must be
  phase-sensitive / polarity-restored (real-valued, negative at short TI).
  Plain magnitude images give T1 = 0; for magnitude Look-Locker data use
  mri_suite.mapping.relaxometry.t1_t2_mapping.calculate_t1(..., model="ll").

  T2* decay follows a mono-exponential model across echo times (TE):

      S(TE) = S0 · exp(−TE / T2*)   →   R2* = 1 / T2*

  fit_t2star uses a log-linear least-squares fit (no noise-floor offset).

  T2* maps cardiac iron overload: normal myocardial T2* > 20 ms at 1.5 T.
  At 3T, T2* values are roughly halved due to increased field inhomogeneity.

  Extracellular volume fraction (ECV):

      ECV = (1 − Hct) · ΔR1_myo / ΔR1_blood

  where ΔR1 = R1_post − R1_pre = 1/T1_post − 1/T1_pre and Hct is the
  haematocrit.  Normal myocardial ECV = 25–30 %; ECV > 32 % suggests
  diffuse fibrosis (Kellman 2012).  compute_ecv clips ECV to [0, 0.8].

Analysis notes
--------------
  - MOLLI T1 values are heart-rate dependent; always report the resting heart
    rate alongside T1 maps.  Use ShMOLLI or SASHA at heart rates > 80 bpm to
    avoid systematic T1 underestimation.
  - ECV requires haematocrit measured on the same day as the scan; a 1 % error
    in Hct propagates to approximately 1 % absolute error in ECV.
  - At 3T, myocardial T2* ≈ 25 ms (healthy); threshold for cardiac iron is
    T2* < 20 ms at 1.5T and < 14 ms at 3T — calibrate accordingly.
  - Always apply the corrected T1 formula (T1_corrected = T1* · (B/A − 1))
    before reporting; uncorrected T1* underestimates by 5–15 % in vivo.
  - AHA bullseye plots require consistent slice prescription (apical, mid-
    ventricular, basal short-axis); document slice positions in BIDS sidecars.
  - Report segment-level statistics as mean ± SD over the ROI; transmural
    heterogeneity in disease means min/max values can be diagnostically relevant.

Data requirements
-----------------
  - MOLLI_4D   : "data/sub01_MOLLI.nii.gz"          — 4D NIfTI, 7 TI images,
                                                       signed (phase-sensitive)
  - TI_MS      : [100, 180, 260, 340, 1500, 1580, 1660]  — inversion times (ms)
  - T2STAR_4D  : "data/sub01_mGRE_cardiac.nii.gz"   — 4D NIfTI, 6 TEs
  - TE_MS      : [1.5, 3.0, 4.5, 6.0, 7.5, 9.0]    — echo times (ms)
  - MYO_MASK   : "data/sub01_myocardium_mask.nii.gz" — binary myocardium ROI
  - BLOOD_MASK : "data/sub01_LV_blood_mask.nii.gz"   — binary LV blood-pool ROI
  - AHA_LABELS : "data/sub01_AHA_segments.nii.gz"    — AHA label map (0, 1–16)
  - MOLLI_POST : "data/sub01_MOLLI_post_gad.nii.gz"  — post-contrast MOLLI
  - OUTDIR     : "./cardiac/"

Expected outputs
----------------
  - cardiac/molli_pre/molli_t1_map.nii.gz      — native corrected T1 map (ms)
  - cardiac/molli_pre/molli_t1star_map.nii.gz  — apparent T1* map (ms)
    (+ molli_A_map, molli_B_map, molli_fit_quality_map)
  - cardiac/shmolli/molli_t1_map.nii.gz        — ShMOLLI-subset T1 map (ms)
  - cardiac/molli_post/molli_t1_map.nii.gz     — post-contrast T1 map (ms)
  - cardiac/t2star/t2star_map.nii.gz           — T2* map (ms)
  - cardiac/t2star/r2star_map.nii.gz           — R2* map (s⁻¹)
  - cardiac/sub01_BL_ecv_map.nii.gz            — ECV fraction (0–0.8)
  - cardiac/sub01_BL_bullseye.png              — AHA 16-segment polar plots
  - cardiac/sub01_BL_cardiac_summary.csv       — QuantSummary CSV
  - cardiac/sub01_BL_clinical_report.txt       — clinical segment report
"""

from __future__ import annotations

import dataclasses
import logging
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless — no display required
import matplotlib.pyplot as plt

from mri_suite.mapping.body.cardiac_mapping import (
    # T1 fitting
    fit_molli_t1,
    # T2* fitting
    fit_t2star,
    # ECV calculation
    compute_ecv,
    # Segment statistics and visualisation
    segment_myocardium,
    aha_bullseye,
    # Data structures
    CardiacResult,
    AHA_SEGMENT_NAMES,
)
from mri_suite.core.io import save_nifti
from mri_suite.clinical.study_summary import QuantSummary

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths — replace with real files
# ─────────────────────────────────────────────────────────────────────────────

# MOLLI inversion-recovery series (pre-contrast).  Must be SIGNED: use the
# phase-sensitive (PSIR / real) reconstruction, or restore polarity of the
# magnitude images first.  cardiac_mapping keeps only the real part of a
# complex array, so phase-correct complex data yourself before passing it.
MOLLI_4D  = "data/sub01_MOLLI.nii.gz"          # 4D: (x, y, z, 7 TI volumes)

# Inversion times in milliseconds matching the 7 MOLLI volumes
TI_MS     = [100, 180, 260, 340, 1500, 1580, 1660]

# MOLLI series acquired after gadolinium injection (for ECV), also signed
MOLLI_POST = "data/sub01_MOLLI_post_gad.nii.gz"

# Multi-echo GRE for T2* mapping
T2STAR_4D = "data/sub01_mGRE_cardiac.nii.gz"   # 4D: (x, y, z, 6 TE volumes)

# Echo times in milliseconds matching the 6 T2STAR volumes
TE_MS     = [1.5, 3.0, 4.5, 6.0, 7.5, 9.0]

# Myocardium binary mask (same grid as MOLLI / T2STAR images)
MYO_MASK  = "data/sub01_myocardium_mask.nii.gz"

# LV blood-pool binary mask (same grid) — needed for ECV
BLOOD_MASK = "data/sub01_LV_blood_mask.nii.gz"

# AHA 16-segment label map (0 = background, 1–16 = segment), e.g. exported
# from your contouring tool.  mri_suite does not parcellate the myocardium.
AHA_LABELS = "data/sub01_AHA_segments.nii.gz"

OUTDIR       = "./cardiac/"
SUBJECT_ID   = "sub01"
SESSION_ID   = "BL"
HAEMATOCRIT  = 0.42   # venous haematocrit fraction (patient lab value)
N_JOBS       = None   # voxel-fit workers: None → $MRI_SUITE_N_JOBS or all cores; 1 → serial

os.makedirs(OUTDIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load MOLLI series and myocardium mask
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. Load MOLLI series and myocardium mask")
print("=" * 60)

import ants

# Load 4D MOLLI as numpy — shape (x, y, z, n_TI)
molli_img = ants.image_read(MOLLI_4D)
molli_arr = molli_img.numpy()                   # float32, (x, y, z, 7)

# Myocardium and LV blood-pool masks
myo_mask   = ants.image_read(MYO_MASK).numpy().astype(bool)     # (x, y, z)
blood_mask = ants.image_read(BLOOD_MASK).numpy().astype(bool)   # (x, y, z)
fit_mask   = myo_mask | blood_mask    # fit T1 in both (blood T1 is needed for ECV)

ti_arr = np.array(TI_MS, dtype=np.float32)     # (7,) — inversion times in ms

print(f"\n  MOLLI array shape:  {molli_arr.shape}")
print(f"  TI values (ms):     {TI_MS}")
print(f"  Myocardium voxels:  {myo_mask.sum()}")
print(f"  LV blood voxels:    {blood_mask.sum()}")
print(f"  MOLLI signal range: {molli_arr[myo_mask].min():.0f} – "
      f"{molli_arr[myo_mask].max():.0f}  a.u.  "
      f"({'signed — OK' if molli_arr[myo_mask].min() < 0 else 'no negative values: is this magnitude data?'})")
print(f"  Voxel spacing:      {molli_img.spacing[:3]}  mm")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  MOLLI T1 fitting → native T1* map and corrected T1 map
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. MOLLI T1 fitting — corrected T1 map")
print("=" * 60)

# fit_molli_t1 fits S(TI) = A − B·exp(−TI/T1*) per voxel inside the mask
# (scipy curve_fit, A, B ≥ 0), then returns T1* (apparent) and
# T1_corrected = T1* · (B/A − 1), clipped to [0, 5000] ms.  Voxels whose fit
# fails, or with B/A ≤ 1, get T1 = 0.
#
# The Look-Locker correction factor (B/A − 1) compensates for the steady-state
# between each inversion; without it T1* underestimates the true T1 by ~10–15 %.
# A typical pre-contrast myocardial T1 at 1.5 T ≈ 950 ms; at 3 T ≈ 1150 ms.
#
# Each fit writes molli_*.nii.gz into its outdir, so give each its own folder.

t1_out = fit_molli_t1(
    ir_image   = molli_arr,
    ti_ms      = ti_arr,
    mask       = fit_mask,
    outdir     = os.path.join(OUTDIR, "molli_pre"),
    method     = "MOLLI",
    n_jobs     = N_JOBS,
)

t1_star = t1_out["t1star_map"]       # apparent T1* map (ms), same shape as mask
t1_corr = t1_out["t1_map"]           # corrected T1 map (ms)
fit_rms = t1_out["fit_quality_map"]  # RMS residual per voxel (a.u., lower = better)

myo_t1 = t1_corr[myo_mask]
with np.errstate(divide="ignore", invalid="ignore"):
    corr_factor = t1_out["B_map"] / t1_out["A_map"] - 1.0   # B/A − 1

print(f"\n  MOLLI fit — myocardium ({myo_mask.sum()} voxels):")
print(f"    T1* (apparent)   mean ± std: "
      f"{t1_star[myo_mask].mean():.0f} ± {t1_star[myo_mask].std():.0f} ms")
print(f"    T1_corrected     mean ± std: "
      f"{myo_t1.mean():.0f} ± {myo_t1.std():.0f} ms")
print(f"    T1_corrected     median:     {np.median(myo_t1):.0f} ms")
print(f"    Failed fits (T1 = 0):        {(myo_t1 == 0).sum()}")
print(f"    Correction factor (B/A−1)   mean: "
      f"{np.nanmean(corr_factor[myo_mask]):.3f}")
print(f"    Fit RMS residual mean ± std: "
      f"{fit_rms[myo_mask].mean():.2f} ± {fit_rms[myo_mask].std():.2f} a.u.")
print(f"\n  Clinical context: pre-contrast native T1 > 1200 ms (3T) or "
      f"> 1050 ms (1.5T) may indicate oedema or infiltration.")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  ShMOLLI T1 fitting — comparison with full MOLLI
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. ShMOLLI T1 fitting — comparison")
print("=" * 60)

# ShMOLLI (shortened Modified Look-Locker Inversion recovery) uses only 5 TIs
# arranged as 5(1)1(1)1 and applies conditional fitting rules to achieve
# accurate T1 measurement in a single breathhold (< 5 s vs ≈ 11 s for MOLLI).
# method="ShMOLLI" here only labels the output: the fit is the same
# three-parameter MOLLI fit, applied to the TI subset below (no conditional
# rejection of TIs ≥ 3·T1*).
# Subset: use indices 0, 2, 4, 5, 6 — omit part of the dense look-locker cluster.

shmolli_ti_idx = [0, 2, 4, 5, 6]
shmolli_arr    = molli_arr[..., shmolli_ti_idx]
shmolli_ti     = ti_arr[shmolli_ti_idx]

t1_shmolli_out = fit_molli_t1(
    ir_image   = shmolli_arr,
    ti_ms      = shmolli_ti,
    mask       = myo_mask,
    outdir     = os.path.join(OUTDIR, "shmolli"),
    method     = "ShMOLLI",
    n_jobs     = N_JOBS,
)

t1_sh = t1_shmolli_out["t1_map"]
myo_t1_sh = t1_sh[myo_mask]

print(f"\n  ShMOLLI-subset T1 (corrected) — myocardium:")
print(f"    Mean ± std: {myo_t1_sh.mean():.0f} ± {myo_t1_sh.std():.0f} ms")
print(f"    Median:     {np.median(myo_t1_sh):.0f} ms")

# Bland-Altman agreement between MOLLI and ShMOLLI
diff_t1  = myo_t1 - myo_t1_sh
mean_t1  = 0.5 * (myo_t1 + myo_t1_sh)
ba_bias  = diff_t1.mean()
ba_loa   = 1.96 * diff_t1.std()   # ±1.96 SD limits of agreement

print(f"\n  MOLLI vs ShMOLLI Bland-Altman:")
print(f"    Bias:             {ba_bias:+.1f} ms  "
      f"(MOLLI – ShMOLLI; positive → MOLLI higher)")
print(f"    ±1.96 SD (LoA):   ±{ba_loa:.1f} ms")
print(f"    (LoA < ±50 ms considered clinically acceptable for T1 mapping)")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Multi-echo T2* fitting → T2* and R2* maps
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. Multi-echo T2* fitting")
print("=" * 60)

# T2* mapping uses multi-echo GRE: S(TE) = S0 · exp(−TE / T2*)
# fit_t2star fits ln S = ln S0 − R2*·TE by least squares (TE converted to s),
# so R2* is in s⁻¹ and T2* = 1000 / R2* in ms.  R2* is clipped to
# [0, 2000] s⁻¹ and T2* to [0, 500] ms; voxels with any non-positive echo
# are left at 0.
# Myocardial T2* reflects iron burden:
#   Normal at 1.5T: T2* > 20 ms
#   Mild iron overload: T2* 10–20 ms
#   Severe iron overload: T2* < 10 ms
# (An offset / noise-floor model is not available in fit_t2star; drop late
# echoes that reach the noise floor before fitting.)

t2star_img = ants.image_read(T2STAR_4D)
t2star_arr = t2star_img.numpy()                 # (x, y, z, 6 echoes)
te_arr     = np.array(TE_MS, dtype=np.float32)  # (6,) echo times in ms

print(f"\n  T2* array shape:  {t2star_arr.shape}")
print(f"  TE values (ms):   {TE_MS}")

t2star_out = fit_t2star(
    multi_echo_image = t2star_arr,
    te_ms            = te_arr,
    mask             = myo_mask,
    outdir           = os.path.join(OUTDIR, "t2star"),
)

t2star_map = t2star_out["t2star_map"]   # ms
r2star_map = t2star_out["r2star_map"]   # s⁻¹  (= 1000 / T2*)

myo_t2star = t2star_map[myo_mask]
myo_r2star = r2star_map[myo_mask]

print(f"\n  T2* (myocardium):")
print(f"    Mean ± std: {myo_t2star.mean():.1f} ± {myo_t2star.std():.1f} ms")
print(f"    Median:     {np.median(myo_t2star):.1f} ms")
print(f"    Min / Max:  {myo_t2star.min():.1f} / {myo_t2star.max():.1f} ms")

print(f"\n  R2* (myocardium):")
print(f"    Mean ± std: {myo_r2star.mean():.1f} ± {myo_r2star.std():.1f} s⁻¹")

iron_flag = "NORMAL" if np.median(myo_t2star) > 20 else (
            "MILD iron overload" if np.median(myo_t2star) > 10 else
            "SEVERE iron overload")
print(f"\n  Iron overload assessment (1.5T threshold): {iron_flag}")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  ECV calculation (pre/post gadolinium T1 + haematocrit)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. ECV calculation — extracellular volume fraction")
print("=" * 60)

# ECV = (1 − Hct) · ΔR1_myo / ΔR1_blood
#
# ΔR1 = R1_post − R1_pre  where  R1 = 1000 / T1  (s⁻¹, with T1 in ms)
# A blood pool ROI (LV cavity) provides R1_blood pre/post.
# Hct is the venous haematocrit measured from a blood sample.
#
# Normal myocardial ECV ≈ 25–30 % at 1.5T and 3T.
# ECV > 32 %: diffuse fibrosis (e.g. hypertrophic cardiomyopathy).
# ECV > 40 %: dense fibrosis / amyloid infiltration.

# Load post-contrast MOLLI (same geometry as pre-contrast)
molli_post_arr = ants.image_read(MOLLI_POST).numpy()

# Fit post-contrast T1 (myocardium + blood pool)
t1_post_out = fit_molli_t1(
    ir_image = molli_post_arr,
    ti_ms    = ti_arr,
    mask     = fit_mask,
    outdir   = os.path.join(OUTDIR, "molli_post"),
    method   = "MOLLI",
    n_jobs   = N_JOBS,
)
t1_post = t1_post_out["t1_map"]

# compute_ecv takes myocardial T1 maps and blood-pool T1 (here the LV
# blood-pool median, broadcast over the map) pre and post contrast.
t1_pre_blood  = float(np.median(t1_corr[blood_mask]))
t1_post_blood = float(np.median(t1_post[blood_mask]))
print(f"\n  LV blood T1 pre / post: {t1_pre_blood:.0f} / {t1_post_blood:.0f} ms")

ecv_out = compute_ecv(
    t1_pre_myo    = t1_corr,
    t1_post_myo   = t1_post,
    t1_pre_blood  = t1_pre_blood,
    t1_post_blood = t1_post_blood,
    hematocrit    = HAEMATOCRIT,
)

# ECV is computed voxel-wise everywhere; keep the myocardium only
ecv_map  = np.where(myo_mask, ecv_out["ecv_map"], 0.0).astype(np.float32)  # fraction (0–0.8)
myo_ecv  = ecv_map[myo_mask]
save_nifti(ecv_map, os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_ecv_map.nii.gz"),
           reference=MOLLI_4D)

print(f"\n  ECV (myocardium, Hct = {HAEMATOCRIT:.2f}):")
print(f"    Mean ± std: {100*myo_ecv.mean():.1f} ± {100*myo_ecv.std():.1f} %")
print(f"    Median:     {100*np.median(myo_ecv):.1f} %")

ecv_flag = ("NORMAL" if np.median(myo_ecv) < 0.32 else
            "ELEVATED — possible diffuse fibrosis")
print(f"\n  ECV interpretation (>32% threshold): {ecv_flag}")
print(f"  ΔR1 myocardium mean: {ecv_out['delta_r1_myo'][myo_mask].mean():.4f} s⁻¹")
print(f"  ΔR1 blood:           {float(ecv_out['delta_r1_blood']):.4f} s⁻¹")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  AHA 16-segment statistics
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. AHA 16-segment statistics — segment mean T1 and ECV")
print("=" * 60)

# The AHA 16-segment model divides the LV myocardium into:
#   - 6 basal segments   (basal ant., basal ant.sep., basal inf.sep.,
#                         basal inf., basal inf.lat., basal ant.lat.)
#   - 6 mid-cavity segments  (mid ant., mid ant.sep., mid inf.sep.,
#                              mid inf., mid inf.lat., mid ant.lat.)
#   - 4 apical segments  (apical ant., apical sep., apical inf., apical lat.)
#
# segment_myocardium does not parcellate: it takes a map and a dict
# {segment index: boolean mask} and returns {segment index: mean value}.
# Build that dict from the AHA label map (restricted to the myocardium).

aha_labels = ants.image_read(AHA_LABELS).numpy().astype(int)   # (x, y, z), 0 = background
seg_masks = {seg_id: (aha_labels == seg_id) & myo_mask
             for seg_id in range(1, 17)
             if ((aha_labels == seg_id) & myo_mask).any()}

seg_t1s   = segment_myocardium(t1_corr,          seg_masks)   # {seg: ms}
seg_ecvs  = segment_myocardium(100.0 * ecv_map,  seg_masks)   # {seg: %}
seg_t2s   = segment_myocardium(t2star_map,       seg_masks)   # {seg: ms}

print(f"\n  {'Seg':>3}  {'Name':<30}  {'T1_corr (ms)':>13}  {'ECV (%)':>8}  "
      f"{'T2* (ms)':>9}")
print("  " + "─" * 72)

for seg_id in sorted(seg_masks):
    seg_name = AHA_SEGMENT_NAMES[seg_id]
    mean_t1  = seg_t1s[seg_id]
    mean_ecv = seg_ecvs[seg_id]
    mean_t2s = seg_t2s[seg_id]

    # Flag segments outside normative range (1.5T norms)
    t1_flag  = "↑" if mean_t1 > 1050 else ("↓" if mean_t1 < 850 else "")
    ecv_flag = "↑" if mean_ecv > 32 else ""

    print(f"  {seg_id:>3}  {seg_name:<30}  {mean_t1:>11.0f}ms  "
          f"{mean_ecv:>7.1f}%{ecv_flag}  {mean_t2s:>7.1f}ms  {t1_flag}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  AHA bullseye polar plot
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. AHA bullseye polar plot")
print("=" * 60)

# aha_bullseye draws the standard 3-ring polar plot (basal / mid / apical)
# on a POLAR axis, coloured by a {segment: value} dict (here: corrected T1
# and ECV).  The colour range is the min–max of the values given; missing
# segments are grey.  It adds an (unlabelled) colorbar, so units go in the
# title.  matplotlib Agg backend is used so the script runs without a display.

fig, axes = plt.subplots(1, 2, figsize=(12, 5),
                         subplot_kw={"projection": "polar"})

# T1 bullseye
aha_bullseye(
    segment_values = seg_t1s,
    ax             = axes[0],
    cmap           = "RdYlBu_r",
    title          = f"{SUBJECT_ID} — Native T1 (ms)",
)

# ECV bullseye
aha_bullseye(
    segment_values = seg_ecvs,
    ax             = axes[1],
    cmap           = "hot_r",
    title          = f"{SUBJECT_ID} — ECV (%)",
)

fig.tight_layout()
bullseye_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_bullseye.png")
fig.savefig(bullseye_path, dpi=150)
plt.close(fig)
print(f"\n  Bullseye plot saved: {bullseye_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  CardiacResult dataclass assembly
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. CardiacResult dataclass")
print("=" * 60)

# CardiacResult collects the main quantitative cardiac maps and the T1
# method label into a single object for downstream export / logging.
# Segment statistics and subject metadata are kept alongside it.

result = CardiacResult(
    t1_map     = t1_corr,
    t2star_map = t2star_map,
    ecv_map    = ecv_map,
    method     = t1_out["method"],
)

print(f"\n  Result attributes:")
print(f"    Subject:         {SUBJECT_ID}")
print(f"    Method:          {result.method}")
print(f"    Haematocrit:     {HAEMATOCRIT}")
print(f"    T1 map shape:    {result.t1_map.shape}")
print(f"    T2* map shape:   {result.t2star_map.shape}")
print(f"    ECV map shape:   {result.ecv_map.shape}")
print(f"    Segments fitted: {len(seg_t1s)}")


# ─────────────────────────────────────────────────────────────────────────────
# 9.  QuantSummary integration + clinical report
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("9. QuantSummary + clinical segment report")
print("=" * 60)

# Normative ranges for 3T (approximate; lab-specific norms should be used)
T1_NORM_LOW_3T  = 950.0   # ms — lower bound normal native T1 myocardium
T1_NORM_HIGH_3T = 1200.0  # ms — upper bound normal native T1 myocardium
ECV_NORM_HIGH   = 32.0    # % — ECV above this suggests diffuse fibrosis

# add_cardiac reads the module outputs directly: CardiacResult.t1_map goes to
# the t1_native column (t1_contrast="native"; "post" would file it as
# t1_post), t2star_map → t2star_cardiac, ecv_map → ecv (fraction), and its
# method is added as the t1_method column.  The R2* map from fit_t2star and
# the post-contrast T1 map are merged into the same row.
qs = QuantSummary()
qs.add_cardiac(
    {**dataclasses.asdict(result),       # t1_map, t2star_map, ecv_map, method
     "r2star_map": r2star_map,           # s⁻¹, from fit_t2star
     "t1_post":    t1_post},             # ms, post-contrast MOLLI
    t1_contrast = "native",
    roi_mask   = myo_mask,
    subject_id = SUBJECT_ID,
    session_id = SESSION_ID,
    roi_label  = "myocardium",
    extra_cols = {
        "haematocrit":    HAEMATOCRIT,
        "t1star_median_ms": float(np.median(t1_star[myo_mask])),
        "ti_scheme":      "MOLLI_7TI",
        "echo_scheme":    "mGRE_6TE",
        "n_myo_voxels":   int(myo_mask.sum()),
        "t1_corr_median": float(np.median(t1_corr[myo_mask])),
        "ecv_median_pct": float(100 * np.median(ecv_map[myo_mask])),
    },
)

print(repr(qs))
qs_csv = qs.write(os.path.join(OUTDIR,
                               f"{SUBJECT_ID}_{SESSION_ID}_cardiac_summary.csv"))
print(f"\n  QuantSummary CSV: {qs_csv}")

# Clinical report — flag abnormal segments
report_lines = [
    f"Cardiac Mapping Report — {SUBJECT_ID}  Session: {SESSION_ID}",
    "=" * 60,
    f"Haematocrit: {HAEMATOCRIT:.2f}",
    f"Normative range (3T): T1 {T1_NORM_LOW_3T:.0f}–{T1_NORM_HIGH_3T:.0f} ms  "
    f"|  ECV < {ECV_NORM_HIGH:.0f} %",
    "",
    f"{'Seg':>3}  {'Name':<30}  {'T1 (ms)':>9}  {'ECV (%)':>8}  Status",
    "─" * 65,
]

n_abnormal = 0
for seg_id in range(1, 17):
    if seg_id not in seg_t1s:
        continue
    t1_v  = seg_t1s[seg_id]
    ecv_v = seg_ecvs[seg_id]
    flags = []
    if not (T1_NORM_LOW_3T <= t1_v <= T1_NORM_HIGH_3T):
        flags.append("T1-abnormal")
    if ecv_v > ECV_NORM_HIGH:
        flags.append("ECV-elevated")
    status = ", ".join(flags) if flags else "NORMAL"
    if flags:
        n_abnormal += 1
    seg_name = AHA_SEGMENT_NAMES[seg_id]
    report_lines.append(
        f"  {seg_id:>3}  {seg_name:<30}  {t1_v:>7.0f}ms  "
        f"{ecv_v:>7.1f}%   {status}"
    )

report_lines += [
    "",
    f"Summary: {n_abnormal} / {len(seg_t1s)} segments outside normative range.",
    ("OVERALL: ABNORMAL — further clinical evaluation recommended."
     if n_abnormal > 0 else "OVERALL: NORMAL"),
    "",
]

report_path = os.path.join(OUTDIR,
                           f"{SUBJECT_ID}_{SESSION_ID}_clinical_report.txt")
with open(report_path, "w") as fh:
    fh.write("\n".join(report_lines))

for line in report_lines:
    print(" ", line)

print(f"\n  Clinical report saved: {report_path}")
print(f"\nAll outputs in: {OUTDIR}")
