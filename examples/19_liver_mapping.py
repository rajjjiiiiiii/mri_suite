"""
Example 19 — Liver Quantitative MRI Mapping (liver_mapping.py)
===============================================================
Complete quantitative liver MRI pipeline: R2* mapping from multi-echo
gradient-echo data, liver iron concentration (LIC) estimation, Dixon
proton-density fat fraction (PDFF), hepatic steatosis grading, iron
overload grading, and a combined clinical summary.

Pipeline stages
---------------
  1.  Load multi-echo GRE series and specify echo times
  2.  Log-linear R2* fit → R2* map, T2* map, S0 map
  3.  Liver iron concentration (Wood 2005 R2*–LIC calibration, 1.5 T)
  4.  Iron overload grading (0–4) with clinical thresholds
  5.  Magnitude Dixon PDFF estimation (closed-form and multi-peak NLLS)
  6.  Hepatic steatosis grading (0–3) with clinical thresholds
  7.  Combined LiverResult summary and clinical report printout
  8.  QuantSummary integration

Physics background
------------------
  R2* = 1/T2* (s⁻¹): the effective transverse relaxation rate of the MRI
  signal.  In the liver, excess iron shortens T2* because paramagnetic iron
  (ferritin, haemosiderin) creates microscopic field gradients that accelerate
  spin dephasing.  R2* is linearly related to tissue iron concentration over
  the clinically relevant range (Wood 2005).

  Multi-echo GRE signal model (in the absence of fat):
    S(TE_n) = S₀ · exp(−TE_n · R2*)
  Taking the natural logarithm:
    ln S(TE_n) = ln S₀ − TE_n · R2*
  This is a linear system in [ln S₀, R2*], solved by ordinary least-squares
  from log-transformed signal magnitudes at N echoes.

  Note: when steatosis is present the signal model must account for the fat-
  water beating pattern (signal magnitude oscillates with TE at the fat-water
  frequency difference Δf ≈ 217 Hz at 1.5T, 434 Hz at 3T).  A log-linear
  fit to all echoes is biased in fatty livers, so the R2* that feeds the
  iron estimate is fitted to the in-phase echoes only (step 2); the
  magnitude Dixon fit in step 5 does the same, and complex fitting avoids
  the problem altogether.

  Liver iron concentration — Wood JC et al., Blood 2005;106:1460–1465
  (liver-biopsy calibration of GRE R2* at 1.5 T, transfusional siderosis):
    LIC (mg Fe/g dry wt) = 0.0254 · R2* (s⁻¹) + 0.202
  estimate_lic(model="wood2005") applies this line and clips to [0, 40] mg/g;
  it has no fat correction.  The calibration holds at 1.5 T only — R2* scales
  roughly linearly with field, so 3 T R2* fed into it would about double the
  LIC (estimate_lic logs a warning when field_T is not 1.5).  The library has
  no verified 3 T R2*–LIC calibration (its "rydahl2018" option has no
  traceable source), which is why this example is a 1.5 T acquisition.

  Iron overload grading (grade_iron_overload, on the ROI-mean LIC):
    Grade 0 (normal):    LIC < 1.8 mg Fe/g dry weight
    Grade 1 (mild):      LIC 1.8–3.2 mg/g
    Grade 2 (moderate):  LIC 3.2–7.0 mg/g
    Grade 3 (severe):    LIC 7.0–15.0 mg/g
    Grade 4 (massive):   LIC ≥ 15.0 mg/g  — risk of cardiac iron deposition

  Dixon PDFF (proton-density fat fraction):
    Magnitude Dixon uses echoes at fat-water in-phase (IP) and opposed-phase
    (OP) times:
      PDFF = (IP − OP) / (2 · IP)
    compute_pdff_dixon (≥ 4 magnitude echoes) expects the echoes to alternate
    IP / OP starting in phase; it fits R2* to the IP echoes, takes IP at
    TE = 0 from that fit and the decay-corrected second (OP) echo.  This
    closed form assumes a single fat peak and reads ~0.04–0.06 low on real fat;
    compute_pdff_dixon(fat_model="multi_peak") fits the Hamilton 2011 liver fat spectrum
    and is the accurate magnitude option.  PDFF > 5.56% is the MRI threshold
    for steatosis (Szczepaniak 2005).

  Hepatic steatosis grading (grade_hepatic_steatosis, on the ROI-mean PDFF;
  Kleiner 2005 cut-offs):
    Grade 0 (none):     PDFF < 5%
    Grade 1 (mild):     PDFF 5–33%
    Grade 2 (moderate): PDFF 33–66%
    Grade 3 (severe):   PDFF ≥ 66%
  These are histological cut-offs; MRI-PDFF-calibrated cut-offs are lower
  (e.g. Tang 2013: 6.4 / 17.4 / 22.1 %).

Analysis notes
--------------
  - Echo times: magnitude Dixon needs echoes alternating in-phase /
    opposed-phase starting in phase — at 1.5T in phase every ~4.6 ms, so
    TE₁ ≈ 4.6 ms and ΔTE ≈ 2.3 ms.  That suits normal to moderately
    iron-loaded livers (T2* ≳ 4 ms).  Severe overload (T2* < 2–3 ms) has
    decayed by TE₁ = 4.6 ms; it needs a separate short-TE R2* series
    (TE₁ < 1 ms, ΔTE < 1 ms, as in Wood 2005), whose R2* map goes to
    estimate_lic the same way.
  - Liver ROI should be placed to avoid vessels, bile ducts, and lesions.
    Automatic liver segmentation (e.g. TotalSegmentator) is preferred over
    manual ROI for reproducibility.
  - At TE > 1/Δf the signal magnitude is not monotonically decreasing with TE
    in steatotic livers; use complex GRE data and a fat-water separation
    algorithm (e.g. IDEAL, graph-cut) for accurate PDFF.
  - Scan breath-hold at end-expiration to minimise motion artefact; free-
    breathing acquisitions require respiratory navigator gating.
  - For LIC validation, consider reference standard MRI liver biopsy (dry
    weight iron, AAS measurement) when LIC > 10 mg/g.
"""

from __future__ import annotations

import logging
import os
import numpy as np
import matplotlib.pyplot as plt

import dataclasses

from mri_suite.mapping.body.liver_mapping import (
    # R2* fitting
    fit_r2star,
    # Iron quantification
    estimate_lic,
    # Dixon PDFF
    compute_pdff_dixon,
    # Grading functions
    grade_hepatic_steatosis,
    grade_iron_overload,
    # Result dataclass
    LiverResult,
)
from mri_suite.clinical.study_summary import QuantSummary

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths and acquisition parameters — replace with real files
# ─────────────────────────────────────────────────────────────────────────────

# 4-D multi-echo GRE NIfTI: (x, y, z, n_echoes)
MECHO_GRE = "data/sub01_mGRE.nii.gz"

# Echo times in milliseconds (must match the number of volumes in MECHO_GRE).
# Magnitude Dixon needs echoes alternating in-phase / opposed-phase, starting
# in phase: at 1.5T fat and water are in phase every ~4.6 ms, so ΔTE ≈ 2.3 ms.
# compute_pdff_dixon checks this (ValueError for the wrong order or field,
# UserWarning when the timing is only approximate).
TE_MS = [4.60, 6.90, 9.20, 11.50, 13.80, 16.10]

# Binary liver ROI mask (same grid as mGRE)
LIVER_MASK = "data/sub01_liver_mask.nii.gz"

# Optional: T1w anatomical for report overlay
T1W_IMAGE = "data/sub01_T1w.nii.gz"

OUTDIR     = "./liver/"
SUBJECT_ID = "sub01"
SESSION_ID = "BL"
FIELD_T    = 1.5   # scanner field strength (Tesla) — Wood 2005 LIC is a 1.5T calibration

os.makedirs(OUTDIR, exist_ok=True)

TE_MS = np.array(TE_MS, dtype=np.float64)   # the liver functions take ms
N_ECHOES = len(TE_MS)
IP_IDX   = np.arange(0, N_ECHOES, 2)          # in-phase echoes (0, 2, 4, ...)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load multi-echo GRE series
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. Load multi-echo GRE series")
print("=" * 60)

import ants

gre_img  = ants.image_read(MECHO_GRE)
gre_arr  = gre_img.numpy().astype(np.float32)   # (x, y, z, n_echoes)
vox_mm   = np.array(gre_img.spacing[:3])

liver_img  = ants.image_read(LIVER_MASK)
liver_mask = liver_img.numpy().astype(bool)      # boolean liver ROI

assert gre_arr.shape[3] == N_ECHOES, (
    f"mGRE has {gre_arr.shape[3]} echoes but {N_ECHOES} TEs were specified."
)
assert gre_arr.shape[:3] == liver_mask.shape, (
    f"mGRE grid {gre_arr.shape[:3]} ≠ liver mask {liver_mask.shape}"
)

vol_shape  = gre_arr.shape[:3]
n_liver_vox = liver_mask.sum()

print(f"\n  mGRE shape:          {gre_arr.shape}  (x, y, z, echoes)")
print(f"  Voxel size (mm):     {vox_mm}")
print(f"  Echo times (ms):     {TE_MS.tolist()}")
print(f"  Liver ROI voxels:    {n_liver_vox:,}")
print(f"  Liver volume (cm³):  {n_liver_vox * np.prod(vox_mm) / 1000:.1f}")

# Signal decay check on the last in-phase echo relative to the first (the
# opposed-phase echoes also dip with fat).  Normal liver at 1.5T
# (R2* ≈ 30–50 s⁻¹) over ΔTE = 9.2 ms: ratio ≈ 0.63–0.76.
ip_last = IP_IDX[-1]
s_ratio = (gre_arr[:, :, :, ip_last][liver_mask].mean() /
           np.maximum(gre_arr[:, :, :, 0][liver_mask].mean(), 1.0))
print(f"\n  Signal ratio S(TE{ip_last + 1})/S(TE1) (in-phase): {s_ratio:.3f}"
      f"  (< 0.55, i.e. R2* ≳ 65 s⁻¹, suggests iron overload; "
      f"> 0.95 may indicate noise floor)")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Log-linear R2* fit → R2* map, T2* map, S0 map
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. Log-linear R2* fit (voxelwise OLS)")
print("=" * 60)

# Log-linear model: ln S(TE) = ln S₀ − R2* · TE
# OLS solution:
#   [ln S₀,  R2*] = (Xᵀ X)⁻¹ Xᵀ ln S
# where X = [1, -TE₁; 1, -TE₂; ...; 1, -TE_N]
#
# Only voxels in the mask with all-finite, all-positive echoes are fitted;
# the rest are 0.  TE is converted from ms to s internally, so R2* is in s⁻¹.
# R2* is clipped to [0, 2000] s⁻¹ to reject physically implausible values.

r2star_out = fit_r2star(
    multi_echo_image = gre_arr,      # (x, y, z, n_echoes) array or NIfTI path
    te_ms            = TE_MS,        # echo times in ms
    mask             = liver_mask,
    outdir           = OUTDIR,       # writes r2star_map / t2star_map / s0_map NIfTIs
)

r2star_map = r2star_out["r2star_map"]      # (x, y, z) in s⁻¹
t2star_map = r2star_out["t2star_map"]      # (x, y, z) in ms  (= 1000/R2*)
s0_map     = r2star_out["s0_map"]          # (x, y, z) extrapolated signal at TE=0
fit_resid  = r2star_out["r2star_std_map"]  # (x, y, z) residual std of the log-linear fit

r2_liver   = r2star_map[liver_mask]
t2_liver   = t2star_map[liver_mask]

# The same fit on the in-phase echoes only (TE = n · 4.6 ms at 1.5T) is not
# biased by the fat–water beating.  This is the R2* used for the iron
# estimate in step 3.  outdir="" keeps it from overwriting the files above.
r2star_ip_fit = fit_r2star(
    multi_echo_image = gre_arr[..., IP_IDX],
    te_ms            = TE_MS[IP_IDX],
    mask             = liver_mask,
    outdir           = "",
)
r2star_ipmap = r2star_ip_fit["r2star_map"]  # (x, y, z) in s⁻¹
r2_ip_liver  = r2star_ipmap[liver_mask]

print(f"\n  R2* map (liver ROI):")
print(f"    Mean:    {r2_liver.mean():.1f} s⁻¹  (T2* = {1000/r2_liver.mean():.1f} ms)")
print(f"    Std:     {r2_liver.std():.1f} s⁻¹")
print(f"    Median:  {np.median(r2_liver):.1f} s⁻¹  "
      f"(T2* = {1000/np.median(r2_liver):.1f} ms)")
print(f"    Max:     {r2_liver.max():.1f} s⁻¹")
print(f"\n  T2* map (liver ROI):")
print(f"    Mean:    {t2_liver.mean():.2f} ms")
print(f"    Min:     {t2_liver.min():.2f} ms  "
      f"({'severe iron overload' if t2_liver.min() < 2 else 'within measurable range'})")
med_resid = np.median(fit_resid[liver_mask])
print(f"\n  Fit quality (median residual std of ln S): {med_resid:.4f}  "
      f"({'excellent' if med_resid < 0.02 else 'acceptable' if med_resid < 0.05 else 'poor — check data quality / fat oscillation'})")
print(f"\n  In-phase-echo R2* (liver mean): {r2_ip_liver.mean():.1f} s⁻¹  "
      f"(all echoes: {r2_liver.mean():.1f} s⁻¹; the difference is fat bias)")
print(f"\n  Reference: normal liver at 1.5T R2* ≈ 30–50 s⁻¹ (T2* ≈ 20–35 ms).")
print(f"  With Wood 2005, LIC 1.8 / 3.2 / 7 / 15 mg/g ↔ R2* ≈ "
      f"{', '.join(f'{(t - 0.202) / 0.0254:.0f}' for t in (1.8, 3.2, 7.0, 15.0))} s⁻¹.")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Liver iron concentration — Wood 2005 calibration (1.5T)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. Liver iron concentration (LIC) estimation")
print("=" * 60)

# Wood JC et al., Blood 2005;106:1460–1465 — GRE R2* against biopsy LIC at
# 1.5T:   LIC (mg Fe/g dry wt) = 0.0254 · R2* + 0.202
#
# estimate_lic applies one model per call.  field_T is not used in the
# arithmetic; it is compared with the model's calibration field and a warning
# is logged on a mismatch (wood2005 at 3T would roughly double the LIC).  LIC
# is clipped to [0, 40] mg/g and zeroed outside the mask; grade_map holds the
# voxelwise grade (thresholds as in step 4).
#
# Other models: "st_pierre2005" is the FerriScan spin-echo R2 calibration and
# needs an R2 map, not GRE R2* (it warns); "rydahl2018" is a 3T line with no
# verified published source and is not used here.

lic_out = estimate_lic(
    r2star_map = r2star_ipmap,      # in-phase-echo R2* (s⁻¹), 1.5T
    field_T    = FIELD_T,
    model      = "wood2005",
    mask       = liver_mask,
)

lic_map     = lic_out["lic_map"]     # (x, y, z) mg Fe/g dry weight
lic_liver   = lic_map[liver_mask]

print(f"\n  LIC — {lic_out['model_used']} at {lic_out['field_T']} T (liver ROI):")
print(f"    Mean:    {lic_liver.mean():.3f} mg Fe/g dry wt")
print(f"    Median:  {np.median(lic_liver):.3f} mg Fe/g")
print(f"    Std:     {lic_liver.std():.3f} mg Fe/g")
print(f"    Max:     {lic_liver.max():.3f} mg Fe/g")
grade_counts = np.bincount(lic_out["grade_map"][liver_mask], minlength=5)
print(f"    Voxels per grade 0–4: {grade_counts.tolist()}")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Iron overload grading (0–4)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. Iron overload grading (0–4)")
print("=" * 60)

# grade_iron_overload operates on the mean LIC within the liver ROI
# (the LIC model is whichever produced lic_map):
#   Grade 0 (normal):   LIC < 1.8 mg Fe/g
#   Grade 1 (mild):     LIC 1.8–3.2 mg/g
#   Grade 2 (moderate): LIC 3.2–7.0 mg/g
#   Grade 3 (severe):   LIC 7.0–15.0 mg/g
#   Grade 4 (massive):  LIC ≥ 15.0 mg/g

iron_grade = grade_iron_overload(lic_map=lic_map, mask=liver_mask)

grade_labels = {0: "Normal", 1: "Mild", 2: "Moderate",
                3: "Severe", 4: "Massive"}

print(f"\n  Iron overload grade thresholds (LIC, mg Fe/g dry weight):")
print(f"    Grade 0 (normal):   < 1.8")
print(f"    Grade 1 (mild):     1.8 – 3.2")
print(f"    Grade 2 (moderate): 3.2 – 7.0")
print(f"    Grade 3 (severe):   7.0 – 15.0")
print(f"    Grade 4 (massive):  ≥ 15.0")
print(f"\n  Result (Wood 2005 LIC):")
print(f"    Mean LIC:    {iron_grade['mean_lic']:.3f} mg/g")
print(f"    Grade:       {iron_grade['grade']}  "
      f"— {iron_grade['grade_str']}")

# Clinical action thresholds
lic_report = iron_grade["mean_lic"]
print(f"\n  Clinical management (LIC = {lic_report:.2f} mg/g):")
if lic_report < 1.8:
    print(f"    No iron chelation therapy required.  Annual follow-up.")
elif lic_report < 3.2:
    print(f"    Mild overload: consider iron chelation; increase surveillance.")
elif lic_report < 7.0:
    print(f"    Moderate overload: initiate or intensify chelation therapy.")
elif lic_report < 15.0:
    print(f"    Severe overload: urgent chelation; assess cardiac iron (T2*).")
else:
    print(f"    MASSIVE overload (≥15 mg/g): immediate chelation; cardiac MRI")
    print(f"    and hepatology consultation required.")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Magnitude Dixon PDFF estimation
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. Magnitude Dixon PDFF estimation")
print("=" * 60)

# Magnitude Dixon: water and fat signals add at in-phase (IP) echo times and
# subtract at opposed-phase (OP) echo times.
#
# At 1.5T (Δf ≈ −217 Hz for the main fat peak): IP every ~4.6 ms (4.60, 9.20,
# 13.80 ms), OP half-way between (6.90, 11.50, 16.10 ms).  The 6-echo protocol
# above alternates IP / OP starting in phase, which is what compute_pdff_dixon
# assumes for magnitude data.  It checks the TEs against b0_T first
# (core.fitting.check_dixon_echo_timing): ValueError if an echo is nearer the
# opposite condition (wrong order or wrong b0_T), UserWarning if one is more
# than 0.1 cycle off.  With more than 3 echoes:
#   R2* from a log-linear fit to the IP echoes (indices 0, 2, 4)
#   IP  = that fit at TE = 0
#   OP  = second echo (index 1) corrected for R2* decay
#   PDFF = (IP − OP) / (2 · IP), clipped to [0, 1]
# With exactly 3 echoes it uses the raw first (IP) and second (OP) echoes.
# Complex input (a complex array) is fitted with the complex model instead.
#
# The closed form assumes a single fat peak and reads ~0.04–0.06 low on real fat,
# so we also run it with fat_model="multi_peak", which fits
# |W + F·Ψ(TE)|·exp(−R2*·TE) voxel by voxel with the Hamilton 2011 liver fat
# spectrum (FAT_PEAKS_LIVER).  Complex input would get the complex multi-peak
# fit instead, which also covers PDFF above 0.5.

pdff_dixon_out = compute_pdff_dixon(
    multi_echo_image = gre_arr,    # (x, y, z, n_echoes) magnitude
    te_ms            = TE_MS,      # echo times (ms)
    b0_T             = FIELD_T,    # field used to check the IP/OP echo timing
    mask             = liver_mask,
    outdir           = OUTDIR,     # writes pdff_map / water_map / fat_map NIfTIs
)
pdff_dixon = pdff_dixon_out["pdff_map"]      # (x, y, z) fraction [0, 1]
r2star_ip  = pdff_dixon_out["r2star_map"]    # R2* from the in-phase echoes (s⁻¹)

pdff_mp_out = compute_pdff_dixon(
    multi_echo_image = gre_arr,
    te_ms            = TE_MS,
    b0_T             = FIELD_T,
    fat_model        = "multi_peak",   # Hamilton 2011 liver fat spectrum
    mask             = liver_mask,
    outdir           = "",             # "" → no NIfTI output
)
# Magnitude data cannot tell fat from water, so this fit stays on the
# PDFF ≤ 0.5 branch.
pdff_map    = pdff_mp_out["pdff_map"]   # (x, y, z) fraction [0, 1]
pdff_pct    = pdff_map * 100            # convert to %
pdff_liver  = pdff_pct[liver_mask]

print(f"\n  Closed-form Dixon PDFF (liver ROI): "
      f"mean {pdff_dixon[liver_mask].mean() * 100:.2f}%")
print(f"  Multi-peak NLLS PDFF (liver ROI):")
print(f"    Mean:    {pdff_liver.mean():.2f}%")
print(f"    Median:  {np.median(pdff_liver):.2f}%")
print(f"    Std:     {pdff_liver.std():.2f}%")
print(f"    Max:     {pdff_liver.max():.2f}%")
print(f"\n  Steatosis threshold (MRI-PDFF): PDFF > 5.56%")
print(f"  Fraction of liver voxels above threshold: "
      f"{(pdff_liver > 5.56).sum() / len(pdff_liver) * 100:.1f}%")

# The Dixon fit's R2* also comes from the in-phase echoes, so it should agree
# with the in-phase fit of step 2 that fed the LIC (the multi-peak fit models
# the fat spectrum as well), and both differ from the biased all-echo fit.
print(f"\n  R2* (liver mean): all-echo fit {r2_liver.mean():.1f} s⁻¹  |  "
      f"Dixon in-phase {r2star_ip[liver_mask].mean():.1f} s⁻¹  |  "
      f"multi-peak {pdff_mp_out["r2star_map"][liver_mask].mean():.1f} s⁻¹")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Hepatic steatosis grading (0–3)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. Hepatic steatosis grading (0–3)")
print("=" * 60)

# grade_hepatic_steatosis uses the mean PDFF (fraction in, percent out) in the
# liver ROI with Kleiner 2005 cut-offs:
#   Grade 0 (none):      PDFF < 5%
#   Grade 1 (mild):      PDFF 5–33%
#   Grade 2 (moderate):  PDFF 33–66%
#   Grade 3 (severe):    PDFF ≥ 66%
#
# These are the histological steatosis grade boundaries S0–S3 of the NAS
# (NAFLD Activity Score, Kleiner 2005).  MRI-PDFF-calibrated boundaries are
# lower (Tang 2013: 6.4 / 17.4 / 22.1 %), so moderate/severe grades here are
# conservative.

steatosis_out = grade_hepatic_steatosis(
    pdff_map = pdff_map,
    mask     = liver_mask,
)

steatosis_labels = {0: "None (S0)", 1: "Mild (S1)",
                    2: "Moderate (S2)", 3: "Severe (S3)"}

print(f"\n  Steatosis grade thresholds (PDFF, Kleiner 2005):")
print(f"    Grade 0 (S0):  PDFF < 5%")
print(f"    Grade 1 (S1):  5% – 33%")
print(f"    Grade 2 (S2):  33% – 66%")
print(f"    Grade 3 (S3):  ≥ 66%")
print(f"\n  Result:")
print(f"    Mean PDFF:   {steatosis_out['mean_pdff_pct']:.2f}%")
print(f"    Grade:       {steatosis_out['grade']}  "
      f"— {steatosis_labels[steatosis_out['grade']]}")

pdff_report = steatosis_out["mean_pdff_pct"]
print(f"\n  Clinical management (mean PDFF = {pdff_report:.1f}%):")
if steatosis_out["grade"] == 0:
    print(f"    No steatosis.  Maintain healthy weight and lifestyle.")
elif steatosis_out["grade"] == 1:
    print(f"    Mild steatosis (S1): lifestyle intervention, metabolic workup.")
elif steatosis_out["grade"] == 2:
    print(f"    Moderate steatosis (S2): assess for NASH (MRE/biopsy).")
else:
    print(f"    Severe steatosis (S3): urgent hepatology referral; NASH/fibrosis")
    print(f"    evaluation required (MRE elastography, consider FIB-4 score).")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  LiverResult dataclass assembly and clinical report
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. LiverResult assembly and clinical report")
print("=" * 60)

# LiverResult holds the four maps and two grades; subject/session and
# acquisition details are kept alongside it.  The R2*/T2* stored are the
# in-phase-echo fit that the LIC was computed from.
result = LiverResult(
    r2star_map      = r2star_ipmap,
    t2star_map      = r2star_ip_fit["t2star_map"],
    lic_map         = lic_map,             # Wood 2005 (1.5T calibration)
    pdff_map        = pdff_map,            # multi-peak NLLS
    steatosis_grade = steatosis_out["grade"],
    iron_grade      = iron_grade["grade"],
)

# Print structured clinical report
print(f"\n  ===================================")
print(f"  Liver Quantitative MRI Report")
print(f"  ===================================")
print(f"  Subject:  {SUBJECT_ID}   Session: {SESSION_ID}")
print(f"  Field:    {FIELD_T} T     Echoes: {N_ECHOES}")
print(f"  TE (ms):  {TE_MS.tolist()}")
print(f"\n  --- R2*/T2* ---")
print(f"  R2* median: {np.median(r2_ip_liver):.1f} s⁻¹   "
      f"(T2* = {1000/np.median(r2_ip_liver):.2f} ms)   [in-phase echoes]")
print(f"  R2* mean:   {r2_ip_liver.mean():.1f} s⁻¹  ±  {r2_ip_liver.std():.1f} s⁻¹")
print(f"\n  --- Iron ---")
print(f"  LIC (Wood 2005, 1.5T): {iron_grade['mean_lic']:.2f} mg Fe/g")
print(f"  Iron grade:      {result.iron_grade}  "
      f"— {grade_labels[result.iron_grade]}")
print(f"\n  --- Fat ---")
print(f"  PDFF mean:   {steatosis_out['mean_pdff_pct']:.1f}%  ±  {pdff_liver.std():.1f}%")
print(f"  PDFF median: {np.median(pdff_liver):.1f}%")
print(f"  Steatosis grade: {result.steatosis_grade}  "
      f"— {steatosis_labels[result.steatosis_grade]}")
print(f"\n  --- Conclusion ---")
print(f"  Hepatic iron load:  {grade_labels[result.iron_grade]}")
print(f"  Hepatic steatosis:  {steatosis_labels[result.steatosis_grade]}")
if result.iron_grade >= 2 and result.steatosis_grade >= 2:
    print(f"\n  *** DUAL PATHOLOGY: moderate-to-severe iron AND steatosis ***")
    print(f"  Combined hepatic injury may accelerate fibrosis progression.")
    print(f"  Refer to hepatology; consider combined chelation + lifestyle Rx.")

# Save result (LiverResult has no save method; write its fields with numpy)
save_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_liver_result.npz")
np.savez_compressed(
    save_path,
    **dataclasses.asdict(result),
    r2star_all_echoes = r2star_map,
    liver_mask   = liver_mask,
    voxel_mm     = vox_mm,
    te_ms        = TE_MS,
    field_T      = FIELD_T,
)
print(f"\n  LiverResult saved to: {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation — R2*, T2*, PDFF, LIC maps
# ─────────────────────────────────────────────────────────────────────────────

mid_z = vol_shape[2] // 2

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.ravel()

def _slice(arr, z):
    return arr[:, :, z].T

# 1. First echo magnitude (anatomical reference)
im0 = axes[0].imshow(_slice(gre_arr[:, :, :, 0], mid_z),
                     cmap="gray", origin="lower", aspect="equal")
plt.colorbar(im0, ax=axes[0], label="Signal (a.u.)")
axes[0].contour(_slice(liver_mask.astype(np.float32), mid_z),
                levels=[0.5], colors="lime", linewidths=1.0)
axes[0].set_title(f"TE₁={TE_MS[0]} ms — liver ROI (green)")
axes[0].axis("off")

# 2. R2* map
r2_plot = np.where(liver_mask, r2star_map, np.nan)
im1 = axes[1].imshow(_slice(r2_plot, mid_z), cmap="hot",
                     vmin=0, vmax=500, origin="lower", aspect="equal")
plt.colorbar(im1, ax=axes[1], label="R2* (s⁻¹)")
axes[1].set_title("R2* map")
axes[1].axis("off")

# 3. T2* map
t2_plot = np.where(liver_mask, t2star_map, np.nan)
im2 = axes[2].imshow(_slice(t2_plot, mid_z), cmap="plasma",
                     vmin=0, vmax=40, origin="lower", aspect="equal")
plt.colorbar(im2, ax=axes[2], label="T2* (ms)")
axes[2].set_title("T2* map")
axes[2].axis("off")

# 4. PDFF map
pdff_plot = np.where(liver_mask, pdff_pct, np.nan)
im3 = axes[3].imshow(_slice(pdff_plot, mid_z), cmap="YlOrRd",
                     vmin=0, vmax=30, origin="lower", aspect="equal")
plt.colorbar(im3, ax=axes[3], label="PDFF (%)")
axes[3].set_title("PDFF (%) — multi-peak NLLS")
axes[3].axis("off")

# 5. LIC map (Wood 2005)
lic_plot = np.where(liver_mask, lic_map, np.nan)
im4 = axes[4].imshow(_slice(lic_plot, mid_z), cmap="Reds",
                     vmin=0, vmax=15, origin="lower", aspect="equal")
plt.colorbar(im4, ax=axes[4], label="LIC (mg/g)")
axes[4].set_title("LIC — Wood 2005 (1.5T)")
axes[4].axis("off")

# 6. Fit residual map (quality control)
res_plot = np.where(liver_mask, fit_resid, np.nan)
im5 = axes[5].imshow(_slice(res_plot, mid_z), cmap="RdYlGn_r",
                     vmin=0.0, vmax=0.1, origin="lower", aspect="equal")
plt.colorbar(im5, ax=axes[5], label="residual std of ln S")
axes[5].set_title("Log-linear fit residual")
axes[5].axis("off")

fig.suptitle(f"{SUBJECT_ID} — Liver Quantitative MRI  "
             f"(Iron grade {result.iron_grade}, Steatosis grade {result.steatosis_grade})",
             fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_liver_maps.png"),
            dpi=150)
plt.close(fig)
print(f"\n  Liver maps figure saved.")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  QuantSummary integration
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. QuantSummary integration")
print("=" * 60)

qs = QuantSummary()

# add_liver takes the LiverResult directly: its r2star_map / lic_map /
# pdff_map become the r2star / lic / pdff columns and its iron_grade and
# steatosis_grade are added as extra columns automatically.
qs.add_liver(
    result,
    roi_mask     = liver_mask,
    subject_id   = SUBJECT_ID,
    session_id   = SESSION_ID,
    extra_cols   = {
        "n_echoes":       N_ECHOES,
        "te1_ms":         float(TE_MS[0]),
        "te_last_ms":     float(TE_MS[-1]),
        "liver_vol_cm3":  float(n_liver_vox * np.prod(vox_mm) / 1000),
        "field_T":        FIELD_T,
        "lic_model":      lic_out["model_used"],
    },
)

print(repr(qs))
qs_csv = qs.write(os.path.join(OUTDIR,
                               f"{SUBJECT_ID}_{SESSION_ID}_liver_summary.csv"))
print(f"\n  QuantSummary CSV: {qs_csv}")

# ─────────────────────────────────────────────────────────────────────────────
# Multi-subject cohort loop skeleton
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("Multi-subject cohort loop skeleton")
print("=" * 60)

# For a multi-centre liver iron/steatosis study, parallelise this loop with
# joblib.Parallel.  Each subject contributes one row to the cohort CSV which
# can be linked to clinical metadata (serum ferritin, ALT, BMI) for
# regression analyses.

cohort = [
    {"id": "sub01", "sessions": ["BL", "FU12M"]},
    {"id": "sub02", "sessions": ["BL", "FU12M"]},
    {"id": "sub03", "sessions": ["BL"]},
    {"id": "sub04", "sessions": ["BL", "FU12M"]},
]

cohort_qs = QuantSummary()

for i_subj, subj in enumerate(cohort):
    sub_id = subj["id"]
    for i_ses, ses_id in enumerate(subj["sessions"]):
        # ── In practice: load real mGRE and liver mask, then run steps 2–6 ──
        # gre_path   = f"data/{sub_id}/{ses_id}_mGRE.nii.gz"
        # liver_path = f"data/{sub_id}/{ses_id}_liver_mask.nii.gz"
        # gre_arr_i  = ants.image_read(gre_path).numpy().astype(np.float32)
        # liver_i    = ants.image_read(liver_path).numpy().astype(bool)
        #
        # Simulate R2* and PDFF maps:
        rng_s = np.random.default_rng([i_subj, i_ses])   # reproducible per session
        sim_shape   = (24, 24, 12)
        sim_r2star  = rng_s.uniform(30, 200, sim_shape).astype(np.float32)
        sim_liver   = rng_s.random(sim_shape) > 0.50
        sim_pdff    = rng_s.uniform(0.02, 0.25, sim_shape).astype(np.float32)  # fraction

        lic_i   = estimate_lic(sim_r2star, field_T=FIELD_T, model="wood2005",
                               mask=sim_liver)
        sim_lic = lic_i["lic_map"]
        iron_g  = grade_iron_overload(sim_lic, sim_liver)["grade"]
        fat_g   = grade_hepatic_steatosis(sim_pdff, sim_liver)["grade"]

        median_r2   = float(np.median(sim_r2star[sim_liver]))
        median_lic  = float(np.median(sim_lic[sim_liver]))
        median_pdff = float(np.median(sim_pdff[sim_liver]) * 100)

        # Module outputs can be merged and passed as is: lic_map from
        # estimate_lic, r2star_map from fit_r2star, pdff_map from the Dixon fit.
        cohort_qs.add_liver(
            {"r2star_map": sim_r2star, "pdff_map": sim_pdff, **lic_i},
            roi_mask   = sim_liver,
            subject_id = sub_id,
            session_id = ses_id,
            extra_cols = {"iron_grade": iron_g, "steatosis_grade": fat_g},
        )

        print(f"  {sub_id}  {ses_id}: "
              f"R2*={median_r2:.1f} s⁻¹  "
              f"LIC={median_lic:.2f} mg/g (grade {iron_g})  "
              f"PDFF={median_pdff:.1f}% (grade {fat_g})")

cohort_csv = cohort_qs.write(os.path.join(OUTDIR,
                                          "cohort_liver_summary.csv"))
print(f"\n  Cohort QuantSummary: {len(cohort_qs)} rows → {cohort_csv}")

# Group-level summary: prevalence of iron overload and steatosis
rows = cohort_qs.rows
n_iron_pos = sum(r["iron_grade"] >= 1 for r in rows)
n_fat_pos  = sum(r["steatosis_grade"] >= 1 for r in rows)
print(f"\n  Cohort prevalences (all sessions):")
print(f"    Iron overload (grade ≥ 1): {n_iron_pos}/{len(rows)} "
      f"({n_iron_pos/len(rows)*100:.0f}%)")
print(f"    Steatosis (grade ≥ 1):     {n_fat_pos}/{len(rows)} "
      f"({n_fat_pos/len(rows)*100:.0f}%)")

print(f"\nAll outputs in: {OUTDIR}")
