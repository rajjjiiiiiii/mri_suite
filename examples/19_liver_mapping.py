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
  3.  Liver iron concentration: Wood2005 and Rydahl2018 models
  4.  Iron overload grading (0–4) with clinical thresholds
  5.  3-point Dixon PDFF estimation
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
  frequency difference Δf ≈ 220 Hz at 1.5T, 440 Hz at 3T).  The log-linear
  fit overestimates R2* in fatty livers; use complex-fitting or the Rydahl
  model which includes a bias-correction term.

  Liver iron concentration — Wood2005 model (validated for β-thalassaemia):
    LIC (mg Fe/g dry wt) = (R2* − 0.202) / 0.0254
    Valid range: R2* ∈ [5, 1800] s⁻¹ (LIC ∈ 0–70 mg/g)

  Rydahl2018 model (validated at 1.5T and 3T, includes fat correction):
    LIC = a · (R2*)^b · correction_factor(PDFF)
    a, b are field-strength-dependent coefficients from Rydahl 2018.

  Iron overload grading (clinical consensus, Tanner 2007):
    Grade 0 (normal):    LIC < 1.8 mg Fe/g dry weight
    Grade 1 (mild):      LIC 1.8–3.2 mg/g
    Grade 2 (moderate):  LIC 3.2–7.0 mg/g
    Grade 3 (severe):    LIC 7.0–15.0 mg/g
    Grade 4 (critical):  LIC > 15.0 mg/g  — risk of cardiac iron deposition

  Dixon PDFF (proton-density fat fraction):
    3-point Dixon uses three images at TE spacing matched to fat-water in-
    phase (IP) and opposed-phase (OP):
      PDFF = (IP − OP) / (2 · IP)   [noise-corrected variant]
    where IP and OP are the in-phase and first opposed-phase echo magnitudes.
    This is a simplified estimate; PDFF > 5.56% is the MRI threshold for
    steatosis (QIBA 2018).

  Hepatic steatosis grading (Dixon PDFF, adapted from Reeder 2011):
    Grade 0 (normal):   PDFF < 5.56%
    Grade 1 (mild):     PDFF 5.56–17.4%
    Grade 2 (moderate): PDFF 17.4–22.1%
    Grade 3 (severe):   PDFF > 22.1%

Analysis notes
--------------
  - Echo times for reliable R2* mapping at 3T: TE₁ ≈ 1–2 ms, ΔTE ≈ 2 ms,
    ≥6 echoes to sample both short T2* (iron-loaded livers, T2* < 5 ms) and
    long T2* (normal liver, T2* ~ 25–30 ms at 3T).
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

import os
import numpy as np
import matplotlib.pyplot as plt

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

# ─────────────────────────────────────────────────────────────────────────────
# Paths and acquisition parameters — replace with real files
# ─────────────────────────────────────────────────────────────────────────────

# 4-D multi-echo GRE NIfTI: (x, y, z, n_echoes)
MECHO_GRE = "data/sub01_mGRE.nii.gz"

# Echo times in milliseconds (must match the number of volumes in MECHO_GRE)
TE_MS = [2.38, 4.76, 7.14, 9.52, 11.90, 14.28]

# Binary liver ROI mask (same grid as mGRE)
LIVER_MASK = "data/sub01_liver_mask.nii.gz"

# Optional: T1w anatomical for report overlay
T1W_IMAGE = "data/sub01_T1w.nii.gz"

OUTDIR     = "./liver/"
SUBJECT_ID = "sub01"
SESSION_ID = "BL"
FIELD_T    = 3.0   # scanner field strength (Tesla)

os.makedirs(OUTDIR, exist_ok=True)

TE_MS = np.array(TE_MS, dtype=np.float64)
TE_S  = TE_MS / 1000.0    # convert to seconds for R2* computation
N_ECHOES = len(TE_S)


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

# Signal decay check: for a normal liver at 3T, S(TE1)/S(TE6) ~ 0.75–0.85
s_ratio = (gre_arr[:, :, :, 0][liver_mask].mean() /
           np.maximum(gre_arr[:, :, :, -1][liver_mask].mean(), 1.0))
print(f"\n  Signal ratio S(TE1)/S(TE{N_ECHOES}): {s_ratio:.3f}"
      f"  (< 0.5 suggests iron overload; > 0.95 may indicate noise floor)")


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
# Voxels with any echo signal < noise_floor or non-finite log are excluded.
# R2* is clipped to [0, 2000] s⁻¹ to reject physically implausible values.

r2star_out = fit_r2star(
    signal_arr   = gre_arr,          # (x, y, z, n_echoes)
    te_s         = TE_S,             # echo times in seconds
    mask         = liver_mask,
    noise_floor  = 20.0,             # minimum signal to include in fit
    r2star_max   = 2000.0,           # s⁻¹ clip upper bound
    method       = "loglinear",      # alternative: "nlls" for nonlinear LS
)

r2star_map = r2star_out["r2star"]    # (x, y, z) in s⁻¹
t2star_map = r2star_out["t2star"]    # (x, y, z) in ms  (= 1000/R2*)
s0_map     = r2star_out["s0"]        # (x, y, z) extrapolated signal at TE=0
fit_r2     = r2star_out["r_squared"] # (x, y, z) R² of per-voxel log-linear fit

r2_liver   = r2star_map[liver_mask]
t2_liver   = t2star_map[liver_mask]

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
print(f"\n  Fit quality (R² median): {np.median(fit_r2[liver_mask]):.4f}  "
      f"({'excellent' if np.median(fit_r2[liver_mask]) > 0.99 else 'acceptable' if np.median(fit_r2[liver_mask]) > 0.95 else 'poor — check data quality'})")
print(f"\n  Reference: normal liver T2* at 3T ≈ 25–35 ms  (R2* ≈ 30–40 s⁻¹).")
print(f"  T2* < 6 ms (R2* > 167 s⁻¹) indicates significant iron overload.")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Liver iron concentration — Wood2005 and Rydahl2018 models
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. Liver iron concentration (LIC) estimation")
print("=" * 60)

# Wood2005 linear model (β-thalassaemia, validated at 1.5T):
#   LIC (mg Fe/g dry wt) = (R2* − 0.202) / 0.0254
#   Uncertainty: ±0.3 mg/g (1 SD) at LIC = 5 mg/g
#
# Rydahl2018 power-law model (validated at 1.5T and 3T, corrects for fat):
#   LIC = a · (R2* − R2*_water)^b
#   where R2*_water is the water-only R2* (separated from fat contribution)
#   a, b depend on field strength (see Rydahl 2018, Table 1).

lic_out = estimate_lic(
    r2star_map   = r2star_map,
    mask         = liver_mask,
    model        = "both",          # compute Wood2005 and Rydahl2018
    field_T      = FIELD_T,
    pdff_map     = None,            # will be filled after step 5; here None
)

lic_wood   = lic_out["lic_wood2005"]    # (x, y, z) mg Fe/g dry weight
lic_rydahl = lic_out["lic_rydahl2018"]  # (x, y, z) mg Fe/g dry weight

lic_w_liver = lic_wood[liver_mask]
lic_r_liver = lic_rydahl[liver_mask]

print(f"\n  LIC — Wood2005 model (liver ROI):")
print(f"    Mean:    {lic_w_liver.mean():.3f} mg Fe/g dry wt")
print(f"    Median:  {np.median(lic_w_liver):.3f} mg Fe/g")
print(f"    Std:     {lic_w_liver.std():.3f} mg Fe/g")
print(f"    Max:     {lic_w_liver.max():.3f} mg Fe/g")
print(f"\n  LIC — Rydahl2018 model (liver ROI):")
print(f"    Mean:    {lic_r_liver.mean():.3f} mg Fe/g dry wt")
print(f"    Median:  {np.median(lic_r_liver):.3f} mg Fe/g")
print(f"    Max:     {lic_r_liver.max():.3f} mg Fe/g")
print(f"\n  Agreement Wood2005 vs Rydahl2018:")
diff_lic = lic_w_liver - lic_r_liver
print(f"    Mean difference: {diff_lic.mean():+.3f} mg/g  "
      f"std: {diff_lic.std():.3f} mg/g")
print(f"    (Rydahl model is preferred at 3T; Wood2005 was calibrated at 1.5T)")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Iron overload grading (0–4)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. Iron overload grading (0–4)")
print("=" * 60)

# grade_iron_overload operates on the median LIC within the liver ROI:
#   Grade 0 (normal):   LIC < 1.8 mg Fe/g
#   Grade 1 (mild):     LIC 1.8–3.2 mg/g
#   Grade 2 (moderate): LIC 3.2–7.0 mg/g
#   Grade 3 (severe):   LIC 7.0–15.0 mg/g
#   Grade 4 (critical): LIC > 15.0 mg/g

iron_grade_wood   = grade_iron_overload(lic_map=lic_wood,
                                        mask=liver_mask, model="wood2005")
iron_grade_rydahl = grade_iron_overload(lic_map=lic_rydahl,
                                        mask=liver_mask, model="rydahl2018")

grade_labels = {0: "Normal", 1: "Mild", 2: "Moderate",
                3: "Severe", 4: "Critical"}

print(f"\n  Iron overload grade thresholds (LIC, mg Fe/g dry weight):")
print(f"    Grade 0 (normal):   < 1.8")
print(f"    Grade 1 (mild):     1.8 – 3.2")
print(f"    Grade 2 (moderate): 3.2 – 7.0")
print(f"    Grade 3 (severe):   7.0 – 15.0")
print(f"    Grade 4 (critical): > 15.0")
print(f"\n  Wood2005 result:")
print(f"    Median LIC:  {iron_grade_wood['median_lic']:.3f} mg/g")
print(f"    Grade:       {iron_grade_wood['grade']}  "
      f"— {grade_labels[iron_grade_wood['grade']]}")
print(f"\n  Rydahl2018 result:")
print(f"    Median LIC:  {iron_grade_rydahl['median_lic']:.3f} mg/g")
print(f"    Grade:       {iron_grade_rydahl['grade']}  "
      f"— {grade_labels[iron_grade_rydahl['grade']]}")

# Clinical action thresholds
lic_report = iron_grade_rydahl["median_lic"]
print(f"\n  Clinical management (Rydahl2018 LIC = {lic_report:.2f} mg/g):")
if lic_report < 1.8:
    print(f"    No iron chelation therapy required.  Annual follow-up.")
elif lic_report < 3.2:
    print(f"    Mild overload: consider iron chelation; increase surveillance.")
elif lic_report < 7.0:
    print(f"    Moderate overload: initiate or intensify chelation therapy.")
elif lic_report < 15.0:
    print(f"    Severe overload: urgent chelation; assess cardiac iron (T2*).")
else:
    print(f"    CRITICAL overload (>15 mg/g): immediate chelation; cardiac MRI")
    print(f"    and hepatology consultation required.")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  3-point Dixon PDFF estimation
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. 3-point Dixon PDFF estimation")
print("=" * 60)

# 3-point Dixon: uses the in-phase (IP) echo at TE where water and fat signals
# are co-phased, and the opposed-phase (OP) echo where they are anti-phased.
#
# At 3T: TE_IP ≈ 2.38 ms (1st IP echo); TE_OP ≈ 1.19 ms (but TE_OP is often
# acquired at 2nd OP = 3.57 ms).
#
# For the 6-echo protocol (TE 2.38–14.28 ms):
#   TE_IP1 ≈ 2.38 ms  (index 0)  — first in-phase echo
#   TE_OP1 ≈ 4.76 ms  (index 1)  — but this is the 2nd echo; check fat-water
#                                   frequency separation for your field strength
#
# PDFF = (IP − OP) / (2 · IP)
# Noise-corrected PDFF (Liu 2007): PDFF = sqrt(|IP|² − |OP|²) / (2|IP|)
# Valid range: PDFF ∈ [0%, 100%]; clip at 0 for noise bias

pdff_out = compute_pdff_dixon(
    signal_arr     = gre_arr,      # (x, y, z, n_echoes)
    te_ms          = TE_MS,        # echo times (ms)
    mask           = liver_mask,
    field_T        = FIELD_T,
    ip_echo_idx    = 0,            # index of in-phase echo (TE=2.38 ms at 3T)
    op_echo_idx    = 1,            # index of opposed-phase echo (TE=4.76 ms)
    noise_correct  = True,         # apply noise-bias correction
)

pdff_map    = pdff_out["pdff"]      # (x, y, z) fraction [0, 1]
pdff_pct    = pdff_map * 100        # convert to %
pdff_liver  = pdff_pct[liver_mask]

print(f"\n  Dixon PDFF (liver ROI):")
print(f"    Mean:    {pdff_liver.mean():.2f}%")
print(f"    Median:  {np.median(pdff_liver):.2f}%")
print(f"    Std:     {pdff_liver.std():.2f}%")
print(f"    Max:     {pdff_liver.max():.2f}%")
print(f"\n  Steatosis threshold (QIBA 2018): PDFF > 5.56%")
print(f"  Fraction of liver voxels above threshold: "
      f"{(pdff_liver > 5.56).sum() / len(pdff_liver) * 100:.1f}%")

# Re-estimate LIC with fat correction using Rydahl2018 model now that PDFF
# is available
lic_fat_corrected = estimate_lic(
    r2star_map = r2star_map,
    mask       = liver_mask,
    model      = "rydahl2018",
    field_T    = FIELD_T,
    pdff_map   = pdff_map,     # feed PDFF for fat-bias correction
)
lic_fc_liver = lic_fat_corrected["lic_rydahl2018"][liver_mask]
print(f"\n  Fat-corrected LIC (Rydahl2018 + PDFF):")
print(f"    Mean:  {lic_fc_liver.mean():.3f} mg/g  "
      f"(vs {lic_r_liver.mean():.3f} mg/g without fat correction)")
print(f"    ΔLIC due to fat correction: {lic_fc_liver.mean()-lic_r_liver.mean():+.3f} mg/g")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Hepatic steatosis grading (0–3)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. Hepatic steatosis grading (0–3)")
print("=" * 60)

# grade_hepatic_steatosis uses the median PDFF in the liver ROI:
#   Grade 0 (normal):    PDFF < 5.56%
#   Grade 1 (mild):      PDFF 5.56–17.4%
#   Grade 2 (moderate):  PDFF 17.4–22.1%
#   Grade 3 (severe):    PDFF > 22.1%
#
# These thresholds correspond to histological steatosis grades S0–S3 from
# the NAS (NAFLD Activity Score, Kleiner 2005) validated against MRI-PDFF
# by Idilman 2016 and Noureddin 2013.

steatosis_out = grade_hepatic_steatosis(
    pdff_map = pdff_map,
    mask     = liver_mask,
)

steatosis_labels = {0: "None (S0)", 1: "Mild (S1)",
                    2: "Moderate (S2)", 3: "Severe (S3)"}

print(f"\n  Steatosis grade thresholds (Dixon PDFF):")
print(f"    Grade 0 (S0):  PDFF < 5.56%")
print(f"    Grade 1 (S1):  5.56% – 17.4%")
print(f"    Grade 2 (S2):  17.4% – 22.1%")
print(f"    Grade 3 (S3):  > 22.1%")
print(f"\n  Result:")
print(f"    Median PDFF: {steatosis_out['median_pdff_pct']:.2f}%")
print(f"    Grade:       {steatosis_out['grade']}  "
      f"— {steatosis_labels[steatosis_out['grade']]}")

pdff_report = steatosis_out["median_pdff_pct"]
print(f"\n  Clinical management (median PDFF = {pdff_report:.1f}%):")
if pdff_report < 5.56:
    print(f"    No steatosis.  Maintain healthy weight and lifestyle.")
elif pdff_report < 17.4:
    print(f"    Mild steatosis (S1): lifestyle intervention, metabolic workup.")
elif pdff_report < 22.1:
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

result = LiverResult(
    subject_id      = SUBJECT_ID,
    session_id      = SESSION_ID,
    r2star_map      = r2star_map,
    t2star_map      = t2star_map,
    s0_map          = s0_map,
    lic_wood2005    = lic_wood,
    lic_rydahl2018  = lic_fat_corrected["lic_rydahl2018"],
    pdff_map        = pdff_map,
    liver_mask      = liver_mask,
    voxel_mm        = vox_mm,
    te_ms           = TE_MS,
    field_T         = FIELD_T,
    iron_grade      = iron_grade_rydahl["grade"],
    steatosis_grade = steatosis_out["grade"],
    metadata        = {
        "model_iron":  "rydahl2018",
        "model_pdff":  "dixon_3pt",
        "noise_correct": True,
        "scanner":     "3T",
    },
)

# Print structured clinical report
print(f"\n  ===================================")
print(f"  Liver Quantitative MRI Report")
print(f"  ===================================")
print(f"  Subject:  {result.subject_id}   Session: {result.session_id}")
print(f"  Field:    {result.field_T} T     Echoes: {len(result.te_ms)}")
print(f"  TE (ms):  {result.te_ms.tolist()}")
print(f"\n  --- R2*/T2* ---")
print(f"  R2* median: {np.median(r2_liver):.1f} s⁻¹   "
      f"(T2* = {1000/np.median(r2_liver):.2f} ms)")
print(f"  R2* mean:   {r2_liver.mean():.1f} s⁻¹  ±  {r2_liver.std():.1f} s⁻¹")
print(f"\n  --- Iron ---")
print(f"  LIC (Wood2005):  {iron_grade_wood['median_lic']:.2f} mg Fe/g")
print(f"  LIC (Rydahl2018 fat-corrected): {lic_fc_liver.mean():.2f} mg Fe/g")
print(f"  Iron grade:      {result.iron_grade}  "
      f"— {grade_labels[result.iron_grade]}")
print(f"\n  --- Fat ---")
print(f"  PDFF median: {steatosis_out['median_pdff_pct']:.1f}%")
print(f"  PDFF mean:   {pdff_liver.mean():.1f}%  ±  {pdff_liver.std():.1f}%")
print(f"  Steatosis grade: {result.steatosis_grade}  "
      f"— {steatosis_labels[result.steatosis_grade]}")
print(f"\n  --- Conclusion ---")
print(f"  Hepatic iron load:  {grade_labels[result.iron_grade]}")
print(f"  Hepatic steatosis:  {steatosis_labels[result.steatosis_grade]}")
if result.iron_grade >= 2 and result.steatosis_grade >= 2:
    print(f"\n  *** DUAL PATHOLOGY: moderate-to-severe iron AND steatosis ***")
    print(f"  Combined hepatic injury may accelerate fibrosis progression.")
    print(f"  Refer to hepatology; consider combined chelation + lifestyle Rx.")

# Save result
save_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_liver_result.npz")
result.save(save_path)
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
axes[3].set_title("Dixon PDFF (%)")
axes[3].axis("off")

# 5. LIC map (Rydahl2018)
lic_plot = np.where(liver_mask, lic_fat_corrected["lic_rydahl2018"], np.nan)
im4 = axes[4].imshow(_slice(lic_plot, mid_z), cmap="Reds",
                     vmin=0, vmax=15, origin="lower", aspect="equal")
plt.colorbar(im4, ax=axes[4], label="LIC (mg/g)")
axes[4].set_title("LIC — Rydahl2018 + fat corr.")
axes[4].axis("off")

# 6. Fit R² map (quality control)
r2q_plot = np.where(liver_mask, fit_r2, np.nan)
im5 = axes[5].imshow(_slice(r2q_plot, mid_z), cmap="RdYlGn",
                     vmin=0.9, vmax=1.0, origin="lower", aspect="equal")
plt.colorbar(im5, ax=axes[5], label="R² (fit quality)")
axes[5].set_title("Log-linear fit R²")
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

qs.add_liver(
    liver_result = result,
    subject_id   = SUBJECT_ID,
    session_id   = SESSION_ID,
    extra_cols   = {
        "n_echoes":       N_ECHOES,
        "te1_ms":         float(TE_MS[0]),
        "te_last_ms":     float(TE_MS[-1]),
        "liver_vol_cm3":  float(n_liver_vox * np.prod(vox_mm) / 1000),
        "field_T":        FIELD_T,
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

for subj in cohort:
    sub_id = subj["id"]
    for ses_id in subj["sessions"]:
        # ── In practice: load real mGRE and liver mask ──
        # gre_path   = f"data/{sub_id}/{ses_id}_mGRE.nii.gz"
        # liver_path = f"data/{sub_id}/{ses_id}_liver_mask.nii.gz"
        # gre_arr_i  = ants.image_read(gre_path).numpy().astype(np.float32)
        # liver_i    = ants.image_read(liver_path).numpy().astype(bool)
        #
        # Simulate:
        rng_s = np.random.default_rng(abs(hash((sub_id, ses_id))) % (2**32))
        sim_shape   = (24, 24, 12)
        sim_r2star  = rng_s.uniform(30, 200, sim_shape).astype(np.float32)
        sim_liver   = rng_s.random(sim_shape) > 0.50

        sim_r2_vals = sim_r2star[sim_liver]
        sim_lic     = np.maximum((sim_r2_vals - 0.202) / 0.0254, 0.0)
        sim_pdff    = rng_s.uniform(2, 25, sim_liver.sum()).astype(np.float32)

        median_r2  = float(np.median(sim_r2_vals))
        median_lic = float(np.median(sim_lic))
        median_pdff = float(np.median(sim_pdff))

        # Derive grades from scalars
        iron_g = (0 if median_lic < 1.8 else
                  1 if median_lic < 3.2 else
                  2 if median_lic < 7.0 else
                  3 if median_lic < 15.0 else 4)
        fat_g  = (0 if median_pdff < 5.56 else
                  1 if median_pdff < 17.4 else
                  2 if median_pdff < 22.1 else 3)

        cohort_qs.add_row({
            "subject_id":    sub_id,
            "session_id":    ses_id,
            "r2star_median": median_r2,
            "lic_wood2005":  median_lic,
            "pdff_median":   median_pdff,
            "iron_grade":    iron_g,
            "steatosis_grade": fat_g,
        })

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
