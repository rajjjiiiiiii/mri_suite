"""
Example 31 — PDFF Mapping (pdff_mapping.py)
============================================
Full pipeline for Proton Density Fat Fraction (PDFF) quantification from
multi-echo GRE data, covering four fit methods, two bias corrections,
Cramér-Rao lower bound uncertainty maps, bootstrap confidence intervals,
clinical steatosis grading, and cohort-level reproducibility analysis.

Pipeline stages
---------------
  1.  Load multi-echo GRE series and declare acquisition parameters
  2.  Method A — 3-point Dixon (fast magnitude screening)
  3.  Method B — R2*-corrected multi-echo Dixon (standard clinical use)
  4.  Method C — Complex multi-peak NLLS (Hamilton 2011, highest accuracy)
  5.  Method D — Iterative IDEAL (robust off-resonance correction)
  6.  T1-bias correction (Ernst-equation flip-angle model)
  7.  Rician noise-bias correction (sqrt(S² − σ²))
  8.  Cramér-Rao lower bound (CRLB) uncertainty maps for R2* and PDFF
  9.  Bootstrap 95 % confidence-interval maps
 10.  Clinical steatosis grading and ROI summary statistics
 11.  PDFFResult inspection and map export
 12.  Visualisation — method comparison, CI maps, CRLB maps
 13.  QuantSummary integration
 14.  Multi-subject cohort loop skeleton

Physics background
------------------
Signal model
  The complex signal at echo time TE_k in a multi-echo spoiled GRE is:

      S(TE_k) = (W + F · Ψ(TE_k)) · exp((−R2* + i·2π·f_B0) · TE_k)

  where
      W      = water amplitude (≥ 0)
      F      = fat amplitude   (≥ 0)
      Ψ(TE)  = multi-peak fat phasor  Σ_p  a_p · exp(i·2π·f_p·TE)
      R2*    = apparent transverse relaxation rate (s⁻¹)
      f_B0   = local B0 inhomogeneity (Hz)

  PDFF = |F| / (|W| + |F|)     [dimensionless, 0–1]

  The phasor Ψ encodes the fat spectrum.  The Hamilton 2011 7-peak model
  (FAT_PEAKS_7) assigns relative amplitudes and chemical-shift offsets to
  seven distinct fat proton environments (e.g. methylene, methyl, olefinic),
  making PDFF independent of T2* when complex data are available.

3-point Dixon (magnitude only)
  Uses two echoes at in-phase (IP) and opposed-phase (OP) conditions:
      PDFF ≈ (IP − OP) / (2 · IP)
  Fast but biased by T2* decay between echoes and by Rician noise.

R2*-corrected multi-echo Dixon
  1. Fit log-linear R2* on all N echoes by OLS:
         ln S = ln S₀ − R2* · TE
  2. Extrapolate R2*-corrected amplitudes at the first three TE values.
  3. Apply 3-point Dixon rule to the corrected signals.
  Removes T2* bias without requiring phase data.  Preferred when complex
  data are unavailable and N ≥ 4.

Complex multi-peak NLLS
  Minimises the squared complex residual of the full signal model over
  (W, F, R2*, f_B0) simultaneously.  Warm-started from the magnitude
  3-point estimate.  Requires complex-valued (magnitude + phase) input.
  This is the method used in clinical PDFF validation studies
  (Reeder 2011, Hernando 2012).

Iterative IDEAL
  Alternates between (a) field-map-correcting the signal and (b) solving
  the linear (W, F) system with the multi-peak fat matrix.  Typically
  converges in 5–10 iterations.  More robust than single-step NLLS when
  B0 inhomogeneity is large (e.g. near tissue interfaces, high-field).

T1-bias correction
  In spoiled GRE, fat has shorter T1 (~371 ms at 3T) than liver water
  (~809 ms).  The Ernst equation gives the steady-state signal weight:
      C_x = (1 − E1_x) · sin α / (1 − E1_x · cos α)  where E1 = exp(−TR/T1_x)
  Correction:  PDFF_corr = PDFF_obs · (C_water / C_fat)
  Effect is largest at high flip angles (> 10°) and short TR (< 5 ms).
  At the standard liver PDFF flip angle α = 3°, the correction is ~8–10 %.

Rician noise-bias correction
  Magnitude MRI signal follows a Rician (non-central chi) distribution.
  In low-SNR voxels the magnitude is positively biased relative to the true
  amplitude.  Correction:
      A_corr = sqrt(max(0, A_obs² − σ²))
  where σ is the background noise standard deviation, estimated from a
  signal-free region.  This should be applied to W and F separately before
  computing PDFF.

CRLB uncertainty
  For the log-linear R2* model, the Cramér-Rao lower bound on R2* is:
      σ_R2* ≥ σ_log / sqrt(Σ_k (TE_k − mean(TE))²)
  where σ_log ≈ 1/SNR in the log domain.  PDFF CRLB is propagated from σ_R2*
  by first-order Taylor expansion.  Use CRLB maps to flag unreliable voxels
  (e.g. σ_PDFF > 2 pp → exclude from ROI statistics).

Steatosis grading (PDFF %, NASH-CRN / Kleiner 2005)
    Grade 0 (None)      PDFF < 5 %
    Grade 1 (Mild S1)   5 % ≤ PDFF < 33 %
    Grade 2 (Moderate)  33 % ≤ PDFF < 66 %
    Grade 3 (Severe S3) PDFF ≥ 66 %

Analysis notes
--------------
  - For clinical liver PDFF, use ≥ 6 echoes with TE₁ ≈ 1–2 ms and
    ΔTE ≈ 1–2 ms to sample both short T2* (iron-loaded liver) and the fat-
    water beating pattern.  The CRLB optimisation (Section 8) can guide
    protocol design.
  - Acquire at breath-hold end-expiration to minimise motion artefact.  Free-
    breathing acquisitions require respiratory navigator gating.
  - Liver ROI should exclude major vessels, bile ducts, and lesions.
    TotalSegmentator provides automatic liver segmentation.
  - When both iron overload and steatosis are suspected, use the complex
    multi-peak model to disentangle R2* from PDFF; the simplified log-linear
    fit overestimates R2* in steatotic livers because of fat-water beating.
  - T1-bias correction is mandatory at flip angles ≥ 5° or when comparing
    acquisitions across sites with different protocols.
  - Use CRLB maps as quality flags: exclude voxels with σ_PDFF > 2 pp from
    ROI statistics to avoid noise-inflated means.

References
----------
  Hamilton G et al. (2011) NMR Biomed 24:784–790.       — 7-peak fat model
  Reeder SB et al. (2011) JMRI 34:729–749.              — PDFF review
  Yu H et al. (2008) Magn Reson Med 60:1122–1134.       — IDEAL algorithm
  Hernando D et al. (2012) Magn Reson Med 67:638–647.   — CRLB for Dixon
  Bydder M et al. (2008) Magn Reson Imaging 26:141–145. — 6-peak model
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt

from mri_suite.mapping.body.pdff_mapping import (
    # Fit methods
    fit_pdff_3point,
    fit_pdff_multiecho,
    fit_pdff_complex_multipeak,
    fit_pdff_ideal,
    # Bias corrections
    correct_t1_bias,
    correct_noise_bias,
    estimate_noise_sigma,
    # Uncertainty
    compute_crlb_maps,
    bootstrap_pdff_ci,
    # Clinical / summary
    grade_pdff,
    roi_pdff_summary,
    # Data container
    PDFFResult,
    # Fat spectral models
    FAT_PEAKS_7,
    FAT_PEAKS_6,
    # Constants
    STEATOSIS_GRADES,
)
from mri_suite.clinical.study_summary import QuantSummary


# ─────────────────────────────────────────────────────────────────────────────
# Paths and acquisition parameters — replace with real files
# ─────────────────────────────────────────────────────────────────────────────

# 4-D multi-echo GRE magnitude NIfTI: shape (x, y, z, n_echoes)
MECHO_MAG  = "data/sub01_mGRE_magnitude.nii.gz"

# Same acquisition with phase stored — shape (x, y, z, n_echoes), complex dtype
# Reconstruct from real + imaginary NIfTIs:
#   import ants
#   re = ants.image_read("sub01_mGRE_real.nii.gz").numpy()
#   im = ants.image_read("sub01_mGRE_imag.nii.gz").numpy()
#   echo_complex = (re + 1j * im).astype(np.complex64)
MECHO_CPXN = "data/sub01_mGRE_complex.nii.gz"

# Echo times in milliseconds (must match n_echoes above)
TE_MS = [1.20, 2.40, 3.60, 4.80, 6.00, 7.20]

# Liver ROI mask — binary, same grid as the GRE
LIVER_MASK = "data/sub01_liver_mask.nii.gz"

# Field strength (Tesla)
FIELD_T = 3.0

# Spoiled GRE acquisition parameters (for T1-bias correction)
FLIP_ANGLE_DEG = 3.0   # nominal flip angle (°)
TR_MS          = 6.0   # repetition time (ms)

OUTDIR     = "./pdff/"
SUBJECT_ID = "sub01"
SESSION_ID = "BL"

os.makedirs(OUTDIR, exist_ok=True)

TE_MS_ARR = np.asarray(TE_MS, dtype=np.float64)
TE_S      = TE_MS_ARR / 1000.0
N_ECHOES  = len(TE_MS)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load multi-echo GRE series
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. Load multi-echo GRE series")
print("=" * 60)

import ants

gre_img  = ants.image_read(MECHO_MAG)
gre_arr  = gre_img.numpy().astype(np.float32)      # (x, y, z, n_echoes)
vox_mm   = np.array(gre_img.spacing[:3])

mask_img   = ants.image_read(LIVER_MASK)
liver_mask = mask_img.numpy().astype(bool)

assert gre_arr.shape[-1] == N_ECHOES, (
    f"mGRE has {gre_arr.shape[-1]} echoes but {N_ECHOES} TEs were specified."
)
assert gre_arr.shape[:3] == liver_mask.shape, (
    f"mGRE spatial shape {gre_arr.shape[:3]} ≠ liver mask {liver_mask.shape}"
)

vol_shape    = gre_arr.shape[:3]
n_liver_vox  = int(liver_mask.sum())
liver_vol_cc = n_liver_vox * float(np.prod(vox_mm)) / 1000.0

print(f"\n  mGRE magnitude shape: {gre_arr.shape}  (x, y, z, echoes)")
print(f"  Voxel size (mm):      {vox_mm}")
print(f"  Echo times (ms):      {TE_MS}")
print(f"  Field strength:       {FIELD_T} T")
print(f"  Liver ROI voxels:     {n_liver_vox:,}")
print(f"  Liver volume (cm³):   {liver_vol_cc:.1f}")

# Quick SNR check from first-echo signal in liver vs background
bg_mask = ~liver_mask
sigma_bg = float(gre_arr[..., 0][bg_mask].std()) if bg_mask.any() else 1.0
snr_liver = float(gre_arr[..., 0][liver_mask].mean()) / max(sigma_bg, 1.0)
print(f"\n  Background σ (TE₁):  {sigma_bg:.1f}")
print(f"  Liver SNR (TE₁):     {snr_liver:.1f}"
      f"  ({'adequate' if snr_liver > 20 else 'low — consider averaging or checking for motion'})")

# Load complex data if available (for methods C and D)
try:
    cpx_img    = ants.image_read(MECHO_CPXN)
    echo_complex = cpx_img.numpy().astype(np.complex64)
    has_complex  = True
    print(f"\n  Complex echo data loaded: {echo_complex.shape}  dtype={echo_complex.dtype}")
except FileNotFoundError:
    echo_complex = None
    has_complex  = False
    print(f"\n  Complex data not found — methods C and D will use magnitude fallback.")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Method A — 3-point Dixon (fast screening)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. Method A — 3-point Dixon PDFF (fast screening)")
print("=" * 60)

# 3-point Dixon uses only the first three echoes.
# Assumes echo 0 is nominally in-phase and echo 1 is opposed-phase.
#
# At 3 T with TE₁=1.2 ms and ΔTE=1.2 ms:
#   Fat-water period = 1/|Δf| = 1/440 ≈ 2.27 ms
#   TE₁=1.2 ms is close to opposed-phase (TE_OP ≈ 1.14 ms)
#   TE₂=2.4 ms is close to in-phase (TE_IP ≈ 2.27 ms)
#
# Correct TE assignment for your specific protocol — swap ip_echo/op_echo
# arguments to fit_pdff_3point if your TE spacing differs.
#
# Limitation: no R2* correction → overestimates PDFF when T2* is short
# (e.g. iron-loaded liver, T2* < 5 ms).  Use only for screening.

result_3pt = fit_pdff_3point(
    multi_echo_image = gre_arr,
    te_ms            = TE_MS,
    mask             = liver_mask,
    outdir           = OUTDIR,
)

pdff_3pt_liver = result_3pt.pdff_map[liver_mask]

print(f"\n  3-point Dixon PDFF (liver ROI):")
print(f"    Mean:   {pdff_3pt_liver.mean()*100:.2f} %")
print(f"    Median: {np.median(pdff_3pt_liver)*100:.2f} %")
print(f"    Std:    {pdff_3pt_liver.std()*100:.2f} %")
print(f"    Max:    {pdff_3pt_liver.max()*100:.2f} %")
print(f"\n  Result object: {result_3pt.method}  "
      f"t1_corrected={result_3pt.t1_corrected}  "
      f"noise_corrected={result_3pt.noise_corrected}")
print(f"\n  Note: 3-point Dixon gives a rapid estimate but is biased by T2*.")
print(f"  Use fit_pdff_multiecho (Method B) for protocol-matched quantification.")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Method B — R2*-corrected multi-echo Dixon (standard clinical use)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. Method B — R2*-corrected multi-echo Dixon")
print("=" * 60)

# Algorithm:
#   1. OLS log-linear fit on all N echoes → R2* per voxel
#   2. Back-project corrected signals at TE₁, TE₂, TE₃ removing T2* decay
#   3. Apply 3-point Dixon rule on corrected signals
#
# This removes T2* bias with no need for complex data.  The OLS fit is fast
# (vectorised pseudoinverse) and numerically stable when SNR > ~5.
#
# Requirement: at least 3 echoes, all positive signal (no noise floor clipping).

result_me = fit_pdff_multiecho(
    multi_echo_image = gre_arr,
    te_ms            = TE_MS,
    mask             = liver_mask,
    outdir           = OUTDIR,
)

pdff_me_liver = result_me.pdff_map[liver_mask]
r2s_me_liver  = result_me.r2star_map[liver_mask]

print(f"\n  Multi-echo R2*-corrected PDFF (liver ROI):")
print(f"    PDFF mean:    {pdff_me_liver.mean()*100:.2f} %")
print(f"    PDFF median:  {np.median(pdff_me_liver)*100:.2f} %")
print(f"    PDFF std:     {pdff_me_liver.std()*100:.2f} %")
print(f"    PDFF max:     {pdff_me_liver.max()*100:.2f} %")
print(f"\n  R2* map (liver ROI):")
print(f"    R2* mean:     {r2s_me_liver.mean():.1f} s⁻¹  "
      f"(T2* = {1000/max(r2s_me_liver.mean(),0.1):.1f} ms)")
print(f"    R2* median:   {np.median(r2s_me_liver):.1f} s⁻¹")
print(f"    R2* std:      {r2s_me_liver.std():.1f} s⁻¹")

# Compare 3-point vs multi-echo
delta_pdff = (pdff_me_liver.mean() - pdff_3pt_liver.mean()) * 100.0
print(f"\n  PDFF difference (ME − 3pt): {delta_pdff:+.2f} pp  "
      f"({'T2* correction reduced PDFF estimate' if delta_pdff < 0 else 'T2* correction increased estimate'})")
print(f"\n  Normal reference: liver PDFF < 5 % (grade 0); R2* 30–40 s⁻¹ at 3T.")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Method C — Complex multi-peak NLLS (Hamilton 2011 fat model)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. Method C — Complex multi-peak NLLS (Hamilton 2011)")
print("=" * 60)

# The 7-peak fat model assigns 7 distinct resonances to fat protons:
#   Peak 1: olefinic              (−3.80 ppm, relative amp 0.087)
#   Peak 2: methylene (main CH₂) (−3.40 ppm, relative amp 0.693) ← dominant
#   Peak 3: β-carboxyl           (−2.60 ppm, relative amp 0.128)
#   ... (see FAT_PEAKS_7 constant)
#
# Using the multi-peak model instead of a single-peak approximation reduces
# PDFF bias by up to 5 pp at high fat fractions (Hamilton 2011).
#
# NLLS optimisation: L-BFGS-B with warm-start from magnitude 3-pt estimate.
# Requires complex-valued input (magnitude + phase).
#
# FAT_PEAKS_7 frequencies are defined at 3 T; they scale as B0/3T for other
# field strengths via the b0_T argument.

if has_complex:
    result_mp = fit_pdff_complex_multipeak(
        multi_echo_image = echo_complex,
        te_ms            = TE_MS,
        b0_T             = FIELD_T,
        fat_peaks        = FAT_PEAKS_7,    # Hamilton 2011 (default)
        mask             = liver_mask,
        max_iter         = 300,
        outdir           = OUTDIR,
    )

    pdff_mp_liver = result_mp.pdff_map[liver_mask]
    r2s_mp_liver  = result_mp.r2star_map[liver_mask]
    fb0_mp_liver  = result_mp.field_map_hz[liver_mask]

    print(f"\n  Multipeak NLLS PDFF (liver ROI):")
    print(f"    PDFF mean:      {pdff_mp_liver.mean()*100:.2f} %")
    print(f"    PDFF median:    {np.median(pdff_mp_liver)*100:.2f} %")
    print(f"    PDFF std:       {pdff_mp_liver.std()*100:.2f} %")
    print(f"    R2* mean:       {r2s_mp_liver.mean():.1f} s⁻¹")
    print(f"    B0 field mean:  {fb0_mp_liver.mean():.1f} Hz  "
          f"std: {fb0_mp_liver.std():.1f} Hz")
    print(f"\n  Fat model used: {result_mp.meta.get('n_fat_peaks')} peaks  "
          f"b0_T={result_mp.meta.get('b0_T')} T")
    # Model comparison
    delta_mp_me = (pdff_mp_liver.mean() - pdff_me_liver.mean()) * 100.0
    print(f"\n  PDFF difference (MP − ME): {delta_mp_me:+.2f} pp  "
          f"({'multi-peak model reduced estimate' if delta_mp_me < 0 else 'multi-peak model increased estimate'} vs magnitude ME)")
else:
    result_mp = result_me   # fall back to multi-echo result
    print(f"\n  Skipped (no complex data).  Using multi-echo result as proxy.")
    print(f"  To enable Method C, provide complex GRE data at MECHO_CPXN.")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Method D — Iterative IDEAL
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. Method D — Iterative IDEAL")
print("=" * 60)

# IDEAL (Iterative Decomposition of water and fat with Echo Asymmetry and
# Least-squares estimation, Yu 2008) iteratively refines the B0 field map
# by alternating between field-map correction and linear (W, F) decomposition.
#
# Each iteration:
#   1. Phase-correct S̃_k = S_k · exp(−i·2π·f_B0·TE_k)
#   2. Solve  A · [W; F] = S̃  by least-squares
#      where A[:,0]=1, A[:,1]=Ψ(TE) (multi-peak fat phasor)
#   3. Estimate residual phase → update f_B0
#
# Typical convergence: 5–10 iterations.  More robust than single-step NLLS
# when B0 inhomogeneity exceeds ~1/(4·ΔTE) Hz (field-map ambiguity region).
#
# Trade-off: IDEAL requires a good starting estimate (f_B0 = 0 here) and
# can fail near sharp B0 gradients.  For large B0 offsets (> 100 Hz), a
# graph-cut region-growing initialisation is recommended (not implemented
# in this module — use fit_pdff_complex_multipeak as a fallback).

if has_complex:
    result_ideal = fit_pdff_ideal(
        multi_echo_image = echo_complex,
        te_ms            = TE_MS,
        b0_T             = FIELD_T,
        fat_peaks        = FAT_PEAKS_7,
        n_iterations     = 10,
        mask             = liver_mask,
        outdir           = OUTDIR,
    )

    pdff_id_liver = result_ideal.pdff_map[liver_mask]
    fb0_id_liver  = result_ideal.field_map_hz[liver_mask]

    print(f"\n  IDEAL PDFF (liver ROI):")
    print(f"    PDFF mean:     {pdff_id_liver.mean()*100:.2f} %")
    print(f"    PDFF median:   {np.median(pdff_id_liver)*100:.2f} %")
    print(f"    B0 field mean: {fb0_id_liver.mean():.1f} Hz")
    print(f"    Iterations:    {result_ideal.meta.get('n_iterations')}")

    delta_id_mp = (pdff_id_liver.mean() - pdff_mp_liver.mean()) * 100.0
    print(f"\n  PDFF difference (IDEAL − NLLS): {delta_id_mp:+.2f} pp  "
          f"(should be < 1 pp in regions with low B0 inhomogeneity)")
else:
    result_ideal = result_me
    print(f"\n  Skipped (no complex data).  IDEAL requires complex GRE input.")

# Use multi-echo result as the working result for subsequent steps
result_work = result_me


# ─────────────────────────────────────────────────────────────────────────────
# 6.  T1-bias correction
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. T1-bias correction (Ernst-equation model)")
print("=" * 60)

# Ernst-equation correction:
#   C_fat   = (1 − exp(−TR/T1_fat))   · sin α / (1 − exp(−TR/T1_fat)   · cos α)
#   C_water = (1 − exp(−TR/T1_water)) · sin α / (1 − exp(−TR/T1_water) · cos α)
#   PDFF_corr = PDFF_obs · (C_water / C_fat)
#
# Default T1 values at 3 T:
#   T1_fat   = 371 ms  (Hamilton 2011, methylene peak)
#   T1_water = 809 ms  (liver parenchyma, typical)
#
# The correction factor is < 1 (fat is overcounted at common liver FA).
# At α=3°, TR=6ms: correction ≈ 0.915 → PDFF decreases by ~8.5%.
# At α=5°, TR=6ms: correction ≈ 0.820 → PDFF decreases by ~18%.
#
# Literature note: Reeder 2011 recommends α ≤ 5° for liver PDFF to keep
# T1 bias < 10%.  At α=3° the T1 correction is protocol-dependent but
# reproducible across vendors when TR and FA are matched.

result_t1c = correct_t1_bias(
    result         = result_work,
    flip_angle_deg = FLIP_ANGLE_DEG,
    tr_ms          = TR_MS,
    # Optional: override default T1 values (e.g. at 1.5 T)
    # t1_fat_ms   = 288.0,   # fat T1 at 1.5 T
    # t1_water_ms = 576.0,   # liver-water T1 at 1.5 T
)

correction_factor = result_t1c.meta["t1_correction_factor"]
pdff_t1c_liver    = result_t1c.pdff_map[liver_mask]

print(f"\n  T1 correction parameters:")
print(f"    Flip angle: {FLIP_ANGLE_DEG}°    TR: {TR_MS} ms")
print(f"    T1_fat:     {371:.0f} ms    T1_water: {809:.0f} ms  (defaults at 3T)")
print(f"    Correction factor C_water/C_fat = {correction_factor:.4f}")

print(f"\n  PDFF before T1 correction (liver mean): "
      f"{pdff_me_liver.mean()*100:.2f} %")
print(f"  PDFF after  T1 correction (liver mean): "
      f"{pdff_t1c_liver.mean()*100:.2f} %")
print(f"  Δ PDFF: {(pdff_t1c_liver.mean()-pdff_me_liver.mean())*100:+.2f} pp")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Rician noise-bias correction
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. Rician noise-bias correction")
print("=" * 60)

# Rician distribution: when SNR < ~5, the magnitude of MRI signal is
# systematically inflated because noise always adds positive energy.
# The correction sqrt(S² − σ²) removes the additive noise bias from both
# water and fat amplitude maps before PDFF is recomputed.
#
# σ estimation strategies:
#   (a) background_mask — provide a voxel mask known to contain only noise
#       (air region outside the body); most accurate.
#   (b) percentile — use the lowest <percentile>% of voxels as background;
#       fast but less accurate near tissue boundaries.
#
# Rule of thumb: Rician correction has negligible effect (< 0.1 pp change
# in PDFF) when liver SNR > 20.  Apply routinely when SNR < 15.

sigma = estimate_noise_sigma(
    magnitude_image  = gre_arr,
    background_mask  = bg_mask if bg_mask.any() else None,
    percentile       = 15.0,
)

result_nc = correct_noise_bias(
    result = result_t1c,
    sigma  = sigma,
)

pdff_nc_liver = result_nc.pdff_map[liver_mask]

print(f"\n  Background noise σ: {sigma:.2f}  (estimated from "
      f"{'background mask' if bg_mask.any() else '15th-percentile voxels'})")
print(f"\n  PDFF before Rician correction: "
      f"{pdff_t1c_liver.mean()*100:.2f} %")
print(f"  PDFF after  Rician correction: "
      f"{pdff_nc_liver.mean()*100:.2f} %")
print(f"  Δ PDFF: {(pdff_nc_liver.mean()-pdff_t1c_liver.mean())*100:+.3f} pp")
print(f"\n  Flag:  result_nc.noise_corrected = {result_nc.noise_corrected}")
print(f"  Both T1 and noise corrections are recorded in PDFFResult.meta:")
for k, v in result_nc.meta.items():
    print(f"    {k}: {v}")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  Cramér-Rao lower bound (CRLB) uncertainty maps
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. Cramér-Rao lower bound uncertainty maps")
print("=" * 60)

# The CRLB gives the minimum achievable standard deviation for an unbiased
# estimator.  For the log-linear R2* model:
#
#   σ_R2* ≥ σ_log · (n_echoes · Var(TE))^{−½}
#
# where σ_log ≈ 1/SNR in log-signal space and Var(TE) = mean(TE² ) − mean(TE)².
#
# This provides a voxelwise map of estimation precision without requiring
# Monte Carlo simulation.  Uses:
#   - snr_map: estimated from echo₀ signal and background noise σ
#   - r2star_map: from the earlier multi-echo fit
#
# Interpretation:
#   σ_R2*  < 5  s⁻¹  — reliable fit
#   σ_PDFF < 2  pp   — usable voxel
#   σ_PDFF > 5  pp   — exclude from ROI statistics

snr_map = gre_arr[..., 0] / max(sigma, 1e-3)

crlb_out = compute_crlb_maps(
    r2star_map    = result_me.r2star_map,
    te_ms         = TE_MS,
    snr_map       = snr_map,
    mask          = liver_mask,
)

r2s_crlb = crlb_out["r2star_crlb"]   # (x, y, z) σ on R2* (s⁻¹)
pdff_crlb= crlb_out["pdff_crlb"]     # (x, y, z) σ on PDFF (fraction)

r2s_crlb_liver  = r2s_crlb[liver_mask]
pdff_crlb_liver = pdff_crlb[liver_mask]

print(f"\n  CRLB on R2* (liver ROI):")
print(f"    Mean:    {r2s_crlb_liver.mean():.2f} s⁻¹")
print(f"    Median:  {np.median(r2s_crlb_liver):.2f} s⁻¹")
print(f"    Max:     {r2s_crlb_liver.max():.2f} s⁻¹")

print(f"\n  CRLB on PDFF (liver ROI):")
print(f"    Mean:    {pdff_crlb_liver.mean()*100:.3f} pp")
print(f"    Median:  {np.median(pdff_crlb_liver)*100:.3f} pp")
print(f"    Fraction with σ_PDFF > 2pp: "
      f"{(pdff_crlb_liver > 0.02).sum() / len(pdff_crlb_liver) * 100:.1f}%")

# Quality mask: exclude voxels where CRLB exceeds threshold
crlb_quality_mask = liver_mask & (pdff_crlb < 0.02)
n_reliable = int(crlb_quality_mask.sum())
print(f"\n  Reliable voxels (CRLB σ_PDFF < 2 pp): "
      f"{n_reliable:,} / {n_liver_vox:,}  "
      f"({n_reliable/n_liver_vox*100:.1f}%)")

# Attach CRLB to working result
result_nc.pdff_crlb = pdff_crlb


# ─────────────────────────────────────────────────────────────────────────────
# 9.  Bootstrap 95 % confidence-interval maps
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("9. Bootstrap 95 % confidence-interval maps")
print("=" * 60)

# Bootstrap CI: generate n_boot resampled datasets by adding Gaussian noise
# at the estimated σ level, refit PDFF for each, and report per-voxel
# [2.5th, 97.5th] percentile interval.
#
# n_boot = 200 is a good balance for publication figures (< 2 min on CPU).
# n_boot = 500 for statistical comparisons.
# n_boot = 50  for quick QC during analysis.
#
# method = "multiecho" uses the R2*-corrected Dixon for each resample.
# method = "3point"    is faster but noisier.

ci_out = bootstrap_pdff_ci(
    multi_echo_image = gre_arr,
    te_ms            = TE_MS,
    mask             = liver_mask,
    n_boot           = 200,
    ci_pct           = 95.0,
    method           = "multiecho",
    seed             = 42,
    outdir           = OUTDIR,
)

pdff_ci_lo    = ci_out["pdff_ci_lower"]   # (x, y, z)
pdff_ci_hi    = ci_out["pdff_ci_upper"]   # (x, y, z)
pdff_ci_width = ci_out["pdff_ci_width"]   # (x, y, z)

ci_w_liver = pdff_ci_width[liver_mask]

print(f"\n  Bootstrap parameters: n_boot={200}, CI={95.0}%, "
      f"method='multiecho', seed=42")
print(f"\n  95% CI width (liver ROI):")
print(f"    Mean:   {ci_w_liver.mean()*100:.2f} pp")
print(f"    Median: {np.median(ci_w_liver)*100:.2f} pp")
print(f"    Max:    {ci_w_liver.max()*100:.2f} pp")

# Attach CI maps to working result
result_nc.pdff_ci_lower = pdff_ci_lo
result_nc.pdff_ci_upper = pdff_ci_hi

print(f"\n  CI maps attached to PDFFResult.pdff_ci_lower / pdff_ci_upper")
print(f"  Use result_nc.as_dict() to pass all maps to QuantSummary.add_pdff().")


# ─────────────────────────────────────────────────────────────────────────────
# 10.  Clinical steatosis grading and ROI summary statistics
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("10. Clinical steatosis grading and ROI summary")
print("=" * 60)

# roi_pdff_summary computes:
#   - mean, median, std, p05, p95 PDFF inside the mask
#   - steatosis grade (0–3) from the mean PDFF
#   - mean CI width when CI maps are supplied
#
# grade_pdff gives the grade for a scalar PDFF %.

# Full ROI (all reliable voxels)
summ_full = roi_pdff_summary(
    pdff_map  = result_nc.pdff_map,
    mask      = crlb_quality_mask,
    ci_lower  = pdff_ci_lo,
    ci_upper  = pdff_ci_hi,
)

grade_out = grade_pdff(summ_full["mean_pdff_pct"])

steatosis_labels = {
    0: "None (S0) — normal",
    1: "Mild (S1) — lifestyle intervention recommended",
    2: "Moderate (S2) — assess for NASH; consider FIB-4 / elastography",
    3: "Severe (S3) — urgent hepatology referral; fibrosis evaluation",
}

print(f"\n  ROI summary (CRLB-reliable voxels, n={crlb_quality_mask.sum():,}):")
print(f"    Mean PDFF:    {summ_full['mean_pdff_pct']:.2f} %")
print(f"    Median PDFF:  {summ_full['median_pdff_pct']:.2f} %")
print(f"    Std PDFF:     {summ_full['std_pdff_pct']:.2f} %")
print(f"    P05 / P95:    {summ_full['p05_pdff_pct']:.2f} % / "
      f"{summ_full['p95_pdff_pct']:.2f} %")
print(f"    Mean CI width:{summ_full['mean_ci_width_pct']:.2f} pp")

print(f"\n  Clinical grade:")
print(f"    Grade {summ_full['grade']} — {steatosis_labels[summ_full['grade']]}")

# Steatosis grade thresholds table
print(f"\n  Steatosis grade thresholds (NASH-CRN / Kleiner 2005):")
for g, (lo, hi) in STEATOSIS_GRADES.items():
    marker = "◄" if g == summ_full["grade"] else " "
    hi_str = f"{hi:.0f}" if hi < 100 else "100"
    print(f"    Grade {g}: PDFF {lo:.0f}–{hi_str} %  {marker}")

# Clinical management recommendation
pdff_report = summ_full["mean_pdff_pct"]
print(f"\n  Management recommendation (PDFF = {pdff_report:.1f} %):")
if pdff_report < 5.0:
    print(f"    No steatosis detected.  Routine metabolic surveillance.")
elif pdff_report < 33.0:
    print(f"    Mild steatosis (S1): dietary and lifestyle intervention;")
    print(f"    serum ALT, AST, fasting glucose, lipid panel.  Repeat MRI in 12 months.")
elif pdff_report < 66.0:
    print(f"    Moderate steatosis (S2): metabolic syndrome workup;")
    print(f"    consider liver stiffness (MRE / FibroScan) for NASH screening.")
else:
    print(f"    Severe steatosis (S3): hepatology referral;")
    print(f"    liver biopsy or MR elastography for fibrosis staging recommended.")


# ─────────────────────────────────────────────────────────────────────────────
# 11.  PDFFResult inspection and map export
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("11. PDFFResult inspection and map export")
print("=" * 60)

# PDFFResult.as_dict() returns all available maps as a plain {str: ndarray}
# dict, ready for QuantSummary.add_pdff() or for saving to NIfTI.

maps_dict = result_nc.as_dict()
print(f"\n  Maps in result_nc.as_dict():")
for k, v in maps_dict.items():
    print(f"    {k:<18}  shape={v.shape}  dtype={v.dtype}  "
          f"range=[{v[liver_mask].min():.4f}, {v[liver_mask].max():.4f}]")

# Save all maps as NIfTI (using the GRE header as spatial reference)
ref_img = ants.image_read(MECHO_MAG)

def _save_map(arr, name):
    """Save a 3-D float32 array as NIfTI inside OUTDIR."""
    path = os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_{name}.nii.gz")
    ants.from_numpy(arr.astype(np.float32),
                    origin  = ref_img.origin[:3],
                    spacing = ref_img.spacing[:3],
                    direction = np.array(ref_img.direction).reshape(3,3)[:3,:3].tolist()
                    ).to_file(path)
    return path

paths = {}
for key in ["pdff_map", "r2star_map", "field_map_hz", "pdff_ci_lower",
            "pdff_ci_upper", "pdff_ci_width"]:
    arr = maps_dict.get(key) if key in maps_dict else ci_out.get(key)
    if arr is not None:
        paths[key] = _save_map(arr, key)

print(f"\n  Saved NIfTI maps:")
for k, p in paths.items():
    print(f"    {k}: {p}")


# ─────────────────────────────────────────────────────────────────────────────
# 12.  Visualisation
# ─────────────────────────────────────────────────────────────────────────────

mid_z = vol_shape[2] // 2

def _sl(arr):
    return arr[:, :, mid_z].T

# — Figure 1: method comparison —
fig1, axes1 = plt.subplots(2, 4, figsize=(16, 7))
panel_data = [
    (result_3pt.pdff_map,  "3-point Dixon",    0, 30, "hot"),
    (result_me.pdff_map,   "ME R2*-corrected", 0, 30, "hot"),
    (result_mp.pdff_map,   "Multipeak NLLS",   0, 30, "hot"),
    (result_ideal.pdff_map,"IDEAL iterative",  0, 30, "hot"),
    (result_me.r2star_map, "R2* (ME, s⁻¹)",   0, 200,"plasma"),
    (result_nc.pdff_map,   "PDFF T1+Noise corr",0,30,"hot"),
    (pdff_ci_width * 100,  "95% CI width (pp)",0, 10, "viridis"),
    (pdff_crlb * 100,      "CRLB σ PDFF (pp)", 0,  5, "magma"),
]
for ax, (arr, title, vmin, vmax, cmap) in zip(axes1.ravel(), panel_data):
    masked = np.where(liver_mask, arr, np.nan)
    im = ax.imshow(_sl(masked), cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
    ax.set_title(title, fontsize=8); ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig1.suptitle(f"{SUBJECT_ID} {SESSION_ID} — PDFF Methods and Uncertainty Maps",
              fontsize=10, fontweight="bold")
fig1.tight_layout()
fig1.savefig(os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_pdff_maps.png"),
             dpi=150)
plt.close(fig1)

# — Figure 2: per-voxel PDFF histograms (all methods) —
fig2, ax2 = plt.subplots(figsize=(8, 4))
bins = np.linspace(0, 60, 61)
for arr, label, col in [
    (result_3pt.pdff_map, "3-point Dixon",     "steelblue"),
    (result_me.pdff_map,  "ME R2*-corrected",  "darkorange"),
    (result_nc.pdff_map,  "ME + T1 + noise",   "forestgreen"),
    (result_mp.pdff_map,  "Multipeak NLLS",     "crimson"),
]:
    ax2.hist(arr[liver_mask]*100, bins=bins, alpha=0.5, color=col,
             label=label, density=True, histtype="stepfilled")
ax2.axvline(5.0,  color="gray", ls="--", lw=1, label="Grade 0/1 boundary (5%)")
ax2.axvline(33.0, color="gray", ls=":",  lw=1, label="Grade 1/2 boundary (33%)")
ax2.set_xlabel("PDFF (%)"); ax2.set_ylabel("Density")
ax2.set_title(f"{SUBJECT_ID} — Liver PDFF distributions by method")
ax2.legend(fontsize=7); ax2.grid(True, alpha=0.3)
fig2.tight_layout()
fig2.savefig(os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_pdff_histograms.png"),
             dpi=150)
plt.close(fig2)

print(f"\n  Figures saved to {OUTDIR}")


# ─────────────────────────────────────────────────────────────────────────────
# 13.  QuantSummary integration
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("13. QuantSummary integration")
print("=" * 60)

# add_pdff() accepts either a PDFFResult object or a plain dict.
# When given a PDFFResult, it automatically promotes .method,
# .t1_corrected, and .noise_corrected into extra_cols so every CSV row
# carries fit provenance alongside the statistical summaries.

qs = QuantSummary()

qs.add_pdff(
    result     = result_nc,          # PDFFResult object with all corrections
    roi_mask   = crlb_quality_mask,  # restrict to CRLB-reliable voxels
    subject_id = SUBJECT_ID,
    session_id = SESSION_ID,
    roi_label  = "liver",
    extra_cols = {
        "field_T":      FIELD_T,
        "n_echoes":     N_ECHOES,
        "te1_ms":       float(TE_MS[0]),
        "delta_te_ms":  float(TE_MS[1] - TE_MS[0]),
        "flip_angle":   FLIP_ANGLE_DEG,
        "tr_ms":        TR_MS,
        "liver_vol_cc": liver_vol_cc,
        "n_boot_ci":    200,
    },
)

print(repr(qs))
print(f"\n  CSV columns: {len(qs.rows[0])}")

csv_path = qs.write(
    os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_pdff_summary.csv")
)
print(f"  Written to:  {csv_path}")

# Inspect key output columns
row = qs.rows[0]
print(f"\n  Key summary values:")
for key in ["pdff_map_mean", "pdff_map_median", "pdff_map_std",
            "r2star_map_mean", "pdff_ci_lower_mean", "pdff_ci_upper_mean",
            "pdff_crlb_mean"]:
    if key in row:
        val = row[key]
        if isinstance(val, float) and not np.isnan(val):
            print(f"    {key:<26}: {val:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 14.  Multi-subject cohort loop skeleton
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("14. Multi-subject cohort loop skeleton")
print("=" * 60)

# For a multi-centre PDFF study, parallelise with joblib.Parallel and merge
# individual QuantSummary objects.  Each row records the full chain of
# corrections applied, making the CSV self-documenting.
#
# Typical cohort structure: 3–5 time-points, multiple ROIs (whole liver,
# right lobe only, segment IV), multiple methods for comparison.
#
# Reproducibility metrics available after accumulation:
#   qs_cohort.compute_icc("pdff_map")   → ICC(2,1) across subjects/sessions
#   qs_cohort.compute_cov("sub01", "pdff_map") → within-subject CoV

cohort = [
    {"id": "sub01", "sessions": ["BL", "FU06M", "FU12M"]},
    {"id": "sub02", "sessions": ["BL", "FU12M"]},
    {"id": "sub03", "sessions": ["BL"]},
    {"id": "sub04", "sessions": ["BL", "FU06M"]},
    {"id": "sub05", "sessions": ["BL", "FU06M", "FU12M"]},
]

qs_cohort = QuantSummary()
rng_coh   = np.random.default_rng(99)

for subj in cohort:
    sub_id = subj["id"]
    for ses_id in subj["sessions"]:
        # ── Replace with real data loading ──────────────────────────────
        # mag_path  = f"data/{sub_id}/{ses_id}_mGRE_mag.nii.gz"
        # mask_path = f"data/{sub_id}/{ses_id}_liver_mask.nii.gz"
        # gre_i     = ants.image_read(mag_path).numpy().astype(np.float32)
        # mask_i    = ants.image_read(mask_path).numpy().astype(bool)
        # r_i = fit_pdff_multiecho(gre_i, TE_MS, mask=mask_i)
        # r_i = correct_t1_bias(r_i, flip_angle_deg=3., tr_ms=6.)
        # r_i = correct_noise_bias(r_i, sigma=estimate_noise_sigma(gre_i))

        # Simulate inter-subject and longitudinal variation
        true_pdff = rng_coh.uniform(0.02, 0.40)   # subject-level PDFF
        sim_sh    = (12, 12, 6)
        sim_mask  = np.ones(sim_sh, bool)
        sim_pdff  = np.full(sim_sh, true_pdff, np.float32) + rng_coh.normal(0, 0.01, sim_sh).astype(np.float32)
        sim_r2s   = np.full(sim_sh, 50.0 + rng_coh.normal(0, 5, sim_sh), np.float32)
        sim_water = np.full(sim_sh, 1000. * (1 - true_pdff), np.float32)
        sim_fat   = np.full(sim_sh, 1000. * true_pdff, np.float32)
        sim_ci_lo = np.clip(sim_pdff - 0.01, 0, 1)
        sim_ci_hi = np.clip(sim_pdff + 0.01, 0, 1)

        r_sim = PDFFResult(
            pdff_map      = sim_pdff,
            water_map     = sim_water,
            fat_map       = sim_fat,
            r2star_map    = sim_r2s,
            field_map_hz  = np.zeros(sim_sh, np.float32),
            pdff_ci_lower = sim_ci_lo,
            pdff_ci_upper = sim_ci_hi,
            t1_corrected  = True,
            noise_corrected = True,
            method        = "multiecho_r2star_corrected",
            meta          = {"b0_T": FIELD_T, "flip_angle_deg": FLIP_ANGLE_DEG},
        )

        summ_i = roi_pdff_summary(r_sim.pdff_map, sim_mask,
                                  r_sim.pdff_ci_lower, r_sim.pdff_ci_upper)
        grade_i = summ_i["grade"]

        qs_cohort.add_pdff(
            result     = r_sim,
            roi_mask   = sim_mask,
            subject_id = sub_id,
            session_id = ses_id,
            roi_label  = "liver",
            extra_cols = {
                "field_T":      FIELD_T,
                "n_echoes":     N_ECHOES,
                "steatosis_grade": grade_i,
                "steatosis_label": summ_i["grade_str"],
            },
        )

        print(f"  {sub_id}  {ses_id}: "
              f"PDFF={summ_i['mean_pdff_pct']:.1f}%  "
              f"CI=[{summ_i['mean_ci_width_pct']:.1f}pp width]  "
              f"grade {grade_i} ({summ_i['grade_str']})")

# Reproducibility analysis
print(f"\n  Cohort summary ({len(qs_cohort)} rows, {len(cohort)} subjects):")
icc = qs_cohort.compute_icc("pdff_map")
print(f"  ICC(2,1) pdff_map: {icc['icc']:.3f}  "
      f"({icc['interpretation']})  "
      f"n_subj={icc['n_subj']}  n_sess={icc['n_sess']}")

for sub_id in ["sub01", "sub02", "sub05"]:
    cov = qs_cohort.compute_cov(sub_id, "pdff_map")
    if np.isfinite(cov):
        print(f"  CoV PDFF {sub_id}: {cov:.2f}%")

# Grade prevalence
rows_all = qs_cohort.rows
for grade_val in range(4):
    count = sum(r.get("steatosis_grade", -1) == grade_val for r in rows_all)
    print(f"  Grade {grade_val}: {count}/{len(rows_all)} rows")

# Write cohort CSV
cohort_csv = qs_cohort.write(os.path.join(OUTDIR, "cohort_pdff_summary.csv"))
print(f"\n  Cohort CSV: {cohort_csv}")
print(f"\nAll outputs in: {OUTDIR}")
