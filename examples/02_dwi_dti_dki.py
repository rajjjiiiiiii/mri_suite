"""
Example 02 — DWI, DTI, DKI, IVIM, FWE-DTI (dwi_mapping.py)
============================================================
Demonstrates all five diffusion models.

Data requirements
-----------------
  DWI series  — 4-D NIfTI with matching .bval and .bvec files (FSL format)
  DTI series  — same as DWI but with ≥6 non-collinear directions + b=0

Expected outputs
----------------
  ./dwi/   ADC map, IVIM (D, D*, f), DTI (MD, FA, AD, RD, tensor)
  ./dki/   DKI (ADC, K / MK)
  ./fwe/   FWE-DTI (f_free, MD, FA, AD, RD)

Pipeline stages
---------------
  1.  Load 4-D DWI NIfTI + bval / bvec files; verify shell structure.
  2.  Mono-exponential ADC fit: S(b) = S0 · exp(−b · ADC); 2–3 b-values.
  3.  IVIM bi-exponential fit: segment into pseudo-diffusion (low b) and
       true diffusion (high b) to recover D, D*, and perfusion fraction f.
  4.  DTI least-squares fit → diffusion tensor; eigendecomposition → FA,
       MD, AD, RD.
  5.  DKI fit (≥ 3 b-shells) → mean kurtosis MK, axial AK, radial RK, AWF.
  6.  FWE-DTI (free-water elimination) → f_free, corrected FA / MD / AD / RD.
  7.  check_fit() — quality masks for each model; plot_dti_summary() report.

Physics background
------------------
  Diffusion-weighted signal follows the Stejskal-Tanner equation:
    S(b) = S0 · exp(−b · ADC)      b = γ² G² δ² (Δ − δ/3)   [s/mm²]

  Diffusion tensor model (Basser 1994, J Magn Reson B 103:247):
    S(b, g) = S0 · exp(−b · gᵀ D g)
  where D is a 3 × 3 symmetric positive-definite tensor; eigenvalues
  λ1 ≥ λ2 ≥ λ3 yield:
    FA = √(3/2) · √(Σ(λᵢ − λ̄)²) / √(Σ λᵢ²)   [0, 1]
    MD = (λ1 + λ2 + λ3) / 3     AD = λ1     RD = (λ2 + λ3) / 2

  Diffusion kurtosis imaging (Jensen 2005, MRM 53:1432):
    ln S(b) ≈ ln S0 − b · ADC + b² · ADC² · MK / 6
  MK quantifies non-Gaussian diffusion caused by cellular membranes and
  organelles; elevated in densely packed white-matter tracts.

  IVIM bi-exponential model (Le Bihan 1988, Radiology 168:497):
    S(b) = S0 · [f · exp(−b(D + D*)) + (1−f) · exp(−b · D)]
  At b > 200 s/mm² the pseudo-diffusion term vanishes; D is recovered from
  a linear fit on ln S vs b; f and D* are then solved at low b.

Analysis notes
--------------
  - Use ≥ 6 non-collinear directions for DTI; ≥ 30 directions for robust FA
    in crossing-fibre regions; 64+ for HARDI / FO analysis.
  - IVIM requires b = 0 plus ≥ 5 b-values spanning 0–800 s/mm²; segment the
    fit (estimate D from b > 200 first, then solve for f / D*).
  - DKI needs ≥ 3 non-zero shells; recommended b_max 2 000–3 000 s/mm².
    MK < 0 indicates noise floor — apply a minimum-b threshold or regularise.
  - FWE-DTI is especially valuable in periventricular WM and ageing cohorts
    where partial-voluming with CSF inflates MD and depresses FA.
  - Always run Gibbs-ringing correction and eddy / motion correction before
    fitting (see Example 10 for the full DWI preprocessing chain).
"""

import logging

import numpy as np
import matplotlib.pyplot as plt

from mri_suite.mapping.diffusion.dwi_mapping import (
    calculate_adc,
    calculate_ivim,
    calculate_dti,
    calculate_dki,
    calculate_fwe_dti,
    check_fit,
    plot_dti_summary,
)

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

# Each model needs a 4-D series whose length matches its b-value list, so ADC,
# IVIM and DKI each read their own acquisition.
DWI_IMAGE  = "data/sub01_DWI.nii.gz"       # b = 0, 500, 1000          (ADC)
IVIM_IMAGE = "data/sub01_IVIM.nii.gz"      # b = 0 ... 1000, 9 values  (IVIM)
DKI_IMAGE  = "data/sub01_DKI.nii.gz"       # b = 0 ... 3000, 5 values  (DKI)
DTI_IMAGE  = "data/sub01_DTI.nii.gz"
BVAL_FILE  = "data/sub01_DTI.bval"
BVEC_FILE  = "data/sub01_DTI.bvec"
OUTDIR_DWI = "./dwi/"
OUTDIR_DKI = "./dki/"
OUTDIR_FWE = "./fwe/"


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Mono-exponential ADC (simplest model)
# ─────────────────────────────────────────────────────────────────────────────
# Fits S(b) = S0·exp(-b·ADC).
# Use when you have only 2–3 b-values and don't need IVIM separation.
# Typical brain ADC: ~0.7×10⁻³ mm²/s in WM, ~0.8×10⁻³ in GM.

b_vals_adc = [0, 500, 1000]   # s/mm²

out_adc = calculate_adc(
    DWI_IMAGE,
    b_vals  = b_vals_adc,
    outdir  = OUTDIR_DWI,
    adc_max = 4e-3,    # upper clip in mm²/s (4×10⁻³ covers free water)
)

print("Mono-exponential ADC:")
print(f"  Shape:  {out_adc['adc'].shape}")
print(f"  Mean:   {out_adc['adc'][out_adc['adc']>0].mean()*1e3:.3f} ×10⁻³ mm²/s")

# Diagnostic: signal vs b-value for one voxel.
# On real data pick your own voxel; here we take the centre of the volume.
x, y, z = (n // 2 for n in out_adc["adc"].shape)
fig, ax = check_fit(out_adc, x=x, y=y, z=z)
fig.savefig(f"{OUTDIR_DWI}/adc_voxel_fit.png", dpi=150)
plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Bi-exponential IVIM (two-stage fit)
# ─────────────────────────────────────────────────────────────────────────────
# Separates tissue diffusivity D from pseudodiffusion D* (microcirculation).
# IVIM: S(b) = S0·[f·exp(-b·(D+D*)) + (1-f)·exp(-b·D)]
#
# Two-stage fitting strategy:
#   Stage 1: Fit D from high-b volumes only (b ≥ split_b, default 200 s/mm²).
#            At high b, pseudodiffusion is negligible: S ≈ S0(1-f)·exp(-bD).
#   Stage 2: Fix D, fit f and D* over all b-values.
#
# Recommended b-value scheme (9 b-values): 0, 10, 20, 50, 100, 200, 400, 800, 1000.
# Biologically: D ≈ 0.7–1.0×10⁻³, D* ≈ 10–30×10⁻³ mm²/s, f ≈ 0.05–0.15.

b_vals_ivim = [0, 10, 20, 50, 100, 200, 400, 800, 1000]

out_ivim = calculate_ivim(
    IVIM_IMAGE,
    b_vals       = b_vals_ivim,
    ivim_split_b = 200.0,    # b-value threshold separating Stage 1 from Stage 2
    d_max        = 4e-3,
    d_star_max   = 0.1,      # D* < 100×10⁻³ mm²/s (physiological upper bound)
    outdir       = OUTDIR_DWI,
)

print("\nIVIM:")
print(f"  D mean:   {out_ivim['D'][out_ivim['D']>0].mean()*1e3:.3f} ×10⁻³ mm²/s")
print(f"  D* mean:  {out_ivim['D_star'][out_ivim['D_star']>0].mean()*1e3:.1f} ×10⁻³ mm²/s")
print(f"  f mean:   {out_ivim['f'][out_ivim['f']>0].mean():.3f}")

# IVIM curve overlay (signal + tissue-only component)
fig, ax = check_fit(out_ivim, x=x, y=y, z=z)
fig.savefig(f"{OUTDIR_DWI}/ivim_voxel_fit.png", dpi=150)
plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  DTI — Diffusion Tensor Imaging
# ─────────────────────────────────────────────────────────────────────────────
# Fits the full 3×3 symmetric diffusion tensor per voxel via weighted
# log-linear least squares:  ln S = ln S0 - b·gᵀDg
#
# Requires: ≥6 non-collinear gradient directions + ≥1 b=0 volume.
# Recommended: 30–60 directions at b=1000 s/mm² for robust FA.
#
# Outputs:
#   MD  = (λ1+λ2+λ3)/3  — mean diffusivity (mm²/s)
#   FA  = √(3/2)·√(Σ(λi-MD)²/Σλi²) — fractional anisotropy [0,1]
#   AD  = λ1             — axial diffusivity (parallel to fibres)
#   RD  = (λ2+λ3)/2     — radial diffusivity (perpendicular)
#   tensor (6 elements)  — for tractography

b_vals_dti = np.loadtxt(BVAL_FILE)             # shape (N,)
b_vecs_dti = np.loadtxt(BVEC_FILE).T           # FSL bvec is (3,N); transpose → (N,3)

out_dti = calculate_dti(
    DTI_IMAGE,
    b_vals  = b_vals_dti,
    b_vecs  = b_vecs_dti,
    outdir  = OUTDIR_DWI,
    md_max  = 4e-3,
)

print("\nDTI:")
print(f"  MD mean: {out_dti['MD'][out_dti['MD']>0].mean()*1e3:.3f} ×10⁻³ mm²/s")
print(f"  FA mean: {out_dti['FA'][out_dti['MD']>0].mean():.3f}")
print(f"  AD mean: {out_dti['AD'][out_dti['AD']>0].mean()*1e3:.3f} ×10⁻³ mm²/s")
print(f"  RD mean: {out_dti['RD'][out_dti['RD']>0].mean()*1e3:.3f} ×10⁻³ mm²/s")

# Four-panel slice summary: MD, FA, AD, RD
fig, axes = plot_dti_summary(out_dti, z=out_dti['MD'].shape[2]//2)
fig.savefig(f"{OUTDIR_DWI}/dti_summary.png", dpi=150)
plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  DKI — Diffusion Kurtosis Imaging
# ─────────────────────────────────────────────────────────────────────────────
# Extends the ADC model to capture non-Gaussian diffusion:
#   ln(S/S0) = -b·ADC + (b²·ADC²·K)/6
#
# K > 0: restricted diffusion (tissue microstructure present)
# K = 0: Gaussian (pure free water)
# K < 0: physically implausible (usually noise artefact)
#
# Requires: ≥3 b-values including b=0 and at least one high b (≥2000 s/mm²).
# High b-values are critical for DKI — K is only apparent at b>1000.

b_vals_dki = [0, 500, 1000, 2000, 3000]   # must include b ≥ 2000 for K

out_dki = calculate_dki(
    DKI_IMAGE,
    b_vals  = b_vals_dki,
    outdir  = OUTDIR_DKI,
    adc_max = 4e-3,
    k_max   = 3.0,    # clip K symmetrically; K > 3 is almost certainly noise
)

print("\nDKI:")
print(f"  ADC mean: {out_dki['adc'][out_dki['adc']>0].mean()*1e3:.3f} ×10⁻³ mm²/s")
print(f"  K mean:   {out_dki['K'][out_dki['adc']>0].mean():.3f}")
print(f"  MK mean:  {out_dki['mk'][out_dki['adc']>0].mean():.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  FWE-DTI — Free Water Eliminated DTI
# ─────────────────────────────────────────────────────────────────────────────
# Separates the CSF / free water contribution from tissue diffusion.
# Two-compartment model:
#   S(b,g) = S0 · [f·exp(-b·d_free) + (1-f)·exp(-b·gᵀDg)]
#
# f = free water fraction (useful in perivascular space research)
# D = corrected tissue diffusion tensor (FA/MD not contaminated by CSF)
#
# Fitted via IRLS (iterative reweighted least squares) alternating f and D.
# More meaningful than standard DTI near ventricles or in MS lesions.

out_fwe = calculate_fwe_dti(
    DTI_IMAGE,
    b_vals   = b_vals_dti,
    b_vecs   = b_vecs_dti,
    outdir   = OUTDIR_FWE,
    d_free   = 3.0e-3,    # free water diffusivity at 37°C
    max_iter = 100,
)

print("\nFWE-DTI:")
print(f"  f_free mean: {out_fwe['f_free'][out_fwe['MD']>0].mean():.3f}")
print(f"  Corrected MD: {out_fwe['MD'][out_fwe['MD']>0].mean()*1e3:.3f} ×10⁻³ mm²/s")
print(f"  Corrected FA: {out_fwe['FA'][out_fwe['MD']>0].mean():.3f}")

# Compare FA before and after FWE correction (near ventricles)
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
z = out_dti['FA'].shape[2] // 2
for ax, (arr, title) in zip(axes, [
    (out_dti['FA'],    "Standard FA"),
    (out_fwe['FA'],    "FWE-DTI FA"),
    (out_fwe['f_free'],"Free Water Fraction"),
]):
    im = ax.imshow(arr[:, :, z].T, cmap='gray', origin='lower', vmin=0, vmax=1)
    ax.set_title(title)
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)
fig.suptitle("DTI vs FWE-DTI — Slice {}".format(z))
fig.tight_layout()
fig.savefig(f"{OUTDIR_FWE}/fwe_comparison.png", dpi=150)
plt.close(fig)

print(f"\nAll DWI/DTI/DKI/FWE outputs written to {OUTDIR_DWI}, {OUTDIR_DKI}, {OUTDIR_FWE}")
