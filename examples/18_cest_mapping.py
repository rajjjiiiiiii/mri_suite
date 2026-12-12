"""
Example 18 — CEST Mapping Pipeline (cest_mapping.py)
=====================================================
Complete Chemical Exchange Saturation Transfer (CEST) MRI analysis pipeline:
Z-spectrum normalisation, WASSR B0 field-inhomogeneity correction, MTR
asymmetry APT-weighted imaging, three-pool Lorentzian fitting, and clinical
interpretation of amide proton transfer maps in a brain tumour protocol.

Pipeline stages
---------------
  1.  Load CEST 4-D series and S0 reference image
  2.  Compute Z-spectrum — S(ω) / S0 normalisation at each ppm offset
  3.  WASSR-style B0 correction — CubicSpline minimum search for Δf₀ per voxel
  4.  MTR asymmetry at 3.5 ppm — APT-weighted contrast
  5.  Three-pool Lorentzian fitting — water, amide, NOE
  6.  CESTResult dataclass assembly
  7.  Z-spectrum plots — representative voxel before/after B0 correction
  8.  Clinical interpretation — APT* in tumour vs normal tissue

Physics background
------------------
  CEST MRI (Ward 2000, van Zijl 2011): a selective RF saturation pulse is
  applied at frequency offset ω from water (in ppm).  Saturated exchangeable
  protons (e.g. amide –NH at +3.5 ppm, hydroxyl –OH at +1 ppm, amine –NH₂
  at +2 ppm) transfer their saturation to bulk water via chemical exchange,
  causing a measurable reduction in the water signal S(ω).

  Z-spectrum: Z(ω) = S(ω) / S₀   ∈ [0, 1]
  Z = 0 means complete saturation; Z = 1 means no saturation effect.

  MTR asymmetry (APT*):
    MTR_asym(Δω) = Z(-Δω) − Z(+Δω)
    APT* = MTR_asym(3.5 ppm) = Z(-3.5 ppm) − Z(+3.5 ppm)
  Positive APT* indicates net amide proton signal from the +3.5 ppm pool.
  APT* is elevated in tumours (high mobile protein content) and reflects
  intracellular pH (Longo 2011).

  WASSR B0 correction (Kim 2009): the Water Saturation Shift Referencing
  spectrum is acquired with very low saturation power (B1 ~ 0.5 µT) so that
  only direct water saturation (Lorentzian centred at 0 ppm) is visible, and
  its minimum gives the per-voxel B0 offset Δf₀.  correct_b0_wassr applies
  the same idea to the Z-spectrum it is given: it fits a cubic spline per
  voxel, takes the offset of the spline minimum (searched on a dense grid of
  10 × n_offsets points) as Δf₀, and re-samples that same spectrum shifted by
  Δf₀ so the minimum sits at 0 ppm.  It does not take a separate WASSR
  acquisition; here it is run on the CEST Z-spectrum itself.

  Three-pool Lorentzian model (Zaiss & Bachert 2013):
    Z_fit(ω) = 1 − Σ_k  A_k · (Γ_k/2)² / [(ω−ω_k)² + (Γ_k/2)²]
    Pool k: water (ω₀=0, Γ≈1–2 ppm), amide (ω_a=3.5 ppm, Γ≈1 ppm),
            NOE (ω_n=−3.5 ppm, Γ≈1.5 ppm).
    fit_lorentzian keeps the pool centres ω_k fixed and fits A_k and Γ_k.
    NOE (Nuclear Overhauser Enhancement) at −3.5 ppm arises from
    magnetisation transfer from aliphatic protons; it contaminates the
    conventional MTR_asym at 3.5 ppm and should be modelled explicitly.

  Clinical note: APT* > 2% in a brain mass is associated with active tumour
  vs post-treatment change (pseudo-progression).  APT* correlates with WHO
  grade (r ≈ 0.74, Togao 2014) and can guide biopsy targeting.

Analysis notes
--------------
  - Acquire CEST with B1 ≈ 2–3 µT, tsat ≈ 2 s, saturation bandwidth matched
    to the field strength (B0 = 3T → Δω range ±6 ppm recommended).
  - WASSR should cover ±1.5 ppm with B1 ≤ 0.5 µT for accurate B0 mapping.
  - For Z-spectrum fitting, provide at least 5 offsets on each side of water;
    the OFFSETS_PPM list used here gives 15 offsets at 3T-standard positions.
  - Interleave M0 (S0) acquisition every N_offsets to correct for T1/T2*
    relaxation during the saturation train (especially important at 7T).
  - Registration: co-register S0 to an anatomical T1w before warping to MNI
    for group-level APT* analysis.
"""

from __future__ import annotations

import logging
import os
import numpy as np
import matplotlib.pyplot as plt

from mri_suite.mapping.exchange.cest_mapping import (
    # Z-spectrum
    compute_zspectrum,
    # B0 correction
    correct_b0_wassr,
    # MTR asymmetry
    compute_mtr_asym,
    # APT-weighted map
    compute_apt_weighted,
    # Lorentzian fitting
    fit_lorentzian,
    # Result dataclass
    CESTResult,
)
from mri_suite.clinical.study_summary import QuantSummary

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths — replace with real files
# ─────────────────────────────────────────────────────────────────────────────

# 4-D CEST series: (x, y, z, n_offsets) — one volume per saturation offset
CEST_4D  = "data/sub01_CEST_series.nii.gz"

# S0 reference: unsaturated water image (same grid as CEST series)
S0_IMAGE = "data/sub01_CEST_S0.nii.gz"

# Saturation frequency offsets in ppm (15 offsets; order matches 4-D volumes)
OFFSETS_PPM = [-6.0, -5.0, -4.0, -3.5, -3.0, -2.0, -1.0,
                0.0,
                1.0,  2.0,  3.0,  3.5,  4.0,  5.0,  6.0]

# Brain mask (same grid as CEST)
BRAIN_MASK = "data/sub01_CEST_brain_mask.nii.gz"

# Tumour ROI mask for clinical comparison
TUMOUR_MASK = "data/sub01_tumour_mask.nii.gz"

# Normal tissue ROI (contralateral NAWM or cortex)
NORMAL_MASK = "data/sub01_normal_tissue_mask.nii.gz"

OUTDIR     = "./cest/"
SUBJECT_ID = "sub01"
SESSION_ID = "BL"

os.makedirs(OUTDIR, exist_ok=True)

OFFSETS_PPM = np.array(OFFSETS_PPM, dtype=np.float64)
N_OFFSETS   = len(OFFSETS_PPM)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load CEST 4-D series and S0 reference
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. Load CEST 4-D series and S0 reference")
print("=" * 60)

import ants

cest_img = ants.image_read(CEST_4D)
cest_arr = cest_img.numpy().astype(np.float32)  # (x, y, z, n_offsets)
vox_mm   = np.array(cest_img.spacing[:3])

s0_img   = ants.image_read(S0_IMAGE)
s0_arr   = s0_img.numpy().astype(np.float32)    # (x, y, z)

brain_mask  = ants.image_read(BRAIN_MASK).numpy().astype(bool)
tumour_mask = ants.image_read(TUMOUR_MASK).numpy().astype(bool)
normal_mask = ants.image_read(NORMAL_MASK).numpy().astype(bool)

assert cest_arr.shape[3] == N_OFFSETS, (
    f"CEST 4-D has {cest_arr.shape[3]} volumes but "
    f"{N_OFFSETS} offsets were specified."
)
assert cest_arr.shape[:3] == s0_arr.shape, (
    f"CEST grid {cest_arr.shape[:3]} ≠ S0 grid {s0_arr.shape}"
)

vol_shape = cest_arr.shape[:3]

print(f"\n  CEST series shape:  {cest_arr.shape}  (x, y, z, n_offsets)")
print(f"  S0 image shape:     {s0_arr.shape}")
print(f"  Voxel size (mm):    {vox_mm}")
print(f"  Offsets ({N_OFFSETS}):      {OFFSETS_PPM.tolist()} ppm")
print(f"  Brain mask voxels:  {brain_mask.sum():,}")
print(f"  Tumour voxels:      {tumour_mask.sum():,}")
print(f"  Normal tissue voxels: {normal_mask.sum():,}")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Compute Z-spectrum — S(ω)/S0 normalisation
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. Compute Z-spectrum (Z = S/S0)")
print("=" * 60)

# Z-spectrum: normalise each saturation-offset volume by the S0 reference.
# Voxels outside the mask, or with S0 <= 0, are set to 0; Z is clipped to
# [0, 1] (values outside that range are noise).
#
# Z(ω) = S(ω) / S0
# Z = 0: complete saturation (direct water saturation at 0 ppm)
# Z = 1: no saturation effect (far off-resonance offsets, e.g. ±6 ppm)

zspec_out = compute_zspectrum(
    cest_series = cest_arr,       # (x, y, z, n_offsets) array or NIfTI path
    s0_image    = s0_arr,         # (x, y, z); None → max signal over offsets
    offsets_ppm = OFFSETS_PPM,
    mask        = brain_mask,
)

z_spec = zspec_out["z_spectrum"]   # (x, y, z, n_offsets) in [0, 1]

# Z-spectrum summary at key offsets
print(f"\n  Z-spectrum (brain mean ± std):")
key_offsets = {0.0: "water dip (direct saturation)",
               3.5: "amide / APT+",
              -3.5: "NOE",
               6.0: "far off-resonance (≈1 expected)"}
for ppm_key, label in key_offsets.items():
    idx = np.argmin(np.abs(OFFSETS_PPM - ppm_key))
    z_val = z_spec[:, :, :, idx][brain_mask]
    print(f"    {ppm_key:+5.1f} ppm  [{label}]:"
          f"  mean={z_val.mean():.4f}  std={z_val.std():.4f}")

print(f"\n  Minimum Z-value (water dip) expected near 0 ppm,")
print(f"  indicating direct water saturation of ≈ {1-z_spec[:,:,:,OFFSETS_PPM.tolist().index(0.0)][brain_mask].mean():.1%}.")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  WASSR B0 correction
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. WASSR-style B0 correction (CubicSpline minimum search)")
print("=" * 60)

# WASSR-style correction: fit a cubic spline to each voxel's Z-spectrum and
# locate its minimum on a dense offset grid (10 × n_offsets points, so the
# Δf₀ resolution is ~0.1 ppm for this ±6 ppm range).  The resulting Δf₀ map
# (in ppm) is the local B0 offset.  The same spectrum is then re-sampled from
# the spline at OFFSETS_PPM + Δf₀, which moves the minimum to 0 ppm, before
# computing APT*.  B0_T is used only to convert the ppm map to Hz.
#
# B0 non-uniformity at 3T typically ranges from ±0.5 ppm across the brain.
# Errors of 0.1 ppm in B0 can cause APT* errors of ~0.5–1%, which is larger
# than the expected APT* difference between tumour grades (~1–2%).

b0_out = correct_b0_wassr(
    z_spectrum  = z_spec,          # (x, y, z, n_offsets) uncorrected
    offsets_ppm = OFFSETS_PPM,
    mask        = brain_mask,
    B0_T        = 3.0,             # field strength, for the Hz map only
)

b0_map         = b0_out["b0_shift_ppm"]     # (x, y, z) B0 error in ppm
b0_map_hz      = b0_out["b0_shift_hz"]      # (x, y, z) same, in Hz
z_spec_corrected = b0_out["z_corrected"]    # (x, y, z, n_offsets) after shift

b0_brain = b0_map[brain_mask]
print(f"\n  B0 offset map (brain):")
print(f"    Mean:    {b0_brain.mean():+.4f} ppm  "
      f"({'slight negative shift' if b0_brain.mean() < 0 else 'slight positive shift'})")
print(f"    Std:     {b0_brain.std():.4f} ppm")
print(f"    Max:     {b0_brain.max():+.4f} ppm")
print(f"    Min:     {b0_brain.min():+.4f} ppm")
print(f"    Mean in Hz at 3T: {b0_map_hz[brain_mask].mean():+.1f} Hz")
print(f"    |B0| > 0.3 ppm voxels: {(np.abs(b0_brain) > 0.3).sum():,}  "
      f"(significant off-resonance requiring correction)")
print(f"\n  B0 correction quality — Z at 0 ppm after correction:")
z0_corr = z_spec_corrected[:, :, :, np.argmin(np.abs(OFFSETS_PPM))][brain_mask]
print(f"    Mean Z(0 ppm) post-correction: {z0_corr.mean():.4f}")
print(f"    (Should be the minimum Z across the spectrum.)")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  MTR asymmetry at 3.5 ppm (APT-weighted)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. MTR asymmetry at 3.5 ppm (APT*)")
print("=" * 60)

# APT* = MTRasym(3.5 ppm) = Z(-3.5 ppm) - Z(+3.5 ppm)
#
# Positive APT* reflects net transfer from amide protons at +3.5 ppm relative
# to water.  In practice NOE contributions from −3.5 ppm reduce APT* (NOE
# magnetisation transfer also causes signal decrease at +3.5 ppm via the MT
# effect on the other side).  True APT* requires Lorentzian fitting to
# separate amide from NOE contributions (step 5).

mtr_out = compute_mtr_asym(
    z_corrected = z_spec_corrected,
    offsets_ppm = OFFSETS_PPM,
    target_ppm  = 3.5,
    mask        = brain_mask,
)

mtr_asym_map = mtr_out["mtr_asym_map"]   # (x, y, z) signed fraction (×100 → %)

# compute_apt_weighted is MTR_asym fixed at 3.5 ppm (APTw, Zhou 2019); it
# gives the same values as mtr_asym_map above, under the APTw label.
apt_out = compute_apt_weighted(
    z_corrected = z_spec_corrected,
    offsets_ppm = OFFSETS_PPM,
    mask        = brain_mask,
)
apt_map = apt_out["aptw_map"]             # (x, y, z)

print(f"\n  APT* map (brain):")
print(f"    Mean:    {mtr_asym_map[brain_mask].mean() * 100:+.3f}%")
print(f"    Std:     {mtr_asym_map[brain_mask].std()  * 100:.3f}%")
print(f"    Max:     {mtr_asym_map[brain_mask].max()  * 100:+.3f}%")
print(f"\n  Tumour vs normal tissue APT*:")
apt_tumour = mtr_asym_map[tumour_mask] * 100
apt_normal = mtr_asym_map[normal_mask] * 100
print(f"    Tumour:         {apt_tumour.mean():+.3f}% ± {apt_tumour.std():.3f}%")
print(f"    Normal tissue:  {apt_normal.mean():+.3f}% ± {apt_normal.std():.3f}%")
delta_apt = apt_tumour.mean() - apt_normal.mean()
print(f"    ΔAPT* (tumour-normal): {delta_apt:+.3f}%")
print(f"\n  Clinical: ΔAPT* > 1.5% suggests active high-grade glioma;")
print(f"  ΔAPT* < 0.5% is consistent with treatment-related change or low-grade.")
print(f"  This subject: {'elevated APT* — active tumour suspected' if delta_apt > 1.5 else 'APT* within normal range for this field strength'}.")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Three-pool Lorentzian fitting
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. Three-pool Lorentzian fitting (water, amide, NOE)")
print("=" * 60)

# The three-pool Lorentzian model decomposes the measured Z-spectrum into
# contributions from:
#   Water pool:  ω₀=0 ppm,   Γ ≈ 1–2 ppm,   A_water ≈ 0.85–0.95
#   Amide pool:  ω₀=+3.5 ppm, Γ ≈ 1 ppm,    A_amide ≈ 0.01–0.05
#   NOE pool:    ω₀=−3.5 ppm, Γ ≈ 1.5 ppm,  A_NOE   ≈ 0.01–0.06
#
# Fitting is performed voxel-wise using bounded least-squares
# (scipy.optimize.curve_fit).  Pool centres are fixed at pool_centers_ppm;
# for every pool A ∈ [0, 1] and Γ ∈ [0.1, 10] ppm, starting from A = 0.5,
# Γ = 1 ppm.  Centres 0, +3.5 and −3.5 ppm are labelled water, amide and noe
# in the output keys (other centres become pool{k}).

lorentz_out = fit_lorentzian(
    z_spectrum       = z_spec_corrected,
    offsets_ppm      = OFFSETS_PPM,
    pool_centers_ppm = [0.0, 3.5, -3.5],   # water, amide, NOE
    mask             = brain_mask,
)

# Fitted parameter maps: A, Gamma per pool (omega0 is the fixed centre)
print(f"\n  Fitted pool parameters (brain ROI means):")
for pool in ["water", "amide", "noe"]:
    A     = lorentz_out[f"amplitude_{pool}"][brain_mask].mean()
    gamma = lorentz_out[f"width_{pool}"][brain_mask].mean()
    omega = lorentz_out[f"center_{pool}"][brain_mask].mean()
    print(f"    {pool.capitalize():5s}: A={A:.4f}  Γ={gamma:.3f} ppm  "
          f"ω₀={omega:+.3f} ppm (fixed)")

fit_rmse = lorentz_out["fit_residual"][brain_mask].mean()   # per-voxel RMS residual
print(f"\n  Fit RMSE (brain mean): {fit_rmse:.6f}  "
      f"({'excellent fit' if fit_rmse < 0.01 else 'acceptable' if fit_rmse < 0.03 else 'poor fit — check B0 correction'})")

# Corrected APT from Lorentzian decomposition (amide Lorentzian amplitude)
apt_lorentz_tumour = lorentz_out["amplitude_amide"][tumour_mask].mean() * 100
apt_lorentz_normal = lorentz_out["amplitude_amide"][normal_mask].mean() * 100
print(f"\n  Lorentzian-corrected amide amplitude:")
print(f"    Tumour:         {apt_lorentz_tumour:.3f}%")
print(f"    Normal tissue:  {apt_lorentz_normal:.3f}%")
print(f"    (Lorentzian APT removes NOE contamination from MTR_asym.)")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  CESTResult dataclass assembly
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. CESTResult dataclass assembly")
print("=" * 60)

# CESTResult holds the maps only; subject/session IDs and acquisition
# metadata are kept alongside it (here in the saved archive).
result = CESTResult(
    z_spectrum      = z_spec,
    z_corrected     = z_spec_corrected,
    b0_shift_ppm    = b0_map,
    mtr_asym_map    = mtr_asym_map,
    apt_map         = apt_map,
    lorentzian_fits = lorentz_out,
)

acq_metadata = {
    "n_offsets":      N_OFFSETS,
    "b1_sat_uT":      2.0,    # saturation B1 field (µT)
    "tsat_s":         2.0,    # saturation duration (s)
    "field_strength": 3.0,    # Tesla
    "scanner_model":  "Siemens Prisma",
}

print(f"\n  CESTResult fields:")
print(f"    Subject:            {SUBJECT_ID}")
print(f"    Session:            {SESSION_ID}")
print(f"    Z-spectrum shape:   {result.z_corrected.shape}")
print(f"    B0 map range:       [{result.b0_shift_ppm[brain_mask].min():.4f}, "
      f"{result.b0_shift_ppm[brain_mask].max():.4f}] ppm")
print(f"    APT* map range:     [{result.apt_map[brain_mask].min()*100:.3f}, "
      f"{result.apt_map[brain_mask].max()*100:.3f}]%")
print(f"    Lorentzian maps:    {sorted(result.lorentzian_fits)}")

# Save result to compressed numpy archive for downstream analysis
# (CESTResult has no save method; write its arrays with numpy).
save_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_cest_result.npz")
np.savez_compressed(
    save_path,
    offsets_ppm  = OFFSETS_PPM,
    z_spectrum   = result.z_spectrum,
    z_corrected  = result.z_corrected,
    b0_shift_ppm = result.b0_shift_ppm,
    mtr_asym_map = result.mtr_asym_map,
    apt_map      = result.apt_map,
    brain_mask   = brain_mask,
    tumour_mask  = tumour_mask,
    voxel_mm     = vox_mm,
    **{f"lorentz_{k}": v for k, v in result.lorentzian_fits.items()},
    **{f"meta_{k}": v for k, v in acq_metadata.items()},
)
print(f"\n  CESTResult saved to: {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Z-spectrum plots — before/after B0 correction, representative voxel
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. Z-spectrum visualisation")
print("=" * 60)

# Select a representative voxel near the tumour centroid
if tumour_mask.sum() > 0:
    coords = np.argwhere(tumour_mask)
    centroid = coords.mean(axis=0).astype(int)
    rep_vox = tuple(np.clip(centroid, 0,
                            np.array(vol_shape) - 1))
else:
    rep_vox = tuple(v // 2 for v in vol_shape)

z_raw_vox  = z_spec[rep_vox[0], rep_vox[1], rep_vox[2], :]
z_corr_vox = z_spec_corrected[rep_vox[0], rep_vox[1], rep_vox[2], :]

# Lorentzian fit for the representative voxel (evaluated at OFFSETS_PPM)
z_fit_vox = lorentz_out["z_fit"][rep_vox[0], rep_vox[1], rep_vox[2], :]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Panel 1: raw vs B0-corrected Z-spectrum for representative voxel
axes[0].plot(OFFSETS_PPM, z_raw_vox,  "o--", color="steelblue",
             lw=1.2, ms=5, label="Raw Z-spectrum")
axes[0].plot(OFFSETS_PPM, z_corr_vox, "s-",  color="coral",
             lw=1.5, ms=5, label="B0-corrected")
axes[0].plot(OFFSETS_PPM, z_fit_vox, "k-", lw=1.0, label="Lorentzian fit")
axes[0].axvline(0,   color="gray",  ls=":", lw=0.8)
axes[0].axvline(3.5, color="green", ls="--", lw=0.8, label="APT (3.5 ppm)")
axes[0].axvline(-3.5, color="purple", ls="--", lw=0.8, label="NOE (−3.5 ppm)")
axes[0].set_xlabel("Saturation offset (ppm)")
axes[0].set_ylabel("Z = S/S0")
axes[0].set_title(f"Z-spectrum (voxel {rep_vox})")
axes[0].invert_xaxis()   # convention: downfield (+ppm) on left
axes[0].set_ylim(-0.05, 1.1)
axes[0].legend(fontsize=7)
axes[0].grid(True, alpha=0.3)

# Panel 2: MTR asymmetry curve for the representative voxel
mtr_asym_vox = z_corr_vox[:N_OFFSETS//2][::-1] - z_corr_vox[N_OFFSETS//2+1:]
pos_offsets  = OFFSETS_PPM[N_OFFSETS//2+1:]
axes[1].plot(pos_offsets, mtr_asym_vox * 100, "o-", color="darkgreen", lw=1.5)
axes[1].axvline(3.5, color="green", ls="--", lw=0.8)
axes[1].axhline(0,   color="gray",  ls="-",  lw=0.5)
axes[1].set_xlabel("Offset (ppm)")
axes[1].set_ylabel("MTR asymmetry (%)")
axes[1].set_title("MTR_asym curve (representative voxel)")
axes[1].grid(True, alpha=0.3)

# Panel 3: APT* map (mid-axial slice)
mid_z = vol_shape[2] // 2
apt_slice = mtr_asym_map[:, :, mid_z] * 100   # convert to %
im = axes[2].imshow(apt_slice.T, cmap="RdYlBu_r", vmin=-3, vmax=5,
                    origin="lower", aspect="equal")
plt.colorbar(im, ax=axes[2], label="APT* (%)")
if tumour_mask[:, :, mid_z].any():
    axes[2].contour(tumour_mask[:, :, mid_z].T, levels=[0.5],
                    colors="black", linewidths=1.0)
axes[2].set_title(f"APT* map — slice z={mid_z}  (black=tumour ROI)")
axes[2].axis("off")

fig.suptitle(f"{SUBJECT_ID} — CEST Mapping", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_cest_maps.png"),
            dpi=150)
plt.close(fig)
print(f"\n  Z-spectrum and APT* figure saved.")

# Print key values at the representative voxel
print(f"\n  Representative voxel {rep_vox}:")
print(f"    Z(0 ppm)  raw / corrected: "
      f"{z_raw_vox[N_OFFSETS//2]:.4f} / {z_corr_vox[N_OFFSETS//2]:.4f}")
print(f"    B0 offset: {b0_map[rep_vox]:.4f} ppm")
print(f"    APT*:      {mtr_asym_map[rep_vox]*100:.3f}%")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  Clinical interpretation
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. Clinical interpretation")
print("=" * 60)

print(f"\n  === CEST Clinical Report ===")
print(f"  Subject: {SUBJECT_ID}   Session: {SESSION_ID}")
print(f"\n  Z-spectrum quality:")
print(f"    Offsets acquired:    {N_OFFSETS}  (range {OFFSETS_PPM.min()}–{OFFSETS_PPM.max()} ppm)")
print(f"    B0 mean offset:      {b0_map[brain_mask].mean():+.4f} ppm  "
      f"({'field uniformity acceptable' if abs(b0_map[brain_mask].mean()) < 0.2 else 'shimming may be suboptimal'})")
print(f"\n  APT-weighted imaging (MTR_asym at 3.5 ppm):")
print(f"    Tumour core:         {apt_tumour.mean():+.3f}% ± {apt_tumour.std():.3f}%")
print(f"    Normal tissue:       {apt_normal.mean():+.3f}% ± {apt_normal.std():.3f}%")
print(f"    Contrast (Δ):        {delta_apt:+.3f}%")
print(f"\n  Lorentzian-corrected APT:")
print(f"    Tumour amide pool:   {apt_lorentz_tumour:.3f}%")
print(f"    Normal amide pool:   {apt_lorentz_normal:.3f}%")
print(f"\n  Interpretation:")
if delta_apt > 2.0:
    print(f"    ELEVATED APT* in tumour (ΔAPT* = {delta_apt:.1f}% > 2%).")
    print(f"    Consistent with active high-grade glioma (WHO grade III/IV).")
    print(f"    Recommended: correlate with perfusion (DSC-MRI) and DWI.")
    print(f"    Consider biopsy targeting the region of highest APT* signal.")
elif delta_apt > 0.5:
    print(f"    MILDLY ELEVATED APT* (ΔAPT* = {delta_apt:.1f}%, 0.5–2%).")
    print(f"    Differential: low-grade glioma, subacute infarct, or")
    print(f"    treatment effect.  Recommend follow-up CEST in 3 months.")
else:
    print(f"    Normal APT* range (ΔAPT* = {delta_apt:.1f}% ≤ 0.5%).")
    print(f"    Favours treatment-related change or pseudo-progression.")
    print(f"    Clinical management: continue current treatment protocol.")


# ─────────────────────────────────────────────────────────────────────────────
# QuantSummary integration
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("QuantSummary — CEST metrics")
print("=" * 60)

qs = QuantSummary()

# add_cest takes the CESTResult directly and maps its fields to the CSV
# columns: mtr_asym_map → mtr_asym, apt_map → apt_weighted, the Lorentzian
# amplitude_noe (from lorentzian_fits) → noe_map, b0_shift_ppm → wassr_b0.
# The CSV stores CEST contrasts in percent; cest_mapping returns fractions of
# S0, so add_cest multiplies those by 100 itself (do not pre-scale).  It
# summarises one ROI per call (one CSV row per ROI).
for roi_label, roi in {"brain":  brain_mask,
                       "tumour": tumour_mask,
                       "normal": normal_mask}.items():
    qs.add_cest(
        result,
        roi_mask   = roi,
        subject_id = SUBJECT_ID,
        session_id = SESSION_ID,
        roi_label  = roi_label,
        extra_cols = {"b1_sat_uT": 2.0, "tsat_s": 2.0, "field_T": 3.0},
    )

print(repr(qs))
qs_csv = qs.write(os.path.join(OUTDIR,
                               f"{SUBJECT_ID}_{SESSION_ID}_cest_summary.csv"))
print(f"\n  QuantSummary CSV: {qs_csv}")


# ─────────────────────────────────────────────────────────────────────────────
# Multi-subject cohort loop skeleton
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("Multi-subject cohort loop skeleton")
print("=" * 60)

cohort = [
    {"id": "sub01", "sessions": ["BL", "FU3M"]},
    {"id": "sub02", "sessions": ["BL"]},
    {"id": "sub03", "sessions": ["BL", "FU3M", "FU6M"]},
]

cohort_qs = QuantSummary()

for i_subj, subj in enumerate(cohort):
    sub_id = subj["id"]
    for i_ses, ses_id in enumerate(subj["sessions"]):
        # ── In practice: load real CEST series and masks ──
        # cest_path = f"data/{sub_id}/{ses_id}_CEST.nii.gz"
        # s0_path   = f"data/{sub_id}/{ses_id}_CEST_S0.nii.gz"
        # ...
        #
        # Simulate:
        rng_s = np.random.default_rng([i_subj, i_ses])   # reproducible per session
        sim_shape  = (20, 20, 20)
        sim_s0     = rng_s.uniform(800, 1200, sim_shape).astype(np.float32)
        sim_z      = rng_s.uniform(0.3, 1.0, (*sim_shape, N_OFFSETS))
        sim_cest   = (sim_z * sim_s0[..., None]).astype(np.float32)   # S = Z · S0
        sim_brain  = np.ones(sim_shape, dtype=bool)
        sim_tumour = rng_s.random(sim_shape) > 0.85

        zsp_s = compute_zspectrum(sim_cest, sim_s0, OFFSETS_PPM, mask=sim_brain)
        mtr_s = compute_mtr_asym(zsp_s["z_spectrum"], OFFSETS_PPM,
                                 target_ppm=3.5, mask=sim_brain)
        apt_tumour_s = mtr_s["mtr_asym_map"][sim_tumour].mean() * 100
        b0_s  = zsp_s["z_spectrum"][:, :, :, N_OFFSETS//2][sim_brain].mean()

        # One row per session: APT* statistics in the tumour ROI plus scalars.
        # The compute_mtr_asym dict goes in as is (fractions → % in the CSV).
        cohort_qs.add_cest(
            mtr_s,
            roi_mask   = sim_tumour,
            subject_id = sub_id,
            session_id = ses_id,
            roi_label  = "tumour",
            extra_cols = {"z_at_0ppm": float(b0_s),
                          "n_tumour_vox": int(sim_tumour.sum())},
        )

        print(f"  {sub_id}  {ses_id}: "
              f"APT*(tumour)={apt_tumour_s:+.3f}%  "
              f"Z(0 ppm)={b0_s:.4f}")

cohort_csv = cohort_qs.write(os.path.join(OUTDIR, "cohort_cest_summary.csv"))
print(f"\n  Cohort QuantSummary: {len(cohort_qs)} rows → {cohort_csv}")

print(f"\nAll outputs in: {OUTDIR}")
