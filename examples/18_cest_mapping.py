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
  3.  WASSR B0 correction — CubicSpline minimum search for Δf₀ per voxel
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
  only direct water saturation (Lorentzian centred at 0 ppm) is visible.
  A cubic spline is fitted to the WASSR Z-spectrum, and its minimum is
  found by Brent's method to yield the per-voxel B0 offset Δf₀.  The CEST
  Z-spectrum is then shifted by −Δf₀ before computing MTR_asym.

  Three-pool Lorentzian model (Zaiss & Bachert 2013):
    Z_fit(ω) = 1 − Σ_k  A_k · (Γ_k/2)² / [(ω−ω_k)² + (Γ_k/2)²]
    Pool k: water (ω₀=0, Γ≈1–2 ppm), amide (ω_a=3.5 ppm, Γ≈1 ppm),
            NOE (ω_n=−3.5 ppm, Γ≈1.5 ppm).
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
# Voxels with S0 < noise_floor are excluded to avoid division by near-zero.
#
# Z(ω) = S(ω) / S0
# Z = 0: complete saturation (direct water saturation at 0 ppm)
# Z = 1: no saturation effect (far off-resonance offsets, e.g. ±6 ppm)

zspec_out = compute_zspectrum(
    cest_arr    = cest_arr,       # (x, y, z, n_offsets)
    s0_arr      = s0_arr,         # (x, y, z)
    offsets_ppm = OFFSETS_PPM,
    mask        = brain_mask,
    noise_floor = 50.0,           # exclude voxels with S0 < 50 (scanner units)
    clip        = True,           # clip Z to [0, 1] — negative values are noise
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
print("3. WASSR B0 correction (CubicSpline minimum search)")
print("=" * 60)

# WASSR: fit a cubic spline to the low-power Z-spectrum and locate its minimum
# frequency offset by Brent's method.  The resulting Δf₀ map (in ppm) is the
# local B0 offset.  The CEST Z-spectrum is then shifted by −Δf₀ (interpolated
# onto the original OFFSETS_PPM grid) before computing APT*.
#
# B0 non-uniformity at 3T typically ranges from ±0.5 ppm across the brain.
# Errors of 0.1 ppm in B0 can cause APT* errors of ~0.5–1%, which is larger
# than the expected APT* difference between tumour grades (~1–2%).

b0_out = correct_b0_wassr(
    z_spectrum  = z_spec,          # (x, y, z, n_offsets) uncorrected
    offsets_ppm = OFFSETS_PPM,
    mask        = brain_mask,
    spline_k    = 3,               # cubic spline order
    interp_step = 0.001,           # ppm resolution for spline minimum search
)

b0_map         = b0_out["b0_offset_ppm"]    # (x, y, z) B0 error in ppm
z_spec_corrected = b0_out["z_corrected"]    # (x, y, z, n_offsets) after shift

b0_brain = b0_map[brain_mask]
print(f"\n  B0 offset map (brain):")
print(f"    Mean:    {b0_brain.mean():+.4f} ppm  "
      f"({'slight negative shift' if b0_brain.mean() < 0 else 'slight positive shift'})")
print(f"    Std:     {b0_brain.std():.4f} ppm")
print(f"    Max:     {b0_brain.max():+.4f} ppm")
print(f"    Min:     {b0_brain.min():+.4f} ppm")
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
    z_spectrum  = z_spec_corrected,
    offsets_ppm = OFFSETS_PPM,
    mask        = brain_mask,
    delta_ppm   = 3.5,
)

mtr_asym_map = mtr_out["mtr_asym_map"]   # (x, y, z) in fraction [0, 1]

apt_out = compute_apt_weighted(
    z_spectrum  = z_spec_corrected,
    offsets_ppm = OFFSETS_PPM,
    mask        = brain_mask,
    apt_ppm     = 3.5,
)
apt_map = apt_out["apt_map"]              # (x, y, z)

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
# Fitting is performed voxel-wise using bounded least-squares (scipy).
# Initial parameters and bounds:
#   Water: A ∈ [0.5, 1.0], Γ ∈ [0.5, 3.0], ω₀ fixed = 0
#   Amide: A ∈ [0.0, 0.2], Γ ∈ [0.3, 2.0], ω₀ ∈ [3.0, 4.0]
#   NOE:   A ∈ [0.0, 0.2], Γ ∈ [0.3, 2.5], ω₀ ∈ [-4.5, -3.0]

lorentz_out = fit_lorentzian(
    z_spectrum  = z_spec_corrected,
    offsets_ppm = OFFSETS_PPM,
    mask        = brain_mask,
    n_pools     = 3,
    pool_names  = ["water", "amide", "noe"],
    pool_centers_ppm = [0.0, 3.5, -3.5],
    max_iter    = 200,
    random_seed = 42,
)

# Fitted parameter maps: A, Gamma, omega0 per pool
print(f"\n  Fitted pool parameters (brain ROI means):")
for pool in ["water", "amide", "noe"]:
    A     = lorentz_out[f"{pool}_amplitude"][brain_mask].mean()
    gamma = lorentz_out[f"{pool}_linewidth"][brain_mask].mean()
    omega = lorentz_out[f"{pool}_center_ppm"][brain_mask].mean()
    print(f"    {pool.capitalize():5s}: A={A:.4f}  Γ={gamma:.3f} ppm  "
          f"ω₀={omega:+.3f} ppm")

fit_rmse = lorentz_out["fit_rmse"][brain_mask].mean()
print(f"\n  Fit RMSE (brain mean): {fit_rmse:.6f}  "
      f"({'excellent fit' if fit_rmse < 0.01 else 'acceptable' if fit_rmse < 0.03 else 'poor fit — check B0 correction'})")

# Corrected APT from Lorentzian decomposition (area under amide Lorentzian)
apt_lorentz_tumour = lorentz_out["amide_amplitude"][tumour_mask].mean() * 100
apt_lorentz_normal = lorentz_out["amide_amplitude"][normal_mask].mean() * 100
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

result = CESTResult(
    subject_id         = SUBJECT_ID,
    session_id         = SESSION_ID,
    offsets_ppm        = OFFSETS_PPM,
    z_spectrum_raw     = z_spec,
    z_spectrum_corrected = z_spec_corrected,
    b0_offset_ppm      = b0_map,
    mtr_asym_map       = mtr_asym_map,
    apt_map            = apt_map,
    lorentzian_fits    = lorentz_out,
    brain_mask         = brain_mask,
    tumour_mask        = tumour_mask,
    voxel_mm           = vox_mm,
    metadata           = {
        "n_offsets":      N_OFFSETS,
        "b1_sat_uT":      2.0,    # saturation B1 field (µT)
        "tsat_s":         2.0,    # saturation duration (s)
        "field_strength": 3.0,    # Tesla
        "scanner_model":  "Siemens Prisma",
    },
)

print(f"\n  CESTResult fields:")
print(f"    Subject:            {result.subject_id}")
print(f"    Session:            {result.session_id}")
print(f"    Z-spectrum shape:   {result.z_spectrum_corrected.shape}")
print(f"    B0 map range:       [{result.b0_offset_ppm[brain_mask].min():.4f}, "
      f"{result.b0_offset_ppm[brain_mask].max():.4f}] ppm")
print(f"    APT* map range:     [{result.apt_map[brain_mask].min()*100:.3f}, "
      f"{result.apt_map[brain_mask].max()*100:.3f}]%")
print(f"    Metadata keys:      {list(result.metadata.keys())}")

# Save result to compressed numpy archive for downstream analysis
save_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_cest_result.npz")
result.save(save_path)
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

# Lorentzian fit curve for the representative voxel
z_fit_vox = lorentz_out.get("z_fit_curve", {}).get(rep_vox, None)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Panel 1: raw vs B0-corrected Z-spectrum for representative voxel
axes[0].plot(OFFSETS_PPM, z_raw_vox,  "o--", color="steelblue",
             lw=1.2, ms=5, label="Raw Z-spectrum")
axes[0].plot(OFFSETS_PPM, z_corr_vox, "s-",  color="coral",
             lw=1.5, ms=5, label="B0-corrected")
if z_fit_vox is not None:
    ppm_fine = np.linspace(OFFSETS_PPM.min(), OFFSETS_PPM.max(), 200)
    axes[0].plot(ppm_fine, z_fit_vox, "k-", lw=1.0, label="Lorentzian fit")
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

qs.add_cest(
    cest_result = result,
    roi_masks   = {"brain":   brain_mask,
                   "tumour":  tumour_mask,
                   "normal":  normal_mask},
    subject_id  = SUBJECT_ID,
    session_id  = SESSION_ID,
    extra_cols  = {"b1_sat_uT": 2.0, "tsat_s": 2.0, "field_T": 3.0},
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

for subj in cohort:
    sub_id = subj["id"]
    for ses_id in subj["sessions"]:
        # ── In practice: load real CEST series and masks ──
        # cest_path = f"data/{sub_id}/{ses_id}_CEST.nii.gz"
        # s0_path   = f"data/{sub_id}/{ses_id}_CEST_S0.nii.gz"
        # ...
        #
        # Simulate:
        rng_s = np.random.default_rng(abs(hash((sub_id, ses_id))) % (2**32))
        sim_shape  = (20, 20, 20)
        sim_cest   = rng_s.uniform(0.3, 1.0, (*sim_shape, N_OFFSETS)).astype(np.float32)
        sim_s0     = rng_s.uniform(800, 1200, sim_shape).astype(np.float32)
        sim_brain  = np.ones(sim_shape, dtype=bool)
        sim_tumour = rng_s.random(sim_shape) > 0.85

        zsp_s = compute_zspectrum(sim_cest, sim_s0, OFFSETS_PPM, sim_brain)
        mtr_s = compute_mtr_asym(zsp_s["z_spectrum"], OFFSETS_PPM, sim_brain)
        apt_tumour_s = mtr_s["mtr_asym_map"][sim_tumour].mean() * 100
        b0_s  = zsp_s["z_spectrum"][:, :, :, N_OFFSETS//2][sim_brain].mean()

        cohort_qs.add_row({
            "subject_id": sub_id,
            "session_id": ses_id,
            "apt_tumour_pct": float(apt_tumour_s),
            "z_at_0ppm": float(b0_s),
            "n_tumour_vox": int(sim_tumour.sum()),
        })

        print(f"  {sub_id}  {ses_id}: "
              f"APT*(tumour)={apt_tumour_s:+.3f}%  "
              f"Z(0 ppm)={b0_s:.4f}")

cohort_csv = cohort_qs.write(os.path.join(OUTDIR, "cohort_cest_summary.csv"))
print(f"\n  Cohort QuantSummary: {len(cohort_qs)} rows → {cohort_csv}")

print(f"\nAll outputs in: {OUTDIR}")
