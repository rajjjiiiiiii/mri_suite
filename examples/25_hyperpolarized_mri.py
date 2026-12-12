"""
Example 25 — Hyperpolarized ¹³C MRI Pipeline (hyperpolarized_mri.py)
=====================================================================
End-to-end workflow for hyperpolarized ¹³C pyruvate-to-lactate exchange
MRI: simulation, noise modelling, voxel-wise kinetic fitting, relaxation
correction, and clinical metabolic reporting.

Pipeline stages
---------------
  1.  Simulate HP ¹³C pyruvate-to-lactate exchange
        Bloch-McConnell model, solved per TR; ground truth kPL = 0.05 s⁻¹
  2.  Add Rician noise to simulate realistic SNR (~20 dB)
  3.  Fit kPL voxel-wise on a synthetic 3-D grid (8×8×4 voxels,
        spatially varying kPL to mimic tumour heterogeneity)
  4.  Compute apparent exchange rate (AER) as AUC-based cross-check
  5.  T1 relaxation correction of pyruvate and lactate signals
  6.  HPResult dataclass assembly
  7.  kPL vs AER scatter plot + correlation
  8.  Clinical report: tumour ROI mean kPL vs normal tissue

Physics background
------------------
  Dissolution dynamic nuclear polarisation (d-DNP) can enhance the ¹³C
  NMR signal by > 10 000× for a brief window (~1 min) before T1 relaxation
  restores equilibrium.  Injecting [1-¹³C]pyruvate allows real-time imaging
  of its conversion to lactate, alanine, and bicarbonate by tissue enzymes
  (primarily lactate dehydrogenase, LDH).

  Bloch-McConnell two-site exchange equations:
    dP/dt = −(R1P + kPL) · P(t)    pyruvate pool
    dL/dt = −R1L · L(t) + kPL · P(t)   lactate pool

  where:
    P(t)   = pyruvate signal at time t
    L(t)   = lactate signal at time t
    kPL    = pyruvate-to-lactate exchange rate constant (s⁻¹)
    R1P    = 1/T1_pyruvate  (s⁻¹)
    R1L    = 1/T1_lactate   (s⁻¹)
    T1_pyruvate ≈ 30 s at 3 T (dissolution DNP; shorter in vivo ~25–35 s)
    T1_lactate  ≈ 25 s at 3 T

  Analytical solution for P(t) starting from initial magnetisation P0:
    P(t)   = P0 · exp(−(R1P + kPL) · t)
    L(t)   = kPL · P0 · [exp(−R1L·t) − exp(−(R1P+kPL)·t)]
                       / [(R1P + kPL) − R1L]
  simulate_hp_exchange and the fit_kPL lactate model both step this exact
  solution from one TR to the next (Zierhut 2010), so fitting simulated
  data recovers kPL without model-mismatch bias.

  Apparent exchange rate (AER), as computed by
  compute_apparent_exchange_rate (trapezoidal AUCs, one voxel at a time):
    AER = AUC(lactate) / (AUC(pyruvate) · TR)     [s⁻¹]
  AER is model-independent and robust to SNR; it correlates with kPL
  but does not disentangle relaxation from exchange.

  T1 relaxation correction (Zierhut 2010):
    Normalises the observed signal by exp(+R1 · t) to recover the true
    exchange-driven signal in the absence of T1 decay.  Requires reliable
    T1 estimates for each metabolite (typically from a separate measurement).

  Clinical significance:
    kPL 0.02–0.05 s⁻¹  normal prostate, liver
    kPL 0.05–0.15 s⁻¹  aggressive tumour (elevated LDH, Warburg effect)
    kPL > 0.10 s⁻¹     strongly suggests high-grade malignancy (Gleason ≥ 7,
                        IDH-wild-type glioma, TNBC)
    kPL response to treatment (↓ kPL after days) is an early pharmacodynamic
    biomarker before anatomical response is detectable (Day 2017, eLife).

Analysis notes
--------------
  - Always correct for RF flip angle effects when using a multi-timepoint
    acquisition with varying flip angles (variable flip angle scheme).
  - The Rician noise model is appropriate for magnitude HP images; use
    complex fitting when phase maps are available.
  - B1+ inhomogeneity affects both pyruvate and lactate excitation;
    calibrate flip angles with a pre-injection water scan.
  - Avoid injecting at heart rate ≪ 60 bpm; cardiac output affects pyruvate
    delivery and the bolus arrival time.
  - Spatial resolution is limited (~5–15 mm isotropic); kPL maps should
    not be interpreted at sub-voxel scale.
"""

from __future__ import annotations

import logging
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

from mri_suite.mapping.hyperpolarized.hyperpolarized_mri import (
    simulate_hp_exchange,
    fit_kPL,
    compute_apparent_exchange_rate,
    correct_t1_relaxation,
    HPResult,
)
from mri_suite.clinical.study_summary import QuantSummary

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths and acquisition parameters
# ─────────────────────────────────────────────────────────────────────────────

# In vivo 4-D ¹³C NIfTI series (x, y, z, n_timepoints)
PYR_4D = "data/sub01_pyr_13C.nii.gz"   # [1-¹³C]pyruvate signal
LAC_4D = "data/sub01_lac_13C.nii.gz"   # [1-¹³C]lactate signal

# Binary ROI masks (same spatial grid)
TUMOUR_MASK = "data/sub01_tumour_mask.nii.gz"
NORMAL_MASK = "data/sub01_normal_mask.nii.gz"

OUTDIR = "./hyperpolarized/"

TR_S = 3.0   # repetition time / temporal frame spacing (seconds)

os.makedirs(OUTDIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Simulate HP ¹³C pyruvate-to-lactate exchange (ground truth kPL)
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. Simulate HP exchange — ground truth kPL = 0.05 s⁻¹")
print("=" * 60)

# Simulation parameters
T_TOTAL_S  = 60.0                           # total acquisition window
N_FRAMES   = int(T_TOTAL_S / TR_S)          # number of time frames
T_AXIS_S   = np.arange(N_FRAMES) * TR_S     # (N_FRAMES,) time axis

# Ground-truth physiological parameters
KPL_TRUE   = 0.05    # s⁻¹  (normal-to-moderate tumour)
T1_PYR     = 30.0    # s    (dissolution DNP pyruvate)
T1_LAC     = 25.0    # s
R1_PYR     = 1.0 / T1_PYR
R1_LAC     = 1.0 / T1_LAC
P0         = 1.0     # normalised initial pyruvate magnetisation

sim_result = simulate_hp_exchange(
    kPL          = KPL_TRUE,
    t1_pyr_s     = T1_PYR,
    t1_lac_s     = T1_LAC,
    n_timepoints = N_FRAMES,
    tr_s         = TR_S,
    m0_pyr       = P0,
)

pyr_clean = sim_result["pyruvate_signal"]   # (N_FRAMES,) noise-free signal
lac_clean = sim_result["lactate_signal"]    # (N_FRAMES,)

print(f"\n  Simulation parameters:")
print(f"    kPL = {KPL_TRUE:.3f} s⁻¹   T1_pyr = {T1_PYR:.0f} s   "
      f"T1_lac = {T1_LAC:.0f} s")
print(f"    N_frames = {N_FRAMES}   TR = {TR_S:.1f} s   "
      f"Total window = {T_TOTAL_S:.0f} s")
print(f"\n  Noise-free peak signals:")
print(f"    Pyruvate max: {pyr_clean.max():.4f}  at t={T_AXIS_S[pyr_clean.argmax()]:.0f} s")
print(f"    Lactate max:  {lac_clean.max():.4f}  at t={T_AXIS_S[lac_clean.argmax()]:.0f} s")
print(f"    AER (noise-free):  "
      f"{compute_apparent_exchange_rate(pyr_clean, lac_clean, TR_S):.4f} s⁻¹")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Add Rician noise to simulate realistic SNR
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. Rician noise — SNR ≈ 20 dB")
print("=" * 60)

# Rician noise model: magnitude = sqrt((S + n_r)² + n_i²)
# where n_r, n_i ~ N(0, σ²) are independent noise in real/imag channels.
# For SNR ≈ 20 (26 dB) on pyruvate at peak signal, σ = peak / 20.
#
# At low SNR (< 5) the Rician distribution deviates significantly from
# Gaussian; mean shift = σ · sqrt(π/2) must be subtracted for unbiased
# kPL fitting (Gudbjartsson & Patz 1995).

rng   = np.random.default_rng(42)
SIGMA = pyr_clean.max() / 20.0   # noise standard deviation

def add_rician(signal: np.ndarray, sigma: float, rng) -> np.ndarray:
    """Add Rician noise to a 1-D or N-D magnitude signal."""
    nr = rng.normal(0, sigma, signal.shape)
    ni = rng.normal(0, sigma, signal.shape)
    return np.sqrt((signal + nr) ** 2 + ni ** 2)

pyr_noisy = add_rician(pyr_clean, SIGMA, rng)
lac_noisy = add_rician(lac_clean, SIGMA, rng)

snr_pyr = pyr_clean.max() / SIGMA
snr_lac = lac_clean.max() / SIGMA

print(f"\n  Noise σ = {SIGMA:.5f}  (normalised units)")
print(f"  SNR pyruvate (peak): {snr_pyr:.1f}  ({20*np.log10(snr_pyr):.1f} dB)")
print(f"  SNR lactate (peak):  {snr_lac:.1f}  ({20*np.log10(snr_lac):.1f} dB)")
print(f"  (Clinical 3T HP ¹³C: typical SNR 10–50 at 5–8 mm resolution)")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Voxel-wise kPL fitting on a synthetic 3-D grid
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. Voxel-wise kPL fitting — 8×8×4 synthetic grid")
print("=" * 60)

# Build a 3-D grid with spatially varying kPL to mimic heterogeneous tumour.
# kPL values range from 0.02 s⁻¹ (normal) to 0.12 s⁻¹ (aggressive tumour).
GRID_SHAPE = (8, 8, 4)   # (x, y, z)
N_VOX      = int(np.prod(GRID_SHAPE))

# Linearly graded kPL across x-axis; other dimensions constant
kpl_true_grid = np.tile(
    np.linspace(0.02, 0.12, GRID_SHAPE[0])[:, None, None],
    (1, GRID_SHAPE[1], GRID_SHAPE[2]),
).astype(np.float32)     # (8, 8, 4)

# Simulate 4-D pyruvate and lactate series for each voxel
pyr_grid = np.zeros((*GRID_SHAPE, N_FRAMES), dtype=np.float32)
lac_grid = np.zeros((*GRID_SHAPE, N_FRAMES), dtype=np.float32)

for ix in range(GRID_SHAPE[0]):
    for iy in range(GRID_SHAPE[1]):
        for iz in range(GRID_SHAPE[2]):
            vox_sim = simulate_hp_exchange(
                kPL          = float(kpl_true_grid[ix, iy, iz]),
                t1_pyr_s     = T1_PYR,
                t1_lac_s     = T1_LAC,
                n_timepoints = N_FRAMES,
                tr_s         = TR_S,
                m0_pyr       = P0,
            )
            pyr_grid[ix, iy, iz, :] = add_rician(vox_sim["pyruvate_signal"], SIGMA, rng)
            lac_grid[ix, iy, iz, :] = add_rician(vox_sim["lactate_signal"],  SIGMA, rng)

print(f"\n  Grid shape: {GRID_SHAPE}  ({N_VOX} voxels)")
print(f"  True kPL range: [{kpl_true_grid.min():.3f}, {kpl_true_grid.max():.3f}] s⁻¹")
print(f"  Pyruvate grid:  shape={pyr_grid.shape}  "
      f"mean peak={pyr_grid.max(axis=-1).mean():.4f}")

# Fit kPL at each voxel — uses Bloch-McConnell least-squares fitting.
# 4-D input (x, y, z, t) returns maps; 1-D input returns scalars.
kpl_fit_result = fit_kPL(
    pyruvate_signal = pyr_grid,
    lactate_signal  = lac_grid,
    tr_s            = TR_S,
    t1_pyr_s        = T1_PYR,
    t1_lac_s        = T1_LAC,
    mask            = None,    # fit all voxels
)

kpl_fitted = kpl_fit_result["kPL_map"]       # (8, 8, 4)
kpl_std    = kpl_fit_result["kPL_std_map"]   # (8, 8, 4) fit standard error
r2_fit     = kpl_fit_result["r2_map"]        # (8, 8, 4) lactate-fit R²

# Fitting accuracy
kpl_error = kpl_fitted - kpl_true_grid
print(f"\n  Fitting results (all voxels):")
print(f"    Mean |error|:  {np.abs(kpl_error).mean():.4f} s⁻¹")
print(f"    RMSE:          {np.sqrt((kpl_error**2).mean()):.4f} s⁻¹")
print(f"    Bias:          {kpl_error.mean():.4f} s⁻¹")
print(f"    Fitted range:  [{kpl_fitted.min():.3f}, {kpl_fitted.max():.3f}] s⁻¹")
print(f"    Mean fit std:  {kpl_std.mean():.4f} s⁻¹   mean R²: {r2_fit.mean():.3f}")

r_fit, _ = pearsonr(kpl_true_grid.ravel(), kpl_fitted.ravel())
print(f"    Pearson r:     {r_fit:.4f}  [> 0.95 = excellent recovery]")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Apparent exchange rate (AER) as AUC-based cross-check
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. Apparent exchange rate (AER) — AUC cross-check")
print("=" * 60)

# AER = AUC(lactate) / (AUC(pyruvate) · TR) over the entire time window.
# Unlike model-based kPL, AER makes no assumptions about T1 or injection.
# It is a monotonic surrogate for kPL, not an unbiased estimate of it:
# its scale depends on TR and on the length of the acquisition window.
#
# compute_apparent_exchange_rate works on one 1-D time course and returns a
# float, so a map is built by looping over voxels.

def aer_map_from_4d(pyr_4d, lac_4d, tr_s, mask=None):
    """Voxel-wise AER map (x, y, z) from 4-D pyruvate/lactate series."""
    out = np.zeros(pyr_4d.shape[:3], dtype=np.float32)
    for idx in np.ndindex(out.shape):
        if mask is None or mask[idx]:
            out[idx] = compute_apparent_exchange_rate(pyr_4d[idx], lac_4d[idx], tr_s)
    return out

aer_map = aer_map_from_4d(pyr_grid, lac_grid, TR_S)   # (8, 8, 4) s⁻¹

print(f"\n  AER map range:  [{aer_map.min():.4f}, {aer_map.max():.4f}]")
print(f"  AER vs kPL true:")

r_aer, _ = pearsonr(kpl_true_grid.ravel(), aer_map.ravel())
print(f"    Pearson r (AER vs kPL_true):   {r_aer:.4f}")

r_kpl_aer, _ = pearsonr(kpl_fitted.ravel(), aer_map.ravel())
print(f"    Pearson r (kPL_fit vs AER):    {r_kpl_aer:.4f}")
print(f"\n  AER and kPL are on different scales (AER conflates relaxation with")
print(f"  exchange and depends on TR / window length); compare by correlation.")
print(f"  Mean AER / mean kPL_fit = "
      f"{aer_map.mean() / kpl_fitted.mean():.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  T1 relaxation correction
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. T1 relaxation correction of pyruvate and lactate signals")
print("=" * 60)

# T1-corrected signal: S_corr(t) = S_obs(t) · exp(R1 · t)
# This recovers the exchange-driven signal by compensating for T1 decay.
# The corrected lactate signal is then proportional to kPL · P_corr(t),
# enabling ratio maps that are less sensitive to bolus timing variability.
#
# Zierhut ML et al. (2010) "Kinetic modeling of hyperpolarized ¹³C₁-
# pyruvate metabolism in normal rats and TRAMP mice." J Magn Reson.

# correct_t1_relaxation takes one 1-D signal and one T1, so it is applied
# along the time axis, separately for each metabolite with its own T1.
pyr_corr = np.apply_along_axis(correct_t1_relaxation, -1, pyr_grid,
                               T1_PYR, TR_S)   # (8,8,4,N)
lac_corr = np.apply_along_axis(correct_t1_relaxation, -1, lac_grid,
                               T1_LAC, TR_S)

# After correction the ratio lac_corr / pyr_corr grows with kPL.  Late
# frames are dominated by the noise floor (pyruvate has decayed, and the
# correction multiplies noise by exp(t/T1)), so use the summed ratio over
# the early, high-SNR part of the window rather than the final frame.
N_EARLY   = 8   # first 8 frames = 24 s at TR = 3 s
ratio_map = (lac_corr[..., :N_EARLY].sum(axis=-1)
             / np.clip(pyr_corr[..., :N_EARLY].sum(axis=-1), 1e-6, None))

print(f"\n  T1-corrected early-window ratio (Σlac/Σpyr, first {N_EARLY} frames):")
print(f"    Mean:  {ratio_map.mean():.4f}")
print(f"    Range: [{ratio_map.min():.4f}, {ratio_map.max():.4f}]")
r_ratio, _ = pearsonr(kpl_true_grid.ravel(), ratio_map.ravel())
print(f"    Pearson r (ratio vs kPL_true): {r_ratio:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  HPResult dataclass assembly
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. HPResult dataclass assembly")
print("=" * 60)

# Load real in vivo maps for the HPResult (paths at top of file)
import ants

pyr_4d_arr    = ants.image_read(PYR_4D).numpy()       # (x, y, z, T)
lac_4d_arr    = ants.image_read(LAC_4D).numpy()
tumour_mask   = ants.image_read(TUMOUR_MASK).numpy().astype(bool)
normal_mask   = ants.image_read(NORMAL_MASK).numpy().astype(bool)

# Fit kPL on in vivo data (only inside the ROIs; other voxels stay 0).
# Pass outdir=OUTDIR, geometry=PYR_4D to also write kPL/std/R² NIfTIs.
roi_union = tumour_mask | normal_mask
kpl_invivo_result = fit_kPL(
    pyruvate_signal = pyr_4d_arr,
    lactate_signal  = lac_4d_arr,
    tr_s            = TR_S,
    t1_pyr_s        = T1_PYR,
    t1_lac_s        = T1_LAC,
    mask            = roi_union,
)
kpl_invivo = kpl_invivo_result["kPL_map"]

aer_invivo = aer_map_from_4d(pyr_4d_arr, lac_4d_arr, TR_S, mask=roi_union)

# HPResult holds the fitted maps only (kPL, its std, optional AER and a
# method label); acquisition parameters are not stored on it.
hp_result = HPResult(
    kPL_map     = kpl_invivo,
    kPL_std_map = kpl_invivo_result["kPL_std_map"],
    aer_map     = aer_invivo,
)

print(f"\n  HPResult fields:")
print(f"    kPL_map shape:     {hp_result.kPL_map.shape}  dtype={hp_result.kPL_map.dtype}")
print(f"    kPL_std_map shape: {hp_result.kPL_std_map.shape}")
print(f"    aer_map shape:     {hp_result.aer_map.shape}")
print(f"    method:            {hp_result.method}")
print(f"    (input series: {pyr_4d_arr.shape};  TR = {TR_S:.1f} s   "
      f"T1_pyr = {T1_PYR:.0f} s   T1_lac = {T1_LAC:.0f} s)")

kpl_tum = kpl_invivo[tumour_mask]
kpl_nor = kpl_invivo[normal_mask]
print(f"\n  In-vivo kPL (tumour): mean={kpl_tum.mean():.4f}  "
      f"std={kpl_tum.std():.4f} s⁻¹")
print(f"  In-vivo kPL (normal): mean={kpl_nor.mean():.4f}  "
      f"std={kpl_nor.std():.4f} s⁻¹")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  kPL vs AER scatter plot + correlation
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. kPL vs AER scatter plot + correlation")
print("=" * 60)

# Use the synthetic grid for the scatter plot (known ground truth)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Left panel: synthetic grid — kPL_true vs kPL_fitted vs AER
ax = axes[0]
kpl_true_flat = kpl_true_grid.ravel()
kpl_fit_flat  = kpl_fitted.ravel()
aer_flat      = aer_map.ravel()

ax.scatter(kpl_true_flat, kpl_fit_flat, s=20, alpha=0.7, color="steelblue",
           label=f"kPL fitted  (r={r_fit:.3f})")
ax.scatter(kpl_true_flat, aer_flat,     s=20, alpha=0.7, color="tomato",
           label=f"AER         (r={r_aer:.3f})")
diag = np.linspace(kpl_true_flat.min(), kpl_true_flat.max(), 50)
ax.plot(diag, diag, "k--", lw=0.8, label="Identity")
ax.set_xlabel("kPL true (s⁻¹)")
ax.set_ylabel("Estimated value (s⁻¹)  [AER on its own scale]")
ax.set_title("Synthetic Grid: kPL fit vs AER")
ax.legend(fontsize=8)

# Right panel: single voxel time courses (noise-free vs noisy)
ax2 = axes[1]
ax2.plot(T_AXIS_S, pyr_clean, lw=1.5, color="royalblue", label="Pyruvate (clean)")
ax2.plot(T_AXIS_S, pyr_noisy, lw=0.8, color="royalblue", ls="--", alpha=0.6,
         label="Pyruvate (noisy)")
ax2.plot(T_AXIS_S, lac_clean, lw=1.5, color="firebrick", label="Lactate (clean)")
ax2.plot(T_AXIS_S, lac_noisy, lw=0.8, color="firebrick", ls="--", alpha=0.6,
         label="Lactate (noisy)")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Signal (normalised)")
ax2.set_title(f"HP Signal Time Course  (kPL = {KPL_TRUE} s⁻¹, SNR ≈ {snr_pyr:.0f})")
ax2.legend(fontsize=8)

fig.suptitle("Hyperpolarized ¹³C Pyruvate-to-Lactate Exchange", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "sub01_hp_kPL_scatter.png"), dpi=150)
plt.close(fig)
print(f"\n  Scatter plot figure saved.")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  Clinical report: tumour ROI mean kPL vs normal tissue
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. Clinical report — kPL tumour vs normal tissue")
print("=" * 60)

kpl_tum_mean = float(kpl_tum.mean())
kpl_nor_mean = float(kpl_nor.mean())
kpl_ratio    = kpl_tum_mean / kpl_nor_mean if kpl_nor_mean > 0 else float("nan")

aer_tum = aer_invivo[tumour_mask]
aer_nor = aer_invivo[normal_mask]

print(f"""
  ┌───────────────────────────────────────────────────────┐
  │  Hyperpolarized ¹³C Clinical Summary — sub01          │
  ├───────────────────────────────────────────────────────┤
  │  Acquisition                                           │
  │    TR = {TR_S:.1f} s   T1_pyr = {T1_PYR:.0f} s   T1_lac = {T1_LAC:.0f} s         │
  ├───────────────────────────────────────────────────────┤
  │  kPL (Bloch-McConnell fit)                             │
  │    Tumour ROI:   {kpl_tum_mean:.4f} ± {kpl_tum.std():.4f} s⁻¹           │
  │    Normal ROI:   {kpl_nor_mean:.4f} ± {kpl_nor.std():.4f} s⁻¹           │
  │    Tumour/Normal ratio:  {kpl_ratio:.2f}×                        │
  ├───────────────────────────────────────────────────────┤
  │  AER (model-free AUC ratio)                            │
  │    Tumour ROI:   {aer_tum.mean():.4f} ± {aer_tum.std():.4f}              │
  │    Normal ROI:   {aer_nor.mean():.4f} ± {aer_nor.std():.4f}              │
  └───────────────────────────────────────────────────────┘
""")

# Interpretation thresholds (Day et al. 2017; Aggarwal et al. 2020)
if kpl_tum_mean > 0.10:
    print("  INTERPRETATION: kPL > 0.10 s⁻¹ — markedly elevated LDH activity.")
    print("  Consistent with aggressive Warburg phenotype (IDH-wild-type glioma,")
    print("  high-grade prostate cancer, TNBC).")
elif kpl_tum_mean > 0.05:
    print("  INTERPRETATION: kPL 0.05–0.10 s⁻¹ — moderately elevated exchange.")
    print("  Borderline malignant metabolic activity; correlate with DWI/DCE.")
else:
    print("  INTERPRETATION: kPL < 0.05 s⁻¹ — exchange within normal range.")
    print("  May indicate low-grade tumour, treatment response, or normal tissue.")

if kpl_ratio > 2.0:
    print(f"\n  Tumour/Normal kPL ratio = {kpl_ratio:.2f}× — strong metabolic contrast.")
elif kpl_ratio > 1.5:
    print(f"\n  Tumour/Normal kPL ratio = {kpl_ratio:.2f}× — moderate contrast.")
else:
    print(f"\n  Tumour/Normal kPL ratio = {kpl_ratio:.2f}× — low contrast; "
          f"consider re-imaging after treatment.")

# QuantSummary export — add_hp_mri() takes the HPResult directly and writes
# kPL / kPL_std / aer columns (1/s) plus the hp_method extra column; one row
# per ROI.  (A fit_kPL() dict works too and adds the kPL_r2 column.)
qs = QuantSummary()
for roi_label, roi_mask in {"tumour": tumour_mask, "normal": normal_mask}.items():
    qs.add_hp_mri(
        hp_result,
        roi_mask   = roi_mask,
        subject_id = "sub01",
        session_id = "BL",
        roi_label  = roi_label,
        extra_cols = {"kpl_tum_nor_ratio": kpl_ratio},
    )

qs_csv = qs.write(os.path.join(OUTDIR, "sub01_hp_mri_summary.csv"))
print(f"\n  QuantSummary CSV: {qs_csv}")
print(f"\nAll outputs in: {OUTDIR}")
