"""
Example 27 — Uncertainty Quantification (uncertainty.py)
=========================================================
Bootstrap and Monte Carlo confidence intervals for MRI parameter maps,
Gaussian error propagation for derived quantities, and voxelwise CI maps.

Pipeline stages
---------------
  1.  Load T1 map and multi-TI inversion-recovery series
  2.  Single-voxel bootstrap CI for T1 (1 000 resamples, 95 % CI)
  3.  Monte Carlo CI for T1 (1 000 iterations, noise_std from tSNR)
  4.  Compare bootstrap vs. Monte Carlo CI widths
  5.  Voxelwise bootstrap CI on full T1 map (200 bootstraps, parallelised)
  6.  Gaussian error propagation: ECV uncertainty from T1_pre, T1_post, Hct stds
  7.  UncertaintyResult dataclass assembly (voxelwise CI maps)
  8.  CI width map figure; histogram of CI widths in grey-matter ROI

Physics background
------------------
  Inversion Recovery (IR) T1 mapping:
    S(TI) = M0 · |1 − 2·exp(−TI / T1)|
  where TI is the inversion time (ms) and M0 is the equilibrium magnetisation.
  Non-linear least-squares fitting of this model to the measured signal across
  TIs yields T1 per voxel.  Uncertainty in T1 arises from thermal noise,
  physiological motion, and B1 field inhomogeneity.

  All CI functions in mri_suite.analysis.uncertainty are model-agnostic: you
  supply a ``fit_fn(x, y) -> float`` that fits one voxel and returns the
  parameter of interest (here: T1 from a 2-parameter IR fit).

  Bootstrap CI (non-parametric):
    Resamples the (TI, signal) pairs with replacement N_boot times, refits the
    model to each resample, and returns the α/2 and 1−α/2 quantiles of the
    T1 distribution.  No assumption about the noise distribution is required.

  Monte Carlo CI (Gaussian noise):
    Adds independent N(0, σ_noise²) perturbations to the measured signal at
    each TI, refits N_mc times.  Requires a noise estimate, typically
    σ_noise = S̄ / tSNR where S̄ is the mean signal level.

  Gaussian error propagation for ECV:
    ECV (extracellular volume) = (1 − Hct) · (1/T1_post − 1/T1_pre)
                                            / (1/T1_post_blood − 1/T1_pre_blood)
    Propagating uncertainties σ_T1_pre, σ_T1_post and σ_Hct through the
    partial derivatives (evaluated by symmetric finite differences):
      σ_ECV² ≈ (∂ECV/∂T1_pre)²·σ_T1_pre² + (∂ECV/∂T1_post)²·σ_T1_post²
                + (∂ECV/∂Hct)²·σ_Hct²
    where  ∂ECV/∂T1_pre ≈ (1−Hct) / (T1_pre²·Δ(1/T1_blood))  and similarly
           ∂ECV/∂T1_post ≈ −(1−Hct) / (T1_post²·Δ(1/T1_blood)).

  Clinical context:
    Normal myocardial ECV ≈ 25–28 %.  ECV > 30 % indicates diffuse fibrosis
    (e.g., in hypertrophic cardiomyopathy or dilated cardiomyopathy).
    Uncertainty in ECV of ±2–3 % at a single voxel means measurements should
    be averaged over a sizeable ROI for clinical decision-making.

Analysis notes
--------------
  - Bootstrap CI is preferred when the noise distribution is unknown or
    non-Gaussian (e.g., Rician-distributed magnitude MRI); use Monte Carlo CI
    when the noise level is well-characterised from repeated measurements.
  - N_boot = 1 000 resamples gives stable 95 % CI estimates for smooth
    parameter distributions; fewer than 500 resamples underestimate tail
    probabilities.  Use parallelism (n_jobs=-1, requires joblib) for the
    voxelwise bootstrap.
  - Gaussian error propagation is valid only in the linear (small-noise)
    regime; for non-linear models (e.g., Tofts DCE) use Monte Carlo instead,
    especially at low SNR where the approximation breaks down.
  - CI width maps are diagnostically useful: regions with narrow CI (high SNR)
    can be interpreted with confidence; broad-CI regions should be excluded
    from group analyses or averaged over larger ROIs.
  - When reporting ECV uncertainty, include both the measurement uncertainty
    (from T1 fitting) and the biological uncertainty (Hct variability); the
    combined uncertainty is typically ±3–5 % absolute ECV.
  - For longitudinal studies, the minimum detectable change (MDC) at 95 %
    confidence = 1.96 · √2 · σ_measurement; compare this to the expected
    biological effect size before powering the study.

Data requirements
-----------------
  - IR_4D      = "data/sub01_IR_series.nii.gz"    # (x, y, z, n_TI) raw signal
  - TI_MS      = [100, 300, 600, 1000, 2000, 3000] # inversion times in ms
  - T1_MAP     = "data/sub01_T1_map.nii.gz"        # fitted T1 in ms
  - BRAIN_MASK = "data/sub01_brain_mask.nii.gz"    # binary brain mask
  - OUTDIR     = "./uncertainty/"

Expected outputs
----------------
  uncertainty/
    sub01_T1_ci_width_map.nii.gz   — voxelwise bootstrap CI width (ms)
    sub01_T1_ci_lower_map.nii.gz   — lower bound of 95 % CI (ms)
    sub01_T1_ci_upper_map.nii.gz   — upper bound of 95 % CI (ms)
    sub01_ecv_sigma_map.nii.gz     — propagated ECV uncertainty (%)
    sub01_ci_width_figure.png      — axial slice montage of CI widths
    sub01_ci_histogram_GM.png      — histogram of CI widths in GM ROI
"""

from __future__ import annotations

import logging
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

from mri_suite.analysis.uncertainty import (
    bootstrap_parameter_ci,
    monte_carlo_parameter_ci,
    voxelwise_bootstrap_ci,
    propagate_uncertainty,
    UncertaintyResult,
)

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths — replace with real files
# ─────────────────────────────────────────────────────────────────────────────

IR_4D      = "data/sub01_IR_series.nii.gz"     # (x, y, z, n_TI) signal volumes
TI_MS      = [100, 300, 600, 1000, 2000, 3000] # inversion times (ms)
T1_MAP     = "data/sub01_T1_map.nii.gz"        # voxelwise T1 in ms
BRAIN_MASK = "data/sub01_brain_mask.nii.gz"    # binary brain mask
GM_MASK    = "data/sub01_GM_mask.nii.gz"       # grey-matter mask for histogram
SUBJECT_ID = "sub01"
OUTDIR     = "./uncertainty/"

os.makedirs(OUTDIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load T1 map and IR series
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. Load T1 map and inversion-recovery series")
print("=" * 60)

import ants

# Load 4-D IR series: shape (x, y, z, n_TI)
ir_img  = ants.image_read(IR_4D)
ir_data = ir_img.numpy()                             # float32 array
n_ti    = ir_data.shape[3]

# Load pre-computed T1 map (ms) and brain mask
t1_map  = ants.image_read(T1_MAP).numpy()            # (x, y, z)
mask    = ants.image_read(BRAIN_MASK).numpy().astype(bool)

ti_arr  = np.array(TI_MS, dtype=np.float64)         # (n_TI,) inversion times

print(f"\n  IR series shape:   {ir_data.shape}   dtype: {ir_data.dtype}")
print(f"  T1 map shape:      {t1_map.shape}    dtype: {t1_map.dtype}")
print(f"  Brain mask voxels: {mask.sum()}")
print(f"  TI values (ms):    {TI_MS}")

# Select a representative single voxel in GM (used in steps 2–4)
# Choose the brain-masked voxel with T1 closest to 1 200 ms (normal GM)
t1_flat   = t1_map[mask]
ref_t1    = 1200.0    # ms  — typical cortical GM T1 at 3 T
idx_voxel = np.argmin(np.abs(t1_flat - ref_t1))
vox_coords = np.argwhere(mask)[idx_voxel]     # (i, j, k)
vox_signal = ir_data[vox_coords[0], vox_coords[1], vox_coords[2], :]  # (n_TI,)

print(f"\n  Reference voxel coordinates: {tuple(int(c) for c in vox_coords)}")
print(f"  T1 at reference voxel:       {t1_map[tuple(vox_coords)]:.1f} ms")
print(f"  Signal at each TI (a.u.):    {np.round(vox_signal, 1)}")


# The uncertainty functions take a per-voxel estimator fit_fn(x, y) -> float.
# Here: 2-parameter magnitude IR model  S(TI) = M0 · |1 − 2·exp(−TI / T1)|,
# returning T1 (ms).  Bootstrap resamples can contain only a few distinct
# TIs, so fall back to the signal-null estimate (T1 ≈ TI_null / ln 2) when
# the non-linear fit cannot be performed.
def _ir_signal(ti, m0, t1):
    return np.abs(m0 * (1.0 - 2.0 * np.exp(-ti / t1)))

def fit_t1_ir(ti: np.ndarray, sig: np.ndarray) -> float:
    t1_guess = float(ti[np.argmin(sig)]) / np.log(2.0)
    t1_guess = float(np.clip(t1_guess, 50.0, 5000.0))
    if np.unique(ti).size < 3:
        return t1_guess
    try:
        popt, _ = curve_fit(_ir_signal, ti, sig,
                            p0=[float(np.max(sig)), t1_guess],
                            bounds=([0.0, 1.0], [np.inf, 10000.0]),
                            maxfev=2000)
        return float(popt[1])
    except (RuntimeError, ValueError):
        return t1_guess


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Single-voxel bootstrap CI for T1 (N=1 000 resamples, 95 % CI)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. Single-voxel bootstrap CI for T1")
print("=" * 60)

# bootstrap_parameter_ci resamples (TI, signal) pairs with replacement.
# Because n_TI is small (6 points), the bootstrap distribution can be
# wide; it captures real fitting uncertainty without distributional assumptions.
#
# 95 % CI: percentiles 2.5 and 97.5 of the N_boot resample T1 estimates.

bootstrap_ci = bootstrap_parameter_ci(
    fit_t1_ir,                  # fit_fn(x, y) -> T1 (ms)
    vox_signal,                 # signal  (n_TI,)
    ti_arr,                     # x_values (n_TI,)
    n_bootstrap = 1000,
    ci_level    = 0.95,
    seed        = 42,
)

boot_lower = bootstrap_ci["ci_lower"]
boot_upper = bootstrap_ci["ci_upper"]
boot_width = boot_upper - boot_lower
boot_mean  = bootstrap_ci["estimate"]     # fit on the original data

print(f"\n  Bootstrap T1 CI (N=1 000 resamples, 95 %):")
print(f"    Point estimate:  {boot_mean:.1f} ms")
print(f"    95 % CI lower:   {boot_lower:.1f} ms")
print(f"    95 % CI upper:   {boot_upper:.1f} ms")
print(f"    CI width:        {boot_width:.1f} ms")
print(f"    Relative CI:     {100 * boot_width / boot_mean:.1f} %")
print(f"\n  (CI width > 10 % of T1 suggests fitting is noise-limited at this")
print(f"   voxel; consider using a region-of-interest average for clinical use)")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Monte Carlo CI for T1 (N=1 000 iterations, Gaussian noise from tSNR)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. Monte Carlo CI for T1 (Gaussian noise model)")
print("=" * 60)

# Estimate noise std from tSNR.  For the reference voxel:
#   tSNR ≈ mean_signal / std_signal  over the TI dimension is not the usual
#   tSNR (which is over time), but we use it as a local noise proxy here.
# In practice, thermal noise_std is estimated from background regions.
#
# Monte Carlo assumes that measured signal s_i ~ N(s_true_i, sigma²) at each TI.
# N_mc realisations are generated; each is fitted; the CI is the 2.5–97.5 %ile.

signal_mean = vox_signal.mean()
signal_std  = vox_signal.std()
tsnr_vox    = signal_mean / max(signal_std, 1e-6)
noise_std   = signal_mean / max(tsnr_vox, 10.0)   # conservative lower bound

print(f"\n  Estimated noise std at reference voxel: {noise_std:.2f} a.u.")
print(f"  (tSNR proxy: {tsnr_vox:.1f}  — true tSNR from repeated acquisitions)")

mc_ci = monte_carlo_parameter_ci(
    fit_t1_ir,
    vox_signal,
    ti_arr,
    noise_std = noise_std,
    n_mc      = 1000,
    ci_level  = 0.95,
    seed      = 42,
)

mc_lower = mc_ci["ci_lower"]
mc_upper = mc_ci["ci_upper"]
mc_width = mc_upper - mc_lower
mc_mean  = mc_ci["estimate"]

print(f"\n  Monte Carlo T1 CI (N=1 000 iterations, 95 %):")
print(f"    Point estimate:  {mc_mean:.1f} ms")
print(f"    95 % CI lower:   {mc_lower:.1f} ms")
print(f"    95 % CI upper:   {mc_upper:.1f} ms")
print(f"    CI width:        {mc_width:.1f} ms")
print(f"    Relative CI:     {100 * mc_width / mc_mean:.1f} %")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Compare bootstrap vs. Monte Carlo CI widths
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. Compare bootstrap vs. Monte Carlo CI widths")
print("=" * 60)

# Bootstrap is distribution-free; MC assumes Gaussian noise.
# When noise truly is Gaussian, the two methods should give similar CI widths.
# Discrepancies indicate either non-Gaussian noise (favours bootstrap) or
# insufficient bootstrap resamples with only n_TI=6 data points (bootstrap
# may be wider due to limited combinatorial diversity).

ratio   = boot_width / max(mc_width, 1e-6)
overlap = max(0.0, min(boot_upper, mc_upper) - max(boot_lower, mc_lower))
union   = max(boot_upper, mc_upper) - min(boot_lower, mc_lower)
jaccard = overlap / max(union, 1e-6)

print(f"\n  Bootstrap CI width:  {boot_width:.1f} ms")
print(f"  Monte Carlo CI width:{mc_width:.1f} ms")
print(f"  Width ratio (boot/MC): {ratio:.2f}  "
      f"[>1 = bootstrap wider; <1 = MC wider]")
print(f"  CI overlap (Jaccard):  {jaccard:.3f}  "
      f"[1 = identical; < 0.5 = substantial disagreement]")
print(f"\n  Interpretation:")
print(f"    Ratio ≈ 1 and Jaccard > 0.7 → both methods agree; noise is Gaussian")
print(f"    Ratio >> 1 → bootstrap wider; likely due to small n_TI (6 points)")
print(f"    Ratio << 1 → MC wider; noise_std may be overestimated")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Voxelwise bootstrap CI on full T1 map (200 bootstraps, parallelised)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. Voxelwise bootstrap CI map (N=200, parallelised)")
print("=" * 60)

# For the full volume, 200 bootstraps per voxel balances accuracy vs. runtime.
# n_jobs=-1 uses all available CPU cores (joblib under the hood; falls back
# to serial execution if joblib is missing).
# The function returns a dict of four maps: ci_lower_map, ci_upper_map,
# ci_width_map and estimate_map (zero outside the mask).
#
# Runtime note: this is n_vox × 200 non-linear fits.  Per-voxel bootstrap
# distributions are not kept, so memory stays at a few (x, y, z) maps, but a
# whole brain (~10⁵–10⁶ voxels) takes hours — restrict the mask or reduce
# n_bootstrap for exploratory runs.

print(f"\n  Running voxelwise bootstrap (N=200, n_jobs=-1) ...")
print(f"  Brain voxels to fit: {mask.sum()}")

voxel_ci = voxelwise_bootstrap_ci(
    fit_t1_ir,
    ir_data,                         # image_series (x, y, z, n_TI)
    ti_arr,
    mask,
    n_bootstrap = 200,
    ci_level    = 0.95,
    seed        = 42,
    n_jobs      = -1,
)

ci_lower_map = voxel_ci["ci_lower_map"]    # (x, y, z), ms
ci_upper_map = voxel_ci["ci_upper_map"]    # (x, y, z), ms
ci_width_map = voxel_ci["ci_width_map"]    # upper − lower
t1_boot_map  = voxel_ci["estimate_map"]    # fit on the original data

print(f"\n  CI width map stats (brain voxels):")
widths = ci_width_map[mask]
print(f"    Mean CI width:   {widths.mean():.1f} ms")
print(f"    Median CI width: {np.median(widths):.1f} ms")
print(f"    90th percentile: {np.percentile(widths, 90):.1f} ms")
print(f"    Max CI width:    {widths.max():.1f} ms")
print(f"    Voxels > 200 ms: {(widths > 200).sum()}"
      f"  (high-uncertainty voxels, e.g., near skull or CSF boundary)")

# Save maps as NIfTI using the IR image header as reference
ref_img = ants.image_read(T1_MAP)

for arr, tag in [
    (ci_width_map.astype(np.float32), "ci_width"),
    (ci_lower_map.astype(np.float32), "ci_lower"),
    (ci_upper_map.astype(np.float32), "ci_upper"),
]:
    out_img = ants.from_numpy(
        arr,
        origin    = ref_img.origin[:3],
        spacing   = ref_img.spacing[:3],
        direction = ref_img.direction[:3, :3],
    )
    out_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_T1_{tag}_map.nii.gz")
    ants.image_write(out_img, out_path)
    print(f"\n  Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Gaussian error propagation: ECV uncertainty
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. Gaussian error propagation — ECV uncertainty")
print("=" * 60)

# ECV (extracellular volume fraction) from pre/post-contrast T1:
#   ECV = (1 − Hct) · ΔR1_myo / ΔR1_blood
# where  ΔR1 = 1/T1_post − 1/T1_pre  (1/ms).
#
# Partial derivatives (simplified, ignoring blood denominator uncertainty):
#   ∂ECV/∂T1_pre  = +(1−Hct) / (T1_pre²  · ΔR1_blood)    [positive]
#   ∂ECV/∂T1_post = −(1−Hct) / (T1_post² · ΔR1_blood)    [negative]
#   ∂ECV/∂Hct    = −ΔR1_myo / ΔR1_blood                  [negative]
#
# propagate_uncertainty evaluates these partial derivatives numerically using
# symmetric finite differences (step = n_sigma · σ) and combines them via the
# law of error propagation.  It works on named parameter MAPS: param_maps and
# param_stds are dicts of arrays, and formula_fn receives them as keyword
# arguments.  A single ROI value is just a 1-element map.

# Nominal values (ms and dimensionless)
T1_PRE_MEAN   = 1050.0   # ms   pre-contrast myocardial T1 (MOLLI, 3 T)
T1_POST_MEAN  = 500.0    # ms   post-contrast myocardial T1
T1_PRE_BLOOD  = 1850.0   # ms   pre-contrast blood T1
T1_POST_BLOOD = 420.0    # ms   post-contrast blood T1
HCT_MEAN      = 0.42     # dimensionless  (haematocrit)

# Uncertainty estimates (1 σ)
SIGMA_T1_PRE   = 30.0   # ms   from bootstrap map (voxel-level)
SIGMA_T1_POST  = 25.0   # ms
SIGMA_HCT      = 0.02   # dimensionless (clinical measurement error)

def ecv_function(t1_pre, t1_post, hct):
    """ECV = (1-Hct) * (1/T1_post - 1/T1_pre) / (1/T1_post_blood - 1/T1_pre_blood)"""
    delta_r1_myo   = 1.0 / t1_post - 1.0 / t1_pre
    delta_r1_blood = 1.0 / T1_POST_BLOOD - 1.0 / T1_PRE_BLOOD
    return (1.0 - hct) * delta_r1_myo / delta_r1_blood

params_nominal = {"t1_pre":  np.array([T1_PRE_MEAN]),
                  "t1_post": np.array([T1_POST_MEAN]),
                  "hct":     np.array([HCT_MEAN])}
sigmas_input   = {"t1_pre":  np.array([SIGMA_T1_PRE]),
                  "t1_post": np.array([SIGMA_T1_POST]),
                  "hct":     np.array([SIGMA_HCT])}
scalar_mask    = np.array([True])

ecv_result = propagate_uncertainty(
    param_maps = params_nominal,
    param_stds = sigmas_input,
    formula_fn = ecv_function,
    mask       = scalar_mask,
    n_sigma    = 1.0,         # finite-difference step = 1 σ
)

ecv_nominal = float(ecv_result["output"][0])
ecv_sigma   = float(ecv_result["output_std"][0])

# Per-input variance contributions are not returned by propagate_uncertainty;
# obtain each by propagating one input's σ at a time (others set to 0).
variance_contributions = []
for pname in params_nominal:
    one_sigma = {k: (v if k == pname else np.zeros_like(v))
                 for k, v in sigmas_input.items()}
    one_out = propagate_uncertainty(params_nominal, one_sigma, ecv_function,
                                    scalar_mask)
    variance_contributions.append(float(one_out["output_std"][0]) ** 2)

print(f"\n  ECV nominal value:   {100 * ecv_nominal:.2f} %")
print(f"  ECV uncertainty (σ): {100 * ecv_sigma:.2f} %")
print(f"  ECV 95 % CI:         [{100*(ecv_nominal - 1.96*ecv_sigma):.2f},"
      f"  {100*(ecv_nominal + 1.96*ecv_sigma):.2f}] %")

print(f"\n  Partial derivative contributions (% of total σ²):")
for pname, contrib in zip(["T1_pre", "T1_post", "Hct"],
                           variance_contributions):
    pct = 100 * contrib / max(ecv_sigma**2, 1e-30)
    print(f"    {pname:<12}: {pct:.1f} %")

print(f"\n  Clinical interpretation:")
print(f"    Normal myocardial ECV: ~25–28 %.  ECV > 30 % → diffuse fibrosis.")
print(f"    With σ_ECV = {100*ecv_sigma:.1f} %, a single-voxel measurement has")
print(f"    95 % CI width of {2*1.96*100*ecv_sigma:.1f} % — ROI averaging is essential.")

# Voxelwise ECV propagation (illustrative using CI width map as σ_T1_pre)
# In practice, separate pre/post T1 maps and their CI maps are required.
# The formula is evaluated over the whole grid, so fill outside-mask voxels
# with the nominal value to avoid 1/0; outputs are zeroed outside the mask.
ones = np.ones(t1_map.shape, dtype=np.float64)
ecv_map_result = propagate_uncertainty(
    param_maps = {"t1_pre":  np.where(mask, t1_map, T1_PRE_MEAN).astype(np.float64),
                  "t1_post": T1_POST_MEAN * ones,
                  "hct":     HCT_MEAN * ones},
    param_stds = {"t1_pre":  ci_width_map / (2 * 1.96),  # CI width → ~1 σ estimate
                  "t1_post": SIGMA_T1_POST * ones,
                  "hct":     SIGMA_HCT * ones},
    formula_fn = ecv_function,
    mask       = mask,
)
ecv_sigma_map = ecv_map_result["output_std"]      # (x, y, z), fraction

ecv_sigma_pct_map = (ecv_sigma_map * 100).astype(np.float32)
ecv_out_img = ants.from_numpy(
    ecv_sigma_pct_map,
    origin    = ref_img.origin[:3],
    spacing   = ref_img.spacing[:3],
    direction = ref_img.direction[:3, :3],
)
ecv_out_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_ecv_sigma_map.nii.gz")
ants.image_write(ecv_out_img, ecv_out_path)
print(f"\n  ECV σ map saved: {ecv_out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  UncertaintyResult dataclass assembly
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. UncertaintyResult dataclass assembly")
print("=" * 60)

# UncertaintyResult is a plain dataclass bundling the voxelwise estimate and
# CI-bound maps with the method, CI level and iteration count.  It has no
# helper methods — derived quantities (width, relative CI) are computed
# from its fields.

result = UncertaintyResult(
    estimate_map = t1_boot_map,
    ci_lower_map = ci_lower_map,
    ci_upper_map = ci_upper_map,
    method       = "bootstrap",
    ci_level     = 0.95,
    n_iterations = 200,
)

res_width = (result.ci_upper_map - result.ci_lower_map)[mask]
res_est   = result.estimate_map[mask]
rel_ci    = res_width / np.where(res_est > 0, res_est, np.nan)

print(f"\n  UncertaintyResult (T1, ms):")
print(f"    Map shape:            {result.estimate_map.shape}")
print(f"    Median estimate:      {np.median(res_est):.1f} ms")
print(f"    CI level:             {result.ci_level*100:.0f} %")
print(f"    Median CI width:      {np.median(res_width):.1f} ms")
print(f"    Median relative CI:   {np.nanmedian(rel_ci) * 100:.1f} %")
print(f"    Method:               {result.method}  (N={result.n_iterations})")

# Single-voxel results from steps 2–4 are plain dicts; keep them alongside.
ref_vox = tuple(int(c) for c in vox_coords)
print(f"\n  Reference voxel {ref_vox}:")
print(f"    map estimate: {result.estimate_map[ref_vox]:.1f} ms  "
      f"CI [{result.ci_lower_map[ref_vox]:.1f}, {result.ci_upper_map[ref_vox]:.1f}]")
print(f"    single-voxel bootstrap (N=1000): {boot_mean:.1f} ms  "
      f"CI [{boot_lower:.1f}, {boot_upper:.1f}]")
print(f"    Monte Carlo (N=1000):            {mc_mean:.1f} ms  "
      f"CI [{mc_lower:.1f}, {mc_upper:.1f}]")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  CI width map figure and GM histogram
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. CI width map figure and GM histogram")
print("=" * 60)

gm_mask = ants.image_read(GM_MASK).numpy().astype(bool)
gm_widths = ci_width_map[gm_mask]

# ── Axial slice montage of CI width map ──────────────────────────────────────
mid_z   = ci_width_map.shape[2] // 2
n_slices = min(6, ci_width_map.shape[2])
z_indices = np.linspace(mid_z - n_slices, mid_z + n_slices,
                        n_slices, dtype=int)
z_indices = np.clip(z_indices, 0, ci_width_map.shape[2] - 1)

fig_map, axes_map = plt.subplots(1, n_slices, figsize=(3 * n_slices, 3),
                                 squeeze=False)
axes_map = axes_map[0]
for ax, z_idx in zip(axes_map, z_indices):
    slice_data = ci_width_map[:, :, z_idx]
    im = ax.imshow(slice_data.T, cmap="hot", vmin=0, vmax=np.percentile(widths, 95),
                   origin="lower", aspect="equal")
    ax.set_title(f"z={z_idx}", fontsize=9)
    ax.axis("off")
plt.colorbar(im, ax=axes_map[-1], label="CI width (ms)", fraction=0.046)
fig_map.suptitle(f"{SUBJECT_ID} — T1 Bootstrap 95% CI Width Map", fontsize=11)
fig_map.tight_layout()
fig_map_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_ci_width_figure.png")
fig_map.savefig(fig_map_path, dpi=150)
plt.close(fig_map)
print(f"\n  CI width figure saved: {fig_map_path}")

# ── Histogram of CI widths in GM ROI ─────────────────────────────────────────
fig_hist, ax_hist = plt.subplots(figsize=(7, 4))
ax_hist.hist(gm_widths, bins=50, color="steelblue", edgecolor="none", alpha=0.8)
ax_hist.axvline(np.median(gm_widths), color="red",    ls="--", lw=1.2,
                label=f"Median = {np.median(gm_widths):.0f} ms")
ax_hist.axvline(np.mean(gm_widths),   color="orange", ls="--", lw=1.2,
                label=f"Mean   = {np.mean(gm_widths):.0f} ms")
ax_hist.set_xlabel("Bootstrap 95 % CI width (ms)", fontsize=11)
ax_hist.set_ylabel("Number of voxels",              fontsize=11)
ax_hist.set_title(f"{SUBJECT_ID} — T1 CI widths in grey-matter ROI\n"
                  f"(N={gm_mask.sum()} voxels, 200 bootstrap resamples)",
                  fontsize=10)
ax_hist.legend(fontsize=9)
fig_hist.tight_layout()
fig_hist_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_ci_histogram_GM.png")
fig_hist.savefig(fig_hist_path, dpi=150)
plt.close(fig_hist)
print(f"  GM CI histogram saved: {fig_hist_path}")

print(f"\n  GM CI width summary:")
print(f"    N (GM voxels):   {gm_mask.sum()}")
print(f"    Mean:            {gm_widths.mean():.1f} ms")
print(f"    Median:          {np.median(gm_widths):.1f} ms")
print(f"    Std:             {gm_widths.std():.1f} ms")
print(f"    5th percentile:  {np.percentile(gm_widths, 5):.1f} ms")
print(f"    95th percentile: {np.percentile(gm_widths, 95):.1f} ms")
print(f"\n  Voxels with relative CI > 10 %: "
      f"{(gm_widths / t1_map[gm_mask] > 0.10).sum()}")

print(f"\nAll outputs written to: {OUTDIR}")
