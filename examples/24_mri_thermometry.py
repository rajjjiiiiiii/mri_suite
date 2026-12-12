"""
Example 24 — MRI Thermometry Pipeline (mri_thermometry.py)
===========================================================
End-to-end MR thermometry workflow from raw phase series through thermal
dose mapping, drift correction, and clinical reporting.

Pipeline stages
---------------
  1.  Load phase series (4-D) and baseline phase reference
  2.  PRF-shift temperature mapping (α = -0.01 ppm/°C, 3 T, TE = 10 ms)
  3.  Referenceless drift correction using muscle background mask (per frame)
  4.  T1-based thermometry as an independent cross-check
  5.  CEM43 thermal dose accumulation (Sapareto-Dewey 1984);
        lethal mask defined at ≥ 240 CEM43 minutes
  6.  ThermometryResult dataclass assembly (PRF and T1 results)
  7.  Temporal ΔT profile in heated region vs surrounding tissue
  8.  Clinical report: peak temperature, hot volume, CEM43 summary

Physics background
------------------
  Proton resonance frequency (PRF) shift thermometry exploits the linear
  dependence of the water proton chemical shift on temperature.  The
  resonance frequency shifts by α = -0.01 ppm/°C due to disruption of
  hydrogen bonds, causing a proportional change in the accumulated MR phase.

  Temperature change from phase difference:
    ΔT = Δφ / (α · γ · B0 · TE · 2π)

  where:
    Δφ   = φ(t) − φ_ref     (phase difference, radians)
    α    = −0.01 × 10⁻⁶ /°C  (PRF thermal coefficient)
    γ    = 42.577 × 10⁶ Hz/T (proton gyromagnetic ratio)
    B0   = 3.0 T             (main field strength)
    TE   = 0.010 s           (echo time)
    2π   = unit conversion from cycles to radians

  Thermal dose — CEM43 (cumulative equivalent minutes at 43 °C):
    CEM43 = Σ R^(43 − T(t)) · Δt / 60

  where R = 0.25 for T < 43 °C and R = 0.5 for T ≥ 43 °C (Sapareto-Dewey),
  so 1 min at 44 °C ≡ 2 min at 43 °C, and 4 min at 42 °C ≡ 1 min.
  The lethal threshold for most soft tissues is ≥ 240 CEM43 min
  (equivalent to maintaining 43 °C for 240 minutes).

  T1-based thermometry exploits the approximately linear relationship
  between T1 relaxation time and temperature in tissue:
    dT1/dT ≈ 1.4 ms/°C in muscle and liver at 37 °C.
  It provides a drift-independent cross-check but is confounded by
  tissue structure changes during heating.

  Referenceless drift correction (as implemented in mri_suite) subtracts,
  at each time point, the mean ΔT of unheated background tissue (muscle),
  which removes spatially uniform B0 drift.  Full referenceless methods fit
  a low-order polynomial to the background phase to also remove spatially
  varying drift; that is not provided by the library.

Analysis notes
--------------
  - PRF thermometry is highly sensitive to B0 drift; always apply
    referenceless correction when monitoring > 1 minute of heating.
  - Fat suppression or fat-saturation is mandatory; fat has a large
    positive PRF coefficient and will corrupt temperature maps.
  - TE selection: longer TE increases PRF sensitivity but reduces SNR.
    Optimal TE ≈ T2* of tissue (~20 ms at 3 T for muscle).
  - T1-based thermometry is less sensitive than PRF but useful for
    tissues with high fat content (e.g., breast, liver).
  - CEM43 ≥ 240 min is the conventional lethal dose for tumour ablation;
    CEM43 > 10 min can cause necrosis in healthy tissue.
  - A temporal frame rate of 3 s (DT_S = 3.0) is achievable with
    EPI-based phase mapping and is adequate for HIFU monitoring.
"""

from __future__ import annotations

import logging
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless — no display required
import matplotlib.pyplot as plt

from mri_suite.mapping.thermometry.mri_thermometry import (
    compute_prf_temperature,
    compute_t1_temperature,
    apply_referenceless_correction,
    compute_thermal_dose,
    ThermometryResult,
)
from mri_suite.clinical.study_summary import QuantSummary

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths — replace with real files
# ─────────────────────────────────────────────────────────────────────────────

# 4-D phase series: (x, y, z, n_timepoints) — units: radians
PHASE_4D  = "data/sub01_phase_series.nii.gz"

# Baseline phase reference: same spatial dimensions as one volume of PHASE_4D
PHASE_REF = "data/sub01_phase_baseline.nii.gz"

# T1 relaxation time series (ms) and reference; same spatial grid as phase
T1_4D     = "data/sub01_T1_series.nii.gz"
T1_REF    = "data/sub01_T1_baseline.nii.gz"

# Binary masks (same grid as phase volumes)
HEAT_MASK = "data/sub01_heated_region.nii.gz"   # tumour / focus target
BG_MASK   = "data/sub01_muscle_background.nii.gz"  # unheated muscle for drift

OUTDIR    = "./thermometry/"

# Acquisition parameters
TE_S  = 0.010    # echo time, 10 ms
B0_T  = 3.0      # field strength, Tesla
DT_S  = 3.0      # temporal frame spacing, seconds

os.makedirs(OUTDIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load phase series and baseline reference
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. Load phase series and baseline reference")
print("=" * 60)

import ants

phase_4d  = ants.image_read(PHASE_4D).numpy()    # (x, y, z, T)
phase_ref = ants.image_read(PHASE_REF).numpy()   # (x, y, z)
t1_4d     = ants.image_read(T1_4D).numpy()       # (x, y, z, T)  — ms
t1_ref    = ants.image_read(T1_REF).numpy()      # (x, y, z)     — ms
heat_mask = ants.image_read(HEAT_MASK).numpy().astype(bool)
bg_mask   = ants.image_read(BG_MASK).numpy().astype(bool)

n_timepoints = phase_4d.shape[3]
vol_shape    = phase_4d.shape[:3]

print(f"\n  Phase series shape:     {phase_4d.shape}   (x,y,z,T)")
print(f"  Phase reference shape:  {phase_ref.shape}")
print(f"  T1 series shape:        {t1_4d.shape}")
print(f"  Heated region voxels:   {heat_mask.sum()}")
print(f"  Background mask voxels: {bg_mask.sum()}")
print(f"  Temporal frames:        {n_timepoints}  "
      f"({n_timepoints * DT_S:.0f} s total heating)")

# Sanity check — phase should be in (-π, +π)
phase_range = (phase_4d.min(), phase_4d.max())
print(f"\n  Phase range: [{phase_range[0]:.3f}, {phase_range[1]:.3f}] rad  "
      f"({'OK — within (−π, π)' if abs(phase_range[0]) < np.pi and abs(phase_range[1]) < np.pi else 'WARNING — may need unwrapping'})")

# T1 sanity check for muscle (~1000–1200 ms at 3 T)
t1_bg_ref = t1_ref[bg_mask]
print(f"  T1 baseline (background): "
      f"mean={t1_bg_ref.mean():.0f} ms  "
      f"std={t1_bg_ref.std():.0f} ms  "
      f"[muscle ≈ 1040 ms at 3 T]")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  PRF-shift temperature mapping
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. PRF-shift temperature mapping (α = −0.01 ppm/°C, 3 T, TE = 10 ms)")
print("=" * 60)

# PRF thermometry formula (implemented inside compute_prf_temperature):
#   ΔT(t) = Δφ(t) / (α · γ · B0 · TE · 2π)
#
# α = −0.01 × 10⁻⁶ /°C   (negative: frequency decreases with temperature)
# γ = 42.577 × 10⁶ Hz/T   (proton gyromagnetic ratio)
# B0 = 3.0 T
# TE = 0.010 s
# Denominator = (−0.01e-6) × (42.577e6) × 3.0 × 0.010 × 2π
#             ≈ −0.08023 rad/°C
# Therefore: ΔT ≈ Δφ / (−0.0802)  — negative α means a negative Δφ → heating
#
# Δφ is wrapped to (−π, π] before conversion, so at TE = 10 ms a single map
# can represent at most ±π / 0.0802 ≈ ±39 °C without temporal unwrapping.

prf_result = compute_prf_temperature(
    phase_4d,
    phase_ref,
    te_s            = TE_S,
    b0_T            = B0_T,
    alpha_ppm_per_C = -0.01,          # standard water PRF coefficient
)

# prf_result["delta_temperature"]: (x, y, z, T) temperature change maps in °C
delta_T_prf = prf_result["delta_temperature"]

# Summary over heated region at the final timepoint
final_dT   = delta_T_prf[..., -1]
heat_temps = final_dT[heat_mask]

print(f"\n  PRF ΔT at final frame (heated region, N={heat_mask.sum()} vox):")
print(f"    Max ΔT:    {heat_temps.max():.2f} °C")
print(f"    Mean ΔT:   {heat_temps.mean():.2f} °C")
print(f"    Std ΔT:    {heat_temps.std():.2f} °C")
print(f"    Vox > 10°C: {(heat_temps > 10).sum()}  "
      f"({100 * (heat_temps > 10).sum() / heat_mask.sum():.1f}% of heated region)")

# Track background — should be ~0 °C before drift correction
bg_temps_final = final_dT[bg_mask]
print(f"\n  PRF ΔT at final frame (background, N={bg_mask.sum()} vox):")
print(f"    Mean ΔT:   {bg_temps_final.mean():.2f} °C  "
      f"[ideally 0 — any offset reflects B0 drift]")
print(f"    Std ΔT:    {bg_temps_final.std():.2f} °C")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Referenceless drift correction
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. Referenceless drift correction (muscle background mask)")
print("=" * 60)

# apply_referenceless_correction works on ONE 3-D ΔT map: it takes the mean
# ΔT inside the background mask (assumed to stay at 0 °C) and subtracts that
# scalar from the whole map.  Applied frame by frame it removes spatially
# uniform B0 drift without requiring an external reference.  (Spatially
# varying drift would need a polynomial background fit, which the library
# does not provide.)
#
# The background mask must cover unheated tissue with no fat signal.
# Muscle is ideal; periventricular grey matter or water phantom are also used.

corrected_frames = []
drift_per_frame  = np.zeros(n_timepoints)          # (T,) °C removed per frame
for t in range(n_timepoints):
    corr_t = apply_referenceless_correction(delta_T_prf[..., t], bg_mask)
    corrected_frames.append(corr_t["corrected_temperature"])
    drift_per_frame[t] = corr_t["drift_correction_C"]

# Corrected temperature maps
delta_T_corr = np.stack(corrected_frames, axis=-1)  # (x, y, z, T)

heat_corr    = delta_T_corr[..., -1][heat_mask]
bg_corr      = delta_T_corr[..., -1][bg_mask]

print(f"\n  After referenceless correction (final frame):")
print(f"  Heated region:")
print(f"    Max ΔT:   {heat_corr.max():.2f} °C")
print(f"    Mean ΔT:  {heat_corr.mean():.2f} °C")
print(f"  Background (should be ≈ 0 after correction):")
print(f"    Mean ΔT:  {bg_corr.mean():.3f} °C  "
      f"[residual drift < 0.5°C is acceptable]")
print(f"    Std ΔT:   {bg_corr.std():.3f} °C")
print(f"\n  Drift removed at final frame: {drift_per_frame[-1]:.2f} °C  "
      f"(range over frames {drift_per_frame.min():.2f} – "
      f"{drift_per_frame.max():.2f} °C)")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  T1-based thermometry (cross-check)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. T1-based thermometry (dT1/dT = 1.4 ms/°C cross-check)")
print("=" * 60)

# T1 increases approximately linearly with temperature in aqueous tissue.
# The coefficient dT1/dT ≈ 1.4 ms/°C in muscle and liver.
#
# Temperature change:  ΔT_T1 = ΔT1 / (dT1/dT)
#                            = (T1(t) − T1_ref) / 1.4
#
# Limitations: T1-thermometry resolves ~2–3 °C per frame at typical SNR,
# less sensitive than PRF (~0.5 °C).  Tissue structural changes (coagulation,
# protein denaturation) invalidate the linear T1–temperature relationship.

t1_result = compute_t1_temperature(
    t1_4d,
    t1_ref,
    dt1_dt_ms_per_C = 1.4,  # ms per °C (muscle/liver at 3 T)
)

delta_T_t1 = t1_result["delta_temperature"]   # (x, y, z, T)

heat_t1_final = delta_T_t1[..., -1][heat_mask]
print(f"\n  T1-based ΔT at final frame (heated region):")
print(f"    Max ΔT:   {heat_t1_final.max():.2f} °C")
print(f"    Mean ΔT:  {heat_t1_final.mean():.2f} °C")

# Agreement between PRF and T1 thermometry
prf_vs_t1_diff = heat_corr - heat_t1_final
print(f"\n  PRF vs T1 comparison (heated region at final frame):")
print(f"    Mean |PRF − T1|:   {np.abs(prf_vs_t1_diff).mean():.2f} °C")
print(f"    Max  |PRF − T1|:   {np.abs(prf_vs_t1_diff).max():.2f} °C")
print(f"    (Difference > 3°C may indicate tissue coagulation or fat signal)")

# Pearson correlation between PRF and T1 over heated voxels at all timepoints
prf_heat_flat = delta_T_corr[heat_mask, :].ravel()
t1_heat_flat  = delta_T_t1[heat_mask, :].ravel()
corr_prf_t1   = np.corrcoef(prf_heat_flat, t1_heat_flat)[0, 1]
print(f"    Pearson r (all frames): {corr_prf_t1:.3f}  [> 0.9 = good agreement]")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  CEM43 thermal dose (Sapareto-Dewey 1984)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. CEM43 thermal dose — lethal mask at ≥ 240 CEM43 min")
print("=" * 60)

# CEM43 = Σ R^(43 − T(t)) · Δt_min
# where T(t) = 37 + ΔT(t) is the absolute temperature (compute_thermal_dose
#       takes ABSOLUTE temperature, so the baseline is added below),
#       Δt_min = DT_S / 60 is the frame duration in minutes,
#       R = 0.25 for T < 43 °C
#       R = 0.5  for T ≥ 43 °C (above the 43 °C breakpoint)
#
# Tissue baselines at 37 °C:  R^(43−37) = 0.25^6 ≈ 0.00024 per minute
# At 45 °C (ΔT = 8 °C):        R^(43−45) = 0.5^(−2) = 4 CEM43/min
#
# The dose doubles for every 1 °C above 43 °C (and quarters for every 1 °C
# below), so CEM43 is far more sensitive to small ΔT above the breakpoint.
#
# Sapareto SA, Dewey WC (1984). "Thermal dose determination in cancer therapy."
# Int J Radiat Oncol Biol Phys 10(6):787-800.

BASELINE_C = 37.0                    # physiological baseline temperature °C
abs_T_corr = BASELINE_C + delta_T_corr   # drift-corrected absolute T (°C)

dose_result = compute_thermal_dose(abs_T_corr, dt_s=DT_S)

cem43      = dose_result["cem43"]          # (x, y, z) cumulative dose (min)
lethal_mask = dose_result["lethal_mask"]  # bool array: cem43 ≥ 240 min

heat_cem43   = cem43[heat_mask]
lethal_heat  = lethal_mask[heat_mask]

print(f"\n  CEM43 thermal dose (heated region, N={heat_mask.sum()} vox):")
print(f"    Max CEM43:         {heat_cem43.max():.1f} min")
print(f"    Mean CEM43:        {heat_cem43.mean():.1f} min")
print(f"    Median CEM43:      {np.median(heat_cem43):.1f} min")
print(f"    Vox ≥ 240 CEM43:   {lethal_heat.sum()}  "
      f"({100 * lethal_heat.sum() / heat_mask.sum():.1f}% of heated region)")
print(f"\n  Global lethal volume (cem43 ≥ 240 min):")
print(f"    Total voxels:      {lethal_mask.sum()}")
print(f"    (Compare with heat_mask size: {heat_mask.sum()} vox)")

if lethal_mask.sum() < 0.5 * heat_mask.sum():
    print(f"\n  NOTE: Less than 50% of target covered by lethal dose — "
          f"consider extending treatment or adjusting focal position.")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  ThermometryResult dataclass assembly
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. ThermometryResult dataclass assembly")
print("=" * 60)

# ThermometryResult is a small container: one ΔT map series, the method
# ("prf" or "t1"), B0 (PRF only) and an optional CEM43 map.  Build one per
# method; acquisition settings and masks stay in the script.

result = ThermometryResult(
    delta_temperature = delta_T_corr,       # drift-corrected PRF ΔT (°C)
    method            = "prf",
    b0_T              = B0_T,
    cem43             = cem43,              # cumulative thermal dose (min)
)
result_t1 = ThermometryResult(
    delta_temperature = delta_T_t1,         # T1-based ΔT (°C)
    method            = "t1",
)

print(f"\n  ThermometryResult fields:")
print(f"    PRF delta_temperature : {result.delta_temperature.shape}  "
      f"dtype={result.delta_temperature.dtype}")
print(f"    PRF cem43             : {result.cem43.shape}  "
      f"max={result.cem43.max():.1f} min")
print(f"    PRF b0_T              : {result.b0_T} T")
print(f"    T1  delta_temperature : {result_t1.delta_temperature.shape}  "
      f"(method={result_t1.method!r}, cem43={result_t1.cem43})")
print(f"    TE = {TE_S*1000:.0f} ms   Frame Δt = {DT_S:.0f} s   "
      f"N_frames = {n_timepoints}   lethal voxels = {lethal_mask.sum()}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Temporal ΔT profile: heated target vs surrounding tissue
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. Temporal ΔT profile — heated region vs background")
print("=" * 60)

# Mean ΔT at each timepoint over the heated mask and background mask
times_s         = np.arange(n_timepoints) * DT_S
mean_dT_heat    = delta_T_corr[heat_mask, :].mean(axis=0)    # (T,)
peak_dT_heat    = delta_T_corr[heat_mask, :].max(axis=0)     # (T,)
mean_dT_bg      = delta_T_corr[bg_mask, :].mean(axis=0)      # (T,)

print(f"\n  Time series summary (N={n_timepoints} frames at Δt={DT_S:.0f} s):")
print(f"    Heated region mean ΔT:  min={mean_dT_heat.min():.2f}  "
      f"max={mean_dT_heat.max():.2f}  final={mean_dT_heat[-1]:.2f} °C")
print(f"    Heated region peak ΔT:  min={peak_dT_heat.min():.2f}  "
      f"max={peak_dT_heat.max():.2f}  final={peak_dT_heat[-1]:.2f} °C")
print(f"    Background mean ΔT:     min={mean_dT_bg.min():.3f}  "
      f"max={mean_dT_bg.max():.3f}  [residual drift after correction]")

fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)

axes[0].plot(times_s, mean_dT_heat, lw=1.5, color="tomato",
             label="Mean ΔT — heated region")
axes[0].plot(times_s, peak_dT_heat, lw=0.9, color="darkred", ls="--",
             label="Peak ΔT — heated region")
axes[0].plot(times_s, mean_dT_bg, lw=0.9, color="steelblue",
             label="Mean ΔT — background (corrected)")
axes[0].axhline(0, color="k", lw=0.5, ls=":")
axes[0].axhline(6, color="orange", lw=0.7, ls="--",
                label="ΔT = 6°C (T_abs = 43°C threshold)")
axes[0].set_ylabel("ΔT (°C)")
axes[0].legend(fontsize=8)
axes[0].set_title("PRF Temperature Change Over Time (drift-corrected)")

# Cumulative CEM43 accumulation in heated region.  compute_thermal_dose
# returns only the final dose, so evaluate it on growing time windows; the
# heated voxels are passed as an (N, 1, 1, T) array to keep this cheap.
heat_abs_T   = abs_T_corr[heat_mask][:, None, None, :]
mean_cem43_t = np.array([
    compute_thermal_dose(heat_abs_T[..., :t + 1], dt_s=DT_S)["cem43"].mean()
    for t in range(n_timepoints)
])
axes[1].plot(times_s, mean_cem43_t, lw=1.5, color="purple",
             label="Mean CEM43 — heated region")
axes[1].axhline(240, color="red", lw=0.7, ls="--",
                label="Lethal threshold (240 CEM43 min)")
axes[1].set_ylabel("CEM43 (min)")
axes[1].set_yscale("symlog", linthresh=1.0)
axes[1].legend(fontsize=8)

axes[1].set_xlabel("Time (s)")
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "sub01_thermometry_temporal_profile.png"), dpi=150)
plt.close(fig)
print(f"\n  Temporal profile figure saved.")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  Clinical report
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. Clinical report — peak temperature, hot volume, CEM43 summary")
print("=" * 60)

# Absolute temperature at peak heating (baseline = 37°C)
peak_abs_T   = 37.0 + heat_corr.max()

# Volume of voxels with ΔT > 15°C (aggressive heating zone)
vol_gt15     = int((delta_T_corr[..., -1][heat_mask] > 15).sum())

# Percentage target coverage at lethal dose
coverage_pct = 100.0 * lethal_heat.sum() / heat_mask.sum()

print(f"""
  ┌───────────────────────────────────────────────────────┐
  │  MR Thermometry Clinical Summary — sub01              │
  ├───────────────────────────────────────────────────────┤
  │  Acquisition                                           │
  │    B0 = {B0_T:.1f} T    TE = {TE_S*1000:.0f} ms    Frame Δt = {DT_S:.0f} s          │
  │    Duration: {n_timepoints * DT_S:.0f} s  ({n_timepoints} frames)                      │
  ├───────────────────────────────────────────────────────┤
  │  Temperature (PRF, drift-corrected)                    │
  │    Peak ΔT:              {heat_corr.max():>6.1f} °C                    │
  │    Peak absolute T:      {peak_abs_T:>6.1f} °C                    │
  │    Volume with ΔT>15°C:  {vol_gt15:>6d} vox                   │
  ├───────────────────────────────────────────────────────┤
  │  T1-based cross-check                                  │
  │    Peak ΔT (T1 method):  {heat_t1_final.max():>6.1f} °C                    │
  │    PRF vs T1 agreement:  r = {corr_prf_t1:.3f}                   │
  ├───────────────────────────────────────────────────────┤
  │  Thermal Dose (CEM43)                                  │
  │    Max CEM43:            {heat_cem43.max():>8.1f} min                 │
  │    Target coverage ≥240: {coverage_pct:>6.1f} %                     │
  │    Lethal voxels total:  {lethal_mask.sum():>6d} vox                   │
  └───────────────────────────────────────────────────────┘
""")

# Interpretation
if peak_abs_T >= 56:
    print("  INTERPRETATION: Peak temperature ≥ 56°C — immediate coagulative")
    print("  necrosis expected; T1-thermometry may be invalid post-coagulation.")
elif peak_abs_T >= 43:
    print("  INTERPRETATION: Peak temperature ≥ 43°C — thermal damage threshold")
    print("  exceeded.  CEM43 determines extent of tissue effect.")
else:
    print("  INTERPRETATION: Peak temperature < 43°C — sub-therapeutic heating.")
    print("  Lethal dose threshold not reached.")

# Write QuantSummary row
qs = QuantSummary()
# add_thermometry takes the ThermometryResult directly: the 4-D ΔT series is
# summarised at frame=-1 (final frame, the default) alongside the CEM43 map,
# and method / b0_T are added as extra columns automatically.
qs.add_thermometry(
    result     = result,
    frame      = -1,
    roi_mask   = heat_mask,
    subject_id = "sub01",
    session_id = "treatment",
    extra_cols = {
        "peak_abs_T_c":      float(peak_abs_T),
        "vol_gt15c_vox":     int(vol_gt15),
        "cem43_max_min":     float(heat_cem43.max()),
        "lethal_coverage_pct": float(coverage_pct),
        "prf_t1_pearson_r":  float(corr_prf_t1),
    },
)

qs_csv = qs.write(os.path.join(OUTDIR, "sub01_thermometry_summary.csv"))
print(f"\n  QuantSummary CSV: {qs_csv}")
print(f"\nAll outputs in: {OUTDIR}")
