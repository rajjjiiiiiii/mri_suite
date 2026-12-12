"""
Example 01 — T1 and T2 Relaxometry (t1_t2_mapping.py)
======================================================
Demonstrates all nine relaxometry models:

  T1: IR-4param, IR-2param, Saturation Recovery, VFA, Look-Locker / MOLLI
  T2: Single-exp SE, T2* GRE, T2-prep, Multi-echo NNLS
  Spin-lock: T1rho, T2rho

Data requirements
-----------------
  IR acquisition   — 4-D NIfTI (x, y, z, N_TI) + JSON sidecar
  VFA acquisition  — 4-D NIfTI (x, y, z, N_angles) + JSON sidecar
  SE acquisition   — 4-D NIfTI (x, y, z, N_TE) + JSON sidecar
  GRE acquisition  — 4-D NIfTI (x, y, z, N_TE) + JSON sidecar

Expected output structure
-------------------------
  ./maps/
    sub01_ir4-t1.nii      T1 map (ms) — from 4-param IR
    sub01_ir4-t1std.nii   T1 uncertainty (ms)
    sub01_ir4-t1msk.nii   Quality mask (1 = unreliable voxel)
    sub01_vfa-t1.nii      T1 map (ms) — from VFA
    sub01_t2se-t2.nii     T2 map (ms)
    sub01_t2me-t2.nii     Mean T2 from multi-echo NNLS (ms)
    sub01_t2me-mwf.nii    Myelin water fraction [0, 1]
    sub01_t2me-iewf.nii   Intra/extracellular water fraction [0, 1]
    sub01_t1rho-t1.nii    T1rho map (ms)
    ...

Pipeline stages
---------------
  1.  Load multi-TI inversion-recovery series + JSON sidecar (TI list in ms).
  2.  Fit T1 — 4-param IR (default), 2-param IR, saturation recovery, VFA,
       or Look-Locker / MOLLI; check_fit() flags unreliable voxels.
  3.  Load multi-TE SE / GRE series; fit T2 single-exp, T2*-GRE, T2-prep.
  4.  Dense multi-echo SE (≥ 32 echoes) → NNLS T2 spectrum → MWF / IEWF maps.
  5.  Load spin-lock series → T1rho and T2rho maps.
  6.  Write NIfTI maps to OUTDIR; export PNG quality summaries.

Physics background
------------------
  Longitudinal relaxation (T1) — recovery of Mz after a 180° inversion pulse:
    Mz(TI) = M0 · [1 − (1 + cos α) · exp(−TI / T1)]
  with the signal null crossing at TI_null = T1 · ln 2.

  Variable flip angle (VFA) exploits the Ernst-equation linearisation:
    S / sin α  =  (S / tan α) · exp(−TR / T1) + M0 · (1 − exp(−TR / T1))
  Requires B1 correction; uncorrected flip-angle deviations cause 10–30 %
  T1 bias (Deoni 2003, MRM 49:515).

  Transverse relaxation:
    SE  →  S(TE) = S0 · exp(−TE / T2)     refocuses static B0 inhomogeneity
    GRE →  S(TE) = S0 · exp(−TE / T2*)    includes B0 dephasing (T2* < T2)
  Multi-echo NNLS (Whittall 1997) decomposes the T2 decay spectrum into
  myelin water (< 40 ms), intra/extracellular water (40–200 ms), and free
  water (> 200 ms) pools, yielding the myelin water fraction (MWF).

  T1rho — rotating-frame relaxation under a continuous spin-lock pulse:
    S(TSL) = S0 · exp(−TSL / T1ρ)
  Sensitive to slow (kHz-range) macromolecular exchange; elevated in
  neurodegeneration and cartilage degeneration (Regatte 2006, J Magn Reson
  Imaging 24:1234).

Analysis notes
--------------
  - Prefer the 4-parameter IR model whenever imperfect inversion is suspected
    (|M_inv| ≠ 2 M0); the 2-parameter model is faster but assumes ideal inversion.
  - Always apply B1 correction before VFA T1 fitting; pass the actual/nominal
    flip-angle ratio map (B1ratio NIfTI) as the b1_map argument.
  - T1 values > 5 000 ms in white matter indicate fitting failure — inspect the
    quality mask returned by check_fit() and exclude flagged voxels.
  - For reliable MWF, use ≥ 32 echoes with first-echo time < 10 ms and per-echo
    SNR ≥ 50 in the region of interest.
  - T1rho spin-lock amplitude should be ≥ 500 Hz to suppress residual B0 / B1
    inhomogeneity effects; always report the lock frequency alongside T1rho values.
"""

import logging

import numpy as np
import matplotlib.pyplot as plt

from mri_suite.mapping.relaxometry.t1_t2_mapping import (
    calculate_t1,
    calculate_t2,
    calculate_t1rho,
    calculate_t2rho,
    check_fit,
)

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths — edit these to match your data
# ─────────────────────────────────────────────────────────────────────────────

IR_IMAGE   = "data/sub01_IR.nii.gz"        # 4-D; TIs in JSON sidecar
VFA_IMAGE  = "data/sub01_VFA.nii.gz"       # 4-D; flip angles in JSON sidecar
T2SE_IMAGE = "data/sub01_T2SE.nii.gz"      # 4-D multi-echo spin-echo
T2GRE_IMAGE = "data/sub01_T2GRE.nii.gz"   # 4-D multi-echo GRE
T2ME_IMAGE  = "data/sub01_T2ME.nii.gz"     # 4-D dense multi-echo SE (32 echoes)
T2PREP_IMAGE = "data/sub01_T2prep.nii.gz"  # 4-D T2-prep bSSFP
SPINLOCK_IMAGE = "data/sub01_SL.nii.gz"    # 4-D spin-lock series
OUTDIR = "./maps/"


# ─────────────────────────────────────────────────────────────────────────────
# 1.  T1 mapping — 4-parameter Inversion Recovery (most common clinical method)
# ─────────────────────────────────────────────────────────────────────────────
# Acquisition: IR-SE or IR-EPI at multiple TIs (e.g. 100, 300, 600, 1000, 2000ms)
# Model: |a(1 - b·exp(-TI/T1))| + c
# 4th parameter c absorbs Rician noise floor; b captures inversion efficiency.

ti_ms = [100, 300, 600, 1000, 1500, 2000, 3000]   # Inversion times (ms)

out_ir4 = calculate_t1(
    IR_IMAGE,
    model      = "ir4",
    acq_params = {"ti": ti_ms},
    outdir     = OUTDIR,
    t1_max_ms  = 5000.0,    # upper clip: values above this → mask
)

print("IR-4param T1 map:")
print(f"  Shape:   {out_ir4['t1'].shape}")
print(f"  Range:   {out_ir4['t1'][out_ir4['t1']>0].min():.0f} – "
      f"{out_ir4['t1'][out_ir4['t1']>0].max():.0f} ms")
print(f"  Mean:    {out_ir4['t1'][out_ir4['t1']>0].mean():.0f} ms")

# Inspect the fit at a specific voxel (useful for QC)
# Pick your own voxel on real data; here we take the centre of the volume.
x, y, z = (n // 2 for n in out_ir4["t1"].shape)
fig, ax = check_fit(out_ir4, x=x, y=y, z=z)
fig.savefig(f"{OUTDIR}/voxel_fit_ir4.png", dpi=150)
plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  T1 mapping — 2-parameter IR (faster fitting, ideal inversion assumed)
# ─────────────────────────────────────────────────────────────────────────────
# Use when you have good SNR and a well-calibrated inversion pulse.
# Drops the noise floor parameter c and fixes b=2.

out_ir2 = calculate_t1(
    IR_IMAGE,
    model      = "ir2",
    acq_params = {"ti": ti_ms},
    outdir     = OUTDIR,
)
print(f"\nIR-2param mean T1: {out_ir2['t1'][out_ir2['t1']>0].mean():.0f} ms")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  T1 mapping — Saturation Recovery
# ─────────────────────────────────────────────────────────────────────────────
# No inversion pulse needed.  Useful when inversion efficiency is uncertain.
# Signal: M0 * (1 - exp(-TS/T1))

saturation_delays_ms = [200, 500, 1000, 2000, 4000]   # saturation delays (ms)

out_sr = calculate_t1(
    "data/sub01_SR.nii.gz",
    model      = "sr",
    acq_params = {"ts": saturation_delays_ms},
    outdir     = OUTDIR,
)
print(f"\nSaturation Recovery mean T1: {out_sr['t1'][out_sr['t1']>0].mean():.0f} ms")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  T1 mapping — Variable Flip Angle (VFA / SPGR)
# ─────────────────────────────────────────────────────────────────────────────
# Fast (single-scan T1), uses the Ernst equation.
# Sensitive to B1 inhomogeneity — always apply B1 correction at 3T.
#
# Recommend: 5–8 flip angles spanning 2°–20° for brain at 3T.
# TR must be short (< 10ms) to minimise scan time.

flip_angles_deg = [2, 5, 10, 15, 20]   # degrees
TR_vfa_ms       = 4.2                   # ms

out_vfa = calculate_t1(
    VFA_IMAGE,
    model      = "vfa",
    acq_params = {"fa_deg": flip_angles_deg, "tr_ms": TR_vfa_ms},
    outdir     = OUTDIR,
)
print(f"\nVFA mean T1: {out_vfa['t1'][out_vfa['t1']>0].mean():.0f} ms")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  T1 mapping — Look-Locker / MOLLI
# ─────────────────────────────────────────────────────────────────────────────
# Cardiac T1 mapping.  Fits apparent T1* then applies the Look-Locker correction:
#   T1_true = T1* × (B/A - 1)
# Requires multiple inversions; typically 3+3+5 or 5+3+3 scheme.

ti_molli_ms = [100, 200, 400, 800, 1200, 1800, 2500]   # MOLLI inflow times (ms)

out_ll = calculate_t1(
    "data/sub01_MOLLI.nii.gz",
    model      = "ll",
    acq_params = {"ti": ti_molli_ms},
    outdir     = OUTDIR,
    t1_max_ms  = 3000.0,    # typical cardiac T1 range
)
print(f"\nLook-Locker / MOLLI mean T1: {out_ll['t1'][out_ll['t1']>0].mean():.0f} ms")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  T2 mapping — Single-exponential Spin-Echo
# ─────────────────────────────────────────────────────────────────────────────
# Standard clinical T2 mapping from a multi-echo SE acquisition.
# Sufficient for most brain/body applications with 4–8 echoes.

te_ms = [10, 30, 60, 90, 120]   # Echo times (ms)

out_t2se = calculate_t2(
    T2SE_IMAGE,
    model      = "t2se",
    acq_params = {"te": te_ms},
    outdir     = OUTDIR,
    t2_max_ms  = 500.0,
)
print(f"\nT2-SE mean T2: {out_t2se['t2'][out_t2se['t2']>0].mean():.0f} ms")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  T2* mapping — GRE multi-echo with noise floor
# ─────────────────────────────────────────────────────────────────────────────
# T2* is shorter than T2 due to static field inhomogeneities.
# The optional noise offset C absorbs the Rician noise floor.
# Model: M0·exp(-TE/T2*) + C

te_gre_ms = [3, 9, 18, 30, 45]   # GRE echo times (ms) — typically shorter

out_t2s = calculate_t2(
    T2GRE_IMAGE,
    model      = "t2s",
    acq_params = {"te": te_gre_ms},
    outdir     = OUTDIR,
    t2_max_ms  = 200.0,    # T2* is shorter than T2; tight upper clip
)
print(f"\nT2* mean T2*: {out_t2s['t2'][out_t2s['t2']>0].mean():.0f} ms")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  T2 mapping — T2-prep bSSFP
# ─────────────────────────────────────────────────────────────────────────────
# T2-preparation module applied before a bSSFP readout.
# Used in cardiac T2 mapping (MOLLI-style T2).
# Same functional form as T2SE but separate tag for clean naming.

te_t2prep_ms = [0, 24, 48, 96]   # T2-prep durations (ms)

out_t2p = calculate_t2(
    T2PREP_IMAGE,
    model      = "t2p",
    acq_params = {"te": te_t2prep_ms},
    outdir     = OUTDIR,
)
print(f"\nT2-prep mean T2: {out_t2p['t2'][out_t2p['t2']>0].mean():.0f} ms")


# ─────────────────────────────────────────────────────────────────────────────
# 9.  T2 mapping — Multi-echo NNLS (myelin water imaging)
# ─────────────────────────────────────────────────────────────────────────────
# Decomposes the T2 spectrum into components corresponding to myelin water
# (T2 < 40ms), intra/extracellular water (40–200ms), and CSF (>200ms).
# Requires a dense echo train: ≥32 echoes with short ΔTE (5–10ms).

te_me_ms  = list(range(10, 330, 10))   # 32 echoes: TE = 10, 20, 30, …, 320 ms

out_t2me = calculate_t2(
    T2ME_IMAGE,
    model      = "t2me",
    acq_params = {
        "te":             te_me_ms,
        "t2_grid":        np.logspace(np.log10(1), np.log10(2000), 60),  # 60-component grid
        "mwf_cutoff_ms":  40.0,    # myelin water: T2 < 40ms
        "iewf_cutoff_ms": 200.0,   # IE water: 40–200ms; above this = CSF
    },
    outdir = OUTDIR,
)
print(f"\nMulti-echo NNLS:")
print(f"  Mean T2:  {out_t2me['t2'][out_t2me['t2']>0].mean():.0f} ms")
print(f"  Mean MWF: {out_t2me['mwf'][out_t2me['mwf']>0].mean():.3f}")
print(f"  Mean IEWF:{out_t2me['iewf'][out_t2me['iewf']>0].mean():.3f}")

# T2 spectrum plot for one voxel
fig, (ax_echo, ax_spec) = check_fit(out_t2me, x=x, y=y, z=z)
fig.savefig(f"{OUTDIR}/voxel_t2spectrum.png", dpi=150)
plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 10.  Spin-lock relaxometry — T1rho and T2rho
# ─────────────────────────────────────────────────────────────────────────────
# T1rho reflects slow molecular motions (µs–ms timescale).
# Sensitive to proteoglycan content in cartilage and tau pathology in brain.
# Acquisition: spin-lock pulse (SL) applied before readout at multiple TSL.

tsl_ms = [5, 15, 30, 60, 100, 150]   # Spin-lock times (ms)

out_t1rho = calculate_t1rho(
    SPINLOCK_IMAGE,
    tsl    = tsl_ms,
    outdir = OUTDIR,
)
print(f"\nT1rho mean: {out_t1rho['t1'][out_t1rho['t1']>0].mean():.0f} ms")

# T2rho uses the same spin-lock acquisition but characterises T2-weighted decay
out_t2rho = calculate_t2rho(
    SPINLOCK_IMAGE,
    tsl    = tsl_ms,
    outdir = OUTDIR,
)
print(f"T2rho mean: {out_t2rho['t2'][out_t2rho['t2']>0].mean():.0f} ms")


# ─────────────────────────────────────────────────────────────────────────────
# 11.  Multi-slice visualisation of all T1 maps
# ─────────────────────────────────────────────────────────────────────────────

maps_to_plot = {
    "IR-4param T1 (ms)": out_ir4["t1"],
    "IR-2param T1 (ms)": out_ir2["t1"],
    "VFA T1 (ms)":       out_vfa["t1"],
    "Sat. Recovery T1 (ms)": out_sr["t1"],
}

z_mid = out_ir4["t1"].shape[2] // 2
fig, axes = plt.subplots(1, len(maps_to_plot), figsize=(16, 4))
for ax, (title, arr) in zip(axes, maps_to_plot.items()):
    im = ax.imshow(arr[:, :, z_mid].T, cmap="hot", origin="lower",
                   vmin=0, vmax=2500)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.suptitle("T1 Method Comparison — Slice {}".format(z_mid))
fig.tight_layout()
fig.savefig(f"{OUTDIR}/t1_comparison.png", dpi=150)
plt.close(fig)

print("\nAll T1/T2 maps written to:", OUTDIR)
