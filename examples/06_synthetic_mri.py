"""
Example 06 — Synthetic MRI (synthetic_mri.py)
==============================================
Generate arbitrary MRI contrasts from quantitative parameter maps
without re-scanning the patient.

Pipeline stages
---------------
  1.  Load pre-computed T1, T2, PD maps (and optionally T2*, ADC).
  2.  Instantiate SyntheticMRI.from_maps() or SyntheticMRI.from_acquisition().
  3.  Call synthesise() with target acquisition parameters (TR, TE, TI, FA).
  4.  Generate all standard clinical contrasts: T1w SE, T2w SE, FLAIR, PD-w,
       GRE T2*w, MPRAGE, DIR double-inversion, MT-weighted.
  5.  Optimise TR/TE/TI for maximum tissue contrast using parameter sweeps.
  6.  Export synthesised NIfTIs and side-by-side comparison PNG panels.

Physics background
------------------
  Synthetic MRI reconstructs any contrast by inserting quantitative maps into
  the closed-form signal equation for the target pulse sequence.

  Spin-echo:
    S = PD · (1 − exp(−TR / T1)) · exp(−TE / T2)

  Inversion recovery (IR / FLAIR / MPRAGE):
    S = PD · |1 − (1 + cos α) · exp(−TI / T1) + cos α · exp(−(TI+TE) / T1)|
              · exp(−TE / T2)
  FLAIR suppresses CSF by choosing TI ≈ T1_CSF · ln 2 (≈ 2 100 ms at 3T).

  Spoiled gradient echo (Ernst steady state):
    S = PD · sin α · (1 − exp(−TR / T1)) / (1 − cos α · exp(−TR / T1))
              · exp(−TE / T2*)

  Diffusion-weighted synthesis:
    S_DWI = S_SE · exp(−b · ADC)

  All models assume ideal RF pulses; real scanners deviate due to B1
  inhomogeneity and k-space weighting (Warntjes 2008, MRM 60:1;
  Tanenbaum 2017, JMRI 46:1286).

Analysis notes
--------------
  - Synthetic MRI cannot reproduce k-space artefacts (Gibbs ringing,
    ghosting, flow effects) present in real acquisitions — it is a
    physics-based forward simulation, not a scanner emulator.
  - PD maps derived from VFA / IR scans carry residual receive-B1 bias;
    apply bias field correction before synthesis for quantitative accuracy.
  - For FLAIR synthesis, T1_CSF at 3T ≈ 4 200 ms; use tir_null_crossing()
    from the module to compute the optimal TI automatically.
  - Use synthesise_sweep() to identify TR/TE combinations that maximise CNR
    between target tissue pairs before redesigning clinical protocols.
  - Synthetic DWI should not substitute real DWI for quantitative ADC
    measurement; it is useful for data augmentation and protocol design only.

Two workflows
-------------
  A) From pre-computed maps:   SyntheticMRI.from_maps(t1, t2, pd)
  B) From raw acquisition:     SyntheticMRI.from_acquisition(images, params)

The synthesised images are mathematically equivalent to what the scanner
would produce at those acquisition parameters, so they can be used for:
  - Retrospective contrast optimisation (which TE/TR would have been best?)
  - Protocol harmonisation across scanner types
  - Augmenting training data for ML models
  - Rapid generation of all clinical contrasts from a single qMRI acquisition
"""

import logging

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from mri_suite.simulation.synthetic_mri import SyntheticMRI, TISSUE_RELAXATION

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

T1_MAP   = "data/sub01_T1map.nii.gz"     # T1 in ms
T2_MAP   = "data/sub01_T2map.nii.gz"     # T2 in ms
PD_MAP   = "data/sub01_PDmap.nii.gz"     # proton density (a.u.)
T2S_MAP  = "data/sub01_T2starmap.nii.gz" # T2* in ms (optional; for GRE)
ADC_MAP  = "data/sub01_ADCmap.nii.gz"    # ADC in mm²/s (optional; for DWI)
OUTDIR   = "./synthetic/"
SUBJECT_ID = "sub01"

# ─────────────────────────────────────────────────────────────────────────────
# 1.  Build SyntheticMRI from pre-computed maps
# ─────────────────────────────────────────────────────────────────────────────
# The most common workflow: you have run VFA + IR/SE acquisitions to get T1
# and T2 maps.  PD is recovered as a byproduct of the T1 fit.

syn = SyntheticMRI.from_maps(
    t1_map  = T1_MAP,
    t2_map  = T2_MAP,
    pd_map  = PD_MAP,     # optional but recommended for quantitative output
    t2s_map = T2S_MAP,    # optional; needed for GRE synthesis
    adc_map = ADC_MAP,    # optional; needed for DWI synthesis
)
print(repr(syn))
# SyntheticMRI(shape=(256, 256, 32), extra_maps=['T2s', 'ADC'])


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Synthesise standard clinical contrasts one at a time
# ─────────────────────────────────────────────────────────────────────────────

# ── 2a.  Spin-Echo contrasts ──────────────────────────────────────────────────
# Signal model: PD · (1 - exp(-TR/T1)) · exp(-TE/T2)
# Adjusting TR and TE tunes T1/T2/PD weighting:
#   Short TR, short TE → T1-weighted
#   Long TR, long TE   → T2-weighted
#   Long TR, short TE  → PD-weighted

t1w = syn.synthesise("SE", TR=600.0,  TE=10.0)   # T1-weighted
t2w = syn.synthesise("SE", TR=5000.0, TE=90.0)   # T2-weighted
pdw = syn.synthesise("SE", TR=5000.0, TE=10.0)   # PD-weighted

print(f"\nSE signals (voxel means, normalised to 4095):")
print(f"  T1w: {t1w[t1w>0].mean():.0f}  T2w: {t2w[t2w>0].mean():.0f}  PDw: {pdw[pdw>0].mean():.0f}")


# ── 2b.  FLAIR (Fluid-Attenuated Inversion Recovery) ─────────────────────────
# TI is automatically computed to null CSF: TI = T1_csf · ln(2/(1+exp(-TR/T1_csf)))
# This makes CSF appear dark, improving visibility of periventricular lesions.

flair = syn.synthesise("FLAIR", TR=9000.0, TE=90.0)
# Manual TI for a different TR
flair_short_tr = syn.synthesise("IR", TR=5000.0, TE=80.0,
                                 TI=syn.null_ti("CSF", TR=5000.0))

ti_flair = syn.null_ti("CSF", TR=9000.0)
print(f"\nFLAIR auto-TI for CSF null: {ti_flair:.0f} ms")


# ── 2c.  STIR (Short TI Inversion Recovery) ───────────────────────────────────
# TI chosen to null fat (T1_fat ≈ 400 ms).
# Used for musculoskeletal imaging and orbit tumours.

stir = syn.synthesise("STIR", TR=4000.0, TE=60.0)
ti_stir = syn.null_ti("Fat", TR=4000.0)
print(f"STIR auto-TI for fat null: {ti_stir:.0f} ms")


# ── 2d.  GRE (Gradient Echo) ─────────────────────────────────────────────────
# Ernst equation: PD · sin(FA) · (1-E1)/(1-cos(FA)·E1) · exp(-TE/T2*)
# Uses T2* (not T2) — sensitive to iron, haemorrhage, calcification.
# Optimal flip angle (Ernst angle) maximises signal for a given T1 and TR.

fa_ernst = np.degrees(np.arccos(np.exp(-500.0 / syn.T1.mean())))
print(f"\nErnst angle (TR=500ms, mean T1): {fa_ernst:.1f}°")

gre_t2w = syn.synthesise("GRE", TR=500.0,  TE=20.0,  FA=30.0)   # T2*-weighted
gre_t1w = syn.synthesise("GRE", TR=50.0,   TE=5.0,   FA=70.0)   # T1-weighted


# ── 2e.  bSSFP (balanced Steady-State Free Precession) ───────────────────────
# High SNR efficiency; widely used in cardiac MRI.
# On-resonance; off-resonance banding is not modelled here.

bssfp = syn.synthesise("bSSFP", TR=4.0, FA=50.0)


# ── 2f.  DWI (Diffusion-Weighted Imaging) ────────────────────────────────────
# SE signal multiplied by exp(-b·ADC).
# Requires the ADC map supplied to from_maps().
# Useful for checking that synthesised DWI contrast matches acquired DWI.

if syn.ADC is not None:
    # normalise=False keeps the three b-values on one scale; by default each image
    # is rescaled to its own maximum, which would hide the signal decay.
    dwi_b0    = syn.synthesise("DWI", TR=5000.0, TE=80.0, b=0,      normalise=False)
    dwi_b1000 = syn.synthesise("DWI", TR=5000.0, TE=80.0, b=1000.0, normalise=False)
    dwi_b2000 = syn.synthesise("DWI", TR=5000.0, TE=80.0, b=2000.0, normalise=False)
    adc_synth = -np.log(np.where(dwi_b0 > 1, dwi_b1000/dwi_b0, 1e-9)) / 1000.0
    print(f"\nSynthetic ADC mean: {adc_synth[dwi_b0 > 1].mean()*1e3:.3f} ×10⁻³ mm²/s")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Write all 8 standard clinical contrasts at once
# ─────────────────────────────────────────────────────────────────────────────

import warnings
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    out_paths = syn.write_standard_contrasts(
        outdir     = OUTDIR,
        subject_id = SUBJECT_ID,
    )

print(f"\nStandard contrasts written ({len(out_paths)} files):")
for name, path in out_paths.items():
    print(f"  {name:15s} → {path.name}")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Fit T1/T2/PD from a raw multi-contrast acquisition
# ─────────────────────────────────────────────────────────────────────────────
# If you don't have pre-computed maps, you can fit them from a set of images
# acquired at known (TR, TE, TI) combinations.
# The fitting uses a two-stage approach: T2 from TE series, T1 from TI series.

images = [
    "data/sub01_IR_TI300.nii.gz",    # IR at TI=300 ms
    "data/sub01_IR_TI1000.nii.gz",   # IR at TI=1000 ms
    "data/sub01_IR_TI2000.nii.gz",   # IR at TI=2000 ms
    "data/sub01_SE_TE10.nii.gz",     # SE at TE=10 ms
    "data/sub01_SE_TE30.nii.gz",     # SE at TE=30 ms
    "data/sub01_SE_TE80.nii.gz",     # SE at TE=80 ms
]
acq_params = [
    {"type": "ir", "TR": 5000, "TE": 10, "TI": 300},
    {"type": "ir", "TR": 5000, "TE": 10, "TI": 1000},
    {"type": "ir", "TR": 5000, "TE": 10, "TI": 2000},
    {"type": "se", "TR": 5000, "TE": 10},
    {"type": "se", "TR": 5000, "TE": 30},
    {"type": "se", "TR": 5000, "TE": 80},
]

syn_fitted = SyntheticMRI.from_acquisition(
    images     = images,
    acq_params = acq_params,
    outdir     = "./qmaps/",
)
print(f"\nFitted maps:")
print(f"  T1 mean: {syn_fitted.T1[syn_fitted.T1>0].mean():.0f} ms")
print(f"  T2 mean: {syn_fitted.T2[syn_fitted.T2>0].mean():.0f} ms")
print(f"  PD mean: {syn_fitted.PD[syn_fitted.PD>0].mean():.0f} a.u.")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Retrospective contrast optimisation
# ─────────────────────────────────────────────────────────────────────────────
# "What TR/TE combination would maximise CNR between WM and a T2-elevated lesion?"

T1_wm  = TISSUE_RELAXATION["WhiteMatter"][0]
T2_wm  = TISSUE_RELAXATION["WhiteMatter"][1]
T1_les = 1400.0   # Lesion T1 (longer than WM, shorter than GM)
T2_les = 150.0    # Lesion T2 (elevated relative to WM)
PD     = 1000.0

TE_range = np.arange(10, 200, 5)
TR       = 5000.0

cnr = []
for TE in TE_range:
    s_wm  = PD * (1 - np.exp(-TR/T1_wm))  * np.exp(-TE/T2_wm)
    s_les = PD * (1 - np.exp(-TR/T1_les)) * np.exp(-TE/T2_les)
    cnr.append(abs(s_les - s_wm))

best_TE = TE_range[np.argmax(cnr)]
print(f"\nOptimal TE for WM-lesion CNR (TR={TR:.0f}ms): {best_TE} ms")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(TE_range, cnr, "b-o", ms=4)
ax.axvline(best_TE, color="r", ls="--", label=f"Optimal TE = {best_TE} ms")
ax.set_xlabel("Echo Time TE (ms)")
ax.set_ylabel("|S_lesion - S_WM|")
ax.set_title("CNR Optimisation: WM vs T2-elevated lesion")
ax.legend()
fig.tight_layout()
fig.savefig(f"{OUTDIR}/cnr_optimisation.png", dpi=150)
plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Panel visualisation of all synthesised contrasts
# ─────────────────────────────────────────────────────────────────────────────

z_slice = syn.T1.shape[2] // 2
contrast_images = {
    "T1w SE\n(TR=600,TE=10)":   t1w,
    "T2w SE\n(TR=5000,TE=90)":  t2w,
    "PDw SE\n(TR=5000,TE=10)":  pdw,
    "FLAIR\n(TR=9000,TE=90)":   flair,
    "STIR\n(TR=4000,TE=60)":    stir,
    "GRE T2*\n(TR=500,TE=20)":  gre_t2w,
    "GRE T1\n(TR=50,TE=5)":     gre_t1w,
    "bSSFP\n(TR=4,FA=50)":      bssfp,
}

n_cols = 4
n_rows = int(np.ceil(len(contrast_images) / n_cols))
fig = plt.figure(figsize=(n_cols * 4, n_rows * 4))
gs  = gridspec.GridSpec(n_rows, n_cols, figure=fig)

for i, (title, arr) in enumerate(contrast_images.items()):
    ax = fig.add_subplot(gs[i // n_cols, i % n_cols])
    ax.imshow(arr[:, :, z_slice].T, cmap="gray", origin="lower",
              vmin=0, vmax=4095)
    ax.set_title(title, fontsize=9)
    ax.axis("off")

fig.suptitle(f"Synthetic MRI — {SUBJECT_ID} — Slice {z_slice}", fontsize=12)
fig.tight_layout()
fig.savefig(f"{OUTDIR}/all_contrasts.png", dpi=150)
plt.close(fig)

print(f"\nAll synthetic MRI outputs written to: {OUTDIR}")
