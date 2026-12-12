"""
Example 03 — NODDI (noddi_mapping.py)
======================================
Neurite Orientation Dispersion and Density Imaging using an AMICo-style
dictionary fitting approach.

Pipeline stages
---------------
  1.  Load multi-shell DWI NIfTI; parse b-values / b-vectors; verify shells.
  2.  Build AMICO response dictionary for the study protocol (once per study;
       cache for reuse across subjects — saves ~30 s per subject).
  3.  Fit NODDI model voxel-wise → FICVF, ODI, fiso, IRFRAC.
  4.  check_fit() → quality mask; plot_noddi_summary() → per-subject PDF.
  5.  plot_noddi_signal() — measured vs modelled signal per shell for QC.
  6.  Write maps to OUTDIR; export ROI statistics to QuantSummary CSV.

Physics background
------------------
  NODDI (Zhang 2012, NeuroImage 61:1000) models three tissue compartments:
    1. Intra-neurite (sticks):    signal fraction = FICVF;
                                   orientation described by Watson distribution
    2. Extra-neurite (Gaussian):  fraction = (1 − fiso) · (1 − FICVF)
    3. Isotropic / CSF:           fraction = fiso, D_iso = 3 × 10⁻³ mm²/s

  The Watson distribution with concentration parameter κ encodes coherence:
    ODI = (2 / π) · arctan(1 / κ)
  ODI → 0 : highly parallel fibres (corpus callosum, κ → ∞)
  ODI → 1 : fully isotropic dispersion (grey matter, κ → 0)

  AMICO framework (Daducci 2015, IEEE TMI 34:612) linearises the NODDI
  forward model into a dictionary of pre-computed kernels, reducing fitting
  from hours (NLLS) to seconds per subject (non-negative linear regression).

  FICVF (neurite density index) correlates with axon / dendrite density;
  reduced in demyelination, neurodegeneration, and white-matter lesions.
  ODI reflects fibre fanning and crossing; elevated in grey matter and at
  tract crossing regions regardless of pathology.

Analysis notes
--------------
  - Build the dictionary ONCE per acquisition protocol (same b-values and
    gradient directions) and cache it; reuse across all subjects in the study.
  - Standard protocol: b = 1 000 (×30 directions) + 2 000 (×60 directions) +
    b = 0 (×5); three shells improve ODI accuracy but require longer scan time.
  - FICVF and ODI are degenerate in crossing-fibre configurations; a preceding
    fibre orientation distribution step (e.g. CSD) can reduce regional bias.
  - fiso is elevated near ventricles due to CSF partial volume; always apply a
    brain mask excluding ventricles before computing parcel-level statistics.
  - Report FICVF, ODI, and fiso together — FICVF alone is misleading when fiso
    is high (CSF-contaminated or infarcted voxels).

Acquisition requirements
------------------------
  Multi-shell DWI with ≥2 non-zero b-value shells.
  Recommended: b = 0 (×5), 1000 (×30 directions), 2000 (×60 directions)
  Total: ~95 volumes, 10–15 min at 3T.

Outputs
-------
  ficvf     — Intra-cellular volume fraction (neurite density) [0, 1]
  ODI       — Orientation Dispersion Index [0, 1]
              0 = highly coherent (parallel fibres)
              1 = isotropic dispersion (gray matter)
  fiso      — Isotropic (CSF) fraction [0, 1]

Dictionary building strategy
-----------------------------
Build the dictionary once per protocol (b-values + b-vectors) and reuse
it across all subjects in the study.  This avoids repeating the ~30s
construction for each subject.

Key references
--------------
Zhang H et al. (2012) NeuroImage 61:1000–1016.  NODDI original.
Daducci A et al. (2015) IEEE TMI 34:612–621.     AMICo.
"""

import logging

import numpy as np
import matplotlib.pyplot as plt

from mri_suite.mapping.diffusion.noddi_mapping import (
    NODDIModel,
    calculate_noddi,
    plot_noddi_summary,
    plot_noddi_signal,
)

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

NODDI_IMAGE = "data/sub01_NODDI.nii.gz"
BVAL_FILE   = "data/sub01_NODDI.bval"
BVEC_FILE   = "data/sub01_NODDI.bvec"
BRAIN_MASK  = "data/sub01_brain_mask.nii.gz"   # optional but recommended
OUTDIR      = "./noddi/"

# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load acquisition protocol
# ─────────────────────────────────────────────────────────────────────────────

b_vals = np.loadtxt(BVAL_FILE)       # (N,)    b-values in s/mm²
b_vecs = np.loadtxt(BVEC_FILE).T     # (N, 3)  gradient directions

# Verify shell structure
shells = np.unique(np.round(b_vals, -2))
print(f"Shells detected (rounded to 100): {shells[shells > 50]} s/mm²")
print(f"b=0 volumes: {(b_vals < 50).sum()}")
print(f"Total volumes: {len(b_vals)}")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Build signal dictionary (run once per protocol)
# ─────────────────────────────────────────────────────────────────────────────
# The dictionary pre-computes the expected signal for a grid of (ODI, ficvf)
# combinations using numerical Watson ODF convolution.
#
# Grid resolution trade-off:
#   20×20 = 400 atoms — fast (~30s), suitable for clinical use
#   30×30 = 900 atoms — better parameter resolution (~2min)
#   40×40 = 1600 atoms — publication quality (~5min)
#
# The dictionary is tied to the acquisition protocol (b-values + b-vectors).
# If you scan multiple subjects with the same protocol, build once and reuse.

print("\nBuilding NODDI dictionary …")
model = NODDIModel(
    n_odi   = 20,    # ODI grid points
    n_ficvf = 20,    # ficvf grid points
    d_par   = 1.7e-3,  # parallel diffusivity (mm²/s) — axonal default
    d_iso   = 3.0e-3,  # free water diffusivity (mm²/s)
)
model.build(b_vals, b_vecs, verbose=True)
# Output: [NODDI] Building kernels (20 ODI × 20 ficvf = 400 atoms, 2 shells) …
#         [NODDI] Dictionary built.  Shape: (N_volumes, 400)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Load brain mask (optional but strongly recommended)
# ─────────────────────────────────────────────────────────────────────────────
# A brain mask skips background voxels and reduces runtime by ~40–60%.
# If you don't have a mask, calculate_noddi defaults to signal.max > 0.

import ants
mask_arr = ants.image_read(BRAIN_MASK).numpy().astype(bool)
print(f"\nBrain mask: {mask_arr.sum():,} voxels")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Fit NODDI — single subject
# ─────────────────────────────────────────────────────────────────────────────

out = calculate_noddi(
    NODDI_IMAGE,
    b_vals  = b_vals,
    b_vecs  = b_vecs,
    model   = model,     # pass pre-built model — skips rebuild
    outdir  = OUTDIR,
    mask    = mask_arr,
    verbose = True,
)

print("\nNODDI results:")
roi = out["ficvf"] > 0
print(f"  ficvf mean:  {out['ficvf'][roi].mean():.3f}  (neurite density)")
print(f"  ODI mean:    {out['ODI'][roi].mean():.3f}  (dispersion index)")
print(f"  fiso mean:   {out['fiso'][roi].mean():.3f}  (CSF fraction)")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Multi-subject loop — reuse the same dictionary
# ─────────────────────────────────────────────────────────────────────────────
# The model dict is already built.  Pass it to avoid rebuilding for every subject.

subjects = [
    ("sub01", "data/sub01_NODDI.nii.gz"),
    ("sub02", "data/sub02_NODDI.nii.gz"),
    ("sub03", "data/sub03_NODDI.nii.gz"),
]

results = {}
for sub_id, image_path in subjects:
    print(f"\nProcessing {sub_id} …")
    results[sub_id] = calculate_noddi(
        image_path,
        b_vals  = b_vals,
        b_vecs  = b_vecs,
        model   = model,   # ← same model, no rebuild
        outdir  = f"./{sub_id}/noddi/",
        verbose = True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Visualisation
# ─────────────────────────────────────────────────────────────────────────────

# Three-panel summary: ficvf, ODI, fiso
z_slice = out["ficvf"].shape[2] // 2
fig, axes = plot_noddi_summary(out, z=z_slice)
fig.savefig(f"{OUTDIR}/noddi_summary.png", dpi=150)
plt.close(fig)

# Signal fit diagnostic for one voxel.  On real data pick a white matter voxel
# of your own; here we take the centre of the volume.
x, y, z = (n // 2 for n in out["ficvf"].shape)
fig, ax = plot_noddi_signal(out, x=x, y=y, z=z)
fig.savefig(f"{OUTDIR}/noddi_signal_fit.png", dpi=150)
plt.close(fig)

# Tract-of-interest: corticospinal tract — extract ficvf and ODI
# (assumes you have a CST mask registered to NODDI space)
cst_mask_path = "data/CST_mask.nii.gz"
if ants.image_read(cst_mask_path, None):
    cst_mask = ants.image_read(cst_mask_path).numpy().astype(bool)
    print("\nCST tract statistics:")
    print(f"  ficvf: {out['ficvf'][cst_mask].mean():.3f} ± {out['ficvf'][cst_mask].std():.3f}")
    print(f"  ODI:   {out['ODI'][cst_mask].mean():.3f} ± {out['ODI'][cst_mask].std():.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Cross-subject comparison plot
# ─────────────────────────────────────────────────────────────────────────────

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
for ax, metric, label, ylim in [
    (ax1, "ficvf", "ficvf (neurite density)", (0, 0.6)),
    (ax2, "ODI",   "ODI (dispersion index)",  (0, 0.5)),
]:
    vals = [results[s][metric][results[s][metric]>0].mean() for s in results]
    ax.bar(list(results.keys()), vals, color="steelblue", alpha=0.8)
    ax.set_ylabel(label)
    ax.set_ylim(*ylim)
    ax.set_title(f"Mean {label}")

fig.suptitle("NODDI Cross-Subject Comparison")
fig.tight_layout()
fig.savefig(f"{OUTDIR}/noddi_group.png", dpi=150)
plt.close(fig)

print(f"\nAll NODDI outputs written to {OUTDIR}")
