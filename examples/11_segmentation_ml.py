"""
Example 11 — ANTsPyNet Deep Learning Segmentation (segmentation_ml.py)
=======================================================================
Demonstrates all 14 functions wrapping ANTsPyNet pre-trained models.

Requires: pip install antspynet
Optional: GPU (CUDA) for 5–10× speedup on all models.

Models download on first call (~50–500 MB each) and are cached in
~/.keras/  (or ~/.antspynet/ depending on version).

Pipeline stages
---------------
  1.  Brain extraction: segment_brain() → binary brain mask.
  2.  Tissue segmentation: segment_tissues() → GM, WM, CSF, labels.
  3.  Pathology segmentation (as needed): WMH, tumour, PVS, hippocampus.
  4.  Morphometry: cortical thickness, DKT / Harvard-Oxford parcellation.
  5.  Specialty models: brain age, super-resolution, vessel segmentation.
  6.  ARIA integration: enhance_aria_analysis() uses WMH + lesion masks.
  7.  Export segmentation masks and QC PNG panels.

Physics background
------------------
  Deep learning segmentation uses convolutional neural networks (CNNs) trained
  on large annotated MRI datasets.  U-Net (Ronneberger 2015) and its 3-D
  variants are the dominant architectures:

    Encoder: repeated conv → ReLU → max-pool blocks extract feature hierarchies.
    Decoder: up-sampling + skip connections reconstruct full-resolution label maps.
    Output:  per-voxel softmax probabilities across tissue classes.

  ANTsPyNet (Tustison 2021, Front Neurosci 15:722234) wraps pre-trained Keras
  models with ANTs registration, providing atlas-guided and multi-modal
  segmentation without retraining.  Key design choices:

  Transfer learning: models pre-trained on IXI / OASIS / BraTS / UK Biobank
  are fine-tuned for task-specific anatomy, reducing labelled-data requirements.

  Multi-modal input: some models (e.g., segment_tissues()) accept T1w + FLAIR
  simultaneously, improving WM-lesion discrimination.

  Super-resolution (super_resolve()) applies a trained upsampling CNN to
  reconstruct a high-resolution image from a lower-resolution input, recovering
  detail that is physically below the scanner's Nyquist limit.

Analysis notes
--------------
  - Models download on first call (50–500 MB each) and cache in ~/.keras/ or
    ~/.antspynet/; schedule downloads before running in batch on a cluster.
  - Always run N4 bias field correction before any deep learning model;
    inhomogeneous intensity degrades segmentation accuracy significantly.
  - GPU (CUDA) accelerates inference 5–10× over CPU; minimum 4 GB VRAM for
    whole-brain 3-D models (8 GB for BraTS tumour segmentation).
  - segment_brain() supports six modalities: t1, t1nobrainer, t1combined,
    flair, t2, bold — choose the correct one for your image type.
  - Brain age output is calibrated to a specific training distribution; apply
    only within the supported age range (8–82 years) and field strength (1.5–3T).
  - enhance_aria_analysis() requires both WMH and lesion mask inputs; missing
    either mask will fall back to the ARIA-only workflow without enhancement.

Functions covered
-----------------
  1.  segment_brain()            — Brain extraction (6 modalities)
  2.  segment_tissues()          — Six-tissue Deep Atropos segmentation
  3.  segment_wmh()              — White matter hyperintensity segmentation
  4.  segment_hippocampus()      — DeepFLASH MTL parcellation
  5.  compute_cortical_thickness()— Cortical thickness map
  6.  parcellate_dkt()           — DKT 84-region cortical parcellation
  7.  parcellate_subcortical()   — Harvard-Oxford subcortical parcellation
  8.  segment_pvs()              — Perivascular space segmentation
  9.  estimate_brain_age()       — Brain AGE prediction
  10. segment_tumor()            — Brain tumour segmentation
  11. super_resolve()            — MRI super-resolution
  12. augment_image()            — Data augmentation pipeline
  13. segment_vessels()          — TOF-MRA vessel segmentation
  14. segment_cerebellum()       — Cerebellar lobule parcellation
  15. enhance_aria_analysis()    — ARIA pipeline integration
"""

import logging
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

from mri_suite.segmentation.segmentation_ml import (
    segment_brain,
    segment_brain_mask,
    segment_tissues,
    segment_nawm,
    segment_wmh,
    segment_hippocampus,
    compute_cortical_thickness,
    parcellate_dkt,
    parcellate_subcortical,
    segment_pvs,
    estimate_brain_age,
    segment_tumor,
    super_resolve,
    augment_image,
    segment_vessels,
    segment_cerebellum,
    enhance_aria_analysis,
    ATROPOS_LABELS,
    DEEPFLASH_LABELS,
    TUMOR_LABELS,
)
import ants

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

T1W         = "data/sub01_T1w.nii.gz"
T2W         = "data/sub01_T2w.nii.gz"
FLAIR       = "data/sub01_FLAIR.nii.gz"
T1CE        = "data/sub01_T1ce.nii.gz"        # post-contrast T1
SWI         = "data/sub01_SWI.nii.gz"
DWI         = "data/sub01_DWI.nii.gz"
TOF_MRA     = "data/sub01_TOF_MRA.nii.gz"
OUTDIR      = "./seg_ml/"
SUBJECT_ID  = "sub01"
CHRON_AGE   = 68.0   # chronological age for brain AGE gap


# =============================================================================
# 1.  Brain extraction — multiple modalities
# =============================================================================
# ANTsPyNet supports T1w, T2w, FLAIR, BOLD, FA — each trained separately.
# Use the modality-matched model:
#   T1w  → modality="t1"       (most commonly used)
#   FLAIR → modality="flair"   (important for ARIA-E pipeline)
#   DWI b0 → modality="bold"   (EPI-based)
#   FA    → modality="fa"      (DTI-based)
#
# Providing a precise brain mask improves all downstream steps.
# The probability_map output is useful for QC — values near 0 or 1
# everywhere indicate a confident, reliable extraction.

print("=" * 60)
print("1. Brain extraction")
print("=" * 60)

# T1w brain extraction
brain_t1 = segment_brain(
    T1W,
    modality = "t1",    # matches acquisition type
    outdir   = OUTDIR,
    verbose  = False,
)
print(f"T1w mask:  {brain_t1['brain_mask'].sum():,} voxels")
print(f"Mask path: {brain_t1['mask_path']}")

# FLAIR brain extraction — critical for ARIA pipeline
brain_flair = segment_brain(
    FLAIR,
    modality = "flair",
    outdir   = OUTDIR,
)

# FA brain extraction for DTI pipeline
# brain_fa = segment_brain("data/sub01_FA.nii.gz", modality="fa", outdir=OUTDIR)

# Convenience: get just the mask array
mask_arr = segment_brain_mask(T1W, modality="t1")
print(f"Brain mask shape: {mask_arr.shape},  dtype: {mask_arr.dtype}")


# =============================================================================
# 2.  Six-tissue segmentation (Deep Atropos)
# =============================================================================
# Labels: 0=bg, 1=CSF, 2=cortical GM, 3=WM, 4=deep GM, 5=brainstem, 6=cerebellum
#
# Key outputs for other modules:
#   wm_mask     → NAWM reference for ARIA-E threshold (replaces percentile hack)
#   gm_mask     → cortical ROI for thickness / parcellation
#   csf_mask    → CSF partial volume exclusion
#   deep_gm_mask → deep nuclei (caudate, putamen, thalamus region)
#
# Recommended: run with do_preprocessing=True (default) unless you have
# already applied N4 bias correction and normalisation.

print("\n" + "=" * 60)
print("2. Six-tissue segmentation (Deep Atropos)")
print("=" * 60)

tissues = segment_tissues(
    T1W,
    do_preprocessing = True,
    outdir           = OUTDIR,
)

print(f"Segmentation labels: {list(ATROPOS_LABELS.values())}")
print(f"WM voxels:           {tissues['wm_mask'].sum():,}")
print(f"GM voxels:           {tissues['gm_mask'].sum():,}")
print(f"CSF voxels:          {tissues['csf_mask'].sum():,}")

# Use as NAWM mask replacement
nawm_mask = segment_nawm(T1W)   # convenience wrapper → tissues['wm_mask']
print(f"NAWM voxels (DL):    {nawm_mask.sum():,}")


# =============================================================================
# 3.  WMH segmentation — four model options
# =============================================================================
# Use the WMH mask to:
#   (a) Quantify WMH burden for small vessel disease studies
#   (b) Inject as a pre-existing lesion prior in the ARIA pipeline to
#       prevent chronic WMH from being counted as new ARIA-E
#
# Model selection guide:
#   'antsxnet'    — Best overall; robust across scanner types (default)
#   'shiva'       — Best for pan-scanner generalisation (multi-site)
#   'hypermapp3r' — Needs T1w + FLAIR; better in severe WMH burden
#   'sysu'        — Fastest; FLAIR only; useful as a quick screen

print("\n" + "=" * 60)
print("3. WMH segmentation")
print("=" * 60)

wmh = segment_wmh(
    FLAIR,
    t1_image = T1W,        # optional; improves accuracy
    model    = "antsxnet",  # or "shiva", "hypermapp3r", "sysu"
    outdir   = OUTDIR,
)
print(f"WMH volume: {wmh['wmh_volume_ml']:.2f} mL")
print(f"WMH count:  {wmh['wmh_count']} components")

# Compare all four models on the same subject
for model_name in ["sysu", "hypermapp3r", "shiva", "antsxnet"]:
    try:
        r = segment_wmh(FLAIR, t1_image=T1W, model=model_name,
                         outdir=f"{OUTDIR}/wmh_{model_name}/")
        print(f"  {model_name:15s}: {r['wmh_volume_ml']:.2f} mL  ({r['wmh_count']} components)")
    except Exception as e:
        print(f"  {model_name:15s}: failed — {e}")


# =============================================================================
# 4.  Hippocampal segmentation (DeepFLASH)
# =============================================================================
# DeepFLASH parcellates the medial temporal lobe into 11 subfields.
# Key subfields in Alzheimer's disease context:
#   CA1, subiculum   — earliest hippocampal atrophy in AD
#   entorhinal cortex — precedes hippocampal atrophy by 10–15 years
#   CA4/DG           — sensitive to stress-related volume loss
#
# T2w input significantly improves subfield boundary delineation —
# provide T2w whenever it was acquired at the same resolution as T1w.

print("\n" + "=" * 60)
print("4. Hippocampal subfield segmentation (DeepFLASH)")
print("=" * 60)

hippo = segment_hippocampus(
    T1W,
    t2_image = T2W,     # optional; strongly recommended
    outdir   = OUTDIR,
)

print("Hippocampal subfield volumes (mm³):")
for region, vol in sorted(hippo["volumes_mm3"].items(), key=lambda x: -x[1]):
    print(f"  {region:30s}: {vol:.0f}")

# Typical AD biomarker: total hippocampal volume
hippo_total = sum(
    v for k, v in hippo["volumes_mm3"].items()
    if "hippocampus" in k.lower() or "CA" in k or "subiculum" in k.lower()
)
print(f"  Total hippocampus: {hippo_total:.0f} mm³ "
      f"({'low' if hippo_total < 3000 else 'normal'} for age {CHRON_AGE:.0f})")


# =============================================================================
# 5.  Cortical thickness
# =============================================================================
# Mean cortical thickness: 1.5–4.5 mm in healthy adults, ~2.5 mm global mean.
# Thinning: precuneus, entorhinal, posterior cingulate → AD signature.
#           frontal, prefrontal → normal ageing.
#           primary motor/sensory → typically preserved.
#
# The thickness map is defined at the WM-GM boundary voxels.
# Zero values are background/WM/CSF — always mask to cortex before statistics.

print("\n" + "=" * 60)
print("5. Cortical thickness")
print("=" * 60)

thickness = compute_cortical_thickness(
    T1W,
    do_preprocessing = True,
    outdir           = OUTDIR,
)
print(f"Mean cortical thickness: {thickness['mean_thickness']:.2f} ± "
      f"{thickness['std_thickness']:.2f} mm")


# =============================================================================
# 6.  Desikan-Killiany-Tourville cortical parcellation
# =============================================================================
# 84-region cortical parcellation (42 per hemisphere) — no atlas files needed.
# Use for:
#   - Regional cortical volume and thickness extraction
#   - Correlation with parameter maps (FA, ADC, Ktrans) per lobe
#   - Replace file-based atlas in registration.py
#
# The DKT labels match FreeSurfer conventions, so results are directly
# comparable to FreeSurfer recon-all output.

print("\n" + "=" * 60)
print("6. DKT cortical parcellation")
print("=" * 60)

dkt = parcellate_dkt(
    T1W,
    do_preprocessing = True,
    outdir           = OUTDIR,
)

print(f"Regions parcellated: {len(dkt['volumes_mm3'])}")
# Five largest regions
for region, vol in sorted(dkt["volumes_mm3"].items(), key=lambda x: -x[1])[:5]:
    print(f"  {region:40s}: {vol:.0f} mm³")

# Extract parameter map values per DKT region (in T1w space)
from mri_suite.registration.registration import extract_atlas_rois
kt_map     = ants.image_read("data/sub01_Ktmap.nii.gz").numpy()
roi_values = extract_atlas_rois(
    kt_map,
    atlas        = dkt["parcellation"],   # pass array directly
    atlas_labels = dkt["label_names"],
    stat         = "mean",
)
print("\nKtrans per DKT region (top 3):")
for region, val in sorted(roi_values.items(), key=lambda x: -x[1])[:3]:
    print(f"  {region:40s}: {val:.4f} min⁻¹")


# =============================================================================
# 7.  Harvard-Oxford subcortical parcellation
# =============================================================================
# 48 bilateral subcortical structures.  Complements DKT (cortical) with
# deep nuclei volumes: caudate, putamen, pallidum, thalamus, amygdala,
# hippocampus, accumbens.

print("\n" + "=" * 60)
print("7. Harvard-Oxford subcortical parcellation")
print("=" * 60)

hoa = parcellate_subcortical(
    T1W,
    do_preprocessing = True,
    outdir           = OUTDIR,
)
print(f"Structures: {len(hoa['volumes_mm3'])}")
# Clinically relevant structures
for structure in ["hippocampus_L", "hippocampus_R",
                   "thalamus_L", "thalamus_R", "amygdala_L"]:
    vol = hoa["volumes_mm3"].get(structure, hoa["volumes_mm3"].get(structure.replace("_L","").replace("_R",""), "N/A"))
    print(f"  {structure}: {vol}")


# =============================================================================
# 8.  Perivascular space (PVS) segmentation
# =============================================================================
# ePVS are enlarged perivascular spaces — associated with:
#   - Amyloid angiopathy (elevated in ARIA patients)
#   - Cerebral small vessel disease
#   - Glymphatic dysfunction
#
# In the ARIA monitoring context, high PVS burden at baseline predicts
# higher ARIA risk and may explain why some patients develop ARIA-E
# in characteristic locations (corona radiata, frontal lobes).

print("\n" + "=" * 60)
print("8. Perivascular space segmentation")
print("=" * 60)

pvs = segment_pvs(
    T1W,
    flair_image = FLAIR,   # improves separation from WMH
    outdir      = OUTDIR,
)
print(f"PVS count:  {pvs['pvs_count']}")
print(f"PVS volume: {pvs['pvs_volume_ml']:.4f} mL")


# =============================================================================
# 9.  Brain AGE estimation
# =============================================================================
# Brain AGE gap = predicted_age - chronological_age
# Positive gap: brain appears older (neurodegeneration, disease)
# Negative gap: brain appears younger (healthy ageing)
#
# Reference ranges:
#   Gap < -5 years: exceptional brain health
#   Gap ±5 years:   normal
#   Gap > +5 years: accelerated ageing / pathology
#   Gap > +10 years: significant — investigate

print("\n" + "=" * 60)
print("9. Brain AGE estimation")
print("=" * 60)

age_result = estimate_brain_age(T1W, do_preprocessing=True)
predicted  = age_result["predicted_age_years"]
gap        = predicted - CHRON_AGE
print(f"Chronological age: {CHRON_AGE:.0f} years")
print(f"Predicted brain age: {predicted:.1f} years")
print(f"Brain AGE gap: {gap:+.1f} years  "
      f"({'accelerated ageing' if gap > 5 else 'normal' if abs(gap) <= 5 else 'exceptional'})")


# =============================================================================
# 10.  Brain tumour segmentation
# =============================================================================
# BraTS-compatible three-label segmentation:
#   ET (enhancing tumour)  — active, blood-brain barrier breakdown
#   TC (tumour core)       — ET + necrosis
#   WT (whole tumour)      — TC + peritumoral oedema
#
# Integration with DCE pipeline:
#   Use ET mask as ROI for Ktrans fitting (most biologically active region)
#   Use oedema region (WT - TC) for comparison with normal-appearing tissue
#   Expected: ET Ktrans >> oedema Ktrans >> normal WM Ktrans

print("\n" + "=" * 60)
print("10. Brain tumour segmentation")
print("=" * 60)

tumor = segment_tumor(
    flair_image  = FLAIR,    # required
    t1_image     = T1W,
    t1ce_image   = T1CE,     # post-contrast T1 — most important for ET
    t2_image     = T2W,
    outdir       = OUTDIR,
)

print("Tumour sub-region volumes:")
for label, vol in tumor["volumes_mm3"].items():
    print(f"  {label:25s}: {vol:.0f} mm³")

# Use ET as DCE ROI
et_mask = (tumor["segmentation"] == 1)
print(f"Enhancing tumour mask: {et_mask.sum():,} voxels "
      f"(→ use as DCE ROI for Ktrans fitting)")


# =============================================================================
# 11.  MRI super-resolution
# =============================================================================
# Use to upscale images before segmentation for cleaner boundaries.
# Particularly useful when:
#   - T1w acquired at 1.5mm and you want Atropos at 0.75mm
#   - FLAIR at 1×1×3mm — upscale to isotropic for WMH detection
#   - DWI at 2mm — upscale to 1mm before tractography
#
# Note: apply super-resolution BEFORE N4 bias correction and segmentation,
# not after.  The model was trained on the raw input signal.

print("\n" + "=" * 60)
print("11. MRI super-resolution")
print("=" * 60)

sr = super_resolve(
    T1W,
    scale  = 2,          # 2× resolution (1mm → 0.5mm)
    outdir = OUTDIR,
)
print(f"Input spacing:  {ants.image_read(T1W).spacing[:3]}")
print(f"Output spacing: {sr['output_spacing']}")

# Typical workflow: SR → N4 → Atropos → DKT
from mri_suite.preprocessing.corrections_mri import correct_bias_field
n4_on_sr = correct_bias_field(sr["super_resolved_path"], outdir=OUTDIR)
# Then run segment_tissues(n4_on_sr["corrected_image"], ...)


# =============================================================================
# 12.  Data augmentation for training
# =============================================================================
# Generate augmented training data for fine-tuning a segmentation model.
# All spatial augmentations are applied consistently to both image and mask.
#
# Recommended augmentation scheme (Tustison et al. 2021):
#   - Noise std: 0–10% of image max (Rician / Gaussian)
#   - Histogram warp: simulates inter-scanner intensity variation
#   - Bias field simulation: simulates B1⁻ inhomogeneity
#   - Deformation field: non-linear spatial warping (most impactful)
#
# For medical imaging: 8–16 augmentations per training case is usually
# sufficient.  At 32+ the marginal benefit decreases.

print("\n" + "=" * 60)
print("12. Data augmentation")
print("=" * 60)

aug = augment_image(
    image           = T1W,
    segmentation    = tissues["seg_path"],   # warp label map consistently
    n_augmentations = 8,
    outdir          = f"{OUTDIR}/augmented/",
    seed            = 42,
    add_noise       = True,
    noise_std_range = (0.0, 0.05),     # 0–5% noise
    histogram_warp  = True,
    simulate_bias   = True,
    random_spatial  = True,
    spatial_transform_type = "deformationField",
)

print(f"Generated {aug['n_augmentations']} augmented images")
print(f"Augmented image shapes: {[a.shape for a in aug['augmented_images'][:2]]}")
print(f"Consistent segmentations: {aug['augmented_segmentations'] is not None}")


# =============================================================================
# 13.  TOF-MRA vessel segmentation
# =============================================================================
# Useful for:
#   - Cerebrovascular anatomy assessment
#   - Vessel masking before DCE analysis (exclude arterial signal)
#   - Perivascular space context (proximity to large vessels)
#   - Aneurysm / stenosis detection (as a screening aid — not diagnostic)

print("\n" + "=" * 60)
print("13. TOF-MRA vessel segmentation")
print("=" * 60)

vessels = segment_vessels(
    TOF_MRA,
    outdir  = OUTDIR,
)
print(f"Vessel volume: {vessels['vessel_volume_ml']:.3f} mL")


# =============================================================================
# 14.  Cerebellar lobule parcellation
# =============================================================================
# Cerebellar lobule volumes are relevant in:
#   - Spinocerebellar ataxia (lobule-specific atrophy patterns)
#   - Multiple system atrophy (MSA — posterior cerebellar atrophy)
#   - Friedreich's ataxia (dentate nucleus involvement)
#   - Anti-amyloid therapy trials (cerebellum often used as reference region)

print("\n" + "=" * 60)
print("14. Cerebellar lobule parcellation")
print("=" * 60)

cerebellum = segment_cerebellum(
    T1W,
    outdir = OUTDIR,
)
print("Cerebellar lobule volumes:")
for lobule, vol in sorted(cerebellum["volumes_mm3"].items()):
    print(f"  {lobule:10s}: {vol:.0f} mm³")


# =============================================================================
# 15.  Enhanced ARIA pipeline with DL brain / NAWM masks
# =============================================================================
# Replace the two weakest components of aria_analysis.py:
#   _make_brain_mask     → ANTsPyNet FLAIR brain extraction
#   _estimate_nawm_mask  → Deep Atropos WM label
# and add WMH as a pre-existing lesion prior.
#
# The WMH prior is critical in the target population (elderly, amyloid+)
# because chronic WMH burden is high and would otherwise appear as new
# ARIA-E in the FLAIR difference image.

print("\n" + "=" * 60)
print("15. Enhanced ARIA analysis with DL segmentation")
print("=" * 60)

from mri_suite.clinical.aria_analysis import ARIAAnalysis

aria = ARIAAnalysis(
    flair_fu   = FLAIR,
    swi_fu     = SWI,
    t1w        = T1W,
    outdir     = f"{OUTDIR}/aria/",
    subject_id = SUBJECT_ID,
    session_id = "FU",
)

# Replace Otsu fallbacks with DL models
dl_components = enhance_aria_analysis(
    aria_instance = aria,
    t1_image      = T1W,
    flair_image   = FLAIR,
    outdir        = f"{OUTDIR}/aria/dl/",
    run_wmh       = True,
    wmh_model     = "antsxnet",
)

print(f"DL brain mask:  {dl_components['brain_mask'].sum():,} voxels")
print(f"DL NAWM mask:   {dl_components['nawm_mask'].sum():,} voxels")
if dl_components["wmh_mask"] is not None:
    print(f"WMH prior:      {dl_components['wmh_mask'].sum():,} voxels")

# Run the ARIA analysis — now uses DL brain mask and Atropos NAWM
result = aria.run()
report = aria.write_report(result)
print(f"\nARIA report: {report}")
print(f"ARIA-E grade: {result.aria_e['grade']}")
print(f"ARIA-H grade: {result.aria_h.get('grade', 'N/A')}")


# =============================================================================
# 16.  Multi-panel visualisation
# =============================================================================

z     = ants.image_read(T1W).numpy().shape[2] // 2
t1_arr = ants.image_read(T1W).numpy()

panels = [
    ("T1w (original)",              t1_arr,                      "gray"),
    ("Brain mask",                  brain_t1["brain_mask"],      "Blues"),
    ("WM (Atropos)",                tissues["wm_mask"],          "Oranges"),
    ("WMH (ANTsXNet)",              wmh["wmh_mask"],             "Reds"),
    ("Hippocampus (DeepFLASH)",     (hippo["segmentation"] > 0), "Greens"),
    ("Cortical thickness (mm)",     thickness["thickness_map"],  "plasma"),
    ("DKT parcellation",            dkt["parcellation"],         "tab20"),
    ("Tumour segmentation",         tumor["segmentation"],       "jet"),
]

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.ravel()
for ax, (title, arr, cmap) in zip(axes, panels):
    sl = arr[:, :, z].T if arr.ndim == 3 else arr[:, :, z, 0].T
    vmax = np.percentile(sl, 99) if cmap == "gray" else None
    ax.imshow(sl, cmap=cmap, origin="lower",
              vmin=0, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.axis("off")

fig.suptitle(f"ANTsPyNet Segmentation Suite — {SUBJECT_ID}", fontsize=12)
fig.tight_layout()
fig.savefig(f"{OUTDIR}/segmentation_overview.png", dpi=150)
plt.close(fig)

print(f"\nAll outputs written to: {OUTDIR}")
print(f"Overview figure: {OUTDIR}/segmentation_overview.png")
