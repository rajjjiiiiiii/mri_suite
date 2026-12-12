"""
Example 07 — Registration, Atlas ROI Extraction, and BIDS Output
=================================================================
Spatial normalisation to template space, longitudinal registration,
atlas-based ROI statistics, and BIDS derivative output.

Pipeline stages
---------------
  1.  Register each subject's T1w to the common template (MNI152) using
       SyN deformable registration; save composite transform.
  2.  Apply the composite warp to all parameter maps (Ktrans, T1, FA, …)
       using apply_transform() with nearest-neighbour interpolation for labels.
  3.  Extract mean / std / percentile parameter values per atlas ROI across
       subjects using extract_atlas_rois().
  4.  For longitudinal studies: register follow-up T1w → baseline T1w
       per subject; apply the longitudinal warp to each session's maps.
  5.  Write all derivative NIfTIs, ROI CSVs, and JSON sidecars in BIDS
       format using BIDSWriter.

Physics background
------------------
  Image registration aligns two images by optimising a similarity metric
  (mutual information or cross-correlation) over a spatial transformation.

  SyN (Symmetric Normalisation, Avants 2008, Med Image Anal 12:26) solves:
    min_{φ₁,φ₂} ‖ I(φ₁(x)) − J(φ₂(x)) ‖² + Reg(φ₁, φ₂)
  where φ₁ and φ₂ are diffeomorphic deformation fields evolving from both
  ends of the transformation; the composite warp is φ₁⁻¹ ∘ φ₂.

  Diffeomorphic registration guarantees topology-preserving, invertible
  transforms — essential for warping binary label maps without introducing
  folding or tearing artefacts.

  Atlas ROI extraction applies the inverse warp to bring a template-space
  integer-label atlas into subject space (or equivalently warps subject maps
  into template space), then computes statistics within each label region.

  BIDS (Brain Imaging Data Structure, Gorgolewski 2016, Sci Data 3:160044)
  defines a standard directory hierarchy for neuroimaging data and
  derivatives, enabling automated tool discovery and data sharing.

Analysis notes
--------------
  - Use SyN (type_of_transform="SyN") for intra-species T1w → template;
    "Rigid" or "Affine" is sufficient for within-session map co-registration
    where tissue topology is identical.
  - For longitudinal registration, always register follow-up → baseline (not
    both sessions separately to template); this minimises interpolation errors
    in change maps.
  - apply_transform() uses linear interpolation by default; switch to
    "NearestNeighbor" when warping integer-label atlas or ROI masks.
  - Inspect the registration result visually (overlay edges on reference)
    before extracting ROI statistics; poor registration propagates systematic
    bias into all downstream analyses.
  - BIDS derivative outputs must include dataset_description.json and
    description fields per the BIDS Derivatives specification (v1.4+).
"""

import json
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mri_suite.registration.registration import (
    register_to_template,
    register_longitudinal,
    apply_transform,
    extract_atlas_rois,
    warp_maps,
)
from mri_suite.io.bids_output import BIDSWriter, BIDS_SUFFIX_MAP

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

TEMPLATE    = "data/MNI152_T1_1mm.nii.gz"    # standard space template
ATLAS       = "data/Hammers_n30_MNI152.nii.gz" # integer-label atlas
T1W_BL      = "data/sub01_ses-BL_T1w.nii.gz"  # subject T1w (baseline)
T1W_FU      = "data/sub01_ses-FU_T1w.nii.gz"  # subject T1w (follow-up)
BRAIN_MASK  = "data/sub01_brain_mask.nii.gz"
OUTDIR_REG  = "./registered/"
OUTDIR_LONG = "./longitudinal/"
BIDS_ROOT   = "./bids/"
SUBJECT_ID  = "01"

# Hammers atlas labels (subset for illustration)
ATLAS_LABELS = {
    1:  "frontal_lobe_L",
    2:  "frontal_lobe_R",
    3:  "temporal_lobe_L",
    4:  "temporal_lobe_R",
    5:  "occipital_lobe_L",
    6:  "occipital_lobe_R",
    7:  "hippocampus_L",
    8:  "hippocampus_R",
    9:  "caudate_L",
    10: "caudate_R",
    11: "white_matter_L",
    12: "white_matter_R",
}


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Register T1w to MNI template (SyN deformable)
# ─────────────────────────────────────────────────────────────────────────────
# SyN is the gold-standard for brain normalisation.  Runtime: ~5–15 min.
# For body imaging, use 'Affine' (rigid + scaling, no deformation).
# The resulting transform is saved as a .h5 file and reused for all maps.

print("Registering T1w → MNI152 (SyN) …")
reg_result = register_to_template(
    moving_image       = T1W_BL,
    template           = TEMPLATE,
    outdir             = OUTDIR_REG,
    subject_id         = SUBJECT_ID,
    space_label        = "MNI152",
    type_of_transform  = "SyN",       # deformable; use 'Affine' for body
    moving_mask        = BRAIN_MASK,  # brain mask improves SyN robustness
    verbose            = True,
)

print(f"\nRegistration outputs:")
print(f"  Warped image:         {reg_result['warped_image']}")
print(f"  Forward transform:    {reg_result['composite_transform']}")
print(f"  Inverse transform:    {reg_result['inverse_transform']}")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Apply pre-computed warp to parameter maps
# ─────────────────────────────────────────────────────────────────────────────
# After registration, warp each parameter map into MNI space using the
# transform computed above.  This is fast (~seconds per map).

parameter_maps = {
    "data/sub01_T1map.nii.gz":  "T1map",
    "data/sub01_T2map.nii.gz":  "T2map",
    "data/sub01_FAmap.nii.gz":  "FAmap",
    "data/sub01_Ktmap.nii.gz":  "Ktmap",
    "data/sub01_vemap.nii.gz":  "vemap",
    "data/sub01_CBFmap.nii.gz": "CBFmap",
}

warped_paths = {}
for img_path, suffix in parameter_maps.items():
    # Use linear interpolation for continuous maps.
    # For label/mask images use interpolation="nearestNeighbor".
    out_path = apply_transform(
        image         = img_path,
        transform     = reg_result["composite_transform"],
        reference     = TEMPLATE,
        outdir        = OUTDIR_REG,
        interpolation = "linear",
        subject_id    = SUBJECT_ID,
        suffix        = f"_{suffix}",
    )
    warped_paths[suffix] = out_path
    print(f"Warped {suffix} → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Extract atlas ROI statistics
# ─────────────────────────────────────────────────────────────────────────────
# With maps in MNI space, extract mean/median/std within atlas regions.
# Returns a dict {roi_name: mean_value}.

print("\nExtracting atlas ROI statistics …")
roi_results = {}

for suffix, warped_path in warped_paths.items():
    roi_vals = extract_atlas_rois(
        param_map    = warped_path,
        atlas        = ATLAS,
        atlas_labels = ATLAS_LABELS,
        stat         = "mean",     # or 'median', 'std', 'p05', 'p95'
    )
    roi_results[suffix] = roi_vals
    print(f"\n  {suffix}:")
    for roi, val in roi_vals.items():
        if not np.isnan(val):
            print(f"    {roi:25s}: {val:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Save ROI summary to CSV
# ─────────────────────────────────────────────────────────────────────────────

rows = []
for suffix, rois in roi_results.items():
    for roi, val in rois.items():
        rows.append({
            "subject":   f"sub-{SUBJECT_ID}",
            "session":   "BL",
            "parameter": suffix,
            "roi":       roi,
            "mean":      val,
        })

df = pd.DataFrame(rows)
df.to_csv(f"{OUTDIR_REG}/roi_summary.csv", index=False)
print(f"\nROI summary saved: {OUTDIR_REG}/roi_summary.csv")
print(df.pivot(index="roi", columns="parameter", values="mean").to_string())


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Longitudinal registration (baseline → follow-up)
# ─────────────────────────────────────────────────────────────────────────────
# Registers the follow-up T1w to the baseline T1w for voxel-wise comparison.
# Uses Rigid by default (positioning differences only).
# After registration, subtract maps directly for change maps.

print("\nLongitudinal registration: follow-up → baseline …")
long_result = register_longitudinal(
    baseline_image    = T1W_BL,
    followup_image    = T1W_FU,
    outdir            = OUTDIR_LONG,
    subject_id        = SUBJECT_ID,
    timepoint_labels  = ("BL", "FU"),
    type_of_transform = "Rigid",
)

print(f"\nLongitudinal outputs:")
print(f"  Registered FU:  {long_result['registered_followup']}")
print(f"  Difference map: {long_result['difference_map']}")

# Apply the longitudinal transform to parameter maps from both timepoints
fu_params = {
    "data/sub01_ses-FU_T1map.nii.gz": "T1map",
    "data/sub01_ses-FU_Ktmap.nii.gz": "Ktmap",
}
for img_path, suffix in fu_params.items():
    apply_transform(
        image         = img_path,
        transform     = long_result["transform"],
        reference     = T1W_BL,          # baseline is the reference space
        outdir        = OUTDIR_LONG,
        subject_id    = SUBJECT_ID,
        suffix        = f"_ses-FU_{suffix}_reg-to-BL",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Multi-subject normalisation loop
# ─────────────────────────────────────────────────────────────────────────────
# In practice, run registration for every subject and store transforms.

subjects = [
    ("01", "data/sub01_ses-BL_T1w.nii.gz"),
    ("02", "data/sub02_ses-BL_T1w.nii.gz"),
    ("03", "data/sub03_ses-BL_T1w.nii.gz"),
]

transforms = {}
for sub_id, t1w_path in subjects:
    print(f"\nRegistering sub-{sub_id} …")
    r = register_to_template(
        moving_image      = t1w_path,
        template          = TEMPLATE,
        outdir            = f"./registered/sub-{sub_id}/",
        subject_id        = sub_id,
        space_label       = "MNI152",
        type_of_transform = "SyN",
    )
    transforms[sub_id] = r["composite_transform"]

    # Warp Ktrans map for this subject
    apply_transform(
        image      = f"data/sub{sub_id}_Ktmap.nii.gz",
        transform  = r["composite_transform"],
        reference  = TEMPLATE,
        outdir     = f"./registered/sub-{sub_id}/",
        subject_id = sub_id,
        suffix     = "_Ktmap_MNI",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 7.  BIDS-compliant output
# ─────────────────────────────────────────────────────────────────────────────

print("\nWriting BIDS derivative outputs …")
writer = BIDSWriter(BIDS_ROOT, pipeline_name="mri-suite")

# Write dataset description
writer.write_dataset_description(
    name    = "Multi-modal Quantitative MRI Study",
    authors = ["Raji, A.", "Collaborator, B."],
)

# Write all warped parameter maps with BIDS filenames for sub-01
import ants
for suffix, warped_path in warped_paths.items():
    arr = ants.image_read(warped_path).numpy()
    im  = ants.image_read(warped_path)
    sp  = tuple(im.spacing[:3])
    or_ = tuple(im.origin[:3])

    p = writer.write_map(
        arr        = arr,
        spacing    = sp,
        origin     = or_,
        subject_id = SUBJECT_ID,
        session_id = "BL",
        suffix     = suffix,
        space      = "MNI152",
        desc       = "SyN",
        meta       = {
            "Units":             "ms or fraction or min-1",
            "SpatialReference":  TEMPLATE,
            "RegistrationMethod": "ANTs SyN",
        },
    )
    print(f"  BIDS: {p.name}")

# Check BIDS directory structure
import os
for root, dirs, files in os.walk(BIDS_ROOT):
    level = root.replace(BIDS_ROOT, "").count(os.sep)
    indent = "  " * level
    print(f"{indent}{os.path.basename(root)}/")
    for f in sorted(files)[:5]:
        print(f"{indent}  {f}")
    if len(files) > 5:
        print(f"{indent}  ... ({len(files)-5} more)")

print(f"\nAll outputs: {OUTDIR_REG}, {OUTDIR_LONG}, {BIDS_ROOT}")
