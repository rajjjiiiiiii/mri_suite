"""
Example 13 — Atlas Registration and ROI Extraction
====================================================
Full atlas-based ROI extraction pipeline using AtlasRegistration.

Pipeline stages
---------------
  1.  Register subject T1w → template using SyN deformable registration;
       save composite transform and inverse.
  2.  Warp all parameter maps (T1, FA, Ktrans, CBF) into template space
       using the forward composite transform.
  3.  Extract multi-stat ROI table — mean / std / p05 / p95 per ROI × param.
  4.  Merge bilateral L / R ROI pairs into bilateral means.
  5.  Save ROI table to CSV and push into QuantSummary for cohort aggregation.
  6.  (Optional) Warp atlas back to subject space via inverse transform for QC.

Physics background
------------------
  Atlas-based ROI extraction relies on image registration to establish spatial
  correspondence between the subject and a standard template space.

  SyN diffeomorphic registration (Avants 2008, Med Image Anal 12:26) optimises:
    min_{φ} ρ(I ∘ φ, J) + λ ‖∇φ‖²
  where ρ is cross-correlation and φ is a time-varying velocity field.
  The composite transform φ maps subject voxels to template voxels; the inverse
  φ⁻¹ maps template atlas labels back to subject space.

  Label propagation via the inverse warp brings the template-space integer
  atlas into subject space without re-running registration, preserving topology
  of parcellation boundaries.

  ROI statistics exploit the atlas segmentation mask Mₖ for region k:
    mean_k = (Σ_{x ∈ Mₖ} P(x)) / |Mₖ|
  where P is any quantitative parameter map.  Percentile statistics (p05, p95)
  are robust to partial-volume voxels at ROI boundaries.

  Label atlas design:
  - Hammers n30: anatomical parcellation from 30 subjects; good for hippocampus,
    lobes, and sub-cortical structures.
  - JHU WM tracts: diffusion-based atlas; tracts derived from DTI tractography.
  - D99 / DSURQE: non-human primate and rodent cytoarchitectonic atlases.

Analysis notes
--------------
  - Inspect registration quality visually (edge overlay or checkerboard) before
    extracting ROI statistics; poor alignment systematically biases all ROIs.
  - Use nearest-neighbour interpolation when warping integer-label atlas maps
    to avoid fractional label values at parcel boundaries.
  - Bilateral merging (merge_bilateral()) reduces the number of tests and
    improves power in symmetric-disease analyses; keep L/R separate only when
    hemispheric asymmetry is the research question.
  - Warp the atlas to subject space (inverse warp) for per-subject QC; this
    lets you visualise which voxels contributed to each ROI estimate.
  - For multi-session studies, register each session's T1w → baseline T1w
    first; apply the longitudinal warp before the template warp.

Supported atlases
-----------------
  Human   : Hammers_n30 (83 regions), DKT (31 gyri), JHU WM (48 tracts)
  NHP     : D99 v2.0 (158 areas), CHARM L1 (6 major divisions)
  Rodent  : Waxholm Space v4 rat (76 regions), DSURQE mouse (582 regions)

Download guidance is available from AtlasManager:

    from mri_suite.registration.atlas_registration import AtlasManager
    AtlasManager().print_download_guide()
"""

import logging
import os
import numpy as np
import ants

from mri_suite.registration.atlas_registration import (
    AtlasRegistration,
    AtlasManager,
    extract_roi_table,
    merge_bilateral,
    save_roi_table,
    atlas_roi_to_summary,
    HAMMERS_N30_LABELS,
    JHU_WM_LABELS,
)
from mri_suite.clinical.study_summary import QuantSummary

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths — replace with real files before running
# ─────────────────────────────────────────────────────────────────────────────

TEMPLATE     = "data/MNI152_T1_1mm.nii.gz"          # template image
ATLAS        = "data/Hammers_n30_MNI152.nii.gz"     # integer-label atlas
WM_ATLAS     = "data/JHU_WM_MNI152.nii.gz"         # optional WM tract atlas
T1W          = "data/sub01_ses-BL_T1w.nii.gz"
BRAIN_MASK   = "data/sub01_ses-BL_brain_mask.nii.gz"
OUTDIR       = "./atlas_reg/"
SUBJECT_ID   = "sub01"
SESSION_ID   = "BL"

# Parameter maps to warp into template space
PARAM_MAPS = {
    "T1map":  "data/sub01_ses-BL_T1map.nii.gz",
    "T2map":  "data/sub01_ses-BL_T2map.nii.gz",
    "FA":     "data/sub01_ses-BL_FAmap.nii.gz",
    "MD":     "data/sub01_ses-BL_MDmap.nii.gz",
    "Kt":     "data/sub01_ses-BL_Ktmap.nii.gz",
    "CBF":    "data/sub01_ses-BL_CBFmap.nii.gz",
}


# ─────────────────────────────────────────────────────────────────────────────
# 0. Atlas download guidance
# ─────────────────────────────────────────────────────────────────────────────

mgr = AtlasManager(cache_dir="data/atlases/")
print("Supported atlases and download URLs:")
mgr.print_download_guide()


# ─────────────────────────────────────────────────────────────────────────────
# 1. Initialise AtlasRegistration
# ─────────────────────────────────────────────────────────────────────────────

ar = AtlasRegistration(
    subject_id  = SUBJECT_ID,
    session_id  = SESSION_ID,
    t1w         = T1W,
    template    = TEMPLATE,
    atlas       = ATLAS,
    atlas_labels= HAMMERS_N30_LABELS,   # 83 regions
    outdir      = OUTDIR,
    species     = "human",
)
print(f"\n{ar!r}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Register T1w → MNI152 (run once; transform reused for all maps)
# ─────────────────────────────────────────────────────────────────────────────
# SyN is gold-standard (~5–15 min on CPU for a 1mm brain image).
# Use type_of_transform='Affine' for a quick test run or body imaging.

print("\nRegistering T1w → MNI152 (SyN) ...")
reg = ar.register(
    type_of_transform = "SyN",
    moving_mask       = BRAIN_MASK,    # improves accuracy, especially for SyN
    verbose           = False,
)
print(f"  Warped T1w:      {os.path.basename(reg['warped_image'])}")
print(f"  Forward warp:    {os.path.basename(reg['composite_transform'])}")
print(f"  Inverse warp:    {os.path.basename(reg['inverse_transform'])}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Warp parameter maps into MNI152 space
# ─────────────────────────────────────────────────────────────────────────────
# Linear interpolation for continuous maps.
# Use interpolation='nearestNeighbor' for label images.

print("\nWarping parameter maps into MNI152 space ...")
warped = ar.warp_param_maps(PARAM_MAPS, interpolation="linear")
for name, path in warped.items():
    print(f"  {name:8s} → {os.path.basename(path)}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Extract atlas ROI table (all params × all ROIs × all stats)
# ─────────────────────────────────────────────────────────────────────────────

print("\nExtracting Hammers_n30 ROI statistics ...")
rows = ar.extract_roi_table(
    stats       = ["mean", "median", "std", "p05", "p95", "n_voxels"],
    min_voxels  = 10,    # skip ROIs with <10 finite voxels
)
print(f"  {len(rows)} rows extracted  "
      f"({len(PARAM_MAPS)} params × {len(set(r['roi'] for r in rows))} ROIs)")

# Print a quick per-ROI summary for T1map
t1_rows = [r for r in rows if r["param"] == "T1map"]
print(f"\n  T1map ROI means (top 10 by n_voxels):")
for r in sorted(t1_rows, key=lambda x: -x.get("n_voxels", 0))[:10]:
    print(f"    {r['roi']:35s}: {r['mean']:8.1f} ms  "
          f"±{r['std']:6.1f}  n={r['n_voxels']}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Merge bilateral L/R ROI pairs
# ─────────────────────────────────────────────────────────────────────────────
# Hammers ROIs end in _L / _R — merge into single bilateral mean
# weighted by n_voxels.

rows_bi = ar.merge_bilateral(rows, suffixes=("_L", "_R"))
n_bi = len(set(r["roi"] for r in rows_bi if "_L" not in r["roi"] and "_R" not in r["roi"]))
print(f"\nBilateral merge: {len(set(r['roi'] for r in rows))} → "
      f"{len(set(r['roi'] for r in rows_bi))} unique ROIs")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Save to CSV
# ─────────────────────────────────────────────────────────────────────────────

csv_path = ar.save_roi_table(rows_bi)
print(f"\nROI table saved: {csv_path}")
print(f"  Columns: subject_id, session_id, param, roi, n_voxels, "
      f"mean, median, std, p05, p95")


# ─────────────────────────────────────────────────────────────────────────────
# 7. White matter tract analysis (JHU atlas) — separate atlas, same warp
# ─────────────────────────────────────────────────────────────────────────────
# Any atlas already in template space can be used without re-registering.

print("\nExtracting JHU white matter tract statistics (FA, MD) ...")
wm_rows = extract_roi_table(
    param_maps   = {k: warped[k] for k in ["FA", "MD"] if k in warped},
    atlas        = WM_ATLAS,
    atlas_labels = JHU_WM_LABELS,
    stats        = ["mean", "std"],
    subject_id   = SUBJECT_ID,
    session_id   = SESSION_ID,
)
wm_csv = save_roi_table(wm_rows, os.path.join(OUTDIR, "sub01_BL_JHU_WM.csv"))
print(f"  JHU WM ROI table: {wm_csv}  ({len(wm_rows)} rows)")


# ─────────────────────────────────────────────────────────────────────────────
# 8. Warp atlas back to subject space (QC)
# ─────────────────────────────────────────────────────────────────────────────
# Inverse-warp the Hammers atlas into native T1w space.
# Use 'nearestNeighbor' to preserve integer labels.
# Overlay on T1w to visually verify registration quality.

print("\nWarping atlas → subject (native) space for QC ...")
native_atlas = ar.warp_atlas_to_subject(reference=T1W)
print(f"  Atlas in subject space: {os.path.basename(native_atlas)}")
print("  Overlay on T1w in ITK-SNAP / FSLeyes to verify registration.")


# ─────────────────────────────────────────────────────────────────────────────
# 9. Push atlas ROI means into QuantSummary for multi-subject ICC / CoV
# ─────────────────────────────────────────────────────────────────────────────

summary = QuantSummary()

# Bulk-add all parameters from the Hammers ROI table
for param_name in PARAM_MAPS:
    param_rows = [r for r in rows_bi if r["param"] == param_name]
    atlas_roi_to_summary(param_rows, summary, param=param_name, stat="mean")

print(f"\nQuantSummary: {repr(summary)}")

# Compute reproducibility metrics (requires multiple sessions)
# For this example we only have one session so ICC is not meaningful.
# In a full study with BL + W8:
#   icc = summary.compute_icc("T1map")
#   print(f"T1map ICC(2,1): {icc['icc']:.3f} ({icc['interpretation']})")

summary_csv = summary.write(os.path.join(OUTDIR, "atlas_study_summary.csv"))
print(f"QuantSummary CSV: {summary_csv}")


# ─────────────────────────────────────────────────────────────────────────────
# 10. Multi-subject loop skeleton
# ─────────────────────────────────────────────────────────────────────────────

subjects = [
    ("sub01", "BL", "data/sub01_ses-BL_T1w.nii.gz"),
    ("sub02", "BL", "data/sub02_ses-BL_T1w.nii.gz"),
    ("sub03", "BL", "data/sub03_ses-BL_T1w.nii.gz"),
]

all_rows = []
for sub_id, sess_id, t1w_path in subjects:
    print(f"\n--- {sub_id} {sess_id} ---")
    ar_sub = AtlasRegistration(
        subject_id  = sub_id,
        session_id  = sess_id,
        t1w         = t1w_path,
        template    = TEMPLATE,
        atlas       = ATLAS,
        atlas_labels= HAMMERS_N30_LABELS,
        outdir      = os.path.join(OUTDIR, sub_id),
        species     = "human",
    )
    # Run the full pipeline in one call
    result = ar_sub.run(
        param_maps        = {k: v.replace("sub01", sub_id)
                              for k, v in PARAM_MAPS.items()},
        type_of_transform = "SyN",
        moving_mask       = f"data/{sub_id}_ses-{sess_id}_brain_mask.nii.gz",
        stats             = ["mean", "std"],
        bilateral         = True,
        save_csv          = True,
    )
    all_rows.extend(result["roi_rows_bilateral"])
    print(f"  {len(result['roi_rows_bilateral'])} bilateral ROI rows")

# Save combined multi-subject table
combined_csv = save_roi_table(all_rows, os.path.join(OUTDIR, "cohort_roi_table.csv"))
print(f"\nCohort ROI table: {combined_csv}  ({len(all_rows)} total rows)")
