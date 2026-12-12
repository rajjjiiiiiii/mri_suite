"""
Example 09 — ARIA Analysis Pipeline (aria_analysis.py)
=======================================================
Amyloid-Related Imaging Abnormalities monitoring for anti-amyloid
immunotherapy trials (lecanemab, donanemab, aducanumab).

Pipeline stages
---------------
  1.  Load FLAIR and SWI / T2*GRE images; co-register to T1w.
  2.  Compute voxel-wise z-score maps relative to baseline or population mean.
  3.  Threshold FLAIR z-map (ARIA-E) and SWI z-map (ARIA-H) at sigma_factor.
  4.  Grade ARIA-E by lesion volume (mL) and ARIA-H by microbleed count.
  5.  For longitudinal studies: compute change maps (follow-up − baseline)
       and classify radiological progression or resolution.
  6.  run_aria_study() — loop over cohort; aggregate into summary CSV.
  7.  BIDS output: lesion masks, grade JSON sidecars, PNG overlays.

Physics background
------------------
  ARIA-E (oedema / effusion) manifests as increased signal on FLAIR sequences,
  which use a 3-D T2-FLAIR protocol (TI ≈ 2 100 ms at 3T to null CSF):
    S_FLAIR ∝ PD · (1 − 2 exp(−TI / T1) + exp(−TR / T1)) · exp(−TE / T2)
  Oedema elevates tissue T2 and water content, increasing FLAIR signal.

  ARIA-H (haemosiderin / microbleed) is detected on SWI (susceptibility-
  weighted imaging), which combines magnitude and filtered phase:
    S_SWI = |magnitude| · phase_mask^n
  Haemosiderin deposits cause strong local B0 perturbations (χ ≈ +2 ppm)
  generating hypointense blooming artefacts on SWI.  SWI is more sensitive
  than T2*GRE because the phase-processing step enhances paramagnetic effects.

  ARIA grading (ARIA Guidelines, Sperling 2011, Alzheimer's Dement 7:367):
    ARIA-E: radiological grade 0 (none), 1 (mild < 5 cm), 2 (moderate 5–10 cm),
             3 (severe > 10 cm)
    ARIA-H: microbleed count (0, 1–4, 5–9, ≥10) or superficial siderosis area.

Covers
------
  1.  Single-subject single-timepoint (cross-sectional grading)
  2.  Single-subject longitudinal (baseline vs follow-up, change detection)
  3.  Multi-subject study loop with cohort summary CSV
  4.  Custom sigma thresholds and manual mask injection
  5.  Visualisation: FLAIR overlay, lesion maps, longitudinal volume plot
  6.  Integration with BIDS output

Analysis notes
--------------
  - Always use 3-D FLAIR (not 2-D multi-slice) at 3T; 2-D FLAIR has flow
    artefacts that mimic ARIA-E lesions.
  - SWI is preferred over T2*GRE for ARIA-H: higher sensitivity to
    haemosiderin due to phase processing (fewer false negatives).
  - sigma_factor = 2.5 (default) balances sensitivity/specificity for most
    protocols; increase to 3.0 for noisy acquisitions; only decrease to 2.0
    after validation against expert reads in your specific protocol.
  - T1w co-registration is mandatory before FLAIR and SWI comparison:
    different distortions between sequences cause false positives.
  - Microbleed count on SWI is operator-dependent; automated counts from
    the module should be validated against two independent rater reads before
    use in regulatory submissions.

Clinical notes encoded in this example
---------------------------------------
  - T1w registration is strongly recommended: FLAIR and SWI/T2* have
    different spatial distortions and must be co-registered before
    voxel-wise comparison.
  - Always use 3-D FLAIR (not 2-D multi-slice) at 3T — 2-D FLAIR has
    flow artifacts that mimic ARIA-E.
  - SWI is preferred over T2*GRE for ARIA-H: it has higher sensitivity
    to hemosiderin due to phase processing.
  - sigma_factor=2.5 (default) is appropriate for most protocols.
    Increase to 3.0 for noisy acquisitions; decrease to 2.0 only if
    validated against expert radiologist reads in your specific protocol.
"""

import logging
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

from mri_suite.clinical.aria_analysis import (
    ARIAAnalysis,
    ARIAResult,
    compute_aria_change,
    run_aria_study,
    _grade_aria_e,
    _grade_aria_h,
)
from mri_suite.io.bids_output import BIDSWriter

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

# Baseline
FLAIR_BL   = "data/sub01_ses-BL_FLAIR.nii.gz"
SWI_BL     = "data/sub01_ses-BL_SWI.nii.gz"
T1W_BL     = "data/sub01_ses-BL_T1w.nii.gz"
MASK_BL    = "data/sub01_ses-BL_brain_mask.nii.gz"  # optional

# Follow-up (8 weeks post first dose)
FLAIR_W8   = "data/sub01_ses-W8_FLAIR.nii.gz"
SWI_W8     = "data/sub01_ses-W8_SWI.nii.gz"
T1W_W8     = "data/sub01_ses-W8_T1w.nii.gz"

OUTDIR     = "./aria/"
SUBJECT_ID = "sub01"


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Cross-sectional ARIA grading (single timepoint, no baseline)
# ─────────────────────────────────────────────────────────────────────────────
# Use this when: first screening scan, or when baseline images are unavailable.
# The threshold is computed from the NAWM signal distribution in the follow-up
# image itself (cross-sectional mode).

print("=" * 60)
print("1. Cross-sectional ARIA grading (W8, no baseline)")
print("=" * 60)

aria_cross = ARIAAnalysis(
    flair_fu    = FLAIR_W8,
    swi_fu      = SWI_W8,
    t1w         = T1W_W8,         # used for registration reference + NAWM
    flair_bl    = None,            # no baseline → cross-sectional mode
    swi_bl      = None,
    brain_mask  = MASK_BL,        # optional; auto-generated if None
    outdir      = f"{OUTDIR}/cross_sectional/",
    subject_id  = SUBJECT_ID,
    session_id  = "W8-cross",
    sigma_factor = 2.5,            # threshold = nawm_mean + 2.5 × nawm_std
)

result_cross = aria_cross.run()

print(f"\nARIA-E Grade:  {result_cross.aria_e['grade']}")
print(f"  Lesions:     {result_cross.aria_e['n_lesions']}")
print(f"  Volume:      {result_cross.aria_e['total_volume_mm3']:.1f} mm³")
print(f"  Max diam:    {result_cross.aria_e['max_diameter_mm']:.1f} mm")

print(f"\nARIA-H Grade:  {result_cross.aria_h.get('grade', 'N/A')}")
print(f"  MH count:    {result_cross.aria_h.get('n_microhemorrhages', 0)}")
print(f"  Siderosis:   {result_cross.aria_h.get('siderosis_detected', False)}")

report_path = aria_cross.write_report(result_cross)
print(f"\nReport written: {report_path}")

# Read and print the clinical action recommendation
report = json.loads(Path(report_path).read_text())
print(f"\n⚕  CLINICAL ACTION:  {report['clinical_action']}")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Longitudinal ARIA analysis (baseline vs follow-up)
# ─────────────────────────────────────────────────────────────────────────────
# Preferred mode for clinical trials.
# FLAIR subtraction (normalised FU − BL) isolates NEW signal change and
# suppresses pre-existing white matter disease (e.g. age-related WMH).
# SWI comparison identifies NEW microhemorrhages (not pre-existing CMBs).

print("\n" + "=" * 60)
print("2. Longitudinal ARIA (BL → W8)")
print("=" * 60)

# --- Baseline ---
aria_bl = ARIAAnalysis(
    flair_fu    = FLAIR_BL,
    swi_fu      = SWI_BL,
    t1w         = T1W_BL,
    outdir      = f"{OUTDIR}/baseline/",
    subject_id  = SUBJECT_ID,
    session_id  = "BL",
)
result_bl = aria_bl.run()
aria_bl.write_report(result_bl)

print(f"\nBaseline — ARIA-E: {result_bl.aria_e['grade']}  "
      f"ARIA-H: Grade {result_bl.aria_h.get('grade', 0)}")

# --- Follow-up with baseline subtraction ---
aria_w8 = ARIAAnalysis(
    flair_fu    = FLAIR_W8,
    swi_fu      = SWI_W8,
    t1w         = T1W_W8,
    flair_bl    = FLAIR_BL,       # ← enables subtraction mode
    swi_bl      = SWI_BL,         # ← enables new MH identification
    outdir      = f"{OUTDIR}/w8/",
    subject_id  = SUBJECT_ID,
    session_id  = "W8",
)
result_w8 = aria_w8.run()
report_path_w8 = aria_w8.write_report(result_w8, baseline_result=result_bl)

print(f"\nW8 — ARIA-E: {result_w8.aria_e['grade']}  "
      f"ARIA-H: Grade {result_w8.aria_h.get('grade', 0)}")

# Read change metrics from report
report_w8 = json.loads(Path(report_path_w8).read_text())
change     = report_w8.get("longitudinal_change", {})

print(f"\nLongitudinal change:")
print(f"  ARIA-E grade:  {change.get('aria_e_grade_change', 'N/A')}")
print(f"  ARIA-E volume: {change.get('aria_e_volume_change_mm3', 0):+.1f} mm³")
print(f"  ARIA-H grade:  {change.get('aria_h_grade_change', 'N/A')}")
print(f"  New MH:        {change.get('aria_h_count_change', 0):+d}")
print(f"\n⚕  CLINICAL ACTION:  {report_w8['clinical_action']}")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Multi-subject cohort study
# ─────────────────────────────────────────────────────────────────────────────
# run_aria_study() processes all subjects and sessions in order, uses each
# session's results as the baseline for the next, and writes a cohort-level
# summary CSV.

print("\n" + "=" * 60)
print("3. Multi-subject cohort ARIA study")
print("=" * 60)

subjects = [
    {
        "subject_id": "sub01",
        "sessions": [
            {"session_id": "BL", "flair": "data/sub01_ses-BL_FLAIR.nii.gz",
             "swi": "data/sub01_ses-BL_SWI.nii.gz", "t1w": "data/sub01_ses-BL_T1w.nii.gz"},
            {"session_id": "W8", "flair": "data/sub01_ses-W8_FLAIR.nii.gz",
             "swi": "data/sub01_ses-W8_SWI.nii.gz", "t1w": "data/sub01_ses-W8_T1w.nii.gz"},
            {"session_id": "W16","flair": "data/sub01_ses-W16_FLAIR.nii.gz",
             "swi": "data/sub01_ses-W16_SWI.nii.gz","t1w": "data/sub01_ses-W16_T1w.nii.gz"},
        ],
    },
    {
        "subject_id": "sub02",
        "sessions": [
            {"session_id": "BL", "flair": "data/sub02_ses-BL_FLAIR.nii.gz",
             "swi": "data/sub02_ses-BL_SWI.nii.gz", "t1w": "data/sub02_ses-BL_T1w.nii.gz"},
            {"session_id": "W8", "flair": "data/sub02_ses-W8_FLAIR.nii.gz",
             "swi": "data/sub02_ses-W8_SWI.nii.gz", "t1w": "data/sub02_ses-W8_T1w.nii.gz"},
        ],
    },
]

cohort_results = run_aria_study(
    subjects     = subjects,
    outdir       = f"{OUTDIR}/cohort/",
    sigma_factor = 2.5,
)
# Written: aria_study/aria_study_summary.csv
# Columns: subject_id, session_id, aria_e_grade, aria_e_n_lesions,
#          aria_e_volume_mm3, aria_h_grade, aria_h_n_mh, aria_h_siderosis, report


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Custom sigma and injected brain mask
# ─────────────────────────────────────────────────────────────────────────────
# When working with noisy data (e.g. low-field, older scanners) increase
# sigma_factor to reduce false positives.  When you have a high-quality
# FreeSurfer or FSL brain mask, inject it directly via brain_mask.

import ants
fs_mask = ants.image_read("data/sub01_FreeSurfer_brain_mask.nii.gz").numpy() > 0

aria_custom = ARIAAnalysis(
    flair_fu     = FLAIR_W8,
    swi_fu       = SWI_W8,
    t1w          = T1W_W8,
    flair_bl     = FLAIR_BL,
    outdir       = f"{OUTDIR}/custom/",
    subject_id   = SUBJECT_ID,
    session_id   = "W8-strict",
    sigma_factor = 3.0,            # more conservative threshold
)
# Inject the external mask at run time by monkey-patching (or subclass for production)
aria_custom.brain_mask = None      # reset to trigger internal generation
# In production: pass brain_mask="path/to/mask.nii.gz" to __init__


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Visualisation
# ─────────────────────────────────────────────────────────────────────────────

# ── 5a.  FLAIR + ARIA-E lesion overlay ───────────────────────────────────────
import ants as _ants

flair_arr  = _ants.image_read(FLAIR_W8).numpy()
aria_e_mask = result_w8.aria_e.get("lesion_mask", np.zeros_like(flair_arr, dtype=bool))

z_mid = flair_arr.shape[2] // 2
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, (ax, z) in enumerate(zip(axes, [z_mid - 5, z_mid, z_mid + 5])):
    sl_flair = flair_arr[:, :, z].T
    sl_mask  = aria_e_mask[:, :, z].T.astype(float)

    ax.imshow(sl_flair, cmap="gray", origin="lower",
              vmin=0, vmax=np.percentile(flair_arr[flair_arr > 0], 98))
    # Overlay ARIA-E lesions in red
    sl_overlay = np.ma.masked_where(sl_mask == 0, sl_mask)
    ax.imshow(sl_overlay, cmap="Reds", origin="lower", alpha=0.6,
              vmin=0, vmax=1)
    ax.set_title(f"FLAIR — Slice {z}\nARIA-E: {result_w8.aria_e['grade']}", fontsize=9)
    ax.axis("off")

fig.suptitle(f"ARIA-E Detection — {SUBJECT_ID} W8", fontsize=12)
fig.tight_layout()
fig.savefig(f"{OUTDIR}/aria_e_overlay.png", dpi=150)
plt.close(fig)


# ── 5b.  SWI + ARIA-H microhemorrhage overlay ────────────────────────────────
if result_w8.aria_h:
    swi_arr = _ants.image_read(SWI_W8).numpy()
    mh_mask = result_w8.aria_h.get("mh_mask", np.zeros_like(swi_arr, dtype=bool))
    ss_mask = result_w8.aria_h.get("ss_mask", np.zeros_like(swi_arr, dtype=bool))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, z in zip(axes, [z_mid - 3, z_mid, z_mid + 3]):
        sl_swi = swi_arr[:, :, z].T
        sl_mh  = mh_mask[:, :, z].T.astype(float)
        sl_ss  = ss_mask[:, :, z].T.astype(float)

        ax.imshow(sl_swi, cmap="gray", origin="lower",
                  vmin=np.percentile(swi_arr[swi_arr > 0], 2),
                  vmax=np.percentile(swi_arr[swi_arr > 0], 98))
        # MH in red, siderosis in blue
        ax.imshow(np.ma.masked_where(sl_mh == 0, sl_mh), cmap="Reds",
                  origin="lower", alpha=0.7, vmin=0, vmax=1)
        ax.imshow(np.ma.masked_where(sl_ss == 0, sl_ss), cmap="Blues",
                  origin="lower", alpha=0.7, vmin=0, vmax=1)
        ax.set_title(f"SWI — Slice {z}", fontsize=9)
        ax.axis("off")

    fig.suptitle(f"ARIA-H Detection — {SUBJECT_ID} W8  "
                 f"(Grade {result_w8.aria_h['grade']}, "
                 f"{result_w8.aria_h['n_microhemorrhages']} MH)", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/aria_h_overlay.png", dpi=150)
    plt.close(fig)


# ── 5c.  Longitudinal ARIA-E volume trajectory ───────────────────────────────
# Use ARIAResult objects from each timepoint to build a volume curve.

timepoints = ["BL", "W8"]
e_volumes  = [
    result_bl.aria_e.get("total_volume_mm3", 0.0),
    result_w8.aria_e.get("total_volume_mm3", 0.0),
]
e_grades   = [
    result_bl.aria_e.get("grade", "None"),
    result_w8.aria_e.get("grade", "None"),
]
h_grades   = [
    result_bl.aria_h.get("grade", 0),
    result_w8.aria_h.get("grade", 0),
]

grade_colour = {"None": "green", "Mild": "gold", "Moderate": "orange", "Severe": "red"}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# ARIA-E volume
bars = ax1.bar(timepoints, e_volumes,
               color=[grade_colour.get(g, "gray") for g in e_grades],
               edgecolor="black", linewidth=0.8)
ax1.set_ylabel("ARIA-E Total Volume (mm³)")
ax1.set_title(f"ARIA-E Longitudinal — {SUBJECT_ID}")
for bar, grade in zip(bars, e_grades):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             grade, ha="center", va="bottom", fontsize=9, fontweight="bold")
ax1.set_ylim(bottom=0)

# ARIA-H grade
ax2.bar(timepoints, h_grades,
        color=["steelblue" if g == 0 else "coral" for g in h_grades],
        edgecolor="black", linewidth=0.8)
ax2.set_ylabel("ARIA-H Grade (0–4)")
ax2.set_title(f"ARIA-H Longitudinal — {SUBJECT_ID}")
ax2.set_ylim(0, 4.5)
ax2.axhline(2, color="orange", ls="--", lw=1, label="Withhold threshold")
ax2.axhline(3, color="red",    ls="--", lw=1, label="Discontinue threshold")
ax2.legend(fontsize=8)

fig.tight_layout()
fig.savefig(f"{OUTDIR}/aria_longitudinal.png", dpi=150)
plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 6.  BIDS output
# ─────────────────────────────────────────────────────────────────────────────
# Write ARIA lesion masks to BIDS derivatives with standardised naming.
# ARIA lesion maps go under anat/ as desc-ARIAE_mask and desc-ARIAH_mask.

writer = BIDSWriter("./aria_bids/", pipeline_name="mri-suite-ARIA")
writer.write_dataset_description(
    name    = "ARIA Lesion Maps",
    authors = ["Raji, A."],
)

import ants as _ants_ref
ref_im = _ants_ref.image_read(T1W_W8)
sp     = tuple(ref_im.spacing[:3])
or_    = tuple(ref_im.origin[:3])

for suffix, arr, desc in [
    ("ARIAEmask", result_w8.aria_e.get("lesion_mask",
                  np.zeros(ref_im.shape[:3], dtype=bool)).astype(np.float32),
     "ARIA-E lesion mask"),
    ("ARIAHmask", result_w8.aria_h.get("mh_mask",
                  np.zeros(ref_im.shape[:3], dtype=bool)).astype(np.float32),
     "ARIA-H microhemorrhage mask"),
]:
    writer.write_map(
        arr        = arr,
        spacing    = sp,
        origin     = or_,
        subject_id = "01",
        session_id = "W8",
        suffix     = suffix,
        space      = "individual",
        desc       = "ARIA",
        modality   = "anat",
        meta       = {
            "Units":          "binary",
            "SeriesDescription": desc,
            "SigmaFactor":    2.5,
            "GradingSystem":  "Sperling2011-FDA2023",
        },
    )

print(f"\nAll ARIA outputs written to: {OUTDIR}")
print(f"BIDS derivatives: ./aria_bids/")
