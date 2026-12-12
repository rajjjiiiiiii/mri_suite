"""
Example 14 — Intracranial Tumour MRI Analysis (intracranial_tumor.py)
======================================================================
Complete multi-parametric brain tumour analysis pipeline from segmentation
through longitudinal response assessment.

Pipeline stages
---------------
  1.  Tumour mask derivation — BraTS segmentation or threshold fallback
  2.  Sub-region volumetrics — ET, TC, WT, PTOE, NEC
  3.  Multi-parametric histogram analysis — Kt, rCBV, ADC per sub-region
  4.  Relative CBV (rCBV) normalisation to contralateral NAWM
  5.  Pseudoprogression classification — ADC + rCBV + Ktrans majority vote
  6.  RANO 2010 response assessment — CR / PR / SD / PD per timepoint
  7.  Tumour growth kinetics — exponential fit, VDT, TGKR
  8.  Longitudinal response summary — per-subject flat CSV
  9.  Cohort-level aggregation into QuantSummary
  10. BIDS output

Physics background
------------------
  Multi-parametric tumour imaging characterises four complementary tissue
  properties using different MRI contrast mechanisms:

  DCE permeability (Ktrans) — Tofts model tracer kinetics:
    Ct(t) = Ktrans · ∫₀ᵗ Cp(τ) · exp(−kep(t−τ)) dτ
  Elevated Ktrans reflects blood-brain barrier breakdown (BBB disruption),
  a hallmark of WHO grade 3–4 glioma and active metastasis.

  DSC relative CBV (rCBV) — indicator dilution theory:
    rCBV = −∫ ΔR2*(t) dt / AIF
  Elevated rCBV (> 1.47 × NAWM, Mangla 2010) indicates high angiogenesis;
  supports pseudoprogression vs true progression differentiation (Barajas 2009).

  Diffusion (ADC) — Stejskal-Tanner:
    ADC = −ln(S/S0) / b
  Reduced ADC reflects high cellularity (restricted diffusion); useful for
  distinguishing enhancing tumour from treatment necrosis.

  T2/FLAIR: vasogenic oedema and infiltrative tumour both prolong T2 beyond
  the enhancing core; FLAIR-positive oedema volume correlates with mass effect
  and WHO grade.

  RANO 2010 response criteria integrate T1-ce (enhancing diameter), FLAIR
  (non-enhancing volume), and clinical status into CR / PR / SD / PD calls.

Analysis notes
--------------
  - Always register all parameter maps to T1w before extracting sub-region values.
  - Use the antspynet BraTS model (segment_tumor in segmentation_ml.py) where
    possible.  The threshold fallback is for QC and resource-limited settings only.
  - rCBV thresholds (1.47) were validated at 1.5T with a specific DSC protocol
    (Mangla et al. 2010).  Validate against local reader consensus before
    deploying in a clinical trial.
  - RANO 2010 requires the five standard MRI sequences: T1w, T1ce, T2w, FLAIR, DWI.
    Missing sequences reduce response call reliability.
  - Pseudoprogression typically occurs within 12 weeks post-RT.  Beyond 12 weeks,
    the same imaging features more likely indicate true progression.
"""

import logging
import os
import numpy as np

from mri_suite.clinical.intracranial_tumor import (
    TumorMasks,
    TumorHistogram,
    TumorGrowthKinetics,
    TumorResponseSummary,
    RANOAssessor,
    classify_pseudoprogression,
    compute_rcbv_ratio,
    nawm_reference,
    hotspot_mask,
    RANO_THRESHOLDS,
    PSEUDOPROG_THRESHOLDS,
)
from mri_suite.clinical.study_summary import QuantSummary
from mri_suite.io.bids_output import BIDSWriter

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths — replace with real files
# ─────────────────────────────────────────────────────────────────────────────

# Per-subject, per-session paths
T1CE      = "data/sub01_ses-BL_T1ce.nii.gz"        # T1 post-contrast
FLAIR     = "data/sub01_ses-BL_FLAIR.nii.gz"
T1W       = "data/sub01_ses-BL_T1w.nii.gz"
BRATS_SEG = "data/sub01_ses-BL_brats_seg.nii.gz"   # integer seg from segmentation_ml
BRAIN_MK  = "data/sub01_ses-BL_brain_mask.nii.gz"
NAWM_MK   = "data/sub01_ses-BL_nawm_mask.nii.gz"   # contralateral NAWM

# Parameter maps (in T1w space after registration)
KT_MAP    = "data/sub01_ses-BL_Kt.nii.gz"          # DCE Ktrans (min-1)
CBV_MAP   = "data/sub01_ses-BL_CBV.nii.gz"         # DSC CBV (mL/100g)
ADC_MAP   = "data/sub01_ses-BL_ADC.nii.gz"         # DWI ADC (mm2/s)
CBF_MAP   = "data/sub01_ses-BL_CBF.nii.gz"         # ASL CBF (mL/100g/min)

OUTDIR      = "./tumor/"
SUBJECT_ID  = "sub01"
SESSION_ID  = "BL"


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Tumour mask derivation
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. Tumour mask derivation")
print("=" * 60)

# Preferred: BraTS deep-learning segmentation
# (requires `uv sync --extra dl` and antspynet)
try:
    from mri_suite.segmentation.segmentation_ml import segment_tumor
    brats_result = segment_tumor(
        flair_image  = FLAIR,
        t1_image     = T1W,
        t1ce_image   = T1CE,
        do_preprocessing = True,
        outdir       = os.path.join(OUTDIR, "seg"),
    )
    masks_bl = TumorMasks.from_brats_seg(brats_result["seg_path"])
    print("Masks derived from BraTS DL segmentation.")

except (ImportError, RuntimeError):
    # Fallback: threshold-based segmentation (no GPU/antspynet required)
    print("antspynet not available — using threshold-based segmentation.")
    masks_bl = TumorMasks.from_threshold(
        t1ce_image  = T1CE,
        flair_image = FLAIR,
        brain_mask  = BRAIN_MK,
        et_sigma    = 2.5,    # ET threshold: NAWM mean + 2.5σ
        wt_sigma    = 2.0,    # WT threshold: NAWM mean + 2.0σ
    )

print(f"\n{masks_bl!r}")
print(f"\nSub-region volumes (baseline):")
summary_dict = masks_bl.summary()
for key, val in summary_dict.items():
    if "vol_mm3" in key:
        print(f"  {key:25s}: {val:8.0f} mm³")
    elif "diam" in key:
        print(f"  {key:25s}: {val:8.1f} mm")
print(f"  {'bidim_product_mm2_ET':25s}: {summary_dict['bidim_product_mm2_ET']:8.0f} mm²")

# Save masks
mask_paths = masks_bl.save(os.path.join(OUTDIR, "masks"), prefix=f"sub-{SUBJECT_ID}_ses-{SESSION_ID}")
print(f"\nMasks saved:")
for region, path in mask_paths.items():
    print(f"  {region}: {os.path.basename(path)}")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Relative CBV — normalise to contralateral NAWM
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. rCBV normalisation to contralateral NAWM")
print("=" * 60)

import ants
cbv_arr  = ants.image_read(CBV_MAP).numpy()
nawm_arr = ants.image_read(NAWM_MK).numpy().astype(bool)

nawm_cbv_ref = nawm_reference(cbv_arr, nawm_arr, stat="median")
rcbv_arr     = compute_rcbv_ratio(cbv_arr, nawm_arr, masks_bl.ET)

print(f"NAWM CBV median (reference): {nawm_cbv_ref:.3f} mL/100g")
print(f"rCBV ET mean:  {rcbv_arr[masks_bl.ET].mean():.3f}")
print(f"rCBV WT mean:  {rcbv_arr[masks_bl.WT].mean():.3f}")

# Hotspot rCBV (top-10% voxels in ET) — most aggressive sub-region
hs = hotspot_mask(rcbv_arr, masks_bl.ET, percentile=90)
print(f"Hotspot rCBV (top-10% ET): {rcbv_arr[hs].mean():.3f}  "
      f"({hs.sum()} voxels = {hs.sum() / masks_bl.ET.sum() * 100:.0f}% of ET)")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Multi-parametric histogram analysis
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. Multi-parametric sub-region histograms")
print("=" * 60)

param_configs = [
    (KT_MAP,  "Kt",   "min-1",  False),
    (CBV_MAP, "rCBV", "ratio",  True),   # rCBV — compute ratio to NAWM
    (ADC_MAP, "ADC",  "mm2/s",  False),
    (CBF_MAP, "CBF",  "mL/100g/min", False),
]

all_hist_rows = []
for map_path, param_name, units, use_rcbv in param_configs:
    if use_rcbv:
        param_arr = rcbv_arr   # use pre-computed rCBV
    else:
        param_arr = ants.image_read(map_path).numpy()

    hist = TumorHistogram(
        param_map   = param_arr,
        masks       = masks_bl,
        param_name  = param_name,
        param_units = units,
        nawm_mask   = nawm_arr if not use_rcbv else None,
    )
    rows = hist.compute(regions=["ET", "TC", "WT", "PTOE"], normalise=True)
    all_hist_rows.extend(rows)

    csv_path = os.path.join(OUTDIR, f"sub-{SUBJECT_ID}_ses-{SESSION_ID}_{param_name}_histogram.csv")
    hist.save_csv(csv_path, regions=["ET", "TC", "WT", "PTOE"])
    print(f"\n  {param_name} ({units}):")
    for r in rows:
        print(f"    {r['region']:5s}: mean={r['mean']:.4f}  "
              f"p10={r['p10']:.4f}  p90={r['p90']:.4f}  "
              f"hotspot={r['hotspot_mean']:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Pseudoprogression classification (post-RT)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. Pseudoprogression vs true progression (post-RT W8)")
print("=" * 60)

# Extract biomarker values from histograms for ET region
def _et_mean(param_name):
    for r in all_hist_rows:
        if r["param"] == param_name and r["region"] == "ET":
            return r["mean"]
    return None

psp_result = classify_pseudoprogression(
    rcbv_et        = _et_mean("rCBV"),
    adc_et_mm2s    = _et_mean("ADC"),
    kt_et          = _et_mean("Kt"),
    vol_change_pct = None,      # not yet available at BL; will be set at W8
    weeks_post_rt  = 8.0,
)
print(f"Classification: {psp_result['classification']}  "
      f"(confidence: {psp_result['confidence']})")
print(f"Votes — PsP: {psp_result['votes_psp']}  TP: {psp_result['votes_tp']}")
print("Rationale:")
for line in psp_result["rationale"]:
    print(f"  {line}")

print("\nPublished thresholds used:")
for k, v in PSEUDOPROG_THRESHOLDS.items():
    print(f"  {k}: {v}")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  RANO 2010 longitudinal response assessment
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. RANO 2010 longitudinal response assessment")
print("=" * 60)

rano = RANOAssessor(
    subject_id  = SUBJECT_ID,
    criteria    = "RANO2010",
    baseline_tp = "BL",
)

# Baseline — from masks computed above
rano.add_from_masks(masks_bl, "BL", steroids_stable=True)

# Subsequent timepoints — in practice load masks per session
# Here we simulate: W8 partial response, W16 stable, W24 progression
for tp_id, vol, bidim, new_les in [
    ("W8",  6200, 750,  False),
    ("W16", 5100, 620,  False),
    ("W24", 9300, 2400, True),   # new lesion → PD
]:
    rano.add_timepoint(
        tp_id,
        et_volume_mm3     = vol,
        bidim_product_mm2 = bidim,
        new_lesions       = new_les,
        steroids_stable   = True,
    )

results = rano.assess()
print(f"\n{rano!r}")
print(f"\n  {'Timepoint':8s} {'Response':8s} {'Δ BL (%)':>10s} {'Δ Nadir (%)':>12s}")
print("  " + "-" * 45)
for r in results:
    pct_bl  = f"{r['pct_change_from_baseline']:+.1f}"
    pct_nd  = f"{r['pct_change_from_nadir']:+.1f}"
    flag    = "  ← new lesion" if r["new_lesions"] else ""
    print(f"  {r['timepoint_id']:8s} {r['response']:8s} {pct_bl:>10s} {pct_nd:>12s}{flag}")
print(f"\n  Best overall response: {rano.best_response()}")

# Save RANO table
rano_csv = os.path.join(OUTDIR, f"sub-{SUBJECT_ID}_RANO_response.csv")
rano.save_csv(rano_csv)
print(f"  RANO CSV: {rano_csv}")

# RANO-BM (brain metastases) uses different thresholds:
print(f"\n  RANO threshold overview:")
for crit, thresholds in RANO_THRESHOLDS.items():
    cr = thresholds['CR']['change_pct']
    pr = thresholds['PR']['change_pct']
    pd = thresholds['PD']['change_pct']
    print(f"    {crit:12s}: CR≤{cr:.0f}%  PR≤{pr:.0f}%  PD≥{pd:.0f}%")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Tumour growth kinetics (TGKR and VDT)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. Tumour growth kinetics")
print("=" * 60)

tgk = TumorGrowthKinetics(SUBJECT_ID)
for tp_id, vol, day in [
    ("BL",  8500,  0),
    ("W8",  6200, 56),
    ("W16", 5100, 112),
    ("W24", 9300, 168),
]:
    tgk.add_timepoint(tp_id, vol, day)

kinetics = tgk.fit()
print(f"\n  Growth rate constant k   = {kinetics['k_per_day']:.5f} day⁻¹")
vdt_str = f"{kinetics['VDT_days']:.0f} days" if kinetics['VDT_days'] == kinetics['VDT_days'] else "N/A (shrinking)"
print(f"  Volumetric doubling time = {vdt_str}")
print(f"  TGKR                     = {kinetics['TGKR_mm3_day']:.1f} mm³/day")
print(f"  V0 (fitted)              = {kinetics['V0_mm3']:.0f} mm³")
print(f"  R²                       = {kinetics['r_squared']:.3f}")
print(f"  Early volume change      = {kinetics['early_vol_change_pct']:+.1f}%  (W8 vs BL)")
print(f"  Best volume change       = {kinetics['best_vol_change_pct']:+.1f}%")

# Predict volume at W32
pred_w32 = tgk.predict(days=224)
print(f"\n  Predicted volume at W32: {pred_w32:.0f} mm³")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Longitudinal response summary CSV
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. Per-subject response summary")
print("=" * 60)

trs = TumorResponseSummary(SUBJECT_ID, session_ids=["BL", "W8", "W16", "W24"])

trs.add_timepoint(
    "BL", days_from_bl=0,
    masks           = masks_bl,
    histogram_rows  = [r for r in all_hist_rows if r["region"] == "ET"],
    extra           = {"treatment": "TMZ+RT", "steroid_dose_mg": 4.0},
)
# W8 — in practice re-derive masks from W8 images
trs.add_timepoint(
    "W8", days_from_bl=56,
    rano_response   = rano.assess()[0]["response"],
    psp_result      = psp_result,
    extra           = {
        "treatment":       "TMZ maintenance",
        "steroid_dose_mg": 2.0,
        "kinetics_k":      kinetics["k_per_day"],
        "kinetics_VDT":    kinetics["VDT_days"],
    },
)

summary_csv = trs.save_csv(os.path.join(OUTDIR, f"sub-{SUBJECT_ID}_tumor_response_summary.csv"))
print(f"  Response summary CSV: {summary_csv}")

import csv
rows_written = list(csv.DictReader(open(summary_csv)))
print(f"  {len(rows_written)} rows × {len(rows_written[0])} columns")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  Cohort-level aggregation into QuantSummary
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. Cohort QuantSummary integration")
print("=" * 60)

qsummary = QuantSummary()
trs.to_quant_summary(qsummary, param_name="ET_volume_mm3")

# Push histogram means
for r in all_hist_rows:
    if r["region"] == "ET":
        import numpy as np_
        qsummary.add_maps(
            maps       = {r["param"]: np_.array([r["mean"]], dtype=np_.float32)},
            roi_mask   = None,   # None = all finite non-zero voxels (here: the one value)
            subject_id = SUBJECT_ID,
            session_id = SESSION_ID,
            roi_label  = "ET",
        )

print(repr(qsummary))
qs_csv = qsummary.write(os.path.join(OUTDIR, "tumor_quant_summary.csv"))
print(f"  QuantSummary CSV: {qs_csv}")


# ─────────────────────────────────────────────────────────────────────────────
# 9.  Multi-subject cohort loop skeleton
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("9. Multi-subject cohort loop")
print("=" * 60)

subjects = [
    {"id": "sub01", "sessions": ["BL", "W8", "W16"]},
    {"id": "sub02", "sessions": ["BL", "W8"]},
    {"id": "sub03", "sessions": ["BL", "W8", "W16", "W24"]},
]

cohort_rano = {}
for subj in subjects:
    sub_id = subj["id"]
    rano_sub = RANOAssessor(sub_id, "RANO2010", baseline_tp="BL")

    for i, sess in enumerate(subj["sessions"]):
        # In practice: derive masks from sub_id + sess images
        # For skeleton, we simulate
        sim_vol  = 8500 * np.exp(-0.003 * i * 56 + np.random.normal(0, 0.05))
        sim_bidim = sim_vol ** (2/3) * 0.2

        rano_sub.add_timepoint(
            sess,
            et_volume_mm3     = sim_vol,
            bidim_product_mm2 = sim_bidim,
        )

    best = rano_sub.best_response()
    cohort_rano[sub_id] = best
    print(f"  {sub_id}: best response = {best}")

# Response distribution
from collections import Counter
dist = Counter(cohort_rano.values())
print(f"\n  Cohort response distribution ({len(subjects)} subjects):")
for resp, n in sorted(dist.items()):
    print(f"    {resp}: {n} ({n/len(subjects)*100:.0f}%)")

print(f"\nAll outputs in: {OUTDIR}")
