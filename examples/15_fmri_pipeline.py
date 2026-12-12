"""
Example 15 — fMRI Analysis Pipeline (fmri_analysis.py)
=======================================================
Complete resting-state and task fMRI analysis pipeline from raw BOLD
through group-ready parametric maps.

Pipeline stages
---------------
  1.  Quality control — tSNR map, motion summary (FD, DVARS)
  2.  Resting-state preprocessing — BOLDPreprocessor
        motion correction → scrubbing → nuisance regression → bandpass filter
  3.  ALFF / fALFF — amplitude of low-frequency fluctuations
  4.  ReHo — regional homogeneity (Kendall's W)
  5.  Seed-based functional connectivity — posterior cingulate cortex (PCC)
  6.  Task GLM — button-press localiser (AR(1) whitened, first-level)
  7.  QuantSummary integration — per-subject fMRI stats → study CSV
  8.  BIDS output of derived maps
  9.  Multi-subject cohort loop skeleton

Physics background
------------------
  BOLD signal arises from the haemodynamic response to neuronal activity via
  the blood-oxygen-level-dependent (BOLD) effect (Ogawa 1990).  Temporal
  fluctuations in resting-state BOLD reflect functional connectivity among
  distributed brain networks.

  ALFF (Zang 2007) measures the amplitude of low-frequency (0.01–0.1 Hz)
  BOLD fluctuations.  fALFF (Zou 2008) normalises ALFF by the total power
  across all frequencies, reducing non-neuronal contributions.

  ReHo (Zang 2004) uses Kendall's W to measure the degree of synchrony
  between a voxel's time series and its 26 nearest neighbours — high ReHo
  indicates local temporal coherence.

  Seed FC: the Pearson correlation (Fisher z-transformed) between a seed
  region's mean time series and every other voxel.

  GLM first-level: the haemodynamic response function (double-gamma HRF,
  Glover 1999) is convolved with the stimulus boxcar to form regressors.
  AR(1) temporal autocorrelation is estimated per voxel from OLS residuals
  and used to pre-whiten the data (Worsley & Friston 1995).

Analysis notes
--------------
  - Motion scrubbing uses FD > 0.5 mm and DVARS > 1.5 as default thresholds
    (Power et al. 2012).  Subjects with > 30% censored volumes should be
    excluded from group analysis.
  - Global signal regression (GSR) is controversial; it is disabled by
    default (``include_global_signal=False``).  See Murphy & Fox (2017).
  - ALFF/ReHo/FC require bandpass-filtered, nuisance-regressed data.
  - For multi-band acquisitions use TR ≤ 1 s; single-band acquisitions
    with TR 2–2.5 s are adequate for most analyses.
  - Spatial smoothing (4–8 mm FWHM) is recommended before ALFF/ReHo for
    group analysis.  This script assumes smoothing was applied upstream.
  - Register BOLD to T1w and then to MNI before group analysis.
"""

from __future__ import annotations

import logging
import zlib
import os
import numpy as np
import matplotlib.pyplot as plt

from mri_suite.analysis.fmri_analysis import (
    # Quality control
    compute_tsnr,
    estimate_motion,
    # Preprocessing (individual steps)
    scrub_volumes,
    regress_nuisance,
    bandpass_filter,
    # Resting-state measures
    compute_alff,
    compute_reho,
    seed_correlation,
    # Task GLM
    glm_first_level,
    # High-level pipeline class
    BOLDPreprocessor,
    # Constants
    FD_THRESHOLD_MM,
    DVARS_THRESHOLD,
)
from mri_suite.clinical.study_summary import QuantSummary
from mri_suite.io.bids_output import BIDSWriter

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths — replace with real files
# ─────────────────────────────────────────────────────────────────────────────

# Resting-state BOLD (4-D NIfTI, preprocessed to MNI or native T1w space)
RS_BOLD   = "data/sub01_ses-BL_task-rest_bold.nii.gz"

# Task BOLD — button-press localiser, TR=2 s, 180 volumes
TASK_BOLD = "data/sub01_ses-BL_task-motor_bold.nii.gz"

# Brain / tissue masks (same grid as BOLD)
BRAIN_MK  = "data/sub01_ses-BL_brain_mask.nii.gz"
WM_MK     = "data/sub01_ses-BL_WM_mask.nii.gz"    # for WM signal regressor
CSF_MK    = "data/sub01_ses-BL_CSF_mask.nii.gz"   # for CSF signal regressor

# Seed mask for PCC default-mode connectivity
PCC_MK    = "data/sub01_ses-BL_PCC_seed.nii.gz"   # posterior cingulate cortex

# Grey matter mask for ROI-averaged stats
GM_MK     = "data/sub01_ses-BL_GM_mask.nii.gz"

OUTDIR       = "./fmri/"
SUBJECT_ID   = "sub01"
SESSION_ID   = "BL"
TR_S         = 2.0      # repetition time (seconds)

os.makedirs(OUTDIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Quality control — tSNR and motion
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. Quality control — tSNR and motion")
print("=" * 60)

import ants
brain_mask = ants.image_read(BRAIN_MK).numpy().astype(bool)

# tSNR: median over brain should be > 100 for most 3T protocols
tsnr_out = compute_tsnr(RS_BOLD, mask=brain_mask,
                         outdir=os.path.join(OUTDIR, "qc"))
print(f"\n  Median tSNR (brain): {np.median(tsnr_out['tsnr'][brain_mask]):.1f}")
print(f"  Mean BOLD signal:    {tsnr_out['mean_bold'][brain_mask].mean():.0f}")
print(f"  tSNR < 50 voxels:   {(tsnr_out['tsnr'][brain_mask] < 50).sum()}"
      f"  (low-SNR boundary voxels)")

# Motion: estimate framewise displacement and DVARS
motion_out = estimate_motion(RS_BOLD, outdir=os.path.join(OUTDIR, "qc"))

fd    = motion_out["fd"]          # (T-1,) framewise displacement in mm
dvars = motion_out["dvars"]       # (T-1,) DVARS
print(f"\n  Motion summary (N={len(fd)} frame differences):")
print(f"    Mean FD:          {motion_out['mean_fd']:.3f} mm "
      f"  [exclude subject if > 0.2 mm for stringent QC]")
print(f"    Max FD:           {fd.max():.3f} mm")
print(f"    Volumes > {FD_THRESHOLD_MM} mm FD: {(fd > FD_THRESHOLD_MM).sum()}")
print(f"    Outlier volumes:  {motion_out['n_outliers']}")
print(f"  Subject QC: {'PASS' if motion_out['mean_fd'] < 0.2 else 'CAUTION — high motion'}")

# Simple motion QC figure
fig, axes = plt.subplots(2, 1, figsize=(12, 4), sharex=True)
t = np.arange(len(fd))
axes[0].plot(t, fd, lw=0.8, color="steelblue")
axes[0].axhline(FD_THRESHOLD_MM, color="red", ls="--", lw=0.7,
                label=f"FD threshold = {FD_THRESHOLD_MM} mm")
axes[0].set_ylabel("FD (mm)")
axes[0].legend(fontsize=8)
axes[1].plot(t, dvars, lw=0.8, color="coral")
axes[1].axhline(DVARS_THRESHOLD, color="red", ls="--", lw=0.7,
                label=f"DVARS threshold = {DVARS_THRESHOLD}")
axes[1].set_ylabel("DVARS")
axes[1].set_xlabel("Volume")
axes[1].legend(fontsize=8)
fig.suptitle(f"{SUBJECT_ID} — Motion QC", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "qc", f"{SUBJECT_ID}_{SESSION_ID}_motion_qc.png"),
            dpi=150)
plt.close(fig)
print(f"\n  Motion QC figure saved.")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Resting-state preprocessing via BOLDPreprocessor
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. Resting-state preprocessing")
print("=" * 60)

# BOLDPreprocessor chains motion correction → scrubbing → nuisance
# regression → bandpass filtering in a single call.
#
# Motion correction uses ANTs rigid registration (6 DOF, default reference
# = first volume).  WM and CSF mean signals are used as nuisance regressors
# (CompCor-like) along with the 6 motion parameters.
#
# The bandpass window 0.01–0.10 Hz captures the resting-state BOLD range
# while removing scanner drift (<0.01 Hz) and cardiac/respiratory aliasing.

preprocessor = BOLDPreprocessor(
    bold_image  = RS_BOLD,
    tr_s        = TR_S,
    outdir      = os.path.join(OUTDIR, "preproc"),
    wm_mask     = WM_MK,
    csf_mask    = CSF_MK,
    brain_mask  = BRAIN_MK,
    do_motion   = True,
    do_scrub    = True,
    do_regress  = True,
    do_filter   = True,
    include_global_signal = False,  # set True only if GSR is planned
    fd_thresh   = FD_THRESHOLD_MM,
    dvars_thresh = DVARS_THRESHOLD,
    low_hz      = 0.01,
    high_hz     = 0.10,
)

preproc_out = preprocessor.run()

clean_bold = preproc_out["clean_bold"]   # (x, y, z, T_clean) filtered array
keep_mask  = preproc_out["scrub_mask"]       # True for volumes that were kept
censored_idx = np.where(~keep_mask)[0]
n_censored = len(censored_idx)
n_vols     = clean_bold.shape[3]

print(f"\n  After preprocessing:")
print(f"    Volumes censored:  {n_censored}")
print(f"    Remaining volumes: {n_vols}")
print(f"    Censored indices:  {censored_idx[:10]}{'…' if n_censored > 10 else ''}")
if n_censored / (n_vols + n_censored) > 0.30:
    print("  ⚠ > 30% volumes censored — consider excluding this subject.")

# Manual step-by-step alternative (for custom confound design):
# scrub = scrub_volumes(bold_arr, fd, dvars)
# clean = regress_nuisance(scrub["clean_bold"], confounds, mask)
# filtered = bandpass_filter(clean, TR_S, mask=brain_mask)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  ALFF and fALFF
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. ALFF / fALFF — amplitude of low-frequency fluctuations")
print("=" * 60)

# ALFF and fALFF are computed from the preprocessed (but UN-bandpassed) data
# because bandpassing before ALFF would trivially boost the 0.01–0.1 Hz band.
# Here we use the scrubbed-and-regressed data before the bandpass step.
#
# ALFF (Hz^0.5): sqrt of power spectral density summed over 0.01–0.1 Hz
# fALFF (dimensionless): ALFF / total spectral power — corrects for global
#        non-neuronal amplitude differences between subjects/sessions

# Run the same preprocessing again with the bandpass step switched off.
regressed_bold = BOLDPreprocessor(
    bold_image  = RS_BOLD,
    tr_s        = TR_S,
    outdir      = os.path.join(OUTDIR, "preproc_nofilter"),
    wm_mask     = WM_MK,
    csf_mask    = CSF_MK,
    brain_mask  = BRAIN_MK,
    do_filter   = False,
    fd_thresh   = FD_THRESHOLD_MM,
    dvars_thresh = DVARS_THRESHOLD,
).run()["clean_bold"]

alff_out = compute_alff(regressed_bold, tr_s=TR_S, mask=brain_mask,
                         low_hz=0.01, high_hz=0.10)

alff_gm  = alff_out["alff"][ants.image_read(GM_MK).numpy().astype(bool)]
falff_gm = alff_out["falff"][ants.image_read(GM_MK).numpy().astype(bool)]

print(f"\n  ALFF (grey matter ROI):")
print(f"    Mean:    {alff_gm.mean():.4f}  std: {alff_gm.std():.4f}  Hz^0.5")
print(f"    Median:  {np.median(alff_gm):.4f}")

print(f"\n  fALFF (grey matter ROI):")
print(f"    Mean:    {falff_gm.mean():.4f}  std: {falff_gm.std():.4f}")
print(f"    (fALFF > 0.25 typical for resting-state GM; values < 0.10 suggest")
print(f"     residual WM/CSF contamination or motion artefact)")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  ReHo — regional homogeneity
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. ReHo — regional homogeneity (Kendall's W)")
print("=" * 60)

# ReHo measures local temporal synchrony via Kendall's coefficient of
# concordance among a voxel and its 26-nearest neighbours (3x3x3 cube).
# High ReHo indicates local functional homogeneity.
# Low ReHo in default-mode regions suggests disrupted intrinsic connectivity.
#
# nn=27: 26 nearest neighbours (face + edge + corner); nn=7 for face only
# bandpass-filtered data should be used for ReHo

reho_out = compute_reho(clean_bold, mask=brain_mask, nn=27)
reho_gm  = reho_out["reho"][ants.image_read(GM_MK).numpy().astype(bool)]

print(f"\n  ReHo (grey matter ROI):")
print(f"    Mean:    {reho_gm.mean():.4f}  std: {reho_gm.std():.4f}")
print(f"    Median:  {np.median(reho_gm):.4f}")
print(f"    (ReHo W ≈ 0.3–0.7 typical for GM; higher in primary sensory cortex)")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Seed-based functional connectivity — PCC (default-mode network)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. Seed-based FC — posterior cingulate cortex (DMN)")
print("=" * 60)

# Seed FC: correlate the mean time series of a seed region against all voxels.
# Fisher z-transform (atanh) stabilises variance for group-level t-tests.
#
# The posterior cingulate cortex (PCC) is the hub of the default mode network
# (DMN).  Strong PCC connectivity to medial prefrontal cortex and angular gyri
# is a hallmark of healthy resting-state, and disrupted DMN connectivity is
# an early biomarker in Alzheimer's disease and MCI (Buckner 2008).

pcc_seed  = ants.image_read(PCC_MK).numpy().astype(bool)

fc_out = seed_correlation(
    clean_bold,
    seed_mask = pcc_seed,
    mask      = brain_mask,
    fisher_z  = True,    # output z-map; use False for raw Pearson r
)

print(f"\n  Seed: PCC  ({pcc_seed.sum()} voxels)")
print(f"  Seed time series mean: {fc_out['seed_ts'].mean():.3f}  "
      f"std: {fc_out['seed_ts'].std():.3f}")

z_brain = fc_out["z_map"][brain_mask]
r_brain = fc_out["r_map"][brain_mask]

print(f"\n  Whole-brain FC summary:")
print(f"    Mean z:    {z_brain.mean():.3f}")
print(f"    Max z:     {z_brain.max():.3f}")
print(f"    Min z:     {z_brain.min():.3f}")
print(f"    Voxels z > 0.3: {(z_brain > 0.3).sum()}  "
      f"(putative DMN co-activation)")
print(f"    Voxels r > 0.5: {(r_brain > 0.5).sum()}")

# Multiple alternative seeds can be computed in a loop:
seed_library = {
    "PCC":  PCC_MK,
    # "DLPFC": "data/sub01_DLPFC_seed.nii.gz",   # fronto-parietal network
    # "M1":    "data/sub01_M1_seed.nii.gz",       # sensorimotor network
}

print(f"\n  Seed library ({len(seed_library)} seeds): {list(seed_library)}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Task GLM — button-press motor localiser
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. Task GLM — motor localiser (button press)")
print("=" * 60)

# Event-related design: right-hand and left-hand button presses interleaved.
# Up to 30 events per condition (those that fit in the run), 2 s duration, pseudo-random ISI 4–8 s.
# TR = 2 s, 180 volumes = 6 minutes.
#
# The GLM regresses the HRF-convolved boxcar against the observed BOLD.
# AR(1) whitening removes temporal autocorrelation from OLS residuals.
# Separate beta maps are estimated for each condition; t/Z maps test
# whether activation in a voxel is significantly above baseline.

# Build event list (onset_s, duration_s, condition)
rng = np.random.default_rng(42)
events = []
t_cursor = 6.0
for trial in range(60):
    if t_cursor + 2.0 > 180 * TR_S:           # keep every event inside the run
        break
    cond = "right_hand" if trial % 2 == 0 else "left_hand"
    events.append({"onset_s": t_cursor, "duration_s": 2.0, "condition": cond})
    t_cursor += 2.0 + rng.uniform(4.0, 8.0)   # ITI: 4–8 s jitter

print(f"\n  Event list: {len(events)} trials  "
      f"({sum(e['condition']=='right_hand' for e in events)} right, "
      f"{sum(e['condition']=='left_hand'  for e in events)} left)")
print(f"  Last event onset: {events[-1]['onset_s']:.1f} s  "
      f"(run duration: {180 * TR_S:.0f} s)")

# Motion parameters must come from the task run itself (not from the resting-state run).
task_motion = estimate_motion(TASK_BOLD, outdir=os.path.join(OUTDIR, "qc_task"))

glm_out = glm_first_level(
    bold_image  = TASK_BOLD,
    events      = events,
    tr_s        = TR_S,
    confounds   = task_motion["motion_params"],   # 6 motion params as confounds
    mask        = brain_mask,
    ar1_whiten  = True,
    outdir      = os.path.join(OUTDIR, "task_glm"),
)

for cond in glm_out["conditions"]:
    z = glm_out["z_maps"][cond][brain_mask]
    print(f"\n  Condition: {cond}")
    print(f"    Max Z:         {z.max():.2f}")
    print(f"    Voxels Z > 3.1: {(z > 3.1).sum()}"
          f"  (p < 0.001, uncorrected)")
    print(f"    Mean beta:     {glm_out['beta_maps'][cond][brain_mask].mean():.4f}")

# Contrast: right_hand > left_hand
# For a simple subtraction, the beta difference is informative but not directly
# a t-test.  A formal contrast requires re-fitting with a combined design
# matrix — this is an illustration of extracting per-condition maps.
if "right_hand" in glm_out["beta_maps"] and "left_hand" in glm_out["beta_maps"]:
    contrast_map = (glm_out["beta_maps"]["right_hand"]
                    - glm_out["beta_maps"]["left_hand"])
    print(f"\n  Beta contrast (right - left): "
          f"max={contrast_map[brain_mask].max():.4f}  "
          f"min={contrast_map[brain_mask].min():.4f}")

print(f"\n  Design matrix shape: {glm_out['design_matrix'].shape}  "
      f"(T × {glm_out['design_matrix'].shape[1]} regressors)")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  QuantSummary integration
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. QuantSummary — per-subject fMRI stats to study CSV")
print("=" * 60)

gm_mask = ants.image_read(GM_MK).numpy().astype(bool)

# Merge outputs from all resting-state steps into one dict for add_fmri()
rs_result = {
    **tsnr_out,    # keys: tsnr, mean_bold, std_bold
    **alff_out,    # keys: alff, falff
    **reho_out,    # keys: reho
    **fc_out,      # keys: r_map, z_map, seed_ts
}

qs = QuantSummary()

# Resting-state maps — ROI = grey matter
qs.add_fmri(rs_result, roi_mask=gm_mask,
            subject_id=SUBJECT_ID, session_id=SESSION_ID,
            roi_label="GM",
            extra_cols={"task": "rest", "tr_s": TR_S,
                        "n_vols_clean": n_vols,
                        "n_vols_censored": n_censored,
                        "mean_fd_mm": float(motion_out["mean_fd"])})

# Task activation: push beta and Z maps per condition
for cond in glm_out["conditions"]:
    qs.add_maps(
        maps       = {f"beta_{cond}": glm_out["beta_maps"][cond],
                      f"z_{cond}":    glm_out["z_maps"][cond]},
        roi_mask   = brain_mask,
        subject_id = SUBJECT_ID,
        session_id = SESSION_ID,
        roi_label  = "whole_brain",
        extra_cols = {"task": "motor_localiser", "condition": cond},
    )

print(repr(qs))
qs_csv = qs.write(os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_fmri_summary.csv"))
print(f"\n  QuantSummary CSV: {qs_csv}")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  BIDS output of derived maps
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. BIDS output")
print("=" * 60)

im_ref = ants.image_read(RS_BOLD)
spacing3 = tuple(im_ref.spacing[:3])
origin3  = tuple(im_ref.origin[:3])

bids_writer = BIDSWriter("./bids_fmri/")
bids_writer.write_dataset_description(
    name    = "fMRI resting-state and task activation",
    authors = [SUBJECT_ID],
)

bids_maps = {
    "tSNR":  tsnr_out["tsnr"],
    "ALFF":  alff_out["alff"],
    "fALFF": alff_out["falff"],
    "ReHo":  reho_out["reho"],
    "PCC_z": fc_out["z_map"],
}
for map_name, arr in bids_maps.items():
    bids_writer.write_map(
        arr        = arr.astype(np.float32),
        spacing    = spacing3,
        origin     = origin3,
        subject_id = SUBJECT_ID.replace("sub", ""),
        session_id = SESSION_ID,
        suffix     = map_name,
        space      = "MNI152",
        desc       = "preproc",
    )

for cond in glm_out["conditions"]:
    bids_writer.write_map(
        arr        = glm_out["z_maps"][cond].astype(np.float32),
        spacing    = spacing3,
        origin     = origin3,
        subject_id = SUBJECT_ID.replace("sub", ""),
        session_id = SESSION_ID,
        suffix     = f"Zstat_{cond}",
        space      = "MNI152",
        desc       = "GLM",
    )

print(f"  BIDS derivatives written to: ./bids_fmri/")


# ─────────────────────────────────────────────────────────────────────────────
# 9.  Multi-subject cohort loop skeleton
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("9. Multi-subject cohort loop")
print("=" * 60)

# In a real study, parallelise this loop with joblib or a cluster scheduler.
# Each subject's preprocessed results are appended to a shared QuantSummary.

cohort = [
    {"id": "sub01", "sessions": ["BL", "FU6M"]},
    {"id": "sub02", "sessions": ["BL", "FU6M"]},
    {"id": "sub03", "sessions": ["BL"]},
]

cohort_qs = QuantSummary()

for subj in cohort:
    sub_id = subj["id"]
    for ses_id in subj["sessions"]:
        # ── In practice: load real BOLD and masks for sub_id × ses_id ──
        # bold_path = f"data/{sub_id}/{ses_id}_bold.nii.gz"
        # brain_mk  = f"data/{sub_id}/{ses_id}_brain_mask.nii.gz"
        # ...
        # alff_out = compute_alff(...)   # etc.
        #
        # For the skeleton we simulate with random data:
        sim_shape = (20, 20, 20)
        rng_s = np.random.default_rng(zlib.crc32(f"{sub_id}/{ses_id}".encode()))
        sim_mask = np.ones(sim_shape, dtype=bool)

        sim_result = {
            "tsnr":  rng_s.uniform(80, 140, sim_shape).astype(np.float32),
            "alff":  rng_s.uniform(0.04, 0.12, sim_shape).astype(np.float32),
            "falff": rng_s.uniform(0.15, 0.35, sim_shape).astype(np.float32),
            "reho":  rng_s.uniform(0.30, 0.65, sim_shape).astype(np.float32),
        }

        cohort_qs.add_fmri(
            sim_result,
            roi_mask   = sim_mask,
            subject_id = sub_id,
            session_id = ses_id,
            roi_label  = "GM_simulated",
        )
        print(f"  {sub_id}  {ses_id}: "
              f"tSNR={sim_result['tsnr'][sim_mask].mean():.0f}  "
              f"fALFF={sim_result['falff'][sim_mask].mean():.3f}  "
              f"ReHo={sim_result['reho'][sim_mask].mean():.3f}")

cohort_csv = cohort_qs.write(os.path.join(OUTDIR, "cohort_fmri_summary.csv"))
print(f"\n  Cohort QuantSummary: {len(cohort_qs)} rows → {cohort_csv}")

# Reproducibility — within-subject CoV across sessions (tSNR, fALFF)
for sub_id in {r["subject_id"] for r in cohort_qs.rows}:
    sub_rows = cohort_qs.filter(subject_id=sub_id)
    if len(sub_rows) >= 2:
        cov_falff = cohort_qs.compute_cov(sub_id, "falff")
        print(f"  {sub_id} fALFF within-subject CoV: "
              f"{cov_falff:.1f}%  [< 10% = good reproducibility]")

print(f"\nAll outputs in: {OUTDIR}")
