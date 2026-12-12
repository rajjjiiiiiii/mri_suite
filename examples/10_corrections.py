"""
Example 10 — MRI Image Corrections (corrections_mri.py)
========================================================
Demonstrates all twelve corrections in the recommended order for each
modality.  Each section explains which scans need the correction, when to
apply it in the pipeline, and what parameters to choose.

Pipeline stages
---------------
  Recommended correction order per modality:
  Anatomical (T1w, T2w, FLAIR):   bias field
  Quantitative SE / T2 maps:      bias field → Gibbs ringing → Rician noise
  DWI / DTI / NODDI:              Gibbs ringing → eddy + motion → Rician noise
                                   → gradient nonlinearity (multi-site)
                                   → B0 distortion (EPI fieldmap)
  EPI (fMRI, DSC):                slice timing → B0 distortion → Nyquist ghost
                                   → bias field → physiological noise
  Cardiac / MSK bSSFP:            bSSFP banding (combine 4-phase series)
  Body / liver / bone marrow:     Dixon fat/water separation
  Long acquisitions (> 15 min):   B0 thermal drift correction

Physics background
------------------
  Bias field (N4ITK, Tustison 2010, IEEE TMI 29:1310):
  Slow spatial variation in radiofrequency receive sensitivity modulates
  signal intensity multiplicatively:  I_obs(x) = I_true(x) · B(x) + ε(x).
  N4 estimates B(x) as a smooth B-spline field by iteratively fitting and
  subtracting the field from the log-transformed image.

  Gibbs ringing (Kellner 2016, MRM 76:1574):
  Truncation of k-space at a sharp boundary introduces ringing artefacts at
  tissue edges.  The local sub-voxel shift (LSS) method removes ringing via
  interpolation in the image domain.

  Rician noise bias:
  MRI magnitude images follow a Rician distribution; the expected value is
  biased: ⟨|m|⟩ = σ√(π/2) when SNR → 0, inflating T2 and ADC estimates.
  Corrected by subtracting the estimated noise variance:  S_corr = √max(S²−σ²,0).

  EPI B0 distortion:
  Echo-planar imaging accumulates phase errors from B0 inhomogeneity along
  the phase-encode direction; the effective k-space shift is Δk = γΔB₀ · t_read.
  Corrected using blip-up / blip-down pairs (reversed phase-encode polarity)
  or a separate B0 fieldmap (radians/s).

  Eddy current + motion (FSL eddy):
  Pulsed diffusion gradients induce eddy currents that distort k-space;
  simultaneous motion can misalign volumes.  FSL eddy uses a Gaussian process
  model to jointly estimate per-volume rigid-body motion and eddy-current field.

Analysis notes
--------------
  - Apply corrections in the recommended order: Gibbs → Rician → eddy removes
    artefacts that would otherwise contaminate the noise estimate.
  - The N4 bias field correction is iterative; increase n_iter for strongly
    inhomogeneous images (high-field or surface coils); default (50,50,50,50)
    is sufficient for standard head coils at 3T.
  - For multi-site studies, always apply gradient nonlinearity correction;
    errors up to 3 mm at the FOV edges introduce systematic ADC / FA bias.
  - B0 distortion correction requires a fieldmap acquired in the same session;
    use paired blip-up / blip-down b=0 images or a separate GRE fieldmap.
  - Dixon fat/water separation requires ≥ 3 echo times straddling fat-water
    in-phase and out-of-phase conditions; confirm echo times are correct for
    your field strength (at 3T: in-phase ≈ 2.46 ms, out-of-phase ≈ 1.23 ms).

Correction inventory
--------------------
  1.  Bias field (N4ITK)        — nearly every anatomical scan
  2.  Gibbs ringing             — DWI, quantitative T2, NNLS
  3.  Rician noise bias         — DWI, T2 maps, multi-echo sequences
  4.  Gradient nonlinearity     — multi-site studies, radiosurgery
  5.  B0 distortion (EPI)       — DWI, fMRI, DSC
  6.  Eddy current + motion     — DTI, NODDI, DKI
  7.  Nyquist ghost             — EPI (when visible ghost in background)
  8.  bSSFP banding             — cardiac, musculoskeletal bSSFP
  9.  Slice timing              — 2-D multi-slice fMRI / EPI
  10. B0 thermal drift          — long acquisitions (>15 min)
  11. Dixon fat/water           — body, liver, bone marrow
  12. Physiological noise       — fMRI BOLD
  13. Full DWI pipeline         — complete pre-processing chain in order
"""

import logging
import numpy as np
import matplotlib.pyplot as plt

from mri_suite.preprocessing.corrections_mri import (
    correct_bias_field,
    correct_gibbs_ringing,
    correct_rician_bias,
    correct_gradient_nonlinearity,
    correct_b0_distortion,
    correct_eddy_motion,
    correct_nyquist_ghost,
    correct_bssfp_banding,
    correct_slice_timing,
    correct_b0_drift,
    correct_dixon,
    correct_physiological_noise,
    preprocess_dwi,
)

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths — edit to match your data
# ─────────────────────────────────────────────────────────────────────────────

T1W         = "data/sub01_T1w.nii.gz"
DWI         = "data/sub01_DWI.nii.gz"
DTI         = "data/sub01_DTI.nii.gz"
BVAL        = "data/sub01_DTI.bval"
BVEC        = "data/sub01_DTI.bvec"
FMRI        = "data/sub01_fMRI.nii.gz"
BSSFP_0     = "data/sub01_bSSFP_phase0.nii.gz"
BSSFP_90    = "data/sub01_bSSFP_phase90.nii.gz"
BSSFP_180   = "data/sub01_bSSFP_phase180.nii.gz"
BSSFP_270   = "data/sub01_bSSFP_phase270.nii.gz"
BLIP_UP     = "data/sub01_blipup_b0.nii.gz"
BLIP_DOWN   = "data/sub01_blipdown_b0.nii.gz"
BRAIN_MASK  = "data/sub01_brain_mask.nii.gz"
CARDIAC_LOG = "data/sub01_cardiac.txt"
RESP_LOG    = "data/sub01_resp.txt"
DIXON_TE1   = "data/sub01_Dixon_TE1.nii.gz"   # in-phase
DIXON_TE2   = "data/sub01_Dixon_TE2.nii.gz"   # opposed-phase
DIXON_TE3   = "data/sub01_Dixon_TE3.nii.gz"   # third echo
GRAD_WARP   = "data/scanner_gradwarp.nii.gz"  # pre-computed displacement field
OUTDIR      = "./corrected/"


# =============================================================================
# 1.  Bias field correction (N4ITK)
# =============================================================================
# Apply to: T1w, FLAIR, T2w, PD, MT-off, any image before segmentation or
#           VFA T1 mapping (when no B1 map is available).
# When: FIRST step in any anatomical pipeline, before skull-stripping.
# Not needed: for phase images, fieldmaps, or images already corrected on-scanner.
#
# How to tell if you need it: open the image and look for a smooth intensity
# gradient — brighter near the surface coil, darker deeper in the brain.
# At 3T with a 32-channel head coil the bias can be 30–50% of the signal range.

out_n4 = correct_bias_field(
    T1W,
    outdir        = OUTDIR,
    mask          = BRAIN_MASK,   # providing a mask improves robustness
    n_iterations  = [50, 50, 50, 50],   # 4 resolution levels, 50 iterations each
    shrink_factor = 4,            # downsample by 4× at coarsest level (faster)
    n_control_points = [4, 4, 4], # B-spline knot spacing; increase for stronger bias
    return_field  = True,         # also save the estimated bias field for QC
)
print(f"N4 corrected → {out_n4['corrected_image']}")
print(f"Bias field   → {out_n4['bias_field']}")
# QC: load the bias field — values should be smooth and near 1.0 everywhere.
# Values outside [0.7, 1.3] suggest a failed correction (check mask or parameters).


# =============================================================================
# 2.  Gibbs ringing correction
# =============================================================================
# Apply to: any quantitative sequence where sharp tissue boundaries produce
#           oscillations — DWI (especially high-b), multi-echo T2 (NNLS),
#           T2* GRE, qMT Z-spectrum.
# When: FIRST correction on the DWI series, before Rician correction and eddy.
#       If applied after resampling (registration), the oscillations spread.
# Not needed: for images with inherently smooth k-space rolloff (IR, VFA).
#
# Use MRtrix3 mrdegibbs when available — it handles 4-D DWI series and
# applies the correction independently per volume and direction.

out_gibbs = correct_gibbs_ringing(
    DWI,
    outdir      = OUTDIR,
    n_points    = 3,           # ±3 sub-voxel shift candidates
    use_mrtrix  = False,       # set True if MRtrix3 is in PATH
)
# Alternatively with MRtrix3:
# out_gibbs = correct_gibbs_ringing(DWI, outdir=OUTDIR, use_mrtrix=True)

print(f"Gibbs corrected → {out_gibbs['corrected_image']}")


# =============================================================================
# 3.  Rician noise bias correction
# =============================================================================
# Apply to: magnitude DWI (especially at high b-values where SNR < 3),
#           multi-echo T2 NNLS (biases myelin water fraction upward near CSF),
#           ADC maps near ventricles.
# When: after Gibbs, before any model fitting.
# Not needed: for phase-contrast images or when working in complex domain.
#
# Three methods:
#   'gudbjartsson' — √(max(M² - σ², 0)) (Gudbjartsson & Patz 1995).  For raw
#                    magnitude samples; near-unbiased per voxel at SNR ≥ 2.
#                    Default.
#   'koay'         — inverts the exact Rician mean (Koay & Basser 2006).  For
#                    data that already estimate E[M]: denoised or averaged.
#   'moments'      — √(max(M² - 2σ², 0)).  Unbiased for the mean of M²
#                    (region averages); over-corrects single voxels at SNR 1–5.
#
# sigma='auto' estimates σ from background air (Rayleigh maximum likelihood).
# Pass sigma (a number or a σ map) if the image has no air background.

out_rician = correct_rician_bias(
    out_gibbs["corrected_image"],
    sigma   = "auto",      # estimated from background air
    outdir  = OUTDIR,
    method  = "gudbjartsson",  # or "koay" / "moments"
)
print(f"Rician corrected → {out_rician['corrected_image']}")
print(f"Estimated σ = {out_rician['sigma_used']:.2f}")


# =============================================================================
# 4.  Gradient nonlinearity correction
# =============================================================================
# Apply to: any image used for morphometry, tractography, multi-site studies,
#           or stereotactic radiosurgery planning.
# When: early in the pipeline, before atlas-based registration.
# Not needed: for relative measurements (e.g. FA ratios, T2 ratios) within one session.
#
# Requires the gradient warp coefficients from your scanner vendor, OR
# a pre-computed displacement field from a phantom scan.
#
# Siemens: the .coef file is in /opt/siemens/mriproducts/Numaris/configs/
# GE:      request the GradientCoeff file from GE service.
# Philips: not routinely available; contact Philips application support.

out_grad = correct_gradient_nonlinearity(
    T1W,
    grad_file = GRAD_WARP,     # pre-computed displacement field NIfTI (x,y,z,3)
    outdir    = OUTDIR,
    method    = "warp",        # 'warp' for displacement field, 'coefficients' for .coef
)
# If no gradient file is available:
# out_grad = correct_gradient_nonlinearity(T1W, outdir=OUTDIR, method="none")
# This returns the image unchanged with a warning.

print(f"Gradient corrected → {out_grad['corrected_image']}")
print(f"Correction applied: {out_grad['applied']}")


# =============================================================================
# 5.  B0 distortion correction (EPI)
# =============================================================================
# Apply to: ALL EPI sequences — DWI, fMRI, DSC, DWI-based IVIM/DTI/NODDI.
# When: after Gibbs and Rician corrections, before eddy.
# Not needed: for spin-echo non-EPI sequences (IR, VFA, VIBE, TSE).
#
# Recommended protocol: acquire a blip-up and blip-down b=0 image (reversed
# phase encoding) at the start of every DWI session.  Add 30 seconds of scan time,
# eliminates ~30 mm distortion near sinuses.
#
# TotalReadoutTime is read from the JSON sidecar automatically if present.
# Check it with: json.load(open(sidecar.json))["TotalReadoutTime"]

try:
    out_b0 = correct_b0_distortion(
        DTI,
        outdir              = OUTDIR,
        method              = "topup",             # FSL topup (best accuracy)
        blip_up             = BLIP_UP,
        blip_down           = BLIP_DOWN,
        phase_encoding_dir  = "j",                # A→P (most common brain EPI at 3T)
        total_readout_time  = 0.050,              # seconds; override if not in sidecar
        brain_mask          = BRAIN_MASK,
    )
except RuntimeError as exc:                       # FSL is not installed
    print(f"skipped: {exc}")
    # Fieldmap-less fallback that needs no FSL (see the options below).
    out_b0 = correct_b0_distortion(
        DTI, outdir=OUTDIR, method="syn", t1w=T1W,
        phase_encoding_dir="j", total_readout_time=0.050,
    )
# When blip-up/down are unavailable, use a separately acquired fieldmap:
# out_b0 = correct_b0_distortion(
#     DTI, outdir=OUTDIR, method="fieldmap",
#     fieldmap="data/sub01_fmap_rad_s.nii.gz",
#     phase_encoding_dir="j",
# )
# With neither, register the EPI to the subject's T1w along the PE axis
# (fieldmap-less "SyN-SDC"; least accurate, but better than no correction):
# out_b0 = correct_b0_distortion(
#     DTI, outdir=OUTDIR, method="syn",
#     t1w="data/sub01_T1w.nii.gz", phase_encoding_dir="j",
# )

print(f"B0 corrected → {out_b0['corrected_image']}")
fieldmap_hz = out_b0.get("fieldmap_hz", "N/A")   # a path for topup, an array for syn
print(f"Fieldmap Hz  → {fieldmap_hz if isinstance(fieldmap_hz, str) else getattr(fieldmap_hz, 'shape', fieldmap_hz)}")


# =============================================================================
# 6.  Eddy current + DWI motion correction
# =============================================================================
# Apply to: ALL DTI, NODDI, DKI, FWE-DTI — any multi-direction DWI.
# When: LAST geometric correction (after Gibbs, Rician, B0 distortion).
#       Eddy assumes the remaining geometric distortions are due to eddy currents;
#       applying it before B0 correction degrades the model.
# Not needed: for single-direction DWI used only for ADC mapping.
#
# FSL eddy_openmp is strongly preferred.  The pure ANTs fallback corrects
# motion but NOT eddy current distortion — acceptable for clinical use but
# not for research-grade DTI (FA errors can be >10% near the scalp).
#
# --repol: replaces signal dropout slices (caused by motion during the
#          diffusion gradient) with predictions from the eddy model.
#          Always use for multi-band / simultaneous multi-slice data.

eddy_args = dict(
    bval_file   = BVAL,
    bvec_file   = BVEC,
    outdir      = OUTDIR,
    b0_mask     = BRAIN_MASK,
    topup_base  = str(__import__('pathlib').Path(OUTDIR) / "topup"),  # from step 5
    repol       = True,
)
try:
    out_eddy = correct_eddy_motion(
        out_b0["corrected_image"],    # pass B0-corrected image
        method = "fsl_eddy",
        **eddy_args,
    )
except RuntimeError as exc:           # FSL is not installed
    print(f"skipped: {exc}")
    out_eddy = correct_eddy_motion(out_b0["corrected_image"], method="ants", **eddy_args)
print(f"Eddy corrected → {out_eddy['corrected_image']}")
print(f"Rotated bvecs  → {out_eddy['corrected_bvecs']}")
# Always use the rotated bvec file for DTI fitting — the rigid transforms
# from motion correction rotate the effective gradient direction.


# =============================================================================
# 7.  Nyquist ghost (N/2 ghost)
# =============================================================================
# Apply to: EPI images where a ghost offset by N/2 lines is visible in the
#           background (look in the phase direction in the background air).
# When: before B0 and eddy corrections.
# Not needed: when the ghost is invisible or < 1% of image intensity.
#             Modern scanners correct this on-board; check your scanner protocol.
#
# This implementation uses self-navigation (estimates phase offset from the
# image itself).  For more accurate correction, use scanner-stored navigator
# echoes via vendor tools.

out_ghost = correct_nyquist_ghost(
    DWI,
    outdir       = OUTDIR,
    n_ref_lines  = 3,       # number of central k-space lines used for estimation
)
print(f"Ghost corrected  → {out_ghost['corrected_image']}")
print(f"Phase offset     → {np.degrees(out_ghost['phase_offset_rad']):.2f}°")
# If the ghost is < 1% of signal, the phase offset should be < 5°.


# =============================================================================
# 8.  bSSFP banding correction
# =============================================================================
# Apply to: any balanced SSFP acquisition (cardiac cine, musculoskeletal,
#           brain MR angiography, bSSFP-based T1rho/T2rho).
# When: as a post-processing combination step (before any fitting).
# Requires: at least 2 phase-cycled acquisitions (0° and 180°).
#           4 acquisitions (0°, 90°, 180°, 270°) give substantially better results.
#
# The elliptical_signal_model method requires complex-valued input (real + imag)
# and ≥4 phase cycles.  For magnitude-only data use max_intensity or sum_of_squares.

out_bssfp = correct_bssfp_banding(
    images = [BSSFP_0, BSSFP_90, BSSFP_180, BSSFP_270],
    outdir = OUTDIR,
    method = "max_intensity",       # or "sum_of_squares", "elliptical_signal_model"
)
print(f"bSSFP combined → {out_bssfp['combined_image']}")
print(f"N phases used  → {out_bssfp['n_phases']}")

# Two-phase (minimum) — 0° and 180° only:
out_bssfp_2ph = correct_bssfp_banding(
    images = [BSSFP_0, BSSFP_180],
    outdir = OUTDIR,
    method = "sum_of_squares",
)


# =============================================================================
# 9.  Slice timing correction
# =============================================================================
# Apply to: 2-D multi-slice fMRI and EPI sequences where inter-slice timing
#           matters (task fMRI with TR < 3 s, resting-state fMRI).
# When: before motion correction (SPM and FSL-FEAT convention).
#       Some groups apply it after motion correction — either order is defensible
#       but before is more common.
# Not needed: for 3-D acquisitions (single-slab), TR > 3 s, or single-band EPI
#             where each slice covers < 1/3 of the BOLD fluctuation cycle.
#
# Always check the slice order in your protocol PDF or DICOM header.
# The most common 3T brain fMRI order is interleaved ascending.

out_stc = correct_slice_timing(
    FMRI,
    tr_s         = 2.0,
    outdir       = OUTDIR,
    slice_order  = "interleaved_ascending",  # check your protocol
    ref_slice    = 0,                        # synchronise all slices to slice 0
)
print(f"STC corrected  → {out_stc['corrected_image']}")
print(f"Slice times    → {[f'{t:.3f}' for t in out_stc['slice_times_s'][:5]]} … (s)")

# With explicit slice timing from BIDS sidecar:
# import json
# times = json.load(open("data/sub01_fMRI.json"))["SliceTiming"]
# out_stc = correct_slice_timing(FMRI, tr_s=2.0, outdir=OUTDIR, slice_times=times)


# =============================================================================
# 10. B0 thermal drift correction
# =============================================================================
# Apply to: long acquisitions (>15–20 min) — spectroscopy, multi-b DWI,
#           cardiac MRI.  Drift of 0.5–2 Hz/min is common at 3T in the first
#           15 minutes after gradient warming.
# When: after other geometric corrections.
# Not needed: for acquisitions < 10 min or when the scanner has active
#             frequency stabilisation (check scanner software version).

out_drift = correct_b0_drift(
    DTI,
    outdir  = OUTDIR,
    method  = "registration",   # 'registration' when no navigator echoes stored
)
print(f"Drift corrected → {out_drift['corrected_image']}")


# =============================================================================
# 11. Dixon fat/water separation
# =============================================================================
# Apply to: body MRI (liver, breast, bone marrow, abdominal fat quantification),
#           cardiac MRI, any sequence where fat/water overlap is a problem.
# When: standalone — produces water and fat images for separate analysis.
# Not needed: for brain MRI where fat is suppressed at acquisition (CHESS/SPAIR).
#
# 2-point Dixon:
#   Choose TEs so fat and water are in-phase (TE_IP) and opposed-phase (TE_OP):
#   At 3T: TE_IP = 2.46ms, 4.92ms, 7.38ms, ...
#          TE_OP = 1.23ms, 3.69ms, 6.15ms, ...
#
# 3-point Dixon (IDEAL):
#   More robust to B0 inhomogeneity; recommended for body imaging at 3T.
#   Use 3 TEs approximately spanning [TE_OP, TE_IP, TE_OP+TE_IP].

out_2pt = correct_dixon(
    images_te = [
        (DIXON_TE1, 2.46),   # in-phase TE (ms)
        (DIXON_TE2, 1.23),   # opposed-phase TE (ms)
    ],
    outdir  = OUTDIR,
    method  = "2point",
)
print(f"Dixon water → {out_2pt['water_image']}")
print(f"Dixon fat   → {out_2pt['fat_image']}")
print(f"Fat fraction→ {out_2pt['fat_fraction']}")

# 3-point (B0-corrected) for body imaging at 3T:
out_3pt = correct_dixon(
    images_te = [
        (DIXON_TE1, 1.23),   # TE1
        (DIXON_TE2, 2.46),   # TE2 (in-phase)
        (DIXON_TE3, 3.69),   # TE3
    ],
    outdir  = OUTDIR,
    method  = "3point",
    b0_hz   = 3.0 * 42.577e6,   # 3T Larmor frequency
)
print(f"3pt B0 map → {out_3pt.get('b0_map_hz', 'N/A')}")


# =============================================================================
# 12. Physiological noise correction (RETROICOR)
# =============================================================================
# Apply to: resting-state and task fMRI, especially brainstem, thalamus,
#           regions adjacent to large vessels, and any study sensitive to
#           physiological noise (e.g. sub-cortical connectivity).
# When: after motion correction (the regressor timing must match corrected data).
# Not needed: for structural images or DWI.
#
# Requires: cardiac pulse oximetry log and respiratory bellows log recorded
#           during the scan.  These are not always acquired; check your
#           site's fMRI protocol.
#
# Number of harmonics:
#   n_cardiac=2, n_resp=2  — standard, uses 8 regressors
#   n_cardiac=3, n_resp=4  — recommended by Glover 2000 for high-field
#   More harmonics → better noise removal but more degrees of freedom lost

out_retro = correct_physiological_noise(
    FMRI,
    cardiac_log = CARDIAC_LOG,   # txt file: timestamps (s) or raw signal
    resp_log    = RESP_LOG,
    tr_s        = 2.0,
    outdir      = OUTDIR,
    n_cardiac   = 2,
    n_resp      = 2,
)
print(f"RETROICOR corrected → {out_retro['corrected_image']}")
print(f"Variance removed    → {out_retro['variance_removed']*100:.1f}%")
# Typical variance removed: 5–15% in cortex, 20–40% near major vessels.
# If variance removed > 50%, check the physiological logs for artefacts.


# =============================================================================
# 13. Complete DWI pre-processing pipeline (recommended order)
# =============================================================================
# Applies all corrections in the order recommended by Tournier et al. (2019)
# and the MRtrix3 documentation:
#   Gibbs → Rician → N4 (b=0) → B0 (topup) → Eddy
#
# Corrections are toggled with run_* flags so you can skip steps
# (e.g. if blip-up/down weren't acquired, set run_b0=False).

pipeline_args = dict(
    dwi_image           = DTI,
    bval_file           = BVAL,
    bvec_file           = BVEC,
    outdir              = OUTDIR + "/dwi_pipeline/",
    t1w                 = T1W,                # used for N4 mask generation
    blip_up             = BLIP_UP,
    blip_down           = BLIP_DOWN,
    run_n4              = True,
    run_gibbs           = True,
    run_rician          = True,
    phase_encoding_dir  = "j",
    total_readout_time  = 0.050,
)
try:
    out_pipeline = preprocess_dwi(
        run_b0   = True,                      # requires blip_up / blip_down and FSL topup
        run_eddy = True,                      # requires FSL eddy in PATH
        **pipeline_args,
    )
except RuntimeError as exc:                   # FSL is not installed
    print(f"skipped: {exc}")
    out_pipeline = preprocess_dwi(run_b0=False, run_eddy=False, **pipeline_args)

print(f"\nFull DWI pipeline:")
print(f"  Final DWI    → {out_pipeline['final_dwi']}")
print(f"  Final bvecs  → {out_pipeline['final_bvecs']}")
print(f"  Intermediate files:")
for stage, path in out_pipeline["intermediate_files"].items():
    print(f"    {stage:12s} → {path}")


# =============================================================================
# 14. Before/after visualisation
# =============================================================================

import ants

fig, axes = plt.subplots(2, 4, figsize=(18, 9))
comparisons = [
    (T1W,                              out_n4["corrected_image"],    "T1w",   "N4 Bias Corrected"),
    (DWI,                              out_gibbs["corrected_image"], "DWI b0","Gibbs Corrected"),
    (out_gibbs["corrected_image"],     out_rician["corrected_image"],"DWI b0","Rician Corrected"),
    (DIXON_TE1,                        out_2pt["water_image"],       "Dixon TE1 (IP)", "Dixon Water"),
]

for col, (before_path, after_path, before_label, after_label) in enumerate(comparisons):
    try:
        before = ants.image_read(before_path).numpy()
        after  = ants.image_read(after_path).numpy()
        z      = before.shape[2] // 2

        for row, (arr, label) in enumerate([(before, before_label), (after, after_label)]):
            ax = axes[row, col]
            sl = arr[:, :, z].T if arr.ndim == 3 else arr[:, :, z, 0].T
            ax.imshow(sl, cmap="gray", origin="lower",
                      vmin=np.percentile(sl, 2),
                      vmax=np.percentile(sl, 98))
            ax.set_title(label, fontsize=9)
            ax.axis("off")
    except Exception as e:
        axes[0, col].text(0.5, 0.5, f"(file not found)\n{e}",
                          ha="center", va="center", fontsize=7,
                          transform=axes[0, col].transAxes)
        axes[0, col].axis("off")
        axes[1, col].axis("off")

axes[0, 0].set_ylabel("Before", fontsize=11, labelpad=8)
axes[1, 0].set_ylabel("After",  fontsize=11, labelpad=8)
fig.suptitle("MRI Corrections — Before / After", fontsize=13)
fig.tight_layout()
fig.savefig(f"{OUTDIR}/corrections_comparison.png", dpi=150)
plt.close(fig)

print(f"\nAll corrected outputs written to: {OUTDIR}")
