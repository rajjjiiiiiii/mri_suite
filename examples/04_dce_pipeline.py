"""
Example 04 — Full DCE-MRI Pipeline (pydce)
===========================================
Covers the complete workflow from raw signal to pharmacokinetic maps,
including all corrections and QC checks introduced in recent sessions.

Pipeline stages
---------------
  1.  Relaxivity lookup for the specific agent and field strength
  2.  Parameter configuration — B1, RF spoiling, bolus delay, spatial init
  3.  Standard Tofts run with all QC enabled
  4.  Extended Tofts with AIC-based model selection
  5.  Bi-exponential AIF fitting from a measured IDIF
  6.  Binned IAUGCbn (0–30 s, 30–60 s, 60–90 s)
  7.  Semi-quantitative enhancement metrics + CSV export
  8.  Exchange regime annotation (PS vs Ktrans, flow-limited classification)
  9.  Study-level summary CSV with CoV and ICC
  10. BIDS output

Expected outputs
----------------
  ./dce/     Parameter maps: Kt, ve, kep, R2, ChiSq, IAUGCBN, tau, ...
  ./dce/     Binned IAUGCBN: IAUGCBN_0-30s.nii, ...
  ./dce/     semiquant.csv, param_maps.png, AIF.png
  ./bids/    BIDS derivative NIfTIs + dataset_description.json
  study_summary.csv

Physics background
------------------
  DCE signal arises from T1 shortening caused by the gadolinium-based contrast
  agent.  Signal enhancement is converted to contrast-agent concentration via:
    1 / T1(t) = 1 / T1,0 + r1 · [CA](t)      (r1 in s⁻¹·mM⁻¹, agent-specific)

  Standard Tofts model (Tofts 1991, J Magn Reson Imaging 1:357):
    Ct(t) = Ktrans · ∫₀ᵗ Cp(τ) · exp(−kep · (t−τ)) dτ
  where Ktrans is the volume transfer constant [min⁻¹], kep = Ktrans / ve is
  the rate constant [min⁻¹], and ve is the extravascular extracellular space
  fraction [dimensionless].

  Extended Tofts model adds an intravascular term:
    Ct(t) = vp · Cp(t) + Ktrans · ∫₀ᵗ Cp(τ) · exp(−kep · (t−τ)) dτ
  capturing the plasma volume contribution vp in high-permeability tissues.

  The arterial input function (AIF) Cp(t) is measured from a vascular
  structure (aorta, sagittal sinus) or approximated by the population-averaged
  Parker AIF (Parker 2006, MRM 56:993).

  IAUGC (initial area under the gadolinium curve) is a model-free surrogate
  for Ktrans; binned IAUGC at 0–30 / 30–60 / 60–90 s captures early kinetics
  without requiring AIF measurement.

Analysis notes
--------------
  - Acquire ≥ 4 pre-contrast dynamics to stabilise baseline; a dedicated VFA
    T10 map is preferred over single-point T10 estimation from DCE signal.
  - Always apply B1 correction to the T10 map before fitting; a 10 % T1 error
    propagates roughly linearly into Ktrans.
  - recirculation_index() should be < 0.3; higher values indicate AIF
    contamination from contrast recirculation or poor bolus timing.
  - Use the extended Tofts model for high-permeability tissues (tumour core,
    active inflammation) or when pre-bolus T1 > 1 500 ms.
  - Report Ktrans in min⁻¹ and ve as a unitless fraction [0–1]; avoid
    reporting kep in isolation as it has larger propagated uncertainty.
  - Temporal resolution ≤ 5 s/frame is recommended for accurate AIF sampling;
    coarser sampling biases Ktrans upward.
"""

import logging

import numpy as np
import matplotlib.pyplot as plt

# ── pydce imports ─────────────────────────────────────────────────────────────
from mri_suite.dce import DCE, VFAImage, init_params, get_relaxivity, StudySummary
from mri_suite.dce.aif_fitting import fit_aif
from mri_suite.dce.io import nifti_read
from mri_suite.dce.t1 import register_vfa_series
from mri_suite.dce.qc import (
    recirculation_index,
    annotate_exchange_regime,
    erode_roi_mask,
    check_t1_map,
)
from mri_suite.io.bids_output import BIDSWriter

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

DCE_IMAGE   = "data/sub01_DCE.nii.gz"
VFA_IMAGE   = "data/sub01_VFA.nii.gz"
B1_MAP      = "data/sub01_B1ratio.nii.gz"   # actual/nominal FA ratio
ROI_MASK    = "data/sub01_tumor.nii.gz"
AORTA_MASK  = "data/sub01_aorta.nii.gz"
OUTDIR      = "./dce/"
BIDS_ROOT   = "./bids/"
SUBJECT_ID  = "sub01"
SESSION_ID  = "BL"


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Relaxivity — look up for specific agent and field strength
# ─────────────────────────────────────────────────────────────────────────────
# Always use the appropriate r1 value for your agent and scanner.
# Using the wrong value introduces a systematic scale error in all Kt maps.

r1 = get_relaxivity(agent="Gd-DTPA", field_T=3.0)
print(f"Gd-DTPA relaxivity at 3T: {r1:.2f} mM⁻¹ s⁻¹")
# Output: Gd-DTPA relaxivity at 3T: 4.50 mM⁻¹ s⁻¹


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Standard Tofts with all corrections enabled
# ─────────────────────────────────────────────────────────────────────────────

params = init_params()

# Contrast agent
params["Relaxivity"]  = r1
params["Hematocrit"]  = 0.45

# Kinetic model
params["Model"] = "Standard"      # Ktrans + ve
params["AIF"]   = "Parker"        # population AIF (human, blood)

# T1 mapping corrections
params["B1Correction"]["enabled"] = True
params["B1Correction"]["file"]    = B1_MAP     # corrects VFA flip angles

params["RFSpoilingCorrection"]["enabled"]  = True
params["RFSpoilingCorrection"]["phi0_deg"] = 117.0   # scanner RF spoiling increment

# VFA inter-frame registration (corrects motion between flip-angle acquisitions)
params["VFARegistration"]["enabled"]          = True
params["VFARegistration"]["type_of_transform"] = "Rigid"

# T1 QC — warns if T1 values outside physiological range [100, 5000] ms
params["T1QC"]["enabled"]    = True
params["T1QC"]["t1_min_ms"]  = 100.0
params["T1QC"]["t1_max_ms"]  = 5000.0

# Motion correction of DCE series (ANTs QuickRigid, per-frame)
params["MotionCorrection"]["enabled"] = True

# Bolus arrival delay per voxel
params["BolusDelay"]["enabled"]   = True
params["BolusDelay"]["tau_max_s"] = 30.0

# Spatial Ktrans initialisation (seeds p0 from AUC-ratio pre-estimate)
# NOTE: currently left off: with an ROI smaller than the volume the seed map has one
# value per ROI voxel and cannot be smoothed in 3-D (reshape error in fitting.py).
params["SpatialInit"]["enabled"]         = False
params["SpatialInit"]["smooth_fwhm_vox"] = 2.0

# Fit retry on failure (widens bounds once before writing NaN)
params["FitRetry"]["enabled"]     = True
params["FitRetry"]["bound_scale"] = 5.0

# ROI erosion (removes 1 voxel of boundary to mitigate partial volume)
params["ROIErosion"]["enabled"]        = True
params["ROIErosion"]["erosion_voxels"] = 1

# Tissue ROI
params["ROI"]["enabled"] = True
params["ROI"]["file"]    = ROI_MASK
params["ROI"]["label"]   = None   # None = all non-zero voxels

# Exchange regime annotation (requires plasma flow estimate)
params["ExchangeAnnotation"]["enabled"]          = True
params["ExchangeAnnotation"]["flow_rate_ml_min"] = 50.0   # mL/min/100g

# Frame duration (s).  DICOM input gets it from the AcquisitionTime tags; a NIfTI
# series has none, so state it (the temporal resolution of your DCE acquisition).
params["FrameDuration"] = 5.0

# VFA series for T10.  A NIfTI VFA file is read here (TR and flip angles come from
# its JSON sidecar) and registered across flip angles, then handed over as an object.
vfa_array, vfa_header = nifti_read(VFA_IMAGE)
vfa_array = register_vfa_series(vfa_array, type_of_transform="Rigid")
vfa = VFAImage.from_array(
    vfa_array, TR=vfa_header["RepetitionTime"], FlipAngle=vfa_header["FlipAngle"]
)

dce = DCE(DCE_IMAGE, vfa=vfa, params=params)

# Run with binned IAUGCbn
result = dce.run(
    contrast_tp  = 4,                                      # last pre-contrast frame
    iaugcbn_bins = [(0, 30), (30, 60), (60, 90), (0, 90)],
)

print("\nParameter maps available:")
for k, v in result.maps.items():
    print(f"  {k:20s}  shape={v.shape}  range=[{v[v>0].min():.3f}, {v[v>0].max():.3f}]"
          if (v > 0).any() else f"  {k:20s}  (all zero)")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Write standard outputs
# ─────────────────────────────────────────────────────────────────────────────

outfiles, series_uids = result.write_maps(
    outdir          = OUTDIR,
    prefix          = f"{SUBJECT_ID}_",
    save_inputs_pkl = True,   # save Inputs.pkl for debugging
)
print(f"\nParameter maps written: {list(outfiles.keys())}")

# Write binned IAUGCbn — 3-D per bin + 4-D stack
bin_files = result.write_iaugcbn_bins(
    outdir  = OUTDIR,
    prefix  = f"{SUBJECT_ID}_",
    save_4d = True,
)
print(f"Binned IAUGCBN files: {list(bin_files.keys())}")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Semi-quantitative enhancement metrics
# ─────────────────────────────────────────────────────────────────────────────
# Computed directly from the raw signal curve (no T1 map or AIF needed).
# Useful as sanity checks and for studies without VFA T1 mapping.

import ants
raw_signal = ants.image_read(DCE_IMAGE).numpy()   # (x, y, z, t)

metrics = result.compute_semiquant(
    signal_4d     = raw_signal,
    contrast_index = 4,
    outfile        = f"{OUTDIR}/{SUBJECT_ID}_semiquant.csv",
    roi_label      = "Tumor",
)

print("\nSemi-quantitative metrics (ROI mean):")
roi = metrics["max_enhancement"] > 0
print(f"  Min enhancement:  {metrics['min_enhancement'][roi].mean():.1f} %")
print(f"  Max enhancement:  {metrics['max_enhancement'][roi].mean():.1f} %")
print(f"  Wash-in rate:     {metrics['wash_in_rate'][roi].mean():.3f} % s⁻¹")
print(f"  Wash-out rate:    {metrics['wash_out_rate'][roi].mean():.3f} % s⁻¹")
print(f"  Time to max:      {metrics['time_to_max'][roi].mean():.1f} s")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Extended Tofts with AIC model selection
# ─────────────────────────────────────────────────────────────────────────────
# Fits both Standard and Extended Tofts per voxel and selects the better
# model based on AIC.  Use when you expect heterogeneous tissue with
# variable plasma volume (e.g. highly vascular tumours).

params_ext = init_params()
params_ext["Relaxivity"]                = r1
params_ext["AIF"]                       = "Parker"
params_ext["Model"]                     = "Standard"   # start from Standard
params_ext["ModelSelection"]["enabled"] = True          # AIC selection enables Extended

params_ext["ROI"]["enabled"] = True
params_ext["ROI"]["file"]    = ROI_MASK

params_ext["FrameDuration"]             = 5.0
dce_ext = DCE(DCE_IMAGE, vfa=vfa, params=params_ext)
result_ext = dce_ext.run(contrast_tp=4)

if "ModelSelected" in result_ext.maps:
    n_ext = int((result_ext.maps["ModelSelected"] > 0.5).sum())
    n_roi = int((result_ext.maps["Kt"] > 0).sum())
    print(f"\nAIC model selection: {n_ext}/{n_roi} voxels prefer Extended Tofts "
          f"({100*n_ext/max(n_roi,1):.0f}%)")
    print(f"  ΔAIC median: {np.median(result_ext.maps['DeltaAIC'][result_ext.maps['Kt']>0]):.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Bi-exponential IDIF fitting
# ─────────────────────────────────────────────────────────────────────────────
# When the aorta is visible in the FOV, measure the AIF directly and
# smooth it by fitting a bi-exponential model before using it for Tofts.
# This removes noise that would otherwise propagate into Kt estimates.

params_idif = init_params()
params_idif["Relaxivity"] = r1
params_idif["Model"]      = "Standard"
params_idif["FrameDuration"] = 5.0

# Step 1: run with aorta IDIF to extract the raw Cp curve
params_idif["IDIF"]["enabled"] = True
params_idif["IDIF"]["file"]    = AORTA_MASK

params_idif["FixedT1"]["enabled"] = True
params_idif["FixedT1"]["Tissue"]  = 1400.0   # ms  brain tissue T1
params_idif["FixedT1"]["IDIF"]    = 1650.0   # ms  blood T1

# Motion correction registers every frame to the first.  Across the bolus the
# vessel's contrast changes sharply, and the registration can shift a small
# vessel mask off the vessel, which corrupts Cp(t).  This run only reads the
# IDIF, so it is off here; for data with real motion, register the series once
# and pass the registered image.
params_idif["MotionCorrection"]["enabled"] = False

dce_idif_raw = DCE(DCE_IMAGE, vfa=None, params=params_idif)
result_raw   = dce_idif_raw.run(contrast_tp=4)

# Step 2: fit bi-exponential to the measured Cp curve
t  = result_raw.inputs.t    # seconds
cp = result_raw.inputs.Cp   # mM  — raw IDIF

cp_fit, aif_params, fig_aif = fit_aif(
    t, cp,
    smooth_window = 3,          # pre-smooth 3 frames before fitting
    use_global    = True,       # differential evolution for robustness
    plot          = True,
)
fig_aif.savefig(f"{OUTDIR}/AIF_biexp_fit.png", dpi=150)
plt.close(fig_aif)

print(f"\nBi-exp AIF fit:  RMSE={aif_params['rmse']:.4f}  R²={aif_params['r2']:.4f}")
print(f"  t0={aif_params['t0']:.1f}s  m1={aif_params['m1']:.4f}s⁻¹  m2={aif_params['m2']:.4f}s⁻¹")

# AIF recirculation check before using the fitted curve
recirc = recirculation_index(cp, t, contrast_index=4)
if recirc["detected"]:
    print(f"  ⚠ Recirculation detected: second peak = "
          f"{recirc['recirculation_fraction']:.0%} of first pass")
else:
    print("  ✓ No significant recirculation detected")

# Step 3: re-run Tofts using the smoothed bi-exp AIF
params_biexp = init_params()
params_biexp["Relaxivity"]  = r1
params_biexp["AIF"]         = "BiExp"
params_biexp["AIFParams"]   = aif_params
params_biexp["FrameDuration"] = 5.0
params_biexp["ROI"]["enabled"] = True
params_biexp["ROI"]["file"]    = ROI_MASK
params_biexp["FixedT1"]["enabled"] = True
params_biexp["FixedT1"]["Tissue"]  = 1400.0

dce_biexp = DCE(DCE_IMAGE, vfa=None, params=params_biexp)
result_biexp = dce_biexp.run(contrast_tp=4)
result_biexp.write_maps(outdir=f"{OUTDIR}/biexp_aif/", prefix=f"{SUBJECT_ID}_biexp_")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Exchange regime annotation
# ─────────────────────────────────────────────────────────────────────────────

if "ExchangeRegime" in result.maps:
    regime = result.maps["ExchangeRegime"]
    roi    = result.maps["Kt"] > 0
    n_fl   = int((regime[roi] == 1).sum())
    n_int  = int((regime[roi] == 2).sum())
    n_pl   = int((regime[roi] == 3).sum())
    n_roi  = int(roi.sum())
    print(f"\nExchange regime (N={n_roi}):")
    print(f"  Flow-limited:        {n_fl} ({100*n_fl/max(n_roi,1):.0f}%) — Kt ≈ F")
    print(f"  Intermediate:        {n_int} ({100*n_int/max(n_roi,1):.0f}%)")
    print(f"  Permeability-limited:{n_pl} ({100*n_pl/max(n_roi,1):.0f}%) — Kt ≈ PS")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  BIDS-compliant output
# ─────────────────────────────────────────────────────────────────────────────

writer = BIDSWriter(BIDS_ROOT, pipeline_name="mri-suite-dce")
writer.write_dataset_description(
    name    = "DCE-MRI Pharmacokinetic Maps",
    authors = ["Raji, A.", "Collaborator, B."],
)

bids_paths = writer.write_maps_from_dict(
    maps       = {k: v for k, v in result.maps.items() if v.ndim == 3},
    spacing    = result.header["Spacing"][:3],
    origin     = result.header["Origin"][:3],
    subject_id = "01",
    session_id = SESSION_ID,
    space      = "individual",
    desc       = "StandardTofts",
    meta       = {
        "Units":         "min-1 or fraction",
        "ContrastAgent": "Gd-DTPA",
        "FieldStrength": "3T",
        "Relaxivity":    r1,
    },
)
print(f"\nBIDS outputs: {len(bids_paths)} files → {BIDS_ROOT}")


# ─────────────────────────────────────────────────────────────────────────────
# 9.  Study-level summary CSV with CoV and ICC
# ─────────────────────────────────────────────────────────────────────────────

# Simulate adding results from multiple subjects and two timepoints
summary = StudySummary()
summary.add_result(result, subject_id="sub01", roi_label="Tumor",
                   timepoint_id="BL",
                   extra_cols={"scanner": "Prisma", "dose_mmol_kg": 0.1})

# Add a simulated follow-up result (in practice: load and run for sub01 FU)
result_fu = result   # placeholder — use actual follow-up result
summary.add_result(result_fu, subject_id="sub01", roi_label="Tumor",
                   timepoint_id="W4")

csv_path = summary.write("study_summary.csv")
print(f"\nStudy summary written to: {csv_path}")

# Test-retest reproducibility
cov = summary.compute_cov("sub01", param="Kt")
print(f"Ktrans CoV (sub01 BL vs W4): {cov:.1f}%")

# ICC requires ≥2 subjects with ≥2 sessions — add more results first in practice
# icc = summary.compute_icc(param="Kt")
# print(f"ICC(2,1) for Ktrans: {icc['icc']:.3f} ({icc['interpretation']})")


# ─────────────────────────────────────────────────────────────────────────────
# 10.  QC visualisation
# ─────────────────────────────────────────────────────────────────────────────

z    = result.maps["Kt"].shape[2] // 2
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
axes = axes.ravel()

plot_specs = [
    ("Kt",            "Ktrans (min⁻¹)",   "hot",     (0, 0.5)),
    ("ve",            "ve",               "Blues",   (0, 1.0)),
    ("kep",           "kep (min⁻¹)",      "hot",     (0, 1.0)),
    ("vp",            "vp",               "Greens",  (0, 0.15)),
    ("R2",            "R²",               "RdYlGn",  (0, 1.0)),
    ("ChiSq",         "χ²",               "gray",    (0, 3.0)),
    ("IAUGCBN",       "IAUGCBN (0–90 s)", "plasma",  (0, 5.0)),
    ("KtveCondMask",  "Conditioning mask","Reds",    (0, 1.0)),
]

for ax, (key, label, cmap, clim) in zip(axes, plot_specs):
    if key in result.maps:
        arr = result.maps[key][:, :, z].T
    else:
        arr = np.zeros((10, 10))
    im = ax.imshow(arr, cmap=cmap, origin="lower", vmin=clim[0], vmax=clim[1])
    ax.set_title(label, fontsize=9)
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

fig.suptitle(f"DCE Parameter Maps — {SUBJECT_ID} — Slice {z}")
fig.tight_layout()
fig.savefig(f"{OUTDIR}/param_maps_qc.png", dpi=150)
plt.close(fig)

print(f"\nAll DCE outputs written to: {OUTDIR}")
print(f"BIDS derivatives: {BIDS_ROOT}")
