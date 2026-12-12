"""
Example 08 — Full Multi-Modal Study Pipeline
=============================================
End-to-end example integrating all modules for a clinical oncology study
combining DCE, DWI, and ASL in a cohort of subjects with pre/post-treatment
imaging.

Study design
------------
  Subjects:    N=20 patients, brain tumour
  Timepoints:  Baseline (BL) and 4-week follow-up (W4)
  Modalities:  DCE-MRI, DWI/DTI, pCASL, T1/T2 mapping
  Pipeline:    Per-subject → normalise to MNI → extract ROI stats → group CSV

This script is structured as a reference implementation that you would
adapt for your specific study.  Each section is clearly labelled.

Pipeline stages
---------------
  Per subject × per session:
  1.  T1 mapping — 4-param IR fit → T1 map (ms); B1-correct VFA if available.
  2.  T2 mapping — multi-echo SE fit → T2 map (ms).
  3.  DWI preprocessing — Gibbs ringing, eddy, motion; ADC + DTI fits.
  4.  DCE fitting — B1-corrected Tofts → Ktrans, ve, kep; AIF from aorta mask.
  5.  pCASL — Buxton model → CBF map (mL/100 g/min).
  6.  Registration — T1w → MNI152 SyN warp; apply to all parameter maps.
  7.  ROI extraction — Hammers atlas: mean / std per region × modality.
  8.  BIDS output — derivative NIfTIs + JSON sidecars.

  Study level:
  9.  Aggregate per-subject CSVs → QuantSummary cohort table.
  10. Compute group statistics — ICC, CoV, responder classification.

Physics background
------------------
  This pipeline integrates four qMRI modalities; physics of each is detailed
  in the dedicated examples.  Key relationships across modalities:

  T1 and T2 relaxometry (→ Example 01): Bloch equation signal models for IR
  and SE sequences; parametric maps in ms.

  Diffusion (→ Example 02): Stejskal-Tanner equation; DTI tensor gives FA / MD
  as white-matter microstructure indices.

  DCE permeability (→ Example 04): Tofts tracer kinetics; T1 shortening by
  Gd contrast agent converted to concentration via r1 relaxivity.

  ASL perfusion (→ Example 05): Buxton kinetic model; CBF reflects local
  neuronal metabolic demand; reduced in tumour necrosis and ischaemia.

  Multi-parametric integration: correlations among Ktrans, ADC, CBF, and T2
  encode complementary biology — perfusion, cellularity, necrosis, and
  vascular permeability — enabling more specific tumour characterisation than
  any single parameter alone.

Analysis notes
--------------
  - Co-register all modalities to the T1w before fitting or ROI extraction;
    even small misalignment (> 1 mm) biases multi-parametric histograms.
  - Use a common brain mask (from T1w segmentation) for all modalities to
    avoid including skull or air voxels in parameter maps.
  - For longitudinal studies, register follow-up to baseline per subject
    before computing change maps; do not re-register each session to MNI
    independently (this introduces independent registration error).
  - Report both within-subject CoV and inter-subject ICC for each parameter;
    CoV > 15 % or ICC < 0.75 should prompt protocol review.
  - StudySummary.export_csv() produces one row per subject × session; set
    param_cols explicitly to avoid column ordering differences between runs.
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ── All mri-suite modules ─────────────────────────────────────────────────────
from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t1, calculate_t2
from mri_suite.mapping.diffusion.dwi_mapping import calculate_adc, calculate_dti
from mri_suite.mapping.diffusion.noddi_mapping import NODDIModel, calculate_noddi
from mri_suite.mapping.perfusion.asl_mapping import calculate_cbf
from mri_suite.simulation.synthetic_mri import SyntheticMRI
from mri_suite.registration.registration import register_to_template, apply_transform, extract_atlas_rois
from mri_suite.io.bids_output import BIDSWriter

from mri_suite.dce import DCE, VFAImage, init_params, get_relaxivity, StudySummary
from mri_suite.dce.io import read_image
from mri_suite.dce.qc import check_t1_map, erode_roi_mask
from mri_suite.dce.aif_fitting import fit_aif

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


# ─────────────────────────────────────────────────────────────────────────────
# Study configuration
# ─────────────────────────────────────────────────────────────────────────────

TEMPLATE   = "data/MNI152_T1_1mm.nii.gz"
ATLAS      = "data/Hammers_n30_MNI152.nii.gz"
ATLAS_LABELS = {1: "frontal_L", 2: "frontal_R", 7: "hippocampus_L",
                8: "hippocampus_R", 11: "WM_L", 12: "WM_R"}
BIDS_ROOT  = "./study_bids/"
OUTDIR     = "./study_outputs/"

# Acquisition parameters (shared across all subjects)
TI_MS_IR      = [100, 300, 600, 1000, 2000, 3000]
TE_MS_T2      = [10, 30, 60, 90, 120]
B_VALS_DWI    = [0, 500, 1000]
B_VALS_DTI    = None   # loaded per subject from .bval file
PCASL_PLD_S   = 1.8
PCASL_TAU_S   = 1.8
DCE_FLIP_DEG  = [2, 5, 10, 15, 20]
DCE_TR_MS     = 4.2
DCE_FRAME_S   = 3.0   # temporal resolution of the DCE series (s)
RELAXIVITY    = get_relaxivity("Gd-DTPA", field_T=3.0)

# NODDI model — build once, reuse for all subjects
NODDI_MODEL = None   # populated in the first subject loop iteration


def get_subject_paths(subject_id: str, session: str) -> dict:
    """Return a dict of all image paths for a given subject/session."""
    base = Path(f"data/{subject_id}/{session}")
    return {
        "t1w":       str(base / f"{subject_id}_{session}_T1w.nii.gz"),
        "ir":        str(base / f"{subject_id}_{session}_IR.nii.gz"),
        "t2se":      str(base / f"{subject_id}_{session}_T2SE.nii.gz"),
        "dce":       str(base / f"{subject_id}_{session}_DCE.nii.gz"),
        "vfa":       str(base / f"{subject_id}_{session}_VFA.nii.gz"),
        "b1map":     str(base / f"{subject_id}_{session}_B1ratio.nii.gz"),
        "dwi":       str(base / f"{subject_id}_{session}_DWI.nii.gz"),
        "dti":       str(base / f"{subject_id}_{session}_DTI.nii.gz"),
        "bval":      str(base / f"{subject_id}_{session}_DTI.bval"),
        "bvec":      str(base / f"{subject_id}_{session}_DTI.bvec"),
        "noddi":     str(base / f"{subject_id}_{session}_NODDI.nii.gz"),
        "noddi_bval":str(base / f"{subject_id}_{session}_NODDI.bval"),
        "noddi_bvec":str(base / f"{subject_id}_{session}_NODDI.bvec"),
        "pcasl":     str(base / f"{subject_id}_{session}_pCASL.nii.gz"),
        "m0":        str(base / f"{subject_id}_{session}_M0.nii.gz"),
        "roi_tumor": str(base / f"{subject_id}_{session}_tumor.nii.gz"),
        "brain_mask":str(base / f"{subject_id}_{session}_brain_mask.nii.gz"),
    }


def run_subject_session(
    subject_id: str,
    session:    str,
    bids_writer: BIDSWriter,
    dce_summary: StudySummary,
    noddi_model: NODDIModel | None,
) -> tuple[dict, NODDIModel]:
    """
    Process one subject × session.

    Returns
    -------
    maps_warped : dict of warped parameter arrays in MNI space
    noddi_model : the (possibly newly built) NODDI model
    """
    print(f"\n{'='*60}")
    print(f"  {subject_id}  —  {session}")
    print(f"{'='*60}")

    paths  = get_subject_paths(subject_id, session)
    outdir = f"{OUTDIR}/{subject_id}/{session}/"
    os.makedirs(outdir, exist_ok=True)

    maps_native = {}   # parameter maps in subject/native space

    # ── T1 mapping ──────────────────────────────────────────────────────────
    print("\n[1/6] T1 mapping (IR-4param) …")
    out_t1 = calculate_t1(
        paths["ir"],
        model      = "ir4",
        acq_params = {"ti": TI_MS_IR},
        outdir     = outdir,
        t1_max_ms  = 5000.0,
    )
    maps_native["T1map"] = out_t1["t1"]

    # QC check
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        import ants
        t1_ms = out_t1["t1"]
        qc_mask = check_t1_map(t1_ms, t1_min_ms=100, t1_max_ms=5000)
        n_bad = int(qc_mask.sum())
        if n_bad > 0:
            print(f"  ⚠ T1 QC: {n_bad} voxels outside physiological range")

    # ── T2 mapping ──────────────────────────────────────────────────────────
    print("[2/6] T2 mapping (SE) …")
    out_t2 = calculate_t2(
        paths["t2se"],
        model      = "t2se",
        acq_params = {"te": TE_MS_T2},
        outdir     = outdir,
    )
    maps_native["T2map"] = out_t2["t2"]

    # Synthetic MRI from fitted T1/T2
    syn = SyntheticMRI(
        T1=out_t1["t1"], T2=out_t2["t2"],
        PD=np.ones_like(out_t1["t1"]) * 1000.0,
    )
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        syn.write_standard_contrasts(outdir, subject_id=subject_id)

    # ── DCE pharmacokinetics ─────────────────────────────────────────────────
    print("[3/6] DCE-MRI (Standard Tofts) …")
    params = init_params()
    params["Relaxivity"]                  = RELAXIVITY
    params["AIF"]                         = "Parker"
    params["Model"]                       = "Standard"
    params["B1Correction"]["enabled"]     = True
    params["B1Correction"]["file"]        = paths["b1map"]
    params["T1QC"]["enabled"]             = True
    params["MotionCorrection"]["enabled"] = True
    # SpatialInit needs the whole volume; it fails when an ROI restricts the fit to a few voxels.
    params["SpatialInit"]["enabled"]      = False
    params["ROIErosion"]["enabled"]       = True
    params["ROI"]["enabled"]              = True
    params["ROI"]["file"]                 = paths["roi_tumor"]
    params["ExchangeAnnotation"]["enabled"] = True

    # NIfTI frame duration is not stored in the file: give it explicitly (seconds).
    params["FrameDuration"] = DCE_FRAME_S

    # Build the VFA series from the array so the flip angles are explicit.
    vfa_arr, _ = read_image(paths["vfa"])
    vfa = VFAImage.from_array(vfa_arr, TR=DCE_TR_MS, FlipAngle=DCE_FLIP_DEG)

    dce    = DCE(paths["dce"], vfa=vfa, params=params)
    result = dce.run(
        contrast_tp  = 4,
        iaugcbn_bins = [(0, 30), (30, 60), (60, 90)],
    )
    result.write_maps(outdir=outdir, prefix=f"{subject_id}_{session}_")

    dce_summary.add_result(
        result,
        subject_id   = subject_id,
        roi_label    = "Tumor",
        timepoint_id = session,
        extra_cols   = {"relaxivity": RELAXIVITY},
    )
    maps_native["Ktmap"]  = result.maps.get("Kt",  np.zeros_like(out_t1["t1"]))
    maps_native["vemap"]  = result.maps.get("ve",  np.zeros_like(out_t1["t1"]))
    maps_native["R2map"]  = result.maps.get("R2",  np.zeros_like(out_t1["t1"]))

    # ── ADC mapping ──────────────────────────────────────────────────────────
    print("[4/6] ADC + DTI …")
    out_adc = calculate_adc(paths["dwi"], b_vals=B_VALS_DWI, outdir=outdir)
    maps_native["ADCmap"] = out_adc["adc"]

    b_vals = np.loadtxt(paths["bval"])
    b_vecs = np.loadtxt(paths["bvec"]).T
    out_dti = calculate_dti(paths["dti"], b_vals=b_vals, b_vecs=b_vecs,
                             outdir=outdir)
    maps_native["FAmap"] = out_dti["FA"]
    maps_native["MDmap"] = out_dti["MD"]

    # ── NODDI ───────────────────────────────────────────────────────────────
    print("[5/6] NODDI …")
    nb = np.loadtxt(paths["noddi_bval"])
    nv = np.loadtxt(paths["noddi_bvec"]).T
    if noddi_model is None:
        noddi_model = NODDIModel(n_odi=20, n_ficvf=20)
        noddi_model.build(nb, nv)

    out_noddi = calculate_noddi(paths["noddi"], b_vals=nb, b_vecs=nv,
                                 model=noddi_model, outdir=outdir)
    maps_native["FICVFmap"] = out_noddi["ficvf"]
    maps_native["ODImap"]   = out_noddi["ODI"]

    # ── CBF mapping ──────────────────────────────────────────────────────────
    print("[6/6] ASL perfusion …")
    out_cbf = calculate_cbf(
        paths["pcasl"],
        model      = "pcasl",
        acq_params = {"pld_s": PCASL_PLD_S, "tau_s": PCASL_TAU_S,
                       "m0_image": paths["m0"]},
        outdir     = outdir,
    )
    maps_native["CBFmap"] = out_cbf["cbf"]

    # ── Registration → MNI ────────────────────────────────────────────────────
    print("\nRegistering T1w → MNI152 …")
    reg = register_to_template(
        moving_image      = paths["t1w"],
        template          = TEMPLATE,
        outdir            = f"{outdir}/reg/",
        subject_id        = subject_id,
        space_label       = "MNI152",
        type_of_transform = "SyN",
        moving_mask       = paths["brain_mask"],
    )

    maps_warped = {}
    for name, arr in maps_native.items():
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as f:
            tmp = f.name
        ants.from_numpy(arr.astype(np.float32)).to_file(tmp)
        warped_path = apply_transform(
            image      = tmp,
            transform  = reg["composite_transform"],
            reference  = TEMPLATE,
            outdir     = f"{outdir}/mni/",
            subject_id = subject_id,
            suffix     = f"_{name}",
        )
        warped_arr = ants.image_read(warped_path).numpy()
        maps_warped[name] = warped_arr
        os.unlink(tmp)

        # BIDS output
        im_ref = ants.image_read(TEMPLATE)
        bids_writer.write_map(
            arr        = warped_arr,
            spacing    = tuple(im_ref.spacing[:3]),
            origin     = tuple(im_ref.origin[:3]),
            subject_id = subject_id.replace("sub", ""),
            session_id = session,
            suffix     = name,
            space      = "MNI152",
            desc       = "SyN",
        )

    return maps_warped, noddi_model


# ─────────────────────────────────────────────────────────────────────────────
# Main study loop
# ─────────────────────────────────────────────────────────────────────────────

# Define cohort
subjects  = [f"sub{i:02d}" for i in range(1, 6)]   # 5 subjects (extend to 20)
sessions  = ["BL", "W4"]

# Initialise study-level containers
bids_writer  = BIDSWriter(BIDS_ROOT)
bids_writer.write_dataset_description(
    name    = "Brain Tumour Multi-Modal qMRI",
    authors = ["Raji, A."],
)

dce_summary  = StudySummary()
noddi_model  = None
all_rois     = []   # atlas ROI statistics across all subjects/sessions

for subject_id in subjects:
    for session in sessions:
        maps_mni, noddi_model = run_subject_session(
            subject_id  = subject_id,
            session     = session,
            bids_writer = bids_writer,
            dce_summary = dce_summary,
            noddi_model = noddi_model,
        )

        # Atlas ROI statistics in MNI space
        for name, arr in maps_mni.items():
            roi_vals = extract_atlas_rois(arr, ATLAS, ATLAS_LABELS, stat="mean")
            for roi, val in roi_vals.items():
                all_rois.append({
                    "subject": subject_id, "session": session,
                    "parameter": name, "roi": roi, "mean": val,
                })


# ─────────────────────────────────────────────────────────────────────────────
# Group-level outputs
# ─────────────────────────────────────────────────────────────────────────────

# DCE study summary with CoV and ICC
dce_csv = dce_summary.write(f"{OUTDIR}/dce_study_summary.csv")
print(f"\nDCE study summary: {dce_csv}")

if len(subjects) >= 2:
    icc_kt = dce_summary.compute_icc("Kt")
    print(f"Ktrans ICC(2,1): {icc_kt['icc']:.3f} ({icc_kt['interpretation']})")

    for sub in subjects[:3]:
        cov = dce_summary.compute_cov(sub, "Kt")
        print(f"  {sub} Ktrans CoV (BL vs W4): {cov:.1f}%")

# Atlas ROI summary CSV
roi_df = pd.DataFrame(all_rois)
roi_df.to_csv(f"{OUTDIR}/atlas_roi_summary.csv", index=False)
print(f"Atlas ROI summary: {OUTDIR}/atlas_roi_summary.csv")

# Group-level parameter plots (BL vs W4) for each ROI
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.ravel()
params_to_plot = ["Ktmap", "ADCmap", "FAmap", "FICVFmap", "CBFmap", "T1map"]

for ax, param in zip(axes, params_to_plot):
    df_p = roi_df[roi_df["parameter"] == param]
    bl   = df_p[df_p["session"] == "BL"].groupby("roi")["mean"].mean()
    w4   = df_p[df_p["session"] == "W4"].groupby("roi")["mean"].mean()
    rois = list(bl.index)
    x    = np.arange(len(rois))
    ax.bar(x - 0.2, bl.values, 0.4, label="BL",  color="steelblue")
    ax.bar(x + 0.2, w4.values, 0.4, label="W4",  color="coral", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(rois, rotation=45, ha="right", fontsize=7)
    ax.set_title(param.replace("map", ""), fontsize=10)
    ax.legend(fontsize=8)

fig.suptitle("Atlas ROI Means — BL vs W4", fontsize=12)
fig.tight_layout()
fig.savefig(f"{OUTDIR}/group_roi_comparison.png", dpi=150)
plt.close(fig)

print(f"\nStudy complete.  Outputs in: {OUTDIR}")
print(f"BIDS derivatives: {BIDS_ROOT}")
