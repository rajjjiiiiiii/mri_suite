"""
Example 12 — Species Adaptation (human / NHP / rodent)
=======================================================
Shows how to adapt every pipeline in the suite for non-human primate (NHP)
and rodent (rat / mouse) studies alongside standard human workflow.

The key rule: physics-based models (Tofts, Buxton, NODDI) work unchanged
across species, but physical constants (T1 blood, CBF range, diffusivity)
and analysis infrastructure (templates, atlases, DL models) are
species-specific.

Pipeline stages
---------------
  A) Load species-appropriate physical constants via get_species_params().
  B) Run the qMRI pipeline module with those species-specific parameters.
  C) Apply species-specific bias field correction (N4_PARAMS per species).
  D) Register to the correct species template (SPECIES_TEMPLATES lookup).
  E) Extract atlas ROI statistics using species-matched label maps.

Physics background
------------------
  MRI signal models (Bloch equations, tracer kinetics, diffusion tensor) are
  species-independent — the physics is identical.  What changes across species
  are the numerical values of biophysical constants:

  T1 blood (T1b) — governs ASL labelling efficiency time window:
    Human:   T1b ≈ 1.65 s  (3T)
    NHP:     T1b ≈ 1.80 s  (3T, longer due to higher haematocrit)
    Rat:     T1b ≈ 1.45 s  (7T common field; shorter at higher B0)
    Mouse:   T1b ≈ 1.30 s  (7T)

  Cerebral blood flow (CBF) physiology:
    Human:   ~60 mL/100 g/min (cortex)
    NHP:     ~80–100 mL/100 g/min (cortex)
    Rat:     ~120–180 mL/100 g/min
    Mouse:   ~150–200 mL/100 g/min
  Rodent CBF is significantly higher; failing to adjust cbf_max clips valid
  cortical signal.

  Tissue relaxation times scale with field strength B0 via power laws:
    T1 ∝ B0^α   (α ≈ 0.3–0.4 for biological tissue)
  Rodent studies frequently use 7–9.4T; published T1/T2 values from 3T human
  literature are not applicable and must be replaced with species-matched
  constants from TISSUE_RELAXATION and get_species_params().

  NODDI biophysical constants (diffusivities, CSF fraction) also differ;
  use NODDI_CONSTANTS[species] for the correct values.

Analysis notes
--------------
  - Always call get_species_params(species, field_T) at the start of each
    pipeline function call; never hard-code human defaults for NHP or rodent.
  - NHP: confirm which atlas version is available (D99 v1.2 vs v2.0; CHARM L1–L6);
    specify the level of parcellation appropriate for your ROI hypotheses.
  - Rodent: voxel sizes are typically 0.1–0.3 mm isotropic; ensure NIfTI
    header pixdim is set correctly — errors cause misregistration to templates.
  - Deep learning models (segmentation_ml.py) are trained on human data only;
    for NHP and rodent, use atlas-based segmentation with the dedicated
    segment_rodent_brain() and species registration functions.
  - Validate physiological plausibility of all maps: CBF, T1, ADC values
    outside species-expected ranges indicate incorrect parameter assignment.

Workflow for each section
-------------------------
  A) Load species-appropriate parameters via get_species_params()
  B) Run the pipeline module with those parameters
  C) Register to the correct species template
  D) Extract atlas ROI statistics using species-matched labels
"""

import logging

import numpy as np

# ── Central parameter lookup ──────────────────────────────────────────────────
from mri_suite.core.species_params import (
    get_species_params,
    get_asl_constants,
    get_tissue_relaxation,
    NODDI_CONSTANTS,
    SPECIES_TEMPLATES,
    ACQUISITION_PARAMS,
    N4_PARAMS,
)

# ── Pipeline modules ──────────────────────────────────────────────────────────
from mri_suite.mapping.perfusion.asl_mapping import calculate_cbf
from mri_suite.mapping.diffusion.noddi_mapping import NODDIModel, calculate_noddi
from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t1, calculate_t2
from mri_suite.preprocessing.corrections_mri import correct_bias_field
from mri_suite.simulation.synthetic_mri import SyntheticMRI, TISSUE_RELAXATION
from mri_suite.registration.registration import (
    register_to_species_template,
    extract_atlas_rois_species,
    apply_transform,
    warp_maps,
    SPECIES_TEMPLATE_INFO,
)
from mri_suite.segmentation.segmentation_ml import (
    segment_brain,
    segment_rodent_brain,
    segment_mouse_parcellation,
    segment_mouse_cortical_thickness,
)

import ants

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


# =============================================================================
# A.  Human pipeline (3T) — reference baseline
# =============================================================================

print("=" * 60)
print("A.  Human — 3T")
print("=" * 60)

HUMAN_T1W    = "data/human/sub01_T1w.nii.gz"
HUMAN_FLAIR  = "data/human/sub01_FLAIR.nii.gz"
HUMAN_DWI    = "data/human/sub01_DWI.nii.gz"
HUMAN_ASL    = "data/human/sub01_ASL.nii.gz"
HUMAN_M0     = "data/human/sub01_M0.nii.gz"
HUMAN_DCE    = "data/human/sub01_DCE.nii.gz"
HUMAN_VFA    = "data/human/sub01_VFA.nii.gz"
HUMAN_BVAL   = "data/human/sub01.bval"
HUMAN_BVEC   = "data/human/sub01.bvec"
HUMAN_TEMPLATE = "data/templates/MNI152_T1_1mm.nii.gz"
HUMAN_OUTDIR   = "./outputs/human/"

# Get all parameters for human at 3T
h_params = get_species_params("human", field_T=3.0)
print(f"Blood T1:      {h_params['asl']['t1b_s']} s")
print(f"CBF max clip:  {h_params['asl']['cbf_max']} mL/100g/min")
print(f"Relaxivity:    {h_params['dce']['relaxivity']} mM⁻¹s⁻¹")
print(f"NODDI d_par:   {h_params['noddi']['d_par']*1e3:.1f} ×10⁻³ mm²/s")
print(f"N4 shrink:     {h_params['corrections']['shrink_factor']}")

# Human ASL — standard Alsop 2015 defaults
cbf_human = calculate_cbf(
    HUMAN_ASL,
    model      = "pcasl",
    acq_params = {
        "pld_s":    1.8,
        "tau_s":    1.8,
        "m0_image": HUMAN_M0,
        "t1b_s":    h_params["asl"]["t1b_s"],  # 1.65
        "alpha":    h_params["asl"]["alpha"],   # 0.85
        "lambda_":  h_params["asl"]["lambda_"], # 0.9
    },
    outdir  = HUMAN_OUTDIR,
    cbf_max = h_params["asl"]["cbf_max"],       # 200
)
print(f"\nHuman CBF mean: {cbf_human['cbf'][cbf_human['cbf']>0].mean():.1f} mL/100g/min")

# Human N4 bias correction — standard parameters
n4_human = correct_bias_field(
    HUMAN_T1W,
    outdir        = HUMAN_OUTDIR,
    shrink_factor = h_params["corrections"]["shrink_factor"],  # 4
    n_iterations  = h_params["corrections"]["n_iterations"],
)

# Human registration → MNI152
reg_human = register_to_species_template(
    moving_image = n4_human["corrected_image"],
    template     = HUMAN_TEMPLATE,
    outdir       = HUMAN_OUTDIR,
    species      = "human",
    subject_id   = "sub01",
)

# Human synthetic MRI using literature T1/T2 values (already in TISSUE_RELAXATION)
print(f"\nHuman WM T1 at 3T: {get_tissue_relaxation('human', 3.0, 'WM')}")


# =============================================================================
# B.  NHP pipeline (macaque, 3T)
# =============================================================================

print("\n" + "=" * 60)
print("B.  NHP — Macaque at 3T")
print("=" * 60)

NHP_T1W    = "data/nhp/macaque01_T1w.nii.gz"
NHP_FLAIR  = "data/nhp/macaque01_FLAIR.nii.gz"
NHP_ASL    = "data/nhp/macaque01_ASL.nii.gz"
NHP_M0     = "data/nhp/macaque01_M0.nii.gz"
NHP_DWI    = "data/nhp/macaque01_DWI.nii.gz"
NHP_DCE    = "data/nhp/macaque01_DCE.nii.gz"
NHP_KTMAP  = "data/nhp/macaque01_Ktmap.nii.gz"   # parameter map from a DCE fit
NHP_BVAL   = "data/nhp/macaque01.bval"
NHP_BVEC   = "data/nhp/macaque01.bvec"
# Download NMT v2.0 from https://afni.nimh.nih.gov/NMT
NHP_TEMPLATE = "data/templates/NMT_v2.0_sym.nii.gz"
NHP_D99_ATLAS = "data/templates/D99_atlas_v2.nii.gz"
NHP_OUTDIR   = "./outputs/nhp/"

# Get NHP parameters — all different from human
nhp_params = get_species_params("nhp", field_T=3.0)
print(f"Blood T1:      {nhp_params['asl']['t1b_s']} s  (human: 1.65)")
print(f"Normal CBF:    {nhp_params['asl']['cbf_max']} mL/100g/min max  (higher than human)")
print(f"ATT typical:   {nhp_params['asl']['att_s']} s  (shorter — smaller brain)")
print(f"NODDI d_par:   {nhp_params['noddi']['d_par']*1e3:.1f} ×10⁻³  (lower than human)")
print(f"WM T1 at 3T:   {get_tissue_relaxation('nhp', 3.0, 'WM')['T1_ms']} ms  (shorter than human)")

# NHP ASL — use macaque-specific blood T1 and higher CBF ceiling
# Critical difference from human: cbf_max must be raised to 250
cbf_nhp = calculate_cbf(
    NHP_ASL,
    model      = "pcasl",
    acq_params = {
        "pld_s":    nhp_params["acquisition"]["asl"]["pld_s"],   # 1.2
        "tau_s":    nhp_params["acquisition"]["asl"]["tau_s"],   # 1.5
        "m0_image": NHP_M0,
        "t1b_s":    nhp_params["asl"]["t1b_s"],    # 1.40
        "alpha":    nhp_params["asl"]["alpha"],    # 0.85
        "lambda_":  nhp_params["asl"]["lambda_"],  # 0.9
    },
    outdir  = NHP_OUTDIR,
    cbf_max = nhp_params["asl"]["cbf_max"],         # 250
)
print(f"\nNHP CBF mean: {cbf_nhp['cbf'][cbf_nhp['cbf']>0].mean():.1f} mL/100g/min")
print(f"(Normal macaque GM ~80–100 mL/100g/min)")

# NHP N4 — reduced shrink_factor for smaller brain
n4_nhp = correct_bias_field(
    NHP_T1W,
    outdir        = NHP_OUTDIR,
    shrink_factor = nhp_params["corrections"]["shrink_factor"],  # 3
    n_iterations  = nhp_params["corrections"]["n_iterations"],
)

# NHP brain extraction — use standard T1 model
# Note: human DL models partially work for macaque (similar anatomy)
# but NMT template registration is more reliable for segmentation
try:
    brain_nhp = segment_brain(NHP_T1W, modality="t1", outdir=NHP_OUTDIR)
    print(f"\nNHP brain mask: {brain_nhp['brain_mask'].sum():,} voxels")
except ImportError as exc:       # antspynet is not installed
    print(f"skipped: {exc}")
    brain_nhp = None             # register without a mask

# NHP registration → NMT2 template
# Use template='NMT_v2.0_sym.nii.gz' downloaded from AFNI
reg_nhp = register_to_species_template(
    moving_image = n4_nhp["corrected_image"],
    template     = NHP_TEMPLATE,          # NMT v2.0 symmetric
    outdir       = NHP_OUTDIR,
    species      = "nhp",
    subject_id   = "macaque01",
    moving_mask  = brain_nhp["mask_path"] if brain_nhp else None,
)

# NHP atlas ROI extraction using D99 labels
# The parameter map must be in NMT2 space first: warp it with the transform above.
ktmap_nmt2 = apply_transform(
    image      = NHP_KTMAP,
    transform  = reg_nhp["composite_transform"],
    reference  = NHP_TEMPLATE,
    outdir     = NHP_OUTDIR,
    subject_id = "macaque01",
    suffix     = "_NMT2",
)
nhp_roi_values = extract_atlas_rois_species(
    param_map    = ktmap_nmt2,
    atlas        = NHP_D99_ATLAS,
    species      = "nhp",    # uses built-in D99 partial label set
    stat         = "mean",
)
print(f"\nNHP D99 ROI extraction:")
for roi, val in list(nhp_roi_values.items())[:5]:
    print(f"  {roi:35s}: {val:.4f}")

# NHP NODDI — use macaque-specific d_par
nhp_b_vals = np.loadtxt(NHP_BVAL)
nhp_b_vecs = np.loadtxt(NHP_BVEC).T
nhp_model  = NODDIModel(
    n_odi   = 20,
    n_ficvf = 20,
    d_par   = nhp_params["noddi"]["d_par"],   # 1.5e-3 (not 1.7e-3)
    d_iso   = nhp_params["noddi"]["d_iso"],   # 3.0e-3
)
nhp_model.build(nhp_b_vals, nhp_b_vecs)
nhp_noddi = calculate_noddi(NHP_DWI, b_vals=nhp_b_vals, b_vecs=nhp_b_vecs,
                              model=nhp_model, outdir=NHP_OUTDIR)

# NHP DCE — use measured IDIF (never use Parker AIF for NHP)
# See example 04 for IDIF workflow; here we just note the difference
print(f"\nNHP AIF recommendation: {nhp_params['dce']['aif_recommendation']}")
print("→ Always measure IDIF from aorta/iliac artery in NHP studies")
print(f"→ Relaxivity at 3T: {nhp_params['dce']['relaxivity']} mM⁻¹s⁻¹ (same as human)")

# NHP SyntheticMRI — must use NHP tissue values, not human defaults
nhp_tissue = {
    t: get_tissue_relaxation("nhp", 3.0, t)
    for t in ["WM", "GM", "CSF"]
}
print(f"\nNHP tissue T1/T2 at 3T (vs human at 3T):")
for tissue, vals in nhp_tissue.items():
    h_vals = get_tissue_relaxation("human", 3.0, tissue)
    print(f"  {tissue}: T1={vals['T1_ms']} ms (human {h_vals['T1_ms']}),  "
          f"T2={vals['T2_ms']} ms (human {h_vals['T2_ms']})")

# Synthetic MRI for NHP uses the measured T1/T2 maps directly (no change needed)
# but FLAIR TI should use nhp CSF T1, not human CSF T1
nhp_t1_csf = nhp_tissue["CSF"]["T1_ms"]
nhp_flair_ti = nhp_t1_csf * np.log(2.0 / (1.0 + np.exp(-9000.0 / nhp_t1_csf)))
print(f"\nNHP FLAIR null TI (TR=9000ms): {nhp_flair_ti:.0f} ms  "
      f"(human: ~2402 ms)")


# =============================================================================
# C.  Rodent pipeline (rat, 9.4T)
# =============================================================================

print("\n" + "=" * 60)
print("C.  Rodent — Rat at 9.4T")
print("=" * 60)

RAT_T1W      = "data/rodent/rat01_T2w.nii.gz"   # T2w more common for rat anatomy
RAT_DWI      = "data/rodent/rat01_DWI.nii.gz"
RAT_ASL      = "data/rodent/rat01_ASL.nii.gz"
RAT_M0       = "data/rodent/rat01_M0.nii.gz"
RAT_DCE      = "data/rodent/rat01_DCE.nii.gz"
RAT_BVAL     = "data/rodent/rat01.bval"
RAT_BVEC     = "data/rodent/rat01.bvec"
# Download Waxholm v4 from https://www.nitrc.org/projects/whs-sd-atlas
RAT_TEMPLATE = "data/templates/WHS_SD_rat_T2star_v1.01.nii.gz"
RAT_ATLAS    = "data/templates/WHS_SD_rat_atlas_v4.nii.gz"
RAT_OUTDIR   = "./outputs/rodent_rat/"

# Critical parameter differences at 9.4T
rat_params = get_species_params("rodent", field_T=9.4)
print(f"Blood T1:      {rat_params['asl']['t1b_s']:.2f} s  (human 3T: 1.65)")
print(f"CBF max clip:  {rat_params['asl']['cbf_max']} mL/100g/min  (human: 200)")
print(f"pCASL alpha:   {rat_params['asl']['alpha']:.2f}  (human: 0.85, lower efficiency)")
print(f"ATT typical:   {rat_params['asl']['att_s']} s  (much shorter than human)")
print(f"Relaxivity:    {rat_params['dce']['relaxivity']} mM⁻¹s⁻¹  (3T human: 4.5)")
print(f"NODDI d_par:   {rat_params['noddi']['d_par']*1e3:.1f} ×10⁻³  (human: 1.7)")
print(f"N4 shrink:     {rat_params['corrections']['shrink_factor']}  (MUST be 2 for rodent)")

# Rodent tissue relaxation at 9.4T
for tissue in ["WM", "GM", "CSF"]:
    v = get_tissue_relaxation("rodent", 9.4, tissue)
    print(f"  {tissue}: T1={v['T1_ms']} ms, T2={v['T2_ms']} ms")

# Rodent N4 — shrink_factor=2 is MANDATORY
n4_rat = correct_bias_field(
    RAT_T1W,
    outdir        = RAT_OUTDIR,
    shrink_factor = rat_params["corrections"]["shrink_factor"],  # 2
    n_iterations  = rat_params["corrections"]["n_iterations"],
)
print(f"\nRat N4 shrink_factor={rat_params['corrections']['shrink_factor']} "
      f"(human would use 4 — would destroy the tiny rat brain)")

# Rodent brain extraction — Otsu fallback (no ANTsPyNet rat model)
try:
    brain_rat = segment_rodent_brain(
        RAT_T1W,
        species  = "rat",      # triggers Otsu fallback with warning
        modality = "t2",
        outdir   = RAT_OUTDIR,
    )
    print(f"Rat brain method: {brain_rat['method']}")
except ImportError as exc:     # antspynet is not installed
    print(f"skipped: {exc}")
    brain_rat = None           # register without a mask

# Rodent ASL — PASL is still common in rodents; pCASL efficiency drops
# Use PASL model with rodent-specific constants
# Critical: cbf_max=500 to avoid clipping normal rat CBF (~150–300 mL/100g/min)
cbf_rat = calculate_cbf(
    RAT_ASL,
    model      = rat_params["acquisition"]["asl"]["model"],   # "pasl"
    acq_params = {
        "pld_s":    rat_params["acquisition"]["asl"]["pld_s"],  # 0.3
        "tau_s":    rat_params["acquisition"]["asl"]["tau_s"],  # 1.5
        "m0_image": RAT_M0,
        "t1b_s":    rat_params["asl"]["t1b_s"],    # 1.45
        "alpha":    rat_params["asl"]["alpha"],    # 0.95 (PASL)
        "lambda_":  rat_params["asl"]["lambda_"],
    },
    outdir  = RAT_OUTDIR,
    cbf_max = rat_params["asl"]["cbf_max"],       # 500
)
print(f"\nRat CBF mean: {cbf_rat['cbf'][cbf_rat['cbf']>0].mean():.1f} mL/100g/min")
print(f"(Normal rat GM: 150–300 mL/100g/min)")

# Rodent NODDI — use rodent diffusivity constants
rat_b_vals = np.loadtxt(RAT_BVAL)
rat_b_vecs = np.loadtxt(RAT_BVEC).T
rat_model  = NODDIModel(
    d_par   = rat_params["noddi"]["d_par"],   # 1.2e-3 (not 1.7e-3)
    d_iso   = rat_params["noddi"]["d_iso"],   # 2.8e-3
)
rat_model.build(rat_b_vals, rat_b_vecs)

# Rodent DCE — always use IDIF; relaxivity much lower at 9.4T
print(f"\nRat DCE:")
print(f"  AIF recommendation: {rat_params['dce']['aif_recommendation']}")
print(f"  Relaxivity at 9.4T: {rat_params['dce']['relaxivity']} mM⁻¹s⁻¹")
print(f"  (human at 3T: 4.5; using wrong value → ~30% Ktrans error)")

# Rodent registration → Waxholm atlas
reg_rat = register_to_species_template(
    moving_image = n4_rat["corrected_image"],
    template     = RAT_TEMPLATE,
    outdir       = RAT_OUTDIR,
    species      = "rodent_rat",
    subject_id   = "rat01",
    type_of_transform = "SyN",
    moving_mask  = brain_rat["mask_path"] if brain_rat else None,
)

# Waxholm atlas ROI extraction — warp the CBF map into Waxholm space first
rat_geom = ants.image_read(RAT_T1W)
rat_cbf_wax = warp_maps(
    {"CBF": cbf_rat["cbf"]},
    spacing    = tuple(rat_geom.spacing),
    origin     = tuple(rat_geom.origin),
    transform  = reg_rat["composite_transform"],
    reference  = RAT_TEMPLATE,
    outdir     = RAT_OUTDIR,
    subject_id = "rat01",
)["CBF"]
rat_roi_values = extract_atlas_rois_species(
    param_map = rat_cbf_wax,
    atlas     = RAT_ATLAS,
    species   = "rodent_rat",
    stat      = "mean",
)
print(f"\nRat Waxholm ROI CBF values:")
for roi, val in list(rat_roi_values.items())[:6]:
    print(f"  {roi:30s}: {val:.1f} mL/100g/min")


# =============================================================================
# D.  Rodent pipeline (mouse, 9.4T)
# =============================================================================

print("\n" + "=" * 60)
print("D.  Rodent — Mouse at 9.4T")
print("=" * 60)

MOUSE_T1W    = "data/rodent/mouse01_T2w.nii.gz"
MOUSE_DWI    = "data/rodent/mouse01_DWI.nii.gz"
MOUSE_BVAL   = "data/rodent/mouse01.bval"
MOUSE_BVEC   = "data/rodent/mouse01.bvec"
MOUSE_TEMPLATE = "data/templates/DSURQE_40micron_average.nii.gz"
MOUSE_ATLAS    = "data/templates/DSURQE_40micron_labels.nii.gz"
MOUSE_OUTDIR   = "./outputs/rodent_mouse/"

# Mouse brain extraction — ANTsPyNet DL model available for mouse
try:
    brain_mouse = segment_rodent_brain(
        MOUSE_T1W,
        species  = "mouse",   # uses ANTsPyNet mouse_brain_extraction()
        modality = "t2",      # T2w more common for mouse anatomy at high field
        outdir   = MOUSE_OUTDIR,
    )
    print(f"Mouse brain method: {brain_mouse['method']}")
    print(f"Mouse brain voxels: {brain_mouse['brain_mask'].sum():,}")
except ImportError as exc:    # antspynet is not installed
    print(f"skipped: {exc}")
    brain_mouse = None        # register without a mask

# Mouse brain parcellation — Allen CCFv3 via ANTsPyNet DevCCF model
try:
    mouse_parc = segment_mouse_parcellation(
        MOUSE_T1W,
        modality = "t2",
        outdir   = MOUSE_OUTDIR,
    )
    print(f"\nMouse parcellation: {mouse_parc['n_regions']} regions")
except ImportError as exc:    # antspynet is not installed
    print(f"skipped: {exc}")

# Mouse cortical thickness
try:
    mouse_thick = segment_mouse_cortical_thickness(
        MOUSE_T1W,
        outdir = MOUSE_OUTDIR,
    )
    print(f"Mouse mean cortical thickness: {mouse_thick['mean_thickness']:.3f} mm")
    print(f"(Human: ~2.5 mm; mouse: ~0.5–0.8 mm)")
except ImportError as exc:    # antspynet is not installed
    print(f"skipped: {exc}")

# Mouse NODDI — same rodent constants as rat
mouse_params = get_species_params("rodent", field_T=9.4)
mouse_b_vals  = np.loadtxt(MOUSE_BVAL)
mouse_b_vecs  = np.loadtxt(MOUSE_BVEC).T
mouse_model   = NODDIModel(
    d_par = mouse_params["noddi"]["d_par"],  # 1.2e-3
    d_iso = mouse_params["noddi"]["d_iso"],  # 2.8e-3
)
mouse_model.build(mouse_b_vals, mouse_b_vecs)
mouse_noddi = calculate_noddi(MOUSE_DWI, b_vals=mouse_b_vals, b_vecs=mouse_b_vecs,
                               model=mouse_model, outdir=MOUSE_OUTDIR)

# Mouse registration → DSURQE template
reg_mouse = register_to_species_template(
    moving_image = MOUSE_T1W,
    template     = MOUSE_TEMPLATE,
    outdir       = MOUSE_OUTDIR,
    species      = "rodent_mouse",
    subject_id   = "mouse01",
    moving_mask  = brain_mouse["mask_path"] if brain_mouse else None,
)

# DSURQE atlas ROI extraction — warp the ficvf map into DSURQE space first
mouse_geom = ants.image_read(MOUSE_T1W)
mouse_ficvf_dsurqe = warp_maps(
    {"ficvf": mouse_noddi["ficvf"]},
    spacing    = tuple(mouse_geom.spacing),
    origin     = tuple(mouse_geom.origin),
    transform  = reg_mouse["composite_transform"],
    reference  = MOUSE_TEMPLATE,
    outdir     = MOUSE_OUTDIR,
    subject_id = "mouse01",
)["ficvf"]
mouse_roi = extract_atlas_rois_species(
    param_map = mouse_ficvf_dsurqe,
    atlas     = MOUSE_ATLAS,
    species   = "rodent_mouse",
    stat      = "mean",
)
print(f"\nMouse DSURQE ROI NODDI ficvf:")
for roi, val in list(mouse_roi.items())[:5]:
    print(f"  {roi:25s}: {val:.3f}")


# =============================================================================
# E.  Summary: what changes between species
# =============================================================================

print("\n" + "=" * 60)
print("E.  Parameter comparison across species")
print("=" * 60)

print(f"\n{'Parameter':<35} {'Human/3T':>12} {'NHP/3T':>12} {'Rodent/9.4T':>12}")
print("-" * 75)

rows = [
    ("Blood T1 (s)",     "asl.t1b_s",    ".2f"),
    ("CBF max (mL/100g/min)", "asl.cbf_max",  ".0f"),
    ("pCASL alpha",      "asl.alpha",    ".2f"),
    ("ATT typical (s)",  "asl.att_s",    ".1f"),
    ("Relaxivity (mM⁻¹s⁻¹)", "dce.relaxivity", ".1f"),
    ("NODDI d_par (×10⁻³)", None,         None),
    ("N4 shrink factor", None,            None),
    ("WM T1 (ms)",       None,            None),
    ("WM T2 (ms)",       None,            None),
]

for species_tag, field in [("human",3.0),("nhp",3.0),("rodent",9.4)]:
    p = get_species_params(species_tag, field)

print(f"{'Blood T1 (s)':<35}", end="")
for s, f in [("human",3.0),("nhp",3.0),("rodent",9.4)]:
    print(f" {get_species_params(s,f)['asl']['t1b_s']:>12.2f}", end="")
print()

print(f"{'CBF max (mL/100g/min)':<35}", end="")
for s, f in [("human",3.0),("nhp",3.0),("rodent",9.4)]:
    print(f" {get_species_params(s,f)['asl']['cbf_max']:>12.0f}", end="")
print()

print(f"{'Relaxivity (mM⁻¹s⁻¹)':<35}", end="")
for s, f in [("human",3.0),("nhp",3.0),("rodent",9.4)]:
    print(f" {get_species_params(s,f)['dce']['relaxivity']:>12.1f}", end="")
print()

print(f"{'NODDI d_par (×10⁻³ mm²/s)':<35}", end="")
for s, _ in [("human",0),("nhp",0),("rodent",0)]:
    print(f" {NODDI_CONSTANTS[s]['d_par']*1e3:>12.1f}", end="")
print()

print(f"{'N4 shrink factor':<35}", end="")
for s, _ in [("human",0),("nhp",0),("rodent",0)]:
    print(f" {N4_PARAMS[s]['shrink_factor']:>12d}", end="")
print()

for tissue in ["WM","GM","CSF"]:
    print(f"{tissue+' T1 at field (ms)':<35}", end="")
    for s, f in [("human",3.0),("nhp",3.0),("rodent",9.4)]:
        try:
            v = get_tissue_relaxation(s, f, tissue)["T1_ms"]
        except Exception:
            v = float("nan")
        print(f" {v:>12.0f}", end="")
    print()
