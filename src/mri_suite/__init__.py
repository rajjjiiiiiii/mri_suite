"""
mri_suite — Unified MRI quantitative mapping suite.

Subpackages
-----------
mri_suite.mapping      — T1/T2/DWI/ASL/MT/QSM/DCE/MRS/CEST/cardiac/liver/MRSI
mri_suite.analysis     — fMRI, group stats, longitudinal, physiological noise
mri_suite.io           — DICOM bridge, BIDS output, registration
mri_suite.processing   — corrections, synthetic MRI, segmentation, radiomics,
                          phantom QC, species params
mri_suite.methods      — tractography, thermometry, hyperpolarized ¹³C,
                          uncertainty quantification
mri_suite.clinical     — ARIA, intracranial tumour, study summary
mri_suite.fieldmaps    — B0 / B1 field mapping
mri_suite.dce          — DCE-MRI pharmacokinetics (formerly pydce)

Backward-compatibility shims
-----------------------------
All public symbols from every subpackage are re-exported here so that code
written against the old flat-module layout continues to work unchanged:

    from mri_suite import calculate_t1          # still works
    from mri_suite.mapping.t1_t2_mapping import calculate_t1  # preferred
"""

from __future__ import annotations

__version__ = "2.0.0"

# ── mapping ───────────────────────────────────────────────────────────────────
import mri_suite.dce as pydce  # backward-compat shim

# ── dce ───────────────────────────────────────────────────────────────────────
from mri_suite import dce  # access as mri_suite.dce.models etc.

# ── analysis ─────────────────────────────────────────────────────────────────
from mri_suite.analysis.fmri_analysis import (
    compute_alff,
    compute_reho,
    glm_first_level,
    seed_correlation,
)
from mri_suite.analysis.group_analysis import (
    fdr_correction,
    tfce,
    voxelwise_paired_change,
    voxelwise_ttest,
)
from mri_suite.analysis.longitudinal import (
    LongitudinalResult,
    compute_annualised_rate,
    compute_jacobian_determinant,
    compute_percent_change,
    compute_zscore_change,
    longitudinal_roi_summary,
)
from mri_suite.analysis.physiological_noise import (
    apply_retroicor,
    build_retroicor_regressors,
    cardiac_phase,
    compute_hrv,
    compute_rvt,
    respiratory_phase,
)

# ── clinical ──────────────────────────────────────────────────────────────────
from mri_suite.clinical.aria_analysis import ARIAAnalysis
from mri_suite.clinical.intracranial_tumor import (
    RANOAssessor,
    TumorGrowthKinetics,
    TumorHistogram,
    TumorMasks,
    TumorResponseSummary,
    classify_pseudoprogression,
    compute_rcbv_ratio,
    hotspot_mask,
    nawm_reference,
)
from mri_suite.clinical.study_summary import QuantSummary
from mri_suite.fieldmaps.b0_mapping import b0_stats, hz_to_rad_s

# ── fieldmaps ─────────────────────────────────────────────────────────────────
from mri_suite.fieldmaps.b0_mapping import hz_to_ppm as b0_hz_to_ppm
from mri_suite.fieldmaps.b1_mapping import apply_b1_to_fa, b1_stats
from mri_suite.io.atlas_registration import (
    AtlasManager,
    AtlasRegistration,
    warp_atlas_to_subject,
)
from mri_suite.io.bids_output import BIDSWriter

# ── io ────────────────────────────────────────────────────────────────────────
from mri_suite.io.dicom_bridge import (
    DicomSeries,
    apply_rescale,
    extract_acq_params,
    group_by_echo_time,
    read_dicom_series,
    write_nifti_from_dicom,
)
from mri_suite.io.registration import apply_transform, register_to_template
from mri_suite.mapping.asl_mapping import calculate_cbf
from mri_suite.mapping.cardiac_mapping import (
    aha_bullseye,
    compute_ecv,
    fit_molli_t1,
    fit_t2star,
)
from mri_suite.mapping.cest_mapping import (
    compute_mtr_asym,
    compute_zspectrum,
    correct_b0_wassr,
    fit_lorentzian,
)
from mri_suite.mapping.dsc_mapping import (
    deconvolve_svd,
    detect_aif_voxels,
    dsc_stats,
    signal_to_dr2star,
)
from mri_suite.mapping.dwi_mapping import (
    calculate_adc,
    calculate_dti,
)
from mri_suite.mapping.liver_mapping import (
    compute_pdff_dixon,
    estimate_lic,
    fit_r2star,
    grade_hepatic_steatosis,
    grade_iron_overload,
)
from mri_suite.mapping.mrs_mapping import fit_mrs_spectrum
from mri_suite.mapping.mrsi_mapping import (
    MRSIResult,
    apodise_fid,
    compute_metabolite_maps,
    correct_frequency_reference,
    fid_to_spectrum,
    hz_to_ppm,
    integrate_peak,
)
from mri_suite.mapping.mt_mapping import calculate_ihmtr, calculate_mtr, calculate_qmt
from mri_suite.mapping.noddi_mapping import (
    NODDIModel,
    calculate_noddi,
)
from mri_suite.mapping.pdff_mapping import (
    FAT_PEAKS_6,
    FAT_PEAKS_7,
    STEATOSIS_GRADES,
    PDFFResult,
    bootstrap_pdff_ci,
    compute_crlb_maps,
    correct_noise_bias,
    correct_t1_bias,
    estimate_noise_sigma,
    fit_pdff_3point,
    fit_pdff_complex_multipeak,
    fit_pdff_ideal,
    fit_pdff_multiecho,
    grade_pdff,
    roi_pdff_summary,
)
from mri_suite.mapping.qsm_mapping import (
    dipole_inversion,
    qsm_stats,
    remove_background,
    unwrap_phase,
)
from mri_suite.mapping.t1_t2_mapping import (
    calculate_t1,
    calculate_t1rho,
    calculate_t2,
)
from mri_suite.methods.hyperpolarized_mri import (
    HPResult,
    compute_apparent_exchange_rate,
    correct_t1_relaxation,
    fit_kPL,
    simulate_hp_exchange,
)
from mri_suite.methods.mri_thermometry import (
    ThermometryResult,
    apply_referenceless_correction,
    compute_prf_temperature,
    compute_thermal_dose,
)

# ── methods ───────────────────────────────────────────────────────────────────
from mri_suite.methods.tractography import (
    Tractogram,
    bundle_statistics,
    extract_primary_eigenvector,
    generate_streamlines,
    track_streamline_fact,
)
from mri_suite.methods.uncertainty import (
    UncertaintyResult,
    bootstrap_parameter_ci,
    monte_carlo_parameter_ci,
    propagate_uncertainty,
    voxelwise_bootstrap_ci,
)

# ── processing ────────────────────────────────────────────────────────────────
from mri_suite.processing.corrections_mri import (
    correct_bias_field,
    correct_dixon,
    correct_gibbs_ringing,
    correct_rician_bias,
)
from mri_suite.processing.phantom_qc import (
    NIST_T1_REFERENCE_3T_MS,
    NIST_T2_REFERENCE_3T_MS,
    compare_nist_spheres,
    measure_geometric_accuracy,
    measure_ghosting,
    measure_image_uniformity,
    measure_snr,
)
from mri_suite.processing.radiomics import (
    RoiRadiomics,
    first_order_features,
    glcm_features,
    shape_features,
)
from mri_suite.processing.segmentation_ml import (
    classify_mri_modality,
    segment_t1_lesions,
    standardise_t1w,
)
from mri_suite.processing.species_params import (
    N4_PARAMS,
    NODDI_CONSTANTS,
    get_asl_constants,
    get_species_params,
    get_tissue_relaxation,
)
from mri_suite.processing.synthetic_mri import SyntheticMRI

__all__ = [
    "__version__",
    # mapping
    "calculate_t1", "calculate_t2", "calculate_t1rho",
    "calculate_adc", "calculate_dti",
    "NODDIModel", "calculate_noddi",
    "calculate_cbf",
    "calculate_mtr", "calculate_ihmtr", "calculate_qmt",
    "unwrap_phase", "remove_background", "dipole_inversion", "qsm_stats",
    "signal_to_dr2star", "detect_aif_voxels", "deconvolve_svd", "dsc_stats",
    "fit_mrs_spectrum",
    "compute_zspectrum", "correct_b0_wassr", "compute_mtr_asym", "fit_lorentzian",
    "fit_molli_t1", "fit_t2star", "compute_ecv", "aha_bullseye",
    "fit_r2star", "estimate_lic", "compute_pdff_dixon",
    "grade_iron_overload", "grade_hepatic_steatosis",
    # pdff_mapping
    "fit_pdff_3point", "fit_pdff_multiecho",
    "fit_pdff_complex_multipeak", "fit_pdff_ideal",
    "correct_t1_bias", "correct_noise_bias", "estimate_noise_sigma",
    "compute_crlb_maps", "bootstrap_pdff_ci",
    "grade_pdff", "roi_pdff_summary",
    "PDFFResult", "FAT_PEAKS_7", "FAT_PEAKS_6", "STEATOSIS_GRADES",
    "apodise_fid", "fid_to_spectrum", "hz_to_ppm",
    "correct_frequency_reference", "integrate_peak",
    "compute_metabolite_maps", "MRSIResult",
    # analysis
    "glm_first_level", "compute_alff", "compute_reho", "seed_correlation",
    "voxelwise_ttest", "fdr_correction", "tfce", "voxelwise_paired_change",
    "compute_percent_change", "compute_zscore_change", "compute_annualised_rate",
    "compute_jacobian_determinant", "longitudinal_roi_summary", "LongitudinalResult",
    "cardiac_phase", "respiratory_phase",
    "build_retroicor_regressors", "apply_retroicor",
    "compute_hrv", "compute_rvt",
    # io
    "read_dicom_series", "extract_acq_params", "apply_rescale",
    "group_by_echo_time", "write_nifti_from_dicom", "DicomSeries",
    "BIDSWriter",
    "register_to_template", "apply_transform",
    "AtlasRegistration", "AtlasManager", "warp_atlas_to_subject",
    # processing
    "correct_bias_field", "correct_gibbs_ringing",
    "correct_rician_bias", "correct_dixon",
    "SyntheticMRI",
    "standardise_t1w", "classify_mri_modality", "segment_t1_lesions",
    "first_order_features", "glcm_features", "shape_features", "RoiRadiomics",
    "measure_snr", "measure_geometric_accuracy",
    "measure_image_uniformity", "measure_ghosting",
    "compare_nist_spheres",
    "NIST_T1_REFERENCE_3T_MS", "NIST_T2_REFERENCE_3T_MS",
    "get_species_params", "get_asl_constants",
    "get_tissue_relaxation", "NODDI_CONSTANTS", "N4_PARAMS",
    # methods
    "extract_primary_eigenvector", "track_streamline_fact", "generate_streamlines",
    "bundle_statistics", "Tractogram",
    "compute_prf_temperature", "apply_referenceless_correction",
    "compute_thermal_dose", "ThermometryResult",
    "simulate_hp_exchange", "fit_kPL",
    "compute_apparent_exchange_rate", "correct_t1_relaxation", "HPResult",
    "bootstrap_parameter_ci", "monte_carlo_parameter_ci",
    "voxelwise_bootstrap_ci", "propagate_uncertainty", "UncertaintyResult",
    # clinical
    "ARIAAnalysis",
    "TumorMasks", "TumorHistogram", "RANOAssessor",
    "TumorGrowthKinetics", "TumorResponseSummary",
    "classify_pseudoprogression", "compute_rcbv_ratio",
    "nawm_reference", "hotspot_mask",
    "QuantSummary",
    # fieldmaps
    "b0_hz_to_ppm", "hz_to_rad_s", "b0_stats",
    "b1_stats", "apply_b1_to_fa",
    # dce
    "dce", "pydce",
]
