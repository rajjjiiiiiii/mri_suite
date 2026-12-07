"""
mri_suite — Unified MRI quantitative mapping suite.

Subpackages
-----------
mri_suite.core           — shared I/O, provenance, parallel fitting, species constants
mri_suite.io             — DICOM bridge, BIDS output
mri_suite.registration   — template / atlas registration, atlas ROI extraction
mri_suite.preprocessing  — corrections, denoising, normalization, calibration, motion,
                            distortion, defacing, resampling
mri_suite.mapping        — quantitative maps: relaxometry, diffusion, perfusion,
                            exchange, spectroscopy, body, susceptibility, field maps,
                            hyperpolarized ¹³C, thermometry
mri_suite.dce            — DCE-MRI pharmacokinetics (formerly pydce)
mri_suite.segmentation   — brain, tissue, lesion and tumour segmentation
mri_suite.simulation     — synthetic MRI
mri_suite.analysis       — fMRI, group stats, longitudinal, physiological noise,
                            radiomics, tractography, uncertainty
mri_suite.qc             — phantom quality control
mri_suite.clinical       — ARIA, intracranial tumour, study summary

Top-level convenience names
---------------------------
Every public symbol listed in ``__all__`` can still be imported from the top
level::

    from mri_suite import calculate_t1                        # still works
    from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t1  # preferred

They are loaded lazily (PEP 562): ``import mri_suite`` is cheap, and a
submodule (and its heavy dependencies such as ANTs) is imported only the first
time one of its names is used.
"""

from __future__ import annotations

import importlib
from typing import Any

from mri_suite import _moved
from mri_suite._version import __version__, get_git_commit

_moved.install()  # old module paths (moved in 3.1) keep importing until 4.0

# Public name -> (module, attribute).  Entries are either "name" (same name in
# the source module) or ("public_name", "source_name") for renamed exports.
_EXPORTS: dict[str, list[str | tuple[str, str]]] = {
    "mri_suite.analysis.fmri_analysis": [
        "compute_alff",
        "compute_reho",
        "glm_first_level",
        "seed_correlation",
    ],
    "mri_suite.analysis.group_analysis": [
        "fdr_correction",
        "tfce",
        "voxelwise_paired_change",
        "voxelwise_ttest",
    ],
    "mri_suite.analysis.longitudinal": [
        "LongitudinalResult",
        "compute_annualised_rate",
        "compute_jacobian_determinant",
        "compute_percent_change",
        "compute_zscore_change",
        "longitudinal_roi_summary",
    ],
    "mri_suite.analysis.physiological_noise": [
        "apply_retroicor",
        "build_retroicor_regressors",
        "cardiac_phase",
        "compute_hrv",
        "compute_rvt",
        "respiratory_phase",
    ],
    "mri_suite.clinical.aria_analysis": [
        "ARIAAnalysis",
    ],
    "mri_suite.clinical.intracranial_tumor": [
        "RANOAssessor",
        "TumorGrowthKinetics",
        "TumorHistogram",
        "TumorMasks",
        "TumorResponseSummary",
        "classify_pseudoprogression",
        "compute_rcbv_ratio",
        "hotspot_mask",
        "nawm_reference",
    ],
    "mri_suite.clinical.study_summary": [
        "QuantSummary",
    ],
    "mri_suite.mapping.fieldmaps.b0_mapping": [
        ("b0_hz_to_ppm", "hz_to_ppm"),
        "b0_stats",
        "hz_to_rad_s",
    ],
    "mri_suite.mapping.fieldmaps.b1_mapping": [
        "apply_b1_to_fa",
        "b1_stats",
    ],
    "mri_suite.registration.atlas_registration": [
        "AtlasManager",
        "AtlasRegistration",
        "warp_atlas_to_subject",
    ],
    "mri_suite.io.bids_output": [
        "BIDSWriter",
    ],
    "mri_suite.io.dicom_bridge": [
        "DicomSeries",
        "apply_rescale",
        "extract_acq_params",
        "group_by_echo_time",
        "read_dicom_series",
        "write_nifti_from_dicom",
    ],
    "mri_suite.registration.registration": [
        "apply_transform",
        "register_to_template",
    ],
    "mri_suite.mapping.perfusion.asl_mapping": [
        "calculate_cbf",
    ],
    "mri_suite.mapping.body.cardiac_mapping": [
        "aha_bullseye",
        "compute_ecv",
        "fit_molli_t1",
        "fit_t2star",
    ],
    "mri_suite.mapping.exchange.cest_mapping": [
        "compute_mtr_asym",
        "compute_zspectrum",
        "correct_b0_wassr",
        "fit_lorentzian",
    ],
    "mri_suite.mapping.perfusion.dsc_mapping": [
        "deconvolve_svd",
        "detect_aif_voxels",
        "dsc_stats",
        "signal_to_dr2star",
    ],
    "mri_suite.mapping.diffusion.dwi_mapping": [
        "calculate_adc",
        "calculate_dti",
    ],
    "mri_suite.mapping.body.liver_mapping": [
        "compute_pdff_dixon",
        "estimate_lic",
        "fit_r2star",
        "grade_hepatic_steatosis",
        "grade_iron_overload",
    ],
    "mri_suite.mapping.spectroscopy.mrs_mapping": [
        "fit_mrs_spectrum",
    ],
    "mri_suite.mapping.spectroscopy.mrsi_mapping": [
        "MRSIResult",
        "apodise_fid",
        "compute_metabolite_maps",
        "correct_frequency_reference",
        "fid_to_spectrum",
        "hz_to_ppm",
        "integrate_peak",
    ],
    "mri_suite.mapping.exchange.mt_mapping": [
        "calculate_ihmtr",
        "calculate_mtr",
        "calculate_qmt",
    ],
    "mri_suite.mapping.diffusion.noddi_mapping": [
        "NODDIModel",
        "calculate_noddi",
    ],
    "mri_suite.mapping.body.pdff_mapping": [
        "FAT_PEAKS_6",
        "FAT_PEAKS_7",
        "PDFFResult",
        "STEATOSIS_GRADES",
        "bootstrap_pdff_ci",
        "compute_crlb_maps",
        "correct_noise_bias",
        "correct_t1_bias",
        "estimate_noise_sigma",
        "fit_pdff_3point",
        "fit_pdff_complex_multipeak",
        "fit_pdff_ideal",
        "fit_pdff_magnitude_multipeak",
        "fit_pdff_multiecho",
        "grade_pdff",
        "roi_pdff_summary",
    ],
    "mri_suite.mapping.susceptibility.qsm_mapping": [
        "dipole_inversion",
        "qsm_stats",
        "remove_background",
        "unwrap_phase",
    ],
    "mri_suite.mapping.relaxometry.t1_t2_mapping": [
        "calculate_t1",
        "calculate_t1rho",
        "calculate_t2",
    ],
    "mri_suite.mapping.hyperpolarized.hyperpolarized_mri": [
        "HPResult",
        "compute_apparent_exchange_rate",
        "correct_t1_relaxation",
        "fit_kPL",
        "simulate_hp_exchange",
    ],
    "mri_suite.mapping.thermometry.mri_thermometry": [
        "ThermometryResult",
        "apply_referenceless_correction",
        "compute_prf_temperature",
        "compute_thermal_dose",
    ],
    "mri_suite.analysis.tractography": [
        "Tractogram",
        "bundle_statistics",
        "extract_primary_eigenvector",
        "generate_streamlines",
        "track_streamline_fact",
    ],
    "mri_suite.analysis.uncertainty": [
        "UncertaintyResult",
        "bootstrap_parameter_ci",
        "monte_carlo_parameter_ci",
        "propagate_uncertainty",
        "voxelwise_bootstrap_ci",
    ],
    "mri_suite.preprocessing.corrections_mri": [
        "correct_bias_field",
        "correct_dixon",
        "correct_gibbs_ringing",
        "correct_rician_bias",
    ],
    "mri_suite.preprocessing.defacing": [
        "deface_image",
    ],
    "mri_suite.preprocessing.denoising": [
        "denoise_mppca",
        "denoise_nlmeans",
    ],
    "mri_suite.preprocessing.distortion": [
        "correct_distortion_fieldmap",
        "correct_distortion_syn",
    ],
    "mri_suite.preprocessing.calibration": [
        "apply_calibration",
        "calibrate_intensity",
        "fit_phantom_calibration",
    ],
    "mri_suite.preprocessing.motion": [
        "correct_motion",
        "detect_outliers",
        "replace_outliers",
        "rotate_bvecs",
    ],
    "mri_suite.preprocessing.normalization": [
        "apply_nyul",
        "fit_nyul_landmarks",
        "normalize_percentile",
        "normalize_reference",
        "normalize_whitestripe",
        "normalize_zscore",
    ],
    "mri_suite.preprocessing.spatial": [
        "crop_to_mask",
        "foreground_mask",
        "pad_image",
        "reorient_image",
        "resample_image",
    ],
    "mri_suite.qc.phantom_qc": [
        "NIST_T1_REFERENCE_3T_MS",
        "NIST_T2_REFERENCE_3T_MS",
        "compare_nist_spheres",
        "measure_geometric_accuracy",
        "measure_ghosting",
        "measure_image_uniformity",
        "measure_snr",
    ],
    "mri_suite.analysis.radiomics": [
        "RoiRadiomics",
        "first_order_features",
        "glcm_features",
        "shape_features",
    ],
    "mri_suite.segmentation.segmentation_ml": [
        "classify_mri_modality",
        "segment_t1_lesions",
        "standardise_t1w",
    ],
    "mri_suite.core.species_params": [
        "N4_PARAMS",
        "NODDI_CONSTANTS",
        "get_asl_constants",
        "get_species_params",
        "get_tissue_relaxation",
    ],
    "mri_suite.simulation.synthetic_mri": [
        "SyntheticMRI",
    ],
}

_LAZY: dict[str, tuple[str, str]] = {}
for _mod, _names in _EXPORTS.items():
    for _entry in _names:
        _public, _attr = (_entry, _entry) if isinstance(_entry, str) else _entry
        _LAZY[_public] = (_mod, _attr)
del _mod, _names, _entry, _public, _attr

_SUBPACKAGES = frozenset({
    "analysis", "clinical", "core", "dce", "io", "mapping", "preprocessing",
    "qc", "registration", "segmentation", "simulation",
})


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        module_name, attr = _LAZY[name]
        value = getattr(importlib.import_module(module_name), attr)
    elif name in _SUBPACKAGES:
        value = importlib.import_module(f"mri_suite.{name}")
    elif name == "pydce":  # backward-compat alias for the old standalone package
        value = importlib.import_module("mri_suite.dce")
    else:
        raise AttributeError(f"module 'mri_suite' has no attribute {name!r}")
    globals()[name] = value  # cache: later lookups bypass __getattr__
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "__version__",
    "get_git_commit",
    *_LAZY,
    "dce",
    "pydce",
]
