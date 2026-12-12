"""Large modules were split into packages; every name must stay importable from the old path."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

import mri_suite

# Public names (and the private helpers that tests or other modules import) recorded
# before each module was split into a package. The first four were split in the
# large-module task; dce.classes was split just before the repository-wide format.
EXPECTED_NAMES: dict[str, list[str]] = {
    "mri_suite.segmentation.segmentation_ml": [
        "ATROPOS_CORTICAL_LABEL",
        "ATROPOS_CSF_LABEL",
        "ATROPOS_DEEP_GM_LABEL",
        "ATROPOS_LABELS",
        "ATROPOS_WM_LABEL",
        "DEEPFLASH_LABELS",
        "HYPOTHALAMUS_LABELS",
        "LUNG_EXTRACTION_MODALITIES",
        "MOUSE_MODALITIES",
        "MOUSE_PARCELLATION_ATLASES",
        "TUMOR_LABELS",
        "VENTILATION_LABELS",
        "WMH_MODELS",
        "_load",
        "_otsu_brain_mask",
        "_out",
        "_require_antspynet",
        "_save",
        "augment_image",
        "classify_mri_modality",
        "compute_cortical_thickness",
        "compute_cortical_thickness_longitudinal",
        "enhance_aria_analysis",
        "estimate_brain_age",
        "extract_lung_mask",
        "inpaint_head",
        "logger",
        "parcellate_dkt",
        "parcellate_subcortical",
        "segment_airways",
        "segment_brain",
        "segment_brain_mask",
        "segment_cerebellum",
        "segment_claustrum",
        "segment_hippocampus",
        "segment_hypothalamus",
        "segment_lung_ventilation",
        "segment_mouse_cortical_thickness",
        "segment_mouse_histology_brain",
        "segment_mouse_histology_cerebellum",
        "segment_mouse_parcellation",
        "segment_nawm",
        "segment_pulmonary_arteries",
        "segment_pvs",
        "segment_rodent_brain",
        "segment_t1_lesions",
        "segment_tissues",
        "segment_tumor",
        "segment_vessels",
        "segment_wmh",
        "standardise_t1w",
        "super_resolve",
        "super_resolve_mouse_histology",
    ],
    "mri_suite.clinical.study_summary": [
        "QuantSummary",
        "UNITS",
        "_roi_stats",
        "_scalar_stats",
    ],
    "mri_suite.preprocessing.corrections_mri": [
        "correct_b0_distortion",
        "correct_b0_drift",
        "correct_bias_field",
        "correct_bssfp_banding",
        "correct_dixon",
        "correct_eddy_motion",
        "correct_gibbs_ringing",
        "correct_gradient_nonlinearity",
        "correct_nyquist_ghost",
        "correct_physiological_noise",
        "correct_rician_bias",
        "correct_slice_timing",
        "logger",
        "preprocess_dwi",
    ],
    "mri_suite.clinical.intracranial_tumor": [
        "PSEUDOPROG_THRESHOLDS",
        "RANOAssessor",
        "RANO_MEASURABLE_MIN_MM",
        "RANO_THRESHOLDS",
        "TUMOR_SUBREGION_LABELS",
        "TumorGrowthKinetics",
        "TumorHistogram",
        "TumorMasks",
        "TumorResponseSummary",
        "_feret_diameters",
        "classify_pseudoprogression",
        "compute_rcbv_ratio",
        "diameter_from_mask",
        "hotspot_mask",
        "logger",
        "nawm_reference",
        "volume_from_mask",
    ],
    "mri_suite.dce.classes": [
        "ArrayContainer",
        "DCE",
        "DCEImage",
        "DCEResult",
        "NIfTIMask",
        "VFAImage",
        "_acq_time_seconds",
        "_t1_seconds",
        "logger",
    ],
}

MAX_LINES = 1500


@pytest.mark.parametrize("module", sorted(EXPECTED_NAMES))
def test_names_stay_importable_from_the_original_path(module):
    mod = importlib.import_module(module)
    missing = [n for n in EXPECTED_NAMES[module] if not hasattr(mod, n)]
    assert not missing, f"{module} lost: {missing}"


@pytest.mark.parametrize("module", sorted(EXPECTED_NAMES))
def test_dunder_all_names_resolve(module):
    mod = importlib.import_module(module)
    names = getattr(mod, "__all__", [])
    missing = [n for n in names if not hasattr(mod, n)]
    assert not missing, f"{module}.__all__ lists missing names: {missing}"


def test_no_source_file_exceeds_the_line_limit():
    src = Path(mri_suite.__file__).parent
    too_long = {
        str(p.relative_to(src)): n
        for p in src.rglob("*.py")
        if (n := len(p.read_text(encoding="utf-8").splitlines())) > MAX_LINES
    }
    assert not too_long, f"files over {MAX_LINES} lines: {too_long}"
