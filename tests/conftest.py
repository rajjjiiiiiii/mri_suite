"""
conftest.py — ensures mri_suite is importable during testing.

With `uv sync` (editable install) or `pytest --import-mode=importlib` this
file is not strictly needed, but it keeps bare `pytest` invocations working
when the src/ layout is used without an explicit install step.
"""
import sys
from pathlib import Path

# Add src/ so `import mri_suite` resolves during development
src = Path(__file__).parent.parent / "src"
if str(src) not in sys.path:
    sys.path.insert(0, str(src))

# ── Backward-compatibility shims ─────────────────────────────────────────────
# Tests were written against flat module names (e.g. `from t1_t2_mapping import`).
# Rather than rewriting every test, we inject thin alias modules so the old names
# keep resolving to the new locations.
import importlib, types

_ALIASES = {
    "t1_t2_mapping":      "mri_suite.mapping.t1_t2_mapping",
    "dwi_mapping":        "mri_suite.mapping.dwi_mapping",
    "noddi_mapping":      "mri_suite.mapping.noddi_mapping",
    "asl_mapping":        "mri_suite.mapping.asl_mapping",
    "mt_mapping":         "mri_suite.mapping.mt_mapping",
    "qsm_mapping":        "mri_suite.mapping.qsm_mapping",
    "dsc_mapping":        "mri_suite.mapping.dsc_mapping",
    "mrs_mapping":        "mri_suite.mapping.mrs_mapping",
    "cest_mapping":       "mri_suite.mapping.cest_mapping",
    "cardiac_mapping":    "mri_suite.mapping.cardiac_mapping",
    "liver_mapping":      "mri_suite.mapping.liver_mapping",
    "pdff_mapping":       "mri_suite.mapping.pdff_mapping",
    "mrsi_mapping":       "mri_suite.mapping.mrsi_mapping",
    "fmri_analysis":      "mri_suite.analysis.fmri_analysis",
    "group_analysis":     "mri_suite.analysis.group_analysis",
    "longitudinal":       "mri_suite.analysis.longitudinal",
    "physiological_noise":"mri_suite.analysis.physiological_noise",
    "dicom_bridge":       "mri_suite.io.dicom_bridge",
    "bids_output":        "mri_suite.io.bids_output",
    "registration":       "mri_suite.io.registration",
    "atlas_registration": "mri_suite.io.atlas_registration",
    "corrections_mri":    "mri_suite.processing.corrections_mri",
    "synthetic_mri":      "mri_suite.processing.synthetic_mri",
    "segmentation_ml":    "mri_suite.processing.segmentation_ml",
    "radiomics":          "mri_suite.processing.radiomics",
    "phantom_qc":         "mri_suite.processing.phantom_qc",
    "species_params":     "mri_suite.processing.species_params",
    "tractography":       "mri_suite.methods.tractography",
    "mri_thermometry":    "mri_suite.methods.mri_thermometry",
    "hyperpolarized_mri": "mri_suite.methods.hyperpolarized_mri",
    "uncertainty":        "mri_suite.methods.uncertainty",
    "aria_analysis":      "mri_suite.clinical.aria_analysis",
    "intracranial_tumor": "mri_suite.clinical.intracranial_tumor",
    "study_summary":      "mri_suite.clinical.study_summary",
    "b0_mapping":         "mri_suite.fieldmaps.b0_mapping",
    "b1_mapping":         "mri_suite.fieldmaps.b1_mapping",
    "pydce":              "mri_suite.dce",
}

for alias, target in _ALIASES.items():
    if alias not in sys.modules:
        try:
            real = importlib.import_module(target)
            sys.modules[alias] = real
        except ImportError:
            pass  # optional/heavy dep not installed — test will skip naturally
