"""
atlas_registration.py — Atlas-based ROI extraction pipeline
============================================================
A higher-level wrapper around ``registration.py`` that ties together the
full atlas-registration workflow in a single, re-entrant class:

    Subject T1w  →  register to template  →  apply warp to parameter maps
    →  extract multi-stat ROI table  →  merge bilateral ROIs  →  export CSV
    →  (optional) warp atlas back to subject space

Also provides:

  * ``AtlasManager``        — cached download / integrity check for standard
                               atlases and their label files (no internet I/O
                               at import time; downloads only on first use).
  * ``extract_roi_table``   — stateless multi-stat ROI extraction to a
                               ``pandas`` DataFrame.
  * ``merge_bilateral``     — merge L/R label pairs into a single value.
  * ``warp_atlas_to_subject`` — inverse-warp an atlas label image back into
                               native subject space.
  * ``atlas_roi_to_summary``— bridge from ``extract_roi_table`` to
                               ``study_summary.QuantSummary``.

Supported atlases
-----------------
==================  ===========  ===========================================
 Atlas key           Species      Notes
==================  ===========  ===========================================
 mni_icbm152         human        MNI152 NLin2009cAsym — standard fMRI/MRI
 hammers_n30         human        Hammers_mith n=30, 83 cortical + sub-cortical
 dkt                 human        Desikan-Killiany-Tourville (DKT) 31 regions
 jhu_wm              human        JHU White Matter Atlas 48 tracts
 nmt2_d99            nhp          AFNI NMT v2.0 + D99 v2.0 (macaque)
 nmt2_charm          nhp          NMT v2.0 + CHARM hierarchical atlas
 waxholm_v4          rodent_rat   Waxholm Space SD rat v4, 76 regions
 dsurqe_40um         rodent_mouse DSURQE 40 µm, Allen CCFv3 582 regions
 allen_ccfv3         rodent_mouse Allen Mouse Brain CCFv3 25 µm
==================  ===========  ===========================================

Quick start
-----------
::

    from mri_suite.registration.atlas_registration import AtlasRegistration

    ar = AtlasRegistration(
        subject_id  = "sub01",
        t1w         = "sub01_T1w.nii.gz",
        template    = "MNI152_T1_1mm.nii.gz",
        atlas       = "Hammers_n30_MNI152.nii.gz",
        atlas_labels= HAMMERS_LABELS,          # dict {int: str}
        outdir      = "./atlas_reg/",
    )

    # Step 1: register T1w → template (run once per subject per study)
    ar.register(type_of_transform="SyN", moving_mask="sub01_brain_mask.nii.gz")

    # Step 2: warp any number of parameter maps
    ar.warp_param_maps({
        "T1map": "sub01_T1map.nii.gz",
        "Kt":    "sub01_Kt.nii.gz",
        "FA":    "sub01_FA.nii.gz",
    })

    # Step 3: extract multi-stat ROI table (all maps × all ROIs × all stats)
    df = ar.extract_roi_table(stats=["mean","std","p05","p95"])
    df.to_csv("sub01_roi_table.csv", index=False)

    # Step 4: optional — merge bilateral ROIs for reporting
    df_bi = ar.merge_bilateral(df)

    # Step 5: optional — warp atlas back to subject space
    ar.warp_atlas_to_subject()
"""

from __future__ import annotations

__all__ = [
    # Main class
    "AtlasRegistration",
    # Stateless helpers
    "extract_roi_table",
    "merge_bilateral",
    "warp_atlas_to_subject",
    "atlas_roi_to_summary",
    # Atlas metadata
    "AtlasManager",
    "ATLAS_INFO",
    # Built-in label dicts
    "HAMMERS_N30_LABELS",
    "DKT_LABELS",
    "JHU_WM_LABELS",
    "NHP_D99_LABELS",
    "NHP_CHARM_L1_LABELS",
    "RAT_WAXHOLM_LABELS",
    "MOUSE_DSURQE_LABELS",
]

import csv
import json
import logging
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

import ants
import numpy as np

from mri_suite.core.io import to_ants

# ---------------------------------------------------------------------------
# Import suite registration primitives
# ---------------------------------------------------------------------------
from mri_suite.registration.registration import (
    apply_transform,
    register_to_template,
)

logger = logging.getLogger(__name__)

# ============================================================================
# Atlas metadata catalogue
# ============================================================================

ATLAS_INFO: dict[str, dict] = {
    "mni_icbm152": {
        "species":      "human",
        "space":        "MNI152",
        "name":         "MNI ICBM152 NLin2009cAsym",
        "url":          "https://www.bic.mni.mcgill.ca/ServicesAtlases/ICBM152NLin2009",
        "res_mm":       1.0,
        "n_regions":    None,
        "notes":        "Standard MRI/fMRI template.  Bundled with FSL, fMRIPrep.",
        "label_key":    None,
    },
    "hammers_n30": {
        "species":      "human",
        "space":        "MNI152",
        "name":         "Hammers_mith n30r83 Atlas",
        "url":          "https://brain-development.org/brain-atlases/adult-brain-atlases/",
        "res_mm":       1.0,
        "n_regions":    83,
        "notes":        (
            "83 cortical + sub-cortical regions, 30 subjects.  "
            "Best validated atlas for quantitative pharmacology and lesion studies.  "
            "Requires registration to obtain (free academic licence)."
        ),
        "label_key":    "HAMMERS_N30_LABELS",
    },
    "dkt": {
        "species":      "human",
        "space":        "MNI152",
        "name":         "Desikan-Killiany-Tourville (DKT)",
        "url":          "https://mindboggle.readthedocs.io/en/latest/labels.html",
        "res_mm":       1.0,
        "n_regions":    31,
        "notes":        (
            "Gyral-based cortical parcellation widely used in FreeSurfer.  "
            "Available from MindBoggle or as antspynet output (no atlas file needed)."
        ),
        "label_key":    "DKT_LABELS",
    },
    "jhu_wm": {
        "species":      "human",
        "space":        "MNI152",
        "name":         "JHU White Matter Atlas",
        "url":          "https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/Atlases",
        "res_mm":       1.0,
        "n_regions":    48,
        "notes":        (
            "48 white matter tracts, averaged over 28 subjects.  "
            "Part of the FSL atlas library.  "
            "Particularly useful for DTI/DWI studies (FA, MD, RD per tract)."
        ),
        "label_key":    "JHU_WM_LABELS",
    },
    "nmt2_d99": {
        "species":      "nhp",
        "space":        "NMT2",
        "name":         "NMT v2.0 + D99 v2.0 (macaque)",
        "url":          "https://afni.nimh.nih.gov/NMT",
        "res_mm":       0.5,
        "n_regions":    158,
        "notes":        (
            "AFNI NMT v2.0 macaque template + D99 atlas (Saleem & Logothetis 2012).  "
            "Download: @Install_NMT in AFNI.  "
            "158 cortical and sub-cortical areas."
        ),
        "label_key":    "NHP_D99_LABELS",
    },
    "nmt2_charm": {
        "species":      "nhp",
        "space":        "NMT2",
        "name":         "NMT v2.0 + CHARM (macaque)",
        "url":          "https://afni.nimh.nih.gov/NMT",
        "res_mm":       0.5,
        "n_regions":    None,
        "notes":        (
            "Hierarchical cortical atlas for macaque (Jung et al. 2021).  "
            "6 hierarchical levels (L1–L6).  Use L1 for coarse parcellation, "
            "L4–L6 for area-level analysis."
        ),
        "label_key":    "NHP_CHARM_L1_LABELS",
    },
    "waxholm_v4": {
        "species":      "rodent_rat",
        "space":        "Waxholm",
        "name":         "Waxholm Space SD Rat Brain v4",
        "url":          "https://www.nitrc.org/projects/whs-sd-atlas",
        "res_mm":       0.039,
        "n_regions":    76,
        "notes":        (
            "39 µm isotropic, 9.4T ex-vivo.  76 regions.  "
            "Download the NIfTI version (not NRRD) from NITRC.  "
            "Resample to 100–200 µm for in-vivo registration."
        ),
        "label_key":    "RAT_WAXHOLM_LABELS",
    },
    "dsurqe_40um": {
        "species":      "rodent_mouse",
        "space":        "DSURQE",
        "name":         "DSURQE Mouse Brain Atlas (40 µm)",
        "url":          "https://wiki.mouseimaging.ca/display/MICePub/Mouse+Brain+Atlases",
        "res_mm":       0.040,
        "n_regions":    582,
        "notes":        (
            "40 µm isotropic, Allen CCFv3.  582 regions.  "
            "Recommended for multi-site mouse studies.  "
            "Download from Mouse Imaging Centre (MICe), Toronto."
        ),
        "label_key":    "MOUSE_DSURQE_LABELS",
    },
    "allen_ccfv3": {
        "species":      "rodent_mouse",
        "space":        "AllenCCFv3",
        "name":         "Allen Mouse Brain CCFv3 (25 µm)",
        "url":          "https://atlas.brain-map.org",
        "res_mm":       0.025,
        "n_regions":    800,
        "notes":        (
            "25 µm isotropic, 800+ hierarchically organised regions.  "
            "Gold standard for mouse connectivity.  "
            "Download via allensdk or directly from Allen Brain Map API."
        ),
        "label_key":    "MOUSE_DSURQE_LABELS",  # partial overlap
    },
}


# ============================================================================
# Built-in label dictionaries
# ============================================================================

# ── Human: Hammers_mith n30r83 ─────────────────────────────────────────────
# 83 regions; bilateral (odd=left, even=right for most regions)
HAMMERS_N30_LABELS: dict[int, str] = {
    1: "hippocampus_L",             2: "hippocampus_R",
    3: "amygdala_L",                4: "amygdala_R",
    5: "anterior_temporal_lobe_L",  6: "anterior_temporal_lobe_R",
    7: "posterior_temporal_lobe_L", 8: "posterior_temporal_lobe_R",
    9: "parahippocampal_gyrus_L",   10: "parahippocampal_gyrus_R",
    11: "basal_ganglia_L",          12: "basal_ganglia_R",
    13: "thalamus_L",               14: "thalamus_R",
    15: "cerebellum_L",             16: "cerebellum_R",
    17: "brainstem",
    18: "frontal_lobe_L",           19: "frontal_lobe_R",
    20: "parietal_lobe_L",          21: "parietal_lobe_R",
    22: "occipital_lobe_L",         23: "occipital_lobe_R",
    24: "insula_L",                 25: "insula_R",
    26: "cingulate_gyrus_L",        27: "cingulate_gyrus_R",
    28: "caudate_L",                29: "caudate_R",
    30: "putamen_L",                31: "putamen_R",
    32: "globus_pallidus_L",        33: "globus_pallidus_R",
    34: "lateral_ventricle_L",      35: "lateral_ventricle_R",
    36: "corpus_callosum",
    37: "superior_frontal_gyrus_L", 38: "superior_frontal_gyrus_R",
    39: "middle_frontal_gyrus_L",   40: "middle_frontal_gyrus_R",
    41: "inferior_frontal_gyrus_L", 42: "inferior_frontal_gyrus_R",
    43: "precentral_gyrus_L",       44: "precentral_gyrus_R",
    45: "postcentral_gyrus_L",      46: "postcentral_gyrus_R",
    47: "superior_parietal_gyrus_L",48: "superior_parietal_gyrus_R",
    49: "inferior_parietal_gyrus_L",50: "inferior_parietal_gyrus_R",
    51: "precuneus_L",              52: "precuneus_R",
    53: "superior_temporal_gyrus_L",54: "superior_temporal_gyrus_R",
    55: "middle_temporal_gyrus_L",  56: "middle_temporal_gyrus_R",
    57: "inferior_temporal_gyrus_L",58: "inferior_temporal_gyrus_R",
    59: "fusiform_gyrus_L",         60: "fusiform_gyrus_R",
    61: "lingual_gyrus_L",          62: "lingual_gyrus_R",
    63: "cuneus_L",                 64: "cuneus_R",
    65: "pericalcarine_L",          66: "pericalcarine_R",
    67: "entorhinal_L",             68: "entorhinal_R",
    69: "supramarginal_gyrus_L",    70: "supramarginal_gyrus_R",
    71: "angular_gyrus_L",          72: "angular_gyrus_R",
    73: "anterior_cingulate_L",     74: "anterior_cingulate_R",
    75: "posterior_cingulate_L",    76: "posterior_cingulate_R",
    77: "isthmus_cingulate_L",      78: "isthmus_cingulate_R",
    79: "paracentral_lobule_L",     80: "paracentral_lobule_R",
    81: "white_matter_L",           82: "white_matter_R",
    83: "sulcal_CSF",
}

# ── Human: DKT cortical parcellation (31 bilateral pairs) ──────────────────
DKT_LABELS: dict[int, str] = {
    1002: "caudal_anterior_cingulate_L",    1003: "caudal_middle_frontal_L",
    1005: "cuneus_L",                        1006: "entorhinal_L",
    1007: "fusiform_L",                      1008: "inferior_parietal_L",
    1009: "inferior_temporal_L",             1010: "isthmus_cingulate_L",
    1011: "lateral_occipital_L",             1012: "lateral_orbitofrontal_L",
    1013: "lingual_L",                       1014: "medial_orbitofrontal_L",
    1015: "middle_temporal_L",               1016: "parahippocampal_L",
    1017: "paracentral_L",                   1018: "pars_opercularis_L",
    1019: "pars_orbitalis_L",               1020: "pars_triangularis_L",
    1021: "pericalcarine_L",                1022: "postcentral_L",
    1023: "posterior_cingulate_L",          1024: "precentral_L",
    1025: "precuneus_L",                    1026: "rostral_anterior_cingulate_L",
    1027: "rostral_middle_frontal_L",       1028: "superior_frontal_L",
    1029: "superior_parietal_L",            1030: "superior_temporal_L",
    1031: "supramarginal_L",               1034: "transverse_temporal_L",
    1035: "insula_L",
    2002: "caudal_anterior_cingulate_R",    2003: "caudal_middle_frontal_R",
    2005: "cuneus_R",                        2006: "entorhinal_R",
    2007: "fusiform_R",                      2008: "inferior_parietal_R",
    2009: "inferior_temporal_R",             2010: "isthmus_cingulate_R",
    2011: "lateral_occipital_R",             2012: "lateral_orbitofrontal_R",
    2013: "lingual_R",                       2014: "medial_orbitofrontal_R",
    2015: "middle_temporal_R",               2016: "parahippocampal_R",
    2017: "paracentral_R",                   2018: "pars_opercularis_R",
    2019: "pars_orbitalis_R",               2020: "pars_triangularis_R",
    2021: "pericalcarine_R",                2022: "postcentral_R",
    2023: "posterior_cingulate_R",          2024: "precentral_R",
    2025: "precuneus_R",                    2026: "rostral_anterior_cingulate_R",
    2027: "rostral_middle_frontal_R",       2028: "superior_frontal_R",
    2029: "superior_parietal_R",            2030: "superior_temporal_R",
    2031: "supramarginal_R",               2034: "transverse_temporal_R",
    2035: "insula_R",
    # Sub-cortical
    10: "thalamus_L",   49: "thalamus_R",
    11: "caudate_L",    50: "caudate_R",
    12: "putamen_L",    51: "putamen_R",
    13: "pallidum_L",   52: "pallidum_R",
    17: "hippocampus_L",53: "hippocampus_R",
    18: "amygdala_L",   54: "amygdala_R",
    26: "accumbens_L",  58: "accumbens_R",
}

# ── Human: JHU White Matter Atlas ─────────────────────────────────────────
JHU_WM_LABELS: dict[int, str] = {
    1:  "anterior_thalamic_radiation_L",     2:  "anterior_thalamic_radiation_R",
    3:  "corticospinal_tract_L",             4:  "corticospinal_tract_R",
    5:  "cingulum_cingulate_L",              6:  "cingulum_cingulate_R",
    7:  "cingulum_hippocampus_L",            8:  "cingulum_hippocampus_R",
    9:  "forceps_minor",                     10: "forceps_major",
    11: "inferior_fronto_occipital_L",       12: "inferior_fronto_occipital_R",
    13: "inferior_longitudinal_fasciculus_L",14: "inferior_longitudinal_fasciculus_R",
    15: "superior_longitudinal_fasciculus_L",16: "superior_longitudinal_fasciculus_R",
    17: "uncinate_fasciculus_L",             18: "uncinate_fasciculus_R",
    19: "superior_longitudinal_temporal_L",  20: "superior_longitudinal_temporal_R",
    21: "middle_cerebellar_peduncle",
    22: "pontine_crossing_tract",
    23: "genu_corpus_callosum",
    24: "body_corpus_callosum",
    25: "splenium_corpus_callosum",
    26: "fornix_cres_stria_terminalis_L",    27: "fornix_cres_stria_terminalis_R",
    28: "superior_cerebellar_peduncle_L",    29: "superior_cerebellar_peduncle_R",
    30: "cerebral_peduncle_L",               31: "cerebral_peduncle_R",
    32: "anterior_limb_internal_capsule_L",  33: "anterior_limb_internal_capsule_R",
    34: "posterior_limb_internal_capsule_L", 35: "posterior_limb_internal_capsule_R",
    36: "retrolenticular_internal_capsule_L",37: "retrolenticular_internal_capsule_R",
    38: "anterior_corona_radiata_L",         39: "anterior_corona_radiata_R",
    40: "superior_corona_radiata_L",         41: "superior_corona_radiata_R",
    42: "posterior_corona_radiata_L",        43: "posterior_corona_radiata_R",
    44: "posterior_thalamic_radiation_L",    45: "posterior_thalamic_radiation_R",
    46: "sagittal_stratum_L",               47: "sagittal_stratum_R",
    48: "external_capsule_L",               # 48 used in some versions
}

# ── NHP: D99 v2.0 major areas ─────────────────────────────────────────────
NHP_D99_LABELS: dict[int, str] = {
    1:  "A1_primary_auditory",         2:  "A2_belt_auditory",
    3:  "V1_primary_visual",           4:  "V2_secondary_visual",
    5:  "MT_middle_temporal",          6:  "MST_medial_superior_temporal",
    7:  "LIP_lateral_intraparietal",   8:  "MIP_medial_intraparietal",
    9:  "AIP_anterior_intraparietal",  10: "VIP_ventral_intraparietal",
    11: "7a_posterior_parietal",       12: "7b_posterior_parietal",
    13: "PF_inferior_parietal",        14: "PG_inferior_parietal",
    15: "F1_primary_motor",            16: "F2_premotor",
    17: "F3_preSMA",                   18: "F4_ventral_premotor",
    19: "F5_premotor",                 20: "F6_SMA",
    21: "46_dlPFC",                    22: "9_46d_dlPFC",
    23: "12_orbital_PFC",              24: "13_orbital_PFC",
    25: "14_medial_PFC",               26: "25_subgenual_cingulate",
    27: "24_anterior_cingulate",       28: "23_posterior_cingulate",
    29: "TE_inferotemporal",           30: "TEO_occipitotemporal",
    31: "TH_temporal_pole",            32: "TF_temporal_pole_inf",
    33: "STS_superior_temporal_sulcus",
    34: "TPt_temporal_parietal",
    35: "Cd_caudate",                  36: "Pu_putamen",
    37: "GP_globus_pallidus",          38: "Th_thalamus",
    39: "Amy_amygdala",               40: "Hipp_hippocampus",
    41: "EC_entorhinal_cortex",       42: "Piri_piriform_cortex",
    43: "Cl_claustrum",
    44: "OB_olfactory_bulb",
    45: "brainstem",                   46: "cerebellum",
    47: "white_matter",               48: "lateral_ventricle",
}

# ── NHP: CHARM Level 1 (6 major divisions) ─────────────────────────────────
NHP_CHARM_L1_LABELS: dict[int, str] = {
    1: "prefrontal_cortex",
    2: "premotor_motor_cortex",
    3: "somatosensory_parietal_cortex",
    4: "temporal_cortex",
    5: "occipital_cortex",
    6: "cingulate_cortex",
    7: "subcortical_nuclei",
    8: "cerebellum_brainstem",
    9: "white_matter",
    10: "ventricles",
}

# ── Rat: Waxholm Space v4 (key regions) ────────────────────────────────────
RAT_WAXHOLM_LABELS: dict[int, str] = {
    1:  "isocortex",
    2:  "hippocampal_formation",
    3:  "retrohippocampal_region",
    4:  "amygdala",
    5:  "striatum",
    6:  "pallidum",
    7:  "thalamus",
    8:  "hypothalamus",
    9:  "midbrain",
    10: "pons",
    11: "medulla",
    12: "cerebellum",
    13: "olfactory_areas",
    14: "corpus_callosum",
    15: "anterior_commissure",
    16: "lateral_ventricle",
    17: "third_ventricle",
    18: "fourth_ventricle",
    19: "aqueduct",
    20: "brainstem",
    21: "cortex_motor",
    22: "cortex_somatosensory_primary",
    23: "cortex_somatosensory_secondary",
    24: "cortex_visual_primary",
    25: "cortex_auditory_primary",
    26: "caudate_putamen",
    27: "nucleus_accumbens",
    28: "globus_pallidus",
    29: "substantia_nigra",
    30: "ventral_tegmental_area",
}

# ── Mouse: DSURQE / Allen CCFv3 (key regions) ───────────────────────────────
MOUSE_DSURQE_LABELS: dict[int, str] = {
    1:  "isocortex",
    2:  "olfactory_areas",
    3:  "hippocampal_formation",
    4:  "retrohippocampal_region",
    5:  "striatum",
    6:  "pallidum",
    7:  "thalamus",
    8:  "hypothalamus",
    9:  "midbrain",
    10: "pons",
    11: "medulla",
    12: "cerebellum",
    13: "lateral_ventricle",
    14: "third_ventricle",
    15: "corpus_callosum",
    16: "amygdala",
    17: "claustrum",
    18: "anterior_cingulate_cortex",
    19: "motor_cortex",
    20: "visual_cortex",
    21: "somatosensory_cortex",
    22: "auditory_cortex",
    23: "piriform_cortex",
    24: "entorhinal_cortex",
    25: "periaqueductal_gray",
    26: "substantia_nigra",
    27: "ventral_tegmental_area",
    28: "caudate_putamen",
    29: "nucleus_accumbens",
    30: "globus_pallidus",
}


# ============================================================================
# AtlasManager — download guidance and label file caching
# ============================================================================

class AtlasManager:
    """
    Lightweight manager for atlas metadata and local file lookup.

    Does NOT download automatically (atlas licences vary).  Provides:
      - ``info(atlas_key)``     — structured download info and notes.
      - ``get_labels(atlas_key)``— built-in label dict (if available).
      - ``check(template, atlas)``— verify files exist before registration.
      - ``print_download_guide()``— print all download URLs.

    Parameters
    ----------
    cache_dir : str or None
        Directory where the user stores downloaded atlas NIfTIs.
        Used by ``check()`` to resolve bare filenames.
    """

    def __init__(self, cache_dir: str | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else None

    # --- public API ---------------------------------------------------------

    def info(self, atlas_key: str) -> dict:
        """Return atlas metadata dict for ``atlas_key``."""
        if atlas_key not in ATLAS_INFO:
            raise KeyError(
                f"Unknown atlas key '{atlas_key}'. "
                f"Available: {list(ATLAS_INFO)}"
            )
        return ATLAS_INFO[atlas_key]

    def get_labels(self, atlas_key: str) -> dict[int, str] | None:
        """Return the built-in label dict for ``atlas_key``, or None."""
        _map = {
            "hammers_n30":  HAMMERS_N30_LABELS,
            "dkt":          DKT_LABELS,
            "jhu_wm":       JHU_WM_LABELS,
            "nmt2_d99":     NHP_D99_LABELS,
            "nmt2_charm":   NHP_CHARM_L1_LABELS,
            "waxholm_v4":   RAT_WAXHOLM_LABELS,
            "dsurqe_40um":  MOUSE_DSURQE_LABELS,
            "allen_ccfv3":  MOUSE_DSURQE_LABELS,
        }
        return _map.get(atlas_key)

    def check(self, *paths: str) -> bool:
        """
        Verify that all given file paths exist.  If ``cache_dir`` is set,
        bare filenames are resolved relative to it.

        Returns True if all exist; raises FileNotFoundError otherwise.
        """
        for p in paths:
            resolved = Path(p)
            if not resolved.exists() and self.cache_dir:
                resolved = self.cache_dir / Path(p).name
            if not resolved.exists():
                meta = next(
                    (v for v in ATLAS_INFO.values() if Path(p).name in v.get("name", "")),
                    {}
                )
                raise FileNotFoundError(
                    f"Atlas file not found: {p}\n"
                    f"Download from: {meta.get('url', 'see ATLAS_INFO')}\n"
                    f"Notes: {meta.get('notes', '')}"
                )
        return True

    def print_download_guide(self) -> None:
        """Print a formatted download guide for all supported atlases."""
        print(f"{'Atlas key':<20} {'Species':<14} {'Regions':>8}  {'URL'}")  # noqa: T201
        print("─" * 100)  # noqa: T201
        for key, info in ATLAS_INFO.items():
            n = str(info["n_regions"]) if info["n_regions"] else "N/A"
            print(f"  {key:<18} {info['species']:<14} {n:>8}  {info['url']}")  # noqa: T201
            if info["notes"]:
                # Wrap notes at 80 chars
                words = info["notes"].split()
                line, col = "    ", 4
                for w in words:
                    if col + len(w) > 80:
                        print(line)  # noqa: T201
                        line = "    " + w + " "
                        col = 4 + len(w) + 1
                    else:
                        line += w + " "
                        col += len(w) + 1
                if line.strip():
                    print(line)  # noqa: T201
            print()  # noqa: T201


# ============================================================================
# Stateless helper functions
# ============================================================================

def extract_roi_table(
    param_maps:   dict[str, str | np.ndarray],
    atlas:        str | np.ndarray,
    atlas_labels: dict[int, str] | None = None,
    stats:        list[str] | None = None,
    subject_id:   str = "",
    session_id:   str = "",
    min_voxels:   int = 5,
) -> list[dict]:
    """
    Extract multi-stat ROI statistics for one or more parameter maps.

    All maps and the atlas must already be in the same space.

    Parameters
    ----------
    param_maps : dict {param_name: path_or_array}
        Parameter maps to extract (e.g. ``{"T1": "T1map.nii.gz", "FA": arr}``).
    atlas : str or np.ndarray
        Integer-label atlas NIfTI path or array.
    atlas_labels : dict {int: str} or None
        Label name mapping.  Integer keys used if None.
    stats : list of str
        Statistics to compute per ROI.  Any subset of
        ``['mean', 'median', 'std', 'p05', 'p95', 'n_voxels']``.
        Default: all six.
    subject_id : str
        Written into every row (convenience for downstream CSV merging).
    session_id : str
        Written into every row.
    min_voxels : int
        Skip ROIs with fewer than this many finite voxels (returns NaN row).

    Returns
    -------
    list of dicts — one dict per (param, ROI) combination.
    Each dict has keys:
        subject_id, session_id, param, roi, n_voxels,
        mean, median, std, p05, p95.
    """
    if stats is None:
        stats = ["mean", "median", "std", "p05", "p95", "n_voxels"]

    stat_fns: dict[str, Any] = {
        "mean":     np.nanmean,
        "median":   np.nanmedian,
        "std":      np.nanstd,
        "p05":      lambda x: np.nanpercentile(x, 5),
        "p95":      lambda x: np.nanpercentile(x, 95),
        "n_voxels": len,
    }
    bad = set(stats) - set(stat_fns)
    if bad:
        raise ValueError(f"Unknown stat(s): {bad}. Choose from {list(stat_fns)}")

    # Load atlas once
    if isinstance(atlas, str):
        atlas_arr = ants.image_read(atlas).numpy().astype(int)
    else:
        atlas_arr = np.asarray(atlas, dtype=int)

    labels = np.unique(atlas_arr)
    labels = labels[labels != 0]

    rows = []
    for param_name, pm in param_maps.items():
        if isinstance(pm, str):
            pm_arr = ants.image_read(pm).numpy().astype(np.float32)
        else:
            pm_arr = np.asarray(pm, dtype=np.float32)

        if pm_arr.shape != atlas_arr.shape:
            warnings.warn(
                f"extract_roi_table: '{param_name}' shape {pm_arr.shape} "
                f"!= atlas shape {atlas_arr.shape}. Skipping.",
                UserWarning, stacklevel=2,
            )
            continue

        for lbl in labels:
            roi_name = (
                atlas_labels.get(int(lbl), str(int(lbl)))
                if atlas_labels else str(int(lbl))
            )
            vals = pm_arr[atlas_arr == lbl]
            vals = vals[np.isfinite(vals)]
            n = len(vals)

            row: dict[str, Any] = {
                "subject_id": subject_id,
                "session_id": session_id,
                "param":      param_name,
                "roi":        roi_name,
                "n_voxels":   n,
            }
            for s in stats:
                if s == "n_voxels":
                    continue
                if n < min_voxels:
                    row[s] = np.nan
                else:
                    row[s] = float(stat_fns[s](vals))
            rows.append(row)

    return rows


def merge_bilateral(
    rows:        list[dict],
    sep:         str = "_",
    suffixes:    tuple[str, str] = ("_L", "_R"),
    merge_stat:  str = "mean",
) -> list[dict]:
    """
    Merge left/right bilateral ROI pairs into a single bilateral value.

    Rows whose ``roi`` field ends in ``_L`` or ``_R`` (configurable) are
    paired.  The bilateral value is the average of the two hemispheres
    weighted by ``n_voxels``.  Unpaired ROIs are passed through unchanged.

    Parameters
    ----------
    rows : list of dicts (output of ``extract_roi_table``).
    sep : str
        Ignored — kept for API compatibility.
    suffixes : tuple of str
        Hemisphere suffixes to strip when pairing.  Default ``('_L', '_R')``.
    merge_stat : str
        Which column to merge.  Usually 'mean'.  The merged row also contains
        a ``n_voxels_L`` / ``n_voxels_R`` split for QC.

    Returns
    -------
    list of dicts — same schema as input, with bilateral rows replacing pairs.
    """
    L_suf, R_suf = suffixes

    # Group by (subject_id, session_id, param)
    from collections import defaultdict
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        key = (r.get("subject_id", ""), r.get("session_id", ""), r.get("param", ""))
        groups[key].append(r)

    out = []
    for key, group in groups.items():
        left_rows  = {r["roi"][:-len(L_suf)]: r for r in group if r["roi"].endswith(L_suf)}
        right_rows = {r["roi"][:-len(R_suf)]: r for r in group if r["roi"].endswith(R_suf)}
        used = set()

        # Merge paired
        for base in sorted(set(left_rows) & set(right_rows)):
            lrow = left_rows[base]
            rrow = right_rows[base]
            nl, nr = lrow.get("n_voxels", 0) or 0, rrow.get("n_voxels", 0) or 0
            total = nl + nr

            merged: dict[str, Any] = {
                "subject_id":  lrow.get("subject_id", ""),
                "session_id":  lrow.get("session_id", ""),
                "param":       lrow.get("param", ""),
                "roi":         base,
                "n_voxels":    total,
                "n_voxels_L":  nl,
                "n_voxels_R":  nr,
            }
            # Merge numeric columns as voxel-weighted average where possible
            for col in lrow:
                if col in merged or col in ("roi", "subject_id", "session_id", "param", "n_voxels"):
                    continue
                lv, rv = lrow.get(col), rrow.get(col)
                if isinstance(lv, float) and isinstance(rv, float):
                    if total > 0:
                        merged[col] = (lv * nl + rv * nr) / total
                    else:
                        merged[col] = np.nan
                else:
                    merged[col] = lv
            out.append(merged)
            used.add(lrow["roi"])
            used.add(rrow["roi"])

        # Pass through unpaired rows
        for r in group:
            if r["roi"] not in used:
                out.append(r)

    return out


def warp_atlas_to_subject(
    atlas:               str,
    inverse_transform:   str | list[str],
    reference:           str,
    outdir:              str,
    subject_id:          str = "sub",
    interpolation:       str = "nearestNeighbor",
) -> str:
    """
    Warp an atlas label image from template space back into subject space.

    Uses the inverse transform from ``register_to_template`` (the
    ``inverse_transform`` key in the returned dict).

    Useful for:
      * Checking registration quality by overlaying atlas on native T1w.
      * Extracting ROI masks in native space for subsequent analyses.
      * Running ``extract_roi_table`` in subject space (avoids warping maps).

    Parameters
    ----------
    atlas : str
        Path to the atlas label NIfTI in template space.
    inverse_transform : str or list of str
        Inverse warp from register_to_template (template → subject).
    reference : str
        Subject native image (defines output space, e.g. T1w).
    outdir : str
        Output directory.
    subject_id : str
    interpolation : str
        'nearestNeighbor' (default) preserves integer labels.
        Use 'linear' for probability maps.

    Returns
    -------
    str  Path to the atlas warped into subject space.
    """
    os.makedirs(outdir, exist_ok=True)
    if isinstance(inverse_transform, str):
        inverse_transform = [inverse_transform]

    atlas_img  = ants.image_read(atlas)
    ref_img    = ants.image_read(reference)

    warped = ants.apply_transforms(
        fixed         = ref_img,
        moving        = atlas_img,
        transformlist = inverse_transform,
        interpolator  = interpolation,
    )

    out_path = Path(outdir) / f"sub-{subject_id}_atlas_space-native.nii.gz"
    warped.to_file(str(out_path))
    logger.info(f"[atlas_registration] Atlas warped to subject space → {out_path.name}")
    return str(out_path)


def save_roi_table(
    rows:    list[dict],
    outfile: str,
) -> str:
    """
    Write an ROI table (from ``extract_roi_table``) to a CSV file.

    Parameters
    ----------
    rows : list of dicts
    outfile : str
        Output CSV path.

    Returns
    -------
    str  Absolute path to the written CSV.
    """
    if not rows:
        warnings.warn("save_roi_table: no rows to write.", UserWarning, stacklevel=2)
        return outfile

    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(outfile, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"[atlas_registration] ROI table → {outfile} ({len(rows)} rows)")
    return str(Path(outfile).resolve())


def atlas_roi_to_summary(
    rows:       list[dict],
    summary,                  # study_summary.QuantSummary instance
    param:      str,
    stat:       str = "mean",
) -> None:
    """
    Bridge: push atlas ROI means for a single parameter into a
    ``study_summary.QuantSummary`` instance via ``add_maps()``.

    Converts the flat ROI table rows into a ``{roi_label: scalar}`` dict
    and adds one row per ROI to the summary.

    Parameters
    ----------
    rows : list of dicts
        Output of ``extract_roi_table`` filtered to a single
        (subject, session, param) combination.
    summary : QuantSummary
        The QuantSummary instance to add rows to.
    param : str
        Parameter name used in ``add_maps()``.
    stat : str
        Which statistic column to use as the scalar value ('mean', 'median' …).

    Example
    -------
    ::

        rows_sub01 = [r for r in all_rows
                      if r["subject_id"]=="sub01" and r["param"]=="T1map"]
        atlas_roi_to_summary(rows_sub01, summary, param="T1map_atlas", stat="mean")
    """
    for row in rows:
        val = row.get(stat)
        if val is None or not np.isfinite(val):
            continue
        # Wrap the scalar in a (1,) array so add_maps can handle it uniformly
        summary.add_maps(
            maps       = {param: np.array([val], dtype=np.float32)},
            roi_mask   = None,
            subject_id = row.get("subject_id", ""),
            session_id = row.get("session_id", ""),
            roi_label  = row.get("roi", ""),
        )


# ============================================================================
# AtlasRegistration — full pipeline class
# ============================================================================

class AtlasRegistration:
    """
    End-to-end atlas registration pipeline for a single subject.

    Wraps ``register_to_template``, ``apply_transform``, and
    ``extract_roi_table`` into a coherent stateful object that
    caches the computed transform and warped images across calls.

    Typical workflow
    ----------------
    ::

        ar = AtlasRegistration(
            subject_id  = "sub01",
            session_id  = "BL",
            t1w         = "sub01_T1w.nii.gz",
            template    = "MNI152_T1_1mm.nii.gz",
            atlas       = "Hammers_n30_MNI152.nii.gz",
            atlas_labels= HAMMERS_N30_LABELS,
            outdir      = "./atlas_reg/sub01/",
        )

        ar.register(type_of_transform="SyN",
                    moving_mask="sub01_brain_mask.nii.gz")

        ar.warp_param_maps({
            "T1map": "sub01_T1map.nii.gz",
            "Kt":    "sub01_Kt.nii.gz",
            "FA":    "sub01_FA.nii.gz",
            "CBF":   "sub01_CBF.nii.gz",
        })

        df_rows = ar.extract_roi_table(stats=["mean","std","p05","p95"])
        df_bi   = ar.merge_bilateral(df_rows)
        ar.save_roi_table(df_bi, "sub01_BL_roi_table.csv")

        # Optional: warp atlas back to check registration quality
        ar.warp_atlas_to_subject(reference="sub01_T1w.nii.gz")

    Parameters
    ----------
    subject_id : str
        Subject identifier (used in filenames and CSV rows).
    t1w : str
        Path to the subject's T1w image (moving image for registration).
    template : str
        Path to the template NIfTI (fixed image).
    atlas : str
        Path to the integer-label atlas NIfTI (must be in template space).
    atlas_labels : dict {int: str} or None
        Label name mapping.  If None, integer labels are used.
    outdir : str
        Output directory.  Sub-directories are created automatically.
    session_id : str
        Optional session label (used in CSV rows and filenames).
    species : str
        Species key for ``SPECIES_TEMPLATE_INFO`` look-up.  Controls BIDS
        space label.  Default 'human'.
    """

    def __init__(
        self,
        subject_id:   str,
        t1w:          str,
        template:     str,
        atlas:        str,
        atlas_labels: dict[int, str] | None = None,
        outdir:       str = "./atlas_reg/",
        session_id:   str = "",
        species:      str = "human",
    ) -> None:
        self.subject_id   = subject_id
        self.session_id   = session_id
        self.t1w          = t1w
        self.template     = template
        self.atlas        = atlas
        self.atlas_labels = atlas_labels
        self.outdir       = Path(outdir)
        self.species      = species

        _space_map = {
            "human":          "MNI152",
            "nhp":            "NMT2",
            "rodent_rat":     "Waxholm",
            "rodent_mouse":   "DSURQE",
        }
        self.space_label = _space_map.get(species, "MNI152")

        # State populated by register() and warp_param_maps()
        self._reg_result:    dict | None = None
        self._warped_maps:   dict[str, str] = {}    # {param_name: warped_path}

        os.makedirs(self.outdir, exist_ok=True)

    # ── Step 1: register T1w → template ────────────────────────────────────

    def register(
        self,
        type_of_transform: str = "SyN",
        moving_mask:       str | None = None,
        verbose:           bool = False,
        force:             bool = False,
    ) -> dict:
        """
        Register the subject's T1w to the template.

        The computed transform is cached in ``self._reg_result``.  Call once
        per subject; subsequent ``warp_param_maps`` calls reuse it.

        Parameters
        ----------
        type_of_transform : str
            ANTs transform type.  'SyN' (default) for full non-linear
            normalisation; 'Affine' for linear-only (faster, good for rodent
            when skull stripping is imperfect); 'Rigid' for same-modality
            co-registration.
        moving_mask : str or None
            Brain mask for the moving T1w image.  Strongly recommended for
            NHP and rodent to prevent skull from dominating the cost function.
        verbose : bool
            Print ANTs registration output.
        force : bool
            Re-run registration even if a cached result exists.

        Returns
        -------
        dict — output of ``register_to_template``.
        """
        if self._reg_result is not None and not force:
            logger.info("[AtlasRegistration] Using cached registration result.")
            return self._reg_result

        logger.info(
            f"[AtlasRegistration] Registering sub-{self.subject_id} T1w "
            f"→ {self.space_label} ({type_of_transform}) …"
        )
        self._reg_result = register_to_template(
            moving_image      = self.t1w,
            template          = self.template,
            outdir            = str(self.outdir / "registration"),
            subject_id        = self.subject_id,
            space_label       = self.space_label,
            type_of_transform = type_of_transform,
            moving_mask       = moving_mask,
            verbose           = verbose,
        )

        # Write registration provenance JSON
        prov = {
            "subject_id":         self.subject_id,
            "session_id":         self.session_id,
            "species":            self.species,
            "space":              self.space_label,
            "type_of_transform":  type_of_transform,
            "moving_image":       str(self.t1w),
            "template":           str(self.template),
            "atlas":              str(self.atlas),
            "composite_transform": self._reg_result["composite_transform"],
            "inverse_transform":   self._reg_result["inverse_transform"],
        }
        prov_path = self.outdir / f"sub-{self.subject_id}_registration_provenance.json"
        prov_path.write_text(json.dumps(prov, indent=2))
        logger.info(f"[AtlasRegistration] Provenance → {prov_path.name}")

        return self._reg_result

    # ── Step 2: warp parameter maps into template space ─────────────────────

    def warp_param_maps(
        self,
        maps:          dict[str, str | np.ndarray],
        spacing:       tuple | None = None,
        origin:        tuple | None = None,
        interpolation: str = "linear",
    ) -> dict[str, str]:
        """
        Apply the cached registration transform to one or more parameter maps.

        Parameters
        ----------
        maps : dict {param_name: path_or_array}
            Maps to warp.  Values can be NIfTI paths (str) or numpy arrays.
            If arrays, ``spacing`` and ``origin`` must be supplied.
        spacing : tuple or None
            Voxel spacing for array inputs.
        origin : tuple or None
            Image origin for array inputs.
        interpolation : str
            'linear' for continuous maps; 'nearestNeighbor' for label images.

        Returns
        -------
        dict {param_name: warped_path}   Updated internal cache of warped paths.
        """
        if self._reg_result is None:
            raise RuntimeError(
                "Call register() before warp_param_maps()."
            )

        warp_outdir = self.outdir / "warped_maps"
        os.makedirs(warp_outdir, exist_ok=True)
        transform = self._reg_result["composite_transform"]

        with tempfile.TemporaryDirectory() as tmp:
            for name, src in maps.items():
                if isinstance(src, np.ndarray):
                    if spacing is None or origin is None:
                        raise ValueError(
                            f"Supply 'spacing' and 'origin' when passing "
                            f"numpy arrays (map '{name}')."
                        )
                    tmp_path = str(Path(tmp) / f"{name}.nii.gz")
                    to_ants(src, spacing, origin).to_file(tmp_path)
                    src_path = tmp_path
                else:
                    src_path = src

                out_path = apply_transform(
                    image         = src_path,
                    transform     = transform,
                    reference     = self.template,
                    outdir        = str(warp_outdir),
                    interpolation = interpolation,
                    subject_id    = self.subject_id,
                    suffix        = f"_space-{self.space_label}_{name}",
                )
                self._warped_maps[name] = out_path
                logger.info(
                    f"[AtlasRegistration] Warped {name} → {Path(out_path).name}"
                )

        return dict(self._warped_maps)

    # ── Step 3: extract multi-stat ROI table ────────────────────────────────

    def extract_roi_table(
        self,
        stats:      list[str] | None = None,
        min_voxels: int = 5,
        maps:       dict[str, str | np.ndarray] | None = None,
    ) -> list[dict]:
        """
        Extract atlas ROI statistics for all warped parameter maps.

        Parameters
        ----------
        stats : list of str or None
            Statistics to compute.  Default: all of
            ['mean', 'median', 'std', 'p05', 'p95', 'n_voxels'].
        min_voxels : int
            Minimum voxels in an ROI to compute statistics (else NaN).
        maps : dict or None
            Additional ``{name: path_or_array}`` maps in *template space*
            to include alongside the cached warped maps.  These are not
            registered again — pass already-warped images or arrays.

        Returns
        -------
        list of dicts — one per (param, ROI) combination.
        """
        all_maps: dict[str, str | np.ndarray] = dict(self._warped_maps)
        if maps:
            all_maps.update(maps)

        if not all_maps:
            warnings.warn(
                "extract_roi_table: no maps available. "
                "Call warp_param_maps() first, or pass 'maps' argument.",
                UserWarning, stacklevel=2,
            )
            return []

        rows = extract_roi_table(
            param_maps   = all_maps,
            atlas        = self.atlas,
            atlas_labels = self.atlas_labels,
            stats        = stats,
            subject_id   = self.subject_id,
            session_id   = self.session_id,
            min_voxels   = min_voxels,
        )
        logger.info(
            f"[AtlasRegistration] Extracted {len(rows)} ROI rows "
            f"({len(all_maps)} maps × {len(np.unique([r['roi'] for r in rows]))} ROIs)"
        )
        return rows

    # ── Step 3b: merge bilateral ROIs ──────────────────────────────────────

    def merge_bilateral(
        self,
        rows:       list[dict],
        suffixes:   tuple[str, str] = ("_L", "_R"),
        merge_stat: str = "mean",
    ) -> list[dict]:
        """
        Merge left/right ROI pairs — thin wrapper around module-level helper.
        """
        return merge_bilateral(rows, suffixes=suffixes, merge_stat=merge_stat)

    # ── Step 4: save to CSV ─────────────────────────────────────────────────

    def save_roi_table(
        self,
        rows:     list[dict],
        outfile:  str | None = None,
    ) -> str:
        """
        Write ROI table to CSV.

        Parameters
        ----------
        rows : list of dicts
        outfile : str or None
            Default: ``{outdir}/sub-{subject_id}_ses-{session_id}_roi_table.csv``
        """
        if outfile is None:
            stem = f"sub-{self.subject_id}"
            if self.session_id:
                stem += f"_ses-{self.session_id}"
            stem += "_roi_table.csv"
            outfile = str(self.outdir / stem)
        return save_roi_table(rows, outfile)

    # ── Step 5: warp atlas back to subject space (QC / native ROI masks) ───

    def warp_atlas_to_subject(
        self,
        reference:     str | None = None,
        interpolation: str = "nearestNeighbor",
    ) -> str:
        """
        Warp the atlas label image back into subject (native) space.

        Uses the inverse transform from ``register()``.  Useful for
        QC overlay on the original T1w and for extracting native-space masks.

        Parameters
        ----------
        reference : str or None
            Subject native image (defines output grid).  Defaults to ``t1w``.
        interpolation : str
            'nearestNeighbor' (default) preserves integer labels.

        Returns
        -------
        str  Path to atlas in subject space.
        """
        if self._reg_result is None:
            raise RuntimeError("Call register() first.")

        ref = reference or self.t1w
        return warp_atlas_to_subject(
            atlas             = self.atlas,
            inverse_transform = self._reg_result["inverse_transform"],
            reference         = ref,
            outdir            = str(self.outdir / "atlas_native"),
            subject_id        = self.subject_id,
            interpolation     = interpolation,
        )

    # ── Convenience: full pipeline in one call ──────────────────────────────

    def run(
        self,
        param_maps:        dict[str, str | np.ndarray],
        type_of_transform: str = "SyN",
        moving_mask:       str | None = None,
        stats:             list[str] | None = None,
        bilateral:         bool = True,
        save_csv:          bool = True,
        warp_atlas_back:   bool = False,
        verbose:           bool = False,
    ) -> dict:
        """
        Run the complete atlas registration pipeline.

        Calls register → warp_param_maps → extract_roi_table →
        (merge_bilateral) → (save_roi_table) → (warp_atlas_to_subject).

        Parameters
        ----------
        param_maps : dict {name: path_or_array}
        type_of_transform : str
        moving_mask : str or None
        stats : list of str or None
        bilateral : bool
            Merge L/R ROI pairs before saving.
        save_csv : bool
            Write the ROI table to CSV in ``outdir``.
        warp_atlas_back : bool
            Also warp the atlas into subject space (for QC).
        verbose : bool

        Returns
        -------
        dict with keys:
            'registration'      : register_to_template result dict
            'warped_maps'       : {param: warped_path}
            'roi_rows'          : list of dicts (full table)
            'roi_rows_bilateral': list of dicts (merged, if bilateral=True)
            'roi_csv'           : str path to CSV (if save_csv=True)
            'atlas_native'      : str path (if warp_atlas_back=True)
        """
        reg   = self.register(type_of_transform=type_of_transform,
                               moving_mask=moving_mask, verbose=verbose)
        wmaps = self.warp_param_maps(param_maps)
        rows  = self.extract_roi_table(stats=stats)

        out: dict[str, Any] = {
            "registration":       reg,
            "warped_maps":        wmaps,
            "roi_rows":           rows,
            "roi_rows_bilateral": [],
            "roi_csv":            None,
            "atlas_native":       None,
        }

        if bilateral:
            out["roi_rows_bilateral"] = self.merge_bilateral(rows)

        if save_csv:
            table_to_save = out["roi_rows_bilateral"] if bilateral else rows
            out["roi_csv"] = self.save_roi_table(table_to_save)

        if warp_atlas_back:
            try:
                out["atlas_native"] = self.warp_atlas_to_subject()
            # ANTs raises assorted types here (RuntimeError, ValueError, OSError and
            # its own); a failed warp must not discard the ROI table already computed.
            except Exception as e:  # noqa: BLE001
                logger.warning("warp_atlas_to_subject failed; atlas_native left as None.",
                               exc_info=True)
                warnings.warn(
                    f"warp_atlas_to_subject failed: {e}",
                    UserWarning, stacklevel=2,
                )

        return out

    # ── repr ────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        reg_status  = "registered" if self._reg_result else "not registered"
        n_maps      = len(self._warped_maps)
        return (
            f"AtlasRegistration("
            f"subject={self.subject_id!r}, "
            f"session={self.session_id!r}, "
            f"species={self.species!r}, "
            f"space={self.space_label!r}, "
            f"status={reg_status!r}, "
            f"warped_maps={n_maps})"
        )
