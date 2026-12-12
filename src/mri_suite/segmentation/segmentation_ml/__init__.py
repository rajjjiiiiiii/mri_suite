"""
segmentation_ml.py — ANTsPyNet Deep Learning Segmentation
==========================================================
Wrappers around ANTsPyNet pre-trained models for brain segmentation,
parcellation, structural phenotyping, and image enhancement.

All functions download model weights on first call (cached in
~/.antspynet/), then run inference locally.  No GPU is required
but a GPU reduces runtime by 5–10×.

Modules wrapped
---------------
  Brain extraction        brain_extraction()
  Six-tissue segmentation deep_atropos()
  WMH segmentation        wmh_segmentation()
  Hippocampus             deep_flash()
  Cortical thickness      cortical_thickness()
  DKT parcellation        desikan_killiany_tourville_labeling()
  Subcortical parcellation harvard_oxford_atlas_labeling()
  Perivascular spaces     pvs_segmentation()
  Brain AGE               brain_age()
  Tumour segmentation     brain_tumor_segmentation()
  Super-resolution        mri_super_resolution()
  Data augmentation       augment_image() / augmentation_pipeline()

Integration with the mri-suite
-------------------------------
Each function returns a standardised dict with:
  - numpy arrays for all output maps
  - paths to written NIfTI files (when outdir is provided)
  - metadata dict written as a JSON sidecar

The module also provides drop-in replacements for the Otsu-based brain
mask and NAWM estimation fallbacks used across the suite:
  segment_brain_mask()  — replaces _make_brain_mask() in aria_analysis.py
  segment_nawm()        — replaces _estimate_nawm_mask() in aria_analysis.py

References
----------
Tustison NJ et al. (2021). ANTsX neuroimaging ecosystem. arXiv:2104.13159.
Tustison NJ et al. (2024). ANTsX neuroimaging-derived structural phenotypes
  of UK Biobank. Scientific Reports 14:8848.

Quick start
-----------
    from mri_suite.segmentation.segmentation_ml import (
        segment_brain,
        segment_tissues,
        segment_wmh,
        segment_hippocampus,
        compute_cortical_thickness,
        parcellate_dkt,
        parcellate_subcortical,
        segment_pvs,
        estimate_brain_age,
        segment_tumor,
        super_resolve,
        augment_image,
    )

    # Brain mask from T1w
    result = segment_brain("sub01_T1w.nii.gz", modality="t1")

    # Six-tissue segmentation
    result = segment_tissues("sub01_T1w.nii.gz")

    # WMH from FLAIR (+ optional T1w)
    result = segment_wmh("sub01_FLAIR.nii.gz",
                          t1_image="sub01_T1w.nii.gz",
                          model="antsxnet")
"""

from __future__ import annotations

import logging

from ._common import _load as _load
from ._common import _out as _out
from ._common import _require_antspynet as _require_antspynet
from ._common import _save as _save
from .anatomy import DEEPFLASH_LABELS as DEEPFLASH_LABELS
from .anatomy import HYPOTHALAMUS_LABELS as HYPOTHALAMUS_LABELS
from .anatomy import compute_cortical_thickness as compute_cortical_thickness
from .anatomy import (
    compute_cortical_thickness_longitudinal as compute_cortical_thickness_longitudinal,
)
from .anatomy import parcellate_dkt as parcellate_dkt
from .anatomy import parcellate_subcortical as parcellate_subcortical
from .anatomy import segment_cerebellum as segment_cerebellum
from .anatomy import segment_claustrum as segment_claustrum
from .anatomy import segment_hippocampus as segment_hippocampus
from .anatomy import segment_hypothalamus as segment_hypothalamus
from .anatomy import segment_vessels as segment_vessels
from .image_tools import augment_image as augment_image
from .image_tools import classify_mri_modality as classify_mri_modality
from .image_tools import estimate_brain_age as estimate_brain_age
from .image_tools import inpaint_head as inpaint_head
from .image_tools import standardise_t1w as standardise_t1w
from .image_tools import super_resolve as super_resolve
from .lesions import TUMOR_LABELS as TUMOR_LABELS
from .lesions import WMH_MODELS as WMH_MODELS
from .lesions import enhance_aria_analysis as enhance_aria_analysis
from .lesions import segment_pvs as segment_pvs
from .lesions import segment_t1_lesions as segment_t1_lesions
from .lesions import segment_tumor as segment_tumor
from .lesions import segment_wmh as segment_wmh
from .lung import LUNG_EXTRACTION_MODALITIES as LUNG_EXTRACTION_MODALITIES
from .lung import VENTILATION_LABELS as VENTILATION_LABELS
from .lung import extract_lung_mask as extract_lung_mask
from .lung import segment_airways as segment_airways
from .lung import segment_lung_ventilation as segment_lung_ventilation
from .lung import segment_pulmonary_arteries as segment_pulmonary_arteries
from .rodent import MOUSE_MODALITIES as MOUSE_MODALITIES
from .rodent import MOUSE_PARCELLATION_ATLASES as MOUSE_PARCELLATION_ATLASES
from .rodent import _otsu_brain_mask as _otsu_brain_mask
from .rodent import segment_mouse_cortical_thickness as segment_mouse_cortical_thickness
from .rodent import segment_mouse_histology_brain as segment_mouse_histology_brain
from .rodent import segment_mouse_histology_cerebellum as segment_mouse_histology_cerebellum
from .rodent import segment_mouse_parcellation as segment_mouse_parcellation
from .rodent import segment_rodent_brain as segment_rodent_brain
from .rodent import super_resolve_mouse_histology as super_resolve_mouse_histology
from .tissue import ATROPOS_CORTICAL_LABEL as ATROPOS_CORTICAL_LABEL
from .tissue import ATROPOS_CSF_LABEL as ATROPOS_CSF_LABEL
from .tissue import ATROPOS_DEEP_GM_LABEL as ATROPOS_DEEP_GM_LABEL
from .tissue import ATROPOS_LABELS as ATROPOS_LABELS
from .tissue import ATROPOS_WM_LABEL as ATROPOS_WM_LABEL
from .tissue import segment_brain as segment_brain
from .tissue import segment_brain_mask as segment_brain_mask
from .tissue import segment_nawm as segment_nawm
from .tissue import segment_tissues as segment_tissues

logger = logging.getLogger(__name__)

__all__ = [
    # Brain segmentation (existing)
    "segment_brain",
    "segment_brain_mask",
    "segment_tissues",
    "segment_nawm",
    "segment_wmh",
    "segment_hippocampus",
    "compute_cortical_thickness",
    "parcellate_dkt",
    "parcellate_subcortical",
    "segment_pvs",
    "estimate_brain_age",
    "segment_tumor",
    "super_resolve",
    "augment_image",
    "segment_vessels",
    "segment_cerebellum",
    "enhance_aria_analysis",
    "segment_rodent_brain",
    "segment_mouse_parcellation",
    "segment_mouse_cortical_thickness",
    # New additions
    "standardise_t1w",
    "classify_mri_modality",
    "segment_t1_lesions",
    "compute_cortical_thickness_longitudinal",
    "segment_hypothalamus",
    "segment_claustrum",
    "inpaint_head",
    "extract_lung_mask",
    "segment_lung_ventilation",
    "segment_airways",
    "segment_pulmonary_arteries",
    "segment_mouse_histology_brain",
    "segment_mouse_histology_cerebellum",
    "super_resolve_mouse_histology",
    # Label maps
    "ATROPOS_LABELS",
    "DEEPFLASH_LABELS",
    "TUMOR_LABELS",
    "WMH_MODELS",
    "MOUSE_MODALITIES",
    "MOUSE_PARCELLATION_ATLASES",
    "HYPOTHALAMUS_LABELS",
    "VENTILATION_LABELS",
    "LUNG_EXTRACTION_MODALITIES",
]
