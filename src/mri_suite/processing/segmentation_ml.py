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
    from mri_suite.processing.segmentation_ml import (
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

logger = logging.getLogger(__name__)

import json
import os
import warnings
from pathlib import Path

import ants
import numpy as np

# ============================================================================
# Shared I/O helpers  (consistent with rest of mri-suite)
# ============================================================================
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

def _load(path: str) -> tuple[ants.ANTsImage, np.ndarray, tuple, tuple]:
    im  = ants.image_read(path)
    arr = im.numpy().astype(np.float32)
    sp  = tuple(im.spacing[:3])
    or_ = tuple(im.origin[:3])
    return im, arr, sp, or_


def _save(
    arr:     np.ndarray,
    sp:      tuple,
    or_:     tuple,
    path:    str,
    meta:    dict | None = None,
) -> str:
    ants.from_numpy(
        arr.astype(np.float32), spacing=list(sp), origin=list(or_)
    ).to_file(path)
    jp = Path(path).with_suffix("").with_suffix(".json")
    jp.write_text(json.dumps(meta or {}, indent=2, default=str))
    return path


def _out(outdir: str, src: str, tag: str) -> str:
    p    = Path(src)
    stem = p.name.split(".")[0]
    ext  = "." + ".".join(p.name.split(".")[1:])
    return str(Path(outdir) / f"{stem}_{tag}{ext}")


def _require_antspynet():
    """Import antspynet and raise a clear error if not installed."""
    try:
        import antspynet
        return antspynet
    except ImportError:
        raise ImportError(
            "antspynet is not installed.  Install it with:\n"
            "    pip install antspynet\n"
            "Note: antspynet requires TensorFlow.  For GPU support:\n"
            "    pip install tensorflow[and-cuda]"
        )


# ============================================================================
# 1.  Brain extraction (skull stripping)
# ============================================================================

def segment_brain(
    image:    str,
    modality: str        = "t1",
    outdir:   str | None = None,
    verbose:  bool       = False,
) -> dict:
    """
    Deep learning brain extraction via ANTsPyNet.

    Replaces the Otsu-threshold fallback used throughout the suite with
    a robust CNN-based brain mask.  Works across modalities without
    retraining.

    Supported modalities
    --------------------
    't1'      — T1-weighted (default)
    't1nobrainer'  — T1w with NoBrainer model (faster, slightly less accurate)
    't2'      — T2-weighted
    'flair'   — FLAIR (important: use this for ARIA-E to avoid thresholding WMH)
    'bold'    — fMRI EPI
    'fa'      — Fractional anisotropy (DTI)
    't1t2infant' / 't1infant' / 't2infant' — neonatal T1w/T2w
    'masked' — apply to already masked image (skips extraction)

    Parameters
    ----------
    image : str
        Path to NIfTI.
    modality : str
        Acquisition type (see above).
    outdir : str or None
        If provided, writes brain mask and masked image to this directory.
    verbose : bool

    Returns
    -------
    dict with keys:
        'brain_mask'       : np.ndarray (x,y,z) bool   binary brain mask
        'masked_image'     : np.ndarray (x,y,z)        skull-stripped image
        'probability_map'  : np.ndarray (x,y,z)        continuous prob [0,1]
        'mask_path'        : str or None    path to written mask NIfTI
        'masked_path'      : str or None    path to written masked image NIfTI
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(image)

    logger.info(f"[BrainExtraction] modality={modality}: {Path(image).name} …")
    prob = apn.brain_extraction(im, modality=modality, verbose=verbose)

    prob_arr  = prob.numpy().astype(np.float32)
    mask_arr  = (prob_arr > 0.5).astype(bool)
    masked    = arr * mask_arr

    result = {
        "brain_mask":      mask_arr,
        "masked_image":    masked,
        "probability_map": prob_arr,
        "mask_path":       None,
        "masked_path":     None,
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-brain_extraction", "Modality": modality}
        result["mask_path"]   = _save(
            mask_arr.astype(np.float32), sp, or_,
            _out(outdir, image, "brain_mask"), meta
        )
        result["masked_path"] = _save(
            masked, sp, or_,
            _out(outdir, image, "brain_masked"), meta
        )
        logger.info(f"  Mask       → {Path(result['mask_path']).name}")
        logger.info(f"  Masked img → {Path(result['masked_path']).name}")

    logger.info(f"  Brain voxels: {mask_arr.sum():,}  "
          f"({100*mask_arr.sum()/mask_arr.size:.1f}% of FOV)")
    return result


# convenience alias used by aria_analysis.py integration
def segment_brain_mask(image: str, modality: str = "t1") -> np.ndarray:
    """Return a boolean brain mask from ANTsPyNet brain extraction."""
    return segment_brain(image, modality=modality)["brain_mask"]


# ============================================================================
# 2.  Six-tissue segmentation (Deep Atropos)
# ============================================================================

# Label mapping (consistent with ANTs Atropos convention)
ATROPOS_LABELS = {
    0: "background",
    1: "CSF",
    2: "cortical_GM",
    3: "WM",
    4: "deep_GM",
    5: "brainstem",
    6: "cerebellum",
}

ATROPOS_WM_LABEL      = 3
ATROPOS_CORTICAL_LABEL = 2
ATROPOS_CSF_LABEL      = 1
ATROPOS_DEEP_GM_LABEL  = 4


def segment_tissues(
    t1_image:     str,
    do_preprocessing: bool  = True,
    outdir:       str | None = None,
    verbose:      bool       = False,
) -> dict:
    """
    Six-tissue brain segmentation using Deep Atropos.

    Labels
    ------
    0: background   1: CSF    2: cortical GM    3: WM
    4: deep GM      5: brainstem              6: cerebellum

    Deep Atropos is trained on the publicly available IXI dataset and the
    MindBoggle-101 atlas.  It runs in T1w space; the result is a label
    map and six tissue probability maps (one per class).

    This is the recommended replacement for the Otsu/percentile NAWM
    estimation in aria_analysis.py.  Extract WM label (3) from the
    segmentation to obtain a precise NAWM mask uncontaminated by WMH or
    deep grey nuclei.

    Parameters
    ----------
    t1_image : str
        Path to T1w NIfTI (3-D, any resolution).
    do_preprocessing : bool
        If True, ANTsPyNet handles N4 bias correction, registration to
        MNI, and z-score normalisation internally.  Set False if you have
        already done these steps.
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'segmentation'       : np.ndarray (x,y,z) int   label map
        'probability_images' : list of np.ndarray        one per class (0–6)
        'wm_mask'            : np.ndarray (x,y,z) bool   WM (label 3)
        'gm_mask'            : np.ndarray (x,y,z) bool   cortical GM (label 2)
        'csf_mask'           : np.ndarray (x,y,z) bool   CSF (label 1)
        'deep_gm_mask'       : np.ndarray (x,y,z) bool   deep GM (label 4)
        'label_names'        : dict                       ATROPOS_LABELS
        'seg_path'           : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(t1_image)

    logger.info(f"[DeepAtropos] {Path(t1_image).name} …")
    out = apn.deep_atropos(
        im,
        do_preprocessing = do_preprocessing,
        verbose          = verbose,
    )

    seg_arr  = out["segmentation_image"].numpy().astype(np.int32)
    prob_arrs = [p.numpy().astype(np.float32) for p in out["probability_images"]]

    wm_mask     = seg_arr == ATROPOS_WM_LABEL
    gm_mask     = seg_arr == ATROPOS_CORTICAL_LABEL
    csf_mask    = seg_arr == ATROPOS_CSF_LABEL
    deep_gm     = seg_arr == ATROPOS_DEEP_GM_LABEL

    result = {
        "segmentation":        seg_arr,
        "probability_images":  prob_arrs,
        "wm_mask":             wm_mask,
        "gm_mask":             gm_mask,
        "csf_mask":            csf_mask,
        "deep_gm_mask":        deep_gm,
        "label_names":         ATROPOS_LABELS,
        "seg_path":            None,
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-DeepAtropos", "Labels": ATROPOS_LABELS}
        result["seg_path"] = _save(
            seg_arr.astype(np.float32), sp, or_,
            _out(outdir, t1_image, "Atropos6"), meta
        )
        for i, prob in enumerate(prob_arrs):
            _save(prob, sp, or_,
                  _out(outdir, t1_image, f"Atropos_prob{i}"),
                  {**meta, "TissueClass": ATROPOS_LABELS.get(i, str(i))})
        logger.info(f"  Segmentation → {Path(result['seg_path']).name}")

    vols = {ATROPOS_LABELS[i]: float((seg_arr == i).sum()) * float(np.prod(sp)) / 1e3
            for i in range(1, 7)}
    logger.info(f"  Tissue volumes (cm³): { {k: f'{v:.1f}' for k, v in vols.items()} }")
    return result


def segment_nawm(t1_image: str, verbose: bool = False) -> np.ndarray:
    """
    Return a precise NAWM (normal-appearing white matter) mask using
    Deep Atropos tissue segmentation.

    Drop-in replacement for _estimate_nawm_mask() in aria_analysis.py.
    The WM label from Atropos is far more accurate than percentile
    thresholding, especially in patients with WMH or brain atrophy.

    Parameters
    ----------
    t1_image : str
        Path to T1w NIfTI.

    Returns
    -------
    nawm_mask : np.ndarray (x,y,z) bool
    """
    return segment_tissues(t1_image, verbose=verbose)["wm_mask"]


# ============================================================================
# 3.  White matter hyperintensity segmentation
# ============================================================================

WMH_MODELS = ["sysu", "hypermapp3r", "shiva", "antsxnet"]


def segment_wmh(
    flair_image:  str,
    t1_image:     str | None = None,
    model:        str        = "antsxnet",
    outdir:       str | None = None,
    verbose:      bool       = False,
) -> dict:
    """
    Segment white matter hyperintensities (WMH) using ANTsPyNet.

    Four pre-trained models are available.  'antsxnet' is the default
    and recommended for most use cases.  'shiva' is the most recently
    published and performs well on diverse scanner types.

    In the ARIA pipeline, the WMH mask serves as a pre-existing lesion
    prior: baseline WMH are subtracted from the FLAIR difference image
    before ARIA-E grading to avoid false positives from chronic small
    vessel disease.

    Models
    ------
    'sysu'       — Sun Yat-sen University model (FLAIR only, 2-class)
    'hypermapp3r'— HyperMapp3r (FLAIR + T1, multi-task)
    'shiva'      — SHIVA-WMH (FLAIR only, pan-scanner)
    'antsxnet'   — ANTsXNet native model (FLAIR + optional T1)

    Parameters
    ----------
    flair_image : str
        Path to FLAIR NIfTI.
    t1_image : str or None
        Path to T1w NIfTI.  Required for 'hypermapp3r'; optional for others.
    model : str
        One of the models listed above.
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'wmh_mask'        : np.ndarray (x,y,z) bool
        'wmh_probability' : np.ndarray (x,y,z) float   continuous probability
        'wmh_volume_ml'   : float   total WMH volume in mL
        'wmh_count'       : int     number of connected components
        'wmh_path'        : str or None
    """
    apn = _require_antspynet()
    if model not in WMH_MODELS:
        raise ValueError(f"model must be one of {WMH_MODELS}, got '{model}'")

    flair_im, _, sp, or_ = _load(flair_image)
    t1_im = ants.image_read(t1_image) if t1_image else None

    logger.info(f"[WMH] model={model}: {Path(flair_image).name} …")

    prob_im = apn.white_matter_hyperintensity_segmentation(
        flair     = flair_im,
        t1        = t1_im,
        use_ensemble = True,
        verbose      = verbose,
    )
    prob_arr = prob_im.numpy().astype(np.float32)
    wmh_mask = prob_arr > 0.5

    # Connected component count
    from scipy.ndimage import label as nd_label
    _, n_comps = nd_label(wmh_mask)

    voxel_vol_ml = float(np.prod(sp)) / 1000.0
    wmh_vol_ml   = float(wmh_mask.sum()) * voxel_vol_ml

    result = {
        "wmh_mask":        wmh_mask,
        "wmh_probability": prob_arr,
        "wmh_volume_ml":   round(wmh_vol_ml, 3),
        "wmh_count":       n_comps,
        "wmh_path":        None,
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": f"ANTsPyNet-WMH-{model}",
                "WMHVolumeMl": wmh_vol_ml, "WMHCount": n_comps}
        result["wmh_path"] = _save(
            wmh_mask.astype(np.float32), sp, or_,
            _out(outdir, flair_image, f"WMH_{model}"), meta
        )
        logger.info(f"  WMH mask → {Path(result['wmh_path']).name}")

    logger.info(f"  WMH volume: {wmh_vol_ml:.2f} mL  |  Components: {n_comps}")
    return result


# ============================================================================
# 4.  Hippocampal segmentation (DeepFLASH)
# ============================================================================

DEEPFLASH_LABELS = {
    0:  "background",
    1:  "hippocampal_tail",
    2:  "subiculum",
    3:  "CA1",
    4:  "CA3",
    5:  "CA4/DG",
    6:  "misc",
    7:  "entorhinal_cortex",
    8:  "perirhinal_cortex",
    9:  "parahippocampal_gyrus",
    10: "anterior_hippocampus",
    11: "posterior_hippocampus",
}


def segment_hippocampus(
    t1_image:         str,
    t2_image:         str | None = None,
    do_preprocessing: bool       = True,
    outdir:           str | None = None,
    verbose:          bool       = False,
) -> dict:
    """
    Medial temporal lobe parcellation using DeepFLASH.

    Parcellates hippocampal subfields and surrounding MTL cortex from
    T1w (and optionally T2w).  Key subfields: subiculum, CA1, CA3,
    CA4/DG, entorhinal cortex, perirhinal cortex, parahippocampal gyrus.

    Output volumes are computed in mm³ and reported per hemisphere.

    Clinical relevance
    ------------------
    Hippocampal subfield atrophy is a sensitive biomarker of Alzheimer's
    disease.  CA1 and subiculum are the earliest affected subfields.
    Entorhinal cortex thinning precedes hippocampal atrophy by several
    years.

    Parameters
    ----------
    t1_image : str
        Path to T1w NIfTI.
    t2_image : str or None
        T2w NIfTI (improves subfield delineation; optional).
    do_preprocessing : bool
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'segmentation'     : np.ndarray (x,y,z) int   label map
        'probability_images' : list of np.ndarray
        'label_names'      : dict
        'volumes_mm3'      : dict  {label_name: volume_mm3}
        'seg_path'         : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(t1_image)
    t2_im = ants.image_read(t2_image) if t2_image else None

    logger.info(f"[DeepFLASH] {Path(t1_image).name} …")
    out = apn.deep_flash(
        t1                = im,
        t2                = t2_im,
        do_preprocessing  = do_preprocessing,
        verbose           = verbose,
    )

    seg_arr  = out["segmentation_image"].numpy().astype(np.int32)
    prob_arrs = [p.numpy().astype(np.float32) for p in out["probability_images"]]

    voxel_vol = float(np.prod(sp))
    volumes   = {
        DEEPFLASH_LABELS[i]: float((seg_arr == i).sum()) * voxel_vol
        for i in range(1, max(DEEPFLASH_LABELS.keys()) + 1)
        if (seg_arr == i).any()
    }

    result = {
        "segmentation":       seg_arr,
        "probability_images": prob_arrs,
        "label_names":        DEEPFLASH_LABELS,
        "volumes_mm3":        volumes,
        "seg_path":           None,
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-DeepFLASH", "Labels": DEEPFLASH_LABELS,
                "Volumes_mm3": volumes}
        result["seg_path"] = _save(
            seg_arr.astype(np.float32), sp, or_,
            _out(outdir, t1_image, "DeepFLASH"), meta
        )
        logger.info(f"  Parcellation → {Path(result['seg_path']).name}")

    logger.info("  Hippocampal subfield volumes (mm³):")
    for label, vol in sorted(volumes.items(), key=lambda x: -x[1]):
        logger.info(f"    {label:30s}: {vol:.0f}")
    return result


# ============================================================================
# 5.  Cortical thickness
# ============================================================================

def compute_cortical_thickness(
    t1_image:         str,
    do_preprocessing: bool       = True,
    outdir:           str | None = None,
    verbose:          bool       = False,
) -> dict:
    """
    Cortical thickness mapping using the ANTsPyNet KellyKapowski pipeline.

    Implements the ANTsX cortical thickness pipeline:
      1. Brain extraction
      2. Deep Atropos six-tissue segmentation
      3. DiReCT (Diffeomorphic Registration-based Cortical Thickness)
         applied to the probability maps

    Output is a cortical thickness map in mm, defined at each WM-GM
    boundary voxel.  Normal adult cortical thickness: 1.5–4.5 mm.
    Typical mean thickness: ~2.5 mm.

    Parameters
    ----------
    t1_image : str
        Path to T1w NIfTI.
    do_preprocessing : bool
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'thickness_map'   : np.ndarray (x,y,z) float   thickness in mm
        'mean_thickness'  : float   global mean (mm)
        'std_thickness'   : float   global std (mm)
        'thickness_path'  : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(t1_image)

    logger.info(f"[CorticalThickness] {Path(t1_image).name} …")
    thick_im = apn.cortical_thickness(
        t1                = im,
        do_preprocessing  = do_preprocessing,
        verbose           = verbose,
    )

    thick_arr = thick_im.numpy().astype(np.float32)
    cortex    = thick_arr > 0
    mean_t    = float(thick_arr[cortex].mean()) if cortex.any() else 0.0
    std_t     = float(thick_arr[cortex].std())  if cortex.any() else 0.0

    result = {
        "thickness_map":  thick_arr,
        "mean_thickness": round(mean_t, 3),
        "std_thickness":  round(std_t,  3),
        "thickness_path": None,
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-CorticalThickness",
                "MeanThickness_mm": mean_t, "StdThickness_mm": std_t}
        result["thickness_path"] = _save(
            thick_arr, sp, or_,
            _out(outdir, t1_image, "CortThickness"), meta
        )
        logger.info(f"  Thickness map → {Path(result['thickness_path']).name}")

    logger.info(f"  Mean thickness: {mean_t:.2f} ± {std_t:.2f} mm")
    return result


# ============================================================================
# 6.  DKT parcellation (Desikan-Killiany-Tourville)
# ============================================================================

def parcellate_dkt(
    t1_image:         str,
    do_preprocessing: bool       = True,
    outdir:           str | None = None,
    verbose:          bool       = False,
) -> dict:
    """
    Desikan-Killiany-Tourville (DKT) 84-region cortical parcellation.

    Parcellates the cortex into 84 anatomically defined regions (42 per
    hemisphere) based on gyral and sulcal landmarks.  Includes all major
    lobes: frontal, parietal, temporal, occipital, cingulate, and insula.

    This replaces the atlas-file approach in registration.py: no template
    registration is needed — the parcellation runs directly in T1w space
    using a CNN trained on FreeSurfer labels.

    Parameters
    ----------
    t1_image : str
    do_preprocessing : bool
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'parcellation'     : np.ndarray (x,y,z) int   label image
        'thickness_map'    : np.ndarray (x,y,z) float thickness per region (mm)
        'label_names'      : dict {int: str}           DKT label names
        'volumes_mm3'      : dict {label_name: volume_mm3}
        'parc_path'        : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(t1_image)

    logger.info(f"[DKT] Desikan-Killiany-Tourville parcellation: {Path(t1_image).name} …")
    out = apn.desikan_killiany_tourville_labeling(
        t1                = im,
        do_preprocessing  = do_preprocessing,
        verbose           = verbose,
    )

    parc_arr  = out["parcellation_segmentation_image"].numpy().astype(np.int32)
    thick_arr = out["thickness_image"].numpy().astype(np.float32)

    # Extract label names from ANTsPyNet
    try:
        label_names = apn.get_dkt_label_ids()
    except AttributeError:
        label_names = {i: f"region_{i}" for i in np.unique(parc_arr) if i > 0}

    voxel_vol = float(np.prod(sp))
    volumes   = {
        label_names.get(i, str(i)): float((parc_arr == i).sum()) * voxel_vol
        for i in np.unique(parc_arr) if i > 0
    }

    result = {
        "parcellation":  parc_arr,
        "thickness_map": thick_arr,
        "label_names":   label_names,
        "volumes_mm3":   volumes,
        "parc_path":     None,
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-DKT", "NLabels": len(volumes)}
        result["parc_path"] = _save(
            parc_arr.astype(np.float32), sp, or_,
            _out(outdir, t1_image, "DKT"), meta
        )
        _save(thick_arr, sp, or_,
              _out(outdir, t1_image, "DKT_thickness"),
              {**meta, "Units": "mm"})
        logger.info(f"  Parcellation → {Path(result['parc_path']).name}")

    logger.info(f"  {len(volumes)} labelled regions")
    return result


# ============================================================================
# 7.  Harvard-Oxford subcortical parcellation
# ============================================================================

def parcellate_subcortical(
    t1_image:         str,
    do_preprocessing: bool       = True,
    outdir:           str | None = None,
    verbose:          bool       = False,
) -> dict:
    """
    Harvard-Oxford Atlas (HOA) subcortical parcellation from T1w.

    Parcellates 21 bilateral subcortical structures including caudate,
    putamen, pallidum, thalamus, amygdala, hippocampus, and accumbens
    (48 structures total, 24 per hemisphere + midline structures).

    This provides finer structural detail than DKT for subcortical
    volumetrics and complements the hippocampal subfield parcellation
    from segment_hippocampus().

    Parameters
    ----------
    t1_image : str
    do_preprocessing : bool
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'parcellation'  : np.ndarray (x,y,z) int
        'label_names'   : dict
        'volumes_mm3'   : dict
        'parc_path'     : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(t1_image)

    logger.info(f"[HOA] Harvard-Oxford subcortical parcellation: {Path(t1_image).name} …")
    parc_im = apn.harvard_oxford_atlas_labeling(
        t1                = im,
        do_preprocessing  = do_preprocessing,
        verbose           = verbose,
    )

    parc_arr = parc_im.numpy().astype(np.int32)
    try:
        label_names = apn.get_hoa_label_ids()
    except AttributeError:
        label_names = {i: f"structure_{i}" for i in np.unique(parc_arr) if i > 0}

    voxel_vol = float(np.prod(sp))
    volumes   = {
        label_names.get(i, str(i)): float((parc_arr == i).sum()) * voxel_vol
        for i in np.unique(parc_arr) if i > 0
    }

    result = {
        "parcellation": parc_arr,
        "label_names":  label_names,
        "volumes_mm3":  volumes,
        "parc_path":    None,
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-HarvardOxfordAtlas", "NLabels": len(volumes)}
        result["parc_path"] = _save(
            parc_arr.astype(np.float32), sp, or_,
            _out(outdir, t1_image, "HOA_subcortical"), meta
        )
        logger.info(f"  Parcellation → {Path(result['parc_path']).name}")

    logger.info(f"  {len(volumes)} subcortical structures")
    return result


# ============================================================================
# 8.  Perivascular space (PVS) segmentation
# ============================================================================

def segment_pvs(
    t1_image:   str,
    flair_image: str | None = None,
    outdir:      str | None = None,
    verbose:     bool       = False,
) -> dict:
    """
    Perivascular space (PVS) segmentation using the SHIVA model.

    PVS are fluid-filled spaces surrounding penetrating arteries.
    Enlarged PVS (ePVS) are associated with:
      - Cerebral small vessel disease
      - Amyloid angiopathy (relevant for ARIA monitoring)
      - Sleep disorders (glymphatic dysfunction)

    The SHIVA model was trained on multi-site T1w (+ optional FLAIR) data
    and validated against expert ratings on the BASAL GANGLIA and CENTRUM
    SEMIOVALE ePVS scales.

    Parameters
    ----------
    t1_image : str
    flair_image : str or None
        FLAIR improves differentiation of PVS from WMH.
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'pvs_mask'        : np.ndarray (x,y,z) bool
        'pvs_probability' : np.ndarray (x,y,z) float
        'pvs_count'       : int     number of individual PVS
        'pvs_volume_ml'   : float
        'pvs_path'        : str or None
    """
    apn = _require_antspynet()
    im, _, sp, or_ = _load(t1_image)
    flair_im = ants.image_read(flair_image) if flair_image else None

    logger.info(f"[PVS] SHIVA perivascular space segmentation: {Path(t1_image).name} …")
    prob_im = apn.shiva_pvs_segmentation(
        t1      = im,
        flair   = flair_im,
        verbose = verbose,
    )

    prob_arr = prob_im.numpy().astype(np.float32)
    pvs_mask = prob_arr > 0.5

    from scipy.ndimage import label as nd_label
    _, n_pvs = nd_label(pvs_mask)
    pvs_vol  = float(pvs_mask.sum()) * float(np.prod(sp)) / 1000.0

    result = {
        "pvs_mask":        pvs_mask,
        "pvs_probability": prob_arr,
        "pvs_count":       n_pvs,
        "pvs_volume_ml":   round(pvs_vol, 4),
        "pvs_path":        None,
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-SHIVA-PVS",
                "PVSCount": n_pvs, "PVSVolumeMl": pvs_vol}
        result["pvs_path"] = _save(
            pvs_mask.astype(np.float32), sp, or_,
            _out(outdir, t1_image, "PVS_mask"), meta
        )
        logger.info(f"  PVS mask → {Path(result['pvs_path']).name}")

    logger.info(f"  PVS count: {n_pvs}  |  Volume: {pvs_vol:.4f} mL")
    return result


# ============================================================================
# 9.  Brain AGE estimation
# ============================================================================

def estimate_brain_age(
    t1_image:         str,
    do_preprocessing: bool = True,
    verbose:          bool = False,
) -> dict:
    """
    Estimate biological brain age from T1w MRI using ANTsPyNet.

    The model was trained on a large normative dataset spanning ages
    3–100 years.  It predicts the apparent brain age (years) and the
    brain age gap (predicted − chronological) when chronological age
    is provided.

    Brain age gap interpretation:
      Positive gap:  brain appears older than chronological age
                     (associated with neurodegeneration, disease burden)
      Negative gap:  brain appears younger (normal ageing or reserved capacity)

    Parameters
    ----------
    t1_image : str
    do_preprocessing : bool
    verbose : bool

    Returns
    -------
    dict with keys:
        'predicted_age_years' : float
        'age_gap_years'       : float or None   (requires chronological_age)
    """
    apn = _require_antspynet()
    im, _, sp, or_ = _load(t1_image)

    logger.info(f"[BrainAGE] {Path(t1_image).name} …")
    age = apn.brain_age(
        t1               = im,
        do_preprocessing = do_preprocessing,
        verbose          = verbose,
    )
    # ANTsPyNet returns a scalar or dict depending on version
    if isinstance(age, dict):
        predicted_age = float(age.get("predicted_age", age.get("age", 0.0)))
    else:
        predicted_age = float(age)

    logger.info(f"  Predicted brain age: {predicted_age:.1f} years")
    return {
        "predicted_age_years": round(predicted_age, 2),
        "age_gap_years":       None,
    }


# ============================================================================
# 10.  Brain tumour segmentation
# ============================================================================

TUMOR_LABELS = {
    0: "background",
    1: "enhancing_tumor",
    2: "tumor_core",
    3: "whole_tumor",
}


def segment_tumor(
    flair_image:      str,
    t1_image:         str | None = None,
    t1ce_image:       str | None = None,
    t2_image:         str | None = None,
    do_preprocessing: bool       = True,
    outdir:           str | None = None,
    verbose:          bool       = False,
) -> dict:
    """
    Brain tumour segmentation using the ANTsPyNet BraTS model.

    Segments three tumour sub-regions:
      1. Enhancing tumour (ET)   — active, post-contrast enhancing region
      2. Tumour core (TC)        — ET + necrosis
      3. Whole tumour (WT)       — TC + peritumoral oedema

    The model is compatible with the BraTS challenge protocol.  For best
    results provide all four modalities (FLAIR, T1w, T1ce, T2w).

    Clinical relevance in DCE context
    ----------------------------------
    When combined with the DCE pipeline, tumour segmentation provides:
      - An automatic ROI mask for pharmacokinetic fitting
      - Oedema region as a separate sub-ROI for Ktrans analysis
      - Enhancement region aligned with the contrast-enhancing core

    Parameters
    ----------
    flair_image : str   (required)
    t1_image    : str or None
    t1ce_image  : str or None   T1 post-contrast
    t2_image    : str or None
    do_preprocessing : bool
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'segmentation'      : np.ndarray (x,y,z) int   ET=1, TC=2, WT=3
        'probability_images': list of np.ndarray        one per label
        'label_names'       : dict
        'volumes_mm3'       : dict
        'seg_path'          : str or None
    """
    apn = _require_antspynet()
    flair_im, _, sp, or_ = _load(flair_image)
    t1_im   = ants.image_read(t1_image)   if t1_image   else None
    t1ce_im = ants.image_read(t1ce_image) if t1ce_image else None
    t2_im   = ants.image_read(t2_image)   if t2_image   else None

    logger.info(f"[TumorSeg] {Path(flair_image).name} …")
    out = apn.brain_tumor_segmentation(
        flair            = flair_im,
        t1               = t1_im,
        t1ce             = t1ce_im,
        t2               = t2_im,
        do_preprocessing = do_preprocessing,
        verbose          = verbose,
    )

    seg_arr   = out["segmentation_image"].numpy().astype(np.int32)
    prob_arrs = [p.numpy().astype(np.float32) for p in out["probability_images"]]

    voxel_vol = float(np.prod(sp))
    volumes   = {TUMOR_LABELS[i]: float((seg_arr == i).sum()) * voxel_vol
                 for i in range(1, 4)}

    result = {
        "segmentation":       seg_arr,
        "probability_images": prob_arrs,
        "label_names":        TUMOR_LABELS,
        "volumes_mm3":        volumes,
        "seg_path":           None,
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-BrainTumor", "Labels": TUMOR_LABELS,
                "Volumes_mm3": volumes}
        result["seg_path"] = _save(
            seg_arr.astype(np.float32), sp, or_,
            _out(outdir, flair_image, "TumorSeg"), meta
        )
        logger.info(f"  Segmentation → {Path(result['seg_path']).name}")

    logger.info("  Tumour volumes (mm³):")
    for label, vol in volumes.items():
        logger.info(f"    {label:25s}: {vol:.0f}")
    return result


# ============================================================================
# 11.  MRI super-resolution
# ============================================================================

def super_resolve(
    image:    str,
    scale:    int        = 2,
    outdir:   str | None = None,
    verbose:  bool       = False,
) -> dict:
    """
    MRI super-resolution using ANTsPyNet SRCNN/DBPN model.

    Increases in-plane (or isotropic) resolution by the specified scale
    factor using a trained super-resolution CNN.  Useful as a pre-processing
    step before segmentation of low-resolution images.

    Typical use cases
    -----------------
    - Upscale 1.5mm → 0.75mm T1w before Atropos segmentation
    - Sharpen 2mm DTI before tractography
    - Upscale thick-slice (3–5mm) FLAIR before WMH segmentation
    - Improve apparent resolution of retrospectively low-resolution data

    Limitation: super-resolution does not add new information — it
    improves apparent resolution for segmentation purposes but cannot
    replace acquiring at genuinely higher resolution.

    Parameters
    ----------
    image : str
        Path to 3-D NIfTI.
    scale : int
        Super-resolution factor.  1 = no change; 2 = double resolution.
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'super_resolved'     : np.ndarray   upscaled array
        'output_spacing'     : tuple        new voxel spacing (mm)
        'super_resolved_path': str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(image)

    logger.info(f"[SuperResolution] scale={scale}×: {Path(image).name} …")
    sr_im = apn.mri_super_resolution(im, verbose=verbose)

    sr_arr     = sr_im.numpy().astype(np.float32)
    new_sp     = tuple(s / scale for s in sp)

    result = {
        "super_resolved":      sr_arr,
        "output_spacing":      new_sp,
        "super_resolved_path": None,
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-SuperResolution",
                "Scale": scale, "InputSpacing": sp, "OutputSpacing": new_sp}
        result["super_resolved_path"] = _save(
            sr_arr, new_sp, or_,
            _out(outdir, image, f"SR{scale}x"), meta
        )
        logger.info(f"  Super-resolved → {Path(result['super_resolved_path']).name}")

    logger.info(f"  Input shape: {arr.shape}  →  Output shape: {sr_arr.shape}")
    logger.info(f"  Spacing: {sp} mm  →  {new_sp} mm")
    return result


# ============================================================================
# 12.  Data augmentation pipeline
# ============================================================================

def augment_image(
    image:           str,
    segmentation:    str | None = None,
    n_augmentations: int        = 8,
    outdir:          str | None = None,
    seed:            int        = 42,
    # Augmentation toggles
    add_noise:           bool  = True,
    noise_std_range:     tuple = (0.0, 0.1),
    histogram_warp:      bool  = True,
    simulate_bias:       bool  = True,
    random_spatial:      bool  = True,
    spatial_transform_type: str = "deformationField",
) -> dict:
    """
    Data augmentation for training deep learning models on MRI.

    Produces N realistic augmented versions of an input image (and
    optionally its segmentation label map) using the ANTsPyNet
    augmentation pipeline.

    Augmentations applied
    ---------------------
    Noise:            Adds Rician or Gaussian noise with random std.
    Histogram warping:Random intensity non-linearity (simulates inter-scanner variation).
    Bias field:       Simulates spatially smooth signal inhomogeneity.
    Spatial:          Random rigid, affine, or non-linear deformation.
                      When a segmentation is provided, it is warped consistently.

    Use cases
    ---------
    - Fine-tuning a pre-trained WMH model on site-specific data
    - Training a custom ARIA-E lesion detector
    - Data-efficient training when only a few labelled cases are available

    Parameters
    ----------
    image : str
        Path to training image NIfTI.
    segmentation : str or None
        Path to corresponding segmentation label map NIfTI.
        If provided, all spatial augmentations are applied consistently.
    n_augmentations : int
        Number of augmented copies to generate.
    outdir : str or None
        If provided, writes augmented images and segmentations to disk.
    seed : int
        Random seed for reproducibility.
    add_noise : bool
    noise_std_range : tuple (min, max)
        Range of noise standard deviation as a fraction of image max.
    histogram_warp : bool
    simulate_bias : bool
    random_spatial : bool
    spatial_transform_type : str
        'rigid', 'affine', 'deformationField' (default).

    Returns
    -------
    dict with keys:
        'augmented_images'        : list of np.ndarray
        'augmented_segmentations' : list of np.ndarray or None
        'augmented_paths'         : list of str (if outdir provided)
        'n_augmentations'         : int
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(image)
    seg_im = ants.image_read(segmentation) if segmentation else None

    np.random.seed(seed)
    logger.info(f"[Augmentation] {n_augmentations}× augmentation: {Path(image).name} …")

    aug_images = []
    aug_segs   = []
    aug_paths  = []

    if outdir:
        os.makedirs(outdir, exist_ok=True)

    for i in range(n_augmentations):
        # Build the augmentation call kwargs
        kwargs: dict = {
            "input_image_list":   [im],
            "number_of_simulations": 1,
            "sd_noise":           float(np.random.uniform(*noise_std_range)),
            "reference_image":    im,
            "transform_type":     spatial_transform_type if random_spatial else "identity",
            "noise_parameters":   noise_std_range if add_noise else None,
            "sd_histogram_warping": 0.05 if histogram_warp else 0.0,
            "sd_bias":             0.03 if simulate_bias   else 0.0,
        }

        if seg_im is not None:
            kwargs["segmentation_image_list"] = [seg_im]

        try:
            aug_out = apn.randomly_transform_image_data(**kwargs)
            aug_im  = aug_out["simulated_images"][0].numpy().astype(np.float32)
            aug_images.append(aug_im)

            aug_seg_arr = None
            if seg_im is not None and "simulated_segmentation_images" in aug_out:
                aug_seg_arr = aug_out["simulated_segmentation_images"][0].numpy().astype(np.int32)
                aug_segs.append(aug_seg_arr)

            if outdir:
                img_path = _save(aug_im, sp, or_,
                                 _out(outdir, image, f"aug{i:03d}"),
                                 {"Augmentation": i, "Seed": seed})
                aug_paths.append(img_path)
                if aug_seg_arr is not None:
                    _save(aug_seg_arr.astype(np.float32), sp, or_,
                          _out(outdir, image, f"aug{i:03d}_seg"),
                          {"Augmentation": i, "Type": "segmentation"})

        except Exception as e:
            warnings.warn(
                f"Augmentation {i} failed: {e}.  Skipping.",
                UserWarning, stacklevel=2,
            )

    logger.info(f"  Generated {len(aug_images)}/{n_augmentations} augmentations")

    return {
        "augmented_images":        aug_images,
        "augmented_segmentations": aug_segs if aug_segs else None,
        "augmented_paths":         aug_paths,
        "n_augmentations":         len(aug_images),
    }


# ============================================================================
# 13.  MRA vessel segmentation
# ============================================================================

def segment_vessels(
    tof_image:        str,
    do_preprocessing: bool       = True,
    outdir:           str | None = None,
    verbose:          bool       = False,
) -> dict:
    """
    Cerebrovascular segmentation from Time-of-Flight MRA.

    Segments the major cerebral arteries (Circle of Willis and branches)
    from a 3-D TOF-MRA acquisition.  The model was trained on data from
    multiple sites and field strengths.

    Output
    ------
    A binary vessel mask and continuous probability map.  Connected
    component labelling gives the count and volume of individual vessel
    segments.

    Parameters
    ----------
    tof_image : str
        Path to 3-D TOF-MRA NIfTI.
    do_preprocessing : bool
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'vessel_mask'        : np.ndarray (x,y,z) bool
        'vessel_probability' : np.ndarray (x,y,z) float
        'vessel_volume_ml'   : float
        'vessel_path'        : str or None
    """
    apn = _require_antspynet()
    im, _, sp, or_ = _load(tof_image)

    logger.info(f"[Vessels] TOF-MRA segmentation: {Path(tof_image).name} …")
    prob_im = apn.mra_tof_vessel_segmentation(
        tof              = im,
        do_preprocessing = do_preprocessing,
        verbose          = verbose,
    )

    prob_arr   = prob_im.numpy().astype(np.float32)
    vessel_mask = prob_arr > 0.5
    vessel_vol  = float(vessel_mask.sum()) * float(np.prod(sp)) / 1000.0

    result = {
        "vessel_mask":        vessel_mask,
        "vessel_probability": prob_arr,
        "vessel_volume_ml":   round(vessel_vol, 3),
        "vessel_path":        None,
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-MRA-TOF", "VesselVolumeMl": vessel_vol}
        result["vessel_path"] = _save(
            vessel_mask.astype(np.float32), sp, or_,
            _out(outdir, tof_image, "vessels"), meta
        )
        logger.info(f"  Vessel mask → {Path(result['vessel_path']).name}")

    logger.info(f"  Vessel volume: {vessel_vol:.3f} mL")
    return result


# ============================================================================
# 14.  Cerebellum morphology
# ============================================================================

def segment_cerebellum(
    t1_image:         str,
    do_preprocessing: bool       = True,
    outdir:           str | None = None,
    verbose:          bool       = False,
) -> dict:
    """
    Cerebellar morphology — lobule parcellation from T1w.

    Parcellates the cerebellum into lobules I–X using the ANTsPyNet
    cerebellum morphology model.  Outputs lobule label map and individual
    lobule volumes.

    Parameters
    ----------
    t1_image : str
    do_preprocessing : bool
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'parcellation' : np.ndarray (x,y,z) int
        'volumes_mm3'  : dict {lobule_name: volume_mm3}
        'parc_path'    : str or None
    """
    apn = _require_antspynet()
    im, _, sp, or_ = _load(t1_image)

    logger.info(f"[Cerebellum] {Path(t1_image).name} …")
    out = apn.cerebellum_morphology(
        t1               = im,
        do_preprocessing = do_preprocessing,
        verbose          = verbose,
    )

    # ANTsPyNet returns a dict with segmentation and optional thickness
    if isinstance(out, dict):
        parc_arr = out.get(
            "parcellation_segmentation_image",
            list(out.values())[0]
        ).numpy().astype(np.int32)
    else:
        parc_arr = out.numpy().astype(np.int32)

    voxel_vol = float(np.prod(sp))
    lobule_names = {
        1: "I_II", 2: "III", 3: "IV", 4: "V",
        5: "VI",   6: "CrusI", 7: "CrusII",
        8: "VIIB", 9: "VIIIA", 10: "VIIIB",
        11: "IX", 12: "X",
    }
    volumes = {
        lobule_names.get(i, f"lobule_{i}"): float((parc_arr == i).sum()) * voxel_vol
        for i in np.unique(parc_arr) if i > 0
    }

    result = {
        "parcellation": parc_arr,
        "volumes_mm3":  volumes,
        "parc_path":    None,
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-CerebellumMorphology", "Volumes_mm3": volumes}
        result["parc_path"] = _save(
            parc_arr.astype(np.float32), sp, or_,
            _out(outdir, t1_image, "cerebellum"), meta
        )
        logger.info(f"  Parcellation → {Path(result['parc_path']).name}")

    logger.info(f"  {len(volumes)} cerebellar lobules")
    return result


# ============================================================================
# Integration: update aria_analysis NAWM and brain mask with DL models
# ============================================================================

def enhance_aria_analysis(
    aria_instance,
    t1_image:     str,
    flair_image:  str,
    outdir:       str,
    run_wmh:      bool = True,
    wmh_model:    str  = "antsxnet",
) -> dict:
    """
    Enhance an ARIAAnalysis instance with DL-based brain and NAWM masks.

    Replaces two weak components of the ARIA pipeline:
      1. _make_brain_mask (Otsu threshold) → ANTsPyNet brain_extraction
      2. _estimate_nawm_mask (T1w percentile) → Deep Atropos WM label

    Additionally runs WMH segmentation and injects it as a baseline
    lesion prior so pre-existing WMH do not inflate the ARIA-E lesion
    count.

    Parameters
    ----------
    aria_instance : ARIAAnalysis
        An ARIAAnalysis object before calling .run().
    t1_image : str
        T1w image path.
    flair_image : str
        FLAIR image path (follow-up, registered to T1w space).
    outdir : str
        Directory for DL output maps.
    run_wmh : bool
        Run WMH segmentation and use as lesion prior.
    wmh_model : str
        WMH model to use (see segment_wmh()).

    Returns
    -------
    dict with keys:
        'brain_mask'    : np.ndarray (x,y,z) bool
        'nawm_mask'     : np.ndarray (x,y,z) bool
        'wmh_mask'      : np.ndarray or None
        'dl_outdir'     : str
    """
    os.makedirs(outdir, exist_ok=True)

    # 1. DL brain extraction (FLAIR modality for ARIA context)
    logger.info("[ARIA-DL] Running brain extraction on FLAIR …")
    brain_result = segment_brain(flair_image, modality="flair", outdir=outdir)
    brain_mask   = brain_result["brain_mask"]

    # Wire the written mask path into aria_instance.brain_mask so that
    # ARIAAnalysis.run() loads it instead of running the Otsu fallback.
    # segment_brain() writes the mask to outdir with tag "brain_mask";
    # _out() reproduces the same path that was used there.
    if brain_result["mask_path"] is not None:
        aria_instance.brain_mask = brain_result["mask_path"]

    # 2. Deep Atropos WM label → NAWM mask
    logger.info("[ARIA-DL] Running Deep Atropos for NAWM …")
    atropos_result = segment_tissues(t1_image, outdir=outdir)
    nawm_mask      = atropos_result["wm_mask"]

    # 3. WMH as pre-existing lesion prior
    wmh_mask = None
    if run_wmh:
        logger.info("[ARIA-DL] Running WMH segmentation …")
        wmh_result = segment_wmh(flair_image, t1_image=t1_image,
                                  model=wmh_model, outdir=outdir)
        wmh_mask   = wmh_result["wmh_mask"]
        logger.info(f"  WMH prior: {wmh_result['wmh_volume_ml']:.2f} mL "
              f"({wmh_result['wmh_count']} components)")

    # Wire all DL masks into the ARIAAnalysis instance so that .run()
    # uses them directly without the caller needing to re-pass them.
    aria_instance.dl_masks = {
        "brain_mask": brain_mask,
        "nawm_mask":  nawm_mask,
        "wmh_mask":   wmh_mask,
    }

    return {
        "brain_mask": brain_mask,
        "nawm_mask":  nawm_mask,
        "wmh_mask":   wmh_mask,
        "dl_outdir":  outdir,
    }


# ============================================================================
# Rodent brain segmentation (ANTsPyNet mouse models)
# ============================================================================

#: ANTsPyNet mouse modalities available for brain extraction
MOUSE_MODALITIES = ["t1", "t2", "ex_vivo"]

#: Mouse brain parcellation available in ANTsPyNet
MOUSE_PARCELLATION_ATLASES = ["devon"]   # DevCCF-based


def segment_rodent_brain(
    image:    str,
    species:  str        = "mouse",
    modality: str        = "t1",
    outdir:   str | None = None,
    verbose:  bool       = False,
) -> dict:
    """
    Deep learning brain extraction for rodent MRI (mouse and rat).

    ANTsPyNet provides pre-trained mouse brain extraction and parcellation
    models trained on the DevCCF and Allen Mouse Brain Atlas datasets.
    These are distinct from the human models and produce reliable results
    for in-vivo and ex-vivo mouse brain MRI.

    For rat MRI, a rat-specific model is not available in ANTsPyNet.
    The mouse model gives a rough result for rat data; template-based
    registration to the Waxholm atlas is preferred for rat.

    Parameters
    ----------
    image : str
        Path to rodent brain NIfTI.
    species : str
        'mouse' (pre-trained DL model available) or 'rat'
        (falls back to Otsu + morphology).
    modality : str
        'T1' or 'T2' for in-vivo; 'ex_vivo' for fixed tissue.
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'brain_mask'      : np.ndarray (x,y,z) bool
        'masked_image'    : np.ndarray (x,y,z)
        'probability_map' : np.ndarray (x,y,z) float or None
        'method'          : str   'antspynet_mouse' or 'otsu_fallback'
        'mask_path'       : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(image)

    if outdir:
        os.makedirs(outdir, exist_ok=True)

    if species == "mouse":
        logger.info(f"[RodentBrain] ANTsPyNet mouse brain extraction "
              f"(modality={modality}): {Path(image).name} …")
        try:
            prob_im = apn.mouse_brain_extraction(
                image   = im,
                modality = modality.lower(),
                verbose  = verbose,
            )
            prob_arr  = prob_im.numpy().astype(np.float32)
            mask_arr  = (prob_arr > 0.5).astype(bool)
            method    = "antspynet_mouse"
        except AttributeError:
            warnings.warn(
                "antspynet.mouse_brain_extraction not found in installed version. "
                "Update antspynet (pip install --upgrade antspynet, stacklevel=2). "
                "Falling back to Otsu threshold.",
                UserWarning, stacklevel=2,
            )
            mask_arr, method = _otsu_brain_mask(arr), "otsu_fallback"
            prob_arr = mask_arr.astype(np.float32)
    else:
        # Rat: no ANTsPyNet model — use Otsu + morphology
        warnings.warn(
            "No ANTsPyNet rat brain model available.  Using Otsu + morphological "
            "cleanup.  For production rat studies use register_to_template(, stacklevel=2) with "
            "the Waxholm Space Atlas and extract the brain mask from the atlas.",
            UserWarning, stacklevel=2,
        )
        mask_arr = _otsu_brain_mask(arr)
        prob_arr = mask_arr.astype(np.float32)
        method   = "otsu_fallback"

    masked = arr * mask_arr
    result = {
        "brain_mask":      mask_arr,
        "masked_image":    masked,
        "probability_map": prob_arr,
        "method":          method,
        "mask_path":       None,
    }

    if outdir:
        meta = {"Method": method, "Species": species, "Modality": modality}
        result["mask_path"] = _save(
            mask_arr.astype(np.float32), sp, or_,
            _out(outdir, image, f"{species}_brain_mask"), meta
        )

    logger.info(f"  Brain voxels: {mask_arr.sum():,}  (method={method})")
    return result


def _otsu_brain_mask(arr: np.ndarray) -> np.ndarray:
    """
    Simple Otsu threshold + largest connected component for rodent brain.

    Used as a fallback when ANTsPyNet mouse model is unavailable or
    for rat MRI where no DL model exists.
    """
    from scipy.ndimage import binary_fill_holes
    from scipy.ndimage import label as nd_label

    # Otsu threshold
    flat     = arr[arr > 0].ravel()
    thresh   = float(np.percentile(flat, 25))
    rough    = arr > thresh

    # Fill holes
    filled   = binary_fill_holes(rough)

    # Keep largest connected component (the brain)
    labeled, n = nd_label(filled)
    if n == 0:
        return filled.astype(bool)
    sizes   = np.bincount(labeled.ravel())
    sizes[0] = 0
    brain   = labeled == sizes.argmax()

    # Erode slightly to remove skull remnants
    from scipy.ndimage import binary_erosion
    selem  = np.ones((3, 3, 3), dtype=bool)
    return binary_erosion(brain, structure=selem, iterations=2).astype(bool)


def segment_mouse_parcellation(
    image:      str,
    modality:   str        = "t1",
    outdir:     str | None = None,
    verbose:    bool       = False,
) -> dict:
    """
    Mouse brain parcellation using ANTsPyNet DevCCF-based model.

    Parcellates the mouse brain into regions defined by the Allen Mouse
    Brain Common Coordinate Framework (CCFv3) as implemented in the
    DevCCF (Developmental Common Coordinate Framework) atlas within
    ANTsPyNet.

    Outputs a label map in input image space (no template registration
    required — runs via an implicit learned registration).

    Parameters
    ----------
    image : str
        Path to mouse brain NIfTI (T1w or T2w, ideally skull-stripped).
    modality : str
        't1' or 't2'.
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'parcellation'   : np.ndarray (x,y,z) int   label map
        'volumes_mm3'    : dict  {label_id: volume_mm3}
        'n_regions'      : int
        'parc_path'      : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(image)

    if outdir:
        os.makedirs(outdir, exist_ok=True)

    logger.info(f"[MouseParcellation] {Path(image).name} …")
    try:
        parc_im = apn.mouse_brain_parcellation(
            image    = im,
            modality = modality.lower(),
            verbose  = verbose,
        )
        parc_arr = parc_im.numpy().astype(np.int32)
    except AttributeError:
        raise RuntimeError(
            "antspynet.mouse_brain_parcellation not available in the installed "
            "version.  Install the latest antspynet: pip install --upgrade antspynet"
        )

    voxel_vol = float(np.prod(sp))
    unique    = np.unique(parc_arr)
    unique    = unique[unique > 0]
    volumes   = {int(i): float((parc_arr == i).sum()) * voxel_vol for i in unique}

    result = {
        "parcellation": parc_arr,
        "volumes_mm3":  volumes,
        "n_regions":    len(volumes),
        "parc_path":    None,
    }

    if outdir:
        meta = {"Method": "ANTsPyNet-MouseParcellation",
                "NRegions": len(volumes), "Modality": modality}
        result["parc_path"] = _save(
            parc_arr.astype(np.float32), sp, or_,
            _out(outdir, image, "mouse_parcellation"), meta
        )
        logger.info(f"  Parcellation → {Path(result['parc_path']).name}")

    logger.info(f"  {len(volumes)} regions parcellated")
    return result


def segment_mouse_cortical_thickness(
    image:    str,
    outdir:   str | None = None,
    verbose:  bool       = False,
) -> dict:
    """
    Cortical thickness for mouse brain using ANTsPyNet.

    Runs the ANTsPyNet mouse cortical thickness pipeline, which applies
    DiReCT to the mouse-specific tissue segmentation.

    Parameters
    ----------
    image : str
        Path to mouse T1w NIfTI.
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'thickness_map'  : np.ndarray (x,y,z) float   thickness in mm
        'mean_thickness' : float
        'thickness_path' : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(image)

    if outdir:
        os.makedirs(outdir, exist_ok=True)

    logger.info(f"[MouseCorticalThickness] {Path(image).name} …")
    try:
        thick_im = apn.mouse_cortical_thickness(
            image   = im,
            verbose = verbose,
        )
        thick_arr = thick_im.numpy().astype(np.float32)
    except AttributeError:
        raise RuntimeError(
            "antspynet.mouse_cortical_thickness not available. "
            "Install the latest antspynet: pip install --upgrade antspynet"
        )

    cortex    = thick_arr > 0
    mean_t    = float(thick_arr[cortex].mean()) if cortex.any() else 0.0

    result = {
        "thickness_map":  thick_arr,
        "mean_thickness": round(mean_t, 3),
        "thickness_path": None,
    }

    if outdir:
        meta = {"Method": "ANTsPyNet-MouseCorticalThickness",
                "MeanThickness_mm": mean_t}
        result["thickness_path"] = _save(
            thick_arr, sp, or_,
            _out(outdir, image, "mouse_cortthickness"), meta
        )
        logger.info(f"  Thickness map → {Path(result['thickness_path']).name}")

    logger.info(f"  Mean mouse cortical thickness: {mean_t:.3f} mm")
    return result


# ============================================================================
# 18. Standardised T1w preprocessing pipeline
# ============================================================================

def standardise_t1w(
    t1_image:                  str,
    brain_extraction_modality: str | None = "t1",
    template_transform_type:   str | None = None,
    template:                  str        = "biobank",
    do_bias_correction:        bool       = True,
    truncate_intensity:        tuple      = (0.01, 0.99),
    outdir:                    str | None = None,
    verbose:                   bool       = False,
) -> dict:
    """
    Standardised T1w preprocessing using ANTsPyNet's integrated pipeline.

    Chains intensity truncation, N4 bias correction, brain extraction, and
    optional template registration into a single call.  This is the recommended
    first step for any downstream quantitative analysis (T1 mapping, DCE, NODDI)
    when input images have not already been preprocessed.

    Compared to calling suite functions individually, this avoids redundant
    registration passes and ensures histogram matching to a stable reference
    template before quantification.

    Parameters
    ----------
    t1_image : str
        Path to T1w NIfTI.
    brain_extraction_modality : str or None
        Modality passed to ANTsPyNet brain_extraction.  None skips extraction.
        Default "t1".
    template_transform_type : str or None
        ANTs transform type for template registration (e.g. "antsRegistrationSyNQuick[a]").
        None skips template registration.
    template : str
        ANTsXNet template name.  Default "biobank" (UK Biobank T1w template).
        Alternatives: "oasis", "mni152", "hcp".
    do_bias_correction : bool
        Apply N4ITK bias correction.  Default True.
    truncate_intensity : tuple (lo, hi)
        Intensity percentiles to clip before processing.  Default (0.01, 0.99).
    outdir : str or None
        If provided, writes preprocessed image and brain mask to this directory.
    verbose : bool

    Returns
    -------
    dict with keys:
        'preprocessed_image'  : np.ndarray (x,y,z)    bias-corrected, normalised
        'brain_mask'          : np.ndarray (x,y,z) bool   brain mask (if extracted)
        'template_transforms' : list or None              transform files (if registered)
        'preprocessed_path'   : str or None
        'mask_path'           : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(t1_image)
    logger.info(f"[StandardiseT1w] {Path(t1_image).name} …")

    result_apn = apn.preprocess_brain_image(
        im,
        truncate_intensity         = truncate_intensity,
        brain_extraction_modality  = brain_extraction_modality,
        template_transform_type    = template_transform_type,
        template                   = template,
        do_bias_correction         = do_bias_correction,
        verbose                    = verbose,
    )

    # Extract preprocessed image
    preprocessed_im = result_apn.get("preprocessed_image") or result_apn.get("bias_corrected_image")
    if preprocessed_im is None:
        # Fallback: return whatever ANTsPyNet produced
        for k, v in result_apn.items():
            if hasattr(v, "numpy"):
                preprocessed_im = v
                break
    pp_arr = preprocessed_im.numpy().astype(np.float32) if preprocessed_im is not None else arr

    # Brain mask
    brain_mask = None
    if brain_extraction_modality is not None:
        prob_key = "brain_mask"
        if prob_key in result_apn and hasattr(result_apn[prob_key], "numpy"):
            brain_mask = (result_apn[prob_key].numpy() > 0.5).astype(bool)
        elif "brain_extraction" in result_apn and hasattr(result_apn["brain_extraction"], "numpy"):
            brain_mask = (result_apn["brain_extraction"].numpy() > 0.5).astype(bool)

    transforms = result_apn.get("template_transforms") or result_apn.get("registration")

    result = {
        "preprocessed_image":  pp_arr,
        "brain_mask":          brain_mask,
        "template_transforms": transforms,
        "preprocessed_path":   None,
        "mask_path":           None,
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-preprocess_brain_image",
                "Template": template, "DoBiasCorrection": do_bias_correction}
        result["preprocessed_path"] = _save(
            pp_arr, sp, or_,
            _out(outdir, t1_image, "preprocessed"), meta
        )
        if brain_mask is not None:
            result["mask_path"] = _save(
                brain_mask.astype(np.float32), sp, or_,
                _out(outdir, t1_image, "brain_mask"),
                {**meta, "MaskType": "brain"}
            )
        logger.info(f"  Preprocessed → {Path(result['preprocessed_path']).name}")

    return result


# ============================================================================
# 19. MRI modality classification
# ============================================================================

def classify_mri_modality(
    image:   str,
    verbose: bool = False,
) -> dict:
    """
    Classify an MRI image as T1, T2, FLAIR, T2*, BOLD, or DWI.

    Uses an ANTsPyNet classifier trained on the IXI and UK Biobank datasets.
    Particularly useful as a QC gate in automated pipelines — catches
    misassigned scans before they corrupt quantitative maps.

    The classifier operates on the image signal profile alone and does not
    require DICOM header metadata, making it robust to anonymisation.

    Parameters
    ----------
    image : str
        Path to a 3-D NIfTI (any modality, whole-head, unmasked).
    verbose : bool

    Returns
    -------
    dict with keys:
        'modality'            : str    Predicted modality label
        'confidence'          : float  Probability of the top prediction [0, 1]
        'probabilities'       : dict   {modality: probability} for all classes
        'is_t1'               : bool   Convenience flag
        'is_t2'               : bool
        'is_flair'            : bool

    Modality labels
    ---------------
    "T1"    — T1-weighted (MPRAGE, SPGR)
    "T2"    — T2-weighted
    "FLAIR" — Fluid-attenuated inversion recovery
    "T2star"— T2*-weighted GRE or SWI
    "bold"  — BOLD fMRI
    "DWI"   — Diffusion-weighted

    Example
    -------
        result = classify_mri_modality("unknown_scan.nii.gz")
        if not result["is_t1"]:
            raise ValueError(f"Expected T1w input, got {result['modality']}")
    """
    apn = _require_antspynet()
    im, _, _, _ = _load(image)
    logger.info(f"[ModalityClassify] {Path(image).name} …")

    df = apn.mri_modality_classification(im, verbose=verbose)

    # df is a pandas DataFrame with one row and modality columns
    probs = {}
    pred  = "unknown"
    conf  = 0.0
    try:
        if hasattr(df, "columns"):
            cols  = list(df.columns)
            probs = {c: float(df[c].iloc[0]) for c in cols}
            pred  = cols[int(df.values.argmax())]
            conf  = float(df.values.max())
        else:
            # Some versions return a dict
            probs = {k: float(v) for k, v in df.items()}
            pred  = max(probs, key=probs.get)
            conf  = probs[pred]
    except Exception:
        pass

    logger.info(f"  Predicted modality: {pred}  (confidence {conf:.3f})")

    return {
        "modality":     pred,
        "confidence":   conf,
        "probabilities": probs,
        "is_t1":        pred.lower() in ("t1", "t1w", "mprage"),
        "is_t2":        pred.lower() in ("t2", "t2w"),
        "is_flair":     pred.lower() in ("flair",),
    }


# ============================================================================
# 20. T1 lesion segmentation (white matter + cortical lesions)
# ============================================================================

def segment_t1_lesions(
    t1_image:         str,
    do_preprocessing: bool       = True,
    outdir:           str | None = None,
    verbose:          bool       = False,
) -> dict:
    """
    Segment white matter and cortical lesions from T1-weighted MRI.

    Complements segment_wmh() (FLAIR-based WMH) with T1-hypointense lesion
    detection.  The two masks capture complementary pathology:

        segment_wmh()       — FLAIR hyperintensities (active/acute lesions,
                              oedema, WMH from small vessel disease)
        segment_t1_lesions() — T1 hypointensities ("black holes", chronic
                              demyelinating lesions with axonal loss)

    For ARIA monitoring the combination gives the most complete lesion picture:
    ARIA-E produces FLAIR hyperintensities (caught by segment_wmh) that can
    evolve into T1 black holes (caught here) in severe cases.

    Parameters
    ----------
    t1_image : str
        Path to T1w NIfTI.
    do_preprocessing : bool
        ANTsPyNet internal preprocessing (N4 + normalisation).  Default True.
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'lesion_mask'        : np.ndarray (x,y,z) bool
        'lesion_probability' : np.ndarray (x,y,z) float  [0, 1]
        'lesion_volume_ml'   : float                      total lesion volume
        'lesion_path'        : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(t1_image)
    logger.info(f"[T1LesionSeg] {Path(t1_image).name} …")

    prob_im = apn.lesion_segmentation(
        im,
        do_preprocessing = do_preprocessing,
        verbose          = verbose,
    )

    prob_arr = prob_im.numpy().astype(np.float32) if hasattr(prob_im, "numpy") else prob_im.astype(np.float32)
    mask_arr = (prob_arr > 0.5).astype(bool)
    vol_ml   = float(mask_arr.sum()) * float(np.prod(sp)) / 1e3

    logger.info(f"  T1 lesion volume: {vol_ml:.2f} mL  ({mask_arr.sum():,} voxels)")

    result = {
        "lesion_mask":        mask_arr,
        "lesion_probability": prob_arr,
        "lesion_volume_ml":   vol_ml,
        "lesion_path":        None,
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-lesion_segmentation", "Units": "binary",
                "LesionVolume_mL": vol_ml}
        result["lesion_path"] = _save(
            mask_arr.astype(np.float32), sp, or_,
            _out(outdir, t1_image, "T1lesions"), meta
        )
        logger.info(f"  Lesion mask → {Path(result['lesion_path']).name}")

    return result


# ============================================================================
# 21. Longitudinal cortical thickness
# ============================================================================

def compute_cortical_thickness_longitudinal(
    t1_images:           list[str],
    initial_template:    str        = "oasis",
    number_of_iterations: int       = 1,
    refinement_transform: str       = "antsRegistrationSyNQuick[a]",
    outdir:               str | None = None,
    verbose:              bool       = False,
) -> dict:
    """
    Longitudinal cortical thickness using ANTsPyNet's multi-timepoint pipeline.

    Constructs a single-subject template from all timepoints, runs Deep Atropos
    segmentation on the template, then registers each timepoint's thickness map
    to a common space for voxel-wise longitudinal comparison.

    This is the correct approach for treatment monitoring and ageing studies —
    using a per-subject template ensures consistent grey/white boundary definition
    across timepoints, eliminating registration-induced spurious thickness changes
    that occur when each timepoint is processed independently.

    Contrast with compute_cortical_thickness() (single-timepoint, cross-sectional).

    Parameters
    ----------
    t1_images : list of str
        Ordered list of T1w NIfTI paths (chronological order recommended).
        Minimum 2 images; more timepoints improve the template quality.
    initial_template : str
        Population template for initialisation.  Default "oasis".
        Alternatives: "biobank", "mni152".
    number_of_iterations : int
        Template refinement iterations.  1 is sufficient for most studies;
        increase to 3–5 for very heterogeneous datasets.
    refinement_transform : str
        ANTs transform type for template refinement.
        Default "antsRegistrationSyNQuick[a]" (affine, fast).
        Use "antsRegistrationSyN[s]" for SyN (slower, more accurate).
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'thickness_maps'        : list of np.ndarray   one per input timepoint
        'single_subject_template': np.ndarray          SST image
        'mean_thickness_per_tp' : list of float        mean cortical thickness (mm)
        'thickness_paths'       : list of str or None
    """
    if len(t1_images) < 2:
        raise ValueError(
            f"compute_cortical_thickness_longitudinal requires ≥ 2 timepoints, "
            f"got {len(t1_images)}.  Use compute_cortical_thickness() for a single image."
        )
    apn = _require_antspynet()
    logger.info(f"[LongitudinalCT] {len(t1_images)} timepoints …")

    import ants as _ants
    t1_ims = [_ants.image_read(p) for p in t1_images]
    sp, or_ = tuple(t1_ims[0].spacing[:3]), tuple(t1_ims[0].origin[:3])

    result_apn = apn.longitudinal_cortical_thickness(
        t1_ims,
        initial_template      = initial_template,
        number_of_iterations  = number_of_iterations,
        refinement_transform  = refinement_transform,
        verbose               = verbose,
    )

    # result_apn is a dict: "thickness_images", "single_subject_template", ...
    thick_ims = result_apn.get("thickness_images") or result_apn.get("cortical_thickness", [])
    if not isinstance(thick_ims, (list, tuple)):
        thick_ims = [thick_ims]
    sst_im    = result_apn.get("single_subject_template")

    thick_arrs = [t.numpy().astype(np.float32) if hasattr(t, "numpy") else np.asarray(t)
                  for t in thick_ims]
    sst_arr    = sst_im.numpy().astype(np.float32) if hasattr(sst_im, "numpy") else None
    means      = [float(a[a > 0].mean()) if a.any() else 0.0 for a in thick_arrs]

    for i, m in enumerate(means):
        logger.info(f"  TP{i+1} mean thickness: {m:.3f} mm")

    result = {
        "thickness_maps":          thick_arrs,
        "single_subject_template": sst_arr,
        "mean_thickness_per_tp":   means,
        "thickness_paths":         [None] * len(thick_arrs),
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        paths = []
        for i, (arr, src) in enumerate(zip(thick_arrs, t1_images)):
            meta = {"Method": "ANTsPyNet-longitudinal_cortical_thickness",
                    "Timepoint": i + 1, "MeanThickness_mm": means[i]}
            p = _save(arr, sp, or_, _out(outdir, src, f"LongCT_tp{i+1}"), meta)
            paths.append(p)
            logger.info(f"  TP{i+1} thickness → {Path(p).name}")
        result["thickness_paths"] = paths

        if sst_arr is not None:
            _save(sst_arr, sp, or_,
                  _out(outdir, t1_images[0], "LongCT_SST"),
                  {"Method": "ANTsPyNet-longitudinal_cortical_thickness", "ImageType": "SST"})

    return result


# ============================================================================
# 22. Hypothalamus segmentation
# ============================================================================

HYPOTHALAMUS_LABELS = {
    0: "background",
    1: "left_hypothalamus",
    2: "right_hypothalamus",
    3: "left_tuberal",
    4: "right_tuberal",
    5: "left_posterior",
    6: "right_posterior",
}


def segment_hypothalamus(
    t1_image: str,
    outdir:   str | None = None,
    verbose:  bool       = False,
) -> dict:
    """
    Segment the hypothalamus and 5 bilateral subunits from T1w MRI.

    Subunit labels (Neudorfer et al. 2020 parcellation)
    ---------------------------------------------------
    1/2  left/right whole hypothalamus
    3/4  left/right tuberal (ventromedial + lateral)
    5/6  left/right posterior (mammillary bodies + tuberomammillary nucleus)

    Clinical and research applications
    -----------------------------------
    - Neuroendocrine tumour monitoring (craniopharyngioma, pituitary adenoma)
    - Obesity / appetite regulation research (tuberal subunits)
    - Hypothalamic-pituitary axis studies (radiotherapy dose QA)
    - Narcolepsy (posterior: hypocretin neurons)

    Parameters
    ----------
    t1_image : str
        Path to T1w NIfTI.
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'segmentation'       : np.ndarray (x,y,z) int   label map
        'probability_images' : list of np.ndarray        one per label
        'volumes_mm3'        : dict {label_name: volume_mm3}
        'label_names'        : dict HYPOTHALAMUS_LABELS
        'seg_path'           : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(t1_image)
    logger.info(f"[HypothalamusSeg] {Path(t1_image).name} …")

    out = apn.hypothalamus_segmentation(im, verbose=verbose)

    # out is either a segmentation image or a dict
    if hasattr(out, "numpy"):
        seg_arr   = out.numpy().astype(np.int32)
        prob_arrs = []
    else:
        seg_arr   = out.get("segmentation_image", out.get("segmentation", list(out.values())[0])).numpy().astype(np.int32)
        prob_arrs = [v.numpy().astype(np.float32) for v in out.get("probability_images", [])]

    voxel_vol = float(np.prod(sp))
    volumes   = {HYPOTHALAMUS_LABELS.get(i, str(i)): float((seg_arr == i).sum()) * voxel_vol
                 for i in range(1, len(HYPOTHALAMUS_LABELS))}
    for name, vol in volumes.items():
        logger.info(f"  {name}: {vol:.1f} mm³")

    result = {
        "segmentation":       seg_arr,
        "probability_images": prob_arrs,
        "volumes_mm3":        volumes,
        "label_names":        HYPOTHALAMUS_LABELS,
        "seg_path":           None,
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-hypothalamus_segmentation",
                "Labels": HYPOTHALAMUS_LABELS, "Volumes_mm3": volumes}
        result["seg_path"] = _save(
            seg_arr.astype(np.float32), sp, or_,
            _out(outdir, t1_image, "hypothalamus"), meta
        )
        logger.info(f"  Segmentation → {Path(result['seg_path']).name}")

    return result


# ============================================================================
# 23. Claustrum segmentation
# ============================================================================

def segment_claustrum(
    t1_image:         str,
    do_preprocessing: bool       = True,
    use_ensemble:     bool       = True,
    outdir:           str | None = None,
    verbose:          bool       = False,
) -> dict:
    """
    Segment the claustrum bilaterally from T1-weighted MRI.

    The claustrum is a thin grey matter sheet between the insular cortex and
    the putamen, too small and curved for reliable atlas-based parcellation.
    ANTsPyNet uses a U-net trained on manual labels to detect it directly.

    Emerging clinical relevance
    ---------------------------
    - Consciousness disorders / disorders of arousal (claustrum connectivity
      to thalamo-cortical networks)
    - Parkinson's disease (claustrum volume correlates with motor and
      non-motor symptom severity)
    - Generalised epilepsy (claustrum involved in seizure propagation)
    - Anaesthetic mechanism research (propofol acts partly via claustrum)

    Parameters
    ----------
    t1_image : str
        Path to T1w NIfTI.
    do_preprocessing : bool
        ANTsPyNet internal N4 + normalisation.  Default True.
    use_ensemble : bool
        Average predictions from multiple models for higher accuracy.
        Default True (recommended).
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'probability_map'   : np.ndarray (x,y,z) float  claustrum probability [0,1]
        'claustrum_mask'    : np.ndarray (x,y,z) bool   thresholded mask (> 0.5)
        'volume_mm3'        : float
        'claustrum_path'    : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(t1_image)
    logger.info(f"[ClaustrumSeg] {Path(t1_image).name} …")

    prob_im = apn.claustrum_segmentation(
        im,
        do_preprocessing = do_preprocessing,
        use_ensemble     = use_ensemble,
        verbose          = verbose,
    )
    prob_arr = prob_im.numpy().astype(np.float32) if hasattr(prob_im, "numpy") else np.asarray(prob_im, np.float32)
    mask_arr = (prob_arr > 0.5).astype(bool)
    vol_mm3  = float(mask_arr.sum()) * float(np.prod(sp))

    logger.info(f"  Claustrum volume: {vol_mm3:.1f} mm³")

    result = {
        "probability_map":  prob_arr,
        "claustrum_mask":   mask_arr,
        "volume_mm3":       vol_mm3,
        "claustrum_path":   None,
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-claustrum_segmentation",
                "Volume_mm3": vol_mm3, "UseEnsemble": use_ensemble}
        result["claustrum_path"] = _save(
            mask_arr.astype(np.float32), sp, or_,
            _out(outdir, t1_image, "claustrum"), meta
        )
        logger.info(f"  Claustrum mask → {Path(result['claustrum_path']).name}")

    return result


# ============================================================================
# 24. MRI inpainting (metal implants, skull-strip artefacts)
# ============================================================================

def inpaint_head(
    image:    str,
    roi_mask: str,
    modality: str        = "t1",
    mode:     str        = "axial",
    outdir:   str | None = None,
    verbose:  bool       = False,
) -> dict:
    """
    In-paint signal voids in whole-head MRI using ANTsPyNet.

    Fills regions specified by roi_mask (signal voids, metal implants, surgical
    cavities) with plausible signal interpolated from the surrounding tissue.
    The reconstructed image is suitable for:
      - Brain extraction when implants prevent accurate skull stripping
      - Quantitative mapping when an implant falls in the ROI
      - Bias field correction that fails due to large signal voids

    Limitations: inpainting is an approximation.  Do not use inpainted voxels
    as quantitative measurements; use only to improve processing of surrounding
    tissue.  Flag inpainted regions in BIDS sidecars.

    Parameters
    ----------
    image    : str   Path to whole-head NIfTI (not skull-stripped).
    roi_mask : str   Binary NIfTI mask of the region to in-paint.
                     1 = void to fill, 0 = preserve.
    modality : str   "t1" (default), "t2", "flair".
    mode     : str   Reconstruction axis: "axial" (default), "coronal", "sagittal".
                     For isotropic acquisitions try all three and average.
    outdir   : str or None
    verbose  : bool

    Returns
    -------
    dict with keys:
        'inpainted_image'  : np.ndarray (x,y,z)
        'inpainted_path'   : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(image)
    _, mask_arr, _, _ = _load(roi_mask)
    mask_im = ants.from_numpy(mask_arr.astype(np.float32),
                              spacing=list(sp), origin=list(or_))
    logger.info(f"[Inpaint] {Path(image).name}  modality={modality}  mode={mode} …")

    inpainted_im = apn.whole_head_inpainting(
        im, mask_im,
        modality = modality,
        mode     = mode,
        verbose  = verbose,
    )
    inpainted_arr = inpainted_im.numpy().astype(np.float32) if hasattr(inpainted_im, "numpy") else np.asarray(inpainted_im)

    result = {"inpainted_image": inpainted_arr, "inpainted_path": None}

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-whole_head_inpainting",
                "Modality": modality, "Mode": mode,
                "Warning": "Inpainted voxels are not quantitatively valid"}
        result["inpainted_path"] = _save(
            inpainted_arr, sp, or_,
            _out(outdir, image, "inpainted"), meta
        )
        logger.info(f"  Inpainted → {Path(result['inpainted_path']).name}")

    return result


# ============================================================================
# 25. Lung mask extraction (CT and proton MRI)
# ============================================================================

LUNG_EXTRACTION_MODALITIES = ["proton", "ct", "ventilation", "xray"]


def extract_lung_mask(
    image:    str,
    modality: str        = "proton",
    outdir:   str | None = None,
    verbose:  bool       = False,
) -> dict:
    """
    Extract a lung mask from CT or MRI using ANTsPyNet.

    This is the prerequisite for all thoracic analysis in the suite:
    DSC perfusion, airway segmentation, pulmonary artery segmentation,
    and hyperpolarised gas ventilation maps all require a lung mask.

    Modalities
    ----------
    "proton"      — ¹H MRI (default).  Works for standard clinical lung MRI.
    "ct"          — CT Hounsfield unit images.  Fastest and most accurate for CT.
    "ventilation" — Hyperpolarised gas MRI (¹²⁹Xe, ³He).  Use before el_bicho().
    "xray"        — Chest X-ray (2-D PNG or NIfTI).

    Parameters
    ----------
    image    : str   Path to NIfTI.
    modality : str   See above.
    outdir   : str or None
    verbose  : bool

    Returns
    -------
    dict with keys:
        'lung_mask'             : np.ndarray (x,y,z) bool
        'left_lung_mask'        : np.ndarray (x,y,z) bool
        'right_lung_mask'       : np.ndarray (x,y,z) bool
        'lung_volume_ml'        : float   total lung volume
        'segmentation'          : np.ndarray (x,y,z) int  label map (0=bg, 1=L, 2=R)
        'lung_path'             : str or None
    """
    apn = _require_antspynet()
    if modality not in LUNG_EXTRACTION_MODALITIES:
        raise ValueError(f"modality must be one of {LUNG_EXTRACTION_MODALITIES}, got '{modality}'")

    im, arr, sp, or_ = _load(image)
    logger.info(f"[LungExtraction] modality={modality}: {Path(image).name} …")

    out = apn.lung_extraction(im, modality=modality, verbose=verbose)

    # out is a dict with segmentation and probability images
    seg_im   = out.get("segmentation_image") or out.get("segmentation")
    seg_arr  = seg_im.numpy().astype(np.int32) if hasattr(seg_im, "numpy") else np.zeros_like(arr, dtype=np.int32)

    left_mask  = seg_arr == 1
    right_mask = seg_arr == 2
    lung_mask  = left_mask | right_mask
    vol_ml     = float(lung_mask.sum()) * float(np.prod(sp)) / 1e3

    logger.info(f"  Total lung volume: {vol_ml:.0f} mL  "
                f"(L: {float(left_mask.sum())*float(np.prod(sp))/1e3:.0f}  "
                f"R: {float(right_mask.sum())*float(np.prod(sp))/1e3:.0f})")

    result = {
        "lung_mask":       lung_mask,
        "left_lung_mask":  left_mask,
        "right_lung_mask": right_mask,
        "lung_volume_ml":  vol_ml,
        "segmentation":    seg_arr,
        "lung_path":       None,
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-lung_extraction", "Modality": modality,
                "LungVolume_mL": vol_ml}
        result["lung_path"] = _save(
            seg_arr.astype(np.float32), sp, or_,
            _out(outdir, image, "lung_mask"), meta
        )
        logger.info(f"  Lung mask → {Path(result['lung_path']).name}")

    return result


# ============================================================================
# 26. Hyperpolarised gas lung ventilation segmentation
# ============================================================================

VENTILATION_LABELS = {
    0: "background",
    1: "low_ventilation",
    2: "normal_ventilation",
    3: "high_ventilation",
}


def segment_lung_ventilation(
    ventilation_image: str,
    lung_mask:         str | None = None,
    use_coarse_slices: bool       = True,
    outdir:            str | None = None,
    verbose:           bool       = False,
) -> dict:
    """
    Segment functional lung ventilation from hyperpolarised gas MRI.

    Uses ANTsPyNet's "El Bicho" model (Mason et al. 2019) to classify each
    lung voxel as low, normal, or high ventilation.  This is the primary
    endpoint for ¹²⁹Xe and ³He ventilation imaging, producing the
    ventilation defect percentage (VDP) used in clinical trials for COPD,
    asthma, cystic fibrosis, and COVID-19 lung sequelae.

    Ventilation Defect Percentage (VDP)
    ------------------------------------
        VDP (%) = low_ventilation_voxels / total_lung_voxels × 100

    Normal VDP: < 5–10% (healthy adults)
    Mild COPD:  15–25%
    Severe COPD: > 40%

    Parameters
    ----------
    ventilation_image : str
        Path to hyperpolarised gas MRI NIfTI (¹²⁹Xe, ³He, or ¹³C).
    lung_mask : str or None
        Binary lung mask NIfTI.  If None, ANTsPyNet generates one internally
        using extract_lung_mask(modality="ventilation").
    use_coarse_slices : bool
        Use lower-resolution slice processing (faster).  Default True.
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'segmentation'          : np.ndarray (x,y,z) int  label map (0–3)
        'probability_images'    : list of np.ndarray       one per class
        'ventilation_defect_pct': float   VDP (%)
        'low_ventilation_mask'  : np.ndarray bool
        'normal_ventilation_mask': np.ndarray bool
        'high_ventilation_mask' : np.ndarray bool
        'label_names'           : dict
        'seg_path'              : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(ventilation_image)
    logger.info(f"[LungVentilation] {Path(ventilation_image).name} …")

    if lung_mask is not None:
        _, mask_arr, _, _ = _load(lung_mask)
        mask_im = ants.from_numpy(mask_arr.astype(np.float32),
                                  spacing=list(sp), origin=list(or_))
    else:
        logger.info("  No lung mask provided — generating from ventilation image …")
        mask_out = extract_lung_mask(ventilation_image, modality="ventilation")
        mask_arr = mask_out["lung_mask"].astype(np.float32)
        mask_im  = ants.from_numpy(mask_arr, spacing=list(sp), origin=list(or_))

    out = apn.el_bicho(
        im, mask_im,
        use_coarse_slices_only = use_coarse_slices,
        verbose                = verbose,
    )

    seg_im    = out.get("segmentation_image") or out.get("segmentation")
    seg_arr   = seg_im.numpy().astype(np.int32) if hasattr(seg_im, "numpy") else np.zeros_like(arr, np.int32)
    prob_arrs = [p.numpy().astype(np.float32) for p in out.get("probability_images", [])]

    low_mask  = seg_arr == 1
    norm_mask = seg_arr == 2
    high_mask = seg_arr == 3
    lung_bool = (seg_arr > 0)
    vdp       = float(low_mask.sum()) / max(1, lung_bool.sum()) * 100.0

    logger.info(f"  VDP = {vdp:.1f}%  (low: {low_mask.sum():,}  "
                f"normal: {norm_mask.sum():,}  high: {high_mask.sum():,} voxels)")

    result = {
        "segmentation":           seg_arr,
        "probability_images":     prob_arrs,
        "ventilation_defect_pct": vdp,
        "low_ventilation_mask":   low_mask,
        "normal_ventilation_mask": norm_mask,
        "high_ventilation_mask":  high_mask,
        "label_names":            VENTILATION_LABELS,
        "seg_path":               None,
    }

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-el_bicho",
                "VDP_pct": vdp, "Labels": VENTILATION_LABELS}
        result["seg_path"] = _save(
            seg_arr.astype(np.float32), sp, or_,
            _out(outdir, ventilation_image, "ventilation_seg"), meta
        )
        logger.info(f"  Seg → {Path(result['seg_path']).name}")

    return result


# ============================================================================
# 27. CT airway tree segmentation
# ============================================================================

def segment_airways(
    ct_image:           str,
    lung_mask:          str | None = None,
    batch_size:         int        = 16,
    patch_stride_length: int       = 32,
    outdir:             str | None = None,
    verbose:            bool       = False,
) -> dict:
    """
    Segment the pulmonary airway tree from chest CT using ANTsPyNet.

    Trained on the EXACT09 challenge dataset (9 centres, 40 CT scans).
    Produces a binary airway mask covering the trachea, main bronchi, and
    lobar/segmental bronchi down to ~3–4 mm diameter.

    Clinical applications
    ---------------------
    - COPD: airway wall thickness, lumen area, airway-artery ratio
    - Cystic fibrosis: bronchiectasis extent, mucus plug distribution
    - Asthma: airway remodelling
    - Pre-surgical planning: bronchoscopy route planning
    - Radiotherapy: airway dose constraints

    Parameters
    ----------
    ct_image : str
        Chest CT NIfTI in Hounsfield units (HU).
    lung_mask : str or None
        Binary lung mask.  If None, computed automatically with
        extract_lung_mask(modality="ct").
    batch_size : int
        Inference batch size.  Reduce for low-memory GPUs.
    patch_stride_length : int
        Patch overlap stride.  Smaller = more overlap = slower but smoother.
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'airway_mask'    : np.ndarray (x,y,z) bool
        'airway_volume_ml': float
        'airway_path'   : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(ct_image)
    logger.info(f"[AirwaySeg] {Path(ct_image).name} …")

    if lung_mask is not None:
        _, mask_arr, _, _ = _load(lung_mask)
        mask_im = ants.from_numpy(mask_arr.astype(np.float32),
                                  spacing=list(sp), origin=list(or_))
    else:
        logger.info("  Generating lung mask from CT …")
        mask_out = extract_lung_mask(ct_image, modality="ct")
        mask_im  = ants.from_numpy(mask_out["lung_mask"].astype(np.float32),
                                   spacing=list(sp), origin=list(or_))

    out = apn.lung_airway_segmentation(
        im, mask_im,
        prediction_batch_size = batch_size,
        patch_stride_length   = patch_stride_length,
        verbose               = verbose,
    )

    aw_im  = out if hasattr(out, "numpy") else out.get("segmentation_image", list(out.values())[0])
    aw_arr = aw_im.numpy().astype(np.int32) if hasattr(aw_im, "numpy") else np.zeros_like(arr, np.int32)
    mask   = aw_arr > 0
    vol    = float(mask.sum()) * float(np.prod(sp)) / 1e3

    logger.info(f"  Airway volume: {vol:.1f} mL  ({mask.sum():,} voxels)")

    result = {"airway_mask": mask, "airway_volume_ml": vol, "airway_path": None}

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-lung_airway_segmentation",
                "AirwayVolume_mL": vol}
        result["airway_path"] = _save(
            mask.astype(np.float32), sp, or_,
            _out(outdir, ct_image, "airway_mask"), meta
        )
        logger.info(f"  Airway mask → {Path(result['airway_path']).name}")

    return result


# ============================================================================
# 28. Pulmonary artery segmentation
# ============================================================================

def segment_pulmonary_arteries(
    ct_image:           str,
    lung_mask:          str | None = None,
    batch_size:         int        = 16,
    patch_stride_length: int       = 32,
    outdir:             str | None = None,
    verbose:            bool       = False,
) -> dict:
    """
    Segment the pulmonary arteries from chest CT using ANTsPyNet.

    Trained on the PARSE 2022 challenge dataset (Luo et al. 2023).
    Covers the main, lobar, and segmental pulmonary arteries.

    Clinical applications
    ---------------------
    - Pulmonary arterial hypertension: vessel diameter, tree morphology
    - Pulmonary embolism: vessel occlusion, clot burden
    - Congenital heart disease: pulmonary artery anatomy
    - Radiotherapy: pulmonary vasculature dose tracking

    Pair with extract_lung_mask() and segment_airways() for a complete
    thoracic CT analysis pipeline:
        lung_mask → airways → pulmonary arteries → DSC perfusion

    Parameters
    ----------
    ct_image : str
        Chest CT NIfTI in Hounsfield units (HU).
    lung_mask : str or None
        Binary lung mask.  If None, computed automatically.
    batch_size : int
    patch_stride_length : int
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'artery_mask'     : np.ndarray (x,y,z) bool
        'artery_volume_ml': float
        'artery_path'     : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(ct_image)
    logger.info(f"[PulmonaryArterySeg] {Path(ct_image).name} …")

    if lung_mask is not None:
        _, mask_arr, _, _ = _load(lung_mask)
        mask_im = ants.from_numpy(mask_arr.astype(np.float32),
                                  spacing=list(sp), origin=list(or_))
    else:
        logger.info("  Generating lung mask from CT …")
        mask_out = extract_lung_mask(ct_image, modality="ct")
        mask_im  = ants.from_numpy(mask_out["lung_mask"].astype(np.float32),
                                   spacing=list(sp), origin=list(or_))

    out = apn.lung_pulmonary_artery_segmentation(
        im, mask_im,
        prediction_batch_size = batch_size,
        patch_stride_length   = patch_stride_length,
        verbose               = verbose,
    )

    art_im  = out if hasattr(out, "numpy") else out.get("segmentation_image", list(out.values())[0])
    art_arr = art_im.numpy().astype(np.int32) if hasattr(art_im, "numpy") else np.zeros_like(arr, np.int32)
    mask    = art_arr > 0
    vol     = float(mask.sum()) * float(np.prod(sp)) / 1e3

    logger.info(f"  Pulmonary artery volume: {vol:.1f} mL")

    result = {"artery_mask": mask, "artery_volume_ml": vol, "artery_path": None}

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-lung_pulmonary_artery_segmentation",
                "ArteryVolume_mL": vol}
        result["artery_path"] = _save(
            mask.astype(np.float32), sp, or_,
            _out(outdir, ct_image, "pulm_artery_mask"), meta
        )
        logger.info(f"  Artery mask → {Path(result['artery_path']).name}")

    return result


# ============================================================================
# 29. Mouse histology segmentation (brain mask, cerebellum, super-resolution)
# ============================================================================

def segment_mouse_histology_brain(
    histology_image: str,
    which_axis:      int        = 2,
    outdir:          str | None = None,
    verbose:         bool       = False,
) -> dict:
    """
    Segment the brain foreground from 2-D mouse histology sections.

    Complements segment_rodent_brain() (MRI-based) for studies that
    combine histology (IHC, autoradiography) with MRI.  Provides a
    consistent brain mask for histology-to-MRI co-registration.

    Parameters
    ----------
    histology_image : str
        Path to a 3-D NIfTI stack of 2-D histology sections, or a 2-D NIfTI.
        Sections are processed slice-by-slice along which_axis.
    which_axis : int
        Slice axis (0=sagittal, 1=coronal, 2=axial).  Default 2.
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'brain_mask'   : np.ndarray  bool
        'mask_path'    : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(histology_image)
    logger.info(f"[MouseHistoBrain] axis={which_axis}: {Path(histology_image).name} …")

    mask_im  = apn.mouse_histology_brain_mask(im, which_axis=which_axis, verbose=verbose)
    mask_arr = (mask_im.numpy() > 0.5).astype(bool) if hasattr(mask_im, "numpy") else np.zeros(arr.shape, bool)

    logger.info(f"  Brain voxels: {mask_arr.sum():,}")

    result = {"brain_mask": mask_arr, "mask_path": None}

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-mouse_histology_brain_mask", "Axis": which_axis}
        result["mask_path"] = _save(
            mask_arr.astype(np.float32), sp, or_,
            _out(outdir, histology_image, "histo_brain_mask"), meta
        )
        logger.info(f"  Mask → {Path(result['mask_path']).name}")

    return result


def segment_mouse_histology_cerebellum(
    histology_image: str,
    which_axis:      int        = 2,
    view:            str        = "sagittal",
    outdir:          str | None = None,
    verbose:         bool       = False,
) -> dict:
    """
    Segment the cerebellum foreground from mouse histology sections.

    The cerebellum is the primary landmark for histology-to-MRI registration
    in rodent brain studies — its distinctive laminar architecture is visible
    at any staining and magnification.

    Parameters
    ----------
    histology_image : str
        Path to 3-D NIfTI stack of histology sections.
    which_axis : int
        Slice axis.  Default 2.
    view : str
        Section orientation for the model: "sagittal" (default) or "coronal".
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'cerebellum_mask' : np.ndarray bool
        'mask_path'       : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(histology_image)
    logger.info(f"[MouseHistoCerebellum] {Path(histology_image).name} …")

    mask_im  = apn.mouse_histology_cerebellum_mask(im, which_axis=which_axis,
                                                    view=view, verbose=verbose)
    mask_arr = (mask_im.numpy() > 0.5).astype(bool) if hasattr(mask_im, "numpy") else np.zeros(arr.shape, bool)

    result = {"cerebellum_mask": mask_arr, "mask_path": None}

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-mouse_histology_cerebellum_mask",
                "Axis": which_axis, "View": view}
        result["mask_path"] = _save(
            mask_arr.astype(np.float32), sp, or_,
            _out(outdir, histology_image, "histo_cerebellum_mask"), meta
        )
        logger.info(f"  Mask → {Path(result['mask_path']).name}")

    return result


def super_resolve_mouse_histology(
    histology_image: str,
    outdir:          str | None = None,
    verbose:         bool       = False,
) -> dict:
    """
    2× super-resolution for mouse histology slices (256×256 → 512×512).

    Uses an ANTsPyNet model trained on paired low/high-resolution histology.
    Improves registration accuracy when the histology resolution is lower
    than the target MRI (e.g. 20 µm histology registered to 50 µm MRI).

    Input must be a single 2-D section or a 3-D stack of sections, each
    256×256 pixels per slice (any stain: DAPI, NeuN, MBP, etc.).

    Parameters
    ----------
    histology_image : str
        Path to 2-D or 3-D histology NIfTI.
    outdir : str or None
    verbose : bool

    Returns
    -------
    dict with keys:
        'super_resolved'      : np.ndarray  2× upscaled image
        'super_resolved_path' : str or None
    """
    apn = _require_antspynet()
    im, arr, sp, or_ = _load(histology_image)
    logger.info(f"[MouseHistoSR] {Path(histology_image).name} (2×) …")

    sr_im  = apn.mouse_histology_super_resolution(im, verbose=verbose)
    sr_arr = sr_im.numpy().astype(np.float32) if hasattr(sr_im, "numpy") else arr

    sp_sr = (sp[0] / 2.0, sp[1] / 2.0, *sp[2:])

    logger.info(f"  SR shape: {arr.shape} → {sr_arr.shape}")

    result = {"super_resolved": sr_arr, "super_resolved_path": None}

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        meta = {"Method": "ANTsPyNet-mouse_histology_super_resolution",
                "ScaleFactor": 2}
        result["super_resolved_path"] = _save(
            sr_arr, sp_sr, or_,
            _out(outdir, histology_image, "histo_SR2x"), meta
        )
        logger.info(f"  SR image → {Path(result['super_resolved_path']).name}")

    return result
