"""Lesion and tumour segmentation: WMH, perivascular spaces, T1 lesions, tumour, ARIA."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import ants
import numpy as np

from ._common import _load, _out, _require_antspynet, _save
from .tissue import segment_brain, segment_tissues

logger = logging.getLogger(__name__)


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
