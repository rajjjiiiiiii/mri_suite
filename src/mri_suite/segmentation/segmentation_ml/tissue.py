"""Brain extraction, six-tissue segmentation and normal-appearing white matter."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from ._common import _load, _out, _require_antspynet, _save

logger = logging.getLogger(__name__)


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
