"""Lung segmentation: lung mask, ventilation, airways and pulmonary arteries."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

from mri_suite.core.io import to_ants

from ._common import _load, _out, _require_antspynet, _save

logger = logging.getLogger(__name__)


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
        mask_im = to_ants(mask_arr.astype(np.float32), sp, or_)
    else:
        logger.info("  No lung mask provided — generating from ventilation image …")
        mask_out = extract_lung_mask(ventilation_image, modality="ventilation")
        mask_arr = mask_out["lung_mask"].astype(np.float32)
        mask_im  = to_ants(mask_arr, sp, or_)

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
        mask_im = to_ants(mask_arr.astype(np.float32), sp, or_)
    else:
        logger.info("  Generating lung mask from CT …")
        mask_out = extract_lung_mask(ct_image, modality="ct")
        mask_im  = to_ants(mask_out["lung_mask"].astype(np.float32), sp, or_)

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

    result: dict[str, Any] = {"airway_mask": mask, "airway_volume_ml": vol, "airway_path": None}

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
        mask_im = to_ants(mask_arr.astype(np.float32), sp, or_)
    else:
        logger.info("  Generating lung mask from CT …")
        mask_out = extract_lung_mask(ct_image, modality="ct")
        mask_im  = to_ants(mask_out["lung_mask"].astype(np.float32), sp, or_)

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

    result: dict[str, Any] = {"artery_mask": mask, "artery_volume_ml": vol, "artery_path": None}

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
