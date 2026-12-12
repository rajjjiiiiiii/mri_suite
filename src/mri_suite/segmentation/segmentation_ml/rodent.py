"""Mouse and rodent brain segmentation, parcellation and histology models."""

from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from ._common import _load, _out, _require_antspynet, _save

logger = logging.getLogger(__name__)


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
    Rough rodent brain mask: Otsu head mask eroded by two voxels.

    :func:`mri_suite.preprocessing.spatial.foreground_mask` with
    ``erosion=2`` (to peel off scalp at the edge).  Used as a fallback when
    the ANTsPyNet mouse model is unavailable or for rat MRI where no DL model
    exists; it is not a skull strip.  Before 3.3 this thresholded at the 25th
    percentile of nonzero voxels instead of Otsu.
    """
    from mri_suite.preprocessing.spatial import foreground_mask

    return foreground_mask(arr, erosion=2)["mask"]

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

    result: dict[str, Any] = {"brain_mask": mask_arr, "mask_path": None}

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

    result: dict[str, Any] = {"cerebellum_mask": mask_arr, "mask_path": None}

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

    result: dict[str, Any] = {"super_resolved": sr_arr, "super_resolved_path": None}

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
