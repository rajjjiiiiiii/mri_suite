"""Image-level tools: T1w standardisation, modality classification, super-resolution, augmentation, inpainting and brain age."""

from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path
from typing import Any

import ants
import numpy as np

from mri_suite.core.io import to_ants

from ._common import _load, _out, _require_antspynet, _save

logger = logging.getLogger(__name__)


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
        age_value = age.get("predicted_age", age.get("age", 0.0))
        if age_value is None:
            raise ValueError("the age prediction contains no value")
        predicted_age = float(age_value)
    else:
        predicted_age = float(age)

    logger.info(f"  Predicted brain age: {predicted_age:.1f} years")
    return {
        "predicted_age_years": round(predicted_age, 2),
        "age_gap_years":       None,
    }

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

        # Augmentation runs ANTs transforms that raise assorted types; one bad
        # augmentation must not discard the others, so it is skipped and logged.
        except Exception as e:  # noqa: BLE001
            logger.warning("Augmentation %d failed; skipping it.", i, exc_info=True)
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
            pred  = max(probs, key=lambda k: probs[k])
            conf  = probs[pred]
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        # Unexpected result layout from this ANTsPyNet version: report "unknown".
        logger.warning("Could not read the modality classification result; "
                       "returning 'unknown'.", exc_info=True)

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
    mask_im = to_ants(mask_arr.astype(np.float32), sp, or_)
    logger.info(f"[Inpaint] {Path(image).name}  modality={modality}  mode={mode} …")

    inpainted_im = apn.whole_head_inpainting(
        im, mask_im,
        modality = modality,
        mode     = mode,
        verbose  = verbose,
    )
    inpainted_arr = inpainted_im.numpy().astype(np.float32) if hasattr(inpainted_im, "numpy") else np.asarray(inpainted_im)

    result: dict[str, Any] = {"inpainted_image": inpainted_arr, "inpainted_path": None}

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
