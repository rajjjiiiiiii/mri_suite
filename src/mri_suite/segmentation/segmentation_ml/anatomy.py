"""Structure segmentation, parcellation and cortical thickness for the human brain."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import ants
import numpy as np

from ._common import _load, _out, _require_antspynet, _save

logger = logging.getLogger(__name__)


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

    result: dict[str, Any] = {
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
