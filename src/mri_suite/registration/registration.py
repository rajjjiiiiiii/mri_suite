"""
registration.py — Spatial normalisation and longitudinal registration
======================================================================
ANTs-based spatial normalisation and longitudinal registration for
multi-subject and test-retest quantitative MRI studies.

Functions
---------
register_to_template     Normalise a subject's parameter map(s) to MNI
                         or any user-supplied template space.
register_longitudinal    Register two parameter maps from the same subject
                         (e.g. pre/post-treatment) for voxel-wise comparison.
apply_transform          Apply a pre-computed warp to a new image (e.g.
                         propagate a transform to all parameter maps).
extract_atlas_rois       Extract mean parameter values within atlas-defined
                         ROIs after normalisation.
warp_maps                Convenience wrapper: normalise all maps in a
                         DCEResult / output dict into template space.

BIDS output
-----------
All output files follow BIDS derivative naming conventions:
    sub-{id}_space-MNI152_res-1mm_{suffix}.nii.gz

Quick start
-----------
    from mri_suite.registration.registration import register_to_template, extract_atlas_rois

    # Normalise a T1w image (the warp is then reused for parameter maps)
    result = register_to_template(
        moving_image = "sub01_T1w.nii.gz",
        template     = "MNI152_T1_1mm.nii.gz",
        outdir       = "./warped/",
        subject_id   = "sub01",
    )

    # Apply the warp to a Ktrans map
    from mri_suite.registration.registration import apply_transform
    apply_transform(
        image     = "sub01_Kt.nii.gz",
        transform = result["composite_transform"],
        reference = "MNI152_T1_1mm.nii.gz",
        outdir    = "./warped/",
    )

    # Extract ROI means using an atlas
    roi_values = extract_atlas_rois(
        param_map  = "sub01_space-MNI152_Kt.nii.gz",
        atlas      = "Hammers_mith_atlas_n30_MNI152.nii.gz",
        atlas_labels = {1: "frontal", 2: "parietal", ...},
    )
"""



from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import ants
import numpy as np

from mri_suite.core.io import to_ants

logger = logging.getLogger(__name__)

# ============================================================================
# BIDS filename construction
# ============================================================================
__all__ = [
    "register_to_template",
    "register_longitudinal",
    "apply_transform",
    "extract_atlas_rois",
    "warp_maps",
    "register_to_species_template",
    "extract_atlas_rois_species",
    "SPECIES_TEMPLATE_INFO",
]

def _save_composites(result: dict, fwd_path: str, inv_path: str | None = None) -> None:
    """Copy the composite transform files of an ``ants.registration`` run.

    The run must use ``write_composite_transform=True``, so that the whole
    transform chain (affine stages and any SyN warp) is a single HDF5 file
    each way.  Copying only ``fwdtransforms[0]`` keeps just the first stage
    (for SyN, the warp without the affine) and, renamed to ``.h5``, it cannot
    even be read back.
    """
    fwd, inv = result["fwdtransforms"], result["invtransforms"]
    fwd = fwd[0] if isinstance(fwd, (list, tuple)) else fwd
    inv = inv[0] if isinstance(inv, (list, tuple)) else inv
    if not str(fwd).endswith(".h5"):
        raise RuntimeError(f"ANTs did not write a composite transform: {fwd!r}")
    shutil.copy(fwd, fwd_path)
    if inv_path is not None:
        shutil.copy(inv, inv_path)


def _bids_name(
    outdir:     str,
    subject_id: str,
    space:      str,
    suffix:     str,
    ext:        str = ".nii.gz",
) -> Path:
    """Build a BIDS derivative filename."""
    fname = f"sub-{subject_id}_space-{space}_{suffix}{ext}"
    return Path(outdir) / fname


# ============================================================================
# Template-space normalisation
# ============================================================================

def register_to_template(
    moving_image: str,
    template:     str,
    outdir:       str,
    subject_id:   str = "sub",
    space_label:  str = "MNI152",
    type_of_transform: str = "SyN",
    moving_mask:  str | None = None,
    verbose:      bool = False,
) -> dict:
    """
    Normalise a subject image into template space using ANTs SyN.

    Parameters
    ----------
    moving_image : str
        Path to the subject's anatomical or functional image to normalise.
        Typically the T1w image for DCE/DWI studies.
    template : str
        Path to the target template (e.g. MNI152_T1_1mm.nii.gz).
    outdir : str
        Output directory.  BIDS derivative files are written here.
    subject_id : str
        Subject label for BIDS filenames.
    space_label : str
        Label for the target space in BIDS filenames.  Default 'MNI152'.
    type_of_transform : str
        ANTs transform type.  'SyN' (deformable, default) for full
        normalisation; 'Affine' for a 12-DOF linear registration.
    moving_mask : str or None
        Optional brain mask for the moving image (improves SyN accuracy).
    verbose : bool
        Print ANTs registration output.

    Returns
    -------
    dict with keys:
        'warped_image'         : str   path to normalised image (BIDS)
        'composite_transform'  : str   path to composite forward warp
        'inverse_transform'    : str   path to inverse warp (template→subject)
        'subject_id'           : str
        'space'                : str
    """
    os.makedirs(outdir, exist_ok=True)

    fixed  = ants.image_read(template)
    moving = ants.image_read(moving_image)

    kwargs: dict[str, Any] = dict(
        fixed              = fixed,
        moving             = moving,
        type_of_transform  = type_of_transform,
        verbose            = verbose,
    )
    if moving_mask is not None:
        kwargs["moving_mask"] = ants.image_read(moving_mask)

    logger.info(f"[registration] Registering {Path(moving_image).name} → {space_label} …")
    with tempfile.TemporaryDirectory() as tmp:
        result = ants.registration(
            **kwargs, write_composite_transform=True,
            outprefix=os.path.join(tmp, "reg_"),
        )
        fwd_xfm = str(_bids_name(outdir, subject_id, space_label,
                                  "from-T1w_to-" + space_label + "_xfm", ".h5"))
        inv_xfm = str(_bids_name(outdir, subject_id, space_label,
                                  "from-" + space_label + "_to-T1w_xfm", ".h5"))
        _save_composites(result, fwd_xfm, inv_xfm)

    # Write BIDS output
    img_ext    = ".nii.gz"
    img_suffix = Path(moving_image).name.split(".")[0].split("_")[-1]
    out_img    = _bids_name(outdir, subject_id, space_label, img_suffix, img_ext)
    result["warpedmovout"].to_file(str(out_img))

    # Write JSON sidecar
    sidecar = {
        "subject_id":         subject_id,
        "space":              space_label,
        "type_of_transform":  type_of_transform,
        "moving_image":       str(moving_image),
        "template":           str(template),
    }
    jp = Path(str(out_img)).with_suffix("").with_suffix(".json")
    jp.write_text(json.dumps(sidecar, indent=2))

    logger.info(f"[registration] Done → {out_img}")
    return {
        "warped_image":        str(out_img),
        "composite_transform": fwd_xfm,
        "inverse_transform":   inv_xfm,
        "subject_id":          subject_id,
        "space":               space_label,
    }


# ============================================================================
# Longitudinal registration
# ============================================================================

def register_longitudinal(
    baseline_image:   str,
    followup_image:   str,
    outdir:           str,
    subject_id:       str = "sub",
    timepoint_labels: tuple[str, str] = ("BL", "FU"),
    type_of_transform: str = "Rigid",
    verbose:          bool = False,
) -> dict:
    """
    Register a follow-up image to a baseline for voxel-wise comparison.

    Uses a rigid transform by default since most longitudinal differences
    are due to positioning rather than brain deformation.  Use 'Affine'
    or 'SyN' for body imaging or studies with significant atrophy.

    Parameters
    ----------
    baseline_image : str
        Path to the baseline (reference) image.
    followup_image : str
        Path to the follow-up image to be registered.
    outdir : str
        Output directory.
    subject_id : str
        Subject label.
    timepoint_labels : tuple of str
        Labels for baseline and follow-up in output filenames.
    type_of_transform : str
        ANTs transform type.  Default 'Rigid'.
    verbose : bool

    Returns
    -------
    dict with keys:
        'registered_followup' : str   path to registered follow-up image
        'transform'           : str   path to transform file
        'difference_map'      : str   path to (followup - baseline) NIfTI
    """
    os.makedirs(outdir, exist_ok=True)
    bl_label, fu_label = timepoint_labels

    fixed  = ants.image_read(baseline_image)
    moving = ants.image_read(followup_image)

    # Validate compatible image geometry before registration attempt.
    # Mismatched dimensions (e.g. 2-mm vs 1-mm isotropic) produce a cryptic
    # ITK error; a clear message here saves significant debugging time.
    if fixed.numpy().shape[:3] != moving.numpy().shape[:3]:
        import warnings
        warnings.warn(
            f"register_longitudinal: baseline shape {fixed.numpy().shape[:3]} "
            f"does not match follow-up shape {moving.numpy().shape[:3]}. "
            "ANTs will attempt to register despite this, but results may be "
            "unreliable. Consider resampling to a common grid first.",
            UserWarning, stacklevel=2,
        )

    logger.info(f"[registration] Longitudinal: {fu_label} → {bl_label} …")
    xfm_out = Path(outdir) / f"sub-{subject_id}_from-{fu_label}_to-{bl_label}_xfm.h5"
    with tempfile.TemporaryDirectory() as tmp:
        result = ants.registration(
            fixed             = fixed,
            moving            = moving,
            type_of_transform = type_of_transform,
            verbose           = verbose,
            write_composite_transform = True,
            outprefix         = os.path.join(tmp, "reg_"),
        )
        _save_composites(result, str(xfm_out))

    # Registered follow-up
    fu_stem = Path(followup_image).name.split(".")[0]
    out_fu  = Path(outdir) / f"sub-{subject_id}_ses-{fu_label}_reg-to-{bl_label}_{fu_stem}.nii.gz"
    result["warpedmovout"].to_file(str(out_fu))

    # Difference map (follow-up - baseline after registration)
    diff     = result["warpedmovout"].numpy() - fixed.numpy()
    diff_img = to_ants(diff.astype(np.float32), like=fixed)
    diff_out = Path(outdir) / f"sub-{subject_id}_diff-{fu_label}minus{bl_label}.nii.gz"
    diff_img.to_file(str(diff_out))

    return {
        "registered_followup": str(out_fu),
        "transform":           str(xfm_out),
        "difference_map":      str(diff_out),
    }


# ============================================================================
# Apply existing transform to a new image
# ============================================================================

def apply_transform(
    image:       str,
    transform:   str | list[str],
    reference:   str,
    outdir:      str,
    interpolation: str = "linear",
    subject_id:  str  = "sub",
    suffix:      str  = "",
) -> str:
    """
    Apply a pre-computed transform (e.g. from register_to_template) to
    a new image — used to warp parameter maps into template space without
    repeating the registration.

    Parameters
    ----------
    image : str
        Path to the image to transform (e.g. Ktrans map).
    transform : str or list of str
        Path(s) to the ANTs transform file(s) from register_to_template.
    reference : str
        Path to the reference (fixed) image that defines the output space.
    outdir : str
        Output directory.
    interpolation : str
        ANTs interpolation type.  'linear' for continuous maps;
        'nearestNeighbor' for label/mask images.
    subject_id : str
    suffix : str
        Appended to the filename stem.

    Returns
    -------
    str  Path to the warped output image.
    """
    os.makedirs(outdir, exist_ok=True)
    moving = ants.image_read(image)
    fixed  = ants.image_read(reference)

    if isinstance(transform, str):
        transform = [transform]

    warped = ants.apply_transforms(
        fixed          = fixed,
        moving         = moving,
        transformlist  = transform,
        interpolator   = interpolation,
    )

    stem    = Path(image).name.split(".")[0]
    out_img = Path(outdir) / f"sub-{subject_id}_{stem}{suffix}_warped.nii.gz"
    warped.to_file(str(out_img))
    return str(out_img)


# ============================================================================
# Atlas ROI extraction
# ============================================================================

def extract_atlas_rois(
    param_map:    str | np.ndarray,
    atlas:        str | np.ndarray,
    atlas_labels: dict[int, str] | None = None,
    stat:         str = "mean",
) -> dict[str, float]:
    """
    Extract summary statistics within atlas-defined ROIs from a parameter map.

    Both the parameter map and atlas must already be in the same space
    (after register_to_template or apply_transform).

    Parameters
    ----------
    param_map : str or np.ndarray
        Path to parameter map NIfTI, or numpy array (x,y,z).
    atlas : str or np.ndarray
        Path to integer-label atlas NIfTI, or numpy array matching param_map.
    atlas_labels : dict or None
        {integer_label: roi_name} mapping.  If None, integer labels are used
        as keys.
    stat : str
        Statistic to extract per ROI.  One of: 'mean', 'median', 'std',
        'p05', 'p95'.  Default 'mean'.

    Returns
    -------
    dict {roi_name: float}   One entry per atlas label.
    """
    param_arr = (
        ants.image_read(param_map).numpy() if isinstance(param_map, str) else param_map
    )
    atlas_arr = (
        ants.image_read(atlas).numpy().astype(int) if isinstance(atlas, str) else atlas
    )

    assert param_arr.shape == atlas_arr.shape, (
        f"Param map shape {param_arr.shape} ≠ atlas shape {atlas_arr.shape}"
    )

    stat_fns: dict[str, Callable[[np.ndarray], Any]] = {
        "mean":   np.nanmean,
        "median": np.nanmedian,
        "std":    np.nanstd,
        "p05":    lambda x: np.nanpercentile(x, 5),
        "p95":    lambda x: np.nanpercentile(x, 95),
    }
    if stat not in stat_fns:
        raise ValueError(f"Unknown stat '{stat}'. Choose from: {list(stat_fns)}")

    fn = stat_fns[stat]
    labels = np.unique(atlas_arr)
    labels = labels[labels != 0]   # exclude background

    results = {}
    for lbl in labels:
        roi_vals = param_arr[atlas_arr == lbl]
        roi_vals = roi_vals[np.isfinite(roi_vals)]
        key = atlas_labels.get(int(lbl), str(int(lbl))) if atlas_labels else str(int(lbl))
        results[key] = float(fn(roi_vals)) if len(roi_vals) > 0 else np.nan

    return results


# ============================================================================
# Convenience: warp all maps from a result dict
# ============================================================================

def warp_maps(
    maps:        dict[str, np.ndarray],
    spacing:     tuple,
    origin:      tuple,
    transform:   str | list[str],
    reference:   str,
    outdir:      str,
    subject_id:  str = "sub",
) -> dict[str, str]:
    """
    Warp all parameter maps in a dict to template space.

    Parameters
    ----------
    maps : dict {name: np.ndarray(x,y,z)}
        Parameter maps to warp (e.g. from DCEResult.maps).
    spacing, origin : tuples
        Spatial metadata for building ANTsImage from arrays.
    transform : str or list of str
        Pre-computed transform from register_to_template.
    reference : str
        Template reference image.
    outdir : str
    subject_id : str

    Returns
    -------
    dict {map_name: output_path}
    """
    import tempfile
    os.makedirs(outdir, exist_ok=True)
    out_paths = {}

    with tempfile.TemporaryDirectory() as tmp:
        for name, arr in maps.items():
            # Write temporary NIfTI
            tmp_path = str(Path(tmp) / f"{name}.nii.gz")
            to_ants(arr.astype(np.float32), spacing, origin).to_file(tmp_path)
            out_path = apply_transform(
                tmp_path, transform, reference, outdir,
                subject_id=subject_id, suffix=f"_{name}",
            )
            out_paths[name] = out_path

    return out_paths


# ============================================================================
# Species-aware template registration
# ============================================================================

# Known template download information (for documentation / guidance)
SPECIES_TEMPLATE_INFO = {
    "human": {
        "name":      "MNI152 NLin2009cAsym",
        "space":     "MNI152",
        "url":       "https://www.bic.mni.mcgill.ca/ServicesAtlases/ICBM152NLin2009",
        "res_mm":    1.0,
        "notes":     "Standard human template. Part of FSL/fMRIPrep distributions.",
    },
    "nhp": {
        "name":      "NMT v2.0 symmetric",
        "space":     "NMT2",
        "url":       "https://afni.nimh.nih.gov/NMT",
        "res_mm":    0.5,
        "notes":     (
            "Download from AFNI.nimh.nih.gov. "
            "Primary atlas: D99 v2.0 (Saleem & Logothetis 2012). "
            "Hierarchical atlas: CHARM v1 (Jung et al. 2021). "
            "SARM subcortical atlas also available."
        ),
    },
    "rodent_rat": {
        "name":      "Waxholm Space Rat Brain v4",
        "space":     "Waxholm",
        "url":       "https://www.nitrc.org/projects/whs-sd-atlas",
        "res_mm":    0.039,
        "notes":     (
            "39 µm isotropic, acquired at 9.4T ex-vivo. "
            "76 anatomical brain regions. "
            "Download the NIfTI version from NITRC."
        ),
    },
    "rodent_mouse": {
        "name":      "DSURQE Mouse Brain Atlas (40 µm)",
        "space":     "DSURQE",
        "url":       "https://wiki.mouseimaging.ca",
        "res_mm":    0.040,
        "notes":     (
            "40 µm isotropic. 582 regions from Allen CCFv3. "
            "Recommended for multi-site mouse studies. "
            "Allen Mouse Brain Atlas CCFv3 (25 µm) is an alternative "
            "for higher-resolution data."
        ),
    },
    "rodent_mouse_allen": {
        "name":      "Allen Mouse Brain CCFv3 (25 µm)",
        "space":     "AllenCCFv3",
        "url":       "https://atlas.brain-map.org",
        "res_mm":    0.025,
        "notes":     (
            "25 µm isotropic. 800+ regions hierarchically organised. "
            "Gold standard for mouse connectivity and gene expression studies."
        ),
    },
}


def register_to_species_template(
    moving_image:        str,
    template:            str,
    outdir:              str,
    species:             str  = "human",
    subject_id:          str  = "sub",
    type_of_transform:   str  = "SyN",
    moving_mask:         str | None = None,
    verbose:             bool = False,
) -> dict:
    """
    Register a subject image to a species-appropriate standard template.

    A thin wrapper around register_to_template() that:
      1. Sets the BIDS space label from the species.
      2. Prints template download guidance if the template file doesn't exist.
      3. Records species provenance in the JSON sidecar.

    Supported species and their canonical templates
    ------------------------------------------------
    'human'        → MNI152NLin2009cAsym (space label: MNI152)
    'nhp'          → NMT v2.0 symmetric  (space label: NMT2)
    'rodent_rat'   → Waxholm Space v4    (space label: Waxholm)
    'rodent_mouse' → DSURQE 40µm        (space label: DSURQE)

    Parameters
    ----------
    moving_image : str
        Subject image to register.
    template : str
        Path to the downloaded species template NIfTI.
    outdir : str
    species : str
        Species key (see above).
    subject_id : str
    type_of_transform : str
        ANTs transform type.  'SyN' for full non-linear normalisation;
        'Affine' for linear-only (faster, less accurate for small brains).
    moving_mask : str or None
        Brain mask for the moving image.  Strongly recommended for NHP and
        rodent where skull-stripping quality directly affects SyN accuracy.
    verbose : bool

    Returns
    -------
    dict — same as register_to_template() plus 'species' and 'template_info' keys.
    """
    import os
    if not os.path.exists(template):
        info = SPECIES_TEMPLATE_INFO.get(species, {})
        raise FileNotFoundError(
            f"Template not found: {template}\n"
            f"Template name: {info.get('name', 'unknown')}\n"
            f"Download from: {info.get('url', 'see species_params.SPECIES_TEMPLATES')}\n"
            f"Notes: {info.get('notes', '')}"
        )

    # Derive BIDS space label from species
    space_labels = {
        "human":          "MNI152",
        "nhp":            "NMT2",
        "rodent_rat":     "Waxholm",
        "rodent_mouse":   "DSURQE",
        "rodent_mouse_allen": "AllenCCFv3",
    }
    space_label = space_labels.get(species, species)

    logger.info(f"[registration] Species={species} → {space_label} template")
    result = register_to_template(
        moving_image       = moving_image,
        template           = template,
        outdir             = outdir,
        subject_id         = subject_id,
        space_label        = space_label,
        type_of_transform  = type_of_transform,
        moving_mask        = moving_mask,
        verbose            = verbose,
    )
    result["species"]       = species
    result["template_info"] = SPECIES_TEMPLATE_INFO.get(species, {})
    return result


def extract_atlas_rois_species(
    param_map:    str | np.ndarray,
    atlas:        str | np.ndarray,
    species:      str,
    stat:         str = "mean",
    atlas_labels: dict | None = None,
) -> dict:
    """
    Extract atlas ROI statistics with species-specific label name lookup.

    Extends extract_atlas_rois() by providing built-in label name
    suggestions for the canonical atlases of each species, so you
    don't need to maintain a separate label dict for common use cases.

    Built-in label sets
    -------------------
    'human'        → None (use DKT/HOA from segmentation_ml.py directly)
    'nhp'          → Partial D99 major region names (30 entries)
    'rodent_rat'   → Key Waxholm regions (20 entries)
    'rodent_mouse' → Key DSURQE / Allen regions (20 entries)

    Parameters
    ----------
    param_map : str or np.ndarray
        Parameter map to extract from (NIfTI path or array).
    atlas : str or np.ndarray
        Atlas label image (NIfTI path or array).
    species : str
    stat : str
        'mean', 'median', 'std', 'p05', 'p95'.
    atlas_labels : dict or None
        Custom {integer: name} label dict.  If None, the built-in partial
        label set for this species is used.

    Returns
    -------
    dict {roi_name: float}
    """
    if atlas_labels is None:
        atlas_labels = _get_builtin_labels(species)

    return extract_atlas_rois(param_map, atlas, atlas_labels, stat)


def _get_builtin_labels(species: str) -> dict | None:
    """Return built-in partial atlas labels for a species."""

    # D99 v2.0 major cortical and subcortical areas (partial — top 30)
    NHP_D99_LABELS = {
        1: "A1_primary_auditory",
        2: "A2_belt_auditory",
        3: "V1_primary_visual",
        4: "V2_secondary_visual",
        5: "MT_middle_temporal",
        6: "MST_medial_superior_temporal",
        7: "LIP_lateral_intraparietal",
        8: "MIP_medial_intraparietal",
        9: "AIP_anterior_intraparietal",
        10: "7a_posterior_parietal",
        11: "PF_inferior_parietal",
        12: "PG_inferior_parietal",
        13: "F1_primary_motor",
        14: "F2_premotor",
        15: "F4_ventral_premotor",
        16: "F5_premotor",
        17: "46_dlPFC",
        18: "12_orbital_PFC",
        19: "13_orbital_PFC",
        20: "TE_inferotemporal",
        21: "TEO_occipitotemporal",
        22: "TH_temporal_pole",
        23: "STS_superior_temporal_sulcus",
        24: "Cd_caudate",
        25: "Pu_putamen",
        26: "GP_globus_pallidus",
        27: "Th_thalamus",
        28: "Amy_amygdala",
        29: "Hipp_hippocampus",
        30: "OB_olfactory_bulb",
    }

    # Waxholm Space rat brain key regions (partial)
    RAT_WAXHOLM_LABELS = {
        1:  "neocortex",
        2:  "hippocampal_formation",
        3:  "amygdala",
        4:  "striatum",
        5:  "pallidum",
        6:  "thalamus",
        7:  "hypothalamus",
        8:  "midbrain",
        9:  "pons",
        10: "medulla",
        11: "cerebellum",
        12: "olfactory_areas",
        13: "corpus_callosum",
        14: "lateral_ventricle",
        15: "third_ventricle",
        16: "fourth_ventricle",
        17: "brainstem",
        18: "cortex_motor",
        19: "cortex_somatosensory",
        20: "cortex_visual",
    }

    # DSURQE mouse key regions (partial)
    MOUSE_DSURQE_LABELS = {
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
        18: "anterior_cingulate",
        19: "motor_cortex",
        20: "visual_cortex",
    }

    mapping = {
        "human":        None,
        "nhp":          NHP_D99_LABELS,
        "rodent_rat":   RAT_WAXHOLM_LABELS,
        "rodent_mouse": MOUSE_DSURQE_LABELS,
    }
    return mapping.get(species)
