"""
ASL Mapping — Arterial Spin Labeling
=====================================
Cerebral blood flow (CBF) mapping from pulsed (PASL) and pseudo-continuous
(pCASL) ASL acquisitions using the Buxton general kinetic model.

Models
------
  Tag    | Acquisition  | Key output
  -------|--------------|------------------------------------------
  pasl   | PASL         | CBF (mL/100g/min), ATT (s)
  pcasl  | pCASL        | CBF (mL/100g/min), ATT (s)
  multi  | Multi-TI     | CBF + arterial transit time (ATT) map

Signal model (Buxton et al. 1998, Alsop et al. 2015)
------------------------------------------------------
For pCASL at a single post-label delay (PLD):

    ΔM(t) = 2 * M0b * CBF * α * T1b * exp(-PLD/T1b)
            * (1 - exp(-τ/T1b))

where α = labelling efficiency, τ = label duration, T1b = blood T1.

For multi-TI acquisitions the ATT can be estimated simultaneously.

References
----------
Buxton RB et al. (1998). A general kinetic model for quantitative perfusion
imaging with arterial spin labeling. Magn Reson Med 40(3):383-396.

Alsop DC et al. (2015). Recommended implementation of arterial spin-labeled
perfusion MRI for clinical applications. Magn Reson Med 73(1):102-116.

Quick start
-----------
    from mri_suite.mapping.perfusion.asl_mapping import calculate_cbf

    out = calculate_cbf(
        "sub01_ASL.nii.gz",
        model       = "pcasl",
        acq_params  = {
            "pld_s":    1.8,
            "tau_s":    1.8,
            "m0_image": "sub01_M0.nii.gz",
        },
        outdir = "./asl_maps/",
    )
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

# ============================================================================
# Physical constants (Alsop et al. 2015 consensus values — HUMAN 3T DEFAULTS)
# ============================================================================
# These are the module-level defaults used when acq_params does not supply
# explicit values.  They are correct for human brain MRI at 3T.
#
# For NHP or rodent studies, always supply species-appropriate values via
# acq_params.  The easiest way:
#
#   from mri_suite.core.species_params import get_asl_constants
#   c = get_asl_constants("nhp", field_T=3.0)
#   out = calculate_cbf(image, acq_params={
#       "t1b_s": c["t1b_s"], "alpha": c["alpha"],
#       "m0_image": ..., "pld_s": ..., "tau_s": ...,
#   }, cbf_max=c["cbf_max"])
#
# Key species differences:
#   NHP (macaque, 3T):  T1_BLOOD_S=1.40 s, CBF_MAX=250
#   Rodent (9.4T):      T1_BLOOD_S=1.45 s, ALPHA_PCASL=0.65, CBF_MAX=500
__all__ = [
    "calculate_cbf",
    "T1_BLOOD_S",
    "LAMBDA",
    "ALPHA_PCASL",
    "ALPHA_PASL",
]

# Blood T1 default: import the human 3T value from species_params so
# this module stays in sync with the central constant table.
# Callers should override via acq_params['t1b_s'] for other species/fields.
from mri_suite.core.fitting import warn_failed_fits
from mri_suite.core.io import load_ants, save_nifti
from mri_suite.core.parallel import map_voxels
from mri_suite.core.species_params import ASL_CONSTANTS as _ASL_CONSTANTS

logger = logging.getLogger(__name__)

T1_BLOOD_S = _ASL_CONSTANTS["human"]["T1_BLOOD_S"][3.0]  # 1.65 s at 3T (Alsop 2015)
LAMBDA = 0.9  # mL/g blood-brain partition coefficient (species-conserved)
ALPHA_PCASL = 0.85  # labelling efficiency for pCASL, human/NHP at 3T
ALPHA_PASL = 0.98  # labelling efficiency for PASL (PICORE/Q2TIPS)


# ============================================================================
# I/O helpers
# ============================================================================


def _load_image(path: str):
    return load_ants(path, dtype=None)


def _load_json(path: str) -> dict:
    stem = Path(path).name.split(".")[0]
    jp = Path(path).parent / f"{stem}.json"
    return json.loads(jp.read_text()) if jp.exists() else {}


def _save_nifti(arr, spacing, origin, out_path, base_json, overrides) -> None:
    """Write float32 NIfTI (spacing, origin and orientation) + JSON sidecar."""
    save_nifti(arr, out_path, spacing=spacing, origin=origin, sidecar={**base_json, **overrides})


def _out(outdir, img_path, suffix):
    stem = img_path.name.split(".")[0]
    ext = "." + ".".join(img_path.name.split(".")[1:])
    return Path(outdir) / f"{stem}-asl{suffix}{ext}"


# ============================================================================
# Single-PLD pCASL / PASL quantification
# ============================================================================


def _quantify_single_pld(
    delta_m: np.ndarray,
    m0: np.ndarray,
    pld_s: float,
    tau_s: float,
    t1b_s: float,
    alpha: float,
    lam: float,
) -> np.ndarray:
    """
    Quantify CBF from a single-PLD difference image using the simplified
    Buxton model (Alsop et al. 2015 Eq. 1).

        CBF = 6000 * lambda * ΔM * exp(PLD/T1b)
              / (2 * alpha * T1b * M0 * (1 - exp(-tau/T1b)))

    Factor 6000 converts from mL/g/s to mL/100g/min.

    Parameters
    ----------
    delta_m : np.ndarray, shape (N_voxels,)
        Label-control difference signal (ΔM = M_control - M_label).
    m0 : np.ndarray, shape (N_voxels,)
        Equilibrium magnetisation image (proton density reference).
    pld_s, tau_s : float
        Post-label delay and label duration in seconds.
    t1b_s, alpha, lam : float
        Blood T1, labelling efficiency, partition coefficient.

    Returns
    -------
    cbf : np.ndarray, shape (N_voxels,)
        CBF in mL/100g/min.
    """
    denom = 2.0 * alpha * t1b_s * m0 * (1.0 - np.exp(-tau_s / t1b_s))
    with np.errstate(divide="ignore", invalid="ignore"):
        cbf = (
            6000.0
            * lam
            * delta_m
            * np.exp(pld_s / t1b_s)
            / np.where(np.abs(denom) > 1e-12, denom, np.nan)
        )
    return cbf


# ============================================================================
# Multi-TI model (simultaneous CBF + ATT)
# ============================================================================


def _pcasl_signal(ti_s, cbf_ml100gmin, att_s, tau_s, t1b_s, alpha, m0, lam):
    """
    pCASL label-control difference signal at inflow time ti_s.
    cbf in mL/100g/min → convert to mL/g/s for the formula.
    """
    cbf_mlgs = cbf_ml100gmin / 6000.0  # mL/g/s
    # Arrival phase: label not yet arrived
    arrived = ti_s > att_s
    # Duration in tissue: how long the label has been present
    t_in_tissue = np.minimum(ti_s - att_s, tau_s)
    t_in_tissue = np.where(arrived, t_in_tissue, 0.0)

    dm = (
        2.0
        * m0
        * alpha
        * cbf_mlgs
        * t1b_s
        / lam
        * np.exp(-att_s / t1b_s)
        * np.exp(-(ti_s - att_s - t_in_tissue) / t1b_s)
        * (1.0 - np.exp(-t_in_tissue / t1b_s))
    )
    return np.where(arrived, dm, 0.0)


def _fit_multi_ti_pixel(ti_s, delta_m, m0_val, tau_s, t1b_s, alpha, lam):
    """Fit CBF and ATT simultaneously from multi-TI ΔM curve."""
    if m0_val <= 0 or np.all(delta_m == 0):
        return 0.0, 0.0

    def _model(ti, cbf, att):
        return _pcasl_signal(ti, cbf, att, tau_s, t1b_s, alpha, m0_val, lam)

    try:
        popt, _ = curve_fit(
            _model,
            ti_s,
            delta_m,
            p0=[60.0, 1.0],
            bounds=([0.0, 0.0], [300.0, 4.0]),
            maxfev=3000,
        )
        return float(popt[0]), float(popt[1])
    except (RuntimeError, ValueError):
        return 0.0, 0.0


def _fit_multi_ti_row(ti_s, tau_s, t1b_s, alpha, lam, row):
    """``row`` = the voxel's ΔM curve followed by its M0."""
    return _fit_multi_ti_pixel(ti_s, row[:-1], float(row[-1]), tau_s, t1b_s, alpha, lam)


# ============================================================================
# Public API
# ============================================================================


def calculate_cbf(
    asl_image: str,
    model: str = "pcasl",
    acq_params: dict | None = None,
    outdir: str = "./",
    mask: np.ndarray | None = None,
    cbf_max: float = 300.0,
    n_jobs: int | None = None,
) -> dict:
    """
    Quantify cerebral blood flow from an ASL difference image.

    Parameters
    ----------
    asl_image : str
        Path to 4-D NIfTI.
        For single-PLD: shape (x, y, z, 1) or (x, y, z) ΔM image.
        For multi-TI:   shape (x, y, z, N_TI) ΔM volumes.
    model : str
        'pcasl'  — single-PLD pCASL (Alsop 2015)
        'pasl'   — single-PLD PASL  (PICORE/Q2TIPS)
        'multi'  — multi-TI with ATT mapping (pCASL label model)
    acq_params : dict
        Required keys vary by model:

        pcasl / pasl:
            pld_s    : float   Post-label delay (s)
            tau_s    : float   Label duration (s)
            m0_image : str     Path to equilibrium M0 NIfTI

        multi:
            ti_s     : list    Inflow times (s) — length must match 4th dim
            tau_s    : float   Label duration (s)
            m0_image : str     Path to M0 NIfTI

        Optional for all:
            t1b_s    : float   Blood T1 (s). Default: 1.65 (3T)
            alpha    : float   Labelling efficiency. Default: model-specific
            lambda_  : float   Partition coefficient. Default: 0.9
    outdir : str
        Output directory.
    mask : np.ndarray or None
        Boolean (x, y, z) mask.  Defaults to M0 > 0.
    cbf_max : float
        Upper clipping limit for CBF (mL/100g/min).  Default 300.
    n_jobs : int or None
        Worker processes for the multi-TI voxel fits (default:
        ``MRI_SUITE_N_JOBS`` or all cores; ``1`` = serial).  Results do not
        depend on it.

    Returns
    -------
    dict with keys:
        'cbf'     : (x, y, z) CBF map (mL/100g/min)
        'att'     : (x, y, z) ATT map (s)  — only for 'multi' model
        'cbf_msk' : (x, y, z) quality mask
        'model'   : model tag used
        'im'      : raw image array
    """
    if acq_params is None:
        acq_params = {}
    os.makedirs(outdir, exist_ok=True)
    model = model.lower()

    img_path = Path(asl_image)
    im, im_arr, spacing3, origin3 = _load_image(asl_image)
    base_json = _load_json(asl_image)

    # Load M0 reference image
    m0_path = acq_params.get("m0_image")
    if m0_path is None:
        raise ValueError("acq_params must include 'm0_image' path.")
    _, m0_arr, _, _ = _load_image(m0_path)
    m0_flat = m0_arr.ravel()

    # Acquisition parameters
    t1b = float(acq_params.get("t1b_s", T1_BLOOD_S))
    lam = float(acq_params.get("lambda_", LAMBDA))
    tau = float(acq_params.get("tau_s", 1.8))
    alpha_default = ALPHA_PCASL if model in ("pcasl", "multi") else ALPHA_PASL
    alpha = float(acq_params.get("alpha", alpha_default))

    # Warn if user appears to be using defaults without explicitly overriding.
    # This catches the common error of running rodent/NHP data with human defaults.
    if "t1b_s" not in acq_params:
        warnings.warn(
            "asl_mapping: using default t1b_s=1.65 s (human 3T, stacklevel=2). "
            "For NHP use t1b_s≈1.40 s; for rodent at 9.4T use t1b_s≈1.45 s. "
            "Pass t1b_s in acq_params or use species_params.get_asl_constants().",
            UserWarning,
            stacklevel=2,
        )

    # Spatial shape
    spatial_shape = im_arr.shape[:3]
    N = int(np.prod(spatial_shape))

    if mask is None:
        mask = m0_arr > 0
    mask_flat = mask.ravel()

    cbf_flat = np.zeros(N, dtype=np.float32)
    att_flat = np.zeros(N, dtype=np.float32)

    # ── Single-PLD (pcasl / pasl) ───────────────────────────────────────────
    if model in ("pcasl", "pasl"):
        pld = float(acq_params.get("pld_s", 1.8))

        # ΔM is either the 4-D last volume or the 3-D image itself
        if im_arr.ndim == 4:
            dm_flat = im_arr[..., -1].ravel()
        else:
            dm_flat = im_arr.ravel()

        cbf_vals = _quantify_single_pld(
            dm_flat[mask_flat],
            m0_flat[mask_flat],
            pld,
            tau,
            t1b,
            alpha,
            lam,
        )
        cbf_flat[mask_flat] = cbf_vals.astype(np.float32)

    # ── Multi-TI ─────────────────────────────────────────────────────────────
    elif model == "multi":
        ti_s = np.asarray(acq_params.get("ti_s"), dtype=float)
        assert im_arr.ndim == 4 and im_arr.shape[3] == len(ti_s), (
            "4th dimension of asl_image must match len(ti_s)"
        )
        voxels = np.where(mask_flat)[0]
        logger.info(f"[ASL-multi] Fitting {len(voxels):,} voxels …")
        rows = np.concatenate(
            [
                im_arr.reshape(N, -1)[voxels].astype(float),
                np.asarray(m0_flat[voxels], float)[:, None],
            ],
            axis=1,
        )
        fits = np.asarray(
            map_voxels(
                _fit_multi_ti_row,
                rows,
                before=(ti_s, tau, t1b, alpha, lam),
                n_jobs=n_jobs,
                label="ASL-multi",
            ),
            dtype=float,
        ).reshape(-1, 2)
        cbf_flat[voxels], att_flat[voxels] = fits.T
        # voxels without M0 or without any signal are not fitted, so not counted
        fitted = (rows[:, -1] > 0) & np.any(rows[:, :-1] != 0, axis=1)
        warn_failed_fits(
            logger,
            "Multi-TI ASL fit",
            np.all(fits[fitted] == 0, axis=1),
            "CBF and ATT are 0 there",
        )
    else:
        raise ValueError(f"Unknown ASL model '{model}'. Choose from: pcasl, pasl, multi.")

    # Clip and reshape
    cbf_flat = np.clip(cbf_flat, 0.0, cbf_max)
    cbf_flat[~mask_flat] = 0.0
    cbf_map = cbf_flat.reshape(spatial_shape)
    att_map = att_flat.reshape(spatial_shape)
    cbf_msk = ((cbf_map == 0.0) | (cbf_map >= cbf_max)).astype(np.float32)

    # Save
    base_uid = base_json.get("SeriesInstanceUID", "")
    base_sop = base_json.get("SOPInstanceUID", "")
    base_desc = base_json.get("SeriesDescription", "ASL")

    outputs = [
        (cbf_map, "-cbf", 1, f"{base_desc} [CBF mL/100g/min]", "mL/100g/min"),
        (cbf_msk, "-cbf_msk", 2, f"{base_desc} [CBF mask]", "UNK"),
    ]
    if model == "multi":
        outputs.append((att_map, "-att", 3, f"{base_desc} [ATT s]", "s"))

    for arr, suffix, n, desc, units in outputs:
        _save_nifti(
            arr,
            spacing3,
            origin3,
            _out(outdir, img_path, suffix),
            base_json,
            {
                "SeriesInstanceUID": f"{base_uid}.{n}",
                "SOPInstanceUID": f"{base_sop}.{n}",
                "Units": units,
                "SeriesDescription": desc,
            },
        )

    logger.info(
        f"[ASL] Done. CBF range: [{cbf_map[mask].min():.1f}, {cbf_map[mask].max():.1f}] mL/100g/min"
    )

    return {
        "cbf": cbf_map,
        "att": att_map,
        "cbf_msk": cbf_msk,
        "model": model,
        "im": im_arr,
    }
