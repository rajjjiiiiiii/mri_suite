"""
qsm_mapping.py — Quantitative Susceptibility Mapping
=====================================================
Generates quantitative susceptibility maps (χ, in ppm) from multi-echo
GRE phase data.

Clinical and research applications
------------------------------------
  Iron quantification   — basal ganglia, substantia nigra (neurodegeneration)
  Myelin imaging        — diamagnetic susceptibility of myelin sheaths
  Calcification         — hypointense on T2* but distinguishable via sign of χ
  Venous oxygen         — SvO2 from venous blood χ (deoxyhaemoglobin)
  ARIA-H monitoring     — complement to SWI for microhemorrhage characterisation

Pipeline
--------
  1. Phase unwrapping       — spatial Laplacian method (no external tools)
  2. Background removal     — projection onto dipole fields (PDF / LBV-lite)
  3. Dipole inversion       — thresholded k-space division (TKD)
                               or truncated SVD (optional)

All intermediate steps are returned in the output dict for inspection.

References
----------
Schofield MA & Zhu Y (2003). Fast phase unwrapping algorithm for
interferometric applications. Opt Lett 28(14):1194-1196.

Liu T et al. (2011). A novel background field removal method for MRI using
projection onto dipole fields. NMR Biomed 24(9):1129-1136.

Shmueli K et al. (2009). Magnetic susceptibility mapping of brain tissue in
vivo using MRI phase data. MRM 62(6):1510-1522.

Robinson SD et al. (2017). An illustrated comparison of processing methods
for MR phase imaging and QSM. J Magn Reson Imaging 42(1):7-27.
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.fft import fftfreq, fftn, ifftn

from mri_suite.core.io import load_ants, save_nifti

logger = logging.getLogger(__name__)

__all__ = [
    "calculate_qsm",
    "unwrap_phase",
    "remove_background",
    "dipole_inversion",
    "qsm_stats",
]


# ============================================================================
# I/O helpers
# ============================================================================


def _load(path: str):
    """Load NIfTI; return (image, array_float32, spacing, origin, json_meta)."""
    im, arr, sp, or_ = load_ants(path)
    jp = Path(path).with_suffix("").with_suffix(".json")
    meta = json.loads(jp.read_text()) if jp.exists() else {}
    return im, arr, sp, or_, meta


def _save(arr, sp, or_, path, meta=None):
    """Write float32 NIfTI (spacing, origin and orientation) + JSON sidecar."""
    save_nifti(arr, path, spacing=sp, origin=or_, sidecar=meta or {})
    return str(path)


def _out(outdir, src, tag):
    p = Path(src)
    stem = p.name.split(".")[0]
    ext = "." + ".".join(p.name.split(".")[1:])
    return str(Path(outdir) / f"{stem}_{tag}{ext}")


# ============================================================================
# 1. Phase unwrapping (Laplacian method)
# ============================================================================


def unwrap_phase(
    phase: np.ndarray,
    mask: np.ndarray | None = None,
    voxel_size: tuple = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """
    Laplacian phase unwrapping (Schofield & Zhu 2003).

    Thin wrapper around :func:`mri_suite.preprocessing.spatial.unwrap_phase`
    (cosine-transform Poisson solver, congruent output).  Before 3.3 this
    function took the Laplacian of the wrapped phase directly, which returned
    the wrapped phase unchanged; QSM results from earlier versions were not
    unwrapped.

    Parameters
    ----------
    phase      : np.ndarray (x, y, z)   Wrapped phase in radians.
    mask       : np.ndarray or None      Boolean brain mask; the output is 0
                 outside it.
    voxel_size : tuple (dx, dy, dz)     Unused (the unwrapping is in voxel
                 units); kept for compatibility.

    Returns
    -------
    unwrapped : np.ndarray (x, y, z)   Unwrapped phase in radians (float32).
    """
    from mri_suite.preprocessing.spatial import unwrap_phase as _unwrap

    return _unwrap(phase, mask=mask)


# ============================================================================
# 2. Background field removal (PDF-lite)
# ============================================================================


def remove_background(
    phase_unwrapped: np.ndarray,
    mask: np.ndarray,
    voxel_size: tuple = (1.0, 1.0, 1.0),
    iterations: int = 50,
) -> np.ndarray:
    """
    Remove background magnetic field contributions via iterative smoothing.

    This is a simplified projection-onto-dipole-fields (PDF-lite) approach:
    background fields (from air-tissue interfaces, imperfect shimming) are
    spatially smooth relative to local tissue susceptibility sources.  The
    background is estimated by low-pass filtering and subtracted.

    For production QSM with high accuracy requirements, FSL's PRELUDE or
    the full PDF/LBV implementation (MEDI toolbox) is recommended.

    Parameters
    ----------
    phase_unwrapped : np.ndarray (x, y, z)
        Unwrapped local + background phase (rad).
    mask            : np.ndarray   Boolean brain mask.
    voxel_size      : tuple (mm)   Voxel dimensions.
    iterations      : int          Gaussian smoothing iterations for background
                      estimation.  More iterations → smoother background.

    Returns
    -------
    local_phase : np.ndarray (x, y, z)
        Background-removed phase (rad) — local susceptibility field only.
    """
    # Estimate background as a heavily smoothed version of the unwrapped phase
    sigma_vox = 10.0 / np.mean(voxel_size)  # ~10 mm smoothing
    background = ndimage.gaussian_filter(phase_unwrapped * mask, sigma=sigma_vox)
    # Iteratively refine by re-smoothing residual inside mask
    local = (phase_unwrapped - background) * mask
    for _ in range(max(1, iterations // 10)):
        bg_update = ndimage.gaussian_filter(local * mask, sigma=sigma_vox / 2.0)
        local = (local - bg_update) * mask

    return local.astype(np.float32)


# ============================================================================
# 3. Dipole inversion — TKD
# ============================================================================


def _radians_per_ppm(echo_time_ms: float, larmor_hz: float) -> float:
    """Phase (rad) built up by a 1 ppm field offset at the echo time."""
    if not (np.isfinite(echo_time_ms) and echo_time_ms > 0):
        raise ValueError(f"echo_time_ms must be a positive number, got {echo_time_ms}")
    if not (np.isfinite(larmor_hz) and larmor_hz > 0):
        raise ValueError(f"the Larmor frequency must be a positive number, got {larmor_hz} Hz")
    return 2.0 * np.pi * larmor_hz * (echo_time_ms * 1e-3) * 1e-6


def dipole_inversion(
    local_phase: np.ndarray,
    mask: np.ndarray,
    b0_direction: tuple = (0.0, 0.0, 1.0),
    voxel_size: tuple = (1.0, 1.0, 1.0),
    larmor_hz: float = 127.74e6,
    tkd_threshold: float = 0.15,
    echo_time_ms: float | None = None,
) -> np.ndarray:
    """
    Invert the dipole kernel to obtain susceptibility (χ) in ppm.

    The relationship between local phase φ_local and susceptibility χ is:

        φ_local(r) = 2π · f_L · TE · 1e-6 · (d ⊛ χ)(r)

    with f_L the Larmor frequency (Hz), TE the echo time (s), χ in ppm, and d
    the dipole kernel, in k-space:

        D(k) = 1/3 - k_z² / |k|²

    Inversion is ill-posed because D(k) = 0 on the magic-angle cone.
    Thresholded k-space division (TKD, Shmueli 2009) regularises this:

        χ(k) = ΔB(k) / D(k), with |D(k)| raised to at least the threshold

    where ΔB = φ_local / (2π · f_L · TE · 1e-6) is the relative field in ppm.

    Parameters
    ----------
    local_phase   : np.ndarray (x, y, z)   Background-removed phase (rad), or
                    the relative field ΔB/B0 in ppm when ``echo_time_ms`` is
                    None.  Phase must increase with field (a paramagnetic
                    source is then positive); negate it for the other sign
                    convention.
    mask          : np.ndarray              Brain mask.
    b0_direction  : tuple (3,)             Unit vector of B0 field direction.
                    (0,0,1) = axial (z = B0).
    voxel_size    : tuple (mm)             Voxel dimensions (dx, dy, dz).
    larmor_hz     : float                  ¹H Larmor frequency (Hz).
                    127.74e6 for 3T, 297.2e6 for 7T.  Used only with
                    ``echo_time_ms``.
    tkd_threshold : float                  TKD regularisation threshold
                    (fraction of max D).  Default 0.15.
                    Smaller → sharper but more streaking; larger → smoother.
    echo_time_ms  : float or None          Echo time (ms) of the phase.  None
                    means ``local_phase`` is already a field in ppm, and no
                    conversion is made; a phase in radians passed without it
                    does not give ppm, so a ``UserWarning`` is issued.

    Returns
    -------
    chi_ppm : np.ndarray (x, y, z)   Susceptibility map (ppm).
    """
    if echo_time_ms is None:
        warnings.warn(
            "dipole_inversion: no echo_time_ms given, so the input is taken as a field in ppm. "
            "For a phase in radians pass echo_time_ms, or the result is not in ppm.",
            UserWarning,
            stacklevel=2,
        )
        field_ppm = local_phase
    else:
        field_ppm = local_phase / _radians_per_ppm(echo_time_ms, larmor_hz)

    shape = local_phase.shape
    vox = np.asarray(voxel_size, dtype=float)
    bhat = np.asarray(b0_direction, dtype=float)
    bhat = bhat / np.linalg.norm(bhat)

    # k-space coordinates
    kx = fftfreq(shape[0], d=vox[0])
    ky = fftfreq(shape[1], d=vox[1])
    kz = fftfreq(shape[2], d=vox[2])
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    K2 = KX**2 + KY**2 + KZ**2
    K2[0, 0, 0] = 1.0  # avoid DC divide

    # Projection along B0 direction
    KB = KX * bhat[0] + KY * bhat[1] + KZ * bhat[2]
    D = 1.0 / 3.0 - (KB**2) / K2
    D[0, 0, 0] = 1.0 / 3.0

    # TKD: threshold the kernel
    D_tkd = np.where(np.abs(D) >= tkd_threshold, D, np.sign(D + 1e-30) * tkd_threshold)

    # Invert: χ(k) = ΔB(k) / D_tkd(k), both in ppm
    chi_k = fftn(field_ppm * mask) / D_tkd
    chi_ppm = np.real(ifftn(chi_k)) * mask

    logger.info(
        f"[QSM] TKD threshold={tkd_threshold}  "
        f"χ range [{chi_ppm[mask].min():.3f}, {chi_ppm[mask].max():.3f}] ppm"
    )

    return chi_ppm.astype(np.float32)


# ============================================================================
# 4. Complete pipeline
# ============================================================================


def calculate_qsm(
    phase_image: str,
    echo_time_ms: float,
    field_T: float = 3.0,
    mask: str | None = None,
    mag_image: str | None = None,
    b0_direction: tuple = (0.0, 0.0, 1.0),
    tkd_threshold: float = 0.15,
    smooth_mm: float = 0.0,
    outdir: str = "./",
) -> dict:
    """
    Full QSM pipeline: unwrap → background removal → dipole inversion.

    Accepts a single-echo or mean-phase image.  For multi-echo data, combine
    the unwrapped echoes before calling this function (e.g. with weights
    TE · exp(-TE/T2star)) and pass the mean echo time under the same weights.

    χ is in ppm, but the simplified background removal also takes out part of
    the tissue signal, more for larger structures: a simulated 0.100 ppm sphere
    reads about 0.10 at 3 mm radius, 0.06 at 5 mm and 0.02 at 8 mm.  For
    absolute values, remove the background with a dedicated tool (PDF, LBV or
    V-SHARP) and call :func:`dipole_inversion` on the result.

    Parameters
    ----------
    phase_image   : str    Wrapped or unwrapped phase NIfTI (radians, [-π, +π]).
    echo_time_ms  : float  Echo time (ms) used to acquire the phase.  Scales χ.
    field_T       : float  B0 field strength (T).  Scales χ.
    mask          : str or None  Brain mask NIfTI.  Auto-generated if not provided.
    mag_image     : str or None  Magnitude image for SNR-based masking.
    b0_direction  : tuple (3,)  Unit vector of B0 in image space.  (0,0,1) = axial.
    tkd_threshold : float  TKD regularisation strength.
    smooth_mm     : float  Optional Gaussian smoothing of the final χ map (mm FWHM).
    outdir        : str

    Returns
    -------
    dict with keys:
        'chi_ppm'         : np.ndarray   Susceptibility map (ppm)
        'phase_unwrapped' : np.ndarray   Unwrapped phase (rad)
        'local_phase'     : np.ndarray   Background-removed phase (rad)
        'chi_path'        : str          Path to written QSM NIfTI
    """
    larmor_hz = field_T * 42.577e6  # ¹H gyromagnetic ratio 42.577 MHz/T
    _radians_per_ppm(echo_time_ms, larmor_hz)  # reject bad values before any work

    os.makedirs(outdir, exist_ok=True)
    _, ph_arr, sp, or_, meta = _load(phase_image)

    # Brain mask
    if mask is not None:
        _, mask_arr, _, _, _ = _load(mask)
        brain = mask_arr.astype(bool)
    elif mag_image is not None:
        _, mag_arr, _, _, _ = _load(mag_image)
        from mri_suite.mapping.fieldmaps.b0_mapping import _make_mask as _b0_mask

        brain = _b0_mask(mag_arr)
    else:
        brain = ph_arr != 0

    logger.info("[QSM] Phase unwrapping …")
    ph_unwrapped = unwrap_phase(ph_arr, mask=brain, voxel_size=sp)

    logger.info("[QSM] Background removal …")
    local_ph = remove_background(ph_unwrapped, brain, voxel_size=sp)

    logger.info(f"[QSM] Dipole inversion (TKD threshold={tkd_threshold}) …")
    chi = dipole_inversion(
        local_ph,
        brain,
        b0_direction=b0_direction,
        voxel_size=sp,
        larmor_hz=larmor_hz,
        tkd_threshold=tkd_threshold,
        echo_time_ms=echo_time_ms,
    )

    if smooth_mm > 0:
        sigma = smooth_mm / (2.355 * np.mean(sp))
        chi = ndimage.gaussian_filter(chi, sigma=sigma) * brain

    out_chi = _out(outdir, phase_image, "QSM_ppm")
    out_unw = _out(outdir, phase_image, "phase_unwrapped")
    out_loc = _out(outdir, phase_image, "phase_local")

    _save(
        chi,
        sp,
        or_,
        out_chi,
        {
            **meta,
            "QSMMethod": "TKD",
            "TKD_threshold": tkd_threshold,
            "EchoTime_ms": echo_time_ms,
            "FieldStrength_T": field_T,
            "Units": "ppm",
        },
    )
    _save(ph_unwrapped, sp, or_, out_unw, {**meta, "ProcessingStep": "phase_unwrap"})
    _save(local_ph, sp, or_, out_loc, {**meta, "ProcessingStep": "background_removal"})

    logger.info(f"[QSM] Done.  χ range [{chi[brain].min():.3f}, {chi[brain].max():.3f}] ppm")

    return {
        "chi_ppm": chi,
        "phase_unwrapped": ph_unwrapped,
        "local_phase": local_ph,
        "chi_path": out_chi,
    }


# ============================================================================
# 5. ROI statistics
# ============================================================================


def qsm_stats(
    chi_ppm: np.ndarray,
    rois: dict,
) -> dict:
    """
    Compute mean susceptibility per ROI.

    Parameters
    ----------
    chi_ppm : np.ndarray   Susceptibility map (ppm).
    rois    : dict         {roi_name: boolean_mask_array}

    Returns
    -------
    dict of {roi_name: {'mean_ppm', 'std_ppm', 'n_voxels'}}

    Reference susceptibility values (tissue, 3T)
    ---------------------------------------------
    Putamen           +0.04 to +0.07 ppm  (iron-rich)
    Globus pallidus   +0.05 to +0.10 ppm
    Substantia nigra  +0.06 to +0.12 ppm
    White matter      -0.02 to -0.05 ppm  (diamagnetic; myelin)
    Grey matter        0.00 ± 0.02 ppm
    Venous blood      +0.2 to +0.4 ppm   (deoxygenated)
    Calcification     -0.5 to -1.5 ppm   (strongly diamagnetic)
    """
    results = {}
    for roi_name, roi_mask in rois.items():
        vals = chi_ppm[roi_mask.astype(bool)]
        if vals.size == 0:
            results[roi_name] = {"mean_ppm": float("nan"), "std_ppm": float("nan"), "n_voxels": 0}
        else:
            results[roi_name] = {
                "mean_ppm": float(np.mean(vals)),
                "std_ppm": float(np.std(vals)),
                "n_voxels": int(vals.size),
            }
    return results
