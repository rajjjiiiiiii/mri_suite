"""
fmri_analysis.py — BOLD fMRI Analysis
======================================
Task-based and resting-state BOLD fMRI processing following the same
conventions as the rest of mri-suite (ANTs I/O, NIfTI + JSON sidecar output).

Analyses implemented
---------------------
  Function / class            | What it does
  ----------------------------|-----------------------------------------------
  compute_tsnr                | Temporal SNR map
  estimate_motion             | Rigid-body motion parameters, FD, DVARS
  scrub_volumes               | Identify and censor high-motion volumes
  regress_nuisance            | OLS confound removal (WM/CSF/motion/global)
  bandpass_filter             | Butterworth bandpass / highpass on 4-D BOLD
  compute_alff                | ALFF and fALFF resting-state maps
  compute_reho                | Regional homogeneity (Kendall's W)
  seed_correlation            | Seed-based functional connectivity map
  glm_first_level             | Single-subject task GLM (OLS, AR1 whitening)
  BOLDPreprocessor            | Chained preprocessing pipeline

Signal model (HRF convolution for task GLM)
--------------------------------------------
The canonical double-gamma HRF (Glover 1999 / SPM defaults):

    h(t) = (t/d1)^a1 * exp(-(t-d1)/b1) - c * (t/d2)^a2 * exp(-(t-d2)/b2)

normalised so that h(t) peaks at 1.  Regressors are formed by convolving
the stimulus boxcar with h(t) then downsampling to TR resolution.

ALFF / fALFF
------------
ALFF  = mean amplitude of the BOLD power spectrum in [low_hz, high_hz],
        usually [0.01, 0.10] Hz (Zang et al. 2007).
fALFF = ALFF / total power across [0, Nyquist] (Zou et al. 2008).

Regional Homogeneity (ReHo)
---------------------------
Kendall's coefficient of concordance W across the time-series of a voxel
and its N nearest neighbours (6, 18, or 26 connectivity).
Higher W → more synchronised regional activity (Zang et al. 2004).

Motion / QC metrics
-------------------
Framewise displacement (FD): sum of absolute first derivatives of the
six rigid-body parameters after converting rotations to mm
(Power et al. 2012: rot_mm = rot_rad * 50 mm head radius).

DVARS: RMS of the temporal derivative of the BOLD signal, computed inside
the brain mask (Power et al. 2012).

References
----------
Glover GH (1999). Deconvolution of impulse response in event-related BOLD
    fMRI. NeuroImage 9(4):416-429.
Zang YF et al. (2007). Altered baseline brain activity in children with
    ADHD revealed by resting-state fMRI. Brain Dev 29(2):83-91.  (ALFF)
Zou QH et al. (2008). An improved approach to detection of amplitude of
    low-frequency fluctuations (ALFF) for resting-state fMRI. J Neurosci
    Methods 172(1):137-141.  (fALFF)
Zang Z et al. (2004). Regional homogeneity approach to fMRI data analysis.
    NeuroImage 22(1):394-400.  (ReHo)
Power JD et al. (2012). Spurious but systematic correlations in functional
    connectivity MRI networks arise from subject motion. NeuroImage
    59(3):2142-2154.  (FD, DVARS)
Worsley KJ & Friston KJ (1995). Analysis of fMRI time-series revisited —
    again. NeuroImage 2(3):173-181.  (AR1 whitening)

Quick start
-----------
    from mri_suite.analysis.fmri_analysis import BOLDPreprocessor, glm_first_level, compute_alff

    # ── Resting-state pipeline ──────────────────────────────────────────────
    prep = BOLDPreprocessor(
        bold_image   = "sub01_task-rest_bold.nii.gz",
        tr_s         = 2.0,
        outdir       = "./fmri/sub01/",
        wm_mask      = "sub01_wm_mask.nii.gz",
        csf_mask     = "sub01_csf_mask.nii.gz",
    )
    result = prep.run()
    # result["clean_bold"]   — denoised 4-D array
    # result["fd"]           — framewise displacement (N_vols,)
    # result["scrub_mask"]   — boolean keep-mask

    alff = compute_alff(result["clean_bold"], tr_s=2.0,
                        mask=result["brain_mask"])

    # ── Task GLM ────────────────────────────────────────────────────────────
    events = [
        {"onset_s": 10.0, "duration_s": 20.0, "condition": "visual"},
        {"onset_s": 50.0, "duration_s": 20.0, "condition": "visual"},
    ]
    glm_out = glm_first_level(
        bold_image = "sub01_task-visual_bold.nii.gz",
        events     = events,
        tr_s       = 2.0,
        outdir     = "./glm/sub01/",
    )
    # glm_out["z_maps"]["visual"]  — Z-statistic map for the visual condition
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from collections.abc import Sequence
from pathlib import Path

import ants
import numpy as np
from scipy import signal as sp_signal
from scipy.stats import norm as sp_norm
from scipy.stats import t as sp_t

logger = logging.getLogger(__name__)

__all__ = [
    "compute_tsnr",
    "estimate_motion",
    "scrub_volumes",
    "regress_nuisance",
    "bandpass_filter",
    "compute_alff",
    "compute_reho",
    "seed_correlation",
    "glm_first_level",
    "BOLDPreprocessor",
    "canonical_hrf",
    "FD_THRESHOLD_MM",
    "DVARS_THRESHOLD",
]

# ============================================================================
# Default QC thresholds (Power et al. 2012)
# ============================================================================
FD_THRESHOLD_MM  = 0.5   # framewise displacement (mm)
DVARS_THRESHOLD  = 1.5   # DVARS (% BOLD signal change)

# Head radius used to convert rotation (rad) → translation equivalent (mm)
_HEAD_RADIUS_MM = 50.0


# ============================================================================
# I/O helpers  (mirror suite conventions)
# ============================================================================

def _load_image(path: str):
    im = ants.image_read(path)
    return im, im.numpy(), tuple(im.spacing), tuple(im.origin)


def _load_json(path: str) -> dict:
    stem = Path(path).name.split(".")[0]
    jp   = Path(path).parent / f"{stem}.json"
    return json.loads(jp.read_text()) if jp.exists() else {}


def _save_nifti(arr: np.ndarray, spacing, origin, outpath: Path,
                base_json: dict, overrides: dict) -> None:
    ants.from_numpy(arr.astype(np.float32),
                    spacing=list(spacing),
                    origin=list(origin)).to_file(str(outpath))
    sidecar = {**base_json, **overrides}
    jp = outpath.with_suffix("").with_suffix(".json")
    jp.write_text(json.dumps(sidecar, indent=2, default=str))


def _out(outdir: str, img_path: Path, suffix: str) -> Path:
    stem = img_path.name.split(".")[0]
    ext  = "." + ".".join(img_path.name.split(".")[1:])
    return Path(outdir) / f"{stem}{suffix}{ext}"


# ============================================================================
# HRF
# ============================================================================

def canonical_hrf(tr_s: float, oversampling: int = 16,
                  duration_s: float = 32.0) -> np.ndarray:
    """
    Double-gamma canonical HRF (Glover 1999 / SPM defaults), sampled at
    tr_s / oversampling resolution and returned at TR resolution.

    Parameters
    ----------
    tr_s : float
        Repetition time in seconds.
    oversampling : int
        Sub-TR resolution factor used during convolution (default 16).
    duration_s : float
        Duration of the HRF kernel in seconds.

    Returns
    -------
    hrf : np.ndarray, shape (ceil(duration_s / tr_s),)
        HRF sampled at TR resolution, peak-normalised to 1.
    """
    dt    = tr_s / oversampling
    t     = np.arange(0, duration_s, dt)
    # Peak (a1, b1, d1) and undershoot (a2, b2, d2) parameters
    a1, b1, c = 6.0, 1.0, 0.35
    a2, b2    = 16.0, 1.0
    h = (t ** (a1 - 1) * np.exp(-t / b1) / (b1 ** a1 * _gamma(a1))
         - c * t ** (a2 - 1) * np.exp(-t / b2) / (b2 ** a2 * _gamma(a2)))
    h[t < 0] = 0.0
    # Downsample to TR
    hrf = h[::oversampling]
    hrf /= np.abs(hrf).max() if np.abs(hrf).max() > 0 else 1.0
    return hrf


def _gamma(n: float) -> float:
    from math import gamma
    return gamma(n)


def _build_regressor(onsets_s: Sequence[float], durations_s: Sequence[float],
                     n_vols: int, tr_s: float,
                     oversampling: int = 16) -> np.ndarray:
    """Convolve a stimulus boxcar with the canonical HRF."""
    dt       = tr_s / oversampling
    n_fine   = int(np.ceil(n_vols * tr_s / dt)) + int(32.0 / dt)
    boxcar   = np.zeros(n_fine)
    for onset, dur in zip(onsets_s, durations_s):
        i0 = int(round(onset / dt))
        i1 = int(round((onset + dur) / dt))
        i0 = max(0, min(i0, n_fine - 1))
        i1 = max(0, min(i1, n_fine))
        boxcar[i0:i1] = 1.0
    hrf_fine = np.zeros(n_fine)
    hrf_len  = int(round(32.0 / dt))
    t_hrf    = np.arange(hrf_len) * dt
    a1, b1, c = 6.0, 1.0, 0.35
    a2, b2    = 16.0, 1.0
    h = (t_hrf ** (a1 - 1) * np.exp(-t_hrf / b1) / (b1 ** a1 * _gamma(a1))
         - c * t_hrf ** (a2 - 1) * np.exp(-t_hrf / b2) / (b2 ** a2 * _gamma(a2)))
    h[t_hrf < 0] = 0.0
    hrf_fine[:hrf_len] = h
    convolved = np.convolve(boxcar, hrf_fine, mode="full")[:n_fine]
    # Downsample to TR
    reg = convolved[::oversampling][:n_vols]
    if len(reg) < n_vols:
        reg = np.pad(reg, (0, n_vols - len(reg)))
    reg_std = reg.std()
    if reg_std > 0:
        reg = reg / reg_std
    return reg


# ============================================================================
# Temporal SNR
# ============================================================================

def compute_tsnr(
    bold_image: str,
    mask:       np.ndarray | None = None,
    outdir:     str = "./",
) -> dict:
    """
    Compute the temporal signal-to-noise ratio map.

        tSNR(x,y,z) = mean(BOLD) / std(BOLD)  across time

    Parameters
    ----------
    bold_image : str
        Path to 4-D BOLD NIfTI.
    mask : np.ndarray or None
        (x, y, z) boolean brain mask.  If None, uses mean > 0 over time.
    outdir : str
        Output directory.

    Returns
    -------
    dict with keys:
        'tsnr'      : (x, y, z) tSNR map
        'mean_bold' : (x, y, z) temporal mean
        'std_bold'  : (x, y, z) temporal std
    """
    os.makedirs(outdir, exist_ok=True)
    img_path = Path(bold_image)
    im, arr, spacing, origin = _load_image(bold_image)
    base_json = _load_json(bold_image)

    if arr.ndim != 4:
        raise ValueError("bold_image must be a 4-D NIfTI.")

    mean_bold = arr.mean(axis=3)
    std_bold  = arr.std(axis=3)

    if mask is None:
        mask = mean_bold > 0

    with np.errstate(divide="ignore", invalid="ignore"):
        tsnr = np.where(std_bold > 0, mean_bold / std_bold, 0.0)
    tsnr[~mask] = 0.0

    spacing3 = spacing[:3]
    origin3  = origin[:3]
    for arr_out, suffix, desc in [
        (tsnr,      "-tsnr",      "BOLD tSNR"),
        (mean_bold, "-mean_bold", "BOLD temporal mean"),
        (std_bold,  "-std_bold",  "BOLD temporal SD"),
    ]:
        _save_nifti(arr_out, spacing3, origin3,
                    _out(outdir, img_path, suffix), base_json,
                    {"SeriesDescription": desc})

    logger.info(f"[tSNR] Median tSNR (brain): {np.median(tsnr[mask]):.1f}")
    return {"tsnr": tsnr, "mean_bold": mean_bold, "std_bold": std_bold}


# ============================================================================
# Motion estimation, FD, DVARS
# ============================================================================

def estimate_motion(
    bold_image:   str,
    reference:    str | None = None,
    outdir:       str = "./",
) -> dict:
    """
    Estimate rigid-body motion parameters for each volume relative to a
    reference (default: first volume), then compute FD and DVARS.

    Motion is estimated with ANTs affine registration (6 DOF).

    Parameters
    ----------
    bold_image : str
        Path to 4-D BOLD NIfTI.
    reference : str or None
        Reference volume path.  If None, uses the first volume.
    outdir : str
        Output directory for motion parameter CSV and corrected NIfTI.

    Returns
    -------
    dict with keys:
        'motion_params' : (N_vols, 6) array — [tx ty tz rx ry rz] in mm/rad
        'fd'            : (N_vols,) framewise displacement (mm)
        'dvars'         : (N_vols,) DVARS (% signal change)
        'mean_fd'       : float — mean FD
        'n_outliers'    : int — volumes with FD > FD_THRESHOLD_MM
        'corrected_bold': (x, y, z, T) motion-corrected BOLD array
    """
    os.makedirs(outdir, exist_ok=True)
    img_path = Path(bold_image)
    im, arr, spacing, origin = _load_image(bold_image)
    base_json = _load_json(bold_image)

    if arr.ndim != 4:
        raise ValueError("bold_image must be 4-D.")

    n_vols        = arr.shape[3]
    spacing3      = spacing[:3]
    origin3       = origin[:3]
    motion_params = np.zeros((n_vols, 6), dtype=np.float64)
    corrected     = np.zeros_like(arr)

    # Reference image
    if reference is not None:
        _, ref_arr, _, _ = _load_image(reference)
        ref_im = ants.from_numpy(ref_arr.astype(np.float32),
                                 spacing=list(spacing3),
                                 origin=list(origin3))
    else:
        ref_arr = arr[..., 0]
        ref_im  = ants.from_numpy(ref_arr.astype(np.float32),
                                  spacing=list(spacing3),
                                  origin=list(origin3))

    corrected[..., 0] = ref_arr

    logger.info(f"[Motion] Registering {n_vols} volumes …")
    for v in range(1, n_vols):
        vol_im = ants.from_numpy(arr[..., v].astype(np.float32),
                                 spacing=list(spacing3),
                                 origin=list(origin3))
        reg = ants.registration(
            fixed   = ref_im,
            moving  = vol_im,
            type_of_transform = "Rigid",
            verbose = False,
        )
        corrected[..., v] = reg["warpedmovout"].numpy()

        # Extract translation and rotation from the affine matrix
        # ANTs rigid: 4×4 homogeneous matrix stored in the transform
        try:
            tx = ants.read_transform(reg["fwdtransforms"][0])
            p  = tx.parameters  # [rx, ry, rz, tx, ty, tz] (ITK convention)
            if len(p) >= 6:
                motion_params[v] = [p[3], p[4], p[5], p[0], p[1], p[2]]
        except Exception:
            pass  # leave zeros; rare ITK interface variation

    # FD — Power et al. 2012
    delta = np.diff(motion_params, axis=0, prepend=motion_params[[0]])
    # Translations already in mm; convert rotations (rad) to mm
    trans_fd = np.abs(delta[:, :3]).sum(axis=1)
    rot_fd   = np.abs(delta[:, 3:]).sum(axis=1) * _HEAD_RADIUS_MM
    fd       = trans_fd + rot_fd

    # DVARS — RMS of temporal derivative of the BOLD signal
    brain_mask_flat = ref_arr > ref_arr.mean() * 0.1
    bold_2d   = corrected.reshape(-1, n_vols)
    brain_idx = brain_mask_flat.ravel()
    dvars     = np.zeros(n_vols)
    if n_vols > 1:
        diff       = np.diff(bold_2d[brain_idx], axis=1)
        dvars[1:]  = np.sqrt((diff ** 2).mean(axis=0))
        mean_signal = bold_2d[brain_idx].mean()
        if mean_signal > 0:
            dvars = dvars / mean_signal * 100.0   # % signal change
    dvars[0] = dvars[1] if n_vols > 1 else 0.0

    n_outliers = int((fd > FD_THRESHOLD_MM).sum())
    logger.info(f"[Motion] Mean FD={fd.mean():.3f} mm  "
                f"outliers (FD>{FD_THRESHOLD_MM})={n_outliers}/{n_vols}")

    # Save motion parameters
    mp_path = Path(outdir) / f"{img_path.name.split('.')[0]}_motion_params.tsv"
    header  = "tx_mm\tty_mm\ttz_mm\trx_rad\try_rad\trz_rad\tFD_mm\tDVARS_pct"
    rows    = np.column_stack([motion_params, fd, dvars])
    np.savetxt(str(mp_path), rows, delimiter="\t",
               header=header, comments="", fmt="%.6f")

    # Save motion-corrected BOLD
    corr_path = _out(outdir, img_path, "-mcf")
    _save_nifti(corrected, spacing, origin, corr_path, base_json,
                {"SeriesDescription": "Motion corrected BOLD"})

    return {
        "motion_params":  motion_params,
        "fd":             fd,
        "dvars":          dvars,
        "mean_fd":        float(fd.mean()),
        "n_outliers":     n_outliers,
        "corrected_bold": corrected,
    }


# ============================================================================
# Volume scrubbing
# ============================================================================

def scrub_volumes(
    bold_array:    np.ndarray,
    fd:            np.ndarray,
    dvars:         np.ndarray | None = None,
    fd_thresh:     float = FD_THRESHOLD_MM,
    dvars_thresh:  float = DVARS_THRESHOLD,
    min_contiguous: int  = 4,
) -> dict:
    """
    Mark high-motion volumes for removal or interpolation.

    A volume is flagged if FD > fd_thresh OR DVARS > dvars_thresh.
    Short runs of consecutive good volumes (< min_contiguous) flanked by
    bad volumes are also flagged (Power 2014 'minimum segment' criterion).

    Parameters
    ----------
    bold_array : np.ndarray, shape (x, y, z, T)
    fd : np.ndarray, shape (T,)
    dvars : np.ndarray or None, shape (T,)
    fd_thresh, dvars_thresh : float
    min_contiguous : int
        Minimum run length to keep; shorter runs are also censored.

    Returns
    -------
    dict with keys:
        'keep_mask'     : (T,) boolean — True = retain volume
        'n_censored'    : int
        'censored_idx'  : array of censored volume indices
        'clean_bold'    : (x, y, z, T_keep) array with bad vols removed
    """
    n_vols   = bold_array.shape[3]
    bad      = fd > fd_thresh
    if dvars is not None:
        bad = bad | (dvars > dvars_thresh)

    # Grow: also flag one volume before and after each bad volume
    bad_grown = bad.copy()
    bad_grown[1:]  |= bad[:-1]
    bad_grown[:-1] |= bad[1:]

    keep = ~bad_grown

    # Enforce min_contiguous: find runs of keep and remove short ones
    i = 0
    while i < n_vols:
        if keep[i]:
            j = i
            while j < n_vols and keep[j]:
                j += 1
            if (j - i) < min_contiguous:
                keep[i:j] = False
            i = j
        else:
            i += 1

    n_censored   = int((~keep).sum())
    censored_idx = np.where(~keep)[0]
    clean_bold   = bold_array[..., keep]

    logger.info(f"[Scrub] Censored {n_censored}/{n_vols} volumes "
                f"(FD>{fd_thresh}mm or DVARS>{dvars_thresh}%)")
    return {
        "keep_mask":    keep,
        "n_censored":   n_censored,
        "censored_idx": censored_idx,
        "clean_bold":   clean_bold,
    }


# ============================================================================
# Nuisance regression
# ============================================================================

def regress_nuisance(
    bold_array:     np.ndarray,
    confounds:      np.ndarray,
    mask:           np.ndarray | None = None,
    add_intercept:  bool = True,
) -> np.ndarray:
    """
    Remove confound time-series from BOLD data via OLS projection.

    Fits confound_matrix @ beta = BOLD for each voxel and returns the
    residual.  A mean (intercept) column is appended unless add_intercept
    is False.

    Parameters
    ----------
    bold_array : np.ndarray, shape (x, y, z, T)
    confounds : np.ndarray, shape (T, C)
        Columns may include motion parameters, WM/CSF mean signals,
        global signal, spike regressors, etc.
    mask : np.ndarray or None, shape (x, y, z) boolean
    add_intercept : bool
        Prepend a column of ones to confounds (recommended).

    Returns
    -------
    residual : np.ndarray, shape (x, y, z, T)  — confound-free BOLD
    """
    spatial_shape = bold_array.shape[:3]
    n_vols        = bold_array.shape[3]

    X = confounds.copy()
    if X.ndim == 1:
        X = X[:, np.newaxis]
    if add_intercept:
        X = np.column_stack([np.ones(n_vols), X])

    # Projection matrix: P = I - X (X^T X)^{-1} X^T
    try:
        XtX_inv = np.linalg.pinv(X.T @ X)
        P       = np.eye(n_vols) - X @ XtX_inv @ X.T
    except np.linalg.LinAlgError:
        warnings.warn("regress_nuisance: singular confound matrix; "
                      "returning unmodified BOLD.", UserWarning, stacklevel=2)
        return bold_array.copy()

    bold_2d = bold_array.reshape(-1, n_vols)

    if mask is not None:
        flat_mask = mask.ravel()
        residual  = bold_2d.copy()
        residual[flat_mask] = (P @ bold_2d[flat_mask].T).T
    else:
        residual = (P @ bold_2d.T).T

    return residual.reshape(spatial_shape + (n_vols,)).astype(np.float32)


# ============================================================================
# Temporal bandpass / highpass filter
# ============================================================================

def bandpass_filter(
    bold_array: np.ndarray,
    tr_s:       float,
    low_hz:     float = 0.01,
    high_hz:    float = 0.10,
    mask:       np.ndarray | None = None,
    order:      int = 4,
) -> np.ndarray:
    """
    Apply a zero-phase Butterworth bandpass filter along the time axis.

    Set high_hz = None for a highpass-only filter.
    Set low_hz  = None for a lowpass-only filter.

    Parameters
    ----------
    bold_array : np.ndarray, shape (x, y, z, T)
    tr_s : float
        Repetition time in seconds (used to compute Nyquist).
    low_hz, high_hz : float or None
        Passband edges in Hz.
    mask : np.ndarray or None
        Only filter voxels inside the mask to save time.
    order : int
        Butterworth filter order (default 4; applied forward + backward
        via filtfilt so effective order is 2×order).

    Returns
    -------
    filtered : np.ndarray, shape (x, y, z, T)
    """
    fs      = 1.0 / tr_s
    nyquist = fs / 2.0

    if low_hz is not None and low_hz >= nyquist:
        raise ValueError(f"low_hz ({low_hz}) must be < Nyquist ({nyquist:.3f}).")
    if high_hz is not None and high_hz >= nyquist:
        raise ValueError(f"high_hz ({high_hz}) must be < Nyquist ({nyquist:.3f}).")

    if low_hz is not None and high_hz is not None:
        btype = "bandpass"
        Wn    = [low_hz / nyquist, high_hz / nyquist]
    elif low_hz is not None:
        btype = "highpass"
        Wn    = low_hz / nyquist
    else:
        btype = "lowpass"
        Wn    = high_hz / nyquist

    b, a = sp_signal.butter(order, Wn, btype=btype)

    spatial_shape = bold_array.shape[:3]
    n_vols        = bold_array.shape[3]
    bold_2d       = bold_array.reshape(-1, n_vols).astype(np.float64)
    filtered_2d   = bold_2d.copy()

    if mask is not None:
        idx = mask.ravel()
    else:
        idx = np.ones(bold_2d.shape[0], dtype=bool)

    padlen = min(3 * max(len(a), len(b)), n_vols - 1)
    for i in np.where(idx)[0]:
        filtered_2d[i] = sp_signal.filtfilt(b, a, bold_2d[i],
                                             padlen=padlen)

    return filtered_2d.reshape(spatial_shape + (n_vols,)).astype(np.float32)


# ============================================================================
# ALFF / fALFF
# ============================================================================

def compute_alff(
    bold_array: np.ndarray,
    tr_s:       float,
    mask:       np.ndarray | None = None,
    low_hz:     float = 0.01,
    high_hz:    float = 0.10,
    outdir:     str | None = None,
    bold_path:  str | None = None,
) -> dict:
    """
    Compute ALFF (amplitude of low-frequency fluctuations) and fALFF.

    ALFF  = mean(|FFT(BOLD)|)  in [low_hz, high_hz] Hz.
    fALFF = ALFF / mean(|FFT(BOLD)|) across all frequencies.

    Parameters
    ----------
    bold_array : np.ndarray, shape (x, y, z, T)
    tr_s : float
    mask : np.ndarray or None, shape (x, y, z)
    low_hz, high_hz : float
        ALFF band (Zang 2007 standard: 0.01–0.10 Hz).
    outdir : str or None
        If given, write ALFF and fALFF NIfTIs.
    bold_path : str or None
        Original BOLD path (for output naming / JSON sidecar).

    Returns
    -------
    dict with keys:
        'alff'  : (x, y, z) ALFF map
        'falff' : (x, y, z) fALFF map
    """
    spatial_shape = bold_array.shape[:3]
    n_vols        = bold_array.shape[3]

    if mask is None:
        mask = bold_array.mean(axis=3) > 0

    freqs    = np.fft.rfftfreq(n_vols, d=tr_s)
    band_idx = (freqs >= low_hz) & (freqs <= high_hz)

    bold_2d  = bold_array.reshape(-1, n_vols).astype(np.float64)
    flat_idx = mask.ravel()

    alff_flat  = np.zeros(bold_2d.shape[0], dtype=np.float32)
    falff_flat = np.zeros(bold_2d.shape[0], dtype=np.float32)

    for i in np.where(flat_idx)[0]:
        spec        = np.abs(np.fft.rfft(bold_2d[i]))
        alff_flat[i] = spec[band_idx].mean() if band_idx.any() else 0.0
        total        = spec.mean()
        falff_flat[i] = alff_flat[i] / total if total > 0 else 0.0

    alff_map  = alff_flat.reshape(spatial_shape)
    falff_map = falff_flat.reshape(spatial_shape)

    if outdir is not None and bold_path is not None:
        os.makedirs(outdir, exist_ok=True)
        img_path  = Path(bold_path)
        _, _, spacing, origin = _load_image(bold_path)
        base_json = _load_json(bold_path)
        spacing3  = spacing[:3]
        origin3   = origin[:3]
        _save_nifti(alff_map,  spacing3, origin3,
                    _out(outdir, img_path, "-alff"),  base_json,
                    {"SeriesDescription": "ALFF"})
        _save_nifti(falff_map, spacing3, origin3,
                    _out(outdir, img_path, "-falff"), base_json,
                    {"SeriesDescription": "fALFF"})

    return {"alff": alff_map, "falff": falff_map}


# ============================================================================
# Regional Homogeneity (ReHo)
# ============================================================================

def _get_neighbors(x: int, y: int, z: int, shape: tuple, nn: int) -> list[tuple]:
    """Return indices of NN-connected neighbours of (x,y,z) within shape."""
    nx, ny, nz = shape
    neighbors  = [(x, y, z)]
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                n_nonzero = (dx != 0) + (dy != 0) + (dz != 0)
                if nn == 6  and n_nonzero > 1:
                    continue
                if nn == 18 and n_nonzero > 2:
                    continue
                xi, yi, zi = x + dx, y + dy, z + dz
                if 0 <= xi < nx and 0 <= yi < ny and 0 <= zi < nz:
                    neighbors.append((xi, yi, zi))
    return neighbors


def _kendall_w(data: np.ndarray) -> float:
    """
    Kendall's W for a (K, T) matrix of K time-series, each of length T.
    Tied ranks handled via the standard correction factor.
    """
    K, T = data.shape
    if K < 2:
        return 0.0
    # Rank each row
    from scipy.stats import rankdata
    ranked = np.array([rankdata(row) for row in data])  # (K, T)
    R      = ranked.sum(axis=0)                          # column rank sums (T,)
    R_bar  = R.mean()
    S      = ((R - R_bar) ** 2).sum()
    # Tie correction
    C = 0.0
    for row in ranked:
        _, counts = np.unique(row, return_counts=True)
        C += np.sum(counts ** 3 - counts)
    denom = K ** 2 * (T ** 3 - T) - K * C
    return 12.0 * S / denom if denom > 0 else 0.0


def compute_reho(
    bold_array: np.ndarray,
    mask:       np.ndarray | None = None,
    nn:         int = 27,
    outdir:     str | None = None,
    bold_path:  str | None = None,
) -> dict:
    """
    Compute Regional Homogeneity (ReHo) — Kendall's W over a voxel's
    neighbourhood (Zang et al. 2004).

    Parameters
    ----------
    bold_array : np.ndarray, shape (x, y, z, T)
    mask : np.ndarray or None, shape (x, y, z) boolean
    nn : int
        Neighbourhood size: 7 (6-connectivity), 19 (18-conn), or 27 (26-conn).
        Actual neighbour count may be smaller at edges.
    outdir, bold_path : str or None
        If both given, write ReHo NIfTI.

    Returns
    -------
    dict with keys:
        'reho' : (x, y, z) ReHo map (Kendall's W in [0, 1])
    """
    spatial_shape = bold_array.shape[:3]
    if mask is None:
        mask = bold_array.mean(axis=3) > 0

    # Map nn choice to actual connectivity value used by _get_neighbors
    nn_map = {7: 6, 19: 18, 27: 26}
    conn   = nn_map.get(nn, 26)

    reho_map = np.zeros(spatial_shape, dtype=np.float32)
    nx, ny, nz = spatial_shape

    voxels = list(zip(*np.where(mask)))
    logger.info(f"[ReHo] Computing Kendall's W for {len(voxels):,} voxels …")

    from tqdm import tqdm
    for (x, y, z) in tqdm(voxels, desc="ReHo", leave=False):
        nbrs  = _get_neighbors(x, y, z, spatial_shape, conn)
        # Only include neighbours inside the mask
        nbrs  = [(xi, yi, zi) for xi, yi, zi in nbrs if mask[xi, yi, zi]]
        if len(nbrs) < 2:
            continue
        data = np.array([bold_array[xi, yi, zi] for xi, yi, zi in nbrs])
        reho_map[x, y, z] = _kendall_w(data)

    if outdir is not None and bold_path is not None:
        os.makedirs(outdir, exist_ok=True)
        img_path  = Path(bold_path)
        _, _, spacing, origin = _load_image(bold_path)
        base_json = _load_json(bold_path)
        _save_nifti(reho_map, spacing[:3], origin[:3],
                    _out(outdir, img_path, "-reho"), base_json,
                    {"SeriesDescription": "ReHo (Kendall W)"})

    return {"reho": reho_map}


# ============================================================================
# Seed-based functional connectivity
# ============================================================================

def seed_correlation(
    bold_array: np.ndarray,
    seed_mask:  np.ndarray,
    mask:       np.ndarray | None = None,
    fisher_z:   bool = True,
) -> dict:
    """
    Compute a whole-brain seed-based functional connectivity map.

    Extracts the mean time-series from seed_mask, then correlates it
    with every voxel inside mask.

    Parameters
    ----------
    bold_array : np.ndarray, shape (x, y, z, T)
    seed_mask : np.ndarray, shape (x, y, z) boolean
        Voxels to average for the seed time-series.
    mask : np.ndarray or None
        Target brain mask.
    fisher_z : bool
        If True, apply Fisher r-to-z transform: z = atanh(r).

    Returns
    -------
    dict with keys:
        'r_map'   : (x, y, z) Pearson r values
        'z_map'   : (x, y, z) Fisher-z values (only if fisher_z=True)
        'seed_ts' : (T,) mean seed time-series
    """
    if mask is None:
        mask = bold_array.mean(axis=3) > 0

    seed_ts = bold_array[seed_mask].mean(axis=0)  # (T,)
    seed_ts = seed_ts - seed_ts.mean()
    seed_std = seed_ts.std()
    if seed_std == 0:
        raise ValueError("Seed region has zero variance.")

    bold_2d   = bold_array.reshape(-1, bold_array.shape[3]).astype(np.float64)
    flat_mask = mask.ravel()

    # Demean voxel time-series
    vox_data  = bold_2d[flat_mask]
    vox_data  -= vox_data.mean(axis=1, keepdims=True)
    vox_std    = vox_data.std(axis=1)

    n_vols    = bold_array.shape[3]
    r_vals    = np.zeros(bold_2d.shape[0], dtype=np.float32)

    valid = vox_std > 0
    r_vals[flat_mask] = np.where(
        valid,
        (vox_data @ seed_ts) / (n_vols * vox_std * seed_std),
        0.0,
    )
    # Clip to valid correlation range before Fisher transform
    r_vals = np.clip(r_vals, -0.9999, 0.9999)

    r_map = r_vals.reshape(bold_array.shape[:3])
    result = {"r_map": r_map, "seed_ts": seed_ts}

    if fisher_z:
        z_map = np.arctanh(r_map).astype(np.float32)
        z_map[~mask] = 0.0
        result["z_map"] = z_map

    return result


# ============================================================================
# First-level task GLM
# ============================================================================

def glm_first_level(
    bold_image:  str,
    events:      list[dict],
    tr_s:        float,
    confounds:   np.ndarray | None = None,
    mask:        np.ndarray | None = None,
    ar1_whiten:  bool = True,
    outdir:      str = "./",
    hrf_oversampling: int = 16,
) -> dict:
    """
    Single-subject first-level task GLM with optional AR(1) whitening.

    Design matrix columns: one HRF-convolved regressor per condition,
    plus temporal derivative regressors, confounds, and an intercept.

    Parameters
    ----------
    bold_image : str
        Path to 4-D BOLD NIfTI.
    events : list of dict
        Each dict must have: 'onset_s', 'duration_s', 'condition' (str).
    tr_s : float
        Repetition time in seconds.
    confounds : np.ndarray or None, shape (T, C)
        Nuisance regressors appended to the design matrix (motion params,
        WM/CSF signals, etc.).
    mask : np.ndarray or None, shape (x, y, z) boolean
    ar1_whiten : bool
        Estimate per-voxel AR(1) coefficient and pre-whiten before OLS
        (Worsley & Friston 1995).
    outdir : str
        Output directory.
    hrf_oversampling : int
        HRF convolution oversampling factor (default 16).

    Returns
    -------
    dict with keys:
        'beta_maps'  : dict[condition → (x,y,z) array]  — OLS beta estimates
        't_maps'     : dict[condition → (x,y,z) array]  — t-statistics
        'z_maps'     : dict[condition → (x,y,z) array]  — Z-statistics
        'design_matrix' : (T, C) design matrix used
        'conditions' : list of condition names
    """
    os.makedirs(outdir, exist_ok=True)
    img_path = Path(bold_image)
    im, arr, spacing, origin = _load_image(bold_image)
    base_json = _load_json(bold_image)

    if arr.ndim != 4:
        raise ValueError("bold_image must be 4-D.")
    n_vols = arr.shape[3]

    if mask is None:
        mask = arr.mean(axis=3) > arr.mean() * 0.1

    # ── Build design matrix ──────────────────────────────────────────────────
    conditions = sorted({e["condition"] for e in events})
    regressors = {}  # condition → column index

    X_cols = [np.ones(n_vols)]  # intercept first
    col_names = ["intercept"]

    for cond in conditions:
        cond_events = [e for e in events if e["condition"] == cond]
        onsets    = [e["onset_s"]   for e in cond_events]
        durations = [e["duration_s"] for e in cond_events]
        reg = _build_regressor(onsets, durations, n_vols, tr_s,
                               hrf_oversampling)
        X_cols.append(reg)
        col_names.append(cond)
        regressors[cond] = len(X_cols) - 1
        # Temporal derivative
        td = np.gradient(reg)
        td_std = td.std()
        if td_std > 0:
            td /= td_std
        X_cols.append(td)
        col_names.append(f"{cond}_deriv")

    if confounds is not None:
        if confounds.ndim == 1:
            confounds = confounds[:, np.newaxis]
        for c in range(confounds.shape[1]):
            col = confounds[:, c]
            c_std = col.std()
            X_cols.append(col / c_std if c_std > 0 else col)
            col_names.append(f"confound_{c}")

    X = np.column_stack(X_cols)  # (T, n_cols)
    n_cols = X.shape[1]

    # ── Fit GLM ─────────────────────────────────────────────────────────────
    spatial_shape = arr.shape[:3]
    flat_mask  = mask.ravel()
    bold_2d    = arr.reshape(-1, n_vols).astype(np.float64)

    Y = bold_2d[flat_mask].T  # (T, V)

    if ar1_whiten:
        # Two-pass: estimate AR(1) from OLS residuals, then whiten
        XtX_inv = np.linalg.pinv(X.T @ X)
        beta_ols = XtX_inv @ X.T @ Y          # (n_cols, V)
        resid    = Y - X @ beta_ols            # (T, V)
        # AR(1) coefficient per voxel: rho = cov(e_t, e_{t-1}) / var(e)
        rho = (resid[1:] * resid[:-1]).mean(axis=0) / \
              (resid ** 2).mean(axis=0).clip(1e-12)
        rho = np.clip(rho, -0.99, 0.99)

        # Whiten: Y_w = Y[1:] - rho*Y[:-1]
        rho_diag = rho[np.newaxis, :]          # (1, V)
        Y_w = Y[1:] - rho_diag * Y[:-1]       # (T-1, V)
        # Whiten X once using mean rho across voxels for the design (standard)
        rho_mean = float(rho.mean())
        X_w_mean = X[1:] - rho_mean * X[:-1]  # (T-1, n_cols)

        XwtXw_inv = np.linalg.pinv(X_w_mean.T @ X_w_mean)
        beta      = XwtXw_inv @ X_w_mean.T @ Y_w  # (n_cols, V)
        resid_w   = Y_w - X_w_mean @ beta
        df        = Y_w.shape[0] - n_cols
    else:
        XtX_inv = np.linalg.pinv(X.T @ X)
        beta    = XtX_inv @ X.T @ Y     # (n_cols, V)
        resid   = Y - X @ beta
        df      = n_vols - n_cols
        XwtXw_inv = XtX_inv
        resid_w = resid

    # Residual variance
    sigma2 = (resid_w ** 2).sum(axis=0) / max(df, 1)  # (V,)

    # ── Build output maps ────────────────────────────────────────────────────
    beta_maps = {}
    t_maps    = {}
    z_maps    = {}
    spacing3  = spacing[:3]
    origin3   = origin[:3]

    for cond in conditions:
        col_idx = regressors[cond]
        c_vec   = np.zeros(n_cols)
        c_vec[col_idx] = 1.0  # simple contrast: [0...1...0]

        # t = c^T beta / sqrt(sigma^2 * c^T (X^T X)^{-1} c)
        c_var  = float(c_vec @ XwtXw_inv @ c_vec)
        se     = np.sqrt(sigma2 * c_var).clip(1e-12)
        t_vals = (c_vec @ beta) / se  # (V,)

        # Convert t → Z via the t-distribution CDF (handles large values safely)
        # Use log-probability path: for |t| > 37, Z is effectively ±8 (p < 1e-15)
        _df = float(df)
        z_vals = np.where(
            t_vals >= 0,
            sp_norm.isf(sp_t.sf(t_vals, df=_df).clip(1e-300, 1.0)),
            -sp_norm.isf(sp_t.cdf(t_vals, df=_df).clip(1e-300, 1.0)),
        )
        z_vals = np.clip(z_vals, -38.0, 38.0)

        # Fill spatial maps
        beta_flat = np.zeros(flat_mask.shape[0], dtype=np.float32)
        t_flat    = np.zeros_like(beta_flat)
        z_flat    = np.zeros_like(beta_flat)
        beta_flat[flat_mask] = (c_vec @ beta).astype(np.float32)
        t_flat[flat_mask]    = t_vals.astype(np.float32)
        z_flat[flat_mask]    = z_vals.astype(np.float32)

        beta_map = beta_flat.reshape(spatial_shape)
        t_map    = t_flat.reshape(spatial_shape)
        z_map    = z_flat.reshape(spatial_shape)

        beta_maps[cond] = beta_map
        t_maps[cond]    = t_map
        z_maps[cond]    = z_map

        safe_cond = cond.replace(" ", "_")
        _save_nifti(beta_map, spacing3, origin3,
                    _out(outdir, img_path, f"-{safe_cond}_beta"), base_json,
                    {"SeriesDescription": f"GLM beta: {cond}"})
        _save_nifti(t_map, spacing3, origin3,
                    _out(outdir, img_path, f"-{safe_cond}_tstat"), base_json,
                    {"SeriesDescription": f"GLM t-stat: {cond}"})
        _save_nifti(z_map, spacing3, origin3,
                    _out(outdir, img_path, f"-{safe_cond}_zstat"), base_json,
                    {"SeriesDescription": f"GLM Z-stat: {cond}"})
        logger.info(f"[GLM] {cond}: max Z = {z_map[mask].max():.2f}")

    return {
        "beta_maps":     beta_maps,
        "t_maps":        t_maps,
        "z_maps":        z_maps,
        "design_matrix": X,
        "conditions":    conditions,
    }


# ============================================================================
# Convenience pipeline class
# ============================================================================

class BOLDPreprocessor:
    """
    Chained BOLD preprocessing pipeline.

    Steps (each optional, controlled by constructor flags):
        1. Motion correction (ANTs rigid registration)
        2. Volume scrubbing (FD + DVARS censoring)
        3. Nuisance regression (WM, CSF, motion params ± global signal)
        4. Temporal bandpass filtering

    Parameters
    ----------
    bold_image : str
        Path to 4-D BOLD NIfTI.
    tr_s : float
        Repetition time in seconds.
    outdir : str
        Root output directory.
    wm_mask : str or None
        White matter mask path for WM mean signal regressor.
    csf_mask : str or None
        CSF mask path for CSF mean signal regressor.
    brain_mask : str or None
        Brain mask path.  If None, inferred from mean BOLD > threshold.
    do_motion : bool
        Run motion correction (default True).
    do_scrub : bool
        Run volume scrubbing after motion correction (default True).
    do_regress : bool
        Run nuisance regression (default True).
    do_filter : bool
        Run bandpass filter (default True).
    include_global_signal : bool
        Include global signal as a confound (default False; controversial).
    fd_thresh : float
    dvars_thresh : float
    low_hz, high_hz : float
        Bandpass edges.
    """

    def __init__(
        self,
        bold_image:  str,
        tr_s:        float,
        outdir:      str = "./",
        wm_mask:     str | None = None,
        csf_mask:    str | None = None,
        brain_mask:  str | None = None,
        do_motion:   bool = True,
        do_scrub:    bool = True,
        do_regress:  bool = True,
        do_filter:   bool = True,
        include_global_signal: bool = False,
        fd_thresh:   float = FD_THRESHOLD_MM,
        dvars_thresh: float = DVARS_THRESHOLD,
        low_hz:      float = 0.01,
        high_hz:     float = 0.10,
    ):
        self.bold_image  = bold_image
        self.tr_s        = tr_s
        self.outdir      = outdir
        self.wm_mask     = wm_mask
        self.csf_mask    = csf_mask
        self.brain_mask  = brain_mask
        self.do_motion   = do_motion
        self.do_scrub    = do_scrub
        self.do_regress  = do_regress
        self.do_filter   = do_filter
        self.include_gs  = include_global_signal
        self.fd_thresh   = fd_thresh
        self.dvars_thresh = dvars_thresh
        self.low_hz      = low_hz
        self.high_hz     = high_hz

    def run(self) -> dict:
        """
        Execute the pipeline and return a results dict.

        Returns
        -------
        dict with keys:
            'clean_bold'  : (x, y, z, T_keep) preprocessed BOLD
            'brain_mask'  : (x, y, z) brain mask used
            'fd'          : framewise displacement (after motion step)
            'dvars'       : DVARS (after motion step)
            'scrub_mask'  : boolean keep-mask (all True if scrubbing disabled)
            'tsnr'        : tSNR map of the cleaned BOLD
        """
        os.makedirs(self.outdir, exist_ok=True)
        _, arr, spacing, origin = _load_image(self.bold_image)

        if arr.ndim != 4:
            raise ValueError("bold_image must be 4-D.")

        # Brain mask
        if self.brain_mask is not None:
            _, bm_arr, _, _ = _load_image(self.brain_mask)
            brain_mask = bm_arr.astype(bool)
        else:
            brain_mask = arr.mean(axis=3) > arr.mean() * 0.1

        # 1. Motion correction
        fd    = np.zeros(arr.shape[3])
        dvars = np.zeros(arr.shape[3])
        if self.do_motion:
            motion_dir = os.path.join(self.outdir, "motion")
            mot = estimate_motion(self.bold_image, outdir=motion_dir)
            arr   = mot["corrected_bold"]
            fd    = mot["fd"]
            dvars = mot["dvars"]

        # 2. Scrubbing
        keep_mask = np.ones(arr.shape[3], dtype=bool)
        if self.do_scrub:
            scrub = scrub_volumes(arr, fd, dvars,
                                  fd_thresh=self.fd_thresh,
                                  dvars_thresh=self.dvars_thresh)
            arr       = scrub["clean_bold"]
            keep_mask = scrub["keep_mask"]
            fd        = fd[keep_mask]
            dvars     = dvars[keep_mask]

        # 3. Nuisance regression
        if self.do_regress:
            confound_cols = []

            if self.wm_mask is not None:
                _, wm_arr, _, _ = _load_image(self.wm_mask)
                wm_mask = wm_arr.astype(bool)
                wm_ts   = arr[wm_mask].mean(axis=0)
                confound_cols.append(wm_ts)

            if self.csf_mask is not None:
                _, csf_arr, _, _ = _load_image(self.csf_mask)
                csf_mask = csf_arr.astype(bool)
                csf_ts   = arr[csf_mask].mean(axis=0)
                confound_cols.append(csf_ts)

            if self.include_gs:
                gs_ts = arr[brain_mask].mean(axis=0)
                confound_cols.append(gs_ts)

            # Motion params from file if available, otherwise zeros
            mp_path = Path(self.outdir) / "motion" / \
                f"{Path(self.bold_image).name.split('.')[0]}_motion_params.tsv"
            if self.do_motion and mp_path.exists():
                mp_all  = np.loadtxt(str(mp_path), delimiter="\t",
                                     skiprows=1)[:, :6]
                mp_keep = mp_all[keep_mask]
                for c in range(6):
                    confound_cols.append(mp_keep[:, c])

            if confound_cols:
                confounds = np.column_stack(confound_cols)
                arr = regress_nuisance(arr, confounds, mask=brain_mask)

        # 4. Bandpass filter
        if self.do_filter:
            arr = bandpass_filter(arr, self.tr_s,
                                  low_hz=self.low_hz,
                                  high_hz=self.high_hz,
                                  mask=brain_mask)

        # tSNR of cleaned BOLD
        mean_b  = arr.mean(axis=3)
        std_b   = arr.std(axis=3)
        with np.errstate(divide="ignore", invalid="ignore"):
            tsnr = np.where(std_b > 0, mean_b / std_b, 0.0)
        tsnr[~brain_mask] = 0.0

        logger.info(f"[BOLDPreprocessor] Done. "
                    f"Median tSNR={np.median(tsnr[brain_mask]):.1f}  "
                    f"Volumes remaining={arr.shape[3]}")

        return {
            "clean_bold":  arr,
            "brain_mask":  brain_mask,
            "fd":          fd,
            "dvars":       dvars,
            "scrub_mask":  keep_mask,
            "tsnr":        tsnr,
        }
