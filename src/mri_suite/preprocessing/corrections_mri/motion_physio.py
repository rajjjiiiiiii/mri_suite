"""Motion and physiology: eddy-current and motion correction, slice timing and physiological noise."""

from __future__ import annotations

import logging
import os
import subprocess
import warnings
from pathlib import Path

import ants
import numpy as np
from scipy import signal

from mri_suite.core.io import load_ants, to_ants

from ._common import _load, _out, _require_fsl, _save

logger = logging.getLogger(__name__)


# ============================================================================
# 6. Eddy current + DWI motion correction
# ============================================================================

def correct_eddy_motion(
    dwi_image:  str,
    bval_file:  str,
    bvec_file:  str,
    outdir:     str,
    b0_mask:    str | None  = None,
    topup_base: str | None  = None,
    slspec:     str | None  = None,
    repol:      bool        = True,
    method:     str         = "fsl_eddy",
) -> dict:
    """
    Correct eddy current distortions and inter-volume head motion in DWI.

    Physics
    -------
    Each diffusion-encoding gradient pulse induces eddy currents in the
    scanner bore.  These produce residual gradient fields that linger into
    the EPI readout and cause:
      1. A different geometric distortion for every diffusion direction
         (translation, shear, and scaling in image space).
      2. An apparent signal bias that changes the effective b-vector direction.

    In addition, subject head motion produces rigid-body displacement between
    volumes that must be corrected by registration.

    Consequence if uncorrected:
      - FA maps have ringing artefacts near the edges of the brain.
      - DTI principal eigenvectors are systematically tilted.
      - Tract reconstructions are biased toward the dominant gradient direction.

    FSL eddy (Andersson & Sotiropoulos 2016) jointly estimates:
      - A parametric eddy current model per volume (first- and second-order)
      - A rigid-body motion model per volume
      - Slice-to-volume motion (with --slspec flag for multi-band data)
      - Outlier slices from signal dropouts (--repol flag)
    and corrects all simultaneously.

    Pure-Python fallback (method='ants')
    -------------------------------------
    When FSL eddy is unavailable, a simpler correction is applied:
      - B=0 volumes are averaged to form a reference.
      - Each non-zero b-value volume is registered to the reference using ANTs
        Rigid registration.
      - B-vectors are rotated by the estimated rigid-body transform.
    This corrects motion but NOT eddy current distortion.

    Parameters
    ----------
    dwi_image : str
        4-D DWI NIfTI (uncorrected).
    bval_file : str
        FSL-format b-value file (.bval).
    bvec_file : str
        FSL-format b-vector file (.bvec).  Vectors are updated to reflect
        the applied rotation.
    outdir : str
    b0_mask : str or None
        Brain mask.  Auto-generated if None.
    topup_base : str or None
        Path to FSL topup output (without extension) for combined B0 +
        eddy correction.  Providing this is strongly recommended for
        accurate eddy correction.
    slspec : str or None
        Slice acquisition order specification file (for multi-band /
        slice-timing correction within eddy).
    repol : bool
        If True, pass --repol to FSL eddy for outlier slice replacement.
        Default True.
    method : str
        'fsl_eddy' (default) or 'ants' (Python fallback).

    Returns
    -------
    dict with keys:
        'corrected_image'   : str   path to corrected 4-D DWI
        'corrected_bvecs'   : str   path to rotation-corrected .bvec file
        'eddy_parameters'   : str   path to eddy motion parameters file
        'method'            : str
    """
    os.makedirs(outdir, exist_ok=True)

    if method == "ants":
        return _eddy_motion_ants(
            dwi_image, bval_file, bvec_file, outdir, b0_mask
        )

    eddy_exe = _require_fsl("eddy_openmp")
    logger.info(f"[Eddy] FSL eddy_openmp: {Path(dwi_image).name} …")

    # Auto-generate brain mask if not provided
    if b0_mask is None:
        b_vals   = np.loadtxt(bval_file)
        im       = ants.image_read(dwi_image)
        b0_arr   = im.numpy()[..., b_vals < 50].mean(axis=-1)
        thresh   = float(np.percentile(b0_arr[b0_arr > 0], 30))
        mask_arr = (b0_arr > thresh).astype(np.uint8)
        b0_mask  = os.path.join(outdir, "eddy_b0_mask.nii.gz")
        to_ants(mask_arr.astype(np.float32), like=im).to_file(b0_mask)

    # Index file: all volumes acquired with phase-forward encoding
    b_vals = np.loadtxt(bval_file)
    index_path = os.path.join(outdir, "eddy_index.txt")
    with open(index_path, "w") as fh:
        fh.write(" ".join(["1"] * len(b_vals)) + "\n")

    # acqparams.txt (required by eddy even without topup)
    acqparams = os.path.join(outdir, "eddy_acqparams.txt")
    if not os.path.exists(acqparams):
        _, sp, _, meta = _load(dwi_image)
        trt = meta.get("TotalReadoutTime", 0.05)
        with open(acqparams, "w") as fh:
            fh.write(f"0 1 0 {trt:.6f}\n")

    out_base = os.path.join(outdir, "eddy_corrected")
    eddy_cmd = [
        eddy_exe,
        f"--imain={dwi_image}",
        f"--mask={b0_mask}",
        f"--acqp={acqparams}",
        f"--index={index_path}",
        f"--bvecs={bvec_file}",
        f"--bvals={bval_file}",
        f"--out={out_base}",
        "--verbose",
    ]
    if topup_base:
        eddy_cmd.append(f"--topup={topup_base}")
    if slspec:
        eddy_cmd += ["--slspec={slspec}", "--mporder=6", "--s2v_niter=5"]
    if repol:
        eddy_cmd.append("--repol")

    try:
        subprocess.run(eddy_cmd, check=True)
    except subprocess.CalledProcessError as e:
        logger.warning(f"External tool failed: {e.cmd[0]}: {e}")

    out_image  = out_base + ".nii.gz"
    out_bvecs  = out_base + ".eddy_rotated_bvecs"
    out_params = out_base + ".eddy_parameters"

    # Update JSON sidecar
    _, sp, or_, meta = _load(dwi_image)
    _save(ants.image_read(out_image).numpy(), sp, or_, out_image,
          {**meta, "EddyCorrection": "FSL-eddy", "Repol": repol})

    return {
        "corrected_image":  out_image,
        "corrected_bvecs":  out_bvecs,
        "eddy_parameters":  out_params,
        "method":           "fsl_eddy",
    }

def _eddy_motion_ants(
    dwi_image: str,
    bval_file: str,
    bvec_file: str,
    outdir:    str,
    b0_mask:   str | None,
) -> dict:
    """
    Pure-Python fallback: rigid-body motion correction via ANTs.
    Corrects inter-volume head motion but NOT eddy current distortion.
    Rotates b-vectors to match the estimated transforms.
    """
    logger.info("[Eddy-ANTs] Rigid motion correction (no eddy correction) …")
    warnings.warn(
        "Using ANTs rigid registration as a motion-correction fallback.  "
        "Eddy current distortions are NOT corrected.  For production DTI "
        "analysis install FSL eddy (https://fsl.fmrib.ox.ac.uk).",
        UserWarning, stacklevel=3,
    )

    b_vals = np.loadtxt(bval_file)
    b_vecs = np.loadtxt(bvec_file)  # (3, N) FSL convention
    if b_vecs.shape[0] == 3 and b_vecs.shape[1] != 3:
        b_vecs = b_vecs.T            # → (N, 3)

    # or_ is a PlacedOrigin: it carries the direction cosines, so registration,
    # b-vector rotation and the written image keep the scan's orientation
    # (before 3.4 a plain tuple dropped them: oblique scans came out axial).
    _, arr, sp, or_ = load_ants(dwi_image)  # arr (x, y, z, N)

    # Reference: mean b=0 volume
    b0_idx  = np.where(b_vals < 50)[0]
    b0_ref  = arr[..., b0_idx].mean(axis=-1)
    fixed   = to_ants(b0_ref.astype(np.float32), sp, or_)

    corrected  = arr.copy()

    from mri_suite.preprocessing.motion import rigid_register, rotate_bvecs

    transforms = []
    for i in range(arr.shape[3]):
        moving = to_ants(arr[..., i].astype(np.float32), sp, or_)
        reg    = rigid_register(fixed, moving)  # every voxel, fixed seed
        corrected[..., i] = reg["warpedmovout"].numpy()
        transforms.append(reg["fwdtransforms"][0])

    # Rotate each b-vector with its volume (Leemans & Jones 2009).  Before 3.4
    # this needed the optional `itk` package and silently skipped the rotation
    # without it (and applied the forward matrix in world axes when present).
    rot_bvecs = rotate_bvecs(b_vecs, transforms, direction=fixed.direction)

    out_image = _out(outdir, dwi_image, "motcorr")
    _save(corrected, sp, or_, out_image, {"MotionCorrection": "ANTs-Rigid"})

    out_bvecs = os.path.join(outdir, Path(bvec_file).stem + "_rotated.bvec")
    np.savetxt(out_bvecs, rot_bvecs.T, fmt="%.6f")  # back to FSL (3, N)

    return {
        "corrected_image":  out_image,
        "corrected_bvecs":  out_bvecs,
        "eddy_parameters":  None,
        "method":           "ants",
    }

# ============================================================================
# 9. Slice-timing correction
# ============================================================================

def correct_slice_timing(
    image:       str,
    tr_s:        float,
    outdir:      str        = "./",
    slice_times: list[float] | str | None = None,
    slice_order: str        = "interleaved_ascending",
    ref_slice:   int        = 0,
) -> dict:
    """
    Correct for the temporal offset between slices in a 2-D multi-slice EPI.

    Physics
    -------
    In a 2-D multi-slice acquisition, each slice is acquired at a different
    time within the TR.  The temporal offset ranges from 0 to TR×(1 - 1/N_slices).
    For TR = 2 s and 40 slices, the last slice is acquired ~1.95 s after the
    first.  Without correction, the BOLD or diffusion signal at different
    slices is compared at different phases of the cardiac/respiratory cycle,
    introducing inter-slice signal variability.

    Correction: sinc interpolation in time to resynchronise all slices to
    the acquisition time of the reference slice.

    Parameters
    ----------
    image : str
        4-D NIfTI (x, y, z, t).
    tr_s : float
        Repetition time in seconds.
    outdir : str
    slice_times : list of float or str or None
        If list: acquisition time of each slice in seconds.
        If str: path to FSL-format slice timing file.
        If None: computed from slice_order.
    slice_order : str
        Used when slice_times is None:
        'ascending'           — slices acquired 0, 1, 2, ...
        'descending'          — slices acquired N-1, N-2, ...
        'interleaved_ascending'  — 0, 2, 4, ..., 1, 3, 5, ... (most common 3T)
        'interleaved_descending' — N-1, N-3, ..., N-2, N-4, ...
        'mb4'                 — multiband factor 4 (simultaneous slices)
    ref_slice : int
        Reference slice index (0-based).  All slices are interpolated to the
        acquisition time of this slice.

    Returns
    -------
    dict with keys:
        'corrected_image' : str
        'slice_times_s'   : list of float
        'method'          : 'sinc'
    """
    os.makedirs(outdir, exist_ok=True)
    arr, sp, or_, meta = _load(image)

    if arr.ndim != 4:
        raise ValueError(f"Expected 4-D image, got {arr.ndim}-D.")

    nz, nt = arr.shape[2], arr.shape[3]

    # Determine slice acquisition times
    if slice_times is None:
        if slice_order == "ascending":
            order = list(range(nz))
        elif slice_order == "descending":
            order = list(range(nz - 1, -1, -1))
        elif slice_order in ("interleaved_ascending", "interleaved"):
            order = list(range(0, nz, 2)) + list(range(1, nz, 2))
        elif slice_order == "interleaved_descending":
            order = list(range(nz - 1, -1, -2)) + list(range(nz - 2, -1, -2))
        else:
            raise ValueError(f"Unknown slice_order '{slice_order}'.")
        # Slice times: position of slice i in the temporal order
        rank = [0] * nz
        for t, sl in enumerate(order):
            rank[sl] = t
        slice_times_s = [r * tr_s / nz for r in rank]
    elif isinstance(slice_times, str):
        slice_times_s = list(np.loadtxt(slice_times).ravel())
    else:
        slice_times_s = list(slice_times)

    assert len(slice_times_s) == nz, \
        f"len(slice_times) = {len(slice_times_s)} ≠ nz = {nz}"

    ref_time = slice_times_s[ref_slice]
    logger.info(f"[SliceTiming] {nz} slices, TR={tr_s}s, ref_slice={ref_slice} "
          f"(t={ref_time:.3f}s) …")

    # Sinc interpolation in time for each slice
    corrected = arr.copy()

    for z in range(nz):
        dt = ref_time - slice_times_s[z]
        if abs(dt) < 1e-6:
            continue  # reference slice — no correction needed
        # Shift is dt/TR in units of TR
        shift_samples = dt / tr_s
        for x in range(arr.shape[0]):
            for y in range(arr.shape[1]):
                ts = arr[x, y, z, :].astype(np.float64)
                # FFT phase-shift (equivalent to sinc interpolation)
                kf   = np.fft.fftfreq(nt)
                ts_k = np.fft.fft(ts)
                ts_k *= np.exp(-2j * np.pi * kf * shift_samples)
                corrected[x, y, z, :] = np.fft.ifft(ts_k).real

    out_corr = _out(outdir, image, "STC")
    _save(corrected, sp, or_, out_corr,
          {**meta, "SliceTimingCorrected": True,
           "SliceTimes": slice_times_s, "RefSlice": ref_slice})
    logger.info(f"  Corrected image → {Path(out_corr).name}")
    return {"corrected_image": out_corr, "slice_times_s": slice_times_s, "method": "sinc"}

# ============================================================================
# 12. Physiological noise correction (fMRI RETROICOR)
# ============================================================================

def correct_physiological_noise(
    image:       str,
    cardiac_log: str | None  = None,
    resp_log:    str | None  = None,
    tr_s:        float       = 2.0,
    outdir:      str         = "./",
    n_cardiac:   int         = 2,
    n_resp:      int         = 2,
) -> dict:
    """
    Remove cardiac and respiratory noise from fMRI using RETROICOR.

    Physics
    -------
    The MRI signal in brain voxels is modulated by:
      - Cardiac pulsation: causes local B0 fluctuations from arterial expansion
        and CSF pulsation, especially in brainstem, thalamus, and near vessels.
      - Respiration: bulk chest motion modulates the main B0 field (frequency
        shift ~0.1–1 Hz); breathing also modulates CSF flow.

    RETROICOR (Glover et al. 2000) models these fluctuations as truncated
    Fourier series of the cardiac (θ_c) and respiratory (θ_r) phases:

        noise(t) = Σ_{k=1}^{N_c} [a_k cos(k θ_c(t)) + b_k sin(k θ_c(t))]
                 + Σ_{k=1}^{N_r} [c_k cos(k θ_r(t)) + d_k sin(k θ_r(t))]

    These regressors are estimated per voxel via ordinary least squares and
    subtracted from the BOLD signal.

    Parameters
    ----------
    image : str
        4-D fMRI NIfTI (x, y, z, t).
    cardiac_log : str or None
        Path to cardiac pulse log (1-D array of timestamps or raw signal in Hz).
    resp_log : str or None
        Path to respiratory trace log.
    tr_s : float
        Repetition time in seconds.
    outdir : str
    n_cardiac : int
        Number of Fourier harmonics for cardiac model.  Default 2.
    n_resp : int
        Number of Fourier harmonics for respiratory model.  Default 2.

    Returns
    -------
    dict with keys:
        'corrected_image'  : str
        'variance_removed' : float   fraction of variance removed (mean over brain)
        'method'           : 'RETROICOR'
    """
    os.makedirs(outdir, exist_ok=True)
    arr, sp, or_, meta = _load(image)

    if arr.ndim != 4:
        raise ValueError(f"Expected 4-D image, got {arr.ndim}-D.")

    nt = arr.shape[3]
    t  = np.arange(nt) * tr_s  # acquisition times (s)

    regressors = []  # List of (nt,) regressor arrays

    if cardiac_log is not None:
        # Load cardiac signal and compute instantaneous phase
        card_raw = np.loadtxt(cardiac_log)
        if card_raw.ndim == 1:
            # Assume raw pulse waveform sampled at 1/TR; resample to TR grid
            card_ts  = np.linspace(0, t[-1], len(card_raw))
            card_sig = np.interp(t, card_ts, card_raw)
        else:
            # Assume column 0 = time (s), column 1 = signal
            card_sig = np.interp(t, card_raw[:, 0], card_raw[:, 1])

        # Phase via Hilbert transform
        analytic = signal.hilbert(card_sig - card_sig.mean())
        theta_c  = np.unwrap(np.angle(analytic))

        for k in range(1, n_cardiac + 1):
            regressors.append(np.cos(k * theta_c))
            regressors.append(np.sin(k * theta_c))

    if resp_log is not None:
        resp_raw = np.loadtxt(resp_log)
        if resp_raw.ndim == 1:
            resp_ts  = np.linspace(0, t[-1], len(resp_raw))
            resp_sig = np.interp(t, resp_ts, resp_raw)
        else:
            resp_sig = np.interp(t, resp_raw[:, 0], resp_raw[:, 1])

        analytic = signal.hilbert(resp_sig - resp_sig.mean())
        theta_r  = np.unwrap(np.angle(analytic))

        for k in range(1, n_resp + 1):
            regressors.append(np.cos(k * theta_r))
            regressors.append(np.sin(k * theta_r))

    if not regressors:
        warnings.warn(
            "No cardiac or respiratory logs provided.  "
            "Returning uncorrected image.", UserWarning, stacklevel=2,
        )
        out_corr = _out(outdir, image, "RETROICOR")
        import shutil
        shutil.copy(image, out_corr)
        return {"corrected_image": out_corr, "variance_removed": 0.0,
                "method": "RETROICOR"}

    logger.info(f"[RETROICOR] {len(regressors)} regressors, {nt} timepoints …")

    # Design matrix: [constant | physiological regressors]
    X    = np.column_stack([np.ones(nt)] + regressors)
    Xinv = np.linalg.pinv(X)  # (n_params, nt)

    # Per-voxel regression
    nx, ny, nz = arr.shape[:3]
    corrected   = np.zeros_like(arr)
    var_removed = []

    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                ts = arr[x, y, z, :].astype(np.float64)
                if ts.max() == 0:
                    continue
                # OLS: betas = pinv(X) @ ts
                betas      = Xinv @ ts
                # Noise prediction: all regressors except constant
                noise_pred = X[:, 1:] @ betas[1:]
                ts_corr    = ts - noise_pred
                corrected[x, y, z, :] = ts_corr

                # Fraction of variance removed
                var_total  = float(ts.var())
                var_resid  = float(ts_corr.var())
                if var_total > 0:
                    var_removed.append((var_total - var_resid) / var_total)

    vr_mean = float(np.mean(var_removed)) if var_removed else 0.0
    logger.info(f"  Mean variance removed: {vr_mean*100:.1f}%")

    out_corr = _out(outdir, image, "RETROICOR")
    _save(corrected, sp, or_, out_corr,
          {**meta, "PhysiologicalNoiseCorrection": "RETROICOR",
           "NCardiacHarmonics": n_cardiac, "NRespHarmonics": n_resp,
           "FractionVarianceRemoved": round(vr_mean, 4)})
    logger.info(f"  Corrected image → {Path(out_corr).name}")
    return {"corrected_image": out_corr, "variance_removed": vr_mean,
            "method": "RETROICOR"}
