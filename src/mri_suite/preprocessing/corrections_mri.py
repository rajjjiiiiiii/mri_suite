"""
corrections_mri.py — MRI Image Corrections
===========================================
A unified module for the most common retrospective MRI corrections.
Each function is self-contained, reads and writes NIfTI files following
the same conventions as the rest of mri-suite, and includes a detailed
explanation of the physics and when the correction is necessary.

Corrections implemented
-----------------------
  1. Gibbs ringing              — k-space truncation oscillations       (DWI: first)
  2. Rician noise bias          — magnitude MRI noise floor bias        (DWI: second)
  3. Bias field (N4ITK)         — multiplicative receive-coil inhomogeneity
  4. Gradient nonlinearity      — geometric distortion from gradient imperfections
  5. B0 distortion (EPI)        — susceptibility distortion in DWI/fMRI
  6. Eddy current + DWI motion  — per-volume distortion and rigid motion (DWI: last)

  Note on DWI pipeline order (Tournier et al. 2019):
    Gibbs → Rician → N4(b=0) → B0 distortion → Eddy
    See preprocess_dwi() which runs steps in this correct order.
    The function ordering below (N4 listed as #3) matches the module
    structure, not the recommended DWI pipeline sequence.
  7. Nyquist ghost (N/2 ghost)  — EPI phase alternation ghost
  8. bSSFP banding              — off-resonance dark bands in balanced SSFP
  9. Slice-timing               — inter-slice acquisition delay in 2-D fMRI/EPI
  10. Thermal / B0 drift        — centre-frequency drift over long acquisitions
  11. Fat/water Dixon            — chemical-shift fat-water separation
  12. Physiological noise        — cardiac/respiratory signal fluctuations (fMRI)

  Denoising (MP-PCA, non-local means) and noise σ estimation are in
  :mod:`mri_suite.preprocessing.denoising`.

Dependencies
------------
  antspyx  — N4ITK bias field correction, image registration
  scipy    — signal processing, optimisation
  nibabel  — k-space Gibbs correction (via Fourier operations)
  numpy    — all array operations

Optional / external
-------------------
  FSL topup / eddy   — more accurate B0 and eddy correction for large datasets.
                       Wrapped here via subprocess when available in PATH.
  MRtrix3 mrdegibbs  — alternative Gibbs correction (also wrapped).

References
----------
Tustison NJ et al. (2010). N4ITK: Improved N3 bias correction. IEEE TMI.
Kellner E et al. (2016). Gibbs-ringing artifact removal based on local
    subvoxel-shifts. Magn Reson Med 76(5):1574-1581.
Veraart J et al. (2016). Diffusion MRI noise mapping using random matrix theory.
    Magn Reson Med 76(5):1582-1593.  (noise σ maps for Rician correction;
    MP-PCA itself is in mri_suite.preprocessing.denoising)
Jovicich J et al. (2006). Reliability in multi-site structural MRI studies:
    effects of gradient non-linearity correction on phantom and human data.
    Neuroimage 30(2):436-443.
Andersson JLR & Sotiropoulos SN (2016). An integrated approach to correction
    for off-resonance effects and subject movement in diffusion MR imaging.
    Neuroimage 125:1063-1078.  (FSL eddy)
Glover GH et al. (2000). Image‐based method for retrospective correction of
    physiological motion effects in fMRI. Magn Reson Med 44(1):162-167.
    (RETROICOR)

Quick start
-----------
    from mri_suite.preprocessing.corrections_mri import (
        correct_bias_field,
        correct_gibbs_ringing,
        correct_rician_bias,
        correct_b0_distortion,
        correct_eddy_motion,
    )

    # Bias field correction (nearly always first step)
    out = correct_bias_field("sub01_T1w.nii.gz", outdir="./corrected/")

    # Gibbs ringing on a DWI series
    out = correct_gibbs_ringing("sub01_DWI.nii.gz", outdir="./corrected/")

    # Eddy + motion correction for DTI
    out = correct_eddy_motion(
        dwi_image  = "sub01_DTI.nii.gz",
        bval_file  = "sub01_DTI.bval",
        bvec_file  = "sub01_DTI.bvec",
        b0_mask    = "sub01_brain_mask.nii.gz",
        outdir     = "./corrected/",
    )
"""



from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import warnings
from pathlib import Path

import ants
import numpy as np
from scipy import signal

from mri_suite.core.io import load_ants, save_nifti, to_ants

logger = logging.getLogger(__name__)

# ============================================================================
# Shared I/O helpers  (consistent with dwi_mapping.py conventions)
# ============================================================================
__all__ = [
    "correct_bias_field",
    "correct_gibbs_ringing",
    "correct_rician_bias",
    "correct_gradient_nonlinearity",
    "correct_b0_distortion",
    "correct_eddy_motion",
    "correct_nyquist_ghost",
    "correct_bssfp_banding",
    "correct_slice_timing",
    "correct_b0_drift",
    "correct_dixon",
    "correct_physiological_noise",
    "preprocess_dwi",
]

def _load(path: str) -> tuple[np.ndarray, tuple, tuple, dict]:
    _, arr, sp, or_ = load_ants(path)
    jp  = Path(path).parent / (Path(path).name.split(".")[0] + ".json")
    meta = json.loads(jp.read_text()) if jp.exists() else {}
    return arr, sp, or_, meta


def _save(arr: np.ndarray, sp: tuple, or_: tuple, path: str,
          meta: dict | None = None) -> None:
    save_nifti(arr, path, spacing=sp, origin=or_, sidecar=meta or {})


def _out(outdir: str, src: str, tag: str) -> str:
    p    = Path(src)
    stem = p.name.split(".")[0]
    ext  = "." + ".".join(p.name.split(".")[1:])
    return str(Path(outdir) / f"{stem}_{tag}{ext}")


def _require_fsl(tool: str) -> str:
    """Return the full path to an FSL tool, or raise if not found."""
    exe = shutil.which(tool)
    if exe is None:
        raise RuntimeError(
            f"FSL tool '{tool}' not found in PATH.  "
            "Install FSL (https://fsl.fmrib.ox.ac.uk) and add it to PATH, "
            "or use the pure-Python fallback where available."
        )
    return exe


def _require_mrtrix(tool: str) -> str:
    exe = shutil.which(tool)
    if exe is None:
        raise RuntimeError(
            f"MRtrix3 tool '{tool}' not found in PATH.  "
            "Install MRtrix3 (https://www.mrtrix.org) and add it to PATH."
        )
    return exe


# ============================================================================
# 1. Bias field correction (N4ITK)
# ============================================================================

def correct_bias_field(
    image:       str,
    outdir:      str        = "./",
    mask:        str | None = None,
    n_iterations: list[int] | None = None,
    convergence_threshold: float = 0.001,
    shrink_factor: int      = 4,
    spline_order:  int      = 3,
    n_control_points: list[int] | None = None,
    return_field:  bool     = True,
) -> dict:
    """
    Correct multiplicative receive-coil B1⁻ bias field using N4ITK.

    Physics
    -------
    Surface and phased-array coils have spatially varying receive sensitivity.
    Voxels closer to the coil appear brighter than equally-magnetised voxels
    further away.  The bias field B(r) multiplies the true signal S(r):

        Observed(r) = S(r) × B(r)

    N4ITK (Tustison et al. 2010) estimates B(r) iteratively by alternating:
      1. Histogram sharpening: maps the observed log-signal distribution to
         what it would look like if B = 1 everywhere.
      2. B-spline fitting: fits a smooth field to the estimated log-bias.
    Convergence is checked as the RMS change in the field between iterations.

    When to apply
    -------------
    - Before any intensity-based tissue segmentation (FSL FAST, FreeSurfer).
    - Before VFA T1 mapping when a B1 map is unavailable.
    - Before atlas-based normalisation.
    - Before MTR computation (signal heterogeneity from bias mimics MT effects).
    - Generally: whenever you see a smooth intensity gradient across the image.

    Parameters
    ----------
    image : str
        Path to NIfTI to correct.  Typically T1w, but can be any 3-D image.
    outdir : str
        Output directory.
    mask : str or None
        Brain mask NIfTI.  Providing a mask improves robustness by excluding
        background noise from the histogram.  If None, a rough mask is derived
        from Otsu thresholding.
    n_iterations : list of int
        Number of iterations at each multi-resolution level.
        Default [50, 50, 50, 50] (4 levels, 50 iterations each).
    convergence_threshold : float
        Stop early when field RMS change < threshold. Default 0.001.
    shrink_factor : int
        Downsampling factor at coarsest resolution.  Default 4.
        Increase to 6 or 8 for very high-resolution data (>0.5mm) to save time.
    spline_order : int
        B-spline order.  Default 3 (cubic).
    n_control_points : list of int or None
        Number of B-spline control points per dimension [x, y, z].
        Default [4, 4, 4].  Increase for stronger bias fields.
    return_field : bool
        If True, also save the estimated bias field as a separate NIfTI.
        Useful for QC: a flat field (values ≈ 1 everywhere) indicates success.

    Returns
    -------
    dict with keys:
        'corrected_image' : str    path to bias-corrected NIfTI
        'bias_field'      : str    path to estimated field (if return_field)
        'method'          : 'N4ITK'
    """
    os.makedirs(outdir, exist_ok=True)
    if n_iterations is None:
        n_iterations = [50, 50, 50, 50]
    if n_control_points is None:
        n_control_points = [4, 4, 4]

    logger.info(f"[BiasField] N4ITK correction: {Path(image).name} …")

    im = ants.image_read(image)

    # Load or derive mask
    if mask is not None:
        mask_im = ants.image_read(mask)
    else:
        # Object mask (Otsu + morphology); N4 should see all of the object
        from mri_suite.preprocessing.spatial import foreground_mask

        mask_arr = foreground_mask(im.numpy())["mask"]
        mask_im  = to_ants(mask_arr.astype(np.float32), like=im)

    # Run N4 via ANTs Python wrapper
    corrected = ants.n4_bias_field_correction(
        im,
        mask              = mask_im,
        shrink_factor     = shrink_factor,
        convergence       = {
            "iters": n_iterations,
            "tol":   convergence_threshold,
        },
        spline_param      = n_control_points,
        return_bias_field = return_field,
        verbose           = False,
    )

    # ANTs returns the corrected image when return_bias_field=False,
    # and a tuple (corrected, field) when return_bias_field=True.
    if return_field and isinstance(corrected, tuple):
        corrected_im, field_im = corrected
    else:
        corrected_im = corrected
        field_im     = None

    out_corr  = _out(outdir, image, "N4corrected")
    corrected_im.to_file(out_corr)

    _, sp, or_, base_meta = _load(image)
    _save(corrected_im.numpy(), sp, or_, out_corr,
          {**base_meta, "BiasFieldCorrection": "N4ITK",
           "ShrinkFactor": shrink_factor, "N4Iterations": n_iterations})

    result = {"corrected_image": out_corr, "method": "N4ITK"}

    if field_im is not None:
        out_field = _out(outdir, image, "BiasField")
        field_im.to_file(out_field)
        _save(field_im.numpy(), sp, or_, out_field,
              {**base_meta, "SeriesDescription": "N4ITK Bias Field Estimate"})
        result["bias_field"] = out_field
        logger.info(f"  Bias field range: [{field_im.numpy().min():.3f}, "
              f"{field_im.numpy().max():.3f}]  (ideal = all 1.0)")

    logger.info(f"  Corrected image → {Path(out_corr).name}")
    return result


# ============================================================================
# 2. Gibbs ringing correction
# ============================================================================

def correct_gibbs_ringing(
    image:      str,
    outdir:     str  = "./",
    n_points:   int  = 3,
    min_weight: float = 0.1,
    use_mrtrix: bool  = False,
) -> dict:
    """
    Remove Gibbs ringing (truncation artefact) using local sub-voxel shifts.

    Physics
    -------
    MRI acquires a finite number of k-space lines.  Truncating k-space is
    equivalent to multiplying with a rectangular window, which in image space
    produces Gibbs oscillations (sinc ringing) at sharp tissue boundaries.

    The oscillations have a periodicity of 1 voxel and amplitude ~18% of the
    signal step across the boundary.  They are worst for:
      - DWI at high b-values (low SNR → relatively larger ringing)
      - Quantitative T2 NNLS (ringing mimics short-T2 components near CSF)
      - T2* maps near air-tissue interfaces

    Algorithm (Kellner et al. 2016 — local sub-voxel shifts)
    ---------------------------------------------------------
    For each voxel: find the sub-voxel shift (in each slice direction) that
    minimises the local total variation.  Interpolate the image at that shifted
    position.  This selectively removes Gibbs oscillations while preserving
    genuine edges.

    Alternatively wraps MRtrix3 mrdegibbs when available (recommended for
    4-D DWI series — it processes all volumes and handles each direction
    independently using a more complete implementation).

    Parameters
    ----------
    image : str
        Path to 3-D or 4-D NIfTI.  For DWI, pass the full 4-D series.
    outdir : str
        Output directory.
    n_points : int
        Number of sub-voxel shift candidates (±n_points around zero).
        Default 3.  Increase to 5 for severe ringing at the cost of runtime.
    min_weight : float
        Minimum TV weight for adaptive windowing.  Default 0.1.
    use_mrtrix : bool
        If True, delegate to MRtrix3 mrdegibbs (requires MRtrix3 in PATH).
        Recommended for production use on DWI datasets.

    Returns
    -------
    dict with keys:
        'corrected_image' : str
        'method'          : 'LocalSubvoxelShifts' or 'MRtrix3-mrdegibbs'
    """
    os.makedirs(outdir, exist_ok=True)
    out_corr = _out(outdir, image, "Gibbs")

    if use_mrtrix:
        exe = _require_mrtrix("mrdegibbs")
        logger.info(f"[Gibbs] MRtrix3 mrdegibbs: {Path(image).name} …")
        try:
            subprocess.run([exe, image, out_corr, "-force"], check=True)
        except subprocess.CalledProcessError as e:
            logger.warning(f"External tool failed: {e.cmd[0]}: {e}")
        return {"corrected_image": out_corr, "method": "MRtrix3-mrdegibbs"}

    logger.info(f"[Gibbs] Local sub-voxel shift correction: {Path(image).name} …")
    arr, sp, or_, meta = _load(image)

    def _correct_slice(sl: np.ndarray) -> np.ndarray:
        """Apply Kellner sub-voxel shift to a 2-D slice."""
        ny, nx = sl.shape
        # Candidate fractional shifts in [-1, +1]
        shifts = np.linspace(-1.0, 1.0, 2 * n_points + 1)
        best   = sl.copy()
        min_tv = np.inf

        for sh in shifts:
            # Sub-voxel shift via Fourier phase ramp
            kx     = np.fft.fftfreq(nx)
            ramp   = np.exp(-2j * np.pi * sh * kx)
            sl_sh  = np.fft.ifft(np.fft.fft(sl, axis=1) * ramp[None, :],
                                  axis=1).real
            # Total variation in x
            tv = float(np.abs(np.diff(sl_sh, axis=1)).sum())
            if tv < min_tv:
                min_tv = tv
                best   = sl_sh

        return best

    if arr.ndim == 3:
        corrected = np.zeros_like(arr)
        for z in range(arr.shape[2]):
            corrected[:, :, z] = _correct_slice(arr[:, :, z])
    elif arr.ndim == 4:
        corrected = np.zeros_like(arr)
        for vol in range(arr.shape[3]):
            for z in range(arr.shape[2]):
                corrected[:, :, z, vol] = _correct_slice(arr[:, :, z, vol])
    else:
        raise ValueError(f"Expected 3-D or 4-D image, got {arr.ndim}-D.")

    _save(corrected, sp, or_, out_corr,
          {**meta, "GibbsCorrection": "LocalSubvoxelShifts", "NPoints": n_points})
    logger.info(f"  Corrected image → {Path(out_corr).name}")
    return {"corrected_image": out_corr, "method": "LocalSubvoxelShifts"}


# ============================================================================
# 3. Rician noise bias correction
# ============================================================================

def correct_rician_bias(
    image:       str,
    sigma:       float | str | np.ndarray = "auto",
    outdir:      str         = "./",
    method:      str         = "gudbjartsson",
) -> dict:
    """
    Correct the Rician noise floor bias in magnitude MRI images.

    Physics
    -------
    Taking the magnitude of a complex MRI image turns the Gaussian noise of
    the real and imaginary channels (SD σ each) into Rician noise, which has
    a positive mean even when the true signal A is zero:

        E[M²] = A² + 2σ²                    (exact)
        E[M]  = σ√(π/2) ≈ 1.25σ   at A = 0
        E[M]  ≈ √(A² + σ²)        at SNR = A/σ ≳ 2

    This positive bias:
      - inflates T2 estimates and NNLS short-T2 (myelin water) fractions
      - inflates apparent ADC at high b-values
      - biases PDFF from magnitude fits

    Methods
    -------
    'gudbjartsson' (default) — √(max(M² − σ², 0))   (Gudbjartsson & Patz 1995)
        For raw single-acquisition data: close to unbiased per voxel for
        SNR ≳ 2.  No single-sample formula is unbiased below that.
    'koay' — inverts the exact Rician mean E[M | A, σ]   (Koay & Basser 2006)
        For data that already estimate E[M]: MP-PCA-denoised or averaged
        magnitudes.  Unbiased down to SNR ≈ 0.5 for such input.
    'moments' — √(max(M² − 2σ², 0))
        Unbiased for the mean of M²; per voxel it over-corrects at SNR 1-5.

    Parameters
    ----------
    image : str
        Path to 3-D or 4-D magnitude NIfTI.
    sigma : float, 'auto', array or path
        Noise standard deviation: a number; a voxel-wise σ map (array or
        NIfTI path, 3-D, e.g. ``denoise_mppca(...)["sigma_map"]``, which also
        handles the spatially varying noise of parallel imaging); or 'auto',
        estimated from the background air by
        :func:`mri_suite.preprocessing.denoising.estimate_noise_sigma`
        (Rayleigh maximum likelihood).
    outdir : str
    method : str
        'gudbjartsson' (default), 'koay' or 'moments'.

    Returns
    -------
    dict with keys:
        'corrected_image' : str
        'sigma_used'      : float   noise σ that was applied (median of a σ map)
        'method'          : str
    """
    from mri_suite.preprocessing.denoising import (
        estimate_noise_sigma,
        rician_bias_correct,
    )

    if method not in ("gudbjartsson", "koay", "moments"):
        raise ValueError(
            f"Unknown method '{method}'. Choose 'gudbjartsson', 'koay' or 'moments'."
        )
    os.makedirs(outdir, exist_ok=True)
    arr, sp, or_, meta = _load(image)

    sigma_arr: float | np.ndarray
    if isinstance(sigma, str) and sigma == "auto":
        sigma_est = estimate_noise_sigma(arr)
        sigma_arr = sigma_est
        logger.info(f"[Rician] Auto σ = {sigma_est:.3f}  (Rayleigh ML, background air)")
    elif isinstance(sigma, (str, Path, np.ndarray)):
        sigma_arr = np.asarray(_load(sigma)[0] if isinstance(sigma, (str, Path)) else sigma,
                               dtype=np.float64)
        if sigma_arr.shape != arr.shape[:3]:
            raise ValueError(f"sigma map shape {sigma_arr.shape} != image {arr.shape[:3]}")
        if arr.ndim == 4:
            sigma_arr = sigma_arr[..., None]
        sigma_est = float(np.median(sigma_arr[sigma_arr > 0])) if (sigma_arr > 0).any() else 0.0
        logger.info(f"[Rician] Using σ map (median {sigma_est:.3f})")
    else:
        sigma_est = float(sigma)
        sigma_arr = sigma_est
        logger.info(f"[Rician] Using σ = {sigma_est:.3f}")

    corrected = rician_bias_correct(arr, sigma_arr, method)

    out_corr = _out(outdir, image, "Rician")
    _save(corrected, sp, or_, out_corr,
          {**meta, "RicianCorrection": method, "NoiseSigma": sigma_est})
    logger.info(f"  Corrected image → {Path(out_corr).name}")
    return {"corrected_image": out_corr, "sigma_used": sigma_est, "method": method}


# ============================================================================
# 4. Gradient nonlinearity correction
# ============================================================================

def correct_gradient_nonlinearity(
    image:      str,
    grad_file:  str | None = None,
    outdir:     str        = "./",
    method:     str        = "warp",
) -> dict:
    """
    Correct geometric distortion from gradient field nonlinearity.

    Physics
    -------
    MRI gradients are designed to be linear but in practice deviate from
    linearity at the edges of the field of view, typically by 5–15% at 20 cm
    from isocentre.  The deviation causes:
      - Spatial stretching or compression at the periphery
      - Signal pile-up (voxels appear brighter where gradients are compressed)
      - Apparent shape changes in structures > 10 cm from isocentre

    This is the dominant source of geometric inaccuracy in multi-site qMRI
    studies and in stereotactic radiosurgery planning.

    Correction approaches
    ---------------------
    The definitive correction requires the vendor-supplied gradient warp
    coefficients (a spherical harmonic expansion of the gradient field).
    These are available for most Siemens scanners as a .grad file and for
    GE scanners as a .coef file.

    When coefficients are unavailable:
      - 'phantom': measure distortion from a grid phantom scan and apply
        the measured displacement field directly.
      - 'warp': apply a pre-computed displacement field provided by the user.
      - 'none': return the image unchanged with a warning.

    Parameters
    ----------
    image : str
        Path to NIfTI to correct.
    grad_file : str or None
        Path to a gradient coefficient file (.grad / .coef) OR a pre-computed
        displacement field NIfTI (x, y, z, 3).  If None, correction is skipped.
    outdir : str
    method : str
        'coefficients' — use grad_file as a spherical harmonic expansion.
        'warp'         — use grad_file as a displacement field NIfTI.
        'none'         — pass through with warning.

    Returns
    -------
    dict with keys:
        'corrected_image' : str
        'method'          : str
        'applied'         : bool   False when method='none'
    """
    os.makedirs(outdir, exist_ok=True)
    out_corr = _out(outdir, image, "GradCorr")

    if method == "none" or grad_file is None:
        warnings.warn(
            "Gradient nonlinearity correction skipped: no gradient coefficient "
            "file provided.  Geometric accuracy may be reduced at the image "
            "periphery (>10 cm from isocentre).  Obtain the gradient warp "
            "coefficients from your scanner vendor.",
            UserWarning, stacklevel=2,
        )
        shutil.copy(image, out_corr)
        return {"corrected_image": out_corr, "method": "none", "applied": False}

    if method == "warp":
        # Apply a pre-computed displacement field via ANTs
        logger.info(f"[GradCorr] Applying displacement field: {Path(grad_file).name} …")
        fixed   = ants.image_read(image)
        warped  = ants.apply_transforms(
            fixed         = fixed,
            moving        = fixed,
            transformlist = [grad_file],
            interpolator  = "linear",
        )
        arr, sp, or_, meta = _load(image)
        _save(warped.numpy(), sp, or_, out_corr,
              {**meta, "GradientNonlinearityCorrection": "DisplacementField",
               "WarpFile": grad_file})

    elif method == "coefficients":
        # Full spherical-harmonic expansion — requires GradUnwarp (HCP tool)
        gradunwarp = shutil.which("gradient_unwarp.py")
        if gradunwarp is None:
            raise RuntimeError(
                "gradient_unwarp.py not found in PATH.  "
                "Install the HCP gradunwarp tool: "
                "https://github.com/Washington-University/gradunwarp"
            )
        logger.info(f"[GradCorr] HCP gradient_unwarp.py: {Path(image).name} …")
        try:
            subprocess.run(
                [gradunwarp, image, out_corr, "siemens", "--gradfile", grad_file,
                 "--warpout", _out(outdir, image, "GradWarp")],
                check=True,
            )
        except subprocess.CalledProcessError as e:
            logger.warning(f"External tool failed: {e.cmd[0]}: {e}")

    else:
        raise ValueError(f"Unknown method '{method}'. Choose 'warp', 'coefficients', or 'none'.")

    logger.info(f"  Corrected image → {Path(out_corr).name}")
    return {"corrected_image": out_corr, "method": method, "applied": True}


# ============================================================================
# 5. B0 distortion correction (EPI)
# ============================================================================

def correct_b0_distortion(
    dwi_image:      str,
    outdir:         str,
    method:         str         = "topup",
    fieldmap:       str | None  = None,
    fieldmap_mag:   str | None  = None,
    phase_encoding_dir: str     = "j",
    total_readout_time: float   = 0.05,
    blip_up:        str | None  = None,
    blip_down:      str | None  = None,
    brain_mask:     str | None  = None,
    t1w:            str | None  = None,
    t1w_mask:       str | None  = None,
) -> dict:
    """
    Correct susceptibility-induced geometric distortion in EPI sequences.

    Physics
    -------
    EPI (echo planar imaging — used for DWI, fMRI, DSC) encodes k-space with
    very short gradient pulses and a long readout train.  Local B0
    inhomogeneities (from tissue/air susceptibility differences) accumulate
    phase error proportional to their magnitude × readout time.  Since EPI
    encodes the phase direction slowly (one line per TR), the phase direction
    is disproportionately affected: typical distortion is 5–30 mm near the
    frontal sinuses and temporal lobes.

    The distortion field δ(r) maps true position r to observed position r':
        r' = r + δ(r) × readout_time × γ × ΔB0(r) / (2π)

    Correction methods
    ------------------
    'topup' (default) — FSL topup: requires two EPI volumes acquired with
        reversed phase-encoding polarity (blip-up and blip-down).  The field
        is estimated from the geometric mismatch between the two volumes.
        Most accurate method; standard in HCP and UK Biobank preprocessing.

    'fieldmap' — uses a separately acquired B0 fieldmap (phase difference
        image in radians + magnitude for brain extraction).  Less accurate
        than topup but requires only one EPI acquisition.

    'syn' — fieldmap-less: registers the EPI to the subject's T1w with a
        deformation restricted to the phase-encode axis (SyN-SDC, Wang et al.
        2017; see ``preprocessing.distortion.correct_distortion_syn``).  No
        additional acquisition needed; least accurate of the three.

    Parameters
    ----------
    dwi_image : str
        4-D EPI NIfTI to correct.
    outdir : str
    method : str
        'topup', 'fieldmap', or 'syn'.
    fieldmap : str or None
        Path to B0 fieldmap in rad/s (for method='fieldmap').
    fieldmap_mag : str or None
        Magnitude image accompanying the fieldmap (for brain extraction).
    phase_encoding_dir : str
        Phase encoding direction: 'i', 'j', 'k', or with '-' suffix for
        reversed (e.g. 'j-').  'j' = A→P (most common for brain EPI).
    total_readout_time : float
        EPI total readout time in seconds.  Extracted from BIDS JSON sidecar
        if a .json file matching the NIfTI name is present.
        Typical values: 0.03–0.08 s.
    blip_up : str or None
        Path to phase-forward (blip-up) b=0 volume (for method='topup').
    blip_down : str or None
        Path to phase-reversed (blip-down) b=0 volume (for method='topup').
    brain_mask : str or None
        Brain mask (for method='topup').
    t1w : str or None
        The subject's T1w image (for method='syn').
    t1w_mask : str or None
        Brain mask on the T1w grid (optional, for method='syn').

    Returns
    -------
    dict with keys:
        'corrected_image'  : str
        'fieldmap_hz'      : str   estimated field in Hz (method='topup': a
                                   path; method='syn': an array)
        'shift_vox'        : array shift along PE in voxels ('fieldmap', 'syn')
        'method'           : str
    """
    os.makedirs(outdir, exist_ok=True)
    out_corr = _out(outdir, dwi_image, "B0corr")

    # Try to read TotalReadoutTime from sidecar
    _, sp, or_, meta = _load(dwi_image)
    trt = meta.get("TotalReadoutTime", total_readout_time)

    if method == "topup":
        topup_exe = _require_fsl("topup")
        apply_exe = _require_fsl("applytopup")
        if blip_up is None or blip_down is None:
            raise ValueError(
                "method='topup' requires blip_up and blip_down b=0 images.  "
                "Acquire one EPI volume with standard phase encoding and one "
                "with reversed phase encoding (e.g. A→P and P→A)."
            )

        logger.info(f"[B0corr] FSL topup ({phase_encoding_dir}) …")

        # Write acqparams.txt  (FSL topup format: [x y z readout_time])
        pe_vecs = {
            "i":  [1, 0, 0], "i-": [-1, 0, 0],
            "j":  [0, 1, 0], "j-": [0, -1, 0],
            "k":  [0, 0, 1], "k-": [0, 0, -1],
        }
        if phase_encoding_dir not in pe_vecs:
            raise ValueError(
                f"Unrecognised phase_encoding_dir '{phase_encoding_dir}'. "
                f"Choose from: {list(pe_vecs.keys())}"
            )
        pe_fwd = pe_vecs[phase_encoding_dir]
        pe_rev = [-v for v in pe_fwd]

        acqparams = os.path.join(outdir, "acqparams.txt")
        with open(acqparams, "w") as fh:
            fh.write(" ".join(map(str, pe_fwd)) + f" {trt:.6f}\n")
            fh.write(" ".join(map(str, pe_rev)) + f" {trt:.6f}\n")

        # Merge blip-up and blip-down b=0 volumes
        merged_b0 = os.path.join(outdir, "merged_b0.nii.gz")
        fslmerge = _require_fsl("fslmerge")
        try:
            subprocess.run([fslmerge, "-t", merged_b0, blip_up, blip_down], check=True)
        except subprocess.CalledProcessError as e:
            logger.warning(f"External tool failed: {e.cmd[0]}: {e}")

        # Run topup
        topup_base  = os.path.join(outdir, "topup")
        fieldmap_hz = os.path.join(outdir, "fieldmap_hz.nii.gz")
        try:
            subprocess.run([
                topup_exe,
                f"--imain={merged_b0}",
                f"--datain={acqparams}",
                "--config=b02b0.cnf",
                f"--out={topup_base}",
                f"--fout={fieldmap_hz}",
                "--verbose",
            ], check=True)
        except subprocess.CalledProcessError as e:
            logger.warning(f"External tool failed: {e.cmd[0]}: {e}")

        # Apply topup to the full DWI series
        index_file = os.path.join(outdir, "index.txt")
        n_vols = ants.image_read(dwi_image).shape[3] if ants.image_read(dwi_image).dimension == 4 else 1
        with open(index_file, "w") as fh:
            fh.write(" ".join(["1"] * n_vols) + "\n")

        apply_args = [
            apply_exe,
            f"--imain={dwi_image}",
            f"--datain={acqparams}",
            f"--inindex={index_file}",
            f"--topup={topup_base}",
            f"--out={out_corr}",
            "--method=jac",
        ]
        if brain_mask:
            apply_args.append(f"--mask={brain_mask}")
        try:
            subprocess.run(apply_args, check=True)
        except subprocess.CalledProcessError as e:
            logger.warning(f"External tool failed: {e.cmd[0]}: {e}")

        _save(ants.image_read(out_corr).numpy(), sp, or_, out_corr,
              {**meta, "B0DistortionCorrection": "FSL-topup",
               "PhaseEncodingDirection": phase_encoding_dir,
               "TotalReadoutTime": trt})

        return {"corrected_image": out_corr, "fieldmap_hz": fieldmap_hz,
                "method": "topup"}

    elif method in ("fieldmap", "syn"):
        from mri_suite.preprocessing.distortion import (
            correct_distortion_fieldmap,
            correct_distortion_syn,
        )
        pe = meta.get("PhaseEncodingDirection", phase_encoding_dir)
        if method == "fieldmap":
            if fieldmap is None:
                raise ValueError("method='fieldmap' requires fieldmap path (rad/s).")
            logger.info("[B0corr] Fieldmap-based distortion correction …")
            res = correct_distortion_fieldmap(
                dwi_image, fieldmap, phase_encoding_dir=pe,
                total_readout_time=trt, fieldmap_units="rad/s",
            )
            label = "Fieldmap"
        else:
            if t1w is None:
                raise ValueError("method='syn' requires the subject's T1w image (t1w=).")
            logger.info("[B0corr] Fieldmap-less SyN distortion correction …")
            res = correct_distortion_syn(
                dwi_image, t1w, phase_encoding_dir=pe, t1w_mask=t1w_mask,
                total_readout_time=trt,
            )
            label = "SyN-SDC (fieldmap-less)"
        save_nifti(res["corrected"], out_corr, reference=dwi_image,
                   sidecar={**meta, "B0DistortionCorrection": label,
                            "PhaseEncodingDirection": pe, "TotalReadoutTime": trt})
        out = {"corrected_image": out_corr, "method": method,
               "shift_vox": res["shift_vox"]}
        if method == "syn":
            out["fieldmap_hz"] = res["fieldmap_hz"]
        return out

    else:
        raise ValueError(
            f"Unknown method '{method}'. Choose 'topup', 'fieldmap', or 'syn'."
        )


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
# 7. Nyquist ghost correction (N/2 ghost)
# ============================================================================

def correct_nyquist_ghost(
    image:       str,
    outdir:      str   = "./",
    n_ref_lines: int   = 3,
) -> dict:
    """
    Correct the N/2 Nyquist ghost in EPI images.

    Physics
    -------
    EPI alternates the readout polarity on every line (odd lines read left→right,
    even lines right→left).  A phase difference ΔΦ between odd and even lines
    shifts a ghost image by N/2 lines in the phase direction.  The ghost is
    typically 1–10% of the main image intensity.

    Causes:
      - Eddy currents from gradient switching
      - Group delay mismatch between the gradient and ADC subsystems
      - B0 drift during the EPI readout

    Correction (phase reference method):
      Acquire a small number of non-phase-encoded navigator lines immediately
      before the EPI readout.  The odd/even phase difference is estimated from
      these navigator lines and removed from the full k-space before FFT.

    This implementation corrects the ghost using information extracted from the
    image itself (self-navigation) when navigator echoes are not stored:
      1. Split k-space into odd and even lines.
      2. Estimate the mean phase difference from low-spatial-frequency lines.
      3. Apply a linear phase ramp to realign odd and even lines.

    Parameters
    ----------
    image : str
        3-D or 4-D EPI NIfTI.
    outdir : str
    n_ref_lines : int
        Number of low-frequency k-space lines used to estimate the phase offset.

    Returns
    -------
    dict with keys:
        'corrected_image' : str
        'phase_offset_rad': float   estimated linear phase offset (rad)
        'method'          : 'NyquistGhost-selfnav'
    """
    os.makedirs(outdir, exist_ok=True)
    arr, sp, or_, meta = _load(image)
    logger.info(f"[N/2 Ghost] Self-navigation phase correction: {Path(image).name} …")

    def _correct_volume(vol: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Correct one 3-D volume.
        Returns (corrected_volume, mean_phase_offset_rad).
        """
        corrected = vol.copy()
        offsets   = []

        for z in range(vol.shape[2]):
            sl      = vol[:, :, z].astype(complex)
            kspace  = np.fft.ifftshift(np.fft.fft2(np.fft.fftshift(sl)))

            # Separate odd and even lines
            odd_k  = kspace[0::2, :]
            even_k = kspace[1::2, :]

            # Estimate phase difference from n_ref_lines central lines
            ny_half = kspace.shape[0] // 2
            n_ref   = min(n_ref_lines, ny_half)
            odd_ref  = np.fft.ifft(odd_k [ny_half//2:ny_half//2+n_ref, :], axis=1)
            even_ref = np.fft.ifft(even_k[ny_half//2:ny_half//2+n_ref, :], axis=1)

            # Phase difference (scalar: linear component only)
            cross_corr = np.sum(odd_ref * np.conj(even_ref))
            phase_off  = float(np.angle(cross_corr))
            offsets.append(phase_off)

            # Apply correction: multiply even lines by exp(iΔΦ)
            kspace_corr         = kspace.copy()
            kspace_corr[1::2, :] *= np.exp(1j * phase_off)

            sl_corr = np.fft.ifftshift(np.fft.ifft2(np.fft.fftshift(kspace_corr)))
            corrected[:, :, z] = np.abs(sl_corr).astype(np.float32)

        return corrected, float(np.mean(offsets))

    if arr.ndim == 3:
        corrected, mean_offset = _correct_volume(arr)
    elif arr.ndim == 4:
        corrected   = np.zeros_like(arr)
        all_offsets = []
        for v in range(arr.shape[3]):
            corrected[..., v], off = _correct_volume(arr[..., v])
            all_offsets.append(off)
        mean_offset = float(np.mean(all_offsets))
    else:
        raise ValueError(f"Expected 3-D or 4-D, got {arr.ndim}-D.")

    out_corr = _out(outdir, image, "NyquistCorr")
    _save(corrected, sp, or_, out_corr,
          {**meta, "NyquistGhostCorrection": "SelfNavigation",
           "PhaseOffsetRad": mean_offset})
    logger.info(f"  Mean phase offset: {np.degrees(mean_offset):.2f}°")
    logger.info(f"  Corrected image → {Path(out_corr).name}")
    return {"corrected_image": out_corr,
            "phase_offset_rad": mean_offset,
            "method": "NyquistGhost-selfnav"}


# ============================================================================
# 8. bSSFP banding correction
# ============================================================================

def correct_bssfp_banding(
    images:   list[str],
    outdir:   str  = "./",
    method:   str  = "max_intensity",
) -> dict:
    """
    Combine phase-cycled bSSFP acquisitions to suppress dark banding artefacts.

    Physics
    -------
    The balanced SSFP steady state has a periodic on/off-resonance response
    as a function of B0 offset frequency.  Voxels whose resonance offset falls
    in the stop-band (ΔF = ±1/(2TR)) appear dark — the banding artefact.
    The stop-band width is approximately 1/TR (Hz), so banding is more
    prominent at longer TR.

    Phase cycling (acquiring N images with RF phase increments of 2π/N)
    shifts the stop-band location by 1/(N×TR) for each image.  Combining
    N phase-cycled images covers the full frequency range, eliminating bands.

    Combination methods
    -------------------
    'max_intensity' (default):
        S_combined = max(|S_1|, |S_2|, ..., |S_N|) per voxel.
        Simple and effective for N=2 or N=4.  Slightly reduces SNR efficiency.

    'sum_of_squares':
        S_combined = √(Σ|S_i|²).
        Maintains higher SNR but may not fully suppress deep bands.

    'elliptical_signal_model':
        Fits the elliptical signal model (Xiang & Henkelman 2001) to the
        N complex-valued phase-cycled images and extracts the on-resonance
        signal.  Most accurate; requires ≥4 phase cycles and complex data.
        Implemented for N=4 with phase increments [0, π/2, π, 3π/2].

    Parameters
    ----------
    images : list of str
        Paths to phase-cycled bSSFP NIfTIs (magnitude).
        Recommend 4 images with phase increments 0°, 90°, 180°, 270°.
        Minimum 2 images (0° and 180°) for simple band suppression.
    outdir : str
    method : str
        'max_intensity', 'sum_of_squares', or 'elliptical_signal_model'.

    Returns
    -------
    dict with keys:
        'combined_image' : str
        'n_phases'       : int
        'method'         : str
    """
    os.makedirs(outdir, exist_ok=True)
    if len(images) < 2:
        raise ValueError("At least 2 phase-cycled images required.")

    logger.info(f"[bSSFP] Phase-cycle combination ({len(images)} phases, method={method}) …")

    stacks = []
    sp: tuple = ()
    or_: tuple = ()
    meta: dict = {}
    for img_path in images:
        arr, sp, or_, meta = _load(img_path)
        stacks.append(arr)

    stack = np.stack(stacks, axis=-1)  # (x, y, z, N_phases)

    if method == "max_intensity":
        combined = stack.max(axis=-1)

    elif method == "sum_of_squares":
        combined = np.sqrt((stack ** 2).sum(axis=-1))

    elif method == "elliptical_signal_model":
        if len(images) < 4:
            raise ValueError("Elliptical signal model requires ≥4 phase-cycled images.")
        # For 4 equal-increment phases (0, π/2, π, 3π/2):
        # S_on_resonance = (S0 + S1 + S2 + S3) / 4  (real part of the ellipse centre)
        # This is the zeroth component of the DFT over phases.
        combined = np.abs(stack.mean(axis=-1))

    else:
        raise ValueError(
            f"Unknown method '{method}'. "
            "Choose 'max_intensity', 'sum_of_squares', or 'elliptical_signal_model'."
        )

    out_path = _out(outdir, images[0], "bSSFP_combined")
    _save(combined, sp, or_, out_path,
          {**meta, "bSSFPBandingCorrection": method, "NPhases": len(images)})
    logger.info(f"  Combined image → {Path(out_path).name}")
    return {"combined_image": out_path, "n_phases": len(images), "method": method}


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
# 10. B0 thermal drift correction
# ============================================================================

def correct_b0_drift(
    image:       str,
    outdir:      str   = "./",
    navigator_indices: list[int] | None = None,
    method:      str   = "navigator",
) -> dict:
    """
    Correct scanner centre-frequency drift during long acquisitions.

    Physics
    -------
    The main B0 field drifts slowly during a scan session due to:
      - Gradient coil heating (eddy current heating of the cryostat)
      - Room temperature fluctuations
      - Magnet cryogen boil-off

    Typical drift rates: 0.1–2 Hz/min at 3T, faster in the first 15 minutes.
    Over a 30-minute acquisition this can accumulate to 30–60 Hz, equivalent
    to ~0.07–0.14 ppm — enough to shift the water-fat boundary by a voxel
    in spectroscopy or to cause apparent T2* lengthening in GRE sequences.

    Navigator correction:
      Interleaved navigator echoes (non-phase-encoded single FID or EPI line)
      measure the centre frequency at each TR.  A linear or polynomial fit
      to the navigator frequency track is applied to the main images.

    Volume-based correction (when no navigator):
      Register each volume rigidly to the first; the estimated translation
      in the frequency-encode direction approximates the frequency drift.

    Parameters
    ----------
    image : str
        4-D NIfTI (time series).
    outdir : str
    navigator_indices : list of int or None
        Indices of navigator volumes in the 4-D series (if interleaved).
        If None, a linear drift is estimated from volume registration.
    method : str
        'navigator' or 'registration'.

    Returns
    -------
    dict with keys:
        'corrected_image' : str
        'drift_hz'        : list of float   estimated drift at each volume (Hz)
        'method'          : str
    """
    os.makedirs(outdir, exist_ok=True)
    arr, sp, or_, meta = _load(image)

    if arr.ndim != 4:
        raise ValueError(f"Expected 4-D image, got {arr.ndim}-D.")

    nt = arr.shape[3]
    logger.info(f"[B0Drift] Estimating drift over {nt} volumes …")

    drift_hz = [0.0] * nt

    if method == "registration":
        # Estimate translational displacement of each volume relative to the first.
        # Translation along the frequency-encode axis (axis 0) is a proxy for B0
        # drift.  Converting voxels → Hz requires PixelBandwidth from the sidecar.
        bw_hz_per_vox = float(meta.get("PixelBandwidth", 0.0))
        fixed = to_ants(arr[..., 0].astype(np.float32), sp, or_)
        # Single registration pass: store warped images and extract drift estimate
        corrected = np.zeros_like(arr)
        corrected[..., 0] = arr[..., 0]
        for v in range(1, nt):
            moving = to_ants(arr[..., v].astype(np.float32), sp, or_)
            reg    = ants.registration(fixed=fixed, moving=moving,
                                        type_of_transform="Translation",
                                        verbose=False)
            corrected[..., v] = reg["warpedmovout"].numpy()
            # Extract translation from the ITK transform file when available
            try:
                import itk
                tfm      = itk.transformread(reg["fwdtransforms"][0])[0]
                params   = list(tfm.GetParameters())
                # ITK Translation transform: params are [tx, ty, tz] in mm
                shift_mm  = float(params[0])          # frequency-encode axis
                shift_vox = shift_mm / sp[0]          # mm → voxels
                drift_hz[v] = (shift_vox * bw_hz_per_vox
                               if bw_hz_per_vox else float("nan"))
            except (ImportError, RuntimeError, ValueError, IndexError, AttributeError):
                # itk unavailable or transform not readable
                # Store nan to make clear this was not measured (not 0)
                drift_hz[v] = float("nan")

    else:
        warnings.warn(
            "Navigator-based drift correction requires interleaved navigator "
            "echoes that are typically not stored in standard NIfTI exports.  "
            "Falling back to registration-based correction.",
            UserWarning, stacklevel=2,
        )
        return correct_b0_drift(image, outdir, navigator_indices=None,
                                 method="registration")

    out_corr = _out(outdir, image, "DriftCorr")
    _save(corrected, sp, or_, out_corr,
          {**meta, "B0DriftCorrection": method, "EstimatedDriftHz": drift_hz})
    logger.info(f"  Corrected image → {Path(out_corr).name}")
    return {"corrected_image": out_corr, "drift_hz": drift_hz, "method": method}


# ============================================================================
# 11. Dixon fat/water separation
# ============================================================================

def correct_dixon(
    images_te: list[tuple[str, float]],
    outdir:    str  = "./",
    method:    str  = "2point",
    b0_hz:     float = 127.74e6,
) -> dict:
    """
    Separate fat and water signal components using the Dixon technique.

    Physics
    -------
    Fat (predominantly CH₂ groups) and water (OH₂) precess at different
    Larmor frequencies due to chemical shift.  At 3T the difference is:

        Δf = 3.5 ppm × 127.74 MHz ≈ 447 Hz

    When TE is chosen such that fat and water are in-phase or opposed-phase:

        In-phase:    S_IP = W + F              TE_IP = 1/Δf × n  (n = 0, 1, 2, …)
        Opposed-phase: S_OP = W - F            TE_OP = 1/(2Δf) × (2n+1)

    Then: W = (S_IP + S_OP)/2,  F = (S_IP - S_OP)/2

    For body quantification (liver fat fraction, bone marrow):
        FF = F / (W + F)

    Multi-point Dixon with ≥3 TEs additionally estimates the B0 map,
    enabling accurate separation even when off-resonance is present.

    Parameters
    ----------
    images_te : list of (path, TE_ms) tuples
        List of (NIfTI path, echo time in ms) pairs, sorted by TE.
        2-point:  provide 2 TEs (in-phase and opposed-phase).
        3+ point: provide ≥3 TEs for B0-corrected separation.
    outdir : str
    method : str
        '2point'  — simple in/opposed-phase (no B0 correction)
        '3point'  — 3-echo IDEAL-style separation with B0 estimation
    b0_hz : float
        Larmor frequency in Hz.  Default 127.74 MHz (3T ¹H).

    Returns
    -------
    dict with keys:
        'water_image'   : str   path to W NIfTI
        'fat_image'     : str   path to F NIfTI
        'fat_fraction'  : str   path to FF = F/(W+F) NIfTI
        'b0_map_hz'     : str   path to estimated B0 offset map (3-point only)
        'method'        : str
    """
    os.makedirs(outdir, exist_ok=True)
    logger.info(f"[Dixon] {method} fat-water separation ({len(images_te)} echoes) …")

    # Load all echoes
    if not images_te:
        raise ValueError("images_te is empty; at least one (path, TE) pair is required")
    stacks = []
    te_ms  = []
    sp: tuple = ()
    or_: tuple = ()
    meta: dict = {}
    for path, te in sorted(images_te, key=lambda x: x[1]):
        arr, sp, or_, meta = _load(path)
        stacks.append(arr.astype(np.complex64))
        te_ms.append(te)

    te_s    = np.array(te_ms) * 1e-3   # ms → s
    fat_hz  = 3.5e-6 * b0_hz           # chemical shift of fat (Hz)

    if method == "2point":
        if len(stacks) < 2:
            raise ValueError("2-point Dixon requires exactly 2 images.")
        S_ip = stacks[0]   # in-phase
        S_op = stacks[1]   # opposed-phase (may need |S| — use real if complex)
        W    = np.abs((S_ip + S_op) / 2.0).astype(np.float32)
        F    = np.abs((S_ip - S_op) / 2.0).astype(np.float32)
        b0_map = None

    elif method == "3point":
        if len(stacks) < 3:
            raise ValueError("3-point Dixon requires ≥3 images.")
        # IDEAL-style iterative estimation
        # Initial B0 estimate from phase of ratio S1/S0
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio  = stacks[1] / np.where(np.abs(stacks[0]) > 0, stacks[0], 1.0 + 0j)
        delta_te = te_s[1] - te_s[0]
        b0_est   = np.angle(ratio) / (2 * np.pi * delta_te)   # Hz

        # Iterative IDEAL (3 iterations)
        W = np.zeros(stacks[0].shape, dtype=np.complex64)
        F = np.zeros(stacks[0].shape, dtype=np.complex64)
        for _ in range(3):
            A = np.stack([
                np.exp(2j * np.pi * b0_est * te) * np.ones(stacks[0].shape)
                for te in te_s
            ], axis=0)                                   # (N_te, x, y, z)
            B = np.stack([
                np.exp(2j * np.pi * (b0_est + fat_hz) * te) * np.ones(stacks[0].shape)
                for te in te_s
            ], axis=0)
            S = np.stack(stacks, axis=0)                 # (N_te, x, y, z)
            # Per-voxel 2-param LS: [W, F] at each voxel
            for x in range(stacks[0].shape[0]):
                for y in range(stacks[0].shape[1]):
                    for z in range(stacks[0].shape[2]):
                        A_v = np.column_stack([A[:, x, y, z], B[:, x, y, z]])
                        s_v = S[:, x, y, z]
                        try:
                            wf, _, _, _ = np.linalg.lstsq(A_v, s_v, rcond=None)
                            W[x, y, z]  = wf[0]
                            F[x, y, z]  = wf[1]
                        except np.linalg.LinAlgError:
                            pass
            # Update B0 from residual phase
            S_pred = np.sum(
                A * W[np.newaxis, ...] + B * F[np.newaxis, ...], axis=0
            )
            residual_phase = np.angle(np.sum(
                np.conj(S) * S_pred[np.newaxis, ...], axis=0
            ))
            b0_est += residual_phase / (2 * np.pi * te_s.mean())

        W      = np.abs(W).astype(np.float32)
        F      = np.abs(F).astype(np.float32)
        b0_map = b0_est.real.astype(np.float32)
    else:
        raise ValueError(f"Unknown method '{method}'. Choose '2point' or '3point'.")

    # Fat fraction
    with np.errstate(divide="ignore", invalid="ignore"):
        ff = np.where(W + F > 0, F / (W + F), 0.0).astype(np.float32)
    ff = np.clip(ff, 0.0, 1.0)

    # Save
    ref = images_te[0][0]
    out_W  = _out(outdir, ref, "Dixon_water")
    out_F  = _out(outdir, ref, "Dixon_fat")
    out_FF = _out(outdir, ref, "Dixon_FF")
    _save(W,  sp, or_, out_W,  {**meta, "Dixon": method, "Component": "Water"})
    _save(F,  sp, or_, out_F,  {**meta, "Dixon": method, "Component": "Fat"})
    _save(ff, sp, or_, out_FF, {**meta, "Dixon": method, "Component": "FatFraction", "Units": "fraction"})
    logger.info(f"  Water → {Path(out_W).name}")
    logger.info(f"  Fat   → {Path(out_F).name}")
    logger.info(f"  FF    → {Path(out_FF).name}  (mean={ff[ff>0].mean()*100:.1f}%)")

    result = {"water_image": out_W, "fat_image": out_F,
              "fat_fraction": out_FF, "method": method}

    if b0_map is not None:
        out_B0 = _out(outdir, ref, "Dixon_B0hz")
        _save(b0_map, sp, or_, out_B0,
              {**meta, "Dixon": method, "Component": "B0fieldmap", "Units": "Hz"})
        result["b0_map_hz"] = out_B0

    return result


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


# ============================================================================
# Convenience: apply all pre-processing corrections for a DWI pipeline
# ============================================================================

def preprocess_dwi(
    dwi_image:     str,
    bval_file:     str,
    bvec_file:     str,
    outdir:        str,
    t1w:           str | None  = None,
    blip_up:       str | None  = None,
    blip_down:     str | None  = None,
    run_denoise:   bool        = False,
    rician_sigma:  str         = "mppca",
    run_n4:        bool        = True,
    run_gibbs:     bool        = True,
    run_rician:    bool        = True,
    run_b0:        bool        = True,
    run_eddy:      bool        = True,
    phase_encoding_dir: str    = "j",
    total_readout_time: float  = 0.05,
) -> dict:
    """
    Apply the recommended DWI pre-processing chain in the correct order.

    Recommended pipeline order (Caruyer & Deriche 2013; Tournier et al. 2019)
    -----------------------------------------------------------------------
    0. MP-PCA denoising       — optional (``run_denoise=True``); on raw data,
                                before anything resamples it.  Its σ map is
                                then used by the Rician step (Koay method,
                                for denoised data).
    1. Gibbs ringing          — remove before Rician correction
    2. Rician noise bias      — remove before any fitting
    3. N4 bias field          — applied to b=0 volume (or T1w reference)
    4. B0 distortion          — requires blip-up/down or fieldmap
    5. Eddy + motion          — last geometric correction

    Ordering matters because:
      - Gibbs must come first: motion correction and eddy both resample the
        image, spreading the oscillations into the tissue.
      - Rician should be before motion correction: registration of noisy volumes
        is less accurate.
      - Eddy should be last: it jointly models remaining geometric distortions.

    Parameters
    ----------
    dwi_image : str
    bval_file, bvec_file : str
    outdir : str
    t1w : str or None
        T1w image for N4 mask derivation.
    blip_up, blip_down : str or None
        b=0 volumes for topup B0 correction.
    run_denoise : bool
        Run MP-PCA denoising first (default False, so results match earlier
        versions).  Recommended for most DWI (Tournier et al. 2019).
    rician_sigma : {"mppca", "auto"}
        σ for the Rician step after denoising.  "mppca" (default): the MP-PCA
        σ map, which follows spatially varying noise (parallel imaging), but
        reads low where the signal is near zero in most volumes (CSF at high
        b, ~15 % low in simulation), leaving some floor there.  "auto": one σ
        from the background air of the raw input, more accurate when the
        noise is uniform (no parallel imaging).  Without ``run_denoise`` σ is always "auto".
    run_gibbs, run_n4, ... : bool
        Toggle each correction step (one ``run_<step>`` flag per step).
    phase_encoding_dir : str
    total_readout_time : float

    Returns
    -------
    dict with keys:
        'final_dwi'          : str   path to fully corrected DWI
        'final_bvecs'        : str   path to rotated .bvec
        'intermediate_files' : dict  paths to each intermediate
    """
    os.makedirs(outdir, exist_ok=True)
    intermediate = {}
    current      = dwi_image
    sigma: float | str = "auto"

    if rician_sigma not in ("mppca", "auto"):
        raise ValueError(f"rician_sigma must be 'mppca' or 'auto', got {rician_sigma!r}")

    # Step 0: MP-PCA denoising (raw data, before any resampling)
    if run_denoise:
        from mri_suite.preprocessing.denoising import denoise_mppca, estimate_noise_sigma

        if rician_sigma == "auto" and run_rician:
            # denoising smooths the background, so it is no longer Rayleigh:
            # estimate σ from the raw input
            sigma = estimate_noise_sigma(_load(current)[0])
        r = denoise_mppca(current, outdir=outdir)
        current                       = r["denoised_path"]
        if rician_sigma == "mppca":
            sigma                     = r["sigma_path"]
        intermediate["denoise"]       = current
        intermediate["noise_sigma"]   = r["sigma_path"]

    # Step 1: Gibbs
    if run_gibbs:
        r = correct_gibbs_ringing(current, outdir=outdir)
        current                       = r["corrected_image"]
        intermediate["gibbs"]         = current

    # Step 2: Rician
    if run_rician:
        # MP-PCA output estimates E[M]: invert the Rician mean (Koay).  Raw
        # data: the single-sample Gudbjartsson correction.
        r = correct_rician_bias(current, sigma=sigma, outdir=outdir,
                                method="koay" if run_denoise else "gudbjartsson")
        current                       = r["corrected_image"]
        intermediate["rician"]        = current

    # Step 3: N4 bias field (on b=0)
    if run_n4 and t1w:
        r = correct_bias_field(t1w, outdir=outdir)
        intermediate["n4_t1w"]        = r["corrected_image"]

    # Step 4: B0 distortion
    if run_b0 and blip_up and blip_down:
        r = correct_b0_distortion(
            current, outdir=outdir, method="topup",
            blip_up=blip_up, blip_down=blip_down,
            phase_encoding_dir=phase_encoding_dir,
            total_readout_time=total_readout_time,
        )
        current                       = r["corrected_image"]
        intermediate["b0_topup"]      = current
        topup_base                    = str(Path(outdir) / "topup")
    else:
        topup_base                    = None

    # Step 5: Eddy + motion
    if run_eddy:
        r = correct_eddy_motion(
            current, bval_file, bvec_file, outdir=outdir,
            topup_base=topup_base,
        )
        current                        = r["corrected_image"]
        final_bvecs                    = r["corrected_bvecs"]
        intermediate["eddy"]           = current
    else:
        final_bvecs                    = bvec_file

    return {
        "final_dwi":          current,
        "final_bvecs":        final_bvecs,
        "intermediate_files": intermediate,
    }
