"""Intensity corrections: N4 bias field and Rician noise bias."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import ants
import numpy as np

from mri_suite.core.io import to_ants

from ._common import _load, _out, _save

logger = logging.getLogger(__name__)


# ============================================================================
# 1. Bias field correction (N4ITK)
# ============================================================================


def correct_bias_field(
    image: str,
    outdir: str = "./",
    mask: str | None = None,
    n_iterations: list[int] | None = None,
    convergence_threshold: float = 0.001,
    shrink_factor: int = 4,
    spline_order: int = 3,
    n_control_points: list[int] | None = None,
    return_field: bool = True,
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
        The corrected image is the same either way.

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
        mask_im = to_ants(mask_arr.astype(np.float32), like=im)

    # Run N4 via ANTs Python wrapper.  It returns either the corrected image or,
    # with return_bias_field=True, only the bias field, never both, so the field
    # needs a second run.  N4 is deterministic: both runs fit the same field.
    def _n4(return_bias_field: bool):
        return ants.n4_bias_field_correction(
            im,
            mask=mask_im,
            shrink_factor=shrink_factor,
            convergence={
                "iters": n_iterations,
                "tol": convergence_threshold,
            },
            spline_param=n_control_points,
            return_bias_field=return_bias_field,
            verbose=False,
        )

    corrected_im = _n4(False)
    field_im = _n4(True) if return_field else None

    out_corr = _out(outdir, image, "N4corrected")
    corrected_im.to_file(out_corr)

    _, sp, or_, base_meta = _load(image)
    _save(
        corrected_im.numpy(),
        sp,
        or_,
        out_corr,
        {
            **base_meta,
            "BiasFieldCorrection": "N4ITK",
            "ShrinkFactor": shrink_factor,
            "N4Iterations": n_iterations,
        },
    )

    result = {"corrected_image": out_corr, "method": "N4ITK"}

    if field_im is not None:
        out_field = _out(outdir, image, "BiasField")
        field_im.to_file(out_field)
        _save(
            field_im.numpy(),
            sp,
            or_,
            out_field,
            {**base_meta, "SeriesDescription": "N4ITK Bias Field Estimate"},
        )
        result["bias_field"] = out_field
        logger.info(
            f"  Bias field range: [{field_im.numpy().min():.3f}, "
            f"{field_im.numpy().max():.3f}]  (ideal = all 1.0)"
        )

    logger.info(f"  Corrected image → {Path(out_corr).name}")
    return result


# ============================================================================
# 3. Rician noise bias correction
# ============================================================================


def correct_rician_bias(
    image: str,
    sigma: float | str | np.ndarray = "auto",
    outdir: str = "./",
    method: str = "gudbjartsson",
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
        raise ValueError(f"Unknown method '{method}'. Choose 'gudbjartsson', 'koay' or 'moments'.")
    os.makedirs(outdir, exist_ok=True)
    arr, sp, or_, meta = _load(image)

    sigma_arr: float | np.ndarray
    if isinstance(sigma, str) and sigma == "auto":
        sigma_est = estimate_noise_sigma(arr)
        sigma_arr = sigma_est
        logger.info(f"[Rician] Auto σ = {sigma_est:.3f}  (Rayleigh ML, background air)")
    elif isinstance(sigma, (str, Path, np.ndarray)):
        sigma_arr = np.asarray(
            _load(sigma)[0] if isinstance(sigma, (str, Path)) else sigma, dtype=np.float64
        )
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
    _save(
        corrected, sp, or_, out_corr, {**meta, "RicianCorrection": method, "NoiseSigma": sigma_est}
    )
    logger.info(f"  Corrected image → {Path(out_corr).name}")
    return {"corrected_image": out_corr, "sigma_used": sigma_est, "method": method}
