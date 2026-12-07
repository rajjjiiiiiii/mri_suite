"""
denoising.py — Noise estimation and denoising
=============================================

Functions
---------
estimate_noise_sigma
    Gaussian noise σ from a magnitude image: from background voxels (Rayleigh
    maximum likelihood) or from two repeated acquisitions (NEMA difference).
denoise_mppca
    Marchenko–Pastur PCA denoising of a 4-D series (DWI, multi-echo,
    multi-TI, fMRI, ASL, DCE).  Also returns a voxel-wise noise σ map.
denoise_nlmeans
    Non-local means denoising of 3-D images (ANTs, Rician-aware), for
    structural images before segmentation or radiomics.
rician_bias_correct
    Remove the Rician noise floor from magnitude data, given σ.

Which one to use
----------------
* A series of ≥ ~6 volumes of the same anatomy: :func:`denoise_mppca`.  It
  removes noise without blurring edges, because it separates signal from noise
  by the redundancy *across volumes*, and its σ map is the best input for
  Rician bias correction (``correct_rician_bias(sigma=..., method="koay")``),
  which should follow it.  Run it first, on the raw data: interpolation (motion, eddy,
  distortion correction) correlates the noise and breaks the MP model
  (Veraart 2016; Tournier 2019).
* A single 3-D image: :func:`denoise_nlmeans`.
* Only a σ value is needed (SNR, Rician bias, fit weights):
  :func:`estimate_noise_sigma`.  With parallel imaging (SENSE/GRAPPA) or
  multi-coil sum-of-squares the noise varies in space and is not Rayleigh in
  the background, so prefer the MP-PCA σ map there.

References
----------
Veraart J, Novikov DS, Christiaens D, Ades-Aron B, Sijbers J, Fieremans E
    (2016). Denoising of diffusion MRI using random matrix theory.
    NeuroImage 142:394-406.
Manjón JV, Coupé P, Concha L, Buades A, Collins DL, Robles M (2013).
    Diffusion weighted image denoising using overcomplete local PCA.
    PLoS ONE 8(9):e73021.  (weighting of overlapping patches)
Coupé P, Manjón JV, Robles M, Collins DL (2012).  Adaptive multiresolution
    non-local means filter for 3D MR image denoising.  IET Image Process 6(5).
Sijbers J, den Dekker AJ (2004).  Maximum likelihood estimation of signal
    amplitude and noise variance from MR data.  Magn Reson Med 51:586-594.
NEMA MS 1-2008.  Determination of signal-to-noise ratio (SNR) in diagnostic
    magnetic resonance imaging.
Gudbjartsson H, Patz S (1995).  The Rician distribution of noisy MRI data.
    Magn Reson Med 34:910-914.
Koay CG, Basser PJ (2006).  Analytically exact correction scheme for signal
    extraction from noisy magnitude MR signals.  J Magn Reson 179:317-322.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from mri_suite.core.io import image_geometry, load_image, save_nifti

logger = logging.getLogger(__name__)

__all__ = ["estimate_noise_sigma", "denoise_mppca", "denoise_nlmeans", "rician_bias_correct"]


# ---------------------------------------------------------------------------
# Noise estimation
# ---------------------------------------------------------------------------


def _otsu_threshold(values: np.ndarray, nbins: int = 256) -> float:
    counts, edges = np.histogram(values, bins=nbins)
    centres = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(counts)
    w1 = w0[-1] - w0
    m0 = np.cumsum(counts * centres)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = w0 * w1 * (m0 / w0 - (m0[-1] - m0) / w1) ** 2
    return float(centres[int(np.nanargmax(between[:-1]))])


def background_mask(magnitude: np.ndarray) -> np.ndarray:
    """Background (air) voxels of a magnitude image, found automatically.

    Starts from the Otsu threshold between air and tissue, then tightens it
    to 4σ̂ of the Rayleigh background (σ̂ re-estimated each pass), which drops
    partial-volume edge voxels while losing only exp(−8) ≈ 0.03 % of true
    background.  Exact zeros (zero-filled regions outside the reconstructed
    field of view) carry no noise and are excluded.  For a 4-D series the
    first volume is used.
    """
    vol = np.asarray(magnitude, dtype=np.float64)
    if vol.ndim == 4:
        vol = vol[..., 0]
    nonzero = vol[vol > 0]
    if nonzero.size == 0:
        return np.zeros(vol.shape, bool)
    t = _otsu_threshold(nonzero)
    for _ in range(20):
        low = nonzero[nonzero < t]
        if low.size == 0:
            break
        t_new = min(t, 4.0 * np.sqrt(np.mean(low**2) / 2.0))
        if np.isclose(t_new, t):
            break
        t = t_new
    return (vol > 0) & (vol < t)


def estimate_noise_sigma(
    image: str | Path | np.ndarray,
    method: str = "background",
    mask: np.ndarray | None = None,
    second_image: str | Path | np.ndarray | None = None,
) -> float:
    """
    Estimate the Gaussian noise standard deviation σ of a magnitude image.

    σ is the SD of the noise in each real/imaginary channel, the σ that
    Rician bias correction and noise-weighted fits expect.

    Methods
    -------
    ``"background"`` (default)
        Background (air) magnitude is Rayleigh distributed, with
        E[M²] = 2σ².  The maximum-likelihood estimate is
        σ = √(mean(M²) / 2) over background voxels (Sijbers & den Dekker 2004).
        The raw SD of background voxels would be ≈ 0.655σ.
    ``"difference"``
        NEMA two-acquisition method: σ = SD(I₁ − I₂) / √2 inside ``mask``
        (tissue), for two identical repeated scans.  Valid where SNR ≳ 3, where
        magnitude noise is close to Gaussian.

    Parameters
    ----------
    image : path or array, 3-D or 4-D
        Magnitude image.  For a 4-D series the first volume is used.
    method : {"background", "difference"}
    mask : bool array, optional
        ``"background"``: the background voxels to use (default: found
        automatically, see :func:`background_mask`).
        ``"difference"``: the tissue region (default: everything outside the
        automatic background).
    second_image : path or array
        The repeated acquisition, for ``"difference"``.

    Returns
    -------
    float
        σ.  Assumes single-channel (or complex-combined) data; with parallel
        imaging or sum-of-squares coil combination use the
        :func:`denoise_mppca` σ map instead.
    """
    data = load_image(image, dtype=np.float64)
    vol = data[..., 0] if data.ndim == 4 else data

    if method == "background":
        bg = background_mask(vol) if mask is None else np.asarray(mask, bool)
        vals = vol[bg]
        if vals.size < 10:
            raise ValueError(
                "Too few background voxels to estimate noise "
                f"({vals.size}); pass mask= or use method='difference'."
            )
        rms = np.sqrt(np.mean(vals**2))
        if mask is None:
            # Air background is Rayleigh: mean / rms = √π / 2 ≈ 0.886.  Tissue
            # (an image framed without air) gives ≈ 1, so refuse to guess.
            ratio = float(np.mean(vals) / rms) if rms > 0 else 0.0
            if not 0.80 <= ratio <= 0.95:
                raise ValueError(
                    "No Rayleigh-distributed background (air) found "
                    f"(mean/rms = {ratio:.2f}, expected ≈ 0.886); pass mask= "
                    "or use method='difference'."
                )
        return float(rms / np.sqrt(2.0))

    if method == "difference":
        if second_image is None:
            raise ValueError("method='difference' needs second_image")
        other = load_image(second_image, dtype=np.float64)
        other = other[..., 0] if other.ndim == 4 else other
        if other.shape != vol.shape:
            raise ValueError(f"image shapes differ: {vol.shape} vs {other.shape}")
        region = ~background_mask(vol) if mask is None else np.asarray(mask, bool)
        diff = (vol - other)[region & (vol > 0)]
        return float(np.std(diff, ddof=1) / np.sqrt(2.0))

    raise ValueError(f"Unknown method {method!r}; use 'background' or 'difference'")


# ---------------------------------------------------------------------------
# Rician noise floor
# ---------------------------------------------------------------------------

RICIAN_METHODS = ("gudbjartsson", "koay", "moments")
_KOAY_TABLE: tuple[np.ndarray, np.ndarray] | None = None


def _rician_mean_ratio(snr: np.ndarray) -> np.ndarray:
    """E[M] / σ for true amplitude A = snr · σ (exact Rician mean)."""
    from scipy.special import i0e, i1e

    x = snr**2 / 4.0
    return np.sqrt(np.pi / 2) * ((1 + snr**2 / 2) * i0e(x) + (snr**2 / 2) * i1e(x))


def _koay_table() -> tuple[np.ndarray, np.ndarray]:
    global _KOAY_TABLE
    if _KOAY_TABLE is None:
        snr = np.concatenate([np.linspace(0, 10, 4001), np.linspace(10.01, 60, 500)])
        _KOAY_TABLE = (_rician_mean_ratio(snr), snr)
    return _KOAY_TABLE


def rician_bias_correct(
    magnitude: np.ndarray,
    sigma: float | np.ndarray,
    method: str = "gudbjartsson",
) -> np.ndarray:
    """
    Remove the Rician noise floor from magnitude data.

    Magnitude noise is not zero-mean: E[M] > A, most at low SNR (at A = 0,
    E[M] = σ√(π/2) ≈ 1.25σ).  Each method suits a different input:

    ``"gudbjartsson"`` (default) — √(max(M² − σ², 0))
        For raw, single-acquisition data.  Close to unbiased per voxel for
        SNR ≳ 2 (Gudbjartsson & Patz 1995); below that no single-sample
        correction is unbiased.
    ``"koay"`` — invert the exact Rician mean E[M | A, σ]
        For data that already estimate E[M]: denoised (MP-PCA) or averaged
        magnitudes.  Unbiased down to SNR ≈ 0.5 for such input (Koay &
        Basser 2006).  On raw single samples it under-corrects at low SNR.
    ``"moments"`` — √(max(M² − 2σ², 0))
        Unbiased for the *mean of M²* (E[M²] = A² + 2σ²): use it when
        squared magnitudes are averaged afterwards.  Per voxel it
        over-corrects at SNR 1-5.

    Parameters
    ----------
    magnitude : array
    sigma : float or array broadcastable to ``magnitude``
        Gaussian noise σ per channel (see :func:`estimate_noise_sigma`).
    method : {"gudbjartsson", "koay", "moments"}

    Returns
    -------
    array (float64), the estimated noise-free amplitude.
    """
    m = np.asarray(magnitude, dtype=np.float64)
    s = np.asarray(sigma, dtype=np.float64)
    if method == "gudbjartsson":
        return np.sqrt(np.maximum(m**2 - s**2, 0.0))
    if method == "moments":
        return np.sqrt(np.maximum(m**2 - 2.0 * s**2, 0.0))
    if method == "koay":
        ratio_tab, snr_tab = _koay_table()
        s_b = np.broadcast_to(s, m.shape)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(s_b > 0, m / s_b, np.inf)
        snr = np.interp(ratio, ratio_tab, snr_tab, left=0.0, right=np.nan)
        # beyond the table (SNR > 60) the bias is < 0.01σ: E[M] ≈ √(A² + σ²)
        high = ~np.isfinite(snr)
        out = snr * s_b
        out[high] = np.sqrt(np.maximum(m[high] ** 2 - s_b[high] ** 2, 0.0))
        return out
    raise ValueError(f"Unknown method {method!r}; choose one of {RICIAN_METHODS}")


# ---------------------------------------------------------------------------
# MP-PCA
# ---------------------------------------------------------------------------


def _mp_noise(eigvals: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Marchenko–Pastur noise level for a batch of ascending spectra.

    eigvals : (B, N) eigenvalues of the patch covariance, ascending.
    m       : number of voxels in the patch.

    The noise eigenvalues are the lowest ``c + 1``, with ``c`` the largest
    index whose spread fits the MP bulk:
        λ_c − λ_0 ≤ 4 √((c + 1) / m) · mean(λ_0..λ_c)
    and σ² is their mean (Veraart 2016, eq. 11-12).
    """
    eigvals = np.maximum(eigvals, 0.0)  # rounding can give tiny negatives
    n = eigvals.shape[1]
    cummean = np.cumsum(eigvals, axis=1) / np.arange(1, n + 1)
    c = np.arange(n)
    fits = (eigvals - eigvals[:, :1]) <= 4.0 * np.sqrt((c + 1.0) / m) * cummean
    fits[:, 0] = True  # one component always fits (noise-free patches: σ = 0)
    last = n - 1 - np.argmax(fits[:, ::-1], axis=1)  # largest c that fits
    sigma2 = cummean[np.arange(len(last)), last]
    return np.maximum(sigma2, 0.0), last + 1


def denoise_mppca(
    image: str | Path | np.ndarray,
    outdir: str | Path | None = None,
    mask: np.ndarray | None = None,
    patch_radius: int | None = None,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """
    Marchenko–Pastur PCA (MP-PCA) denoising of a 4-D image series.

    In each local patch of ``m`` voxels × ``n`` volumes, the signal lives in a
    few principal components while pure noise produces eigenvalues that follow
    the Marchenko–Pastur distribution.  The MP fit gives the noise level σ²
    and the number of noise components; components above the MP edge
    (λ > σ²(1 + √(n/m))²) are kept and the rest removed.  Overlapping
    patches are averaged, weighted by 1 / (1 + n − kept) so patches that keep
    fewer components count more (Manjón 2013).

    Run it **first**, on raw data, before Gibbs, Rician, motion or distortion
    correction: resampling correlates the noise.  For magnitude data follow it
    with ``correct_rician_bias(..., sigma=result["sigma_map"], method="koay")``:
    the denoised values estimate E[M], which is what the Koay correction
    inverts.

    Parameters
    ----------
    image : path or array, shape (x, y, z, n)
        The series; ``n`` should be at least ~6 (more volumes, better
        separation).  Magnitude or real data.
    outdir : path, optional
        If given (and ``image`` is a path), writes ``<name>_mppca.nii.gz`` and
        ``<name>_mppca_sigma.nii.gz`` there, in the input's geometry.
    mask : bool array (x, y, z), optional
        Only patches centred inside the mask are processed; other voxels keep
        their input values and get σ = 0.  Speeds up whole-head data a lot.
    patch_radius : int, optional
        Patch half-width in voxels (patch = (2r+1)³).  Default: 2 (125 voxels),
        increased if needed so the patch has more voxels than volumes.
    chunk_size : int
        Patches processed per batch (memory ≈ chunk_size · m · n · 4 bytes).

    Notes
    -----
    On magnitude data the σ map reads low where the signal is near zero in
    most volumes (e.g. CSF at high b: ~15 % low in simulation), because
    magnitude noise there is narrower than Gaussian (0.655σ at zero signal).
    Where the noise is spatially uniform, a background estimate
    (:func:`estimate_noise_sigma`) is more accurate for Rician correction.

    Returns
    -------
    dict
        ``denoised``     — array (x, y, z, n)
        ``sigma_map``    — array (x, y, z), local noise σ
        ``n_components`` — array (x, y, z), signal components kept (weighted mean)
        ``sigma``        — float, median σ over processed voxels
        ``denoised_path``, ``sigma_path`` — written files (when ``outdir``)
    """
    data = load_image(image, dtype=np.float32)
    if data.ndim != 4:
        raise ValueError(f"MP-PCA needs a 4-D series; got shape {data.shape}")
    nx, ny, nz, n = data.shape
    if n < 3:
        raise ValueError(f"MP-PCA needs several volumes; got {n}")

    r = 2 if patch_radius is None else int(patch_radius)
    while (2 * r + 1) ** 3 <= n:
        r += 1
    if patch_radius is not None and r != patch_radius:
        logger.warning(
            "patch_radius raised from %d to %d so the patch has > %d voxels", patch_radius, r, n
        )
    w = 2 * r + 1
    m = w**3
    if min(nx, ny, nz) < w:
        raise ValueError(
            f"image {data.shape[:3]} is smaller than the {w}³ patch; reduce patch_radius"
        )

    # Centres where the full patch fits; every voxel is covered by some patch.
    cx, cy, cz = np.meshgrid(
        np.arange(r, nx - r), np.arange(r, ny - r), np.arange(r, nz - r), indexing="ij"
    )
    centres = np.stack([cx.ravel(), cy.ravel(), cz.ravel()], axis=1)
    if mask is not None:
        mk = np.asarray(mask, bool)
        if mk.shape != (nx, ny, nz):
            raise ValueError(f"mask shape {mk.shape} != image {(nx, ny, nz)}")
        # keep a centre if any voxel of its patch is in the mask
        from scipy.ndimage import binary_dilation

        near = binary_dilation(mk, structure=np.ones((w, w, w), bool))
        centres = centres[near[centres[:, 0], centres[:, 1], centres[:, 2]]]

    offs = np.stack(np.meshgrid(*(np.arange(-r, r + 1),) * 3, indexing="ij"), -1).reshape(-1, 3)
    acc = np.zeros((nx, ny, nz, n), np.float64)
    wsum = np.zeros((nx, ny, nz), np.float64)
    sig_acc = np.zeros((nx, ny, nz), np.float64)
    k_acc = np.zeros((nx, ny, nz), np.float64)
    tau_factor = (1.0 + np.sqrt(n / m)) ** 2

    for start in range(0, len(centres), chunk_size):
        c = centres[start : start + chunk_size]
        idx = c[:, None, :] + offs[None, :, :]  # (B, m, 3)
        X = data[idx[..., 0], idx[..., 1], idx[..., 2]].astype(np.float64)  # (B, m, n)
        mu = X.mean(axis=1, keepdims=True)
        Xc = X - mu
        # numpy on macOS Accelerate emits spurious FP warnings from batched
        # matmul; the results are finite (checked in tests/test_denoising.py).
        with np.errstate(all="ignore"):
            cov = np.einsum("bmi,bmj->bij", Xc, Xc) / m  # (B, n, n)
            lam, vec = np.linalg.eigh(cov)  # ascending
            sigma2, _ = _mp_noise(lam, m)
            keep = lam > (tau_factor * sigma2)[:, None]  # (B, n)
            vk = vec * keep[:, None, :]
            Xd = mu + (Xc @ vk) @ vec.transpose(0, 2, 1)  # project on kept comps
        n_keep = keep.sum(axis=1)
        theta = 1.0 / (1.0 + n - n_keep)  # (B,)
        Xd *= theta[:, None, None]
        sig_w = theta * np.sqrt(sigma2)
        k_w = theta * n_keep
        # For one offset the target voxels of distinct centres are distinct,
        # so plain fancy-index += is exact (no np.add.at needed).
        for j, o in enumerate(offs):
            px, py, pz = (c + o).T
            acc[px, py, pz] += Xd[:, j]
            wsum[px, py, pz] += theta
            sig_acc[px, py, pz] += sig_w
            k_acc[px, py, pz] += k_w

    done = wsum > 0
    denoised = data.astype(np.float64).copy()
    denoised[done] = acc[done] / wsum[done, None]
    sigma_map = np.zeros((nx, ny, nz))
    sigma_map[done] = sig_acc[done] / wsum[done]
    n_comp = np.zeros((nx, ny, nz))
    n_comp[done] = k_acc[done] / wsum[done]

    out: dict[str, Any] = {
        "denoised": denoised.astype(np.float32),
        "sigma_map": sigma_map.astype(np.float32),
        "n_components": n_comp.astype(np.float32),
        "sigma": float(np.median(sigma_map[done])) if done.any() else 0.0,
    }
    if outdir is not None:
        out.update(
            _write(
                image,
                outdir,
                "mppca",
                out["denoised"],
                {"Denoising": "MP-PCA", "PatchRadius": r, "MedianNoiseSigma": out["sigma"]},
            )
        )
        sig_path = Path(out["denoised_path"]).with_name(
            Path(out["denoised_path"]).name.replace("_mppca", "_mppca_sigma")
        )
        out["sigma_path"] = str(
            save_nifti(
                out["sigma_map"],
                sig_path,
                geometry=image_geometry(image),
                sidecar={"Description": "MP-PCA noise sigma"},
            )
        )
    return out


# ---------------------------------------------------------------------------
# Non-local means
# ---------------------------------------------------------------------------


def denoise_nlmeans(
    image: str | Path | np.ndarray,
    outdir: str | Path | None = None,
    mask: np.ndarray | None = None,
    noise_model: str = "Rician",
    patch_radius: int = 1,
    search_radius: int = 2,
) -> dict[str, Any]:
    """
    Adaptive non-local means denoising (Coupé/Manjón, via ANTs DenoiseImage).

    Each voxel is replaced by a weighted mean of voxels whose surrounding
    patches look alike, with the noise level estimated locally.  Suited to a
    single 3-D image (T1w, T2w, FLAIR) before segmentation or radiomics.  A 4-D
    image is denoised volume by volume; for a series prefer
    :func:`denoise_mppca`.

    Inside tissue it roughly halves the noise SD without biasing the mean,
    but it smooths very sharp boundaries (tissue against air), so measure
    edge-sensitive quantities (volumes, shape features) on the original.

    Parameters
    ----------
    image : path or array, 3-D or 4-D
    outdir : path, optional
        Writes ``<name>_nlm.nii.gz`` there (``image`` must be a path).
    mask : bool array, optional
        Restrict denoising (and the noise estimate) to the mask.
    noise_model : {"Rician", "Gaussian"}
        "Rician" for magnitude images.
    patch_radius, search_radius : int
        Patch and search-window half-widths in voxels.

    Returns
    -------
    dict
        ``denoised`` — array, ``denoised_path`` — written file (when ``outdir``)
    """
    import ants

    if noise_model not in ("Rician", "Gaussian"):
        raise ValueError("noise_model must be 'Rician' or 'Gaussian'")
    data = load_image(image, dtype=np.float32)
    vols = data[..., None] if data.ndim == 3 else data
    ants_mask = None if mask is None else ants.from_numpy(np.asarray(mask, np.float32))
    out_vols = []
    for i in range(vols.shape[-1]):
        img = ants.from_numpy(np.ascontiguousarray(vols[..., i]))
        den = ants.denoise_image(
            img,
            mask=ants_mask,
            shrink_factor=1,
            p=patch_radius,
            r=search_radius,
            noise_model=noise_model,
        )
        out_vols.append(den.numpy())
    denoised = np.stack(out_vols, -1).astype(np.float32)
    if data.ndim == 3:
        denoised = denoised[..., 0]
    out: dict[str, Any] = {"denoised": denoised}
    if outdir is not None:
        out.update(
            _write(
                image,
                outdir,
                "nlm",
                denoised,
                {
                    "Denoising": "non-local means (ANTs DenoiseImage)",
                    "NoiseModel": noise_model,
                    "PatchRadius": patch_radius,
                    "SearchRadius": search_radius,
                },
            )
        )
    return out


def _write(image, outdir, tag: str, arr: np.ndarray, sidecar: dict) -> dict[str, str]:
    if not isinstance(image, (str, Path)):
        raise ValueError("outdir needs image to be a file path (for its geometry)")
    Path(outdir).mkdir(parents=True, exist_ok=True)
    name = Path(image).name
    stem = name[:-7] if name.endswith(".nii.gz") else Path(name).stem
    path = Path(outdir) / f"{stem}_{tag}.nii.gz"
    save_nifti(arr, path, reference=image, sidecar=sidecar)
    return {"denoised_path": str(path)}
