"""
Chemical Exchange Saturation Transfer (CEST) and APT Mapping
=============================================================
CEST and Amide Proton Transfer (APT) mapping for quantitative MRI.

Physics background
------------------
CEST: RF irradiation at offset ω saturates exchangeable proton pools.
Saturation transfers to bulk water via chemical exchange.
Z-spectrum = S(ω)/S0, minimum at 0 ppm (direct water saturation).

APT (Amide Proton Transfer): exchange from backbone amide NH at +3.5 ppm.
Sensitive to protein content and pH. APT* = MTR_asym(3.5 ppm).

NOE: nuclear Overhauser effect at -3.5 ppm (aliphatic protons).

B0 correction required: scanner field inhomogeneity shifts the Z-spectrum.
WASSR method: find ω of Z_min and shift spectrum to centre it.

MTR_asym(Δω) = Z(-Δω) - Z(+Δω): asymmetry metric isolating non-symmetric
exchange effects.

References
----------
Ward KM et al. (2000). A new class of contrast agents for MRI based on
proton chemical exchange dependent saturation transfer. J Magn Reson
143(1):79-87.

Jones CK et al. (2012). Nuclear Overhauser enhancement (NOE) imaging in
the human brain at 7 T. NeuroImage 63(1):201-9.

Kim M et al. (2009). Water saturation shift referencing (WASSR) for
chemical exchange saturation transfer (CEST) experiments. Magn Reson Med
61(6):1441-50.

Zhou J et al. (2003). Using the amide proton signals of intracellular
proteins and peptides to detect pH effects in MRI. Nat Med 9(8):1085-90.

Quick start
-----------
    from mri_suite.mapping.exchange.cest_mapping import compute_zspectrum, correct_b0_wassr
    from mri_suite.mapping.exchange.cest_mapping import compute_mtr_asym, compute_apt_weighted
    from mri_suite.mapping.exchange.cest_mapping import fit_lorentzian, CESTResult

    offsets = np.linspace(-6, 6, 25)            # ppm

    # Build Z-spectrum from a 4-D CEST series
    zout = compute_zspectrum("cest_4d.nii.gz", "s0.nii.gz", offsets)

    # B0 correction via WASSR
    b0out = correct_b0_wassr(zout["z_spectrum"], offsets)

    # APT* / MTR_asym
    apt = compute_mtr_asym(b0out["z_corrected"], offsets)
    print(apt["apt_map"].shape)
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import curve_fit

from mri_suite.core.fitting import warn_failed_fits
from mri_suite.core.parallel import map_voxels

logger = logging.getLogger(__name__)

# ============================================================================
# Public API
# ============================================================================
__all__ = [
    "compute_zspectrum",
    "correct_b0_wassr",
    "compute_mtr_asym",
    "fit_lorentzian",
    "compute_apt_weighted",
    "CESTResult",
]

# Proton gyromagnetic ratio (Hz/T)
_GAMMA_H_HZ_T = 42.577e6


# ============================================================================
# I/O helpers
# ============================================================================


def _load(path: str) -> np.ndarray:
    """Load a NIfTI via ANTs and return a float32 numpy array."""
    import ants

    return ants.image_read(str(path)).numpy().astype(np.float32)


# ============================================================================
# Dataclass
# ============================================================================


@dataclass
class CESTResult:
    """Container for a complete CEST / APT pipeline result.

    Attributes
    ----------
    z_spectrum : np.ndarray
        Raw Z-spectrum (x, y, z, n_offsets).
    z_corrected : np.ndarray
        B0-corrected Z-spectrum (x, y, z, n_offsets).
    b0_shift_ppm : np.ndarray
        Per-voxel B0 offset (ppm) estimated by WASSR (x, y, z).
    mtr_asym_map : np.ndarray
        MTR_asym at the target ppm (default 3.5 ppm) (x, y, z).
    apt_map : np.ndarray
        APT* map (identical to mtr_asym_map at 3.5 ppm) (x, y, z).
    lorentzian_fits : dict
        Output of :func:`fit_lorentzian` (amplitude/width/center maps,
        z_fit, fit_residual).
    """

    z_spectrum: np.ndarray
    z_corrected: np.ndarray
    b0_shift_ppm: np.ndarray
    mtr_asym_map: np.ndarray
    apt_map: np.ndarray
    lorentzian_fits: dict = field(default_factory=dict)


# ============================================================================
# Z-spectrum computation
# ============================================================================


def compute_zspectrum(
    cest_series: str | np.ndarray,
    s0_image: str | np.ndarray | None,
    offsets_ppm: np.ndarray,
    mask: np.ndarray | None = None,
    outdir: str = "./",
) -> dict:
    """
    Compute the Z-spectrum from a 4-D CEST acquisition.

    The Z-spectrum is the normalised magnetisation:

        Z(ω) = S(ω) / S0

    where S(ω) is the signal acquired with RF irradiation at offset ω
    and S0 is the fully-relaxed (unsaturated) reference signal.

    Parameters
    ----------
    cest_series : str or np.ndarray
        Path to a NIfTI file **or** a pre-loaded array with shape
        (x, y, z, n_offsets).  Each volume along the last axis was
        acquired at the corresponding entry in *offsets_ppm*.
    s0_image : str, np.ndarray, or None
        Unsaturated reference (acquired at a large |offset| or
        separately).  If ``None``, S0 is estimated as the maximum
        signal along the offset axis.
    offsets_ppm : np.ndarray
        1-D array of RF offsets in ppm, length n_offsets.
    mask : np.ndarray or None
        Boolean (x, y, z) mask.  Voxels outside the mask are set to 0.
        If ``None``, all voxels with S0 > 0 are included.
    outdir : str
        Output directory (created if absent).  Currently reserved for
        future NIfTI output; no files are written by this function.

    Returns
    -------
    dict
        ``z_spectrum``  — (x, y, z, n_offsets) Z-spectrum clipped to [0, 1].
        ``s0``          — (x, y, z) S0 reference image.
        ``offsets_ppm`` — (n_offsets,) echo of the input offsets.
    """
    os.makedirs(outdir, exist_ok=True)

    # ------------------------------------------------------------------
    # Load / validate inputs
    # ------------------------------------------------------------------
    if isinstance(cest_series, str):
        data = _load(cest_series)
    else:
        data = np.asarray(cest_series, dtype=np.float32)

    if data.ndim != 4:
        raise ValueError(f"cest_series must be 4-D (x, y, z, n_offsets); got shape {data.shape}")

    offsets_ppm = np.asarray(offsets_ppm, dtype=np.float64)
    if data.shape[3] != offsets_ppm.size:
        raise ValueError(
            f"Last dimension of cest_series ({data.shape[3]}) must match "
            f"len(offsets_ppm) ({offsets_ppm.size})."
        )

    # ------------------------------------------------------------------
    # S0 reference
    # ------------------------------------------------------------------
    if s0_image is None:
        s0 = data.max(axis=3)
        logger.debug("S0 estimated as max along offset axis.")
    elif isinstance(s0_image, str):
        s0 = _load(s0_image)
    else:
        s0 = np.asarray(s0_image, dtype=np.float32)

    if s0.shape != data.shape[:3]:
        raise ValueError(f"s0 shape {s0.shape} does not match spatial dims {data.shape[:3]}.")

    # ------------------------------------------------------------------
    # Mask
    # ------------------------------------------------------------------
    if mask is None:
        mask = s0 > 0

    # ------------------------------------------------------------------
    # Z-spectrum
    # ------------------------------------------------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(
            mask[..., np.newaxis] & (s0[..., np.newaxis] > 0),
            data / s0[..., np.newaxis],
            0.0,
        )
    z = np.clip(z, 0.0, 1.0).astype(np.float32)

    logger.info("Z-spectrum computed; shape %s.", z.shape)
    return {
        "z_spectrum": z,
        "s0": s0,
        "offsets_ppm": offsets_ppm,
    }


# ============================================================================
# B0 correction — WASSR
# ============================================================================


def correct_b0_wassr(
    z_spectrum: np.ndarray,
    offsets_ppm: np.ndarray,
    mask: np.ndarray | None = None,
    B0_T: float = 3.0,
) -> dict:
    """
    B0-correct a Z-spectrum using the WASSR method.

    For each voxel the Z-spectrum is fit by a cubic spline and the
    offset at which the spline is minimised is taken as the B0-induced
    frequency shift (Δω).  The Z-spectrum is then re-interpolated on a
    shifted grid so that the minimum falls at 0 ppm.

    Parameters
    ----------
    z_spectrum : np.ndarray
        (x, y, z, n_offsets) Z-spectrum from :func:`compute_zspectrum`.
    offsets_ppm : np.ndarray
        1-D array of RF offsets in ppm.
    mask : np.ndarray or None
        Boolean (x, y, z).  If ``None``, all voxels processed.
    B0_T : float
        Static field strength in Tesla (default 3.0 T), used to
        convert the ppm shift to Hz.

    Returns
    -------
    dict
        ``z_corrected``   — (x, y, z, n_offsets) B0-corrected Z-spectrum.
        ``b0_shift_ppm``  — (x, y, z) per-voxel B0 shift in ppm.
                            Positive = scanner higher than nominal.
        ``b0_shift_hz``   — (x, y, z) shift in Hz.
    """
    z_spectrum = np.asarray(z_spectrum, dtype=np.float64)
    offsets_ppm = np.asarray(offsets_ppm, dtype=np.float64)

    nx, ny, nz, noff = z_spectrum.shape
    if offsets_ppm.size != noff:
        raise ValueError("offsets_ppm length must match the last axis of z_spectrum.")

    if mask is None:
        mask = np.ones((nx, ny, nz), dtype=bool)

    # Sort offsets so the spline is monotone in x
    sort_idx = np.argsort(offsets_ppm)
    off_sorted = offsets_ppm[sort_idx]

    b0_shift_ppm = np.zeros((nx, ny, nz), dtype=np.float32)
    z_corrected = np.zeros_like(z_spectrum, dtype=np.float32)

    # Dense evaluation grid for sub-ppm spline minimum search
    off_dense = np.linspace(off_sorted[0], off_sorted[-1], 10 * noff)

    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                if not mask[ix, iy, iz]:
                    continue

                z_vox = z_spectrum[ix, iy, iz, sort_idx]

                # Fit cubic spline
                cs = CubicSpline(off_sorted, z_vox)

                # Find minimum on dense grid
                z_dense = cs(off_dense)
                shift_ppm = float(off_dense[np.argmin(z_dense)])
                b0_shift_ppm[ix, iy, iz] = shift_ppm

                # Re-interpolate: Z_corr(ω) = Z_orig(ω + shift_ppm) so that
                # the minimum, originally at shift_ppm, is translated to 0 ppm.
                z_corrected[ix, iy, iz, :] = np.clip(cs(offsets_ppm + shift_ppm), 0.0, 1.0).astype(
                    np.float32
                )

    b0_shift_hz = (b0_shift_ppm * B0_T * _GAMMA_H_HZ_T * 1e-6).astype(np.float32)

    logger.info(
        "WASSR B0 correction complete; mean shift = %.3f ppm.",
        float(np.nanmean(b0_shift_ppm[mask])),
    )
    return {
        "z_corrected": z_corrected,
        "b0_shift_ppm": b0_shift_ppm,
        "b0_shift_hz": b0_shift_hz,
    }


# ============================================================================
# MTR_asym / APT*
# ============================================================================


def compute_mtr_asym(
    z_corrected: np.ndarray,
    offsets_ppm: np.ndarray,
    target_ppm: float = 3.5,
    mask: np.ndarray | None = None,
) -> dict:
    """
    Compute MTR_asym and APT* from a B0-corrected Z-spectrum.

        MTR_asym(Δω) = Z(-Δω) - Z(+Δω)

    APT* is defined as MTR_asym evaluated at Δω = 3.5 ppm (default).

    Parameters
    ----------
    z_corrected : np.ndarray
        (x, y, z, n_offsets) B0-corrected Z-spectrum.
    offsets_ppm : np.ndarray
        1-D offset array matching the last axis.
    target_ppm : float
        Offset at which to evaluate the asymmetry (default 3.5 ppm).
    mask : np.ndarray or None
        Boolean (x, y, z).

    Returns
    -------
    dict
        ``mtr_asym_map`` — (x, y, z) MTR_asym at *target_ppm*.
        ``apt_map``      — (x, y, z) identical values; distinct key for
                          downstream code that expects the APT label.
    """
    z_corrected = np.asarray(z_corrected, dtype=np.float64)
    offsets_ppm = np.asarray(offsets_ppm, dtype=np.float64)

    nx, ny, nz, noff = z_corrected.shape
    if mask is None:
        mask = np.ones((nx, ny, nz), dtype=bool)

    mtr_asym_map = np.zeros((nx, ny, nz), dtype=np.float32)

    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                if not mask[ix, iy, iz]:
                    continue

                z_vox = z_corrected[ix, iy, iz, :]

                # Linear interpolation at ±target_ppm
                z_neg = float(np.interp(-target_ppm, offsets_ppm, z_vox))
                z_pos = float(np.interp(target_ppm, offsets_ppm, z_vox))

                mtr_asym_map[ix, iy, iz] = z_neg - z_pos

    logger.info(
        "MTR_asym computed at %.1f ppm; mean = %.4f.",
        target_ppm,
        float(np.nanmean(mtr_asym_map[mask])),
    )
    return {
        "mtr_asym_map": mtr_asym_map,
        "apt_map": mtr_asym_map.copy(),  # same values, explicit label
    }


# ============================================================================
# Lorentzian pool fitting
# ============================================================================


def _make_lorentzian_model(centers: list[float]):
    """Return a model function with pool centres fixed."""

    def model(omega, *params):
        """
        params = [A_0, dw_0, A_1, dw_1, …] for len(centers) pools.
        """
        z = np.ones_like(omega, dtype=np.float64)
        for k, omega0 in enumerate(centers):
            A_k = params[2 * k]
            dw_k = params[2 * k + 1]
            half = (dw_k / 2.0) ** 2
            z -= A_k * half / ((omega - omega0) ** 2 + half)
        return z

    return model


def _fit_lorentzian_voxel(centers, offsets_ppm, p0, lb, ub, z_vox):
    """Fit one Z-spectrum; returns NaN for every parameter when the fit fails."""
    try:
        popt, _ = curve_fit(
            _make_lorentzian_model(centers),
            offsets_ppm,
            z_vox,
            p0=p0,
            bounds=(lb, ub),
            maxfev=2000,
        )
    except (RuntimeError, ValueError):
        return np.full(len(p0), np.nan)
    return popt


def fit_lorentzian(
    z_spectrum: np.ndarray,
    offsets_ppm: np.ndarray,
    pool_centers_ppm: list[float] | None = None,
    mask: np.ndarray | None = None,
    n_jobs: int | None = None,
) -> dict:
    """
    Fit a multi-pool Lorentzian model to the Z-spectrum.

    Model:

        Z(ω) = 1 − Σ_k A_k · (Δω_k/2)² / ((ω − ω0_k)² + (Δω_k/2)²)

    Pool centres ω0_k are fixed during fitting; amplitude A_k and FWHM
    Δω_k are free parameters bounded to A_k ∈ [0, 1], Δω_k ∈ [0.1, 10].

    Parameters
    ----------
    z_spectrum : np.ndarray
        (x, y, z, n_offsets) Z-spectrum (may be raw or B0-corrected).
    offsets_ppm : np.ndarray
        1-D offset array.
    pool_centers_ppm : list of float or None
        Pool centres in ppm.  Default: ``[0.0, 3.5, -3.5]``
        (water, amide, NOE).
    mask : np.ndarray or None
        Boolean (x, y, z).
    n_jobs : int or None
        Worker processes for the voxel fits (default: ``MRI_SUITE_N_JOBS`` or
        all cores; ``1`` = serial).  Results do not depend on it.

    Returns
    -------
    dict
        Per-pool maps: ``amplitude_{name}``, ``width_{name}``,
        ``center_{name}`` where *name* is derived from the pool label
        table below (or ``pool{k}`` for custom centres).
        Also: ``z_fit`` (x, y, z, n_offsets) and
        ``fit_residual`` (x, y, z, root-mean-square residual).
        Voxels whose fit fails are NaN in all of these except the fixed
        ``center_{name}``, and one warning is logged with their number.

    Pool label table
    ----------------
    0.0 ppm  → ``water``
    3.5 ppm  → ``amide``
    −3.5 ppm → ``noe``
    other    → ``pool{k}``
    """
    if pool_centers_ppm is None:
        pool_centers_ppm = [0.0, 3.5, -3.5]

    _POOL_NAMES = {0.0: "water", 3.5: "amide", -3.5: "noe"}

    pool_labels = [_POOL_NAMES.get(c, f"pool{k}") for k, c in enumerate(pool_centers_ppm)]

    z_spectrum = np.asarray(z_spectrum, dtype=np.float64)
    offsets_ppm = np.asarray(offsets_ppm, dtype=np.float64)

    nx, ny, nz, noff = z_spectrum.shape
    n_pools = len(pool_centers_ppm)

    if mask is None:
        mask = np.ones((nx, ny, nz), dtype=bool)

    # Output arrays
    amp_maps = {f"amplitude_{lbl}": np.zeros((nx, ny, nz), np.float32) for lbl in pool_labels}
    width_maps = {f"width_{lbl}": np.zeros((nx, ny, nz), np.float32) for lbl in pool_labels}
    center_maps = {
        f"center_{lbl}": np.full((nx, ny, nz), float("nan"), np.float32) for lbl in pool_labels
    }
    z_fit = np.zeros_like(z_spectrum, dtype=np.float32)
    fit_residual = np.zeros((nx, ny, nz), dtype=np.float32)

    model_fn = _make_lorentzian_model(pool_centers_ppm)

    # Bounds: [A_0, dw_0, A_1, dw_1, ...]
    lb = [0.0, 0.1] * n_pools
    ub = [1.0, 10.0] * n_pools
    # Initial guess: A=0.5, dw=1.0 for all pools
    p0 = [0.5, 1.0] * n_pools

    # A voxel whose fit fails (no convergence, or invalid values) is NaN.
    voxels = np.argwhere(mask)
    fits = map_voxels(
        _fit_lorentzian_voxel,
        z_spectrum[mask],
        before=(list(pool_centers_ppm), offsets_ppm, p0, lb, ub),
        n_jobs=n_jobs,
        label="CEST Lorentzian",
    )
    for (ix, iy, iz), popt in zip(voxels, fits):
        for k, lbl in enumerate(pool_labels):
            amp_maps[f"amplitude_{lbl}"][ix, iy, iz] = popt[2 * k]
            width_maps[f"width_{lbl}"][ix, iy, iz] = popt[2 * k + 1]
            center_maps[f"center_{lbl}"][ix, iy, iz] = pool_centers_ppm[k]

        z_vox = z_spectrum[ix, iy, iz, :]
        z_hat = model_fn(offsets_ppm, *popt)
        z_fit[ix, iy, iz, :] = z_hat.astype(np.float32)
        fit_residual[ix, iy, iz] = float(np.sqrt(np.mean((z_vox - z_hat) ** 2)))

    warn_failed_fits(
        logger,
        "CEST Lorentzian fit",
        [np.isnan(popt).any() for popt in fits],
        "their amplitudes and widths are NaN",
    )
    logger.info("Lorentzian fitting complete (%d pools).", n_pools)

    result = {}
    result.update(amp_maps)
    result.update(width_maps)
    result.update(center_maps)
    result["z_fit"] = z_fit
    result["fit_residual"] = fit_residual
    return result


# ============================================================================
# APT weighted (APTw) — Zhou 2019
# ============================================================================


def compute_apt_weighted(
    z_corrected: np.ndarray,
    offsets_ppm: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict:
    """
    Compute the APT-weighted (APTw) map.

    APTw is defined as MTR_asym evaluated at 3.5 ppm from a
    B0-corrected Z-spectrum (Zhou 2019).  Identical in calculation to
    :func:`compute_mtr_asym` with ``target_ppm=3.5``; provided as a
    distinct function for workflow clarity.

    Parameters
    ----------
    z_corrected : np.ndarray
        (x, y, z, n_offsets) B0-corrected Z-spectrum.
    offsets_ppm : np.ndarray
        1-D offset array in ppm.
    mask : np.ndarray or None
        Boolean (x, y, z).

    Returns
    -------
    dict
        ``aptw_map``          — (x, y, z) APTw values.
        ``mtr_asym_35_map``   — (x, y, z) MTR_asym at 3.5 ppm (identical
                                to ``aptw_map``).
    """
    out = compute_mtr_asym(
        z_corrected,
        offsets_ppm,
        target_ppm=3.5,
        mask=mask,
    )
    aptw = out["mtr_asym_map"].copy()

    logger.info("APTw map computed; mean = %.4f.", float(np.nanmean(aptw)))
    return {
        "aptw_map": aptw,
        "mtr_asym_35_map": out["mtr_asym_map"],
    }
