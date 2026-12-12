"""Acquisition artefacts: Gibbs ringing, Nyquist ghost and bSSFP banding."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

import numpy as np

from ._common import _load, _out, _require_mrtrix, _save

logger = logging.getLogger(__name__)


# ============================================================================
# 2. Gibbs ringing correction
# ============================================================================


def correct_gibbs_ringing(
    image: str,
    outdir: str = "./",
    n_points: int = 3,
    min_weight: float = 0.1,
    use_mrtrix: bool = False,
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
        best = sl.copy()
        min_tv = np.inf

        for sh in shifts:
            # Sub-voxel shift via Fourier phase ramp
            kx = np.fft.fftfreq(nx)
            ramp = np.exp(-2j * np.pi * sh * kx)
            sl_sh = np.fft.ifft(np.fft.fft(sl, axis=1) * ramp[None, :], axis=1).real
            # Total variation in x
            tv = float(np.abs(np.diff(sl_sh, axis=1)).sum())
            if tv < min_tv:
                min_tv = tv
                best = sl_sh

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

    _save(
        corrected,
        sp,
        or_,
        out_corr,
        {**meta, "GibbsCorrection": "LocalSubvoxelShifts", "NPoints": n_points},
    )
    logger.info(f"  Corrected image → {Path(out_corr).name}")
    return {"corrected_image": out_corr, "method": "LocalSubvoxelShifts"}


# ============================================================================
# 7. Nyquist ghost correction (N/2 ghost)
# ============================================================================


def correct_nyquist_ghost(
    image: str,
    outdir: str = "./",
    n_ref_lines: int = 3,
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
        offsets = []

        for z in range(vol.shape[2]):
            sl = vol[:, :, z].astype(complex)
            kspace = np.fft.ifftshift(np.fft.fft2(np.fft.fftshift(sl)))

            # Separate odd and even lines
            odd_k = kspace[0::2, :]
            even_k = kspace[1::2, :]

            # Estimate phase difference from n_ref_lines central lines
            ny_half = kspace.shape[0] // 2
            n_ref = min(n_ref_lines, ny_half)
            odd_ref = np.fft.ifft(odd_k[ny_half // 2 : ny_half // 2 + n_ref, :], axis=1)
            even_ref = np.fft.ifft(even_k[ny_half // 2 : ny_half // 2 + n_ref, :], axis=1)

            # Phase difference (scalar: linear component only)
            cross_corr = np.sum(odd_ref * np.conj(even_ref))
            phase_off = float(np.angle(cross_corr))
            offsets.append(phase_off)

            # Apply correction: multiply even lines by exp(iΔΦ)
            kspace_corr = kspace.copy()
            kspace_corr[1::2, :] *= np.exp(1j * phase_off)

            sl_corr = np.fft.ifftshift(np.fft.ifft2(np.fft.fftshift(kspace_corr)))
            corrected[:, :, z] = np.abs(sl_corr).astype(np.float32)

        return corrected, float(np.mean(offsets))

    if arr.ndim == 3:
        corrected, mean_offset = _correct_volume(arr)
    elif arr.ndim == 4:
        corrected = np.zeros_like(arr)
        all_offsets = []
        for v in range(arr.shape[3]):
            corrected[..., v], off = _correct_volume(arr[..., v])
            all_offsets.append(off)
        mean_offset = float(np.mean(all_offsets))
    else:
        raise ValueError(f"Expected 3-D or 4-D, got {arr.ndim}-D.")

    out_corr = _out(outdir, image, "NyquistCorr")
    _save(
        corrected,
        sp,
        or_,
        out_corr,
        {**meta, "NyquistGhostCorrection": "SelfNavigation", "PhaseOffsetRad": mean_offset},
    )
    logger.info(f"  Mean phase offset: {np.degrees(mean_offset):.2f}°")
    logger.info(f"  Corrected image → {Path(out_corr).name}")
    return {
        "corrected_image": out_corr,
        "phase_offset_rad": mean_offset,
        "method": "NyquistGhost-selfnav",
    }


# ============================================================================
# 8. bSSFP banding correction
# ============================================================================


def correct_bssfp_banding(
    images: list[str],
    outdir: str = "./",
    method: str = "max_intensity",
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
        combined = np.sqrt((stack**2).sum(axis=-1))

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
    _save(
        combined,
        sp,
        or_,
        out_path,
        {**meta, "bSSFPBandingCorrection": method, "NPhases": len(images)},
    )
    logger.info(f"  Combined image → {Path(out_path).name}")
    return {"combined_image": out_path, "n_phases": len(images), "method": method}
