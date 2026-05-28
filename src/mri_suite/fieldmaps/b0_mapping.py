"""
b0_mapping.py — B0 Field Map Generation
========================================
Generates B0 field maps from raw MRI data.  The maps are consumed by
corrections_mri.correct_b0_distortion() and can be used for shimming
quality assessment and off-resonance correction.

Methods
-------
  dual_echo_gre       Phase-difference method (two GRE echoes)
  triple_echo         Three-echo phase unwrapping (more robust)
  epi_based           Field estimation from reversed-PE EPI (topup output)
  b0_stats            Summary statistics per ROI

Units
-----
All maps are returned in Hz unless otherwise specified.  To convert:
  Hz → rad/s : multiply by 2π
  Hz → ppm   : divide by Larmor frequency (e.g. 127.74 MHz at 3T)

Quick start
-----------
    from mri_suite.fieldmaps.b0_mapping import dual_echo_gre, b0_stats

    out = dual_echo_gre(
        te1_mag  = "sub01_TE1_mag.nii.gz",
        te1_phase= "sub01_TE1_phase.nii.gz",
        te2_mag  = "sub01_TE2_mag.nii.gz",
        te2_phase= "sub01_TE2_phase.nii.gz",
        te1_ms   = 4.92,    # first echo time (ms)
        te2_ms   = 9.84,    # second echo time (ms)
        outdir   = "./b0/",
    )
    # out["b0_hz"]        — B0 map in Hz
    # out["b0_rad_s"]     — B0 map in rad/s  (for corrections_mri)
    # out["phase_diff"]   — phase difference image (rad)
    # out["magnitude"]    — magnitude image (for masking)

References
----------
Jenkinson M (2003). Fast, automated, N-dimensional phase-unwrapping
algorithm. Magn Reson Med 49(1):193-197.

Bernstein MA et al. (2004). Handbook of MRI Pulse Sequences.
Chapter 13: B0 inhomogeneity and shimming.

Robinson SD et al. (2017). An illustrated comparison of processing
methods for MR phase imaging and QSM. J Magn Reson Imaging 42(1):7-27.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import ants
import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)

__all__ = [
    "dual_echo_gre",
    "triple_echo_gre",
    "epi_based",
    "b0_stats",
    "hz_to_ppm",
    "hz_to_rad_s",
]


# ============================================================================
# Unit conversion helpers
# ============================================================================

def hz_to_ppm(b0_hz: np.ndarray, larmor_hz: float) -> np.ndarray:
    """Convert B0 map from Hz to ppm.  larmor_hz: e.g. 127.74e6 for 3T ¹H."""
    return b0_hz / larmor_hz * 1e6


def hz_to_rad_s(b0_hz: np.ndarray) -> np.ndarray:
    """Convert B0 map from Hz to rad/s."""
    return b0_hz * 2.0 * np.pi


# ============================================================================
# Shared I/O helpers
# ============================================================================

def _load(path: str):
    im  = ants.image_read(path)
    arr = im.numpy().astype(np.float32)
    sp  = tuple(im.spacing[:3])
    or_ = tuple(im.origin[:3])
    jp  = Path(path).with_suffix("").with_suffix(".json")
    meta = json.loads(jp.read_text()) if jp.exists() else {}
    return im, arr, sp, or_, meta


def _save(arr, sp, or_, path, meta=None):
    ants.from_numpy(arr.astype(np.float32), spacing=list(sp),
                    origin=list(or_)).to_file(path)
    jp = Path(path).with_suffix("").with_suffix(".json")
    jp.write_text(json.dumps(meta or {}, indent=2, default=str))
    return str(path)


def _out(outdir, src, tag):
    p    = Path(src)
    stem = p.name.split(".")[0]
    ext  = "." + ".".join(p.name.split(".")[1:])
    return str(Path(outdir) / f"{stem}_{tag}{ext}")


# ============================================================================
# Brain mask helper (Otsu fallback when no mask provided)
# ============================================================================

def _make_mask(mag_arr: np.ndarray, threshold_pctile: float = 20.0) -> np.ndarray:
    """Otsu-like magnitude brain mask from a GRE magnitude image."""
    thresh = float(np.percentile(mag_arr[mag_arr > 0], threshold_pctile))
    rough  = mag_arr > thresh
    # Keep largest connected component
    from scipy.ndimage import binary_fill_holes
    from scipy.ndimage import label as nd_label
    filled  = binary_fill_holes(rough)
    labeled, n = nd_label(filled)
    if n == 0:
        return filled.astype(bool)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    return (labeled == sizes.argmax()).astype(bool)


# ============================================================================
# 1. Dual-echo GRE phase-difference field map
# ============================================================================

def dual_echo_gre(
    te1_phase:   str,
    te2_phase:   str,
    te1_ms:      float,
    te2_ms:      float,
    te1_mag:     str | None = None,
    te2_mag:     str | None = None,
    mask:        str | None = None,
    outdir:      str        = "./",
    unwrap:      bool       = True,
    smooth_mm:   float      = 3.0,
    phase_range: tuple      = (-np.pi, np.pi),
) -> dict:
    """
    Estimate B0 from two GRE phase images (standard phase-difference method).

    The phase difference ΔΦ = Φ(TE2) - Φ(TE1) is proportional to B0:

        ΔΦ(r) = γ · ΔB0(r) · ΔTE   [rad]
        B0(r) = ΔΦ(r) / (2π · ΔTE)  [Hz]

    where ΔTE = TE2 - TE1 (seconds).

    This is the most common fieldmap acquisition: two gradient echoes at
    different TEs are acquired back-to-back in one scan.  The phase images
    must be scaled to radians in [-π, +π] before input.

    Phase wrapping
    --------------
    Because ΔΦ is computed modulo 2π, voxels with |ΔB0| > 1/(2·ΔTE) Hz
    will be wrapped.  Spatial phase unwrapping (Romeo et al. or Laplacian
    methods) removes this ambiguity and is applied by default.

    Parameters
    ----------
    te1_phase : str   Path to first-echo phase NIfTI (rad, scaled to [-π, +π]).
    te2_phase : str   Path to second-echo phase NIfTI.
    te1_ms    : float First echo time (ms).
    te2_ms    : float Second echo time (ms).
    te1_mag   : str or None  Magnitude image for brain masking.
    te2_mag   : str or None  Second magnitude image (used for SNR weighting).
    mask      : str or None  External brain mask NIfTI.
    outdir    : str
    unwrap    : bool  Apply spatial phase unwrapping. Default True.
    smooth_mm : float Gaussian smoothing FWHM (mm) applied after unwrapping.
                      Reduces noise in the fieldmap; 3–5 mm is typical.
                      Set 0 to skip smoothing.
    phase_range : tuple  Expected range of phase values in the input files.
                  Default (-π, +π). Set (-4096, 4096) for Siemens raw scaling.

    Returns
    -------
    dict with keys:
        'b0_hz'       : np.ndarray   B0 map in Hz.
        'b0_rad_s'    : np.ndarray   B0 map in rad/s (for correct_b0_distortion).
        'phase_diff'  : np.ndarray   Wrapped phase difference (rad).
        'b0_path'     : str          Path to written B0 Hz NIfTI.
        'b0_rad_path' : str          Path to written B0 rad/s NIfTI.
    """
    os.makedirs(outdir, exist_ok=True)

    _, ph1_arr, sp, or_, meta1 = _load(te1_phase)
    _, ph2_arr, _, _, _        = _load(te2_phase)

    # Rescale to radians if needed
    lo, hi = phase_range
    if abs(lo) > np.pi or abs(hi) > np.pi:
        ph1_arr = (ph1_arr - lo) / (hi - lo) * 2 * np.pi - np.pi
        ph2_arr = (ph2_arr - lo) / (hi - lo) * 2 * np.pi - np.pi

    delta_te_s = (te2_ms - te1_ms) * 1e-3   # ms → s
    if delta_te_s <= 0:
        raise ValueError(f"TE2 ({te2_ms} ms) must be greater than TE1 ({te1_ms} ms).")

    # Phase difference (modulo 2π → wrapped)
    phase_diff = np.angle(np.exp(1j * (ph2_arr - ph1_arr)))

    # Brain mask
    if mask is not None:
        _, mask_arr, _, _, _ = _load(mask)
        brain_mask = mask_arr > 0
    elif te1_mag is not None:
        _, mag_arr, _, _, _ = _load(te1_mag)
        brain_mask = _make_mask(mag_arr)
    else:
        brain_mask = np.ones(ph1_arr.shape, dtype=bool)

    # Phase unwrapping (Laplacian method — fast, no external dependency)
    if unwrap:
        phase_diff = _laplacian_unwrap(phase_diff, brain_mask)

    # Zero-out background
    phase_diff_masked = phase_diff * brain_mask

    # B0 map in Hz
    b0_hz = phase_diff_masked / (2.0 * np.pi * delta_te_s)

    # Gaussian smoothing (in-brain only)
    if smooth_mm > 0:
        sigma_vox = smooth_mm / (2.355 * np.mean(sp))
        b0_hz = ndimage.gaussian_filter(b0_hz, sigma=sigma_vox) * brain_mask

    b0_rad = hz_to_rad_s(b0_hz)

    logger.info(f"[B0map] ΔTE={delta_te_s*1000:.2f} ms  "
                f"range [{b0_hz[brain_mask].min():.1f}, {b0_hz[brain_mask].max():.1f}] Hz")

    meta = {**meta1, "B0Method": "dual_echo_gre",
            "TE1_ms": te1_ms, "TE2_ms": te2_ms,
            "DeltaTE_s": delta_te_s, "Units": "Hz"}

    out_hz  = _out(outdir, te1_phase, "B0map_Hz")
    out_rad = _out(outdir, te1_phase, "B0map_radps")
    _save(b0_hz,  sp, or_, out_hz,  {**meta, "Units": "Hz"})
    _save(b0_rad, sp, or_, out_rad, {**meta, "Units": "rad/s"})

    return {
        "b0_hz":       b0_hz,
        "b0_rad_s":    b0_rad,
        "phase_diff":  phase_diff_masked,
        "b0_path":     out_hz,
        "b0_rad_path": out_rad,
    }


def _laplacian_unwrap(phase: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Laplacian-based phase unwrapping (Schofield & Zhu 2003).

    Solves ∇²u = ∇²φ where φ is the wrapped phase and u is the unwrapped
    result.  This is implemented via Fourier differentiation (FFT-based
    Laplacian), which is fast and requires no external tools.

    The method handles 3-D volumes directly.  It assumes the unwrapping
    boundary conditions are satisfied at the image edges (zero-padding
    implicitly enforced by FFT periodicity).

    Parameters
    ----------
    phase : np.ndarray (x, y, z)   Wrapped phase in radians.
    mask  : np.ndarray (x, y, z)   Boolean brain mask.
    """
    # Laplacian of wrapped phase (computed via cos/sin derivatives)
    # ∇²φ_w = div(grad φ_w) approximated by central differences
    laplacian = np.zeros_like(phase)
    for axis in range(min(phase.ndim, 3)):
        # Second-order finite difference
        laplacian += (
            np.roll(phase, -1, axis=axis)
            - 2 * phase
            + np.roll(phase, +1, axis=axis)
        )

    # Invert Laplacian via FFT
    shape = phase.shape
    # Build the eigenvalue array for the Laplacian operator
    coords = [np.fft.fftfreq(s) for s in shape]
    grids  = np.meshgrid(*coords, indexing='ij')
    L_eig  = sum(-4 * np.sin(np.pi * g) ** 2 for g in grids)
    L_eig[0, 0, 0] = 1.0   # avoid divide by zero at DC

    fft_lap = np.fft.fftn(laplacian)
    fft_unw = fft_lap / L_eig
    unwrapped = np.fft.ifftn(fft_unw).real

    return unwrapped * mask


# ============================================================================
# 2. Triple-echo GRE field map (more robust to noise)
# ============================================================================

def triple_echo_gre(
    phases_te: list[tuple[str, float]],
    mag_te:    list[str] | None = None,
    mask:      str | None       = None,
    outdir:    str              = "./",
    smooth_mm: float            = 3.0,
) -> dict:
    """
    Estimate B0 from three GRE phase images using weighted least squares.

    Three echoes allow a more robust field estimate than dual-echo by
    using the redundant measurement to suppress noise.  The optimal
    weights are proportional to the magnitude-squared (SNR weighting).

    Parameters
    ----------
    phases_te : list of (phase_path, TE_ms) tuples.  Must have exactly 3.
    mag_te    : list of magnitude paths (same order as phases_te).
                Used for SNR weighting.  Optional.
    mask      : str or None   External brain mask NIfTI.
    outdir    : str
    smooth_mm : float   Gaussian smoothing FWHM (mm). Default 3.

    Returns
    -------
    dict with keys:
        'b0_hz'    : np.ndarray
        'b0_rad_s' : np.ndarray
        'b0_path'  : str
    """
    if len(phases_te) != 3:
        raise ValueError(f"Exactly 3 echo pairs required, got {len(phases_te)}.")
    os.makedirs(outdir, exist_ok=True)

    phases = []
    tes    = []
    sp = or_ = meta = None
    for path, te_ms in sorted(phases_te, key=lambda x: x[1]):
        _, arr, sp, or_, meta = _load(path)
        phases.append(arr)
        tes.append(te_ms * 1e-3)   # ms → s

    # Magnitude weights (SNR weighting)
    if mag_te:
        weights = []
        for mpath in sorted(mag_te):
            _, marr, _, _, _ = _load(mpath)
            weights.append(marr ** 2)
    else:
        weights = [np.ones_like(phases[0])] * 3

    # Brain mask
    if mask is not None:
        _, mask_arr, _, _, _ = _load(mask)
        brain_mask = mask_arr > 0
    else:
        brain_mask = np.ones(phases[0].shape, dtype=bool)

    # Weighted LS estimate: B0 = Σ(w_i * ΔΦ_i/ΔTE_i) / Σ(w_i)
    # using pairs (TE1,TE2) and (TE2,TE3) for redundancy
    pairs   = [(0, 1), (1, 2), (0, 2)]
    b0_sum  = np.zeros_like(phases[0])
    w_sum   = np.zeros_like(phases[0])

    for i, j in pairs:
        d_te   = tes[j] - tes[i]
        d_phi  = np.angle(np.exp(1j * (phases[j] - phases[i])))
        d_phi  = _laplacian_unwrap(d_phi, brain_mask)
        b0_est = d_phi / (2.0 * np.pi * d_te)
        w      = (weights[i] + weights[j]) / 2.0
        b0_sum += w * b0_est
        w_sum  += w

    with np.errstate(divide='ignore', invalid='ignore'):
        b0_hz = np.where(w_sum > 0, b0_sum / w_sum, 0.0) * brain_mask

    if smooth_mm > 0:
        sigma_vox = smooth_mm / (2.355 * np.mean(sp))
        b0_hz = ndimage.gaussian_filter(b0_hz, sigma=sigma_vox) * brain_mask

    b0_rad = hz_to_rad_s(b0_hz)
    logger.info(f"[B0map/triple] range [{b0_hz[brain_mask].min():.1f}, {b0_hz[brain_mask].max():.1f}] Hz")

    ref_path = phases_te[0][0]
    out_hz  = _out(outdir, ref_path, "B0map_triple_Hz")
    out_rad = _out(outdir, ref_path, "B0map_triple_radps")
    _save(b0_hz,  sp, or_, out_hz,  {**meta, "B0Method": "triple_echo", "Units": "Hz"})
    _save(b0_rad, sp, or_, out_rad, {**meta, "B0Method": "triple_echo", "Units": "rad/s"})

    return {"b0_hz": b0_hz, "b0_rad_s": b0_rad, "b0_path": out_hz}


# ============================================================================
# 3. EPI-based field map (from FSL topup output)
# ============================================================================

def epi_based(
    topup_fieldmap: str,
    outdir:         str   = "./",
    smooth_mm:      float = 3.0,
) -> dict:
    """
    Load and return the B0 field map produced by FSL topup.

    topup writes a fieldmap in rad/s.  This function loads it, converts
    to Hz, applies optional smoothing, and writes the outputs in the
    standard format consumed by the rest of the suite.

    Parameters
    ----------
    topup_fieldmap : str
        Path to the topup fieldmap NIfTI (*_fieldmap.nii.gz from topup --fout).
        Units: rad/s.
    outdir    : str
    smooth_mm : float   Gaussian smoothing FWHM (mm). Default 3.

    Returns
    -------
    dict with keys:
        'b0_hz'    : np.ndarray
        'b0_rad_s' : np.ndarray
        'b0_path'  : str
    """
    os.makedirs(outdir, exist_ok=True)
    _, rad_arr, sp, or_, meta = _load(topup_fieldmap)

    if smooth_mm > 0:
        sigma_vox = smooth_mm / (2.355 * np.mean(sp))
        rad_arr   = ndimage.gaussian_filter(rad_arr, sigma=sigma_vox)

    hz_arr = rad_arr / (2.0 * np.pi)
    logger.info(f"[B0map/epi] topup map range [{hz_arr.min():.1f}, {hz_arr.max():.1f}] Hz")

    out_hz  = _out(outdir, topup_fieldmap, "B0map_Hz")
    out_rad = _out(outdir, topup_fieldmap, "B0map_radps")
    _save(hz_arr,  sp, or_, out_hz,  {**meta, "B0Method": "topup", "Units": "Hz"})
    _save(rad_arr, sp, or_, out_rad, {**meta, "B0Method": "topup", "Units": "rad/s"})

    return {"b0_hz": hz_arr, "b0_rad_s": rad_arr, "b0_path": out_hz}


# ============================================================================
# 4. B0 summary statistics
# ============================================================================

def b0_stats(
    b0_hz:   np.ndarray,
    mask:    np.ndarray | None = None,
    rois:    dict | None       = None,
) -> dict:
    """
    Compute B0 inhomogeneity summary statistics.

    Parameters
    ----------
    b0_hz : np.ndarray
        B0 map in Hz.
    mask : np.ndarray or None
        Boolean brain mask.  If None, all non-zero voxels are used.
    rois : dict or None
        Optional {roi_name: bool_mask} for per-ROI statistics.

    Returns
    -------
    dict with keys:
        'mean_hz'     : float   Mean B0 offset (Hz) — should be near 0 after shimming
        'std_hz'      : float   Std deviation (Hz) — measures inhomogeneity
        'peak_to_peak': float   Max - min (Hz) within the brain
        'pct95_hz'    : float   95th percentile absolute deviation
        'roi_stats'   : dict    Per-ROI stats (if rois provided)

    Interpretation
    --------------
    After active shimming on a well-configured scanner:
      std_hz < 30 Hz   — excellent shim (typical 3T brain with 2nd-order shimming)
      std_hz 30–60 Hz  — acceptable
      std_hz > 60 Hz   — poor shim; susceptibility artefacts likely in EPI/DTI
    """
    if mask is None:
        mask = b0_hz != 0

    vals   = b0_hz[mask]
    result = {
        "mean_hz":      float(np.mean(vals)),
        "std_hz":       float(np.std(vals)),
        "peak_to_peak": float(np.ptp(vals)),
        "pct95_hz":     float(np.percentile(np.abs(vals), 95)),
        "n_voxels":     int(mask.sum()),
    }

    if rois:
        roi_stats = {}
        for roi_name, roi_mask in rois.items():
            roi_vals = b0_hz[roi_mask & mask]
            if roi_vals.size == 0:
                roi_stats[roi_name] = {}
                continue
            roi_stats[roi_name] = {
                "mean_hz": float(np.mean(roi_vals)),
                "std_hz":  float(np.std(roi_vals)),
                "n_vox":   int(roi_vals.size),
            }
        result["roi_stats"] = roi_stats

    logger.info(f"[B0stats] mean={result['mean_hz']:.1f} Hz, "
                f"std={result['std_hz']:.1f} Hz, "
                f"p2p={result['peak_to_peak']:.1f} Hz")
    return result
