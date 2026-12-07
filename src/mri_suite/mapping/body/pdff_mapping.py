"""
pdff_mapping.py — Proton Density Fat Fraction (PDFF) Quantification
====================================================================
Dedicated, full-featured PDFF estimation from multi-echo GRE data.

Expands on the lightweight Dixon utility in ``liver_mapping`` with:

  * **Multi-peak fat spectral model** (Hamilton 2011 / Bydder 2008,
    7 peaks) for accurate PDFF independent of T2* bias
  * **T1 bias correction** for spoiled GRE (flip-angle-based)
  * **Rician noise-bias correction** for magnitude-only acquisitions
  * **IDEAL-like iterative field-map estimation** for robust B0 correction
  * **Cramér-Rao lower bound (CRLB)** uncertainty maps
  * **Bootstrap confidence-interval maps** for population studies
  * **Clinical steatosis grading** with CAP-equivalent percentile lookup
  * **ROI summary** with percentile statistics and reproducibility CoV

Physics Background
------------------
The complex signal at echo time TE_k in a multi-echo GRE sequence is:

    S(TE_k) = (W + F · Ψ(TE_k)) · e^{(−R2* + i·2π·f_B0)·TE_k}

where

    Ψ(TE_k) = Σ_p  a_p · e^{i·2π·f_p·TE_k}     (multi-peak fat phasor)

and  {a_p, f_p} are the relative amplitudes and chemical-shift frequencies
of the fat spectral peaks (see FAT_PEAKS_7 below).

PDFF is defined as:

    PDFF = |F| / (|W| + |F|)

T1 bias (flip-angle correction)
    In spoiled GRE, tissues with shorter T1 appear brighter, biasing fat
    signal high.  For flip angle α and TR:

        E1_fat   = exp(−TR/T1_fat)
        E1_water = exp(−TR/T1_water)
        C_fat    = (1 − E1_fat)  · sin α / (1 − E1_fat  · cos α)
        C_water  = (1 − E1_water)· sin α / (1 − E1_water· cos α)
        PDFF_corr = PDFF_obs · (C_water / C_fat)

Noise bias correction (Rician)
    Magnitude-only signal has Rician noise; at low SNR this inflates small
    values.  The corrected signal amplitude is:

        S_corr = sqrt(max(0,  S_obs² − σ²))

    where σ² is the background noise variance (estimated from a noise ROI
    or from the first few background voxels).

CRLB uncertainty
    For the log-linear R2* fit, the CRLB on R2* is:

        Var(R2*) ≥ (A^T W A)^{−1}_{[R2*, R2*]}

    where W is a diagonal weight matrix (inverse variance of log-signal).
    The CRLB on PDFF propagates through the Dixon equations.

Steatosis grading (PDFF %)
    Grade 0  <  5 %   (none)
    Grade 1   5–33 %  (mild / S1)
    Grade 2  33–66 %  (moderate / S2)
    Grade 3  ≥ 66 %   (severe / S3)

References
----------
Hamilton G et al. (2011) NMR Biomed 24:784–790.   — 7-peak fat model
Bydder M et al. (2008) Magn Reson Imaging 26:141–145.
Reeder SB et al. (2011) JMRI 34:729–749.           — PDFF review
Yu H et al. (2008) Magn Reson Med 60:1122–1134.   — IDEAL
Hernando D et al. (2012) Magn Reson Med 67:638–647. — CRLB for Dixon

Quick Start
-----------
    from mri_suite.mapping.body.pdff_mapping import (
        fit_pdff_3point, fit_pdff_multiecho, fit_pdff_magnitude_multipeak,
        fit_pdff_complex_multipeak,
        correct_t1_bias,
        grade_pdff, roi_pdff_summary, PDFFResult,
    )

    # Fast 3-point Dixon (magnitude, 3-echo GRE)
    result = fit_pdff_3point(echo_data, te_ms=[2.3, 4.6, 6.9])

    # Magnitude multi-echo data: multi-peak fat fit (recommended for magnitude)
    result = fit_pdff_magnitude_multipeak(echo_data, te_ms=te, b0_T=3.0)

    # High-accuracy multi-peak complex fit (6-echo GRE)
    result = fit_pdff_complex_multipeak(
        echo_data, te_ms=[1.2, 2.5, 3.8, 5.1, 6.4, 7.7], b0_T=3.0
    )

    # T1 bias correction
    result_corr = correct_t1_bias(result, flip_angle_deg=3., tr_ms=6.)

    # ROI summary + grading
    summary = roi_pdff_summary(result_corr.pdff_map, liver_mask)
    grade   = grade_pdff(summary["mean_pdff_pct"])
    print(f"Steatosis grade {grade['grade']} ({grade['grade_str']})")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from mri_suite.core.fitting import check_dixon_echo_order, dixon_magnitude
from mri_suite.core.io import image_geometry, save_nifti

logger = logging.getLogger(__name__)

__all__ = [
    # Fit functions
    "fit_pdff_3point",
    "fit_pdff_multiecho",
    "fit_pdff_magnitude_multipeak",
    "fit_pdff_complex_multipeak",
    "fit_pdff_ideal",
    # Corrections
    "correct_t1_bias",
    "correct_noise_bias",
    "estimate_noise_sigma",
    # Uncertainty
    "compute_crlb_maps",
    "bootstrap_pdff_ci",
    # Clinical / summary
    "grade_pdff",
    "roi_pdff_summary",
    # Data containers
    "PDFFResult",
    # Constants
    "FAT_PEAKS_7",
    "FAT_PEAKS_6",
    "STEATOSIS_GRADES",
]


# ── Fat spectral models ───────────────────────────────────────────────────────

# Hamilton 2011 7-peak fat model (relative amplitudes & frequency offsets in Hz
# at 3 T; scale offsets by B0/3 for other field strengths)
# Format: list of (relative_amplitude, frequency_offset_hz_at_3T)
FAT_PEAKS_7: list[tuple[float, float]] = [
    (0.087,  -3.80 * 128.0),   # peak 1  (at 3 T: Δf in Hz = ppm × γ/2π × B0)
    (0.693,  -3.40 * 128.0),   # peak 2  (main methylene peak)
    (0.128,  -2.60 * 128.0),   # peak 3
    (0.004,  -1.94 * 128.0),   # peak 4
    (0.039,  -0.49 * 128.0),   # peak 5
    (0.010,   0.49 * 128.0),   # peak 6
    (0.039,  -4.20 * 128.0),   # peak 7
]

# Bydder 2008 6-peak model (slightly simpler, also widely used)
FAT_PEAKS_6: list[tuple[float, float]] = [
    (0.089,  -3.80 * 128.0),
    (0.598,  -3.40 * 128.0),
    (0.047,  -2.60 * 128.0),
    (0.210,  -1.94 * 128.0),
    (0.040,  -0.49 * 128.0),
    (0.016,   0.49 * 128.0),
]

# Steatosis grading by mean PDFF (%) — Kleiner 2005 / NASH-CRN
STEATOSIS_GRADES: dict[int, tuple[float, float]] = {
    0: (0.0,  5.0),
    1: (5.0,  33.0),
    2: (33.0, 66.0),
    3: (66.0, 100.0),
}
_GRADE_NAMES: dict[int, str] = {
    0: "None",
    1: "Mild (S1)",
    2: "Moderate (S2)",
    3: "Severe (S3)",
}

# Hard clamp on PDFF
_PDFF_MIN = 0.0
_PDFF_MAX = 1.0

# Default T1 values (ms) for T1-bias correction at 3 T
_T1_FAT_MS   = 371.0   # fat T1 at 3 T (Hamilton 2011)
_T1_WATER_MS = 809.0   # liver-water T1 at 3 T (typical)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _load(image: str | np.ndarray) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return image.astype(np.complex64 if np.iscomplexobj(image) else np.float32)
    import ants
    return ants.image_read(str(image)).numpy().astype(np.float32)


def _save(arr: np.ndarray, outdir: str, fname: str, geometry=None) -> None:
    """Save *arr* in *outdir* with *geometry* (no-op when outdir is empty)."""
    if not outdir:
        return
    try:
        save_nifti(arr, Path(outdir) / fname, geometry=geometry)
        logger.debug("Saved %s", Path(outdir) / fname)
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not save %s: %s", fname, exc)


def _fat_phasor(te_s: np.ndarray, peaks: list[tuple[float, float]],
                b0_T: float = 3.0) -> np.ndarray:
    """Complex fat phasor Ψ(TE) for multi-peak model, shape (n_echoes,)."""
    scale = b0_T / 3.0          # scale Hz offsets to current field strength
    psi = np.zeros(len(te_s), dtype=np.complex128)
    for amp, f_hz in peaks:
        psi += amp * np.exp(1j * 2 * np.pi * f_hz * scale * te_s)
    # Normalise so |Ψ| does not artificially inflate F
    psi /= abs(sum(a for a, _ in peaks))
    return psi


def _rician_echoes(data: np.ndarray, noise_sigma) -> np.ndarray:
    """Gudbjartsson correction of magnitude echoes (no-op without σ)."""
    if noise_sigma is None:
        return data
    from mri_suite.preprocessing.denoising import rician_bias_correct

    sigma = np.asarray(noise_sigma, dtype=np.float64)
    if sigma.ndim == 3:
        sigma = sigma[..., np.newaxis]
    return rician_bias_correct(np.abs(data), sigma, "gudbjartsson").astype(np.float64)


def _noise_meta(noise_sigma) -> dict:
    if noise_sigma is None:
        return {}
    s = np.asarray(noise_sigma, dtype=np.float64)
    return {"noise_sigma": float(s) if s.ndim == 0 else float(np.median(s)),
            "noise_correction": "echoes, Gudbjartsson"}


def _ernst_signal(t1_ms: float, tr_ms: float, flip_deg: float) -> float:
    """Ernst equation: steady-state spoiled GRE signal weight."""
    fa  = np.deg2rad(flip_deg)
    E1  = np.exp(-tr_ms / t1_ms)
    return (1.0 - E1) * np.sin(fa) / (1.0 - E1 * np.cos(fa))


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class PDFFResult:
    """
    Container for all maps produced by a PDFF fit.

    Attributes
    ----------
    pdff_map : np.ndarray (x, y, z)
        Proton-density fat fraction [0, 1].
    water_map : np.ndarray
        Water amplitude (a.u.).
    fat_map : np.ndarray
        Fat amplitude (a.u.).
    r2star_map : np.ndarray
        R2* in s⁻¹.
    field_map_hz : np.ndarray
        B0 inhomogeneity in Hz (zeros for magnitude-only fits).
    pdff_ci_lower : np.ndarray or None
        Lower 95 % CI on PDFF [0, 1].
    pdff_ci_upper : np.ndarray or None
        Upper 95 % CI on PDFF [0, 1].
    pdff_crlb : np.ndarray or None
        Cramér-Rao lower bound standard deviation on PDFF.
    t1_corrected : bool
        True if T1-bias correction has been applied.
    noise_corrected : bool
        True if Rician noise-bias correction has been applied.
    method : str
        Name of the fitting method used.
    meta : dict
        Acquisition parameters and any extra metadata.
    """
    pdff_map:       np.ndarray
    water_map:      np.ndarray
    fat_map:        np.ndarray
    r2star_map:     np.ndarray
    field_map_hz:   np.ndarray
    pdff_ci_lower:  np.ndarray | None = None
    pdff_ci_upper:  np.ndarray | None = None
    pdff_crlb:      np.ndarray | None = None
    t1_corrected:   bool                 = False
    noise_corrected:bool                 = False
    method:         str                  = ""
    meta:           dict                 = field(default_factory=dict)

    def as_dict(self) -> dict:
        """Return all array maps as a plain dict for use with QuantSummary."""
        d: dict[str, np.ndarray] = {
            "pdff_map":     self.pdff_map,
            "water_map":    self.water_map,
            "fat_map":      self.fat_map,
            "r2star_map":   self.r2star_map,
            "field_map_hz": self.field_map_hz,
        }
        if self.pdff_ci_lower is not None:
            d["pdff_ci_lower"] = self.pdff_ci_lower
        if self.pdff_ci_upper is not None:
            d["pdff_ci_upper"] = self.pdff_ci_upper
        if self.pdff_crlb is not None:
            d["pdff_crlb"] = self.pdff_crlb
        return d


# ── fit_pdff_3point ───────────────────────────────────────────────────────────

def fit_pdff_3point(
    multi_echo_image: str | np.ndarray,
    te_ms: list[float] | np.ndarray,
    mask:   np.ndarray | None = None,
    outdir: str = "",
    noise_sigma: float | np.ndarray | None = None,
) -> PDFFResult:
    """
    Fast 3-point Dixon PDFF from a 3-echo magnitude GRE acquisition.

    Assumes the first echo is nominally in-phase (IP), the second is
    out-of-phase (OP), and optionally the third is in-phase again (IP2):

        PDFF = max(0, (IP − OP) / (2 · IP))

    This is the simplest and fastest method but does not correct for T2*
    decay between echoes, T1 bias, or noise bias.  Use for quick screening;
    prefer :func:`fit_pdff_multiecho` or :func:`fit_pdff_complex_multipeak`
    for quantitative results.

    With the opposite order (echo 1 opposed phase) the formula gives PDFF = 0
    in every voxel.  The field strength is not an argument here, so the echo
    times cannot be checked; instead a ``UserWarning`` is issued when the data
    show that order (echo 2 brighter than the decay through echoes 1 and 3 in
    most fat-containing voxels; see
    :func:`mri_suite.core.fitting.check_dixon_echo_order`).

    Parameters
    ----------
    multi_echo_image : array (x, y, z, ≥3) or NIfTI path
        Magnitude signal.  Only the first three echoes are used.
    te_ms : array-like, length ≥ 3
        Echo times in milliseconds.
    mask : np.ndarray (x, y, z) bool, optional
        Foreground mask.  Voxels outside the mask are set to zero.
    outdir : str
        Directory for NIfTI output.  Pass ``""`` to skip saving.

    noise_sigma : float or array (x, y, z), optional
        Per-echo noise σ (see :func:`estimate_noise_sigma`).  When given, each
        magnitude echo is corrected for the Rician noise floor
        (√(M² − σ²), Gudbjartsson & Patz 1995) before fitting.  This reduces
        the low-SNR PDFF bias; correcting the fitted amplitudes afterwards
        (:func:`correct_noise_bias`) does not.

    Returns
    -------
    PDFFResult
        ``pdff_map``, ``water_map``, ``fat_map`` populated;
        ``r2star_map`` and ``field_map_hz`` are zero arrays.
    """
    data = _load(multi_echo_image)
    data = _rician_echoes(data, noise_sigma)
    _geom = image_geometry(multi_echo_image)
    te_s = np.asarray(te_ms, dtype=np.float64) / 1000.0
    if data.ndim == 3:
        data = data[..., np.newaxis]
    if data.shape[-1] < 3:
        raise ValueError("3-point Dixon requires at least 3 echoes.")

    x, y, z = data.shape[:3]
    mask_b = mask.astype(bool) if mask is not None else np.ones((x, y, z), bool)
    check_dixon_echo_order(data, te_s, mask_b)

    pdff_map  = np.zeros((x, y, z), np.float32)
    water_map = np.zeros((x, y, z), np.float32)
    fat_map   = np.zeros((x, y, z), np.float32)

    ip = data[..., 0].astype(np.float64)
    op = data[..., 1].astype(np.float64)

    valid = mask_b & (ip > 0) & np.isfinite(ip) & np.isfinite(op)
    pdff_v = np.where(valid, np.clip((ip - op) / (2.0 * np.maximum(ip, 1e-12)),
                                     _PDFF_MIN, _PDFF_MAX), 0.0)
    pdff_map[valid]  = pdff_v[valid].astype(np.float32)
    fat_map[valid]   = (pdff_v[valid] * ip[valid]).astype(np.float32)
    water_map[valid] = np.maximum(0.0, ip[valid] - fat_map[valid]).astype(np.float32)

    result = PDFFResult(
        pdff_map    = pdff_map,
        water_map   = water_map,
        fat_map     = fat_map,
        r2star_map  = np.zeros((x, y, z), np.float32),
        field_map_hz= np.zeros((x, y, z), np.float32),
        method      = "3point_dixon",
        noise_corrected = noise_sigma is not None,
        meta        = {"te_ms": list(te_ms),
                       **_noise_meta(noise_sigma)},
    )
    _save(pdff_map, outdir, "pdff_3pt.nii.gz", geometry=_geom)
    return result


# ── fit_pdff_multiecho ────────────────────────────────────────────────────────

def fit_pdff_multiecho(
    multi_echo_image: str | np.ndarray,
    te_ms:   list[float] | np.ndarray,
    mask:    np.ndarray | None = None,
    outdir:  str = "",
    noise_sigma: float | np.ndarray | None = None,
) -> PDFFResult:
    """
    R2*-corrected multi-echo Dixon PDFF (magnitude only, ≥ 3 echoes).

    Echoes must alternate in-phase / opposed-phase, starting in phase (as for
    :func:`fit_pdff_3point`); data that look like the opposite order, which
    would give PDFF = 0, raise a ``UserWarning``
    (:func:`mri_suite.core.fitting.check_dixon_echo_order`).

    Algorithm
    ---------
    1. Fit R2* (log-linear OLS) to the in-phase echoes (1st, 3rd, ...), where
       fat does not modulate the signal.  Its TE = 0 value is IP.
    2. Correct the measured opposed-phase echo for decay:
       OP = S(TE2) · exp(R2* · TE2).
    3. PDFF = (IP − OP) / (2 · IP).

    This removes the T2* bias of simple 3-point Dixon without requiring
    complex data.  Like any magnitude method it cannot tell fat from water, so
    PDFF is reported in [0, 0.5].

    Before 2.2, both IP and OP were read from a single exponential fitted to
    all echoes, so PDFF depended only on R2* and not on the fat signal.

    Parameters
    ----------
    multi_echo_image : array (x, y, z, n_echoes) or NIfTI path
        Real-valued magnitude data, ≥ 3 echoes.
    te_ms : array-like
        Echo times in milliseconds.
    mask : np.ndarray (x, y, z) bool, optional
    outdir : str

    noise_sigma : float or array (x, y, z), optional
        Per-echo noise σ (see :func:`estimate_noise_sigma`).  When given, each
        magnitude echo is corrected for the Rician noise floor
        (√(M² − σ²), Gudbjartsson & Patz 1995) before fitting.  This reduces
        the low-SNR PDFF bias; correcting the fitted amplitudes afterwards
        (:func:`correct_noise_bias`) does not.

    Returns
    -------
    PDFFResult
        ``pdff_map``, ``water_map``, ``fat_map``, ``r2star_map`` populated;
        ``field_map_hz`` is zero (magnitude-only).
    """
    data = _load(multi_echo_image).astype(np.float64)
    data = _rician_echoes(data, noise_sigma)
    _geom = image_geometry(multi_echo_image)
    te_s = np.asarray(te_ms, dtype=np.float64) / 1000.0
    if data.ndim == 3:
        data = data[..., np.newaxis]
    n_e = te_s.size
    if data.shape[-1] < 3 or n_e < 3:
        raise ValueError("fit_pdff_multiecho requires at least 3 echoes.")

    x, y, z = data.shape[:3]
    mask_b = mask.astype(bool) if mask is not None else np.ones((x, y, z), bool)

    pdff_map  = np.zeros((x, y, z), np.float32)
    water_map = np.zeros((x, y, z), np.float32)
    fat_map   = np.zeros((x, y, z), np.float32)
    r2s_map   = np.zeros((x, y, z), np.float32)

    check_dixon_echo_order(data, te_s, mask_b)
    fit = dixon_magnitude(data, te_s, mask_b)
    r2s = np.clip(fit.r2star, 0.0, 2000.0)
    ip = fit.in_phase
    op = fit.opposed_phase * np.exp(r2s * fit.te_opposed_s)
    keep = ip > 0
    idx, ip, op, r2s = fit.index[keep], ip[keep], op[keep], r2s[keep]
    pdff = np.clip((ip - op) / (2.0 * ip), _PDFF_MIN, _PDFF_MAX)
    pdff_map.flat[idx]  = pdff
    fat_map.flat[idx]   = pdff * ip
    # water uses the float32-stored fat value, as before
    water_map.flat[idx] = np.maximum(0.0, ip - fat_map.flat[idx])
    r2s_map.flat[idx]   = r2s

    result = PDFFResult(
        pdff_map    = pdff_map,
        water_map   = water_map,
        fat_map     = fat_map,
        r2star_map  = r2s_map,
        field_map_hz= np.zeros((x, y, z), np.float32),
        method      = "multiecho_r2star_corrected",
        noise_corrected = noise_sigma is not None,
        meta        = {"te_ms": list(te_ms), "n_echoes": n_e,
                       **_noise_meta(noise_sigma)},
    )
    _save(pdff_map, outdir, "pdff_me.nii.gz", geometry=_geom)
    _save(r2s_map,  outdir, "r2star_pdff.nii.gz", geometry=_geom)
    return result


# ── fit_pdff_magnitude_multipeak ─────────────────────────────────────────────

def _fit_magnitude_multipeak_voxel(
    te_s: np.ndarray, psi: np.ndarray, row: np.ndarray
) -> tuple[float, float, float]:
    """Fit |W + F·Ψ(TE)|·exp(−R2*·TE) to one voxel; ``row`` = signal + [W0, F0, R2*0]."""
    from scipy.optimize import least_squares

    sig, x0 = row[:-3], row[-3:]

    def resid(q):
        return np.abs(q[0] + q[1] * psi) * np.exp(-q[2] * te_s) - sig

    try:
        res = least_squares(resid, x0, bounds=([0.0, 0.0, 0.0], [np.inf, np.inf, 2000.0]))
    except ValueError:
        return 0.0, 0.0, 0.0
    W, F, r2s = res.x
    return float(W), float(F), float(r2s)


def fit_pdff_magnitude_multipeak(
    multi_echo_image: str | np.ndarray,
    te_ms:     list[float] | np.ndarray,
    b0_T:      float = 3.0,
    fat_peaks: list[tuple[float, float]] | None = None,
    mask:      np.ndarray | None = None,
    outdir:    str = "",
    n_jobs:    int | None = None,
    noise_sigma: float | np.ndarray | None = None,
) -> PDFFResult:
    """
    Multi-peak magnitude PDFF: voxel-wise NLLS fit of the magnitude signal.

    Fits

        |S(TE_k)| = |W + F·Ψ(TE_k)| · exp(−R2*·TE_k)

    where Ψ is the multi-peak fat phasor (Hamilton 2011 7-peak model by
    default).  Free parameters: W ≥ 0, F ≥ 0, 0 ≤ R2* ≤ 2000 s⁻¹.  This is the
    recommended method for **magnitude** data: the closed-form Dixon methods
    (:func:`fit_pdff_3point`, :func:`fit_pdff_multiecho`) assume a single fat
    peak and underestimate PDFF in real fat (by about 0.06 at 3 T on a
    simulated liver).

    The fit starts from :func:`fit_pdff_multiecho`'s closed-form estimate,
    which assumes echoes alternate in-phase / opposed-phase starting in phase;
    other echo trains still fit, from a rougher start.  Magnitude data cannot
    tell fat from water, so the fit stays on the PDFF ≤ 0.5 branch; PDFF above
    0.5 needs phase (:func:`fit_pdff_complex_multipeak`).

    Parameters
    ----------
    multi_echo_image : array (x, y, z, n_echoes) or NIfTI path
        Magnitude data, ≥ 3 echoes.
    te_ms : array-like
        Echo times in milliseconds.
    b0_T : float
        Main field strength in Tesla (scales the fat peak offsets).
    fat_peaks : list of (amplitude, hz_offset_at_3T), optional
        Fat spectrum; default :data:`FAT_PEAKS_7`.
    mask : np.ndarray (x, y, z) bool, optional
    outdir : str
        Directory for NIfTI output.  Pass ``""`` to skip saving.
    n_jobs : int or None
        Worker processes for the voxel-wise fit (``None``: ``MRI_SUITE_N_JOBS``
        or all cores; ``1``: serial).  Results do not depend on it.

    noise_sigma : float or array (x, y, z), optional
        Per-echo noise σ (see :func:`estimate_noise_sigma`).  When given, each
        magnitude echo is corrected for the Rician noise floor
        (√(M² − σ²), Gudbjartsson & Patz 1995) before fitting.  This reduces
        the low-SNR PDFF bias; correcting the fitted amplitudes afterwards
        (:func:`correct_noise_bias`) does not.

    Returns
    -------
    PDFFResult
        ``pdff_map``, ``water_map``, ``fat_map``, ``r2star_map`` populated;
        ``field_map_hz`` is zero (magnitude only).  Method tag
        ``"magnitude_multipeak_nlls"``.
    """
    from mri_suite.core.parallel import map_voxels

    peaks = fat_peaks if fat_peaks is not None else FAT_PEAKS_7
    data = np.abs(_load(multi_echo_image)).astype(np.float64)
    data = _rician_echoes(data, noise_sigma)
    _geom = image_geometry(multi_echo_image)
    te_s = np.asarray(te_ms, dtype=np.float64) / 1000.0
    if data.ndim == 3:
        data = data[..., np.newaxis]
    if data.shape[-1] < 3 or te_s.size < 3:
        raise ValueError("fit_pdff_magnitude_multipeak requires at least 3 echoes.")

    x, y, z = data.shape[:3]
    mask_b = mask.astype(bool) if mask is not None else np.ones((x, y, z), bool)
    pdff_map  = np.zeros((x, y, z), np.float32)
    water_map = np.zeros((x, y, z), np.float32)
    fat_map   = np.zeros((x, y, z), np.float32)
    r2s_map   = np.zeros((x, y, z), np.float32)

    # starting values: closed-form R2*-corrected Dixon (low-fat branch)
    init = dixon_magnitude(data, te_s, mask_b)
    r2s0 = np.clip(init.r2star, 0.0, 2000.0)
    ip = init.in_phase
    op = init.opposed_phase * np.exp(r2s0 * init.te_opposed_s)
    p0 = np.clip((ip - op) / (2.0 * np.maximum(ip, 1e-12)), 0.0, 0.5)
    rows = np.column_stack(
        [data.reshape(-1, te_s.size)[init.index], ip * (1 - p0), ip * p0, r2s0]
    )

    psi = _fat_phasor(te_s, peaks, b0_T)
    fits = np.asarray(
        map_voxels(_fit_magnitude_multipeak_voxel, rows, before=(te_s, psi),
                   n_jobs=n_jobs, label="PDFF-magnitude"),
        dtype=np.float64,
    ).reshape(-1, 3)
    W, F, r2s = fits.T
    total = W + F
    ok = total > 0
    idx = init.index[ok]
    pdff_map.flat[idx]  = np.clip(F[ok] / total[ok], _PDFF_MIN, _PDFF_MAX)
    water_map.flat[idx] = W[ok]
    fat_map.flat[idx]   = F[ok]
    r2s_map.flat[idx]   = r2s[ok]

    result = PDFFResult(
        pdff_map    = pdff_map,
        water_map   = water_map,
        fat_map     = fat_map,
        r2star_map  = r2s_map,
        field_map_hz= np.zeros((x, y, z), np.float32),
        method      = "magnitude_multipeak_nlls",
        noise_corrected = noise_sigma is not None,
        meta        = {"te_ms": list(te_ms), "b0_T": b0_T, "n_fat_peaks": len(peaks),
                       **_noise_meta(noise_sigma)},
    )
    _save(pdff_map, outdir, "pdff_magmp.nii.gz", geometry=_geom)
    _save(r2s_map,  outdir, "r2star_magmp.nii.gz", geometry=_geom)
    return result


# ── complex-data field-map initialisation (shared by the complex fits) ──────

_FIELD_STEP_HZ = 5.0
_R2_GRID = np.arange(0.0, 1001.0, 50.0)


def _complex_voxels(data: np.ndarray, mask_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flat indices and complex signals of fittable voxels."""
    flat = data.reshape(-1, data.shape[-1]).astype(np.complex128)
    ok = mask_b.ravel() & np.all(np.isfinite(flat), axis=1) & (np.abs(flat).sum(axis=1) > 0)
    idx = np.flatnonzero(ok)
    return idx, flat[idx]


def _field_cost(sig, te_s, psi, f_grid, r2_grid):
    """
    Residual of the best complex water/fat amplitudes (variable projection) for
    every voxel and field offset, minimised over R2*: ``(n_vox, n_f)`` cost and
    the index of the best R2* at each field.
    """
    dec = np.exp((-r2_grid[None, :, None] + 2j * np.pi * f_grid[:, None, None]) * te_s)
    basis = np.stack([dec, dec * psi], axis=-1)  # (n_f, n_r2, n_e, 2)
    q, _ = np.linalg.qr(basis)  # orthonormal columns
    n_f, n_r, n_e, _ = q.shape
    qm = q.conj().transpose(2, 0, 1, 3).reshape(n_e, n_f * n_r * 2)
    n = sig.shape[0]
    cost = np.empty((n, n_f))
    r2_idx = np.empty((n, n_f), dtype=int)
    chunk = max(1, int(4e6 // (n_f * n_r * 2)))
    for a in range(0, n, chunk):
        s = sig[a:a + chunk]
        # Apple Accelerate can raise spurious FP warnings in complex matmul;
        # the result is checked for finiteness below.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            proj = s @ qm
        p2 = (np.abs(proj) ** 2).reshape(len(s), n_f, n_r, 2).sum(axis=-1)
        res = np.sum(np.abs(s) ** 2, axis=1)[:, None, None] - p2
        r2_idx[a:a + chunk] = res.argmin(axis=-1)
        cost[a:a + chunk] = res.min(axis=-1)
    if not np.all(np.isfinite(cost)):
        raise FloatingPointError("non-finite field-map cost; check the input data")
    return cost, r2_idx


def _smooth_field_choice(cost, f_grid, idx, shape, window, n_iter=5):
    """
    Pick, per voxel, the local minimum of ``cost`` (over field) nearest a
    median-filtered field map, starting from each voxel's global minimum.

    Fat-water swaps sit about one fat frequency (~430 Hz at 3 T) from the true
    field, while real field maps vary smoothly, so the local median pulls swapped
    voxels back to the right minimum.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    left = np.concatenate([np.full((len(cost), 1), np.inf), cost[:, :-1]], axis=1)
    right = np.concatenate([cost[:, 1:], np.full((len(cost), 1), np.inf)], axis=1)
    minima = (cost <= left) & (cost < right)
    choice = cost.argmin(axis=1)
    w = tuple(min(int(k), n) for k, n in zip(window, shape))
    pad = [(k // 2, k - 1 - k // 2) for k in w]
    coords = np.unravel_index(idx, shape)
    for _ in range(n_iter):
        fmap = np.full(shape, np.nan)
        fmap.flat[idx] = f_grid[choice]
        win = sliding_window_view(np.pad(fmap, pad, constant_values=np.nan), w)
        local = np.nanmedian(win[coords].reshape(len(idx), -1), axis=1)
        dist = np.where(minima, np.abs(f_grid[None, :] - local[:, None]), np.inf)
        new = dist.argmin(axis=1)
        if np.array_equal(new, choice):
            break
        choice = new
    return choice


def _initial_field_map(sig, idx, shape, te_s, psi, window):
    """Starting field (Hz) and R2* (1/s) per voxel: grid search + smoothness."""
    d_te = float(np.min(np.diff(np.sort(te_s))))
    f_grid = np.arange(-0.5 / d_te, 0.5 / d_te, _FIELD_STEP_HZ)
    cost, r2_idx = _field_cost(sig, te_s, psi, f_grid, _R2_GRID)
    choice = _smooth_field_choice(cost, f_grid, idx, shape, window)
    return f_grid[choice], _R2_GRID[r2_idx[np.arange(len(idx)), choice]]


def _complex_amplitudes(sig, te_s, psi, f0, r2):
    """Least-squares complex water and fat amplitudes at the given field and R2*."""
    dec = np.exp((-r2[:, None] + 2j * np.pi * f0[:, None]) * te_s[None, :])
    basis = np.stack([dec, dec * psi[None, :]], axis=-1)  # (N, n_e, 2)
    bh = basis.conj().transpose(0, 2, 1)
    return np.linalg.solve(bh @ basis, bh @ sig[..., None])[..., 0]  # (N, 2)


def _fit_complex_voxel(te_s, psi, f_window, max_nfev, row):
    """
    Phase-constrained NLLS for one voxel:
    S = e^{iφ}(W + F·Ψ)·exp((−R2* + i2πf)·TE), W, F ≥ 0.
    ``row`` = complex signal followed by the start [W, F, φ, R2*, f] (real parts).
    """
    from scipy.optimize import least_squares

    sig = row[:-5]
    w0, f0w, ph0, r20, fb0 = row[-5:].real

    def resid(q):
        w, f, ph, r2, fb = q
        d = np.exp(1j * ph) * (w + f * psi) * np.exp((-r2 + 2j * np.pi * fb) * te_s) - sig
        return np.concatenate([d.real, d.imag])

    lo = np.array([0.0, 0.0, -np.inf, 0.0, fb0 - f_window])
    hi = np.array([np.inf, np.inf, np.inf, 2000.0, fb0 + f_window])
    x0 = np.clip([w0, f0w, ph0, r20, fb0], lo + 1e-9, hi - 1e-9)
    try:
        r = least_squares(resid, x0, bounds=(lo, hi), max_nfev=int(max_nfev))
    except ValueError:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    return tuple(float(v) for v in r.x)


# ── fit_pdff_complex_multipeak ────────────────────────────────────────────────

def fit_pdff_complex_multipeak(
    multi_echo_image: str | np.ndarray,
    te_ms:     list[float] | np.ndarray,
    b0_T:      float = 3.0,
    fat_peaks: list[tuple[float, float]] | None = None,
    mask:      np.ndarray | None = None,
    max_iter:  int   = 300,
    outdir:    str   = "",
    smooth_window: tuple[int, int, int] = (5, 5, 3),
    n_jobs:    int | None = None,
) -> PDFFResult:
    """
    Highest-accuracy PDFF: complex NLLS fit with a multi-peak fat model.

    Model, per voxel:

        S(TE_k) = e^{iφ} · (W + F·Ψ(TE_k)) · exp((−R2* + i·2π·f_B0)·TE_k)

    where Ψ is the multi-peak fat phasor (Hamilton 2011 7-peak model, or
    *fat_peaks*).  Free parameters: W ≥ 0, F ≥ 0, the receive phase φ,
    0 ≤ R2* ≤ 2000 s⁻¹ and the field offset f_B0.  Because the phase is
    resolved, PDFF over the full 0–1 range is recoverable.

    Steps
    -----
    1. **Field-map search.**  For every voxel, the best complex water/fat
       amplitudes are solved exactly on a grid of field offsets (5 Hz steps
       over one echo-spacing period) × R2* (0–1000 s⁻¹), giving a cost curve
       over field.
    2. **Spatial smoothness.**  Each voxel takes the local minimum nearest a
       median-filtered field map (window *smooth_window*), iterated.  A
       fat-water swap shifts the field by about one fat frequency, so this
       removes swaps that a voxel-by-voxel fit cannot tell apart.
    3. **Refinement.**  Phase-constrained NLLS from that start, with the field
       kept within ±50 Hz of it (parallel; *n_jobs*).

    Before 2.2 every voxel started at f_B0 = 0 and the model had no receive
    phase, so real complex data was usually fitted on the wrong solution.

    This method requires complex-valued input (magnitude + phase, or
    real + imaginary channels combined into a complex array).  Real-valued
    (magnitude) input is passed to :func:`fit_pdff_magnitude_multipeak` with
    the same field and fat model.

    Parameters
    ----------
    multi_echo_image : complex array (x, y, z, n_echoes) or NIfTI path
        Complex GRE data.
    te_ms : array-like
        Echo times in milliseconds.
    b0_T : float
        Main field strength in Tesla (scales fat chemical-shift offsets).
    fat_peaks : list of (amplitude, hz_offset_at_3T), optional
        Override the default Hamilton 2011 7-peak model.
        Each entry is (relative_amplitude, frequency_offset_Hz_at_3T).
    mask : np.ndarray (x, y, z) bool, optional
    max_iter : int
        Maximum function evaluations per voxel in the refinement.
    outdir : str
    smooth_window : (int, int, int)
        Voxels in the median filter used to keep the field map smooth.
        Larger windows tolerate larger swapped regions.
    n_jobs : int or None
        Worker processes for the refinement (``None``: ``MRI_SUITE_N_JOBS``
        or all cores; ``1``: serial).  Results do not depend on it.

    Returns
    -------
    PDFFResult
        All five maps populated: ``pdff_map``, ``water_map``, ``fat_map``,
        ``r2star_map``, ``field_map_hz``.
    """
    from mri_suite.core.parallel import map_voxels

    peaks = fat_peaks if fat_peaks is not None else FAT_PEAKS_7

    data = _load(multi_echo_image)
    _geom = image_geometry(multi_echo_image)
    if not np.iscomplexobj(data):
        logger.warning(
            "fit_pdff_complex_multipeak received real-valued data; "
            "treating as magnitude and using fit_pdff_magnitude_multipeak."
        )
        # pass the original input (not the loaded array) so geometry is kept
        return fit_pdff_magnitude_multipeak(
            multi_echo_image, te_ms, b0_T=b0_T, fat_peaks=fat_peaks, mask=mask, outdir=outdir
        )

    te_s = np.asarray(te_ms, dtype=np.float64) / 1000.0
    if data.ndim == 3:
        data = data[..., np.newaxis]
    x, y, z = data.shape[:3]
    mask_b = mask.astype(bool) if mask is not None else np.ones((x, y, z), bool)
    maps = {k: np.zeros((x, y, z), np.float32) for k in ("pdff", "W", "F", "r2", "f")}

    psi = _fat_phasor(te_s, peaks, b0_T)
    idx, sig = _complex_voxels(data, mask_b)
    if idx.size:
        f0, r20 = _initial_field_map(sig, idx, (x, y, z), te_s, psi, smooth_window)
        amp = _complex_amplitudes(sig, te_s, psi, f0, r20)
        w0, fat0 = np.abs(amp[:, 0]), np.abs(amp[:, 1])
        ph0 = np.angle(np.where(w0 >= fat0, amp[:, 0], amp[:, 1]))
        rows = np.column_stack([sig, w0, fat0, ph0, r20, f0]).astype(np.complex128)
        fits = np.asarray(
            map_voxels(_fit_complex_voxel, rows, before=(te_s, psi, 50.0, max_iter),
                       n_jobs=n_jobs, label="PDFF-complex"),
            dtype=np.float64,
        ).reshape(-1, 5)
        w, fat, _, r2, fb = fits.T
        total = w + fat
        maps["pdff"].flat[idx] = np.where(total > 0, fat / np.maximum(total, 1e-12), 0.0)
        maps["W"].flat[idx], maps["F"].flat[idx] = w, fat
        maps["r2"].flat[idx], maps["f"].flat[idx] = r2, fb

    result = PDFFResult(
        pdff_map    = np.clip(maps["pdff"], _PDFF_MIN, _PDFF_MAX),
        water_map   = maps["W"],
        fat_map     = maps["F"],
        r2star_map  = maps["r2"],
        field_map_hz= maps["f"],
        method      = "complex_multipeak_nlls",
        meta        = {"te_ms": list(te_ms), "b0_T": b0_T, "n_fat_peaks": len(peaks),
                       "smooth_window": list(smooth_window), "max_iter": max_iter},
    )
    for name, arr in [("pdff_cmpx.nii.gz", result.pdff_map),
                      ("r2star_cmpx.nii.gz", result.r2star_map),
                      ("field_map_cmpx.nii.gz", result.field_map_hz)]:
        _save(arr, outdir, name, geometry=_geom)
    return result


# ── fit_pdff_ideal ────────────────────────────────────────────────────────────

def fit_pdff_ideal(
    multi_echo_image: str | np.ndarray,
    te_ms:       list[float] | np.ndarray,
    b0_T:        float = 3.0,
    fat_peaks:   list[tuple[float, float]] | None = None,
    n_iterations:int   = 10,
    mask:        np.ndarray | None = None,
    outdir:      str   = "",
    smooth_window: tuple[int, int, int] = (5, 5, 3),
) -> PDFFResult:
    """
    IDEAL-T2* water-fat separation (Yu et al. 2007; Reeder et al. 2004).

    Model, per voxel, with complex water and fat amplitudes ρw, ρf and a
    complex field ψ = f_B0 + i·R2*/(2π):

        S(TE_k) = (ρw + ρf·Ψ(TE_k)) · exp(i·2π·ψ·TE_k)

    1. Start from the smooth field map and R2* of the shared grid search (the
       same as :func:`fit_pdff_complex_multipeak`, steps 1–2).
    2. Gauss–Newton iterations, all voxels at once: demodulate by the current
       ψ, solve ρw, ρf by least squares, then solve the linearised system for
       the update Δψ (and Δρ) and apply it, until Δψ < 0.01 Hz or
       *n_iterations*.
    3. PDFF = |ρf| / (|ρw| + |ρf|).

    Before 2.2 this started every voxel at 0 Hz, left R2* out of the model and
    updated the field from an average phase, so most voxels converged to the
    fat-water swapped solution.

    Parameters
    ----------
    multi_echo_image : complex array (x, y, z, n_echoes) or NIfTI path
        Real-valued input is passed to :func:`fit_pdff_magnitude_multipeak`.
    te_ms : array-like (ms)
    b0_T : float
    fat_peaks : list of (amp, Hz at 3 T), optional
    n_iterations : int
        Maximum Gauss–Newton iterations (default 10).
    mask : np.ndarray (x, y, z) bool, optional
    outdir : str
    smooth_window : (int, int, int)
        Median-filter window for the starting field map.

    Returns
    -------
    PDFFResult
        All five maps populated.  Method tag: ``"ideal_t2star"``.
    """
    peaks = fat_peaks if fat_peaks is not None else FAT_PEAKS_7

    data = _load(multi_echo_image)
    _geom = image_geometry(multi_echo_image)
    if not np.iscomplexobj(data):
        logger.warning("fit_pdff_ideal received real data; using "
                       "fit_pdff_magnitude_multipeak.")
        # pass the original input (not the loaded array) so geometry is kept
        return fit_pdff_magnitude_multipeak(
            multi_echo_image, te_ms, b0_T=b0_T, fat_peaks=fat_peaks, mask=mask, outdir=outdir
        )

    te_s = np.asarray(te_ms, dtype=np.float64) / 1000.0
    if data.ndim == 3:
        data = data[..., np.newaxis]
    x, y, z = data.shape[:3]
    mask_b = mask.astype(bool) if mask is not None else np.ones((x, y, z), bool)
    maps = {k: np.zeros((x, y, z), np.float32) for k in ("pdff", "W", "F", "r2", "f")}

    psi_fat = _fat_phasor(te_s, peaks, b0_T)
    idx, sig = _complex_voxels(data, mask_b)
    if idx.size:
        f0, r20 = _initial_field_map(sig, idx, (x, y, z), te_s, psi_fat, smooth_window)
        field = f0 + 1j * r20 / (2 * np.pi)  # complex field ψ per voxel
        a_mat = np.column_stack([np.ones_like(psi_fat), psi_fat])  # (n_e, 2)
        a_pinv = np.linalg.pinv(a_mat)
        t = te_s[None, :]
        # Apple Accelerate can raise spurious FP warnings in complex matmul;
        # voxels whose result is not finite are dropped below.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            for _ in range(int(n_iterations)):
                demod = sig * np.exp(-2j * np.pi * field[:, None] * t)  # (N, n_e)
                rho = demod @ a_pinv.T  # (N, 2)
                resid = demod - rho @ a_mat.T
                g = 2j * np.pi * t * (rho @ a_mat.T)  # d(model)/dψ, demodulated
                jac = np.concatenate(
                    [g[..., None], np.broadcast_to(a_mat, g.shape + (2,))], axis=-1
                )
                jh = jac.conj().transpose(0, 2, 1)
                step = np.linalg.solve(jh @ jac, jh @ resid[..., None])[..., 0]  # (N, 3)
                field = field + step[:, 0]
                if np.max(np.abs(step[:, 0])) < 0.01:
                    break
            demod = sig * np.exp(-2j * np.pi * field[:, None] * t)
            rho = demod @ a_pinv.T
        good = np.isfinite(field) & np.all(np.isfinite(rho), axis=1)
        idx, field, rho = idx[good], field[good], rho[good]
        w, fat = np.abs(rho[:, 0]), np.abs(rho[:, 1])
        total = w + fat
        maps["pdff"].flat[idx] = np.where(total > 0, fat / np.maximum(total, 1e-12), 0.0)
        maps["W"].flat[idx], maps["F"].flat[idx] = w, fat
        maps["r2"].flat[idx] = np.clip(2 * np.pi * field.imag, 0.0, 2000.0)
        maps["f"].flat[idx] = field.real

    result = PDFFResult(
        pdff_map    = np.clip(maps["pdff"], _PDFF_MIN, _PDFF_MAX),
        water_map   = maps["W"],
        fat_map     = maps["F"],
        r2star_map  = maps["r2"],
        field_map_hz= maps["f"],
        method      = "ideal_t2star",
        meta        = {"te_ms": list(te_ms), "b0_T": b0_T,
                       "n_iterations": n_iterations, "smooth_window": list(smooth_window)},
    )
    _save(result.pdff_map, outdir, "pdff_ideal.nii.gz", geometry=_geom)
    _save(result.field_map_hz, outdir, "field_map_ideal.nii.gz", geometry=_geom)
    return result


# ── correct_t1_bias ───────────────────────────────────────────────────────────

def correct_t1_bias(
    result:         PDFFResult,
    flip_angle_deg: float,
    tr_ms:          float,
    t1_fat_ms:      float = _T1_FAT_MS,
    t1_water_ms:    float = _T1_WATER_MS,
) -> PDFFResult:
    """
    Apply flip-angle T1-bias correction to a PDFFResult.

    In spoiled GRE the steady-state signal depends on T1 via the Ernst
    equation.  Fat has shorter T1 than water-containing tissue, so it
    appears brighter per proton at typical liver flip angles (3–5°),
    inflating the apparent PDFF.  Correction factor:

        PDFF_corr = PDFF_obs · (C_water / C_fat)

    where C_x = Ernst(T1_x, TR, α).

    Parameters
    ----------
    result : PDFFResult
        Uncorrected result from any fit function.
    flip_angle_deg : float
        Nominal flip angle in degrees (e.g. 3.0).
    tr_ms : float
        Repetition time in milliseconds (e.g. 6.0).
    t1_fat_ms : float
        Fat T1 in ms at the acquisition field strength (default 371 ms / 3 T).
    t1_water_ms : float
        Liver-water T1 in ms (default 809 ms / 3 T).

    Returns
    -------
    PDFFResult
        New PDFFResult with corrected ``pdff_map``.  The ``t1_corrected``
        flag is set to True and the correction factor is stored in ``meta``.
    """
    C_fat   = _ernst_signal(t1_fat_ms,   tr_ms, flip_angle_deg)
    C_water = _ernst_signal(t1_water_ms, tr_ms, flip_angle_deg)
    correction = C_water / C_fat if C_fat > 0 else 1.0

    pdff_corr = np.clip(result.pdff_map * correction, _PDFF_MIN, _PDFF_MAX)

    import copy
    out = copy.copy(result)
    out.pdff_map      = pdff_corr.astype(np.float32)
    out.t1_corrected  = True
    out.meta          = {**result.meta,
                         "t1_correction_factor": correction,
                         "flip_angle_deg": flip_angle_deg,
                         "tr_ms": tr_ms}
    return out


# ── correct_noise_bias ────────────────────────────────────────────────────────

def estimate_noise_sigma(
    magnitude_image: str | np.ndarray,
    background_mask: np.ndarray | None = None,
    percentile: float = 15.0,
) -> float:
    """
    Estimate the per-echo noise standard deviation σ from a magnitude image.

    Background (air) magnitude is Rayleigh distributed, so σ is estimated by
    maximum likelihood, σ = √(mean(M²) / 2), over the background voxels
    (:func:`mri_suite.preprocessing.denoising.estimate_noise_sigma`).  Before
    3.2 this returned the raw background SD, ≈ 0.655σ.

    Parameters
    ----------
    magnitude_image : array (x, y, z) or (x, y, z, echoes) or NIfTI path
        Magnitude MRI image; the first echo is used.
    background_mask : np.ndarray bool, optional
        Background voxels.  Default: found automatically (air below the
        Otsu threshold, refined to the Rayleigh range).
    percentile : float
        Only used when no background is found (e.g. an image cropped to the
        body): the lowest ``percentile`` % of voxels then stand in for the
        background, with a warning.  That fallback is rough.

    Returns
    -------
    float  Estimated σ (per-echo Gaussian noise SD).
    """
    from mri_suite.preprocessing.denoising import (
        estimate_noise_sigma as _estimate,
    )

    data = _load(magnitude_image).astype(np.float64)
    if data.ndim == 4:
        data = data[..., 0]   # use first echo
    try:
        return _estimate(data, mask=background_mask)
    except ValueError:
        if background_mask is not None:
            raise
    import warnings
    warnings.warn(
        "No background (air) found; using the lowest "
        f"{percentile:g} % of voxels as background.  Pass background_mask= "
        "for a reliable estimate.",
        UserWarning,
        stacklevel=2,
    )
    threshold = np.percentile(data, percentile)
    vals = data[(data <= threshold) & (data > 0)]
    return float(np.sqrt(np.mean(vals**2) / 2.0)) if vals.size > 1 else 0.0


def correct_noise_bias(
    result: PDFFResult,
    sigma:  float,
) -> PDFFResult:
    """
    Deprecated: subtract σ² from the fitted water and fat amplitudes.

    .. deprecated:: 3.2
        Removed in 4.0.  Pass ``noise_sigma=`` to the magnitude fit
        (:func:`fit_pdff_3point`, :func:`fit_pdff_multiecho`,
        :func:`fit_pdff_magnitude_multipeak`) instead, which corrects the
        echoes before fitting.  In simulation (SNR 8-20, PDFF 2-50 %),
        correcting the fitted amplitudes made PDFF bias *larger* (e.g. −0.5 →
        −5.1 points at PDFF 10 %, SNR 8), while correcting the echoes reduced
        it (−5.9 → −0.9 points at PDFF 50 %, SNR 8).  The fitted amplitudes
        are not Rician: the noise floor acts on each echo before the fit.
        Complex fits (common phase) have no noise floor to correct.

    Corrects each amplitude map A by:

        A_corr = sqrt(max(0, A² − σ²))

    then recomputes PDFF = A_fat_corr / (A_water_corr + A_fat_corr).

    Parameters
    ----------
    result : PDFFResult
    sigma : float
        Background noise standard deviation (in same units as the signal
        amplitudes).  Obtain from :func:`estimate_noise_sigma`.

    Returns
    -------
    PDFFResult
        New PDFFResult with corrected maps and ``noise_corrected = True``.
    """
    import warnings

    warnings.warn(
        "correct_noise_bias is deprecated (removed in 4.0): correcting fitted "
        "amplitudes increases PDFF bias.  Pass noise_sigma= to the magnitude "
        "PDFF fit instead, which corrects the echoes before fitting.",
        DeprecationWarning,
        stacklevel=2,
    )
    sigma2 = sigma ** 2
    wat_corr = np.sqrt(np.maximum(0.0, result.water_map.astype(np.float64) ** 2 - sigma2))
    fat_corr = np.sqrt(np.maximum(0.0, result.fat_map.astype(np.float64) ** 2 - sigma2))

    denom = wat_corr + fat_corr
    safe_denom = np.where(denom > 0, denom, 1.0)          # avoid divide-by-zero
    pdff_corr = np.where(denom > 0, fat_corr / safe_denom, 0.0)
    pdff_corr = np.clip(pdff_corr, _PDFF_MIN, _PDFF_MAX).astype(np.float32)

    import copy
    out = copy.copy(result)
    out.pdff_map       = pdff_corr
    out.water_map      = wat_corr.astype(np.float32)
    out.fat_map        = fat_corr.astype(np.float32)
    out.noise_corrected= True
    out.meta           = {**result.meta, "noise_sigma": sigma}
    return out


# ── compute_crlb_maps ─────────────────────────────────────────────────────────

def compute_crlb_maps(
    r2star_map:   np.ndarray,
    te_ms:        list[float] | np.ndarray,
    snr_map:      np.ndarray | None = None,
    snr_reference:float = 20.0,
    mask:         np.ndarray | None = None,
) -> dict:
    """
    Cramér-Rao lower bound (CRLB) standard deviation map for R2*.

    For the log-linear OLS model, the CRLB on R2* is:

        σ_R2* ≥ σ_log / sqrt(Σ (TE_k − mean(TE))²)

    where σ_log is the noise standard deviation in log-signal space,
    approximated from the local SNR.

    The PDFF CRLB is propagated from σ_R2* via first-order Taylor expansion
    assuming a simplified single-compartment model.

    Parameters
    ----------
    r2star_map : np.ndarray (x, y, z)  R2* in s⁻¹.
    te_ms : array-like  Echo times in ms.
    snr_map : np.ndarray (x, y, z), optional
        Local SNR.  If None, *snr_reference* is used uniformly.
    snr_reference : float
        Fallback SNR when *snr_map* is None.
    mask : np.ndarray bool, optional

    Returns
    -------
    dict with keys
        ``r2star_crlb``  — CRLB σ on R2* (s⁻¹).
        ``pdff_crlb``    — Approximate CRLB σ on PDFF (fraction).
    """
    te_s  = np.asarray(te_ms, dtype=np.float64) / 1000.0
    te_var = float(np.var(te_s))
    if te_var == 0:
        raise ValueError("All TE values are identical — CRLB is undefined.")

    snr = (snr_map.astype(np.float64)
           if snr_map is not None
           else np.full_like(r2star_map, snr_reference, dtype=np.float64))

    # σ_log ≈ 1/SNR  (Gaussian approximation of log-domain noise)
    sigma_log = np.where(snr > 0, 1.0 / snr, np.inf)
    r2star_crlb = sigma_log / np.sqrt(len(te_s) * te_var)

    # Propagate to PDFF: ∂PDFF/∂R2* ≈ −PDFF·mean(TE) (first-order)
    # (simplified; true sensitivity depends on water/fat amplitudes)
    mean_te  = float(np.mean(te_s))
    r2s      = np.asarray(r2star_map, dtype=np.float64)
    pdff_approx = np.exp(-r2s * mean_te)          # rough fat fraction proxy
    pdff_approx = np.clip(pdff_approx, 0.0, 1.0)
    pdff_crlb = r2star_crlb * mean_te * pdff_approx * (1 - pdff_approx)

    if mask is not None:
        bg = ~mask.astype(bool)
        r2star_crlb[bg] = 0.0
        pdff_crlb[bg]   = 0.0

    return {
        "r2star_crlb": r2star_crlb.astype(np.float32),
        "pdff_crlb":   pdff_crlb.astype(np.float32),
    }


# ── bootstrap_pdff_ci ─────────────────────────────────────────────────────────

def bootstrap_pdff_ci(
    multi_echo_image: str | np.ndarray,
    te_ms:   list[float] | np.ndarray,
    mask:    np.ndarray | None = None,
    n_boot:  int   = 100,
    ci_pct:  float = 95.0,
    method:  str   = "multiecho",
    seed:    int   = 0,
    outdir:  str   = "",
) -> dict:
    """
    Bootstrap confidence interval maps for PDFF.

    Generates *n_boot* resampled datasets by adding synthetic Gaussian
    noise to the signal (noise level estimated from the data), refits
    PDFF for each, and reports the CI lower/upper bounds voxel-wise.

    Parameters
    ----------
    multi_echo_image : array (x, y, z, n_echoes) or NIfTI path
    te_ms : array-like
    mask : np.ndarray, optional
    n_boot : int
        Number of bootstrap iterations (default 100).  Increase to 500+
        for publication-quality CIs.
    ci_pct : float
        Confidence level in percent (default 95.0 → 2.5–97.5 %ile).
    method : {"multiecho", "3point"}
        PDFF fit method used for each bootstrap replicate.
    seed : int
        RNG seed for reproducibility.
    outdir : str

    Returns
    -------
    dict with keys
        ``pdff_ci_lower``  — Lower CI bound [0, 1].
        ``pdff_ci_upper``  — Upper CI bound [0, 1].
        ``pdff_ci_width``  — CI width (upper − lower).
        ``ci_pct``         — Confidence level used.
    """
    rng  = np.random.default_rng(seed)
    data = _load(multi_echo_image).astype(np.float32)
    _geom = image_geometry(multi_echo_image)
    if data.ndim == 3:
        data = data[..., np.newaxis]

    x, y, z, n_e = data.shape
    mask_b = mask.astype(bool) if mask is not None else np.ones((x, y, z), bool)

    # Estimate noise from background
    sigma = estimate_noise_sigma(data)
    if sigma < 1e-9:
        sigma = float(np.percentile(np.abs(data[mask_b]), 2)) * 0.05

    alpha_lo = (100.0 - ci_pct) / 2.0
    alpha_hi = 100.0 - alpha_lo

    # Stack bootstrap PDFF maps: (n_boot, x, y, z)
    boot_pdff = np.zeros((n_boot, x, y, z), np.float32)

    fit_fn = fit_pdff_3point if method == "3point" else fit_pdff_multiecho

    for b in range(n_boot):
        noise = rng.normal(0.0, sigma, data.shape).astype(np.float32)
        boot_data = np.maximum(0.0, data + noise)
        res = fit_fn(boot_data, te_ms, mask=mask_b)
        boot_pdff[b] = res.pdff_map

    lo = np.percentile(boot_pdff, alpha_lo, axis=0).astype(np.float32)
    hi = np.percentile(boot_pdff, alpha_hi, axis=0).astype(np.float32)
    width = (hi - lo).astype(np.float32)

    _save(lo,    outdir, "pdff_ci_lower.nii.gz", geometry=_geom)
    _save(hi,    outdir, "pdff_ci_upper.nii.gz", geometry=_geom)
    _save(width, outdir, "pdff_ci_width.nii.gz", geometry=_geom)

    return {
        "pdff_ci_lower": lo,
        "pdff_ci_upper": hi,
        "pdff_ci_width": width,
        "ci_pct":        ci_pct,
    }


# ── grade_pdff ────────────────────────────────────────────────────────────────

def grade_pdff(
    mean_pdff_pct: float,
) -> dict:
    """
    Assign a clinical steatosis grade from a scalar mean PDFF (%).

    Uses NASH-CRN / Kleiner 2005 thresholds:

    ======  ========  ================
    Grade   PDFF %    Label
    ======  ========  ================
    0       < 5       None
    1       5–33      Mild (S1)
    2       33–66     Moderate (S2)
    3       ≥ 66      Severe (S3)
    ======  ========  ================

    Parameters
    ----------
    mean_pdff_pct : float
        Mean PDFF inside a liver ROI, expressed as **percent** (0–100).

    Returns
    -------
    dict with keys
        ``grade``      — int 0–3
        ``grade_str``  — human-readable label
        ``mean_pdff_pct`` — echo of the input
    """
    for g, (lo, hi) in STEATOSIS_GRADES.items():
        if lo <= mean_pdff_pct < hi:
            return {"grade": g, "grade_str": _GRADE_NAMES[g],
                    "mean_pdff_pct": mean_pdff_pct}
    return {"grade": 3, "grade_str": _GRADE_NAMES[3],
            "mean_pdff_pct": mean_pdff_pct}


# ── roi_pdff_summary ──────────────────────────────────────────────────────────

def roi_pdff_summary(
    pdff_map:   np.ndarray,
    mask:       np.ndarray,
    ci_lower:   np.ndarray | None = None,
    ci_upper:   np.ndarray | None = None,
) -> dict:
    """
    Compute ROI-level PDFF statistics and assign a steatosis grade.

    Parameters
    ----------
    pdff_map : np.ndarray (x, y, z)
        PDFF values in [0, 1].
    mask : np.ndarray (x, y, z) bool
        Liver ROI mask.
    ci_lower, ci_upper : np.ndarray, optional
        CI maps from :func:`bootstrap_pdff_ci`; used to report mean CI
        width inside the ROI.

    Returns
    -------
    dict with keys
        ``mean_pdff_pct``   — mean inside ROI (%)
        ``median_pdff_pct`` — median (%)
        ``std_pdff_pct``    — std (%)
        ``p05_pdff_pct``    — 5th percentile (%)
        ``p95_pdff_pct``    — 95th percentile (%)
        ``n_voxels``        — number of voxels in ROI
        ``grade``           — steatosis grade 0–3
        ``grade_str``       — label
        ``mean_ci_width_pct``— mean CI width (%) when CI maps are supplied
    """
    bmask = mask.astype(bool)
    vals  = pdff_map.astype(np.float64)[bmask]
    finite_vals = vals[np.isfinite(vals)] * 100.0   # → percent

    if finite_vals.size == 0:
        return {"mean_pdff_pct": np.nan, "median_pdff_pct": np.nan,
                "std_pdff_pct": np.nan, "p05_pdff_pct": np.nan,
                "p95_pdff_pct": np.nan, "n_voxels": 0,
                "grade": 0, "grade_str": "None", "mean_ci_width_pct": np.nan}

    mean_pct = float(np.mean(finite_vals))
    out = {
        "mean_pdff_pct":   mean_pct,
        "median_pdff_pct": float(np.median(finite_vals)),
        "std_pdff_pct":    float(np.std(finite_vals)),
        "p05_pdff_pct":    float(np.percentile(finite_vals, 5)),
        "p95_pdff_pct":    float(np.percentile(finite_vals, 95)),
        "n_voxels":        int(finite_vals.size),
    }
    grading = grade_pdff(mean_pct)
    out["grade"]     = grading["grade"]
    out["grade_str"] = grading["grade_str"]

    if ci_lower is not None and ci_upper is not None:
        ci_w = (ci_upper.astype(np.float64) - ci_lower.astype(np.float64))[bmask]
        out["mean_ci_width_pct"] = float(np.mean(ci_w[np.isfinite(ci_w)]) * 100.0)
    else:
        out["mean_ci_width_pct"] = np.nan

    return out
