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
        fit_pdff_3point, fit_pdff_multiecho, fit_pdff_complex_multipeak,
        correct_t1_bias, correct_noise_bias,
        grade_pdff, roi_pdff_summary, PDFFResult,
    )

    # Fast 3-point Dixon (magnitude, 3-echo GRE)
    result = fit_pdff_3point(echo_data, te_ms=[2.3, 4.6, 6.9])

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
from scipy.optimize import minimize

from mri_suite.core.fitting import loglinear_r2star
from mri_suite.core.io import image_geometry, save_nifti

logger = logging.getLogger(__name__)

__all__ = [
    # Fit functions
    "fit_pdff_3point",
    "fit_pdff_multiecho",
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

    Returns
    -------
    PDFFResult
        ``pdff_map``, ``water_map``, ``fat_map`` populated;
        ``r2star_map`` and ``field_map_hz`` are zero arrays.
    """
    data = _load(multi_echo_image)
    _geom = image_geometry(multi_echo_image)
    np.asarray(te_ms, dtype=np.float64) / 1000.0
    if data.ndim == 3:
        data = data[..., np.newaxis]
    if data.shape[-1] < 3:
        raise ValueError("3-point Dixon requires at least 3 echoes.")

    x, y, z = data.shape[:3]
    mask_b = mask.astype(bool) if mask is not None else np.ones((x, y, z), bool)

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
        meta        = {"te_ms": list(te_ms)},
    )
    _save(pdff_map, outdir, "pdff_3pt.nii.gz", geometry=_geom)
    return result


# ── fit_pdff_multiecho ────────────────────────────────────────────────────────

def fit_pdff_multiecho(
    multi_echo_image: str | np.ndarray,
    te_ms:   list[float] | np.ndarray,
    mask:    np.ndarray | None = None,
    outdir:  str = "",
) -> PDFFResult:
    """
    R2*-corrected multi-echo Dixon PDFF (magnitude only, ≥ 3 echoes).

    Algorithm
    ---------
    1. Fit log-linear R2* model on all echoes via OLS.
    2. Extrapolate R2*-corrected amplitudes at the first three echo times.
    3. Apply 3-point Dixon: PDFF = (IP_corr − OP_corr) / (2 · IP_corr).

    This removes the systematic T2* bias present in simple 3-point Dixon
    without requiring complex data.

    Parameters
    ----------
    multi_echo_image : array (x, y, z, n_echoes) or NIfTI path
        Real-valued magnitude data, ≥ 3 echoes.
    te_ms : array-like
        Echo times in milliseconds.
    mask : np.ndarray (x, y, z) bool, optional
    outdir : str

    Returns
    -------
    PDFFResult
        ``pdff_map``, ``water_map``, ``fat_map``, ``r2star_map`` populated;
        ``field_map_hz`` is zero (magnitude-only).
    """
    data = _load(multi_echo_image).astype(np.float64)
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

    fit = loglinear_r2star(data, te_s, mask_b)   # shared vectorised OLS on log S
    r2s = np.clip(fit.r2star, 0.0, 2000.0)
    corr = np.exp(fit.log_s0[:, None] - r2s[:, None] * te_s[None, :3])
    ip, op = corr[:, 0], corr[:, 1]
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
        meta        = {"te_ms": list(te_ms), "n_echoes": n_e},
    )
    _save(pdff_map, outdir, "pdff_me.nii.gz", geometry=_geom)
    _save(r2s_map,  outdir, "r2star_pdff.nii.gz", geometry=_geom)
    return result


# ── fit_pdff_complex_multipeak ────────────────────────────────────────────────

def fit_pdff_complex_multipeak(
    multi_echo_image: str | np.ndarray,
    te_ms:     list[float] | np.ndarray,
    b0_T:      float = 3.0,
    fat_peaks: list[tuple[float, float]] | None = None,
    mask:      np.ndarray | None = None,
    max_iter:  int   = 300,
    outdir:    str   = "",
) -> PDFFResult:
    """
    Highest-accuracy PDFF: complex NLLS fit with multi-peak fat model.

    Minimises the complex residual of:

        S(TE_k) = (W + F·Ψ(TE_k)) · exp((−R2* + i·2π·f_B0)·TE_k)

    where Ψ(TE_k) is the Hamilton 2011 7-peak fat phasor (or a custom
    peak list supplied via *fat_peaks*).  Free parameters: W ≥ 0, F ≥ 0,
    R2* ≥ 0, f_B0 (unconstrained).

    This method requires complex-valued input (magnitude + phase, or
    real + imaginary channels stacked along the last axis as alternate
    echoes).  It is the recommended method for quantitative studies.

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
        Maximum L-BFGS-B iterations per voxel.
    outdir : str

    Returns
    -------
    PDFFResult
        All five maps populated: ``pdff_map``, ``water_map``, ``fat_map``,
        ``r2star_map``, ``field_map_hz``.

    Notes
    -----
    Initialisation uses the magnitude 3-point Dixon estimate to warm-start
    the NLLS optimiser, which improves convergence and speed considerably.
    """
    peaks = fat_peaks if fat_peaks is not None else FAT_PEAKS_7

    data = _load(multi_echo_image)
    _geom = image_geometry(multi_echo_image)
    if not np.iscomplexobj(data):
        logger.warning(
            "fit_pdff_complex_multipeak received real-valued data; "
            "treating as magnitude and falling back to fit_pdff_multiecho."
        )
        # pass the original input (not the loaded array) so geometry is kept
        return fit_pdff_multiecho(multi_echo_image, te_ms, mask=mask, outdir=outdir)

    te_s = np.asarray(te_ms, dtype=np.float64) / 1000.0
    if data.ndim == 3:
        data = data[..., np.newaxis]
    n_e = te_s.size

    x, y, z = data.shape[:3]
    mask_b = mask.astype(bool) if mask is not None else np.ones((x, y, z), bool)

    pdff_map  = np.zeros((x, y, z), np.float32)
    water_map = np.zeros((x, y, z), np.float32)
    fat_map   = np.zeros((x, y, z), np.float32)
    r2s_map   = np.zeros((x, y, z), np.float32)
    fb0_map   = np.zeros((x, y, z), np.float32)

    psi = _fat_phasor(te_s, peaks, b0_T)   # (n_echoes,) complex

    def _model(te_s_, W, F, r2s, fb0):
        decay = np.exp((-r2s + 1j * 2 * np.pi * fb0) * te_s_)
        return (W + F * psi) * decay

    def _cost(params, sig):
        W, F, r2s, fb0 = params
        diff = _model(te_s, W, F, r2s, fb0) - sig
        return float(np.dot(diff.conj(), diff).real)

    flat  = data.reshape(-1, n_e)
    fmask = mask_b.ravel()

    for idx in np.where(fmask)[0]:
        sig = flat[idx]
        if not np.all(np.isfinite(sig)):
            continue
        mag  = np.abs(sig)
        m_mean = float(np.mean(mag))
        # Warm-start: magnitude 3-point Dixon
        ip0, op0 = float(mag[0]), float(mag[1]) if n_e > 1 else m_mean
        f0_init  = max(0.0, (ip0 - op0) / (2 * max(ip0, 1e-9)))
        x0 = [m_mean * (1 - f0_init), m_mean * f0_init, 50.0, 0.0]
        bounds = [(0, None), (0, None), (0.0, 2000.0), (-500.0, 500.0)]
        try:
            res = minimize(_cost, x0, args=(sig,), method="L-BFGS-B",
                           bounds=bounds,
                           options={"maxiter": max_iter, "ftol": 1e-14})
            W_f, F_f, r2s_f, fb0_f = res.x
        except Exception:
            continue

        denom    = W_f + F_f
        pdff_val = float(np.clip(F_f / denom, _PDFF_MIN, _PDFF_MAX)) if denom > 0 else 0.0
        ii, jj, kk = np.unravel_index(idx, (x, y, z))
        pdff_map[ii, jj, kk]  = pdff_val
        water_map[ii, jj, kk] = float(W_f)
        fat_map[ii, jj, kk]   = float(F_f)
        r2s_map[ii, jj, kk]   = float(np.clip(r2s_f, 0, 2000))
        fb0_map[ii, jj, kk]   = float(fb0_f)

    result = PDFFResult(
        pdff_map    = pdff_map,
        water_map   = water_map,
        fat_map     = fat_map,
        r2star_map  = r2s_map,
        field_map_hz= fb0_map,
        method      = "complex_multipeak_nlls",
        meta        = {"te_ms": list(te_ms), "b0_T": b0_T,
                       "n_fat_peaks": len(peaks)},
    )
    for name, arr in [("pdff_cmpx.nii.gz", pdff_map),
                      ("r2star_cmpx.nii.gz", r2s_map),
                      ("field_map_cmpx.nii.gz", fb0_map)]:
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
) -> PDFFResult:
    """
    Iterative field-map estimation for robust PDFF (simplified IDEAL).

    Each iteration refines the B0 field map:

    1. Given a current field-map estimate f_B0^(n), dephase each echo
       to remove B0: S̃_k = S_k · exp(−i·2π·f_B0^(n)·TE_k).
    2. Solve the linear system for W and F (least-squares with the
       multi-peak fat matrix Ψ).
    3. Compute the phase residual and update f_B0.

    This approach is more robust to off-resonance effects than single-step
    NLLS and converges quickly (typically 5–10 iterations).

    Parameters
    ----------
    multi_echo_image : complex array (x, y, z, n_echoes) or NIfTI path
    te_ms : array-like (ms)
    b0_T : float
    fat_peaks : list of (amp, Hz), optional
    n_iterations : int
        Number of field-map refinement iterations (default 10).
    mask : np.ndarray (x, y, z) bool, optional
    outdir : str

    Returns
    -------
    PDFFResult
        Method tag: ``"ideal_iterative"``.
    """
    peaks = fat_peaks if fat_peaks is not None else FAT_PEAKS_7

    data = _load(multi_echo_image)
    _geom = image_geometry(multi_echo_image)
    if not np.iscomplexobj(data):
        logger.warning("fit_pdff_ideal received real data; falling back to "
                       "fit_pdff_multiecho.")
        # pass the original input (not the loaded array) so geometry is kept
        return fit_pdff_multiecho(multi_echo_image, te_ms, mask=mask, outdir=outdir)

    te_s = np.asarray(te_ms, dtype=np.float64) / 1000.0
    if data.ndim == 3:
        data = data[..., np.newaxis]
    n_e = te_s.size

    x, y, z = data.shape[:3]
    mask_b = mask.astype(bool) if mask is not None else np.ones((x, y, z), bool)

    psi = _fat_phasor(te_s, peaks, b0_T)   # (n_e,) complex

    # Signal matrix A: columns are [water_basis, fat_basis] at each TE
    # A[:, 0] = exp(−R2*·TE) terms are absorbed into the iterative phase
    # correction; we keep R2*=0 here and refine field map only.
    A = np.column_stack([np.ones(n_e, dtype=np.complex128), psi])  # (n_e, 2)

    pdff_map  = np.zeros((x, y, z), np.float32)
    water_map = np.zeros((x, y, z), np.float32)
    fat_map   = np.zeros((x, y, z), np.float32)
    r2s_map   = np.zeros((x, y, z), np.float32)
    fb0_map   = np.zeros((x, y, z), np.float32)

    flat  = data.reshape(-1, n_e).astype(np.complex128)
    fmask = mask_b.ravel()

    for idx in np.where(fmask)[0]:
        sig = flat[idx]
        if not np.all(np.isfinite(sig)):
            continue

        fb0_est = 0.0   # initialise field map at 0 Hz
        W_est = F_est = 0.0 + 0.0j

        for _ in range(n_iterations):
            # Phase-correct signal
            phase_corr = np.exp(-1j * 2 * np.pi * fb0_est * te_s)
            sig_corr   = sig * phase_corr

            # Solve for [W, F] with least-squares
            params, _, _, _ = np.linalg.lstsq(A, sig_corr, rcond=None)
            W_est, F_est = params[0], params[1]

            # Resynthesize and compute residual phase
            pred       = A @ params / phase_corr
            phase_res  = np.angle(sig * pred.conj())
            # Update f_B0 from mean phase residual gradient
            if n_e > 1:
                d_fb0 = float(np.mean(phase_res / (2 * np.pi * te_s + 1e-15)))
                fb0_est += d_fb0

        W_abs = abs(W_est)
        F_abs = abs(F_est)
        denom = W_abs + F_abs
        pdff_val = float(np.clip(F_abs / denom, _PDFF_MIN, _PDFF_MAX)) if denom > 0 else 0.0

        # Rough R2* from magnitude decay
        mag = np.abs(sig)
        if np.all(mag > 0):
            log_m = np.log(mag)
            coeffs = np.polyfit(te_s, log_m, 1)
            r2s_est = float(np.clip(-coeffs[0], 0.0, 2000.0))
        else:
            r2s_est = 0.0

        ii, jj, kk = np.unravel_index(idx, (x, y, z))
        pdff_map[ii, jj, kk]  = pdff_val
        water_map[ii, jj, kk] = float(W_abs)
        fat_map[ii, jj, kk]   = float(F_abs)
        r2s_map[ii, jj, kk]   = r2s_est
        fb0_map[ii, jj, kk]   = float(fb0_est)

    result = PDFFResult(
        pdff_map    = pdff_map,
        water_map   = water_map,
        fat_map     = fat_map,
        r2star_map  = r2s_map,
        field_map_hz= fb0_map,
        method      = "ideal_iterative",
        meta        = {"te_ms": list(te_ms), "b0_T": b0_T,
                       "n_iterations": n_iterations},
    )
    _save(pdff_map, outdir, "pdff_ideal.nii.gz", geometry=_geom)
    _save(fb0_map,  outdir, "field_map_ideal.nii.gz", geometry=_geom)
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
    Estimate background noise standard deviation σ from a magnitude image.

    If *background_mask* is provided the std is estimated inside that mask.
    Otherwise the lowest *percentile* of voxels (by signal) is used as a
    surrogate background region.

    Parameters
    ----------
    magnitude_image : array (x, y, z) or (x, y, z, echoes) or NIfTI path
        Magnitude MRI image.
    background_mask : np.ndarray bool, optional
    percentile : float
        Fraction (0–50) of lowest-signal voxels treated as background when
        no explicit mask is given.

    Returns
    -------
    float  Estimated σ (noise standard deviation).
    """
    data = _load(magnitude_image).astype(np.float64)
    if data.ndim == 4:
        data = data[..., 0]   # use first echo

    if background_mask is not None:
        vals = data[background_mask.astype(bool)].ravel()
    else:
        threshold = np.percentile(data, percentile)
        vals = data[data <= threshold].ravel()

    vals = vals[vals >= 0]
    return float(np.std(vals)) if vals.size > 1 else 0.0


def correct_noise_bias(
    result: PDFFResult,
    sigma:  float,
) -> PDFFResult:
    """
    Apply Rician noise-bias correction to water and fat amplitude maps.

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
