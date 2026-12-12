"""
Liver Quantitative MRI — PDFF, R2*, and Steatosis/Iron Grading
===============================================================
Pixel-wise estimation of hepatic fat fraction (PDFF) and iron (R2*/LIC)
from multi-echo GRE data, with clinical grading of steatosis and iron
overload.

Physics Background
------------------
PDFF (Proton Density Fat Fraction)
  Multi-echo GRE signal model (complex):

      S(TE_k) = (W + F·e^{i·2π·Δf·TE_k}) · e^{(-R2* + i·2π·f_B0)·TE_k}

  where
    W      = water component amplitude (≥ 0)
    F      = fat component amplitude   (≥ 0)
    Δf     ≈ -210 Hz at 1.5 T, ≈ -440 Hz at 3 T  (fat–water frequency
              difference; fat resonates at lower frequency than water)
    R2*    = 1/T2*  (apparent transverse relaxation rate, s⁻¹)
    f_B0   = local field inhomogeneity (Hz)

  PDFF = |F| / (|W| + |F|)  [dimensionless, 0–1]

  For magnitude-only data (3 echoes), the simplified 3-point Dixon
  identities are used:
    In-phase   (IP) ~ W + F
    Out-of-phase (OP) ~ W − F
    → PDFF = (IP − OP) / (2 · IP)

  PDFF is a validated, quantitative biomarker of hepatic steatosis
  (Reeder SB et al., 2011, J Magn Reson Imaging).

R2* and Liver Iron Concentration (LIC)
  Mono-exponential magnitude decay:

      S(TE_k) = S0 · exp(−TE_k · R2*)

  R2* (s⁻¹) is fitted per voxel using log-linear regression:

      log S = log S0 − R2* · TE   →  ordinary least squares

  which is fast and valid when SNR > ~3.

  LIC calibration models (see :func:`estimate_lic`):
    Wood 2005  (1.5 T, GRE R2*, biopsy-calibrated):
        LIC = 0.0254 · R2* + 0.202     [mg Fe / g dry weight]
    "rydahl2018" (3 T, GRE R2*; coefficients from an unverified source):
        LIC = R2* × 0.0309 − 0.66
    St Pierre 2005 (1.5 T, spin-echo R2 — not R2*):
        R2 = 6.88 + 26.06 · LIC^0.701 − 0.438 · LIC^1.402, inverted for LIC

Grading thresholds
  Steatosis (PDFF %, Kleiner 2005):
    Grade 0 — < 5 %    (none)
    Grade 1 — 5–33 %   (mild)
    Grade 2 — 33–66 %  (moderate)
    Grade 3 — ≥ 66 %   (severe)

  Iron overload (LIC mg/g):
    Grade 0 — 0–1.8    (normal)
    Grade 1 — 1.8–3.2  (mild)
    Grade 2 — 3.2–7.0  (moderate)
    Grade 3 — 7.0–15.0 (severe)
    Grade 4 — ≥ 15.0   (massive)

References
----------
  Reeder SB et al. (2011) J Magn Reson Imaging 34:729–749.
  Wood JC et al. (2005) Blood 106:1460–1465.
  St Pierre TG et al. (2005) Blood 105:855–861.
  Kleiner DE et al. (2005) Hepatology 41:1313–1321.

Quick Start
-----------
    from mri_suite.mapping.body.liver_mapping import fit_r2star, estimate_lic, compute_pdff_dixon
    from mri_suite.mapping.body.liver_mapping import grade_hepatic_steatosis, grade_iron_overload

    # R2* map from 6-echo GRE (magnitude, shape x,y,z,6)
    te_ms = [1.2, 3.6, 6.0, 8.4, 10.8, 13.2]
    r2    = fit_r2star("liver_6echo.nii.gz", te_ms, outdir="./out/")

    # LIC from R2*
    lic   = estimate_lic(r2["r2star_map"], field_T=1.5, model="wood2005")

    # PDFF from 3-echo magnitude Dixon (IP, OP, IP at 3 T)
    pdff  = compute_pdff_dixon("liver_3echo.nii.gz", [2.3, 3.45, 4.6], b0_T=3.0)

    # Clinical grading
    mask  = r2["s0_map"] > 50
    sg    = grade_hepatic_steatosis(pdff["pdff_map"], mask)
    ig    = grade_iron_overload(lic["lic_map"], mask)
    print(f"Steatosis: grade {sg['grade']} ({sg['grade_str']})")
    print(f"Iron:      grade {ig['grade']} ({ig['grade_str']})")
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mri_suite.core.fitting import check_dixon_echo_timing, dixon_magnitude, loglinear_r2star
from mri_suite.core.io import image_geometry, save_nifti

logger = logging.getLogger(__name__)

# ============================================================================
# Public API
# ============================================================================
__all__ = [
    "fit_r2star",
    "estimate_lic",
    "compute_pdff_dixon",
    "grade_hepatic_steatosis",
    "grade_iron_overload",
    "LiverResult",
]


# ============================================================================
# Module-level constants
# ============================================================================

# Fat–water chemical shift (fat resonates *below* water; negative Hz)
FAT_WATER_SHIFT_HZ: dict[float, float] = {
    1.5: -210.0,  # 1.5 T
    3.0: -440.0,  # 3.0 T
}

# Steatosis grading by PDFF (%) — Kleiner 2005
# Key = grade, value = (lo_inclusive, hi_exclusive) percent
STEATOSIS_GRADES: dict[int, tuple[float, float]] = {
    0: (0, 5),
    1: (5, 33),
    2: (33, 66),
    3: (66, 100),
}

# Iron grading by LIC (mg Fe / g dry weight)
IRON_GRADES_LIC: dict[int, tuple[float, float]] = {
    0: (0, 1.8),
    1: (1.8, 3.2),
    2: (3.2, 7.0),
    3: (7.0, 15.0),
    4: (15.0, np.inf),
}

_STEATOSIS_GRADE_NAMES: dict[int, str] = {
    0: "None",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
}

_IRON_GRADE_NAMES: dict[int, str] = {
    0: "Normal",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Massive",
}

# R2* hard limits (s⁻¹)
_R2STAR_MIN = 0.0
_R2STAR_MAX = 2000.0

# LIC hard limits (mg/g)
_LIC_MIN = 0.0
_LIC_MAX = 40.0

# Wood JC et al. (2005) Blood 106:1460-1465, 1.5 T GRE:
#   LIC [mg Fe/g dry wt] = 0.0254 * R2* [s^-1] + 0.202
_WOOD2005_SLOPE = 0.0254
_WOOD2005_INTERCEPT = 0.202

# St Pierre TG et al. (2005) Blood 105:855-861, 1.5 T spin-echo R2:
#   R2 [s^-1] = 6.88 + 26.06 * LIC^0.701 - 0.438 * LIC^1.402
_SP_R0, _SP_A, _SP_B, _SP_P = 6.88, 26.06, 0.438, 0.701


def _st_pierre2005_lic_from_r2(r2: np.ndarray) -> np.ndarray:
    """
    LIC (mg/g dry wt) from spin-echo R2 (s⁻¹) by inverting St Pierre 2005.

    With u = LIC^0.701 the calibration is the quadratic
    0.438·u² − 26.06·u + (R2 − 6.88) = 0; the physical branch is the smaller
    root (R2 increasing in LIC).  R2 ≤ 6.88 s⁻¹ gives 0; R2 past the
    curve's maximum (≈ 395 s⁻¹, far beyond the calibrated 0.3–42.7 mg/g)
    gives the clip value.
    """
    r2 = np.asarray(r2, dtype=np.float64)
    disc = _SP_A**2 - 4.0 * _SP_B * (r2 - _SP_R0)
    with np.errstate(invalid="ignore"):
        u = (_SP_A - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * _SP_B)
        lic = np.power(np.maximum(u, 0.0), 1.0 / _SP_P)
    lic = np.where(disc < 0, _LIC_MAX, lic)
    return np.where(np.isfinite(r2), lic, np.nan)


# ============================================================================
# LiverResult dataclass
# ============================================================================


@dataclass
class LiverResult:
    """Container for combined liver quantitative MRI outputs."""

    r2star_map: np.ndarray  # R2* (s⁻¹),  shape (x, y, z)
    t2star_map: np.ndarray  # T2* (ms),    shape (x, y, z)
    lic_map: np.ndarray  # LIC (mg/g),  shape (x, y, z)
    pdff_map: np.ndarray  # PDFF [0–1],  shape (x, y, z)
    steatosis_grade: int  # 0–3
    iron_grade: int  # 0–4


# ============================================================================
# Internal helpers
# ============================================================================


def _load_image(image: str | np.ndarray, keep_complex: bool = False) -> np.ndarray:
    """
    NumPy array from a NIfTI path or existing array: float32, or complex64 for
    complex input when ``keep_complex``.  Otherwise complex input is reduced to
    its magnitude (casting would silently keep only the real part).
    """
    if isinstance(image, np.ndarray):
        if np.iscomplexobj(image):
            return image.astype(np.complex64) if keep_complex else np.abs(image).astype(np.float32)
        return image.astype(np.float32)
    import ants

    return ants.image_read(str(image)).numpy().astype(np.float32)


def _save_nifti(arr: np.ndarray, outdir: str, fname: str, geometry=None) -> None:
    """Save *arr* in *outdir* with *geometry* (no-op when outdir is empty)."""
    if not outdir:
        return
    try:
        save_nifti(arr, Path(outdir) / fname, geometry=geometry)
        logger.debug("Saved %s", Path(outdir) / fname)
    except (OSError, ValueError) as exc:
        logger.warning("Could not save %s: %s", fname, exc)


def _assign_grade(value: float, grade_table: dict[int, tuple[float, float]]) -> int:
    """Return the integer grade whose interval contains *value*."""
    for grade, (lo, hi) in grade_table.items():
        if lo <= value < hi:
            return grade
    # Above the last finite upper bound → highest grade
    return max(grade_table.keys())


# ============================================================================
# fit_r2star
# ============================================================================


def fit_r2star(
    multi_echo_image: str | np.ndarray,
    te_ms: list[float] | np.ndarray,
    mask: np.ndarray | None = None,
    outdir: str = "./",
) -> dict:
    """Fit R2* map from multi-echo magnitude GRE data via log-linear regression.

    Parameters
    ----------
    multi_echo_image:
        Path to a 4-D NIfTI file *or* a NumPy array with shape
        ``(x, y, z, n_echoes)``.  Values must be positive magnitudes.
    te_ms:
        Echo times in **milliseconds** (length ``n_echoes``).
    mask:
        Binary foreground mask, shape ``(x, y, z)``.  When *None*, all
        voxels are fitted.
    outdir:
        Directory for NIfTI output maps.  Pass ``""`` to suppress saving.

    Returns
    -------
    dict with keys
        ``r2star_map``     — R2* in s⁻¹, clipped to [0, 2000].
        ``t2star_map``     — T2* in ms (= 1000 / R2*; set to 0 where R2*=0).
        ``s0_map``         — Estimated signal at TE=0.
        ``r2star_std_map`` — Residual std of the log-linear fit (proxy
                             for fit quality).

    Notes
    -----
    Log-linear model:  log S = log S0 − R2* · TE.
    TE is converted from ms to **seconds** before fitting so that
    R2* is returned in s⁻¹.
    Only voxels inside *mask* with all-finite, all-positive signal are
    fitted; all others are set to zero.
    """
    data = _load_image(multi_echo_image)  # (x, y, z, n_echoes)
    _geom = image_geometry(multi_echo_image)
    te_s = np.asarray(te_ms, dtype=np.float64) / 1000.0  # ms → s
    n_echoes = te_s.size

    if data.ndim == 3:
        data = data[..., np.newaxis]
    if data.shape[-1] != n_echoes:
        raise ValueError(
            f"te_ms length ({n_echoes}) must match the last dimension of "
            f"multi_echo_image ({data.shape[-1]})."
        )

    x, y, z = data.shape[:3]
    r2star_map = np.zeros((x, y, z), dtype=np.float32)
    t2star_map = np.zeros((x, y, z), dtype=np.float32)
    s0_map = np.zeros((x, y, z), dtype=np.float32)
    r2star_std_map = np.zeros((x, y, z), dtype=np.float32)

    if mask is None:
        mask = np.ones((x, y, z), dtype=bool)
    else:
        mask = mask.astype(bool)

    fit = loglinear_r2star(data, te_s, mask)  # shared vectorised OLS on log S
    r2s = np.clip(fit.r2star, _R2STAR_MIN, _R2STAR_MAX)
    with np.errstate(divide="ignore"):
        t2s = np.where(r2s > 0, 1000.0 / r2s, 0.0)
    r2star_map.flat[fit.index] = r2s
    t2star_map.flat[fit.index] = t2s
    s0_map.flat[fit.index] = np.exp(fit.log_s0)
    r2star_std_map.flat[fit.index] = fit.resid_std

    _save_nifti(r2star_map, outdir, "r2star_map.nii.gz", geometry=_geom)
    _save_nifti(t2star_map, outdir, "t2star_map.nii.gz", geometry=_geom)
    _save_nifti(s0_map, outdir, "s0_map.nii.gz", geometry=_geom)
    _save_nifti(r2star_std_map, outdir, "r2star_std_map.nii.gz", geometry=_geom)

    return {
        "r2star_map": r2star_map,
        "t2star_map": t2star_map,
        "s0_map": s0_map,
        "r2star_std_map": r2star_std_map,
    }


# ============================================================================
# estimate_lic
# ============================================================================


def estimate_lic(
    r2star_map: np.ndarray,
    field_T: float = 1.5,
    model: str = "wood2005",
    mask: np.ndarray | None = None,
) -> dict:
    """Convert a relaxation-rate map to liver iron concentration (LIC).

    Parameters
    ----------
    r2star_map:
        Relaxation rate in **s⁻¹**, shape ``(x, y, z)``: GRE R2* for
        ``"wood2005"`` and ``"rydahl2018"``, spin-echo **R2** for
        ``"st_pierre2005"`` (see below).
    field_T:
        Main field strength in Tesla (informational; the *model* argument is
        authoritative).  A warning is logged when it does not match the field
        the model was calibrated at.
    model:
        Calibration model.  One of:

        ``"wood2005"``     — Wood JC et al., Blood 2005;106:1460–1465,
                             GRE R2* at 1.5 T (liver biopsy calibration):
                             LIC = 0.0254 · R2* + 0.202
                             (R2* in s⁻¹, LIC in mg Fe / g dry weight).
                             Normal liver (R2* ≈ 30–50 s⁻¹) → LIC ≈ 1–1.5.
        ``"rydahl2018"``   — 3 T linear map  LIC = 0.0309 · R2* − 0.66.
                             **Unverified**: the citation previously given
                             for these coefficients (PLOS ONE
                             13:e0200836) is an unrelated paper and no
                             published source for them has been found.
                             Prefer ``"wood2005"`` on 1.5 T data.
        ``"st_pierre2005"``— St Pierre TG et al., Blood 2005;105:855–861
                             (FerriScan), spin-echo **R2** at 1.5 T:
                             R2 = 6.88 + 26.06 · LIC^0.701 − 0.438 · LIC^1.402,
                             inverted for LIC (calibrated 0.3–42.7 mg/g).
                             This is an R2 calibration: it does not apply to
                             GRE R2*, so a ``UserWarning`` is issued and the
                             input is treated as R2.  Before 2.2 this model
                             was (wrongly) the R2* formula of ``"wood2005"``.
    mask:
        Binary mask; if *None* the whole volume is processed.

    Returns
    -------
    dict with keys
        ``lic_map``   — LIC in mg Fe / g dry weight, clipped to [0, 40].
        ``grade_map`` — Integer grade map (0–4) using IRON_GRADES_LIC.
        ``model_used``— String name of the applied model.
        ``field_T``   — Field strength passed to this function.

    Notes
    -----
    Before 2.2, ``"wood2005"`` applied the *inverse* of Wood's calibration,
    LIC = (R2* − 0.202) / 0.0254, so every liver with R2* ≳ 1.2 s⁻¹ read
    above 40 mg/g and was clipped to the maximum (grade 4, "massive").
    """
    r2 = np.asarray(r2star_map, dtype=np.float64)

    _MODELS = {"wood2005", "rydahl2018", "st_pierre2005"}
    if model not in _MODELS:
        raise ValueError(f"model must be one of {sorted(_MODELS)}, got {model!r}.")

    calib_T = 3.0 if model == "rydahl2018" else 1.5
    if abs(field_T - calib_T) > 0.1:
        logger.warning(
            "LIC model %r is calibrated at %.1f T but field_T=%.2f T; relaxation "
            "rates scale with field strength, so the LIC will be biased.",
            model,
            calib_T,
            field_T,
        )

    if model == "wood2005":
        lic = _WOOD2005_SLOPE * r2 + _WOOD2005_INTERCEPT
    elif model == "rydahl2018":
        lic = r2 * 0.0309 - 0.66
    else:
        warnings.warn(
            "estimate_lic(model='st_pierre2005') applies the St Pierre 2005 "
            "spin-echo R2 calibration: pass an R2 map (s⁻¹), not GRE R2*.  For "
            "R2* use model='wood2005'.",
            UserWarning,
            stacklevel=2,
        )
        lic = _st_pierre2005_lic_from_r2(r2)

    lic = np.clip(lic, _LIC_MIN, _LIC_MAX).astype(np.float32)

    if mask is not None:
        lic[~mask.astype(bool)] = 0.0

    # Grade map
    grade_map = np.zeros_like(lic, dtype=np.int32)
    for grade, (lo, hi) in IRON_GRADES_LIC.items():
        in_grade = (lic >= lo) & (lic < hi)
        grade_map[in_grade] = grade

    return {
        "lic_map": lic,
        "grade_map": grade_map,
        "model_used": model,
        "field_T": field_T,
    }


# ============================================================================
# compute_pdff_dixon
# ============================================================================


def compute_pdff_dixon(
    multi_echo_image: str | np.ndarray,
    te_ms: list[float] | np.ndarray,
    b0_T: float = 3.0,
    fat_model: str | list[tuple[float, float]] = "single_peak",
    mask: np.ndarray | None = None,
    outdir: str = "./",
) -> dict:
    """Estimate PDFF from multi-echo GRE data.

    Two fitting paths are selected automatically:

    **Complex input** (``dtype`` has an imaginary part; pass a complex array):
        Fit of the single-peak complex model

            S(TE_k) = e^{iφ} · (W + F · e^{i·2π·Δf·TE_k}) · e^{(−R2* + i·2π·f_B0)·TE_k}

        with W, F ≥ 0, receive phase φ, R2* and f_B0, using the field-map
        search and spatial-smoothness step of
        :func:`~mri_suite.mapping.body.pdff_mapping.fit_pdff_complex_multipeak`.
        Before 2.2 complex arrays were cast to real on loading, so this path
        never ran and the real part was fitted as magnitude data.

    **Magnitude / real input, n_echoes == 3** (3-point Dixon):
        IP  ≈ S[0]  (in-phase at first echo)
        OP  ≈ S[1]  (out-of-phase)
        IP2 ≈ S[2]  (in-phase at third echo)
        PDFF = max(0, (IP − OP) / (2 · IP))

        The echo that is closest to an in-phase condition (|W+F|) and
        out-of-phase condition (|W−F|) is inferred from Δf and the TE
        values:  fat and water are in-phase when 2π·|Δf|·TE = 2πn, i.e.
        TE = n / |Δf|.  The first echo is treated as in-phase and the
        second as out-of-phase, and the echo times are checked against that
        at ``b0_T`` (fat main peak −3.4 ppm): an echo nearer the opposite
        condition raises ``ValueError`` (before 2.2 that order silently gave
        PDFF = 0), one more than 0.1 cycle off its condition warns.  See
        :func:`mri_suite.core.fitting.check_dixon_echo_timing`.

    **Magnitude / real input, n_echoes > 3**:
        R2*-corrected magnitude Dixon (echoes alternate in-phase /
        opposed-phase, starting in phase; checked as above): R2* is fitted to the in-phase
        echoes, IP is that fit at TE = 0, and OP is the measured second echo
        corrected for decay; then PDFF = (IP − OP) / (2 · IP).  Before 2.2
        both were read from a single exponential fitted to all echoes, so PDFF
        did not depend on the fat signal.

    Parameters
    ----------
    multi_echo_image:
        4-D array or NIfTI path, shape ``(x, y, z, n_echoes)``.
    te_ms:
        Echo times in milliseconds.
    b0_T:
        Main field strength in Tesla.  Selects Δf from FAT_WATER_SHIFT_HZ.
    fat_model:
        ``"single_peak"`` (default): one fat peak at −3.4 ppm, the paths
        described above.  Real liver fat has several peaks, so this
        underestimates PDFF (simulated 3 T liver, six echoes: true 0.20 →
        0.15, true 0.40 → 0.32).

        ``"multi_peak"``: the Hamilton 2011 liver fat spectrum
        (:data:`~mri_suite.mapping.body.pdff_mapping.FAT_PEAKS_LIVER`).
        Complex input uses
        :func:`~mri_suite.mapping.body.pdff_mapping.fit_pdff_complex_multipeak`
        (PDFF 0–1); magnitude input uses
        :func:`~mri_suite.mapping.body.pdff_mapping.fit_pdff_magnitude_multipeak`,
        which needs ≥ 3 echoes at any spacing but cannot tell fat from water,
        so it reports PDFF ≤ 0.5.  Recommended for liver.

        A list of ``(relative_amplitude, hz_offset_at_3T)`` pairs: the same
        fits with a custom spectrum.
    mask:
        Optional binary mask.
    outdir:
        Directory for NIfTI output; ``""`` suppresses saving.

    Returns
    -------
    dict with keys
        ``pdff_map``    — PDFF [0, 1], shape (x, y, z).
        ``water_map``   — Water amplitude map.
        ``fat_map``     — Fat amplitude map.
        ``r2star_map``  — R2* from the Dixon/NLLS fit (s⁻¹).
        ``field_map_hz``— B0 field map in Hz (zeros for magnitude path).
    """
    fat_peaks = _resolve_fat_model(fat_model)

    data = _load_image(multi_echo_image, keep_complex=True)
    _geom = image_geometry(multi_echo_image)
    te_s = np.asarray(te_ms, dtype=np.float64) / 1000.0

    if data.ndim == 3:
        data = data[..., np.newaxis]

    n_echoes = te_s.size
    if data.shape[-1] != n_echoes:
        raise ValueError(
            f"te_ms length ({n_echoes}) does not match image echoes ({data.shape[-1]})."
        )

    x, y, z = data.shape[:3]

    if mask is None:
        mask = np.ones((x, y, z), dtype=bool)
    else:
        mask = mask.astype(bool)

    delta_f = FAT_WATER_SHIFT_HZ.get(b0_T)
    if delta_f is None:
        # Linear interpolation/extrapolation for unlisted field strengths
        delta_f = -210.0 * (b0_T / 1.5)
        logger.warning(
            "b0_T=%.2f T not in FAT_WATER_SHIFT_HZ; using Δf=%.1f Hz.",
            b0_T,
            delta_f,
        )

    pdff_map = np.zeros((x, y, z), dtype=np.float32)
    water_map = np.zeros((x, y, z), dtype=np.float32)
    fat_map = np.zeros((x, y, z), dtype=np.float32)
    r2star_map = np.zeros((x, y, z), dtype=np.float32)
    field_map = np.zeros((x, y, z), dtype=np.float32)

    is_complex = np.iscomplexobj(data)

    if fat_peaks is not None:
        _fill_pdff_multipeak(
            data,
            te_ms,
            b0_T,
            fat_peaks,
            mask,
            is_complex,
            pdff_map,
            water_map,
            fat_map,
            r2star_map,
            field_map,
        )
    elif is_complex:
        _fill_pdff_complex(
            data,
            np.asarray(te_ms),
            b0_T,
            delta_f,
            mask,
            pdff_map,
            water_map,
            fat_map,
            r2star_map,
            field_map,
        )
    else:
        # Closed-form magnitude Dixon assumes IP, OP, IP, ... echoes; with b0_T
        # known the echo times can be checked (raises on the wrong order,
        # which would otherwise give PDFF = 0 everywhere).
        check_dixon_echo_timing(te_s, b0_T)
        _fill_pdff_magnitude(
            data,
            te_s,
            mask,
            pdff_map,
            water_map,
            fat_map,
            r2star_map,
        )

    _save_nifti(pdff_map, outdir, "pdff_map.nii.gz", geometry=_geom)
    _save_nifti(water_map, outdir, "water_map.nii.gz", geometry=_geom)
    _save_nifti(fat_map, outdir, "fat_map.nii.gz", geometry=_geom)
    _save_nifti(r2star_map, outdir, "r2star_map_dixon.nii.gz", geometry=_geom)
    _save_nifti(field_map, outdir, "field_map_hz.nii.gz", geometry=_geom)

    return {
        "pdff_map": pdff_map,
        "water_map": water_map,
        "fat_map": fat_map,
        "r2star_map": r2star_map,
        "field_map_hz": field_map,
    }


# ----------------------------------------------------------------------------
# Internal Dixon fitters
# ----------------------------------------------------------------------------


def _resolve_fat_model(fat_model) -> list[tuple[float, float]] | None:
    """None for the single-peak paths, else the fat spectrum to fit."""
    from mri_suite.mapping.body.pdff_mapping import FAT_PEAKS_LIVER

    if isinstance(fat_model, str):
        if fat_model == "single_peak":
            return None
        if fat_model == "multi_peak":
            return list(FAT_PEAKS_LIVER)
        raise ValueError(
            f"fat_model={fat_model!r}: use 'single_peak', 'multi_peak' or a "
            "list of (relative_amplitude, hz_offset_at_3T) pairs."
        )
    try:
        peaks = [(float(a), float(f)) for a, f in fat_model]
    except (TypeError, ValueError):
        raise ValueError(
            "fat_model must be 'single_peak', 'multi_peak' or a list of "
            "(relative_amplitude, hz_offset_at_3T) pairs."
        ) from None
    if not peaks or any(a < 0 for a, _ in peaks) or sum(a for a, _ in peaks) <= 0:
        raise ValueError("fat_model peaks need non-negative amplitudes with a positive sum.")
    return peaks


def _fill_pdff_multipeak(
    data: np.ndarray,
    te_ms,
    b0_T: float,
    fat_peaks: list[tuple[float, float]],
    mask: np.ndarray,
    is_complex: bool,
    pdff_map: np.ndarray,
    water_map: np.ndarray,
    fat_map: np.ndarray,
    r2star_map: np.ndarray,
    field_map: np.ndarray,
) -> None:
    """Multi-peak fat fit (modifies maps in place): complex or magnitude NLLS."""
    from mri_suite.mapping.body.pdff_mapping import (
        fit_pdff_complex_multipeak,
        fit_pdff_magnitude_multipeak,
    )

    if is_complex:
        res = fit_pdff_complex_multipeak(
            data, te_ms, b0_T=b0_T, fat_peaks=fat_peaks, mask=mask, outdir=""
        )
        field_map[...] = res.field_map_hz
    else:
        if data.shape[-1] < 3:
            raise ValueError("fat_model='multi_peak' needs at least 3 echoes.")
        res = fit_pdff_magnitude_multipeak(
            data, te_ms, b0_T=b0_T, fat_peaks=fat_peaks, mask=mask, outdir=""
        )
    pdff_map[...] = res.pdff_map
    water_map[...] = res.water_map
    fat_map[...] = res.fat_map
    r2star_map[...] = np.clip(res.r2star_map, 0.0, _R2STAR_MAX)


def _fill_pdff_magnitude(
    data: np.ndarray,
    te_s: np.ndarray,
    mask: np.ndarray,
    pdff_map: np.ndarray,
    water_map: np.ndarray,
    fat_map: np.ndarray,
    r2star_map: np.ndarray,
) -> None:
    """Magnitude-only Dixon PDFF estimation (modifies maps in-place)."""
    n_echoes = data.shape[-1]
    if n_echoes == 3:
        # Plain 3-point Dixon on the measured echoes.
        flat = data.reshape(-1, n_echoes).astype(np.float64)
        cand = np.flatnonzero(mask.ravel())
        sig = flat[cand]
        ok = np.all(np.isfinite(sig), axis=1) & np.all(sig > 0, axis=1)
        idx, echoes = cand[ok], sig[ok]
    else:
        # R2* from the in-phase echoes; IP at TE = 0 from that fit, OP = the
        # measured opposed-phase echo corrected for decay (see dixon_magnitude).
        fit = dixon_magnitude(data, te_s, mask)
        r2s = np.clip(fit.r2star, _R2STAR_MIN, _R2STAR_MAX)
        idx = fit.index
        echoes = np.column_stack([fit.in_phase, fit.opposed_phase * np.exp(r2s * fit.te_opposed_s)])
        r2star_map.flat[idx] = r2s

    ip, op = echoes[:, 0], echoes[:, 1]
    keep = ip > 0
    idx, ip, op = idx[keep], ip[keep], op[keep]
    pdff = np.clip(np.maximum(0.0, (ip - op) / (2.0 * ip)), 0.0, 1.0)
    fat = pdff * ip
    pdff_map.flat[idx] = pdff
    water_map.flat[idx] = np.maximum(0.0, ip - fat)
    fat_map.flat[idx] = np.maximum(0.0, fat)


def _fill_pdff_complex(
    data: np.ndarray,
    te_ms: np.ndarray,
    b0_T: float,
    delta_f: float,
    mask: np.ndarray,
    pdff_map: np.ndarray,
    water_map: np.ndarray,
    fat_map: np.ndarray,
    r2star_map: np.ndarray,
    field_map: np.ndarray,
) -> None:
    """
    Complex single-peak fit (modifies maps in-place), via
    :func:`~mri_suite.mapping.body.pdff_mapping.fit_pdff_complex_multipeak`
    with one fat peak at ``delta_f``: field-map grid search, spatial
    smoothness, then a phase-constrained fit that includes the receive phase.
    """
    from mri_suite.mapping.body.pdff_mapping import fit_pdff_complex_multipeak

    # pdff_mapping scales peak offsets given at 3 T by b0_T / 3
    res = fit_pdff_complex_multipeak(
        data, te_ms, b0_T=b0_T, fat_peaks=[(1.0, delta_f * 3.0 / b0_T)], mask=mask, outdir=""
    )
    pdff_map[...] = res.pdff_map
    water_map[...] = res.water_map
    fat_map[...] = res.fat_map
    r2star_map[...] = np.clip(res.r2star_map, 0.0, _R2STAR_MAX)
    field_map[...] = res.field_map_hz


# ============================================================================
# grade_hepatic_steatosis
# ============================================================================


def grade_hepatic_steatosis(
    pdff_map: np.ndarray,
    mask: np.ndarray,
) -> dict:
    """Grade hepatic steatosis from a PDFF map.

    Parameters
    ----------
    pdff_map:
        PDFF values in the range [0, 1] (NOT percent), shape (x, y, z).
    mask:
        Binary foreground mask (liver ROI), same shape as *pdff_map*.

    Returns
    -------
    dict with keys
        ``mean_pdff_pct`` — Mean PDFF inside mask, expressed as percent.
        ``grade``         — Integer steatosis grade 0–3.
        ``grade_str``     — Human-readable label (``"None"`` / ``"Mild"`` /
                            ``"Moderate"`` / ``"Severe"``).
        ``grade_map``     — Per-voxel integer grade map, same shape as input.
    """
    pdff = np.asarray(pdff_map, dtype=np.float64)
    bmask = mask.astype(bool)

    roi_vals = pdff[bmask]
    finite_vals = roi_vals[np.isfinite(roi_vals)]
    mean_pdff_pct = float(np.mean(finite_vals) * 100.0) if finite_vals.size > 0 else 0.0

    grade = _assign_grade(mean_pdff_pct, STEATOSIS_GRADES)
    grade_str = _STEATOSIS_GRADE_NAMES.get(grade, "Unknown")

    # Per-voxel grade map
    pdff_pct_vol = pdff * 100.0
    grade_map = np.zeros_like(pdff, dtype=np.int32)
    for g, (lo, hi) in STEATOSIS_GRADES.items():
        in_grade = (pdff_pct_vol >= lo) & (pdff_pct_vol < hi)
        grade_map[in_grade] = g
    grade_map[~bmask] = 0

    return {
        "mean_pdff_pct": mean_pdff_pct,
        "grade": grade,
        "grade_str": grade_str,
        "grade_map": grade_map,
    }


# ============================================================================
# grade_iron_overload
# ============================================================================


def grade_iron_overload(
    lic_map: np.ndarray,
    mask: np.ndarray,
) -> dict:
    """Grade hepatic iron overload from a LIC map.

    Parameters
    ----------
    lic_map:
        LIC values in mg Fe / g dry weight, shape (x, y, z).
    mask:
        Binary foreground mask (liver ROI).

    Returns
    -------
    dict with keys
        ``mean_lic``  — Mean LIC inside mask.
        ``grade``     — Integer iron grade 0–4.
        ``grade_str`` — Human-readable label.
        ``grade_map`` — Per-voxel integer grade map.
    """
    lic = np.asarray(lic_map, dtype=np.float64)
    bmask = mask.astype(bool)

    roi_vals = lic[bmask]
    finite_vals = roi_vals[np.isfinite(roi_vals)]
    mean_lic = float(np.mean(finite_vals)) if finite_vals.size > 0 else 0.0

    grade = _assign_grade(mean_lic, IRON_GRADES_LIC)
    grade_str = _IRON_GRADE_NAMES.get(grade, "Unknown")

    # Per-voxel grade map
    grade_map = np.zeros_like(lic, dtype=np.int32)
    for g, (lo, hi) in IRON_GRADES_LIC.items():
        in_grade = (lic >= lo) & (lic < hi)
        grade_map[in_grade] = g
    grade_map[~bmask] = 0

    return {
        "mean_lic": mean_lic,
        "grade": grade,
        "grade_str": grade_str,
        "grade_map": grade_map,
    }
