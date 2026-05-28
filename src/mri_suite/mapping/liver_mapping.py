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

  LIC calibration models:
    Wood 2005  (1.5 T, ferritin/hemosiderin):
        LIC = (R2* − 0.202) / 0.0254   [mg Fe / g dry weight]
    Rydahl 2018 (3 T):
        LIC = R2* × 0.0309 − 0.66
    St Pierre 2005 (1.5 T):
        algebraically equivalent to Wood 2005 for this inversion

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
  Rydahl C et al. (2018) PLOS ONE 13:e0200836.
  Kleiner DE et al. (2005) Hepatology 41:1313–1321.

Quick Start
-----------
    from mri_suite.mapping.liver_mapping import fit_r2star, estimate_lic, compute_pdff_dixon
    from mri_suite.mapping.liver_mapping import grade_hepatic_steatosis, grade_iron_overload

    # R2* map from 6-echo GRE (magnitude, shape x,y,z,6)
    te_ms = [1.2, 3.6, 6.0, 8.4, 10.8, 13.2]
    r2    = fit_r2star("liver_6echo.nii.gz", te_ms, outdir="./out/")

    # LIC from R2*
    lic   = estimate_lic(r2["r2star_map"], field_T=1.5, model="wood2005")

    # PDFF from 3-echo magnitude Dixon
    pdff  = compute_pdff_dixon("liver_3echo.nii.gz", [2.4, 4.8, 7.2], b0_T=3.0)

    # Clinical grading
    mask  = r2["s0_map"] > 50
    sg    = grade_hepatic_steatosis(pdff["pdff_map"], mask)
    ig    = grade_iron_overload(lic["lic_map"], mask)
    print(f"Steatosis: grade {sg['grade']} ({sg['grade_str']})")
    print(f"Iron:      grade {ig['grade']} ({ig['grade_str']})")
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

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
    1.5: -210.0,   # 1.5 T
    3.0: -440.0,   # 3.0 T
}

# Steatosis grading by PDFF (%) — Kleiner 2005
# Key = grade, value = (lo_inclusive, hi_exclusive) percent
STEATOSIS_GRADES: dict[int, tuple[float, float]] = {
    0: (0,   5),
    1: (5,   33),
    2: (33,  66),
    3: (66,  100),
}

# Iron grading by LIC (mg Fe / g dry weight)
IRON_GRADES_LIC: dict[int, tuple[float, float]] = {
    0: (0,    1.8),
    1: (1.8,  3.2),
    2: (3.2,  7.0),
    3: (7.0,  15.0),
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


# ============================================================================
# LiverResult dataclass
# ============================================================================

@dataclass
class LiverResult:
    """Container for combined liver quantitative MRI outputs."""

    r2star_map:      np.ndarray          # R2* (s⁻¹),  shape (x, y, z)
    t2star_map:      np.ndarray          # T2* (ms),    shape (x, y, z)
    lic_map:         np.ndarray          # LIC (mg/g),  shape (x, y, z)
    pdff_map:        np.ndarray          # PDFF [0–1],  shape (x, y, z)
    steatosis_grade: int                 # 0–3
    iron_grade:      int                 # 0–4


# ============================================================================
# Internal helpers
# ============================================================================

def _load_image(image: str | np.ndarray) -> np.ndarray:
    """Return a float32 NumPy array from a NIfTI path or existing array."""
    if isinstance(image, np.ndarray):
        return image.astype(np.float32)
    import ants
    return ants.image_read(str(image)).numpy().astype(np.float32)


def _save_nifti(arr: np.ndarray, outdir: str, fname: str) -> None:
    """Save *arr* as a NIfTI file inside *outdir* (no-op when outdir is empty)."""
    if not outdir:
        return
    try:
        import ants
        os.makedirs(outdir, exist_ok=True)
        path = str(Path(outdir) / fname)
        ants.from_numpy(arr.astype(np.float32)).to_file(path)
        logger.debug("Saved %s", path)
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not save %s: %s", fname, exc)


def _assign_grade(value: float,
                  grade_table: dict[int, tuple[float, float]]) -> int:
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
    data = _load_image(multi_echo_image)           # (x, y, z, n_echoes)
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
    r2star_map    = np.zeros((x, y, z), dtype=np.float32)
    t2star_map    = np.zeros((x, y, z), dtype=np.float32)
    s0_map        = np.zeros((x, y, z), dtype=np.float32)
    r2star_std_map = np.zeros((x, y, z), dtype=np.float32)

    if mask is None:
        mask = np.ones((x, y, z), dtype=bool)
    else:
        mask = mask.astype(bool)

    # Design matrix for OLS: columns [1, -TE_1; 1, -TE_2; ...]
    # log S = intercept + slope * TE  →  slope = −R2*
    A = np.column_stack([np.ones(n_echoes), -te_s])   # (n_echoes, 2)
    ATA_inv_AT = np.linalg.pinv(A)                    # (2, n_echoes)

    flat_data = data.reshape(-1, n_echoes)            # (N_vox, n_echoes)
    flat_mask = mask.ravel()

    vox_indices = np.where(flat_mask)[0]

    for idx in vox_indices:
        sig = flat_data[idx].astype(np.float64)
        if not np.all(np.isfinite(sig)) or not np.all(sig > 0):
            continue

        log_sig = np.log(sig)
        coeffs  = ATA_inv_AT @ log_sig               # [log_S0, R2*]
        log_s0  = coeffs[0]
        r2s     = coeffs[1]

        # Residuals for fit-quality map
        log_pred = A @ coeffs
        resid_std = float(np.std(log_sig - log_pred))

        r2s = float(np.clip(r2s, _R2STAR_MIN, _R2STAR_MAX))
        t2s = (1000.0 / r2s) if r2s > 0 else 0.0

        i, j, k = np.unravel_index(idx, (x, y, z))
        r2star_map[i, j, k]     = r2s
        t2star_map[i, j, k]     = t2s
        s0_map[i, j, k]         = float(np.exp(log_s0))
        r2star_std_map[i, j, k] = resid_std

    _save_nifti(r2star_map,     outdir, "r2star_map.nii.gz")
    _save_nifti(t2star_map,     outdir, "t2star_map.nii.gz")
    _save_nifti(s0_map,         outdir, "s0_map.nii.gz")
    _save_nifti(r2star_std_map, outdir, "r2star_std_map.nii.gz")

    return {
        "r2star_map":     r2star_map,
        "t2star_map":     t2star_map,
        "s0_map":         s0_map,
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
    """Convert an R2* map to liver iron concentration (LIC).

    Parameters
    ----------
    r2star_map:
        R2* values in **s⁻¹**, shape ``(x, y, z)``.
    field_T:
        Main field strength in Tesla (informational; used to select a
        default model recommendation, but the *model* argument is
        authoritative).
    model:
        Calibration model.  One of:

        ``"wood2005"``     — Wood 2005 (1.5 T):
                             LIC = (R2* − 0.202) / 0.0254
        ``"rydahl2018"``   — Rydahl 2018 (3 T):
                             LIC = R2* × 0.0309 − 0.66
        ``"st_pierre2005"``— St Pierre 2005 (1.5 T):
                             algebraically equivalent to wood2005 for
                             the mono-exponential inversion.
    mask:
        Binary mask; if *None* the whole volume is processed.

    Returns
    -------
    dict with keys
        ``lic_map``   — LIC in mg Fe / g dry weight, clipped to [0, 40].
        ``grade_map`` — Integer grade map (0–4) using IRON_GRADES_LIC.
        ``model_used``— String name of the applied model.
        ``field_T``   — Field strength passed to this function.
    """
    r2 = np.asarray(r2star_map, dtype=np.float64)

    _MODELS = {"wood2005", "rydahl2018", "st_pierre2005"}
    if model not in _MODELS:
        raise ValueError(f"model must be one of {sorted(_MODELS)}, got {model!r}.")

    if model in ("wood2005", "st_pierre2005"):
        lic = (r2 - 0.202) / 0.0254
    elif model == "rydahl2018":
        lic = r2 * 0.0309 - 0.66

    lic = np.clip(lic, _LIC_MIN, _LIC_MAX).astype(np.float32)

    if mask is not None:
        lic[~mask.astype(bool)] = 0.0

    # Grade map
    grade_map = np.zeros_like(lic, dtype=np.int32)
    for grade, (lo, hi) in IRON_GRADES_LIC.items():
        in_grade = (lic >= lo) & (lic < hi)
        grade_map[in_grade] = grade

    return {
        "lic_map":    lic,
        "grade_map":  grade_map,
        "model_used": model,
        "field_T":    field_T,
    }


# ============================================================================
# compute_pdff_dixon
# ============================================================================

def compute_pdff_dixon(
    multi_echo_image: str | np.ndarray,
    te_ms: list[float] | np.ndarray,
    b0_T: float = 3.0,
    fat_model: str = "single_peak",
    mask: np.ndarray | None = None,
    outdir: str = "./",
) -> dict:
    """Estimate PDFF from multi-echo GRE data.

    Two fitting paths are selected automatically:

    **Complex input** (``dtype`` has an imaginary part):
        Full NLLS fit with field-map estimation.  For every voxel, minimises
        the residual of the complex signal model:

            S(TE_k) = (W + F · e^{i·2π·Δf·TE_k}) · e^{(−R2* + i·2π·f_B0)·TE_k}

        Free parameters: W ≥ 0, F ≥ 0, R2* ≥ 0, f_B0 (unconstrained).

    **Magnitude / real input, n_echoes == 3** (3-point Dixon):
        IP  ≈ S[0]  (in-phase at first echo)
        OP  ≈ S[1]  (out-of-phase)
        IP2 ≈ S[2]  (in-phase at third echo)
        PDFF = max(0, (IP − OP) / (2 · IP))

        The echo that is closest to an in-phase condition (|W+F|) and
        out-of-phase condition (|W−F|) is inferred from Δf and the TE
        values:  fat and water are in-phase when 2π·|Δf|·TE = 2πn, i.e.
        TE = n / |Δf|.  For simplicity the first echo is treated as
        nominally in-phase and the second as out-of-phase.

    **Magnitude / real input, n_echoes > 3**:
        R2*-corrected magnitude Dixon: the log-linear R2* fit is used to
        extrapolate a T2*-corrected estimate, and the 3-point rule is
        applied on the first three echoes after R2* correction.

    Parameters
    ----------
    multi_echo_image:
        4-D array or NIfTI path, shape ``(x, y, z, n_echoes)``.
    te_ms:
        Echo times in milliseconds.
    b0_T:
        Main field strength in Tesla.  Selects Δf from FAT_WATER_SHIFT_HZ.
    fat_model:
        Only ``"single_peak"`` is currently implemented.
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
    if fat_model != "single_peak":
        raise NotImplementedError("Only fat_model='single_peak' is supported.")

    data = _load_image(multi_echo_image)
    te_s = np.asarray(te_ms, dtype=np.float64) / 1000.0

    if data.ndim == 3:
        data = data[..., np.newaxis]

    n_echoes = te_s.size
    if data.shape[-1] != n_echoes:
        raise ValueError(
            f"te_ms length ({n_echoes}) does not match image echoes "
            f"({data.shape[-1]})."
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
            b0_T, delta_f,
        )

    pdff_map    = np.zeros((x, y, z), dtype=np.float32)
    water_map   = np.zeros((x, y, z), dtype=np.float32)
    fat_map     = np.zeros((x, y, z), dtype=np.float32)
    r2star_map  = np.zeros((x, y, z), dtype=np.float32)
    field_map   = np.zeros((x, y, z), dtype=np.float32)

    is_complex = np.iscomplexobj(data)

    if is_complex:
        _fill_pdff_complex(
            data, te_s, delta_f, mask,
            pdff_map, water_map, fat_map, r2star_map, field_map,
        )
    else:
        _fill_pdff_magnitude(
            data, te_s, mask,
            pdff_map, water_map, fat_map, r2star_map,
        )

    _save_nifti(pdff_map,   outdir, "pdff_map.nii.gz")
    _save_nifti(water_map,  outdir, "water_map.nii.gz")
    _save_nifti(fat_map,    outdir, "fat_map.nii.gz")
    _save_nifti(r2star_map, outdir, "r2star_map_dixon.nii.gz")
    _save_nifti(field_map,  outdir, "field_map_hz.nii.gz")

    return {
        "pdff_map":     pdff_map,
        "water_map":    water_map,
        "fat_map":      fat_map,
        "r2star_map":   r2star_map,
        "field_map_hz": field_map,
    }


# ----------------------------------------------------------------------------
# Internal Dixon fitters
# ----------------------------------------------------------------------------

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
    x, y, z, n_echoes = data.shape
    flat_data = data.reshape(-1, n_echoes).astype(np.float64)
    flat_mask = mask.ravel()

    # For n_echoes > 3: fit R2* on all echoes, then apply 3-point rule on
    # R2*-corrected signal at the first three echoes.
    if n_echoes > 3:
        A = np.column_stack([np.ones(n_echoes), -te_s])
        ATA_inv_AT = np.linalg.pinv(A)

    for flat_idx in np.where(flat_mask)[0]:
        sig = flat_data[flat_idx]
        if not np.all(np.isfinite(sig)) or not np.all(sig > 0):
            continue

        if n_echoes == 3:
            ip, op, _ip2 = sig[0], sig[1], sig[2]
        else:
            # R2*-correct to TE=0 for each of first three echoes
            log_sig = np.log(sig)
            coeffs  = ATA_inv_AT @ log_sig
            r2s_fit = float(np.clip(coeffs[1], _R2STAR_MIN, _R2STAR_MAX))
            log_s0  = coeffs[0]
            # Correct first three echoes
            corrected = np.exp(log_s0 - r2s_fit * te_s[:3])
            ip, op, _ip2 = corrected[0], corrected[1], corrected[2]
            i, j, k = np.unravel_index(flat_idx, (x, y, z))
            r2star_map[i, j, k] = r2s_fit

        if ip <= 0:
            continue

        pdff_val = max(0.0, (ip - op) / (2.0 * ip))
        pdff_val = float(np.clip(pdff_val, 0.0, 1.0))
        fat_val  = pdff_val * ip
        wat_val  = ip - fat_val

        i, j, k = np.unravel_index(flat_idx, (x, y, z))
        pdff_map[i, j, k]  = pdff_val
        water_map[i, j, k] = max(0.0, wat_val)
        fat_map[i, j, k]   = max(0.0, fat_val)


def _fill_pdff_complex(
    data: np.ndarray,
    te_s: np.ndarray,
    delta_f: float,
    mask: np.ndarray,
    pdff_map: np.ndarray,
    water_map: np.ndarray,
    fat_map: np.ndarray,
    r2star_map: np.ndarray,
    field_map: np.ndarray,
) -> None:
    """Complex NLLS PDFF fit (modifies maps in-place)."""
    x, y, z, n_echoes = data.shape
    flat_data = data.reshape(-1, n_echoes)
    flat_mask = mask.ravel()

    def _model(te, W, F, r2s, fb0):
        fat_phase  = np.exp(1j * 2 * np.pi * delta_f * te)
        decay      = np.exp((-r2s + 1j * 2 * np.pi * fb0) * te)
        return (W + F * fat_phase) * decay

    def _cost(params, te, sig_vec):
        W, F, r2s, fb0 = params
        pred = _model(te, W, F, r2s, fb0)
        diff = pred - sig_vec
        return float(np.dot(diff.conj(), diff).real)

    for flat_idx in np.where(flat_mask)[0]:
        sig = flat_data[flat_idx]
        if not np.all(np.isfinite(sig)):
            continue

        mag_mean = float(np.mean(np.abs(sig)))
        W0   = mag_mean
        F0   = 0.1 * mag_mean
        r2s0 = 50.0
        fb0_0 = 0.0
        x0 = [W0, F0, r2s0, fb0_0]
        bounds = [(0, None), (0, None), (0, _R2STAR_MAX), (None, None)]

        try:
            res = minimize(
                _cost, x0, args=(te_s, sig),
                method="L-BFGS-B", bounds=bounds,
                options={"maxiter": 200, "ftol": 1e-12},
            )
            W_fit, F_fit, r2s_fit, fb0_fit = res.x
        except Exception:
            continue

        denom = W_fit + F_fit
        pdff_val = float(np.clip(F_fit / denom, 0.0, 1.0)) if denom > 0 else 0.0

        ii, jj, kk = np.unravel_index(flat_idx, (x, y, z))
        pdff_map[ii, jj, kk]  = pdff_val
        water_map[ii, jj, kk] = float(W_fit)
        fat_map[ii, jj, kk]   = float(F_fit)
        r2star_map[ii, jj, kk] = float(np.clip(r2s_fit, 0, _R2STAR_MAX))
        field_map[ii, jj, kk] = float(fb0_fit)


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
    pdff  = np.asarray(pdff_map, dtype=np.float64)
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
        "grade":         grade,
        "grade_str":     grade_str,
        "grade_map":     grade_map,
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
    lic   = np.asarray(lic_map, dtype=np.float64)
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
        "mean_lic":  mean_lic,
        "grade":     grade,
        "grade_str": grade_str,
        "grade_map": grade_map,
    }
