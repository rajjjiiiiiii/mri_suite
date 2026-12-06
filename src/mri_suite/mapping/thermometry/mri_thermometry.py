"""
MRI Thermometry — PRF-shift and T1-based
=========================================
Non-invasive temperature mapping from MRI phase and T1 relaxation data,
with cumulative thermal dose (CEM43) computation.

Physics background
------------------
**PRF-shift thermometry** exploits the linear dependence of the water
proton resonance frequency (PRF) on temperature.  The bulk-water hydrogen
bond network weakens with rising temperature, reducing the local magnetic
shielding and shifting the resonant frequency downward at:

    α = −0.01 ppm / °C

The frequency shift manifests as a phase change in a gradient-echo image:

    ΔT = Δφ / (α · γ · B0 · TE · 2π)

where γ = 42.577 MHz/T is the proton gyromagnetic ratio.

**T1-based thermometry** relies on the fact that T1 relaxation time
increases approximately linearly with temperature in fat-free tissue
(e.g. muscle, tumour):

    ΔT = (T1(t) − T1_ref) / (dT1/dT),   dT1/dT ≈ 1.4 ms/°C

**Referenceless correction** subtracts a slowly-varying drift estimated
from a background region assumed to remain at baseline temperature.

**Thermal dose** is quantified by the Cumulative Equivalent Minutes at
43 °C (CEM43, Sapareto & Dewey 1984):

    CEM43 = Σ R^(43 − T(t)) · Δt/60

with R = 0.25 for T < 43 °C and R = 0.5 for T ≥ 43 °C (each 1 °C above
43 °C halves the time needed for the same effect; each 1 °C below 43 °C
quadruples it).  The conventional lethal threshold is CEM43 ≥ 240 min.

References
----------
Ishihara Y et al. (1995). A precise and fast temperature mapping using
water proton chemical shift. Magn Reson Med 34(6):814-23.

De Poorter J (1995). Noninvasive MRI thermometry with the proton
resonance frequency method: study of susceptibility effects. Magn Reson
Med 34(3):359-67.

Sapareto SA, Dewey WC (1984). Thermal dose determination in cancer
therapy. Int J Radiat Oncol Biol Phys 10(6):787-800.

Quesson B et al. (2000). Magnetic resonance temperature imaging for
guidance of thermotherapy. J Magn Reson Imaging 12(4):525-33.

Quick start
-----------
    import numpy as np
    from mri_suite.mapping.thermometry.mri_thermometry import (
        compute_prf_temperature,
        compute_t1_temperature,
        apply_referenceless_correction,
        compute_thermal_dose,
        ThermometryResult,
    )

    # Synthetic 3-D phase series (10x10x5, 8 timepoints)
    rng = np.random.default_rng(0)
    phase_ref  = rng.uniform(-np.pi, np.pi, (10, 10, 5))
    phase_ser  = phase_ref[..., np.newaxis] + rng.normal(0, 0.05, (10, 10, 5, 8))

    out = compute_prf_temperature(phase_ser, phase_ref, te_s=0.020, b0_T=3.0)
    print(out["delta_temperature"].shape)   # (10, 10, 5, 8)
"""


from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mri_suite.core.io import image_geometry, save_nifti

logger = logging.getLogger(__name__)

# ============================================================================
# Public API
# ============================================================================
__all__ = [
    "compute_prf_temperature",
    "compute_t1_temperature",
    "apply_referenceless_correction",
    "compute_thermal_dose",
    "ThermometryResult",
]

# Proton gyromagnetic ratio (Hz/T)
_GAMMA_H_HZ_T: float = 42.577e6


# ============================================================================
# I/O helpers
# ============================================================================

def _load_image(path: str) -> np.ndarray:
    """Load a NIfTI image via ANTs and return a float32 numpy array."""
    import ants  # lazy import — only required when loading from disk
    return ants.image_read(str(path)).numpy().astype(np.float32)


def _save_nifti(array: np.ndarray, fname: str, outdir: str, geometry=None) -> None:
    """Save *array* as *fname* in *outdir* with *geometry* (no-op when outdir is empty)."""
    if not outdir:
        return
    save_nifti(array, Path(outdir) / fname, geometry=geometry)
    logger.debug("Saved %s to %s", fname, outdir)


# ============================================================================
# Dataclass
# ============================================================================

@dataclass
class ThermometryResult:
    """Container for a thermometry pipeline result.

    Attributes
    ----------
    delta_temperature : np.ndarray
        Temperature change map (°C).
    method : str
        Thermometry method: ``"prf"`` or ``"t1"``.
    b0_T : float or None
        Static field strength in Tesla (PRF only).
    cem43 : np.ndarray or None
        CEM43 thermal-dose map (minutes) when available.
    """

    delta_temperature: np.ndarray
    method: str                       # "prf" or "t1"
    b0_T: float | None = None
    cem43: np.ndarray | None = None


# ============================================================================
# PRF-shift thermometry
# ============================================================================

def compute_prf_temperature(
    phase_series: np.ndarray,
    phase_reference: np.ndarray,
    te_s: float,
    b0_T: float,
    mask: np.ndarray | None = None,
    alpha_ppm_per_C: float = -0.01,
    outdir: str = "",
    geometry: Any = None,
) -> dict:
    """
    Compute temperature change maps from PRF-shift thermometry.

    Uses the linear relationship between the water proton resonance
    frequency shift and temperature:

        ΔT = Δφ / (α · γ · B0 · TE · 2π)

    Parameters
    ----------
    phase_series : np.ndarray
        Acquired phase images with shape (x, y, z, n_timepoints) **or**
        (x, y, z) for a single timepoint.
    phase_reference : np.ndarray
        Baseline phase map with spatial shape (x, y, z).
    te_s : float
        Echo time in seconds.
    b0_T : float
        Static field strength in Tesla.
    mask : np.ndarray or None
        Boolean (x, y, z) mask.  Voxels outside the mask are zeroed.
        If ``None``, all voxels are processed.
    alpha_ppm_per_C : float
        PRF temperature sensitivity coefficient (ppm/°C).
        Default −0.01 ppm/°C for water.
    outdir : str
        Output directory for NIfTI files.  No files are written when
        the string is empty (default).

    geometry : str, ImageGeometry or None
        Geometry for saved maps: a reference NIfTI path (e.g. the
        source image) or an ImageGeometry.  Without it maps are written
        with 1 mm isotropic voxels at the origin.
    Returns
    -------
    dict
        ``delta_temperature`` — (°C) same shape as *phase_series*.
        ``delta_phase``       — (radians) same shape as *phase_series*.
        ``te_s``              — echo time (seconds).
        ``b0_T``              — field strength (Tesla).
    """
    _geom = image_geometry(geometry)
    phase_series   = np.asarray(phase_series,   dtype=np.float64)
    phase_reference = np.asarray(phase_reference, dtype=np.float64)

    spatial_shape = phase_reference.shape
    if phase_series.shape[:3] != spatial_shape:
        raise ValueError(
            f"phase_series spatial dims {phase_series.shape[:3]} do not match "
            f"phase_reference shape {spatial_shape}."
        )

    if te_s <= 0:
        raise ValueError(f"te_s must be positive; got {te_s}.")
    if b0_T <= 0:
        raise ValueError(f"b0_T must be positive; got {b0_T}.")

    # Build mask
    if mask is None:
        mask = np.ones(spatial_shape, dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != spatial_shape:
            raise ValueError(
                f"mask shape {mask.shape} does not match spatial dims {spatial_shape}."
            )

    # Phase difference: Δφ = φ(t) − φ_ref, wrapped to [-π, π]
    if phase_series.ndim == 3:
        delta_phi = phase_series - phase_reference
    else:
        delta_phi = phase_series - phase_reference[..., np.newaxis]

    delta_phi = np.angle(np.exp(1j * delta_phi))  # wrap to [-π, π]

    # Denominator: α · γ · B0 · TE · 2π   (units: rad · Hz/T · T · s = rad)
    denominator = (
        alpha_ppm_per_C * 1e-6          # ppm → dimensionless
        * _GAMMA_H_HZ_T                 # Hz/T
        * b0_T                          # T
        * te_s                          # s
        * 2.0 * np.pi                   # rad
    )

    delta_T = delta_phi / denominator  # °C

    # Apply mask (broadcast over time axis if present)
    if delta_T.ndim == 3:
        delta_T[~mask]   = 0.0
        delta_phi[~mask] = 0.0
    else:
        delta_T[~mask, :]   = 0.0
        delta_phi[~mask, :] = 0.0

    delta_T   = delta_T.astype(np.float32)
    delta_phi = delta_phi.astype(np.float32)

    logger.info(
        "PRF thermometry: TE=%.3f s, B0=%.1f T; mean |ΔT|=%.3f °C.",
        te_s, b0_T,
        float(np.mean(np.abs(delta_T[mask]))),
    )

    _save_nifti(delta_T if delta_T.ndim == 3 else delta_T[..., 0],
                "prf_delta_temperature.nii.gz", outdir, geometry=_geom)

    return {
        "delta_temperature": delta_T,
        "delta_phase":       delta_phi,
        "te_s":              te_s,
        "b0_T":              b0_T,
    }


# ============================================================================
# T1-based thermometry
# ============================================================================

def compute_t1_temperature(
    t1_series: np.ndarray,
    t1_reference: np.ndarray,
    mask: np.ndarray | None = None,
    dt1_dt_ms_per_C: float = 1.4,
    outdir: str = "",
    geometry: Any = None,
) -> dict:
    """
    Compute temperature change maps from T1 relaxation time series.

    Uses the approximately linear dependence of T1 on temperature in
    fat-free tissue:

        ΔT = (T1(t) − T1_ref) / (dT1/dT)

    Parameters
    ----------
    t1_series : np.ndarray
        T1 maps in milliseconds with shape (x, y, z, n_timepoints) **or**
        (x, y, z) for a single timepoint.
    t1_reference : np.ndarray
        Baseline T1 map (ms) with spatial shape (x, y, z).
    mask : np.ndarray or None
        Boolean (x, y, z) mask.  Voxels outside the mask are zeroed.
    dt1_dt_ms_per_C : float
        T1-temperature slope in ms/°C.  Default 1.4 ms/°C (muscle).
    outdir : str
        Output directory for NIfTI files.  No files are written when
        the string is empty (default).

    geometry : str, ImageGeometry or None
        Geometry for saved maps: a reference NIfTI path (e.g. the
        source image) or an ImageGeometry.  Without it maps are written
        with 1 mm isotropic voxels at the origin.
    Returns
    -------
    dict
        ``delta_temperature`` — (°C) same shape as *t1_series*.
        ``delta_t1_ms``       — (ms) T1 change map, same shape as *t1_series*.
    """
    _geom = image_geometry(geometry)
    t1_series    = np.asarray(t1_series,    dtype=np.float64)
    t1_reference = np.asarray(t1_reference, dtype=np.float64)

    spatial_shape = t1_reference.shape
    if t1_series.shape[:3] != spatial_shape:
        raise ValueError(
            f"t1_series spatial dims {t1_series.shape[:3]} do not match "
            f"t1_reference shape {spatial_shape}."
        )

    if dt1_dt_ms_per_C == 0:
        raise ValueError("dt1_dt_ms_per_C must be non-zero.")

    # Mask
    if mask is None:
        mask = np.ones(spatial_shape, dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != spatial_shape:
            raise ValueError(
                f"mask shape {mask.shape} does not match spatial dims {spatial_shape}."
            )

    # ΔT1 = T1(t) − T1_ref
    if t1_series.ndim == 3:
        delta_t1 = t1_series - t1_reference
    else:
        delta_t1 = t1_series - t1_reference[..., np.newaxis]

    delta_T = delta_t1 / dt1_dt_ms_per_C  # °C

    # Apply mask
    if delta_T.ndim == 3:
        delta_T[~mask]  = 0.0
        delta_t1[~mask] = 0.0
    else:
        delta_T[~mask, :]  = 0.0
        delta_t1[~mask, :] = 0.0

    delta_T  = delta_T.astype(np.float32)
    delta_t1 = delta_t1.astype(np.float32)

    logger.info(
        "T1 thermometry: dT1/dT=%.2f ms/°C; mean |ΔT|=%.3f °C.",
        dt1_dt_ms_per_C,
        float(np.mean(np.abs(delta_T[mask]))),
    )

    _save_nifti(delta_T if delta_T.ndim == 3 else delta_T[..., 0],
                "t1_delta_temperature.nii.gz", outdir, geometry=_geom)

    return {
        "delta_temperature": delta_T,
        "delta_t1_ms":       delta_t1,
    }


# ============================================================================
# Referenceless drift correction
# ============================================================================

def apply_referenceless_correction(
    delta_temperature: np.ndarray,
    background_mask: np.ndarray,
) -> dict:
    """
    Remove scanner drift by subtracting the mean temperature in a
    background ROI assumed to remain at baseline (ΔT = 0 °C).

    Parameters
    ----------
    delta_temperature : np.ndarray
        Temperature change map (°C) with shape (x, y, z).
    background_mask : np.ndarray
        Boolean (x, y, z) mask selecting background voxels that should
        remain at 0 °C throughout heating.  Must contain at least one
        True voxel.

    Returns
    -------
    dict
        ``corrected_temperature`` — (°C) drift-corrected map, same shape.
        ``drift_correction_C``    — scalar drift value subtracted (°C).
    """
    delta_temperature = np.asarray(delta_temperature, dtype=np.float64)
    background_mask   = np.asarray(background_mask,   dtype=bool)

    if delta_temperature.shape != background_mask.shape:
        raise ValueError(
            f"delta_temperature shape {delta_temperature.shape} does not match "
            f"background_mask shape {background_mask.shape}."
        )

    if not background_mask.any():
        raise ValueError("background_mask contains no True voxels.")

    drift_C = float(np.mean(delta_temperature[background_mask]))
    corrected = (delta_temperature - drift_C).astype(np.float32)

    logger.info(
        "Referenceless correction: drift = %.4f °C subtracted.", drift_C
    )

    return {
        "corrected_temperature": corrected,
        "drift_correction_C":    drift_C,
    }


# ============================================================================
# Thermal dose — CEM43
# ============================================================================

def compute_thermal_dose(
    temperature_series: np.ndarray,
    dt_s: float,
    mask: np.ndarray | None = None,
) -> dict:
    """
    Compute the cumulative thermal dose (CEM43) from an absolute
    temperature time series.

    The Sapareto–Dewey CEM43 metric integrates the thermal effect over
    time, normalised to equivalent minutes at 43 °C:

        CEM43 = Σ_t  R^(43 − T(t)) · Δt / 60

    where R = 0.25 for T < 43 °C and R = 0.5 for T ≥ 43 °C
    (Sapareto & Dewey 1984, Int J Radiat Oncol Biol Phys 10(6):787-800).
    Hence 1 min at 44 °C ≡ 2 min, and 4 min at 42 °C ≡ 1 min, at 43 °C.

    The conventional tissue-damage threshold is CEM43 ≥ 240 min.

    Parameters
    ----------
    temperature_series : np.ndarray
        Absolute temperature (°C) with shape (x, y, z, n_timepoints).
    dt_s : float
        Time step between consecutive frames in seconds.
    mask : np.ndarray or None
        Boolean (x, y, z) mask.  Voxels outside are zeroed.

    Returns
    -------
    dict
        ``cem43``       — (minutes) cumulative thermal dose, shape (x, y, z).
        ``lethal_mask`` — bool array (x, y, z), True where CEM43 ≥ 240 min.
        ``max_cem43``   — float, maximum CEM43 value across the volume.
    """
    temperature_series = np.asarray(temperature_series, dtype=np.float64)

    if temperature_series.ndim != 4:
        raise ValueError(
            f"temperature_series must be 4-D (x, y, z, n_timepoints); "
            f"got shape {temperature_series.shape}."
        )

    if dt_s <= 0:
        raise ValueError(f"dt_s must be positive; got {dt_s}.")

    spatial_shape = temperature_series.shape[:3]

    if mask is None:
        mask = np.ones(spatial_shape, dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != spatial_shape:
            raise ValueError(
                f"mask shape {mask.shape} does not match spatial dims {spatial_shape}."
            )

    # Sapareto & Dewey (1984): R = 0.25 below 43 °C, 0.5 at/above 43 °C
    R = np.where(temperature_series < 43.0, 0.25, 0.5)

    # CEM43 contribution per timestep: R^(43-T) * dt/60
    exponents        = 43.0 - temperature_series
    contributions    = np.power(R, exponents) * (dt_s / 60.0)  # minutes

    # Sum over time axis
    cem43 = contributions.sum(axis=3).astype(np.float32)

    # Apply mask
    cem43[~mask] = 0.0

    lethal_mask = cem43 >= 240.0
    max_cem43   = float(np.max(cem43[mask])) if mask.any() else 0.0

    logger.info(
        "CEM43 computed; max = %.2f min; lethal voxels = %d.",
        max_cem43, int(lethal_mask.sum()),
    )

    return {
        "cem43":        cem43,
        "lethal_mask":  lethal_mask,
        "max_cem43":    max_cem43,
    }
