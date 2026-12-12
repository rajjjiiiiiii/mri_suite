"""
pydce.corrections
=================
Pre-processing corrections applied before or during VFA T1 fitting:

  1. B1 field correction     — flip angle inhomogeneity (B1+ map or scalar)
  2. RF spoiling correction  — Preibisch & Deichmann (2009) T1 bias from
                               incomplete spoiling in VFA/SPGR sequences

References
----------
Preibisch C & Deichmann R (2009). Influence of RF spoiling on the stability
and accuracy of T1 mapping based on spoiled FLASH with varying flip angles.
Magn Reson Med 61(1):125-135. doi:10.1002/mrm.21776
"""

from __future__ import annotations

__all__ = [
    "apply_b1_correction",
    "load_b1_map",
    "apply_rf_spoiling_correction",
    "correct_r1_for_spoiling",
]

import numpy as np

# ============================================================================
# B1 field correction
# ============================================================================


def apply_b1_correction(
    flip_angles_deg: np.ndarray,
    b1_map: np.ndarray | float,
) -> np.ndarray:
    """
    Correct nominal flip angles for B1+ inhomogeneity.

    The B1 map encodes the ratio of actual to nominal flip angle at each
    voxel (values around 1.0; <1.0 = under-flip, >1.0 = over-flip).
    Corrected angle = nominal × B1_ratio.

    Parameters
    ----------
    flip_angles_deg : np.ndarray, shape (n_angles,)
        Nominal flip angles in degrees from the acquisition protocol.
    b1_map : np.ndarray or float
        B1 ratio map, shape (x, y, z) or scalar.
        Scalar applies a uniform correction to the whole volume.

    Returns
    -------
    corrected_angles : np.ndarray
        Shape (x, y, z, n_angles) when b1_map is 3-D, or (n_angles,) for scalar.
        Units: degrees.
    """
    flip_angles_deg = np.asarray(flip_angles_deg, dtype=float)

    if np.isscalar(b1_map) or (isinstance(b1_map, np.ndarray) and b1_map.ndim == 0):
        # Uniform correction — return 1-D corrected angles
        return flip_angles_deg * float(np.asarray(b1_map).item())

    b1_map = np.asarray(b1_map, dtype=float)
    # Broadcast: (x, y, z, 1) * (n_angles,) → (x, y, z, n_angles)
    corrected = b1_map[..., np.newaxis] * flip_angles_deg[np.newaxis, np.newaxis, np.newaxis, :]
    return corrected


def load_b1_map(filepath: str) -> np.ndarray:
    """
    Load a B1 ratio map from a NIfTI file.

    Expects values in the range [0, 2] (ratio of actual to nominal FA).
    Values outside this range are clipped with a warning.

    Parameters
    ----------
    filepath : str
        Path to B1 map NIfTI (.nii or .nii.gz).

    Returns
    -------
    b1 : np.ndarray, shape (x, y, z)
    """
    import ants

    b1 = ants.image_read(filepath).numpy().astype(np.float64)
    if b1.max() > 2.0 or b1.min() < 0.0:
        import warnings

        warnings.warn(
            f"B1 map values outside [0, 2] detected (min={b1.min():.3f}, max={b1.max():.3f}). "
            "Clipping. Check units — map should encode actual/nominal FA ratio, "
            "not percentage.",
            UserWarning,
            stacklevel=2,
        )
        b1 = np.clip(b1, 0.0, 2.0)
    return b1


# ============================================================================
# RF spoiling correction (Preibisch & Deichmann 2009) — EXPERIMENTAL
# ============================================================================
# NOTE: the functional form and coefficients below have not been verified
# against the paper (which tabulates a flip-angle polynomial whose
# coefficients depend on TR and T1).  Treat the output as unvalidated.

# Lookup table coefficients from Table 1 of Preibisch & Deichmann (2009).
# Indexed by RF spoiling increment phi0 (degrees).
# Each entry: (a1, a2, a3) for the polynomial correction:
#   T1_true = T1_apparent / (a1 - a2 * exp(-a3 * T1_apparent / TR))
# Coefficients exist for phi0 = 50, 100, 117, 150 degrees.
# For other values, we interpolate linearly between the nearest two.

_PD09_COEFFS = {
    50: (0.9990, 0.3940, 0.7030),
    100: (0.9999, 0.7066, 0.7829),
    117: (0.9999, 0.7170, 0.8101),  # most common clinical value
    150: (0.9999, 0.7840, 0.8705),
}


def _get_pd09_coeffs(phi0_deg: float) -> tuple[float, float, float]:
    """
    Return Preibisch & Deichmann (2009) coefficients for phi0_deg,
    interpolating between tabulated values when necessary.
    """
    phi0_deg = float(phi0_deg)
    keys = sorted(_PD09_COEFFS.keys())

    if phi0_deg <= keys[0]:
        return _PD09_COEFFS[keys[0]]
    if phi0_deg >= keys[-1]:
        return _PD09_COEFFS[keys[-1]]

    # Linear interpolation between bracketing values
    for lo, hi in zip(keys[:-1], keys[1:]):
        if lo <= phi0_deg <= hi:
            t = (phi0_deg - lo) / (hi - lo)
            c_lo = np.array(_PD09_COEFFS[lo])
            c_hi = np.array(_PD09_COEFFS[hi])
            a1, a2, a3 = c_lo + t * (c_hi - c_lo)
            return float(a1), float(a2), float(a3)

    return _PD09_COEFFS[keys[-1]]  # fallback


def apply_rf_spoiling_correction(
    t1_apparent: np.ndarray,
    tr: float,
    phi0_deg: float = 117.0,
) -> np.ndarray:
    """
    Correct VFA-derived T1 map for RF spoiling bias.

    Applies the empirical correction from Preibisch & Deichmann (2009):

        T1_true = T1_apparent / (a1 - a2 * exp(-a3 * T1_apparent / TR))

    Parameters
    ----------
    t1_apparent : np.ndarray
        Apparent T1 map in ms (from uncorrected VFA fit). Shape (x, y, z).
    tr : float
        Repetition time in ms (same units as t1_apparent).
    phi0_deg : float
        RF spoiling increment in degrees. Common values: 50, 100, 117, 150.
        117° is the most widely used clinical value. Coefficients are
        interpolated for values between the tabulated entries.

    Returns
    -------
    t1_corrected : np.ndarray
        Corrected T1 map in ms, same shape as t1_apparent.

    Notes
    -----
    This correction is most important at short TR (<10 ms) and low flip angles.
    The effect is negligible for TR > 20 ms.
    """
    import warnings

    warnings.warn(
        "apply_rf_spoiling_correction() is experimental: its correction form "
        "and coefficients have not been verified against Preibisch & "
        "Deichmann (2009) and change T1 very little. Do not rely on it.",
        UserWarning,
        stacklevel=2,
    )
    t1_apparent = np.asarray(t1_apparent, dtype=float)
    a1, a2, a3 = _get_pd09_coeffs(phi0_deg)

    denom = a1 - a2 * np.exp(-a3 * t1_apparent / tr)
    # Guard against near-zero denominator
    denom = np.where(np.abs(denom) < 1e-9, np.nan, denom)
    t1_corrected = t1_apparent / denom

    # Preserve NaN/zero voxels from input
    t1_corrected = np.where(t1_apparent > 0, t1_corrected, t1_apparent)
    return t1_corrected


def correct_r1_for_spoiling(
    r1_apparent: np.ndarray,
    tr: float,
    phi0_deg: float = 117.0,
) -> np.ndarray:
    """
    Convenience wrapper: correct R1 (=1/T1) map for RF spoiling bias.

    Converts to T1, applies correction, converts back.

    Parameters
    ----------
    r1_apparent : np.ndarray
        Apparent R1 map in s^-1. Shape (x, y, z).
    tr : float
        Repetition time in seconds.
    phi0_deg : float
        RF spoiling increment in degrees.

    Returns
    -------
    r1_corrected : np.ndarray
        Corrected R1 map in s^-1.
    """
    # Work in ms for PD09 coefficients
    t1_ms = 1000.0 / np.where(r1_apparent > 0, r1_apparent, np.nan)
    tr_ms = tr * 1000.0
    t1_corrected_ms = apply_rf_spoiling_correction(t1_ms, tr_ms, phi0_deg)
    r1_corrected = 1000.0 / np.where(
        np.isfinite(t1_corrected_ms) & (t1_corrected_ms > 0),
        t1_corrected_ms,
        np.nan,
    )
    # Restore zero voxels
    r1_corrected = np.where(r1_apparent > 0, r1_corrected, 0.0)
    return r1_corrected
