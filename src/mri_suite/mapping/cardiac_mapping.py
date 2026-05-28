"""
Quantitative Cardiac MRI — T1, T2*, and ECV Mapping
=====================================================
Pixel-wise fitting for cardiac relaxometry and extracellular volume fraction.

Physics Models
--------------
  Model       | Equation
  ------------|------------------------------------------------------------
  MOLLI T1    | S(TI) = A - B·exp(-TI / T1*)
              |   T1_corrected = T1* · (B/A - 1)
  ShMOLLI T1  | Same model as MOLLI; full implementation would filter TI
              |   points where TI ≥ 3·T1* (approximated here with note)
  T2* GRE     | S(TE) = S0·exp(-TE · R2*)
              |   Log-linear regression; T2* = 1000 / R2* (ms)
  ECV         | ECV = (1 - Hct) · (ΔR1_myo / ΔR1_blood)
              |   ΔR1 = 1/T1_post - 1/T1_pre  (s⁻¹, T1 in ms → s internally)

Clinical Reference Ranges
-------------------------
  Parameter              | Normal range         | Abnormal threshold
  -----------------------|----------------------|----------------------
  Myocardium T1 @ 1.5T   | 950 – 1050 ms        | > 1050 ms elevated
  Myocardium T1 @ 3T     | 1050 – 1200 ms       | > 1200 ms elevated
  ECV (extracellular vol) | 0.22 – 0.28          | > 0.30 diffuse fibrosis
  T2* (iron/haemorrhage)  | > 20 ms (normal)     | < 10 ms severe iron

Quick start
-----------
    from mri_suite.mapping.cardiac_mapping import fit_molli_t1, fit_t2star, compute_ecv

    # MOLLI T1 map  (ir_image: ndarray shape (x, y, 1, n_ti))
    ti_ms = [100, 180, 300, 500, 800, 1200, 2000]
    out   = fit_molli_t1(ir_image, ti_ms, outdir="./out/")
    t1    = out["t1_map"]            # shape (x, y, 1)

    # T2* map
    te_ms = [1.2, 2.5, 5.0, 10.0, 20.0, 40.0]
    out   = fit_t2star(multi_echo_image, te_ms, outdir="./out/")
    t2s   = out["t2star_map"]

    # ECV
    out = compute_ecv(t1_pre_myo, t1_post_myo, t1_pre_blood, t1_post_blood,
                      hematocrit=0.45)
    ecv = out["ecv_map"]

    # AHA 16-segment bullseye
    from mri_suite.mapping.cardiac_mapping import segment_myocardium, aha_bullseye
    seg_vals = segment_myocardium(t1, segment_mask_dict)
    fig, ax  = aha_bullseye(seg_vals, title="MOLLI T1 (ms)")

References
----------
  Messroghli DR et al. (2004) Modified Look-Locker inversion recovery (MOLLI).
    JMRI 20(6):1087–1093.
  Piechnik SK et al. (2010) Shortened Modified Look-Locker Inversion recovery
    (ShMOLLI). J Cardiovasc Magn Reson 12:69.
  Moon JC et al. (2013) Myocardial T1 mapping and extracellular volume
    quantification. JACC Cardiovasc Imaging 6(10):1052–1062.
  Wood JC (2011) Magnetic resonance imaging measurement of iron overload.
    Curr Opin Hematol 14(3):183–190.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

# ============================================================================
# Public API
# ============================================================================

__all__ = [
    "fit_molli_t1",
    "fit_t2star",
    "compute_ecv",
    "segment_myocardium",
    "aha_bullseye",
    "CardiacResult",
    "AHA_SEGMENT_NAMES",
]


# ============================================================================
# AHA 16-segment model
# ============================================================================

#: Maps AHA segment index (1–16) to anatomical name.
#: Basal (1–6), Mid (7–12), Apical (13–16).
AHA_SEGMENT_NAMES: dict[int, str] = {
    1:  "basal_anterior",
    2:  "basal_anteroseptal",
    3:  "basal_inferoseptal",
    4:  "basal_inferior",
    5:  "basal_inferolateral",
    6:  "basal_anterolateral",
    7:  "mid_anterior",
    8:  "mid_anteroseptal",
    9:  "mid_inferoseptal",
    10: "mid_inferior",
    11: "mid_inferolateral",
    12: "mid_anterolateral",
    13: "apical_anterior",
    14: "apical_septal",
    15: "apical_inferior",
    16: "apical_lateral",
}


# ============================================================================
# CardiacResult dataclass
# ============================================================================

@dataclass
class CardiacResult:
    """Container for combined cardiac quantitative MRI outputs."""

    t1_map:    np.ndarray           # T1 (ms),   shape (x, y, z)
    t2star_map: np.ndarray          # T2* (ms),  shape (x, y, z)
    ecv_map:   np.ndarray           # ECV [0–1], shape (x, y, z)
    method:    str                  # e.g. "MOLLI" or "ShMOLLI"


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


# ============================================================================
# MOLLI forward model and pixel fitter
# ============================================================================

def _molli_func(ti: np.ndarray, A: float, B: float, t1_star: float) -> np.ndarray:
    """MOLLI signal model: S(TI) = A - B * exp(-TI / T1*)."""
    return A - B * np.exp(-ti / t1_star)


def _fit_molli_pixel(
    ti: np.ndarray,
    signal: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """
    Fit MOLLI model to one pixel.

    Returns
    -------
    t1_corrected, t1_star, A, B, fit_quality
        fit_quality is the residual RMS; 0.0 on failure.
    """
    s_max = float(np.max(np.abs(signal)))
    p0 = [s_max, 2.0 * s_max, 800.0]
    bounds = ([0.0, 0.0, 1.0], [np.inf, np.inf, np.inf])

    try:
        popt, _ = curve_fit(
            _molli_func, ti, signal,
            p0=p0, bounds=bounds, maxfev=5000,
        )
    except (RuntimeError, ValueError):
        return 0.0, 0.0, 0.0, 0.0, 0.0

    A, B, t1_star = popt

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = B / A if A > 0 else 0.0

    if ratio <= 1.0 or A <= 0:
        t1_corrected = 0.0
    else:
        t1_corrected = float(t1_star * (ratio - 1.0))

    residuals = signal - _molli_func(ti, *popt)
    fit_quality = float(np.sqrt(np.mean(residuals ** 2)))

    return t1_corrected, float(t1_star), float(A), float(B), fit_quality


# ============================================================================
# fit_molli_t1
# ============================================================================

def fit_molli_t1(
    ir_image: str | np.ndarray,
    ti_ms: list[float] | np.ndarray,
    mask: np.ndarray | None = None,
    outdir: str = "./",
    method: str = "MOLLI",
) -> dict:
    """Fit pixel-wise T1 map from MOLLI (or ShMOLLI) inversion-recovery data.

    Parameters
    ----------
    ir_image:
        Path to a 4-D NIfTI file *or* NumPy array, shape ``(x, y, z, n_ti)``.
    ti_ms:
        Inversion times in **milliseconds** (length ``n_ti``).
    mask:
        Binary foreground mask, shape ``(x, y, z)``.  ``None`` → fit all voxels.
    outdir:
        Directory for NIfTI output.  Pass ``""`` to suppress saving.
    method:
        ``"MOLLI"`` (default) or ``"ShMOLLI"``.  Both use the same 3-parameter
        fit.  A full ShMOLLI implementation would additionally filter TI points
        where TI >= 3·T1*; this is noted in the output ``method`` field.

    Returns
    -------
    dict with keys
        ``t1_map``         — Corrected T1 (ms), shape (x, y, z), clipped [0, 5000].
        ``t1star_map``     — Apparent T1* (ms), shape (x, y, z).
        ``A_map``          — Fitted parameter A (a.u.).
        ``B_map``          — Fitted parameter B (a.u.).
        ``fit_quality_map``— RMS residual of fit (lower = better).
        ``method``         — String label (``"MOLLI"`` or ``"ShMOLLI"``).
    """
    data = _load_image(ir_image)        # (x, y, z, n_ti)
    ti   = np.asarray(ti_ms, dtype=np.float64)

    if data.ndim == 3:
        data = data[..., np.newaxis]

    if data.shape[-1] != ti.size:
        raise ValueError(
            f"ti_ms length ({ti.size}) must match last dim of ir_image "
            f"({data.shape[-1]})."
        )

    x, y, z = data.shape[:3]
    t1_map         = np.zeros((x, y, z), dtype=np.float32)
    t1star_map     = np.zeros((x, y, z), dtype=np.float32)
    A_map          = np.zeros((x, y, z), dtype=np.float32)
    B_map          = np.zeros((x, y, z), dtype=np.float32)
    fit_quality_map = np.zeros((x, y, z), dtype=np.float32)

    if mask is None:
        mask = np.ones((x, y, z), dtype=bool)
    else:
        mask = mask.astype(bool)

    vox_coords = np.argwhere(mask)
    n_vox = len(vox_coords)
    logger.info("[%s] Fitting %d voxels …", method.upper(), n_vox)

    for cnt, (ix, iy, iz) in enumerate(vox_coords):
        if cnt % 50_000 == 0 and cnt > 0:
            logger.info("  %d / %d", cnt, n_vox)
        sig = data[ix, iy, iz, :].astype(np.float64)
        t1c, t1s, A, B, fq = _fit_molli_pixel(ti, sig)
        t1_map[ix, iy, iz]          = t1c
        t1star_map[ix, iy, iz]      = t1s
        A_map[ix, iy, iz]           = A
        B_map[ix, iy, iz]           = B
        fit_quality_map[ix, iy, iz] = fq

    t1_map = np.clip(t1_map, 0.0, 5000.0)
    t1_map[~mask] = 0.0

    _save_nifti(t1_map,          outdir, "molli_t1_map.nii.gz")
    _save_nifti(t1star_map,      outdir, "molli_t1star_map.nii.gz")
    _save_nifti(A_map,           outdir, "molli_A_map.nii.gz")
    _save_nifti(B_map,           outdir, "molli_B_map.nii.gz")
    _save_nifti(fit_quality_map, outdir, "molli_fit_quality_map.nii.gz")

    logger.info("[%s] Done. Outputs written to '%s'.", method.upper(), outdir)

    return {
        "t1_map":          t1_map,
        "t1star_map":      t1star_map,
        "A_map":           A_map,
        "B_map":           B_map,
        "fit_quality_map": fit_quality_map,
        "method":          method,
    }


# ============================================================================
# fit_t2star
# ============================================================================

def fit_t2star(
    multi_echo_image: str | np.ndarray,
    te_ms: list[float] | np.ndarray,
    mask: np.ndarray | None = None,
    outdir: str = "./",
) -> dict:
    """Fit T2* map from multi-echo GRE magnitude data via log-linear regression.

    Model: S(TE) = S0 · exp(-TE · R2*)
    Log-linear form: log S = log S0 - R2* · TE  (TE in seconds → R2* in s⁻¹)
    T2* (ms) = 1000 / R2* (s⁻¹)

    Parameters
    ----------
    multi_echo_image:
        Path to a 4-D NIfTI *or* NumPy array, shape ``(x, y, z, n_echoes)``.
    te_ms:
        Echo times in **milliseconds** (length ``n_echoes``).
    mask:
        Binary foreground mask, shape ``(x, y, z)``.  ``None`` → fit all voxels.
    outdir:
        Directory for NIfTI output.  Pass ``""`` to suppress saving.

    Returns
    -------
    dict with keys
        ``t2star_map`` — T2* in ms, shape (x, y, z), clipped [0, 500].
        ``r2star_map`` — R2* in s⁻¹, clipped [0, 2000].
        ``s0_map``     — Estimated signal at TE = 0.
    """
    data = _load_image(multi_echo_image)    # (x, y, z, n_echoes)
    te_s = np.asarray(te_ms, dtype=np.float64) / 1000.0    # ms → s
    n_echoes = te_s.size

    if data.ndim == 3:
        data = data[..., np.newaxis]

    if data.shape[-1] != n_echoes:
        raise ValueError(
            f"te_ms length ({n_echoes}) must match last dim of "
            f"multi_echo_image ({data.shape[-1]})."
        )

    x, y, z = data.shape[:3]
    t2star_map = np.zeros((x, y, z), dtype=np.float32)
    r2star_map = np.zeros((x, y, z), dtype=np.float32)
    s0_map     = np.zeros((x, y, z), dtype=np.float32)

    if mask is None:
        mask = np.ones((x, y, z), dtype=bool)
    else:
        mask = mask.astype(bool)

    # OLS design matrix: [1, -TE_1; 1, -TE_2; ...]
    # log S = intercept - R2* * TE
    A_mat = np.column_stack([np.ones(n_echoes), -te_s])   # (n_echoes, 2)
    A_pinv = np.linalg.pinv(A_mat)                        # (2, n_echoes)

    flat_data = data.reshape(-1, n_echoes)
    flat_mask = mask.ravel()
    vox_indices = np.where(flat_mask)[0]

    logger.info("[T2STAR] Fitting %d voxels …", len(vox_indices))

    for idx in vox_indices:
        sig = flat_data[idx].astype(np.float64)
        if not np.all(np.isfinite(sig)) or not np.all(sig > 0):
            continue

        log_sig = np.log(sig)
        coeffs  = A_pinv @ log_sig          # [log_S0, R2*]
        log_s0  = coeffs[0]
        r2s     = float(np.clip(coeffs[1], 0.0, 2000.0))

        with np.errstate(divide="ignore", invalid="ignore"):
            t2s = (1000.0 / r2s) if r2s > 0 else 0.0
        t2s = float(np.clip(t2s, 0.0, 500.0))

        i, j, k = np.unravel_index(idx, (x, y, z))
        t2star_map[i, j, k] = t2s
        r2star_map[i, j, k] = r2s
        s0_map[i, j, k]     = float(np.exp(log_s0))

    _save_nifti(t2star_map, outdir, "t2star_map.nii.gz")
    _save_nifti(r2star_map, outdir, "r2star_map.nii.gz")
    _save_nifti(s0_map,     outdir, "s0_map.nii.gz")

    logger.info("[T2STAR] Done. Outputs written to '%s'.", outdir)

    return {
        "t2star_map": t2star_map,
        "r2star_map": r2star_map,
        "s0_map":     s0_map,
    }


# ============================================================================
# compute_ecv
# ============================================================================

def compute_ecv(
    t1_pre_myo: np.ndarray,
    t1_post_myo: np.ndarray,
    t1_pre_blood: np.ndarray,
    t1_post_blood: np.ndarray,
    hematocrit: float = 0.45,
) -> dict:
    """Compute extracellular volume fraction (ECV) from pre/post-contrast T1.

    Formula
    -------
      ΔR1_myo   = 1/T1_post_myo   - 1/T1_pre_myo    (s⁻¹)
      ΔR1_blood = 1/T1_post_blood - 1/T1_pre_blood  (s⁻¹)
      ECV       = (1 - Hct) · ΔR1_myo / ΔR1_blood

    T1 inputs are in **milliseconds**; conversion to seconds is done internally.
    ECV is clipped to [0, 0.8].

    Parameters
    ----------
    t1_pre_myo:
        Pre-contrast myocardial T1 map (ms), shape (x, y, z).
    t1_post_myo:
        Post-contrast myocardial T1 map (ms), shape (x, y, z).
    t1_pre_blood:
        Pre-contrast blood-pool T1 map (ms), shape (x, y, z).
        May be a scalar array (single LV blood-pool value broadcast to the
        myocardial mask) or the same shape as *t1_pre_myo*.
    t1_post_blood:
        Post-contrast blood-pool T1 map (ms).
    hematocrit:
        Haematocrit fraction [0, 1] (default 0.45).

    Returns
    -------
    dict with keys
        ``ecv_map``       — ECV [0, 0.8], shape matching inputs.
        ``delta_r1_myo``  — ΔR1 myocardium (s⁻¹).
        ``delta_r1_blood``— ΔR1 blood pool (s⁻¹).
    """
    t1_pre_myo    = np.asarray(t1_pre_myo,    dtype=np.float64)
    t1_post_myo   = np.asarray(t1_post_myo,   dtype=np.float64)
    t1_pre_blood  = np.asarray(t1_pre_blood,  dtype=np.float64)
    t1_post_blood = np.asarray(t1_post_blood, dtype=np.float64)

    # Convert ms → s
    with np.errstate(divide="ignore", invalid="ignore"):
        delta_r1_myo   = (1.0 / (t1_post_myo   / 1000.0)
                          - 1.0 / (t1_pre_myo   / 1000.0))
        delta_r1_blood = (1.0 / (t1_post_blood  / 1000.0)
                          - 1.0 / (t1_pre_blood  / 1000.0))

        ecv = (1.0 - hematocrit) * delta_r1_myo / delta_r1_blood

    # Replace non-finite values with 0.0 before clipping
    ecv = np.where(np.isfinite(ecv), ecv, 0.0)
    ecv = np.clip(ecv, 0.0, 0.8).astype(np.float32)

    return {
        "ecv_map":        ecv,
        "delta_r1_myo":   delta_r1_myo.astype(np.float32),
        "delta_r1_blood": delta_r1_blood.astype(np.float32),
    }


# ============================================================================
# segment_myocardium
# ============================================================================

def segment_myocardium(
    t1_map: np.ndarray,
    segment_mask_dict: dict[int, np.ndarray],
) -> dict[int, float]:
    """Compute mean T1 per AHA 16-segment.

    Parameters
    ----------
    t1_map:
        T1 map in ms, any shape.
    segment_mask_dict:
        Maps AHA segment index (int, 1–16) to a boolean array of the same
        shape as *t1_map*.

    Returns
    -------
    dict mapping segment index → mean T1 value (ms).
    Empty or all-False masks return ``float("nan")``.
    """
    result: dict[int, float] = {}
    for seg_idx, seg_mask in segment_mask_dict.items():
        seg_mask = np.asarray(seg_mask, dtype=bool)
        voxels = t1_map[seg_mask]
        if voxels.size == 0:
            result[seg_idx] = float("nan")
        else:
            result[seg_idx] = float(np.mean(voxels))
    return result


# ============================================================================
# aha_bullseye
# ============================================================================

def aha_bullseye(
    segment_values: dict[int, float],
    ax: plt.Axes | None = None,
    cmap: str = "RdYlGn_r",
    title: str = "",
) -> tuple[plt.Figure, plt.Axes]:
    """Draw an AHA 16-segment bullseye plot on a polar axis.

    The 16 segments are arranged in three rings:
      Outer ring   — basal segments (1–6, 6 segments)
      Middle ring  — mid-cavity segments (7–12, 6 segments)
      Inner ring   — apical segments (13–16, 4 segments)

    Parameters
    ----------
    segment_values:
        Maps AHA segment index (1–16) to a scalar value (e.g. mean T1 ms).
        Missing segments are shown as NaN (grey).
    ax:
        Existing matplotlib polar Axes.  If ``None``, a new figure is created.
    cmap:
        Colormap name (default ``"RdYlGn_r"``).
    title:
        Figure title string.

    Returns
    -------
    (fig, ax) — matplotlib Figure and Axes objects.
    """
    # Collect all finite values for colormap normalisation
    vals_all = [v for v in segment_values.values()
                if np.isfinite(v)]
    vmin = float(np.min(vals_all)) if vals_all else 0.0
    vmax = float(np.max(vals_all)) if vals_all else 1.0
    if vmin == vmax:
        vmax = vmin + 1.0

    colormap = plt.get_cmap(cmap)

    if ax is None:
        fig, ax = plt.subplots(subplot_kw={"projection": "polar"},
                               figsize=(6, 6))
    else:
        fig = ax.figure

    # Ring layout: (segment_indices, radial_inner, radial_outer)
    rings = [
        (list(range(1, 7)),   0.67, 1.00),   # basal   (6 segs)
        (list(range(7, 13)),  0.33, 0.67),   # mid     (6 segs)
        (list(range(13, 17)), 0.00, 0.33),   # apical  (4 segs)
    ]

    for seg_indices, r_inner, r_outer in rings:
        n = len(seg_indices)
        seg_width = 2.0 * np.pi / n
        for k, seg_idx in enumerate(seg_indices):
            theta_start = k * seg_width - np.pi / 2.0
            theta_end   = theta_start + seg_width

            val = segment_values.get(seg_idx, float("nan"))
            if np.isfinite(val):
                norm_val = (val - vmin) / (vmax - vmin)
                color = colormap(float(np.clip(norm_val, 0.0, 1.0)))
            else:
                color = (0.8, 0.8, 0.8, 1.0)   # grey for missing

            # Filled wedge using bar
            theta_mid = (theta_start + theta_end) / 2.0
            ax.bar(
                x=theta_mid,
                height=r_outer - r_inner,
                width=seg_width,
                bottom=r_inner,
                color=color,
                edgecolor="white",
                linewidth=0.8,
                align="center",
            )

            # Segment label
            r_label = (r_inner + r_outer) / 2.0
            ax.text(
                theta_mid, r_label,
                str(seg_idx),
                ha="center", va="center",
                fontsize=7, color="black",
            )

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_yticklabels([])
    ax.set_xticklabels([])
    ax.grid(False)
    ax.spines["polar"].set_visible(False)

    if title:
        ax.set_title(title, pad=10)

    # Colorbar
    sm = plt.cm.ScalarMappable(
        cmap=colormap,
        norm=plt.Normalize(vmin=vmin, vmax=vmax),
    )
    sm.set_array([])
    fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.08)

    return fig, ax
