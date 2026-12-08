"""
pydce.qc
========
Quality control checks and physiological annotation for DCE-MRI.

Functions
---------
check_frame_duration       Warn when temporal resolution is too coarse for
                           reliable Ktrans or IDIF extraction.
check_t1_map               Flag T1 map voxels outside a physiological range
                           before concentration conversion.
recirculation_index        Detect second-pass recirculation in the AIF curve.
annotate_exchange_regime   Classify voxels as flow-limited vs permeability-
                           limited and estimate PS when flow rate is known.
erode_roi_mask             Morphologically erode an ROI to exclude partial-
                           volume boundary voxels.
"""

from __future__ import annotations

__all__ = [
    "check_frame_duration",
    "check_t1_map",
    "recirculation_index",
    "annotate_exchange_regime",
    "erode_roi_mask",
]


import warnings

import numpy as np
from scipy.ndimage import binary_erosion

# ============================================================================
# Temporal resolution warning
# ============================================================================

# Minimum recommended frame duration (seconds) for reliable fitting.
# Ktrans mapping: 5 s is the QIBA-recommended minimum.
# IDIF extraction from a large vessel: 2 s is preferred to capture the
# first-pass bolus shape without aliasing.
_KTRANS_MIN_FRAME_S = 5.0
_IDIF_MIN_FRAME_S   = 2.0


def check_frame_duration(
    frame_duration_s: float,
    idif_enabled: bool = False,
) -> None:
    """
    Warn when DCE temporal resolution is likely insufficient.

    Issues a UserWarning (not an exception) so the analysis can still run,
    but the user is alerted that results may be unreliable.

    Parameters
    ----------
    frame_duration_s : float
        Inter-frame interval in seconds.
    idif_enabled : bool
        If True, also check against the stricter IDIF threshold (2 s).
        If False, only check against the Ktrans threshold (5 s).
    """
    if idif_enabled and frame_duration_s > _IDIF_MIN_FRAME_S:
        warnings.warn(
            f'Frame duration is {frame_duration_s:.1f} s.  IDIF extraction from a large vessel '
            f'requires ≤{_IDIF_MIN_FRAME_S:.0f} s temporal resolution to capture the bolus shape '
            'without aliasing.  Consider using a population AIF instead, or '
            're-acquire with faster temporal sampling.',
            UserWarning,
            stacklevel=3,
        )
    elif frame_duration_s > _KTRANS_MIN_FRAME_S:
        warnings.warn(
            f'Frame duration is {frame_duration_s:.1f} s, which exceeds the QIBA-recommended '
            f'minimum of {_KTRANS_MIN_FRAME_S:.0f} s for reliable Ktrans mapping.  Fitted Ktrans '
            'values may be unstable, particularly for fast-enhancing tissue.',
            UserWarning,
            stacklevel=3,
        )


# ============================================================================
# T1 map quality control
# ============================================================================

def check_t1_map(
    t1_ms: np.ndarray,
    t1_min_ms: float = 100.0,
    t1_max_ms: float = 5000.0,
    label: str = 'T1',
) -> np.ndarray:
    """
    Flag T1 map voxels with physiologically implausible values.

    Values outside [t1_min_ms, t1_max_ms] almost always indicate a fitting
    artifact rather than real tissue:
    - T1 < 100 ms in brain: fat or strong B0 inhomogeneity artifact.
    - T1 > 5000 ms: free water (CSF), extreme noise, or diverged VFA fit.

    A UserWarning is issued if more than 5 % of non-zero voxels are flagged,
    suggesting a systematic problem (e.g. wrong TR units, missing B1 map).

    Parameters
    ----------
    t1_ms : np.ndarray
        T1 map in milliseconds, any shape.
    t1_min_ms : float
        Lower physiological bound (ms).  Default 100 ms.
    t1_max_ms : float
        Upper physiological bound (ms).  Default 5000 ms.
    label : str
        Name used in the warning message.

    Returns
    -------
    qc_mask : np.ndarray of bool, same shape as t1_ms.
        True where the T1 value is outside the physiological range.
        Non-zero voxels only — background (zero) voxels are excluded.
    """
    non_bg   = t1_ms != 0
    too_low  = non_bg & (t1_ms < t1_min_ms)
    too_high = non_bg & (t1_ms > t1_max_ms)
    qc_mask  = too_low | too_high

    n_total   = int(non_bg.sum())
    n_flagged = int(qc_mask.sum())

    if n_total > 0:
        frac = n_flagged / n_total
        if frac > 0.05:
            warnings.warn(
                f'{frac * 100:.1f}% of {label} voxels have values outside the physiological range '
                f'[{t1_min_ms:.0f}, {t1_max_ms:.0f}] ms ({int(too_low.sum())} too low, {int(too_high.sum())} too high).  '
                'Check TR units, B1 map availability, and VFA acquisition quality.',
                UserWarning,
                stacklevel=2,
            )

    return qc_mask


# ============================================================================
# AIF recirculation index
# ============================================================================

def recirculation_index(
    cp: np.ndarray,
    t: np.ndarray,
    contrast_index: int,
    search_window_s: float = 60.0,
) -> dict:
    """
    Detect and characterise second-pass recirculation in the AIF.

    A second peak in Cp after the first-pass bolus indicates recirculation.
    If unmodelled, this biases Tofts Ktrans estimates (typically upward)
    because the model attributes the second-pass enhancement to EES uptake.

    Detection method: look for a local maximum in Cp in the window
    [t_peak + 5s, t_peak + search_window_s] with amplitude > 20 % of the
    first-pass peak.

    Parameters
    ----------
    cp : np.ndarray, shape (N,)
        Plasma concentration curve (mM).
    t : np.ndarray, shape (N,)
        Time vector in seconds.
    contrast_index : int
        Frame index of bolus arrival.
    search_window_s : float
        How far after the first-pass peak to search for recirculation (s).
        Default 60 s.

    Returns
    -------
    result : dict with keys:
        'detected'          bool  — True if recirculation peak found
        'first_peak_mM'     float — amplitude of first-pass peak (mM)
        'second_peak_mM'    float — amplitude of recirculation peak (mM); nan if not detected
        'second_peak_t_s'   float — time of recirculation peak (s); nan if not detected
        'recirculation_fraction' float — second_peak / first_peak; nan if not detected
    """
    post     = cp[contrast_index:]
    t_post   = t[contrast_index:]

    if post.size < 3:
        return {
            'detected': False,
            'first_peak_mM': float(np.nanmax(cp)),
            'second_peak_mM': np.nan,
            'second_peak_t_s': np.nan,
            'recirculation_fraction': np.nan,
        }

    # First-pass peak
    fp_idx     = int(np.argmax(post))
    fp_amp     = float(post[fp_idx])
    fp_t       = float(t_post[fp_idx])

    # Search window: 5 s after first peak up to search_window_s
    search_start_t = fp_t + 5.0
    search_end_t   = fp_t + search_window_s
    search_mask    = (t_post > search_start_t) & (t_post <= search_end_t)

    if search_mask.sum() < 3 or fp_amp <= 0:
        return {
            'detected': False,
            'first_peak_mM': fp_amp,
            'second_peak_mM': np.nan,
            'second_peak_t_s': np.nan,
            'recirculation_fraction': np.nan,
        }

    cp_search = post[search_mask]
    t_search  = t_post[search_mask]

    # Find local maximum in search window using sign change of gradient
    grad     = np.diff(cp_search)
    sign_chg = np.where((grad[:-1] > 0) & (grad[1:] <= 0))[0]

    detected        = False
    sp_amp          = np.nan
    sp_t            = np.nan
    recirc_fraction = np.nan

    if sign_chg.size > 0:
        # Pick the highest local max
        candidates = sign_chg + 1  # peak is one sample after sign change
        best       = candidates[np.argmax(cp_search[candidates])]
        sp_amp     = float(cp_search[best])
        sp_t       = float(t_search[best])

        # Threshold: only flag if second peak is > 20 % of first peak
        recirc_fraction = sp_amp / fp_amp
        if recirc_fraction > 0.20:
            detected = True
            warnings.warn(
                f'AIF recirculation detected: second-pass peak at t={sp_t:.0f} s '
                f'is {recirc_fraction:.0%} of the first-pass peak.  This may bias Ktrans '
                'estimates.  Consider fitting a bi-exponential AIF (fit_aif) '
                f'or truncating the acquisition at {fp_t + 5.0:.0f} s.',
                UserWarning,
                stacklevel=2,
            )

    return {
        'detected':              detected,
        'first_peak_mM':         fp_amp,
        'second_peak_mM':        sp_amp,
        'second_peak_t_s':       sp_t,
        'recirculation_fraction': recirc_fraction,
    }


# ============================================================================
# Exchange regime annotation
# ============================================================================

def annotate_exchange_regime(
    kt_map: np.ndarray,
    ve_map: np.ndarray,
    flow_rate_ml_min: float | None = None,
    voxel_volume_ml: float = 1e-3,
) -> dict:
    """
    Classify voxels by exchange regime and estimate PS when flow is known.

    Ktrans equals the true permeability-surface area product (PS) only in
    the permeability-limited regime (PS ≪ F), where the extraction fraction
    E is small.  In the flow-limited regime (PS ≫ F), E → 1, Ktrans → F
    (plasma flow) and underestimates PS.

    The Renkin-Crone model relates the three quantities:
        E  = 1 - exp(-PS / F)
        Kt = F * E  = F * (1 - exp(-PS / F))

    When flow_rate_ml_min is provided, this function inverts the model to
    recover an estimate of PS per voxel:
        PS = -F * ln(1 - Kt/F)     [only valid when Kt < F]

    Regime classification:
        Kt / F < 0.3   → permeability-limited (Ktrans ≈ PS, reliable)
        Kt / F > 0.7   → flow-limited  (Ktrans ≈ F, severely underestimates PS)
        0.3 ≤ Kt/F ≤ 0.7 → intermediate (Renkin-Crone correction recommended)

    Parameters
    ----------
    kt_map : np.ndarray, shape (x, y, z)
        Ktrans map in min⁻¹.
    ve_map : np.ndarray, shape (x, y, z)
        EES volume fraction map.
    flow_rate_ml_min : float or None
        Plasma flow F in mL/min/100 g tissue.  When provided, PS is
        estimated per voxel.  When None, PS estimation is skipped.
    voxel_volume_ml : float
        Voxel volume in mL, used to convert Kt (min⁻¹) to volumetric
        units for PS estimation.  Default 1e-3 mL (= 1 mm³).

    Returns
    -------
    dict with keys:
        'regime_map'   : (x,y,z) int8  0=background, 1=flow-limited,
                                        2=intermediate, 3=permeability-limited
        'ps_map'       : (x,y,z) float  PS estimate (min⁻¹); NaN where
                                         Kt >= F or flow_rate_ml_min is None
        'E_map'        : (x,y,z) float  Extraction fraction E = Kt/F
        'regime_counts': dict  voxel counts per regime
        'metadata'     : dict  scalar summary values and interpretation notes
    """
    kt  = np.asarray(kt_map,  dtype=float)
    roi = kt > 0  # non-background voxels

    # ── Extraction fraction and regime map ───────────────────────────────────
    regime_map = np.zeros(kt.shape, dtype=np.int8)
    E_map      = np.full(kt.shape, np.nan)
    ps_map     = np.full(kt.shape, np.nan)

    if flow_rate_ml_min is not None and flow_rate_ml_min > 0:
        # Convert F from mL/min/100g to min⁻¹ using voxel volume.
        # 1 g tissue ≈ 1 mL, so F (mL/min/100g) = F/100 min⁻¹ per mL tissue.
        # For a voxel of volume V mL: F_vox = F_ml_min_100g / 100 * (1/V)...
        # In practice Kt is already per unit volume (min⁻¹), so we use F
        # directly in min⁻¹ by assuming 1 g/mL tissue density and 100 g volume.
        F = flow_rate_ml_min / 100.0  # min⁻¹

        with np.errstate(divide='ignore', invalid='ignore'):
            E_map = np.where(roi, kt / F, np.nan)
            E_map = np.clip(E_map, 0.0, 1.0 - 1e-9)  # keep E in [0,1)

        # Renkin-Crone PS estimate: PS = -F * ln(1 - E)
        # Valid only where Kt < F (i.e. E < 1); otherwise PS → ∞
        valid_ps = roi & (kt < F * 0.999)
        ps_map   = np.where(
            valid_ps,
            -F * np.log(np.where(valid_ps, 1.0 - E_map, 0.5)),
            np.nan,
        )

        # Regime classification thresholds on E = Kt/F: low extraction is
        # permeability-limited (Kt ≈ PS), high extraction flow-limited (Kt ≈ F)
        perm_lim  = roi & (E_map <  0.3)
        flow_lim  = roi & (E_map >  0.7)
        intermed  = roi & (E_map >= 0.3) & (E_map <= 0.7)

        regime_map[flow_lim] = 1
        regime_map[intermed] = 2
        regime_map[perm_lim] = 3
    else:
        # No flow rate — can only classify based on Kt magnitude
        # Voxels with Kt > 0.5 min⁻¹ are likely flow-limited for most tissues
        regime_map[roi & (kt > 0.5)] = 1
        regime_map[roi & (kt <= 0.5)] = 3

    # ── Regime counts and metadata ───────────────────────────────────────────
    regime_counts = {
        'background':          int((regime_map == 0).sum()),
        'flow_limited':        int((regime_map == 1).sum()),
        'intermediate':        int((regime_map == 2).sum()),
        'permeability_limited': int((regime_map == 3).sum()),
    }

    n_roi = int(roi.sum())
    metadata = {
        'n_roi_voxels':           n_roi,
        'flow_rate_ml_min_100g':  flow_rate_ml_min,
        'kt_mean_min1':           float(np.nanmean(kt[roi])) if n_roi > 0 else np.nan,
        'ps_mean_min1':           float(np.nanmean(ps_map[roi])) if n_roi > 0 else np.nan,
        'E_mean':                 float(np.nanmean(E_map[roi]))  if n_roi > 0 else np.nan,
        'pct_flow_limited':       100.0 * regime_counts['flow_limited']        / max(n_roi, 1),
        'pct_perm_limited':       100.0 * regime_counts['permeability_limited']/ max(n_roi, 1),
        'interpretation': (
            'Ktrans ≈ PS (reliable) for permeability-limited voxels. '
            'Ktrans ≈ F (underestimates PS) for flow-limited voxels. '
            'Use ps_map for flow-corrected permeability estimates.'
            if flow_rate_ml_min else
            'No flow rate provided — PS correction not applied. '
            'Interpret Ktrans as an upper bound on PS.'
        ),
    }

    if n_roi > 0 and regime_counts['flow_limited'] / n_roi > 0.3:
        warnings.warn(
            '{:.0f}% of ROI voxels are in the flow-limited regime '
            '(Kt/F < 0.3).  Ktrans underestimates PS in these voxels. '
            'Provide flow_rate_ml_min to compute Renkin-Crone PS estimates.'.format(
                100.0 * regime_counts['flow_limited'] / n_roi
            ),
            UserWarning,
            stacklevel=2,
        )

    return {
        'regime_map':    regime_map,
        'ps_map':        ps_map,
        'E_map':         E_map,
        'regime_counts': regime_counts,
        'metadata':      metadata,
    }


# ============================================================================
# ROI erosion
# ============================================================================

def erode_roi_mask(
    mask: np.ndarray,
    erosion_voxels: int = 1,
) -> np.ndarray:
    """
    Morphologically erode a binary ROI mask to exclude partial-volume voxels.

    Boundary voxels contain contributions from adjacent tissue types
    (e.g. tumour + normal tissue, or tumour + necrosis), which violates the
    single-compartment assumption of the Tofts model.  Eroding the mask by
    1–2 voxels removes these boundary contributions at the cost of reducing
    ROI size.

    Parameters
    ----------
    mask : np.ndarray of bool, shape (x, y, z)
        Input binary mask.
    erosion_voxels : int
        Erosion radius in voxels.  Default 1.  Set to 0 to return unchanged.

    Returns
    -------
    eroded : np.ndarray of bool, same shape as mask.

    Notes
    -----
    Uses a 3-D ball-shaped structuring element (connectivity=1 in all
    directions).  For anisotropic voxels (e.g. thick slices), consider
    using a 2-D erosion in-plane only by operating slice-by-slice.
    """
    if erosion_voxels <= 0:
        return mask.astype(bool)

    # Build a spherical structuring element of the requested radius
    r     = erosion_voxels
    grid  = np.mgrid[-r:r+1, -r:r+1, -r:r+1]
    selem = (grid[0]**2 + grid[1]**2 + grid[2]**2) <= r**2
    if mask.ndim == 3 and mask.shape[2] == 1:
        # Single slice: erode in-plane only, or the whole ROI disappears
        selem = selem[:, :, r:r + 1]
    elif mask.ndim == 2:
        selem = selem[:, :, r]

    eroded    = binary_erosion(mask.astype(bool), structure=selem)
    if mask.any() and not eroded.any():
        raise ValueError(
            f'ROI erosion by {erosion_voxels} voxel(s) removed the whole ROI '
            f'({int(mask.sum())} voxels). Reduce erosion_voxels or disable ROIErosion.'
        )
    n_removed = int(mask.sum()) - int(eroded.sum())

    if n_removed > 0 and int(mask.sum()) > 0:
        frac = n_removed / int(mask.sum())
        if frac > 0.5:
            warnings.warn(
                f'ROI erosion by {erosion_voxels} voxel(s) removed {frac * 100:.0f}% of the original '
                f'ROI ({int(mask.sum())} → {int(eroded.sum())} voxels).  Consider reducing erosion_voxels.',
                UserWarning,
                stacklevel=2,
            )

    return eroded
