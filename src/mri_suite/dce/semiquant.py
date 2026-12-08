"""
pydce.semiquant
===============
Semi-quantitative DCE-MRI metrics computed directly from the signal
enhancement curve — no pharmacokinetic model required.

All metrics are computed per voxel on the enhancement curve:

    E(t) = (S(t) - S0) / S0 * 100   [% enhancement]

where S0 is the mean pre-contrast signal.

Metrics
-------
  min_enhancement       Minimum % enhancement post-contrast (can be negative
                        due to T2* effects at high Gd concentration)
  max_enhancement       Maximum % enhancement post-contrast
  wash_in_rate          Rate of maximum enhancement (% per second)
                        = (max_enhancement - E at contrast arrival) /
                          (t_max - t_contrast)
  wash_out_rate         Rate of signal decline after peak (% per second)
                        = (max_enhancement - E at last timepoint) /
                          (t_end - t_max).  Positive = washout, negative = plateau
  time_to_max           Time from contrast arrival to peak enhancement (s)
  time_to_end           Time from contrast arrival to last acquired frame (s)
                        Fixed by acquisition; included for reference.

All metrics are also written per-ROI into a tidy CSV:

    voxel_index, min_enhancement, max_enhancement, wash_in_rate,
    wash_out_rate, time_to_max, time_to_end

Summary statistics (mean, median, std, 5th/95th pctile) across the ROI are
appended as footer rows.

Usage
-----
    from mri_suite.dce.semiquant import compute_semiquant, semiquant_to_csv

    metrics = compute_semiquant(t, signal_4d, contrast_index=4)
    semiquant_to_csv(metrics, outfile='semiquant.csv')

    # Or via DCEResult convenience method (added below)
    result.compute_semiquant(signal_4d=dce.DCE.array,
                             contrast_index=4,
                             outfile='semiquant.csv')
"""

from __future__ import annotations

__all__ = [
    "compute_semiquant",
    "semiquant_to_csv",
    "add_semiquant_to_result",
]


import csv
import warnings
from pathlib import Path

import numpy as np

from .dce import determine_contrast_index

# ============================================================================
# Core per-voxel computation
# ============================================================================

def compute_semiquant(
    t: np.ndarray,
    signal: np.ndarray,
    contrast_index: int | None = None,
    roi_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """
    Compute semi-quantitative enhancement metrics for every voxel.

    Parameters
    ----------
    t : np.ndarray, shape (N_timepoints,)
        Time vector in seconds, starting at 0.
    signal : np.ndarray, shape (x, y, z, N_timepoints) or (N_voxels, N_timepoints)
        Raw signal intensity array.
    contrast_index : int or None
        Index of the last pre-contrast frame.  Auto-detected from the mean
        signal curve if not provided.
    roi_mask : np.ndarray or None
        Boolean spatial mask, shape matching signal's spatial dims.
        If provided, only masked voxels are computed; all others are NaN.
        If None, all voxels are computed.

    Returns
    -------
    dict with keys (all arrays matching signal spatial shape, or (N_voxels,)):
        'min_enhancement'  : minimum % enhancement post-contrast
        'max_enhancement'  : maximum % enhancement post-contrast
        'wash_in_rate'     : rate of maximum enhancement (% s^-1)
        'wash_out_rate'    : rate of post-peak signal decline (% s^-1)
        'time_to_max'      : time from contrast arrival to signal peak (s)
        'time_to_end'      : time from contrast arrival to last frame (s)
        't'                : copy of input time vector
        'contrast_index'   : index used for baseline / contrast arrival
        'enhancement'      : full enhancement curve (N_voxels, N_timepoints)
    """
    t      = np.asarray(t,      dtype=float)
    signal = np.asarray(signal, dtype=float)

    # ── Reshape to (N_voxels, N_tp) ─────────────────────────────────────────
    spatial_shape = signal.shape[:-1]
    n_tp          = signal.shape[-1]
    N             = int(np.prod(spatial_shape))
    sig_flat      = signal.reshape(N, n_tp)

    # ── Auto-detect contrast arrival ─────────────────────────────────────────
    if contrast_index is None:
        contrast_index = int(determine_contrast_index(sig_flat.mean(axis=0)))

    # ── Baseline: mean of all pre-contrast frames ────────────────────────────
    # contrast_index is the last baseline frame: frames 0..index inclusive
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s0 = np.nanmean(sig_flat[:, :contrast_index + 1], axis=1, keepdims=True)

    # Guard against zero baseline (avoid divide-by-zero)
    s0 = np.where(np.abs(s0) < 1e-9, np.nan, s0)

    # ── Enhancement curve  E(t) = (S(t) - S0) / S0 * 100 ───────────────────
    enhancement = (sig_flat - s0) / np.abs(s0) * 100.0   # (N, N_tp)

    # Restrict post-contrast window
    post = enhancement[:, contrast_index:]                  # (N, N_post)
    t_post = t[contrast_index:]                             # (N_post,)

    # ── Metrics ──────────────────────────────────────────────────────────────
    # Rows with no finite value (zero baseline, background) give NaN metrics
    # instead of an All-NaN error.
    valid = np.isfinite(post).any(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        min_enh = np.nanmin(post, axis=1)                   # (N,)
        max_enh = np.nanmax(post, axis=1)                   # (N,)

    peak_idx_local = np.argmax(np.where(np.isfinite(post), post, -np.inf), axis=1)
    t_peak   = t_post[peak_idx_local]                       # time of peak (s)
    t_start  = t_post[0]                                    # contrast arrival time
    t_end    = t_post[-1]                                   # last frame time

    e_at_start = post[:, 0]                                 # enhancement at arrival
    e_at_end   = post[:, -1]                                # enhancement at last frame
    e_at_peak  = max_enh                                    # same as max

    # Wash-in: (peak_enh - arrival_enh) / (t_peak - t_start)
    dt_washin = t_peak - t_start
    with np.errstate(divide="ignore", invalid="ignore"):
        wash_in = np.where(
            dt_washin > 0,
            (e_at_peak - e_at_start) / dt_washin,
            np.nan,
        )

    # Wash-out: (peak_enh - end_enh) / (t_end - t_peak)
    # Positive = true washout; negative = continued enhancement (plateau/uptake)
    dt_washout = t_end - t_peak
    with np.errstate(divide="ignore", invalid="ignore"):
        wash_out = np.where(
            dt_washout > 0,
            (e_at_peak - e_at_end) / dt_washout,
            np.nan,
        )

    time_to_max = np.where(valid, t_peak - t_start, np.nan)  # s from contrast arrival
    wash_in  = np.where(valid, wash_in, np.nan)
    wash_out = np.where(valid, wash_out, np.nan)
    time_to_end = float(t_end - t_start)                    # scalar; same for all vox

    # ── Apply ROI mask ───────────────────────────────────────────────────────
    if roi_mask is not None:
        mask_flat = roi_mask.reshape(N).astype(bool)
        for arr in (min_enh, max_enh, wash_in, wash_out, time_to_max):
            arr[~mask_flat] = np.nan

    # ── Reshape back to spatial dims ─────────────────────────────────────────
    def _reshape(a):
        return a.reshape(spatial_shape)

    return {
        'min_enhancement': _reshape(min_enh),
        'max_enhancement': _reshape(max_enh),
        'wash_in_rate':    _reshape(wash_in),
        'wash_out_rate':   _reshape(wash_out),
        'time_to_max':     _reshape(time_to_max),
        'time_to_end':     np.full(spatial_shape, time_to_end),
        't':               t,
        'contrast_index':  contrast_index,
        'enhancement':     enhancement.reshape((*spatial_shape, n_tp)),
    }


# ============================================================================
# CSV export
# ============================================================================

_METRIC_COLS = [
    'min_enhancement',
    'max_enhancement',
    'wash_in_rate',
    'wash_out_rate',
    'time_to_max',
    'time_to_end',
]

_UNITS = {
    'min_enhancement': '%',
    'max_enhancement': '%',
    'wash_in_rate':    '% s^-1',
    'wash_out_rate':   '% s^-1',
    'time_to_max':     's',
    'time_to_end':     's',
}

_DISPLAY = {
    'min_enhancement': 'Minimum Enhancement (%)',
    'max_enhancement': 'Maximum Enhancement (%)',
    'wash_in_rate':    'Rate of Maximum Enhancement (Wash In, % s^-1)',
    'wash_out_rate':   'Rate of Minimum Enhancement (Wash Out, % s^-1)',
    'time_to_max':     'Time to Signal Max (s)',
    'time_to_end':     'Time to Signal End (s)',
}


def semiquant_to_csv(
    metrics: dict,
    outfile: str | Path,
    roi_label: str = 'ROI',
    include_voxels: bool = True,
    decimal_places: int = 4,
) -> Path:
    """
    Write semi-quantitative metrics to a tidy CSV.

    Structure
    ---------
    Header row    — column names with units
    Data rows     — one row per voxel (if include_voxels=True)
    Blank row     — separator
    Summary rows  — mean, median, std, 5th pctile, 95th pctile across ROI

    Parameters
    ----------
    metrics : dict
        Output of compute_semiquant().
    outfile : str or Path
        Output CSV path.
    roi_label : str
        Label written in the 'roi' column of summary rows.
    include_voxels : bool
        Write per-voxel rows.  Set False for summary-only output.
    decimal_places : int
        Rounding precision for numeric values.

    Returns
    -------
    outfile : Path
        Resolved path of the written file.
    """
    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)

    # Flatten all metric arrays to 1-D, drop NaN voxels
    flat = {}
    for col in _METRIC_COLS:
        arr = np.asarray(metrics[col], dtype=float).ravel()
        flat[col] = arr

    # Build valid voxel mask (any non-NaN column)
    valid = np.ones(flat[_METRIC_COLS[0]].shape[0], dtype=bool)
    for col in _METRIC_COLS:
        valid &= np.isfinite(flat[col])
    n_valid = int(valid.sum())

    fmt = f'{{:.{decimal_places}f}}'

    with open(outfile, 'w', newline='') as fh:
        writer = csv.writer(fh)

        # ── Header ──────────────────────────────────────────────────────────
        col_headers = ['voxel_index'] + [_DISPLAY[c] for c in _METRIC_COLS]
        writer.writerow(col_headers)

        # ── Per-voxel rows ───────────────────────────────────────────────────
        if include_voxels:
            vox_indices = np.where(valid)[0]
            for vi in vox_indices:
                row = [int(vi)] + [
                    fmt.format(flat[c][vi]) for c in _METRIC_COLS
                ]
                writer.writerow(row)

        # ── Separator ────────────────────────────────────────────────────────
        writer.writerow([])

        # ── Summary statistics ───────────────────────────────────────────────
        writer.writerow([''] + [_DISPLAY[c] for c in _METRIC_COLS])

        def _safe_stat(fn, a):
            """Apply fn; return nan string when array is empty or all-NaN."""
            if a.size == 0 or np.all(np.isnan(a)):
                return "nan"
            return fmt.format(fn(a))

        stats = [
            ('Mean',        lambda a: np.nanmean(a)),
            ('Median',      lambda a: np.nanmedian(a)),
            ('Std Dev',     lambda a: np.nanstd(a)),
            ('5th Pctile',  lambda a: np.nanpercentile(a, 5)),
            ('95th Pctile', lambda a: np.nanpercentile(a, 95)),
        ]

        # ROI label + N row first
        writer.writerow(['ROI label'] + [roi_label] * len(_METRIC_COLS))
        writer.writerow(['N valid voxels'] + [str(n_valid)] * len(_METRIC_COLS))

        for stat_name, stat_fn in stats:
            row = [stat_name] + [
                _safe_stat(stat_fn, flat[c][valid]) for c in _METRIC_COLS
            ]
            writer.writerow(row)

    return outfile


# ============================================================================
# Patch DCEResult to add compute_semiquant() convenience method
# ============================================================================
# Imported and applied in classes.py — see bottom of that file — but also
# available as a standalone function so callers don't need the full DCE object.

def add_semiquant_to_result(result_cls):
    """
    Monkey-patch compute_semiquant onto a DCEResult class.
    Called once at import time from classes.py.
    """
    def compute_semiquant_method(
        self,
        signal_4d: np.ndarray,
        contrast_index: int | None = None,
        roi_mask: np.ndarray | None = None,
        outfile: str | Path | None = None,
        roi_label: str = 'ROI',
    ) -> dict:
        """
        Compute semi-quantitative enhancement metrics and optionally write CSV.

        Parameters
        ----------
        signal_4d : np.ndarray, shape (x, y, z, N_timepoints)
            Raw signal intensity array from DCEImage.array.
        contrast_index : int or None
            Pre-contrast frame index. Uses self.inputs.t and Cp to auto-detect
            if not provided.
        roi_mask : np.ndarray or None
            Boolean spatial mask. If None, uses the full volume.
        outfile : str, Path, or None
            If provided, writes a CSV to this path.
        roi_label : str
            Label for the ROI in the CSV summary rows.

        Returns
        -------
        metrics : dict  (same as compute_semiquant())
        """
        if contrast_index is None:
            from .dce import determine_contrast_index
            contrast_index = int(determine_contrast_index(self.inputs.Cp))

        metrics = compute_semiquant(
            self.inputs.t,
            signal_4d,
            contrast_index = contrast_index,
            roi_mask       = roi_mask,
        )

        if outfile is not None:
            semiquant_to_csv(metrics, outfile, roi_label=roi_label)

        # Stash on self for convenient access
        self.semiquant = metrics
        return metrics

    result_cls.compute_semiquant = compute_semiquant_method
    return result_cls
