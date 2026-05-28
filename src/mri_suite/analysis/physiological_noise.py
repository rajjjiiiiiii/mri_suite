"""
physiological_noise.py — Physiological Noise Correction for fMRI
=================================================================
Implements RETROICOR and companion regressors for removing cardiac and
respiratory noise from BOLD fMRI data.

RETROICOR Algorithm (Glover et al. 2000)
-----------------------------------------
Phase-encoding approach: for each physiological channel (cardiac, respiratory)
a phase signal φ(t) ∈ [0, 2π] is estimated from the raw trace, then Fourier
basis regressors are built at each harmonic m:

    cos(m·φ(t)),  sin(m·φ(t))      m = 1, …, M

Default M=2 yields 4 regressors per channel (8 total for cardiac + respiratory).

Cardiac phase
~~~~~~~~~~~~~
R-peak locations are detected via ``scipy.signal.find_peaks``.  Between
consecutive R-peaks the phase advances linearly from 0 to 2π, restarting at
each new heartbeat.

Respiratory phase
~~~~~~~~~~~~~~~~~
The demeaned respiratory trace is passed through the Hilbert transform.  The
instantaneous phase (angle of the analytic signal) is unwrapped and mapped
to [0, 2π]:

    φ(t) = mod(unwrap(angle(hilbert(resp − mean(resp)))), 2π)

Companion Regressors
~~~~~~~~~~~~~~~~~~~~
  Regressor   | Description                   | Reference
  ------------|-------------------------------|------------------------------
  HRV         | Running std of heart rate     | Chang & Glover 2009
              | over a 6-second window        |
  RVT         | Respiratory volume per unit   | Birn et al. 2006
              | time = amplitude × rate       |

Full regressor table (cardiac_order=2, resp_order=2, HRV+RVT)
---------------------------------------------------------------
  Columns 0–3 : cos(φ_c), sin(φ_c), cos(2φ_c), sin(2φ_c)  (cardiac)
  Columns 4–7 : cos(φ_r), sin(φ_r), cos(2φ_r), sin(2φ_r)  (respiratory)
  Column  8   : HRV (heart-rate variability)
  Column  9   : RVT (respiratory volume per unit time)

Quick start
-----------
    from mri_suite.analysis.physiological_noise import apply_retroicor, PhysioRegressors
    import numpy as np

    # Raw physio traces (sampled at physio_fs, e.g. 100 Hz)
    t = np.linspace(0, 120, 12000)        # 120 s at 100 Hz
    cardiac = np.sin(2 * np.pi * 1.1 * t) # ~66 bpm
    resp    = np.sin(2 * np.pi * 0.2 * t) # ~12 breaths/min

    # 4-D BOLD array, TR = 2 s, 60 volumes
    bold = np.random.randn(10, 10, 5, 60).astype(np.float32)

    result = apply_retroicor(bold, cardiac, resp, tr_s=2.0,
                             include_hrv=True, include_rvt=True)
    bold_clean = result["bold_cleaned"]  # shape (10, 10, 5, 60)
    r2_map     = result["r2_map"]        # shape (10, 10, 5)

References
----------
Glover GH, Li TQ, Ress D (2000). Image-based method for retrospective
    correction of physiological motion effects in fMRI: RETROICOR.
    Magnetic Resonance in Medicine 44:162–167.
Birn RM, Diamond JB, Smith MA, Bandettini PA (2006). Separating
    respiratory-variation-related fluctuations from neuronal-activity-related
    fluctuations in fMRI. NeuroImage 31:1536–1548.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from scipy import signal as sp_signal

logger = logging.getLogger(__name__)

__all__ = [
    "cardiac_phase",
    "respiratory_phase",
    "build_retroicor_regressors",
    "compute_hrv",
    "compute_rvt",
    "apply_retroicor",
    "PhysioRegressors",
]


# ============================================================================
# Internal helpers
# ============================================================================

def _resample_to_bold(trace: np.ndarray, n_volumes: int) -> np.ndarray:
    """Resample a 1-D physio-rate trace to BOLD temporal resolution."""
    if len(trace) == n_volumes:
        return trace.copy()
    return sp_signal.resample(trace, n_volumes)


def _interp_envelope(times: np.ndarray, values: np.ndarray,
                     query_times: np.ndarray) -> np.ndarray:
    """Linear interpolation between landmark times; clamps outside range."""
    if len(times) < 2:
        return np.full(len(query_times), values[0] if len(values) == 1 else 0.0)
    return np.interp(query_times, times, values,
                     left=values[0], right=values[-1])


# ============================================================================
# Cardiac phase
# ============================================================================

def cardiac_phase(
    cardiac_trace: np.ndarray,
    tr_s: float,
    n_volumes: int,
) -> np.ndarray:
    """
    Estimate cardiac phase at each BOLD volume from a raw cardiac trace.

    R-peaks are detected in the cardiac trace; the phase is defined as 0 at
    each R-peak and increases linearly to 2π before the next R-peak.  The
    resulting phase signal (sampled at the physio rate) is resampled to
    n_volumes points.

    Parameters
    ----------
    cardiac_trace : np.ndarray, shape (N_physio,)
        Raw cardiac trace sampled at the physio acquisition rate.
    tr_s : float
        BOLD repetition time in seconds (used only via n_volumes; the physio
        sampling rate is inferred from the trace length and the total scan
        duration tr_s * n_volumes).
    n_volumes : int
        Number of BOLD volumes to produce.

    Returns
    -------
    phase : np.ndarray, shape (n_volumes,)
        Cardiac phase in [0, 2π].
    """
    n_physio = len(cardiac_trace)
    if n_physio < 2:
        logger.warning("[cardiac_phase] Trace too short; returning zeros.")
        return np.zeros(n_volumes)

    # Infer physio sampling frequency
    total_duration_s = tr_s * n_volumes
    physio_fs = n_physio / total_duration_s
    min_distance = int(0.4 * physio_fs)  # ~150 bpm max

    # Detect R-peaks
    peaks, _ = sp_signal.find_peaks(
        cardiac_trace,
        height=cardiac_trace.mean(),
        distance=max(min_distance, 1),
    )

    if len(peaks) < 2:
        logger.warning("[cardiac_phase] Fewer than 2 R-peaks detected; "
                       "returning zeros.")
        return np.zeros(n_volumes)

    # Build phase signal at physio rate
    phase_physio = np.zeros(n_physio)
    for k in range(len(peaks) - 1):
        i0, i1 = peaks[k], peaks[k + 1]
        segment_len = i1 - i0
        phase_physio[i0:i1] = np.linspace(0.0, 2.0 * np.pi,
                                           segment_len, endpoint=False)

    # Fill tail after last peak: assume same RR interval
    last_rr = peaks[-1] - peaks[-2]
    tail_len = n_physio - peaks[-1]
    if tail_len > 0:
        phase_physio[peaks[-1]:] = np.linspace(
            0.0, 2.0 * np.pi * tail_len / last_rr,
            tail_len, endpoint=False
        )
        phase_physio[peaks[-1]:] = np.mod(phase_physio[peaks[-1]:],
                                           2.0 * np.pi)

    phase_bold = _resample_to_bold(phase_physio, n_volumes)
    phase_bold = np.mod(phase_bold, 2.0 * np.pi)
    return phase_bold.astype(np.float64)


# ============================================================================
# Respiratory phase
# ============================================================================

def respiratory_phase(
    resp_trace: np.ndarray,
    tr_s: float,
    n_volumes: int,
) -> np.ndarray:
    """
    Estimate respiratory phase at each BOLD volume via the Hilbert transform.

    The demeaned respiratory trace is analytically extended using the Hilbert
    transform; the instantaneous phase is unwrapped and mapped to [0, 2π].

    Parameters
    ----------
    resp_trace : np.ndarray, shape (N_physio,)
        Raw respiratory trace sampled at the physio acquisition rate.
    tr_s : float
        BOLD repetition time in seconds.
    n_volumes : int
        Number of BOLD volumes to produce.

    Returns
    -------
    phase : np.ndarray, shape (n_volumes,)
        Respiratory phase in [0, 2π].
    """
    n_physio = len(resp_trace)
    if n_physio < 4:
        logger.warning("[respiratory_phase] Trace too short; returning zeros.")
        return np.zeros(n_volumes)

    resp_demeaned = resp_trace - resp_trace.mean()

    if resp_demeaned.std() < 1e-10:
        logger.warning("[respiratory_phase] Trace has near-zero variance; "
                       "returning zeros.")
        return np.zeros(n_volumes)

    analytic = sp_signal.hilbert(resp_demeaned)
    phase_unwrapped = np.unwrap(np.angle(analytic))
    phase_physio = np.mod(phase_unwrapped, 2.0 * np.pi)

    phase_bold = _resample_to_bold(phase_physio, n_volumes)
    phase_bold = np.mod(phase_bold, 2.0 * np.pi)
    return phase_bold.astype(np.float64)


# ============================================================================
# RETROICOR regressor matrix
# ============================================================================

def build_retroicor_regressors(
    cardiac_trace: np.ndarray,
    resp_trace: np.ndarray,
    tr_s: float,
    n_volumes: int,
    cardiac_order: int = 2,
    resp_order: int = 2,
) -> np.ndarray:
    """
    Build the RETROICOR Fourier basis regressor matrix.

    For each channel (cardiac, respiratory) and each harmonic m ∈ [1, order],
    two regressors are added: cos(m·φ) and sin(m·φ).  Total columns:
    2 * cardiac_order + 2 * resp_order.

    Parameters
    ----------
    cardiac_trace : np.ndarray, shape (N_physio,)
    resp_trace : np.ndarray, shape (N_physio,)
    tr_s : float
        BOLD repetition time in seconds.
    n_volumes : int
        Number of BOLD volumes.
    cardiac_order : int
        Number of Fourier harmonics for cardiac channel (default 2).
    resp_order : int
        Number of Fourier harmonics for respiratory channel (default 2).

    Returns
    -------
    regressors : np.ndarray, shape (n_volumes, n_regressors)
        n_regressors = 2 * cardiac_order + 2 * resp_order
    """
    phi_c = cardiac_phase(cardiac_trace, tr_s, n_volumes)
    phi_r = respiratory_phase(resp_trace, tr_s, n_volumes)

    cols: list[np.ndarray] = []

    for m in range(1, cardiac_order + 1):
        cols.append(np.cos(m * phi_c))
        cols.append(np.sin(m * phi_c))

    for m in range(1, resp_order + 1):
        cols.append(np.cos(m * phi_r))
        cols.append(np.sin(m * phi_r))

    regressors = np.column_stack(cols)  # (n_volumes, n_regressors)
    return regressors.astype(np.float64)


# ============================================================================
# Heart-rate variability (HRV)
# ============================================================================

def compute_hrv(
    cardiac_trace: np.ndarray,
    tr_s: float,
    n_volumes: int,
    window_s: float = 6.0,
) -> np.ndarray:
    """
    Compute a heart-rate variability (HRV) regressor sampled at BOLD TR.

    Heart rate at each R-peak is estimated as 60 / RR_interval (bpm), then
    linearly interpolated to a continuous signal.  HRV is the running standard
    deviation of heart rate over a sliding window of ``window_s`` seconds.

    Parameters
    ----------
    cardiac_trace : np.ndarray, shape (N_physio,)
    tr_s : float
        BOLD TR in seconds.
    n_volumes : int
    window_s : float
        Width of the running-std window in seconds (default 6.0 s).

    Returns
    -------
    hrv : np.ndarray, shape (n_volumes,)
        HRV signal in bpm, all values >= 0.
    """
    n_physio = len(cardiac_trace)
    total_duration_s = tr_s * n_volumes
    physio_fs = n_physio / total_duration_s

    min_distance = int(0.4 * physio_fs)
    peaks, _ = sp_signal.find_peaks(
        cardiac_trace,
        height=cardiac_trace.mean(),
        distance=max(min_distance, 1),
    )

    if len(peaks) < 2:
        logger.warning("[compute_hrv] Fewer than 2 R-peaks; returning zeros.")
        return np.zeros(n_volumes)

    peak_times = peaks / physio_fs  # in seconds
    rr_s = np.diff(peak_times)      # RR intervals in seconds
    hr_bpm = 60.0 / rr_s            # heart rate at each inter-peak midpoint
    hr_times = (peak_times[:-1] + peak_times[1:]) / 2.0

    # Interpolate HR onto physio time grid
    physio_times = np.arange(n_physio) / physio_fs
    hr_physio = np.interp(physio_times, hr_times, hr_bpm,
                          left=hr_bpm[0], right=hr_bpm[-1])

    # Running std with window_s-second window
    half_win = int(window_s * physio_fs / 2)
    half_win = max(half_win, 1)
    hrv_physio = np.zeros(n_physio)
    for i in range(n_physio):
        i0 = max(0, i - half_win)
        i1 = min(n_physio, i + half_win + 1)
        hrv_physio[i] = hr_physio[i0:i1].std()

    hrv_bold = _resample_to_bold(hrv_physio, n_volumes)
    hrv_bold = np.abs(hrv_bold)
    return hrv_bold.astype(np.float64)


# ============================================================================
# Respiratory volume per unit time (RVT)
# ============================================================================

def compute_rvt(
    resp_trace: np.ndarray,
    tr_s: float,
    n_volumes: int,
) -> np.ndarray:
    """
    Compute the respiratory volume per unit time (RVT) regressor.

    RVT(t) = A(t) × RR(t), where:
        A(t)  = peak_envelope(t) − trough_envelope(t)   (respiratory amplitude)
        RR(t) = 60 / time_between_adjacent_peaks         (respiratory rate, bpm)

    Both envelopes are constructed by linear interpolation between successive
    peaks / troughs.  The resulting signal is resampled to n_volumes points.

    Parameters
    ----------
    resp_trace : np.ndarray, shape (N_physio,)
    tr_s : float
        BOLD TR in seconds.
    n_volumes : int

    Returns
    -------
    rvt : np.ndarray, shape (n_volumes,)
        RVT signal, all values >= 0.
    """
    n_physio = len(resp_trace)
    total_duration_s = tr_s * n_volumes
    physio_fs = n_physio / total_duration_s

    # Find peaks and troughs
    min_distance = int(0.5 * physio_fs)  # min ~0.5 s between breaths
    peaks, _  = sp_signal.find_peaks( resp_trace, distance=max(min_distance, 1))
    troughs, _ = sp_signal.find_peaks(-resp_trace, distance=max(min_distance, 1))

    physio_times = np.arange(n_physio) / physio_fs

    if len(peaks) < 2 or len(troughs) < 2:
        logger.warning("[compute_rvt] Insufficient peaks/troughs; "
                       "returning zeros.")
        return np.zeros(n_volumes)

    # Amplitude envelope
    peak_env   = _interp_envelope(physio_times[peaks],   resp_trace[peaks],
                                  physio_times)
    trough_env = _interp_envelope(physio_times[troughs], resp_trace[troughs],
                                  physio_times)
    amplitude  = peak_env - trough_env
    amplitude  = np.maximum(amplitude, 0.0)

    # Respiratory rate: 60 / inter-peak interval, interpolated
    peak_times = physio_times[peaks]
    rp_intervals = np.diff(peak_times)                    # in seconds
    resp_rate    = 60.0 / rp_intervals                    # in cycles/min
    rate_times   = (peak_times[:-1] + peak_times[1:]) / 2.0
    resp_rate_physio = np.interp(physio_times, rate_times, resp_rate,
                                  left=resp_rate[0], right=resp_rate[-1])

    rvt_physio = amplitude * resp_rate_physio
    rvt_physio = np.maximum(rvt_physio, 0.0)

    rvt_bold = _resample_to_bold(rvt_physio, n_volumes)
    rvt_bold = np.abs(rvt_bold)
    return rvt_bold.astype(np.float64)


# ============================================================================
# apply_retroicor — end-to-end wrapper
# ============================================================================

def apply_retroicor(
    bold_data: np.ndarray,
    cardiac_trace: np.ndarray,
    resp_trace: np.ndarray,
    tr_s: float,
    cardiac_order: int = 2,
    resp_order: int = 2,
    include_hrv: bool = True,
    include_rvt: bool = True,
    mask: np.ndarray | None = None,
) -> dict:
    """
    Apply RETROICOR physiological noise correction to a 4-D BOLD array.

    Builds the full regressor matrix (RETROICOR Fourier basis + optional HRV
    and RVT), removes it from the BOLD signal via OLS projection, and returns
    the cleaned data together with diagnostics.

    Parameters
    ----------
    bold_data : np.ndarray, shape (x, y, z, T)
        4-D BOLD fMRI data.
    cardiac_trace : np.ndarray, shape (N_physio,)
        Raw cardiac trace at the physio sampling rate.
    resp_trace : np.ndarray, shape (N_physio,)
        Raw respiratory trace at the physio sampling rate.
    tr_s : float
        BOLD TR in seconds.
    cardiac_order : int
        Fourier order for cardiac regressors (default 2).
    resp_order : int
        Fourier order for respiratory regressors (default 2).
    include_hrv : bool
        Include heart-rate variability regressor (default True).
    include_rvt : bool
        Include RVT regressor (default True).
    mask : np.ndarray or None, shape (x, y, z) boolean
        Brain mask.  If None, all voxels with mean > 0 are included.

    Returns
    -------
    dict with keys:
        'bold_cleaned' : np.ndarray, shape (x, y, z, T) — denoised BOLD
        'regressors'   : np.ndarray, shape (T, n_regressors)
        'r2_map'       : np.ndarray, shape (x, y, z) — variance explained
                         by physiological regressors (within-mask)
    """
    if bold_data.ndim != 4:
        raise ValueError("bold_data must be a 4-D array (x, y, z, T).")

    spatial_shape = bold_data.shape[:3]
    n_volumes = bold_data.shape[3]

    if mask is None:
        mask = bold_data.mean(axis=3) > 0

    # Build regressor matrix
    phys = PhysioRegressors(cardiac_trace, resp_trace, tr_s, n_volumes)
    regressors = phys.build(
        cardiac_order=cardiac_order,
        resp_order=resp_order,
        include_hrv=include_hrv,
        include_rvt=include_rvt,
    )  # (n_volumes, n_regressors)

    n_reg = regressors.shape[1]

    # Add intercept
    X = np.column_stack([np.ones(n_volumes), regressors])  # (T, n_reg+1)

    try:
        XtX_inv = np.linalg.pinv(X.T @ X)
        H = X @ XtX_inv @ X.T          # hat matrix
        P = np.eye(n_volumes) - H       # residual projection
    except np.linalg.LinAlgError:
        warnings.warn("apply_retroicor: singular regressor matrix; "
                      "returning unmodified BOLD.", UserWarning, stacklevel=2)
        return {
            "bold_cleaned": bold_data.copy(),
            "regressors":   regressors,
            "r2_map":       np.zeros(spatial_shape, dtype=np.float32),
        }

    bold_2d    = bold_data.reshape(-1, n_volumes).astype(np.float64)
    flat_mask  = mask.ravel()

    cleaned_2d = bold_2d.copy()
    r2_flat    = np.zeros(bold_2d.shape[0], dtype=np.float32)

    Y_masked = bold_2d[flat_mask]           # (V_mask, T)
    Y_res    = (P @ Y_masked.T).T           # residuals (V_mask, T)
    cleaned_2d[flat_mask] = Y_res

    # R² = 1 - SS_res / SS_tot (fraction of variance explained by physio)
    ss_tot = ((Y_masked - Y_masked.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    ss_res = ((Y_res    - Y_res.mean(axis=1, keepdims=True))    ** 2).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(ss_tot > 0, 1.0 - ss_res / ss_tot, 0.0)
    r2_flat[flat_mask] = r2.astype(np.float32)

    bold_cleaned = cleaned_2d.reshape(spatial_shape + (n_volumes,)).astype(
        np.float32
    )
    r2_map = r2_flat.reshape(spatial_shape)

    logger.info(
        f"[RETROICOR] {n_reg} regressors applied.  "
        f"Median R²={float(np.median(r2_map[mask])):.3f}"
    )

    return {
        "bold_cleaned": bold_cleaned,
        "regressors":   regressors,
        "r2_map":       r2_map,
    }


# ============================================================================
# PhysioRegressors — container class
# ============================================================================

class PhysioRegressors:
    """
    Container for all physiological noise regressors.

    Lazily builds and caches the regressor matrix from raw cardiac and
    respiratory traces.  After calling :py:meth:`build`, the matrix is
    available via :py:attr:`regressors_` and can be exported to a
    :py:class:`pandas.DataFrame` with :py:meth:`to_dataframe`.

    Parameters
    ----------
    cardiac_trace : np.ndarray, shape (N_physio,)
        Raw cardiac trace.
    resp_trace : np.ndarray, shape (N_physio,)
        Raw respiratory trace.
    tr_s : float
        BOLD TR in seconds.
    n_volumes : int
        Number of BOLD volumes.

    Attributes
    ----------
    regressors_ : np.ndarray or None
        Regressor matrix after :py:meth:`build` is called.
    column_names_ : list[str]
        Column names corresponding to ``regressors_``.
    """

    def __init__(
        self,
        cardiac_trace: np.ndarray,
        resp_trace: np.ndarray,
        tr_s: float,
        n_volumes: int,
    ) -> None:
        self.cardiac_trace = np.asarray(cardiac_trace, dtype=np.float64)
        self.resp_trace    = np.asarray(resp_trace,    dtype=np.float64)
        self.tr_s          = float(tr_s)
        self.n_volumes     = int(n_volumes)
        self.regressors_: np.ndarray | None = None
        self.column_names_: list[str] = []

    # ------------------------------------------------------------------
    def build(
        self,
        cardiac_order: int = 2,
        resp_order: int = 2,
        include_hrv: bool = True,
        include_rvt: bool = True,
    ) -> np.ndarray:
        """
        Build and cache the regressor matrix.

        Parameters
        ----------
        cardiac_order : int
            Fourier harmonics for cardiac channel (default 2).
        resp_order : int
            Fourier harmonics for respiratory channel (default 2).
        include_hrv : bool
            Append HRV regressor column (default True).
        include_rvt : bool
            Append RVT regressor column (default True).

        Returns
        -------
        regressors : np.ndarray, shape (n_volumes, n_regressors)
        """
        cols: list[np.ndarray] = []
        names: list[str] = []

        # ── RETROICOR Fourier basis ──────────────────────────────────────────
        retro = build_retroicor_regressors(
            self.cardiac_trace, self.resp_trace,
            self.tr_s, self.n_volumes,
            cardiac_order=cardiac_order,
            resp_order=resp_order,
        )
        for m in range(1, cardiac_order + 1):
            names += [f"cardiac_cos{m}", f"cardiac_sin{m}"]
        for m in range(1, resp_order + 1):
            names += [f"resp_cos{m}", f"resp_sin{m}"]
        cols.append(retro)

        # ── HRV ─────────────────────────────────────────────────────────────
        if include_hrv:
            hrv = compute_hrv(self.cardiac_trace, self.tr_s, self.n_volumes)
            cols.append(hrv[:, np.newaxis])
            names.append("hrv")

        # ── RVT ─────────────────────────────────────────────────────────────
        if include_rvt:
            rvt = compute_rvt(self.resp_trace, self.tr_s, self.n_volumes)
            cols.append(rvt[:, np.newaxis])
            names.append("rvt")

        self.regressors_   = np.hstack(cols).astype(np.float64)
        self.column_names_ = names
        return self.regressors_

    # ------------------------------------------------------------------
    def to_dataframe(self) -> pd.DataFrame:
        """
        Export the regressor matrix as a :class:`pandas.DataFrame`.

        Returns
        -------
        df : pd.DataFrame, shape (n_volumes, n_regressors)

        Raises
        ------
        RuntimeError
            If :py:meth:`build` has not been called yet.
        """
        if self.regressors_ is None:
            raise RuntimeError("Call build() before to_dataframe().")
        return pd.DataFrame(self.regressors_, columns=self.column_names_)

    # ------------------------------------------------------------------
    @property
    def n_regressors(self) -> int:
        """Number of regressor columns (0 if build() not yet called)."""
        if self.regressors_ is None:
            return 0
        return self.regressors_.shape[1]
