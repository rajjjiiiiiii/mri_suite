
__all__ = [
    "convert_signal_to_r1",
    "convert_r1_to_conc",
    "convert_dce_to_conc",
    "calculate_iaugcbn",
    "calculate_iaugcbn_bins",
    "determine_contrast_index",
]

import numpy as np

from .util import pad_to_size

# np.trapz removed in NumPy 2.0; np.trapezoid added in 2.0
try:
    _trapz = np.trapezoid
except AttributeError:
    _trapz = np.trapz

def convert_signal_to_r1(s, s0, r10, theta, tr):
    '''
    Convert signal intensities to R1 (effective) using the method
    outlined in the QIBA specification.

    Parameters
    ----------
    s : np.array
        Signal intensities per unit of time.
    s0 : float, None
        Pre-contrast baseline signal intensity.
    r10 : np.array
        R10 map.
    theta : float
        Flip angle of the values.
    tr : float
        Repetition time of the values in s.

    Returns
    -------
    r1 : np.array
        R1 map
    '''
    # Broadcast scalar/lower-dim inputs to match signal array shape
    s0  = pad_to_size(s0,  s.shape)
    r10 = pad_to_size(r10, s.shape)

    # Pre-contrast T1 exponential decay factor: E10 = exp(-TR/T10)
    E10 = np.exp(-tr * r10)

    # Normalised steady-state signal ratio for the SPGR Ernst equation.
    # B = S_ss / (M0 * sin(theta)) where S_ss is the pre-contrast steady state.
    B = (1 - E10) / (1 - np.cos(theta) * E10)

    # A = normalised signal relative to pre-contrast baseline
    A = B * s / s0

    # Invert the Ernst equation to recover R1(t) from the observed signal ratio A.
    # This is the QIBA-recommended approach (Tofts et al. 1999 appendix).
    r1 = (-1 / tr) * np.log((1 - A) / (1 - np.cos(theta) * A))
    return r1

def convert_r1_to_conc(r1, r10, r=4.5, hct=0.45):
    # r=4.5 is Gd-DTPA at 3T (see pydce/params.py RELAXIVITY_TABLE).
    # Pass r=get_relaxivity(agent, field_T) for other agents/fields.
    '''
    Convert R1 (effective) to concentration

    Parameters
    ----------
    r1 : np.array
        R1eff values
    r10 : np.array
        Pre-contrast R1 values
    r : float
        Gd relaxativity constant (in units of mmol^-1 s^-1)
    hct : float
        Hematocrit, as a percent in the range [0,1]

    Notes
    -----
    If r1 has one additional dimension than r10, r10 will be tiled across
    the extra dimension.
    '''
    # If the dimensions are off by one, pad the array along the extra
    # dimension. Otherwise, throw an error.
    # Broadcast R10 to match R1 shape if they differ by one dimension
    r10 = pad_to_size(r10, r1.shape)

    # Linear fast-exchange relationship: ΔR1 = r1_relaxivity * [Gd]_plasma
    # For tissue voxels hct=0; for blood voxels divide by (1-Hct) to
    # convert from blood to plasma concentration.
    return (r1 - r10) / (r * (1 - hct))

def convert_dce_to_conc(dce, tpidx, r10, theta, tr, r, hct, s0=None):
    '''
    Convert signal intensities DCE image to conc values using
    the method outlined in the QIBA specification

    Parameters
    ----------
    dce : np.array
        DCE image. Should be a 4D image (x-y-z-time)
    tpidx : int
        Index of last pre-contrast timepoint in DCE image
    r10 : np.array
        R10 (or 1/T10) map. Should be a 3D image matching the size of the first
        three dimensions of `dce`
    theta : float
        Flip angle of the DCE acquisition
    tr : float
        Repetition time of the DCE acquisition
    r : float
        Gd relaxativity constant
    hct : float
        Hematocrit

    Returns
    -------
    ct : np.array

    '''
    dcesz = dce.shape
    s = dce.reshape((np.prod(dce.shape[0:3]), dce.shape[3]))

    # S0: mean pre-contrast signal intensity per voxel, used as the
    # reference baseline for normalising the dynamic signal.
    if s0 is None:
        s0 = np.mean(s[:,0:tpidx], axis=1)
        s0 = s0.reshape((np.prod(s0.shape),))
        s0 = np.tile(s0, (s.shape[-1], 1)).T
    else:
        s0 = np.tile(s0, s.shape)

    # Pad r10 to be the same size as s
    r10 = r10.reshape((np.prod(r10.shape),))
    r10 = np.tile(r10, (s.shape[-1], 1)).T

    # Ernst equation factors (same derivation as convert_signal_to_r1)
    E10 = np.exp(-tr * r10)
    B   = (1 - E10) / (1 - np.cos(theta) * E10)
    A   = B * s / s0

    # Invert Ernst equation → time-varying R1(t) at each frame
    t1t = (-1 / tr) * np.log((1 - A) / (1 - np.cos(theta) * A))
    t1t = 1 / t1t   # R1(t) = 1 / T1(t)

    # ΔR1 → [Gd] via the linear relaxivity relationship
    ct = ((1 / t1t) - r10) / (r * (1 - hct))
    ct = ct.reshape(dcesz)   # restore original 4-D spatial shape

    return ct


def beaumont(dce, tpidx, r10, theta, tr, r, hct):
    '''
    Converting signal intensities to T1 values using the method of Beaumont

    Parameters
    ----------
    dce : np.array
        DCE image. Should be a 4D image (x-y-z-time)
    tpidx : int
        Index of last pre-contrast timepoint in DCE image
    r10 : np.array
        R10 (or 1/T10) map. Should be a 3D image matching the size of the first
        three dimensions of `dce`
    theta : float
        Flip angle of the DCE acquisition
    tr : float
        Repetition time of the DCE acquisition
    r : float
        Gd relaxativity constant
    hct : float
        Hematocrit
    '''
    # Flatten to (N_voxels, N_timepoints) for vectorised computation
    s = dce.reshape((np.prod(dce.shape[0:3]), dce.shape[3]))

    # Pre-contrast baseline signal per voxel
    s_baseline = np.mean(s[:, 0:tpidx], axis=1)

    # Beaumont's simplified S0 estimate assumes fully relaxed magnetisation.
    # Unlike the QIBA method, this does NOT require a separate T10 map —
    # it derives S0 directly from the pre-contrast signal and the known
    # T10 (via r10).  Suitable when T10 is assumed uniform.
    s0 = s_baseline / (1 - np.exp(-tr * r10))

    # Invert the saturation-recovery-like model to get T1(t) at each frame
    t1 = -tr / np.log(1 - (s / s0))
    r1 = 1 / t1

    # ΔR1 → [Gd] via linear relaxivity (no Hct correction for tissue voxels)
    ct = (r1 - r10) / (r * (1 - hct))

    return ct


def calculate_iaugcbn(t, cp, ct, ti=0, tf=90, contrast_index=None):
    '''
    Calculate integrated area under the gadolinium concentration curve (IAUGCbn)

    Parameters
    ----------
    t : np.array
        Time vector (in seconds)
    cp : np.array
        Vascular input function curve, in units of [Gd]
    ct : np.array
        Tissue curve, in units of [Gd]
    cp_baseline_index : int, optional
        Index of baseline timepoint in cp. If not provided, it will be
        determined from the cp array.
    ct_baseline_index : int, optional
        Index of baseline timepoint in ct. If not provided, it will be
        determined from the ct array.

    Returns
    -------
    iaugcbn : np.array
        IAUGCbn
    '''
    # Check inputs
    if contrast_index is None:
        contrast_index = determine_contrast_index(cp)

    # Calculate the offset between all timepoints and the contrast timepoint
    tdiff = t - t[contrast_index]

    # Determine start and indices by finding where tdiff >= ti, and tdiff <= tf
    start_index = np.where(tdiff >= ti)[0][0]
    final_index = np.where(tdiff <= tf)[0][-1]

    # Vascular input function AUC from ti -> tf seconds post-baseline
    cp_auc = _trapz(cp[start_index:final_index], t[start_index:final_index])
    ct_auc = _trapz(ct[:, start_index:final_index], t[start_index:final_index])
    return ct_auc / cp_auc


def determine_contrast_index(y):
    '''
    Given an array (or vector) with a DCE curve, find the timepoint at which
    the contrast agent first passes by

    Parameters
    ----------
    y : np.array
        Should be a one-dimensional vector. If not, we assume the final
        dimension is time and average the remaining dimensions to create a
        one-dimensional vector

    Returns
    -------
    index : int
        Index at which the contrast agent begins to pass by
    '''
    if y.ndim > 1:
        y = np.squeeze(y)
        y = np.reshape(y, (np.prod(y.shape[:-1]), y.shape[-1]))
        y = np.mean(y, axis=0)
    # First derivative of the mean curve
    ydiff = np.diff(y)

    # Start at the frame of steepest signal rise — this is near (but usually
    # slightly after) the true contrast arrival because the bolus needs a few
    # frames to ramp up.
    max_idx = np.where(ydiff == np.max(ydiff))[0][0]

    # Walk backwards from the peak derivative to find where the rise began:
    # keep stepping left as long as there are earlier frames where the
    # derivative is less than half the peak.  This heuristic locates the
    # frame just before the signal starts climbing.
    while True:
        new_idx = np.where(ydiff[0:max_idx] < ydiff[max_idx] / 2)[0]
        if new_idx.size > 0:
            max_idx = new_idx[-1]
        else:
            break
    return max_idx


def calculate_iaugcbn_bins(t, cp, ct, bins, contrast_index=None):
    '''
    Calculate IAUGCbn over a series of user-defined time bins.

    Each bin is an (ti, tf) interval in seconds relative to contrast arrival,
    matching the convention of calculate_iaugcbn.  The function calls
    calculate_iaugcbn once per bin and stacks the results so callers get a
    map per bin rather than a single integrated value.

    Parameters
    ----------
    t : np.ndarray, shape (N_tp,)
        Time vector in seconds.
    cp : np.ndarray, shape (N_tp,)
        Plasma concentration (AIF), same units as ct.
    ct : np.ndarray, shape (N_voxels, N_tp)
        Tissue concentration curves, one row per voxel.
    bins : list of (float, float)
        Time bin edges in seconds relative to contrast arrival, e.g.
        [(0, 30), (30, 60), (60, 90)].  Bins may overlap.
        Each bin follows the same (ti, tf) convention as calculate_iaugcbn:
        ti=0 means the contrast arrival timepoint.
    contrast_index : int or None
        Index of contrast arrival in t.  Auto-detected if None.

    Returns
    -------
    iaugcbn_bins : np.ndarray, shape (N_voxels, N_bins)
        IAUGCbn value per voxel per bin.
    bin_labels : list of str
        Human-readable label for each bin, e.g. ['IAUGCBN_0-30s', ...].

    Raises
    ------
    ValueError
        If a bin edge falls outside the acquisition window.
    '''
    if contrast_index is None:
        contrast_index = determine_contrast_index(cp)

    t_post_max = (t - t[contrast_index]).max()
    for ti, tf in bins:
        if tf > t_post_max + 1e-6:
            raise ValueError(
                f'Bin end {tf:.1f} s exceeds acquisition window '
                f'({t_post_max:.1f} s post-contrast). '
                'Shorten the bin or check your time vector.'
            )

    N_voxels = ct.shape[0]
    N_bins   = len(bins)
    iaugcbn_bins = np.zeros((N_voxels, N_bins), dtype=np.float64)
    bin_labels   = []

    for b, (ti, tf) in enumerate(bins):
        iaugcbn_bins[:, b] = calculate_iaugcbn(
            t, cp, ct,
            ti=ti, tf=tf,
            contrast_index=contrast_index,
        )
        bin_labels.append(f'IAUGCBN_{ti:.0f}-{tf:.0f}s')

    return iaugcbn_bins, bin_labels
