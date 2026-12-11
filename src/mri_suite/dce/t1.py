
__all__ = [
    "calculate_t1_from_vfa",
    "register_vfa_series",
]


import logging

import numpy as np
from scipy.optimize import curve_fit

from mri_suite.core.fitting import FIT_ERRORS

from .io import dicom_read

logger = logging.getLogger(__name__)


def read_vfa(in_dir):
    '''
    Read variable flip angle acquisition.

    Parameters
    ----------
    in_dir : str
        Path to input directory containing data.

    Returns
    -------
    img : np.array
        Image array with coordinates (x, y, z, angles).
    angles : np.array
        Flip angles corresponding to the last dimension of img.
    '''
    img, dcm = dicom_read(in_dir, sort_by='FlipAngle')
    angles = np.array([float(getattr(x, 'FlipAngle')) for x in dcm])
    return img, angles



def register_vfa_series(im: 'np.ndarray', type_of_transform: str = 'Rigid') -> 'np.ndarray':
    """
    Register each flip-angle volume in a VFA series to the first.

    Motion between flip-angle acquisitions is common (especially for
    multi-breath-hold or free-breathing cardiac protocols) and causes
    systematic T1 errors because the linearised VFA fit assumes all volumes
    come from the same voxel location.  Registration corrects this before
    T1 fitting.

    Uses ANTsPy QuickRigid by default, which is appropriate for inter-scan
    head motion.  For body imaging where deformation is present, consider
    'SyN' or 'Affine'.

    Parameters
    ----------
    im : np.ndarray, shape (x, y, z, n_angles)
        VFA image stack.
    type_of_transform : str
        ANTs registration type.  Default 'Rigid'.

    Returns
    -------
    registered : np.ndarray, same shape as im.
    """
    import ants
    from tqdm import tqdm

    registered = im.copy()
    # First volume is the reference; register all others to it
    fixed = ants.from_numpy(im[:, :, :, 0].astype(np.float32))

    for i in tqdm(range(1, im.shape[-1]), desc='VFA registration'):
        moving = ants.from_numpy(im[:, :, :, i].astype(np.float32))
        result = ants.registration(
            fixed=fixed,
            moving=moving,
            type_of_transform=type_of_transform,
        )
        registered[:, :, :, i] = result['warpedmovout'].numpy()

    return registered


def calculate_t1_from_vfa(im, angles, TR, b1_map=None):
    '''
    Calculate T1 map from variable flip-angle (VFA) series.

    Uses the Deoni linearised form:
        S/sin(alpha) = E1 * (S/tan(alpha)) + M0*(1-E1)

    where E1 = exp(-TR/T1).

    Parameters
    ----------
    im : np.array
        VFA image stack, shape (x, y, z, n_angles).
    angles : np.array
        Flip angles in degrees. Length must equal im.shape[3].
    TR : float
        Repetition time (same units as T1, typically ms or s).

    Returns
    -------
    r10 : np.array
        R1 (= 1/T1) map, shape (x, y, z).
    s0 : np.array
        Proton-density scaled signal map, shape (x, y, z).
    '''
    if len(angles) != im.shape[-1]:
        raise ValueError(
            f'Length of angles ({len(angles)}) must equal the 4th dimension of '
            f'the input image ({im.shape[-1]})'
        )

    spatial_shape = im.shape[:3]                          # (x, y, z)
    vals = im.reshape((np.prod(spatial_shape), im.shape[3]))
    sc   = np.nanmax(np.abs(vals))
    if not np.isfinite(sc) or sc == 0:
        sc = 1.0
    vals = vals / sc

    nan_idx  = np.all(np.isnan(vals), axis=1)
    zero_idx = np.all(vals == 0, axis=1)
    skip_idx = nan_idx | zero_idx

    # When a voxel-wise B1 map is given, each voxel has its own effective
    # flip angles; we fall back to a slower per-voxel loop in that case.
    # Skipped (all-zero / all-NaN) and failed voxels stay NaN rather than
    # getting a made-up R10 from a clipped E1.
    angles = np.asarray(angles, dtype=float)
    res = np.full((vals.shape[0], 2), np.nan)
    b1_arr = None if b1_map is None else np.asarray(b1_map, dtype=float)
    per_voxel_b1 = b1_arr is not None and b1_arr.ndim >= 3
    if per_voxel_b1:
        b1_flat = b1_arr.reshape(-1)
    elif b1_arr is not None:
        angles = angles * float(b1_arr)
    n_failed = 0
    for vox_idx in np.where(~skip_idx)[0]:
        eff_angles = angles * float(b1_flat[vox_idx]) if per_voxel_b1 else angles
        try:
            res[vox_idx] = _fit_t1(vals[vox_idx], angles=eff_angles)
        except FIT_ERRORS:
            n_failed += 1
    if n_failed:
        logger.warning(
            "VFA T1 fit: %d of %d voxels failed and are NaN in the R10 and S0 maps.",
            n_failed, int((~skip_idx).sum()),
        )

    # E1 = res[:, 0];  b = res[:, 1].  E1 outside (0, 1) has no finite T1.
    E1  = res[:, 0]
    ok  = np.isfinite(E1) & (E1 > 0) & (E1 < 1)
    E1s = np.where(ok, E1, 0.5)
    r10 = np.where(ok, -np.log(E1s) / TR, np.nan).reshape(spatial_shape)
    s0  = np.where(ok, res[:, 1] / (1 - E1s) * sc, np.nan).reshape(spatial_shape)
    return r10, s0


def _fit_t1(vals, angles=None, p0=None):
    '''
    Linearised VFA fit for a single voxel.

    Fits:  S/sin(alpha) = E1 * (S/tan(alpha)) + M0*(1-E1)

    Parameters
    ----------
    vals : np.array
        1-D signal intensities for a single voxel.
    angles : np.array
        Flip angles in degrees.
    p0 : array-like, optional
        Initial parameters [E1, M0*(1-E1)] for curve_fit.

    Returns
    -------
    coef : np.array
        [E1, M0*(1-E1)]
    '''
    angles_rad = np.deg2rad(angles)
    vsin = vals / np.sin(angles_rad)
    vtan = vals / np.tan(angles_rad)
    if not np.all(np.isfinite(vals)):
        raise ValueError('non-finite signal')
    coef, _ = curve_fit(linear, vtan, vsin, p0=p0)
    return coef


def linear(x, m, b):
    '''Simple linear model: y = m*x + b'''
    return m * x + b
