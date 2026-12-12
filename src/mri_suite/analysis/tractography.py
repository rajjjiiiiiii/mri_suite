"""
DTI Streamline Tractography — FACT and RK4 Propagation
=======================================================
Deterministic streamline tractography from diffusion tensor imaging (DTI)
using two propagation schemes:

  Method  | Description
  --------|--------------------------------------------------------------
  FACT    | Fiber Assignment by Continuous Tracking (nearest-neighbour PEV)
  RK4     | 4th-order Runge-Kutta with trilinear PEV interpolation

Primary Eigenvector (PEV)
--------------------------
The diffusion tensor D is a 3x3 symmetric positive-definite matrix.  Its
eigendecomposition yields:

    D v_i = lambda_i v_i,   lambda_1 >= lambda_2 >= lambda_3

The PEV v_1 (eigenvector corresponding to lambda_1) is the local fibre
direction.  For each voxel the tensor is reconstructed from its six unique
upper-triangular elements [Dxx, Dxy, Dxz, Dyy, Dyz, Dzz] and the PEV
extracted via numpy.linalg.eigh.

FACT Algorithm (Mori 1999)
---------------------------
1. Seed a streamline at position p in mm space.
2. Look up the PEV at the current voxel (nearest-neighbour).
3. Check orientation consistency: flip if dot(PEV, prev_direction) < 0.
4. Advance:  p <- p + step_mm * PEV
5. Stop when any criterion is met (see table below).
6. Propagate in both directions from the seed; concatenate.

RK4 Algorithm (Basser 2000)
-----------------------------
Uses trilinear interpolation of the PEV field:

    k1 = h * F(p)
    k2 = h * F(p + k1/2)   [direction-flipped if needed]
    k3 = h * F(p + k2/2)
    k4 = h * F(p + k3)
    p  <- p + (k1 + 2*k2 + 2*k3 + k4) / 6

where h = step_mm and F(p) is the direction-consistent trilinear-interpolated
PEV at position p.

Stopping Criteria
------------------
  Criterion                   | Default
  ----------------------------|--------
  FA < fa_threshold           | 0.2
  angle > angle_threshold_deg | 45 deg
  outside brain mask          | (if provided)
  length > max_length_mm      | 200 mm

Tract Statistics
-----------------
  tract_profile  — resample streamline to n_points along arc length,
                   sample scalar map at each point
  bundle_statistics — mean/std FA and length across a bundle

Parallelism
-----------
generate_streamlines currently uses n_threads=1 (serial loop).  For
parallel expansion, replace the loop with a joblib.Parallel call:

    from joblib import Parallel, delayed
    results = Parallel(n_jobs=n_threads)(
        delayed(_track_one)(pev_field, fa_map, seed, method, kwargs)
        for seed in seeds_mm
    )

Quick start
-----------
    import numpy as np
    from mri_suite.analysis.tractography import (extract_primary_eigenvector,
                               generate_streamlines, bundle_statistics)

    # tensor_array: (x,y,z,6) — [Dxx,Dxy,Dxz,Dyy,Dyz,Dzz]
    pev   = extract_primary_eigenvector(tensor_array)
    trks  = generate_streamlines(pev, fa_map, seeds_mm, method="rk4")
    stats = bundle_statistics(trks, fa_map, voxel_size=(1.5,1.5,1.5))

References
----------
Mori S, Crain BJ, Chacko VP, van Zijl PC (1999) Three-dimensional tracking
  of axonal projections in the brain by magnetic resonance imaging.
  Ann Neurol 45:265-269.

Basser PJ, Pajevic S, Pierpaoli C, Duda J, Aldroubi A (2000) In vivo fiber
  tractography using DT-MRI data.  Magn Reson Med 44:625-632.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
from scipy.ndimage import map_coordinates

logger = logging.getLogger(__name__)

# ============================================================================
# Public API
# ============================================================================
__all__ = [
    "extract_primary_eigenvector",
    "track_streamline_fact",
    "track_streamline_rk4",
    "generate_streamlines",
    "tract_profile",
    "bundle_statistics",
    "Tractogram",
]


# ============================================================================
# Tensor utilities
# ============================================================================


def extract_primary_eigenvector(tensor_array: np.ndarray) -> np.ndarray:
    """
    Extract the primary eigenvector (PEV) at each voxel of a DTI tensor array.

    Parameters
    ----------
    tensor_array : np.ndarray, shape (x, y, z, 6)
        Upper-triangular diffusion tensor elements ordered as
        [Dxx, Dxy, Dxz, Dyy, Dyz, Dzz] per voxel (mm^2/s).

    Returns
    -------
    pev_field : np.ndarray, shape (x, y, z, 3)
        Unit primary eigenvector at each voxel.  Zero vector at voxels
        where the tensor is degenerate or non-positive-definite.

    Notes
    -----
    Uses numpy.linalg.eigh (symmetric eigen-decomposition) which guarantees
    real eigenvalues in ascending order.  The PEV corresponds to the *last*
    eigenvalue (largest).
    """
    tensor_array = np.asarray(tensor_array, dtype=np.float64)
    if tensor_array.ndim != 4 or tensor_array.shape[-1] != 6:
        raise ValueError(f"tensor_array must have shape (x,y,z,6), got {tensor_array.shape}")
    nx, ny, nz = tensor_array.shape[:3]

    # Unpack upper-triangular elements
    Dxx = tensor_array[..., 0]
    Dxy = tensor_array[..., 1]
    Dxz = tensor_array[..., 2]
    Dyy = tensor_array[..., 3]
    Dyz = tensor_array[..., 4]
    Dzz = tensor_array[..., 5]

    # Build symmetric tensor matrix for all voxels: shape (x,y,z,3,3)
    D_mat = np.zeros((nx, ny, nz, 3, 3), dtype=np.float64)
    D_mat[..., 0, 0] = Dxx
    D_mat[..., 0, 1] = Dxy
    D_mat[..., 0, 2] = Dxz
    D_mat[..., 1, 0] = Dxy
    D_mat[..., 1, 1] = Dyy
    D_mat[..., 1, 2] = Dyz
    D_mat[..., 2, 0] = Dxz
    D_mat[..., 2, 1] = Dyz
    D_mat[..., 2, 2] = Dzz

    # Flatten spatial dims for batched eigh
    flat_mats = D_mat.reshape(-1, 3, 3)  # (N, 3, 3)
    try:
        eigvals, eigvecs = np.linalg.eigh(flat_mats)  # eigvals ascending
    except np.linalg.LinAlgError:
        logger.warning("eigh failed on the tensor array; returning zero PEVs.")
        return np.zeros((nx, ny, nz, 3), dtype=np.float32)

    # PEV = eigenvector of largest eigenvalue (last column of eigvecs)
    pev_flat = eigvecs[:, :, -1]  # (N, 3)

    # Normalise (eigh already returns unit vectors, but guard for numerics)
    norms = np.linalg.norm(pev_flat, axis=-1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    pev_flat = pev_flat / norms

    # Zero out voxels where the largest eigenvalue is non-positive
    max_eval = eigvals[:, -1]  # (N,)
    mask_bad = max_eval <= 0
    pev_flat[mask_bad] = 0.0

    return pev_flat.reshape(nx, ny, nz, 3).astype(np.float32)


# ============================================================================
# Interpolation helpers
# ============================================================================


def _mm_to_vox(pos_mm: np.ndarray, voxel_size: tuple) -> np.ndarray:
    """Convert mm coordinates to voxel indices (continuous)."""
    return pos_mm / np.asarray(voxel_size, dtype=np.float64)


def _pev_nn(
    pev_field: np.ndarray,
    pos_vox: np.ndarray,
) -> np.ndarray:
    """
    Nearest-neighbour PEV lookup.

    Parameters
    ----------
    pev_field : (x, y, z, 3)
    pos_vox   : (3,) continuous voxel coordinate

    Returns
    -------
    pev : (3,) float64, or zero vector if out of bounds
    """
    shape = pev_field.shape[:3]
    ix = int(round(pos_vox[0]))
    iy = int(round(pos_vox[1]))
    iz = int(round(pos_vox[2]))
    if (0 <= ix < shape[0]) and (0 <= iy < shape[1]) and (0 <= iz < shape[2]):
        return pev_field[ix, iy, iz].astype(np.float64)
    return np.zeros(3, dtype=np.float64)


def _pev_trilinear(
    pev_field: np.ndarray,
    pos_vox: np.ndarray,
) -> np.ndarray:
    """
    Trilinear interpolation of the PEV field at a continuous voxel position.

    Uses scipy.ndimage.map_coordinates with order=1 (trilinear) and
    mode='nearest' to handle boundary voxels gracefully.

    Parameters
    ----------
    pev_field : (x, y, z, 3)
    pos_vox   : (3,) continuous voxel coordinate

    Returns
    -------
    pev : (3,) float64, normalised unit vector (or zero if degenerate)
    """
    pev_field.shape[:3]
    # Return nearest-boundary PEV rather than zero for slightly off-grid positions
    coords = np.array([[pos_vox[0]], [pos_vox[1]], [pos_vox[2]]])
    pev = np.empty(3, dtype=np.float64)
    for i in range(3):
        pev[i] = float(
            map_coordinates(
                pev_field[..., i].astype(np.float64),
                coords,
                order=1,
                mode="nearest",
            )[0]
        )
    norm = np.linalg.norm(pev)
    if norm > 1e-10:
        return pev / norm
    # Fallback: nearest-neighbour
    return _pev_nn(pev_field, pos_vox)


def _fa_at(
    fa_map: np.ndarray,
    pos_vox: np.ndarray,
) -> float:
    """Nearest-neighbour FA lookup; returns 0.0 if out of bounds."""
    shape = fa_map.shape
    ix = int(round(pos_vox[0]))
    iy = int(round(pos_vox[1]))
    iz = int(round(pos_vox[2]))
    if (0 <= ix < shape[0]) and (0 <= iy < shape[1]) and (0 <= iz < shape[2]):
        return float(fa_map[ix, iy, iz])
    return 0.0


def _in_mask(
    brain_mask: np.ndarray | None,
    pos_vox: np.ndarray,
) -> bool:
    """Return True if pos is inside the brain mask (or if mask is None)."""
    if brain_mask is None:
        return True
    shape = brain_mask.shape
    ix = int(round(pos_vox[0]))
    iy = int(round(pos_vox[1]))
    iz = int(round(pos_vox[2]))
    if (0 <= ix < shape[0]) and (0 <= iy < shape[1]) and (0 <= iz < shape[2]):
        return bool(brain_mask[ix, iy, iz])
    return False


def _in_bounds(pos_vox: np.ndarray, shape: tuple) -> bool:
    """Return True if pos_vox is within the array bounds."""
    return 0 <= pos_vox[0] < shape[0] and 0 <= pos_vox[1] < shape[1] and 0 <= pos_vox[2] < shape[2]


# ============================================================================
# Single-direction propagation kernel
# ============================================================================


def _propagate_one_direction(
    pev_field: np.ndarray,
    fa_map: np.ndarray,
    start_mm: np.ndarray,
    direction: np.ndarray,
    voxel_size: tuple,
    step_mm: float,
    fa_threshold: float,
    angle_threshold_deg: float,
    max_length_mm: float,
    brain_mask: np.ndarray | None,
    method: str,
) -> list[np.ndarray]:
    """
    Propagate a streamline in one direction from start_mm.

    Parameters
    ----------
    direction : (3,) initial propagation direction (unit vector)
    method    : 'fact' or 'rk4'

    Returns
    -------
    points : list of (3,) mm positions along the streamline
    """
    cos_thresh = float(np.cos(np.deg2rad(angle_threshold_deg)))
    shape = pev_field.shape[:3]
    vs = np.asarray(voxel_size, dtype=np.float64)

    points: list[np.ndarray] = []
    pos_mm = start_mm.copy().astype(np.float64)
    prev_dir = direction.copy().astype(np.float64)
    total_length = 0.0

    while True:
        pos_vox = pos_mm / vs

        # Bounds / mask checks
        if not _in_bounds(pos_vox, shape):
            break
        if not _in_mask(brain_mask, pos_vox):
            break

        # FA check
        fa = _fa_at(fa_map, pos_vox)
        if fa < fa_threshold:
            break

        # Length check
        if total_length > max_length_mm:
            break

        points.append(pos_mm.copy())

        # Compute step
        if method == "fact":
            pev = _pev_nn(pev_field, pos_vox)
        else:  # rk4
            pev = _pev_rk4_step(pev_field, pos_mm, prev_dir, vs, step_mm)

        if np.linalg.norm(pev) < 1e-10:
            break

        # Orientation flip for consistency
        if np.dot(pev, prev_dir) < 0:
            pev = -pev

        # Angle check (for subsequent steps)
        if len(points) > 1:
            dot = float(np.dot(pev, prev_dir))
            if dot < cos_thresh:
                break

        prev_dir = pev / np.linalg.norm(pev)

        if method == "fact":
            step = step_mm * prev_dir
        else:
            # For RK4, the step was computed in _pev_rk4_step;
            # here we just advance by step_mm * direction
            step = step_mm * prev_dir

        pos_mm = pos_mm + step
        total_length += step_mm

    return points


def _pev_rk4_step(
    pev_field: np.ndarray,
    pos_mm: np.ndarray,
    prev_dir: np.ndarray,
    vs: np.ndarray,
    step_mm: float,
) -> np.ndarray:
    """
    Compute the RK4-weighted direction at pos_mm.

    Evaluates the PEV field via trilinear interpolation at four positions
    and returns the combined direction (not yet scaled by step_mm).

    Parameters
    ----------
    pos_mm   : current position in mm
    prev_dir : previous unit direction for orientation flipping
    vs       : voxel size array (3,)
    step_mm  : step size (h)

    Returns
    -------
    combined_dir : (3,) unit direction vector
    """
    h = step_mm

    def _get_dir(p_mm: np.ndarray, ref: np.ndarray) -> np.ndarray:
        p_vox = p_mm / vs
        d = _pev_trilinear(pev_field, p_vox)
        if np.dot(d, ref) < 0:
            d = -d
        return d

    k1 = h * _get_dir(pos_mm, prev_dir)
    k2 = h * _get_dir(pos_mm + k1 / 2, prev_dir)
    k3 = h * _get_dir(pos_mm + k2 / 2, prev_dir)
    k4 = h * _get_dir(pos_mm + k3, prev_dir)

    combined = (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    norm = np.linalg.norm(combined)
    if norm < 1e-10:
        return np.zeros(3, dtype=np.float64)
    return combined / norm


# ============================================================================
# Public tractography functions
# ============================================================================


def track_streamline_fact(
    pev_field: np.ndarray,
    fa_map: np.ndarray,
    seed_mm: np.ndarray | list,
    voxel_size: tuple = (1, 1, 1),
    step_mm: float = 0.5,
    fa_threshold: float = 0.2,
    angle_threshold_deg: float = 45.0,
    max_length_mm: float = 200.0,
    brain_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """
    FACT (Fiber Assignment by Continuous Tracking) streamline propagation.

    Nearest-neighbour PEV lookup at each step.  Propagates bidirectionally
    from the seed, then concatenates the two half-streamlines.

    Parameters
    ----------
    pev_field : np.ndarray, shape (x, y, z, 3)
        Primary eigenvector field (unit vectors).
    fa_map : np.ndarray, shape (x, y, z)
        Fractional anisotropy map [0, 1].
    seed_mm : array-like, shape (3,)
        Seed point in mm space.
    voxel_size : tuple of 3 floats
        Voxel dimensions in mm (default: isotropic 1 mm).
    step_mm : float
        Step size in mm (default: 0.5 mm).
    fa_threshold : float
        Minimum FA to continue tracking (default: 0.2).
    angle_threshold_deg : float
        Maximum turning angle per step in degrees (default: 45 deg).
    max_length_mm : float
        Maximum allowed streamline length in mm (default: 200 mm).
    brain_mask : np.ndarray or None
        Boolean brain mask, shape (x, y, z).  None disables mask check.

    Returns
    -------
    streamline : np.ndarray, shape (N, 3) or None
        Streamline as mm coordinates.  Returns None if the seed voxel
        fails any stopping criterion.
    """
    seed_mm = np.asarray(seed_mm, dtype=np.float64)
    vs = np.asarray(voxel_size, dtype=np.float64)
    seed_vox = seed_mm / vs
    shape = pev_field.shape[:3]

    # Validate seed
    if not _in_bounds(seed_vox, shape):
        return None
    if not _in_mask(brain_mask, seed_vox):
        return None
    if _fa_at(fa_map, seed_vox) < fa_threshold:
        return None

    # Initial direction from seed voxel PEV
    init_dir = _pev_nn(pev_field, seed_vox).astype(np.float64)
    norm = np.linalg.norm(init_dir)
    if norm < 1e-10:
        return None
    init_dir /= norm

    # Forward direction
    fwd = _propagate_one_direction(
        pev_field,
        fa_map,
        seed_mm,
        init_dir,
        voxel_size,
        step_mm,
        fa_threshold,
        angle_threshold_deg,
        max_length_mm,
        brain_mask,
        "fact",
    )

    # Backward direction
    bwd = _propagate_one_direction(
        pev_field,
        fa_map,
        seed_mm,
        -init_dir,
        voxel_size,
        step_mm,
        fa_threshold,
        angle_threshold_deg,
        max_length_mm,
        brain_mask,
        "fact",
    )

    # Concatenate: reverse bwd (excluding seed to avoid duplicate), then fwd
    if bwd:
        points = list(reversed(bwd[1:])) + fwd
    else:
        points = fwd

    if len(points) < 2:
        return None

    return np.stack(points, axis=0).astype(np.float32)


def track_streamline_rk4(
    pev_field: np.ndarray,
    fa_map: np.ndarray,
    seed_mm: np.ndarray | list,
    voxel_size: tuple = (1, 1, 1),
    step_mm: float = 0.5,
    fa_threshold: float = 0.2,
    angle_threshold_deg: float = 45.0,
    max_length_mm: float = 200.0,
    brain_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """
    RK4 (4th-order Runge-Kutta) streamline propagation.

    Trilinear interpolation of the PEV field at four intermediate positions
    per step.  Propagates bidirectionally from the seed.

    Parameters
    ----------
    pev_field : np.ndarray, shape (x, y, z, 3)
    fa_map : np.ndarray, shape (x, y, z)
    seed_mm : array-like, shape (3,)
    voxel_size : tuple of 3 floats
    step_mm : float
    fa_threshold : float
    angle_threshold_deg : float
    max_length_mm : float
    brain_mask : np.ndarray or None

    Returns
    -------
    streamline : np.ndarray, shape (N, 3) or None
    """
    seed_mm = np.asarray(seed_mm, dtype=np.float64)
    vs = np.asarray(voxel_size, dtype=np.float64)
    seed_vox = seed_mm / vs
    shape = pev_field.shape[:3]

    if not _in_bounds(seed_vox, shape):
        return None
    if not _in_mask(brain_mask, seed_vox):
        return None
    if _fa_at(fa_map, seed_vox) < fa_threshold:
        return None

    init_dir = _pev_trilinear(pev_field, seed_vox).astype(np.float64)
    norm = np.linalg.norm(init_dir)
    if norm < 1e-10:
        return None
    init_dir /= norm

    fwd = _propagate_one_direction(
        pev_field,
        fa_map,
        seed_mm,
        init_dir,
        voxel_size,
        step_mm,
        fa_threshold,
        angle_threshold_deg,
        max_length_mm,
        brain_mask,
        "rk4",
    )

    bwd = _propagate_one_direction(
        pev_field,
        fa_map,
        seed_mm,
        -init_dir,
        voxel_size,
        step_mm,
        fa_threshold,
        angle_threshold_deg,
        max_length_mm,
        brain_mask,
        "rk4",
    )

    if bwd:
        points = list(reversed(bwd[1:])) + fwd
    else:
        points = fwd

    if len(points) < 2:
        return None

    return np.stack(points, axis=0).astype(np.float32)


def generate_streamlines(
    pev_field: np.ndarray,
    fa_map: np.ndarray,
    seeds_mm: np.ndarray | list,
    method: str = "fact",
    n_threads: int = 1,
    **kwargs,
) -> list[np.ndarray]:
    """
    Generate streamlines from a list of seed points.

    Parameters
    ----------
    pev_field : np.ndarray, shape (x, y, z, 3)
        Primary eigenvector field.
    fa_map : np.ndarray, shape (x, y, z)
        Fractional anisotropy map.
    seeds_mm : array-like, shape (N, 3)
        Seed points in mm space.
    method : str
        'fact' (default) or 'rk4'.
    n_threads : int
        Currently only 1 is supported.  For parallel expansion see module
        docstring (joblib.Parallel).
    **kwargs
        Passed to track_streamline_fact or track_streamline_rk4.
        Supported keys: voxel_size, step_mm, fa_threshold,
        angle_threshold_deg, max_length_mm, brain_mask.

    Returns
    -------
    streamlines : list of np.ndarray
        One array of shape (N_i, 3) per valid seed; invalid seeds
        (FA below threshold, outside mask) are silently dropped.
    """
    method = method.lower()
    if method not in ("fact", "rk4"):
        raise ValueError(f"method must be 'fact' or 'rk4', got '{method}'")
    if n_threads != 1:
        warnings.warn(
            "n_threads > 1 not yet implemented; running serially.  "
            "See module docstring for joblib expansion.",
            UserWarning,
            stacklevel=2,
        )

    track_fn = track_streamline_fact if method == "fact" else track_streamline_rk4
    seeds_mm = np.asarray(seeds_mm, dtype=np.float64)
    if seeds_mm.ndim == 1:
        seeds_mm = seeds_mm[np.newaxis, :]

    streamlines: list[np.ndarray] = []
    n_seeds = len(seeds_mm)
    logger.info(f"[tractography] Tracking {n_seeds} seeds with method='{method}' …")

    for idx, seed in enumerate(seeds_mm):
        if idx % 1000 == 0 and idx > 0:
            logger.info(f"  {idx} / {n_seeds} seeds processed")
        sl = track_fn(pev_field, fa_map, seed, **kwargs)
        if sl is not None:
            streamlines.append(sl)

    logger.info(f"[tractography] Done. {len(streamlines)}/{n_seeds} valid streamlines.")
    return streamlines


# ============================================================================
# Tract statistics
# ============================================================================


def tract_profile(
    streamline: np.ndarray,
    scalar_map: np.ndarray,
    voxel_size: tuple = (1, 1, 1),
    n_points: int = 100,
) -> np.ndarray:
    """
    Sample a scalar map along a streamline using arc-length parameterisation.

    The streamline is resampled to n_points equally-spaced positions along its
    arc length.  The scalar value at each resampled position is obtained by
    nearest-neighbour lookup in the provided scalar map.

    Parameters
    ----------
    streamline : np.ndarray, shape (N, 3)
        Streamline point coordinates in mm.
    scalar_map : np.ndarray, shape (x, y, z)
        Scalar image to sample (e.g. FA, MD).
    voxel_size : tuple of 3 floats
        Voxel dimensions in mm.
    n_points : int
        Number of equally-spaced points to resample to (default: 100).

    Returns
    -------
    profile : np.ndarray, shape (n_points,)
        Scalar values along the resampled streamline.
    """
    streamline = np.asarray(streamline, dtype=np.float64)
    if streamline.ndim != 2 or streamline.shape[1] != 3:
        raise ValueError(f"streamline must have shape (N,3), got {streamline.shape}")
    n_pts_orig = len(streamline)
    vs = np.asarray(voxel_size, dtype=np.float64)

    # Arc-length parameterisation
    diffs = np.diff(streamline, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total_len = arc[-1]

    if total_len < 1e-10 or n_pts_orig < 2:
        # Degenerate streamline: return scalar at single point
        return np.full(n_points, _fa_at(scalar_map, streamline[0] / vs), dtype=np.float32)

    # Resample to n_points equally-spaced arc-length positions
    arc_new = np.linspace(0.0, total_len, n_points)
    resampled = np.empty((n_points, 3), dtype=np.float64)
    for dim in range(3):
        resampled[:, dim] = np.interp(arc_new, arc, streamline[:, dim])

    # Sample scalar map at each resampled point
    shape = scalar_map.shape
    profile = np.empty(n_points, dtype=np.float32)
    for i, pos_mm in enumerate(resampled):
        pos_vox = pos_mm / vs
        ix = int(round(pos_vox[0]))
        iy = int(round(pos_vox[1]))
        iz = int(round(pos_vox[2]))
        ix = int(np.clip(ix, 0, shape[0] - 1))
        iy = int(np.clip(iy, 0, shape[1] - 1))
        iz = int(np.clip(iz, 0, shape[2] - 1))
        profile[i] = float(scalar_map[ix, iy, iz])

    return profile


def bundle_statistics(
    streamlines: list[np.ndarray],
    fa_map: np.ndarray,
    voxel_size: tuple = (1, 1, 1),
) -> dict:
    """
    Compute summary statistics for a bundle of streamlines.

    Parameters
    ----------
    streamlines : list of np.ndarray, each shape (N_i, 3)
        Bundle of streamlines in mm coordinates.
    fa_map : np.ndarray, shape (x, y, z)
        Fractional anisotropy map.
    voxel_size : tuple of 3 floats
        Voxel dimensions in mm.

    Returns
    -------
    stats : dict with keys:
        n_streamlines   : int
        mean_length_mm  : float
        std_length_mm   : float
        mean_fa         : float  (mean over all streamline points)
        std_fa          : float
        total_length_mm : float
    """
    if not streamlines:
        return {
            "n_streamlines": 0,
            "mean_length_mm": 0.0,
            "std_length_mm": 0.0,
            "mean_fa": float("nan"),
            "std_fa": float("nan"),
            "total_length_mm": 0.0,
        }

    vs = np.asarray(voxel_size, dtype=np.float64)
    lengths: list[float] = []
    all_fa: list[float] = []
    shape = fa_map.shape

    for sl in streamlines:
        sl = np.asarray(sl, dtype=np.float64)
        # Streamline length
        if len(sl) < 2:
            lengths.append(0.0)
        else:
            segs = np.linalg.norm(np.diff(sl, axis=0), axis=1)
            lengths.append(float(segs.sum()))

        # FA values along this streamline
        for pt in sl:
            vox = pt / vs
            ix = int(np.clip(round(vox[0]), 0, shape[0] - 1))
            iy = int(np.clip(round(vox[1]), 0, shape[1] - 1))
            iz = int(np.clip(round(vox[2]), 0, shape[2] - 1))
            all_fa.append(float(fa_map[ix, iy, iz]))

    lengths_arr = np.asarray(lengths, dtype=np.float64)
    fa_arr = np.asarray(all_fa, dtype=np.float64)

    return {
        "n_streamlines": len(streamlines),
        "mean_length_mm": float(lengths_arr.mean()),
        "std_length_mm": float(lengths_arr.std()),
        "mean_fa": float(fa_arr.mean()),
        "std_fa": float(fa_arr.std()),
        "total_length_mm": float(lengths_arr.sum()),
    }


# ============================================================================
# Tractogram class
# ============================================================================


class Tractogram:
    """
    Container for a collection of streamlines with filtering and I/O methods.

    Parameters
    ----------
    streamlines : list of np.ndarray
        Each array has shape (N_i, 3), coordinates in mm.
    metadata : dict or None
        Optional metadata (e.g. tracking parameters, affine).

    Examples
    --------
        tram = Tractogram(streamlines, metadata={"method": "rk4"})
        long_bundle = tram.filter_by_length(min_mm=20, max_mm=150)
        long_bundle.to_trk("bundle.trk", affine=np.eye(4))
    """

    def __init__(
        self,
        streamlines: list[np.ndarray],
        metadata: dict | None = None,
    ) -> None:
        self._streamlines: list[np.ndarray] = list(streamlines)
        self.metadata: dict = metadata if metadata is not None else {}

    @property
    def n_streamlines(self) -> int:
        """Number of streamlines in the tractogram."""
        return len(self._streamlines)

    @property
    def streamlines(self) -> list[np.ndarray]:
        """Read-only view of the streamline list."""
        return list(self._streamlines)

    def filter_by_length(self, min_mm: float, max_mm: float) -> Tractogram:
        """
        Return a new Tractogram retaining only streamlines within a length range.

        Parameters
        ----------
        min_mm : float
            Minimum streamline length in mm (inclusive).
        max_mm : float
            Maximum streamline length in mm (inclusive).

        Returns
        -------
        Tractogram
        """
        kept = []
        for sl in self._streamlines:
            sl = np.asarray(sl, dtype=np.float64)
            if len(sl) < 2:
                continue
            length = float(np.linalg.norm(np.diff(sl, axis=0), axis=1).sum())
            if min_mm <= length <= max_mm:
                kept.append(sl.astype(np.float32))
        return Tractogram(kept, metadata=dict(self.metadata))

    def filter_by_fa(
        self,
        fa_map: np.ndarray,
        voxel_size: tuple,
        min_fa: float,
    ) -> Tractogram:
        """
        Return a new Tractogram retaining streamlines whose mean FA >= min_fa.

        Parameters
        ----------
        fa_map : np.ndarray, shape (x, y, z)
        voxel_size : tuple of 3 floats
        min_fa : float
            Minimum mean FA threshold.

        Returns
        -------
        Tractogram
        """
        vs = np.asarray(voxel_size, dtype=np.float64)
        shape = fa_map.shape
        kept = []
        for sl in self._streamlines:
            sl = np.asarray(sl, dtype=np.float64)
            fa_vals = []
            for pt in sl:
                vox = pt / vs
                ix = int(np.clip(round(vox[0]), 0, shape[0] - 1))
                iy = int(np.clip(round(vox[1]), 0, shape[1] - 1))
                iz = int(np.clip(round(vox[2]), 0, shape[2] - 1))
                fa_vals.append(float(fa_map[ix, iy, iz]))
            if fa_vals and float(np.mean(fa_vals)) >= min_fa:
                kept.append(sl.astype(np.float32))
        return Tractogram(kept, metadata=dict(self.metadata))

    @staticmethod
    def _resolve_affine_and_voxel_size(
        affine: np.ndarray | None,
        voxel_size: tuple | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (voxel->RAS+ affine, voxel size) following :meth:`to_trk` rules."""
        if affine is None:
            vs = np.ones(3) if voxel_size is None else np.asarray(voxel_size, dtype=np.float64)
            affine = np.diag([*vs, 1.0])
        else:
            affine = np.asarray(affine, dtype=np.float64)
            if affine.shape != (4, 4):
                raise ValueError(f"affine must be 4x4, got shape {affine.shape}.")
            if voxel_size is None:
                vs = np.linalg.norm(affine[:3, :3], axis=0)
            else:
                vs = np.asarray(voxel_size, dtype=np.float64)
        if vs.shape != (3,) or np.any(vs <= 0):
            raise ValueError(f"voxel_size must be 3 positive values, got {vs}.")
        return affine, vs

    def to_trk(
        self,
        outfile: str,
        affine: np.ndarray | None = None,
        *,
        voxel_size: tuple | None = None,
        reference_shape: tuple | None = None,
    ) -> None:
        """
        Save the tractogram as a TrackVis ``.trk`` file using nibabel.

        Coordinate spaces
        -----------------
        Streamlines in this module are in **voxel-mm** space: a point ``p``
        lies at continuous voxel index ``p / voxel_size`` of the image the
        tracking ran on (voxel centres at ``index * voxel_size``, no origin
        or rotation).  On saving, points are mapped to RAS+ world mm with::

            ras = affine @ [p / voxel_size, 1]

        and handed to nibabel as ``nib.streamlines.Tractogram(streamlines,
        affine_to_rasmm=affine @ diag(1/voxel_size, 1))``.  The file header
        stores *affine* as ``voxel_to_rasmm`` so that ``nib.streamlines.load``
        returns streamlines in RAS+ mm aligned with the reference image (and
        TrackVis / DIPY / MRtrix display them on that image).  Use
        :meth:`from_trk` to read them back into voxel-mm coordinates.

        If nibabel.streamlines is not available, a warning is emitted and the
        method returns without writing.

        Parameters
        ----------
        outfile : str
            Output file path (should end in .trk).
        affine : np.ndarray or None
            4x4 voxel → RAS+ mm affine of the reference image (e.g. the
            NIfTI affine of the FA map).  Default: ``diag(voxel_size, 1)``,
            i.e. world mm == voxel-mm.
        voxel_size : tuple of 3 floats or None
            Voxel size used during tracking.  Default: the column norms of
            *affine* (1 mm if *affine* is also None).
        reference_shape : tuple of 3 ints or None
            Reference image dimensions for the header (default: bounding box
            of the streamlines in voxels).

        References
        ----------
        nibabel.streamlines documentation, "Streamlines API" (``Tractogram``,
        ``affine_to_rasmm``, ``TrkFile``); TrackVis file format,
        http://trackvis.org/docs/?subsect=fileformat
        """
        try:
            from nibabel.streamlines import ArraySequence, TrkFile
            from nibabel.streamlines import Tractogram as NibTractogram
            from nibabel.streamlines.header import Field
        except ImportError:
            warnings.warn(
                "nibabel.streamlines not available; cannot write .trk file.  "
                "Install nibabel >= 2.4 to enable this feature.",
                UserWarning,
                stacklevel=2,
            )
            return

        affine, vs = self._resolve_affine_and_voxel_size(affine, voxel_size)
        affine_to_rasmm = affine @ np.diag([*(1.0 / vs), 1.0])

        streamlines_seq = ArraySequence(
            [np.asarray(sl, dtype=np.float32) for sl in self._streamlines]
        )
        if reference_shape is None:
            if len(streamlines_seq) > 0:
                max_vox = np.max(streamlines_seq.get_data() / vs, axis=0)
                reference_shape = tuple(int(np.ceil(m)) + 1 for m in np.maximum(max_vox, 0))
            else:
                reference_shape = (1, 1, 1)

        nib_tractogram = NibTractogram(streamlines_seq, affine_to_rasmm=affine_to_rasmm)
        header = {
            Field.VOXEL_TO_RASMM: affine.astype(np.float32),
            Field.VOXEL_SIZES: vs.astype(np.float32),
            Field.DIMENSIONS: np.asarray(reference_shape, dtype=np.int16),
        }
        TrkFile(nib_tractogram, header=header).save(outfile)
        logger.info(f"[Tractogram] Saved {self.n_streamlines} streamlines to '{outfile}'.")

    @classmethod
    def from_trk(
        cls,
        infile: str,
        voxel_size: tuple | None = None,
    ) -> Tractogram:
        """
        Load a ``.trk`` file into voxel-mm coordinates (inverse of :meth:`to_trk`).

        nibabel returns RAS+ mm; points are mapped back with
        ``p = voxel_size * (inv(voxel_to_rasmm) @ ras)``.

        Parameters
        ----------
        infile : str
            Path to a ``.trk`` file.
        voxel_size : tuple of 3 floats or None
            Voxel size of the tracking grid.  Default: the header's voxel size.

        Returns
        -------
        Tractogram
            With ``metadata["affine"]`` set to the header's voxel → RAS+ affine.
        """
        import nibabel as nib

        trk = nib.streamlines.load(infile)
        affine = np.asarray(trk.header["voxel_to_rasmm"], dtype=np.float64)
        vs = (
            np.asarray(trk.header["voxel_sizes"], dtype=np.float64)
            if voxel_size is None
            else np.asarray(voxel_size, dtype=np.float64)
        )
        ras_to_voxmm = np.diag([*vs, 1.0]) @ np.linalg.inv(affine)
        streamlines = [
            (
                np.asarray(sl, dtype=np.float64) @ ras_to_voxmm[:3, :3].T + ras_to_voxmm[:3, 3]
            ).astype(np.float32)
            for sl in trk.streamlines
        ]
        return cls(streamlines, metadata={"affine": affine, "voxel_size": tuple(vs)})
