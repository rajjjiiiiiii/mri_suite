"""
motion.py — Motion correction and outlier handling for 4-D series
=================================================================

Functions
---------
correct_motion
    Rigid registration of every volume of a 4-D series (multi-TI, multi-echo,
    ASL, DCE, fMRI, ...) to a reference volume, with six motion parameters per
    volume and framewise displacement.
rigid_register
    ANTs rigid registration with deterministic, full-sampling settings.
rigid_parameters
    Translations (mm) and rotations (rad) of an ANTs rigid/affine transform.
framewise_displacement
    Power et al. (2012) framewise displacement from motion parameters.
rotate_bvecs
    Rotate DWI b-vectors (FSL convention) by each volume's motion correction.
detect_outliers
    Slice-wise signal dropouts and outlier volumes, by robust z-scores of
    slice means compared across volumes of the same kind.
replace_outliers
    Replace flagged slices by the median of the same slice in the other
    volumes of the same kind, scaled to the volume's own intensity.

Contrast that changes across the series
---------------------------------------
Registration uses Mattes mutual information, so volumes whose contrast differs
from the reference (inversion times, echo times, contrast arrival in DCE)
still align.  Where contrast inverts (short-TI volumes of an inversion-
recovery series), pick a reference with the same sign of contrast, or
register to a volume chosen with ``reference=<index>``.

Motion parameters
-----------------
ANTs maps a point x of the reference to x' = A (x − c) + c + t in the moving
volume (A rotation, c centre of rotation, t translation), in LPS physical
space.  :func:`rigid_parameters` reports t (mm) and the rotation angles of A
about x, y, z (rad, A = Rz Ry Rx).  Framewise displacement converts rotations
to millimetres on a 50 mm sphere (Power 2012).

References
----------
Power JD, Barnes KA, Snyder AZ, Schlaggar BL, Petersen SE (2012).  Spurious
    but systematic correlations in functional connectivity MRI networks arise
    from subject motion.  NeuroImage 59(3):2142-2154.
Leemans A, Jones DK (2009).  The B-matrix must be rotated when correcting for
    subject motion in DTI data.  Magn Reson Med 61(6):1336-1349.
Andersson JLR, Graham MS, Zsoldos E, Sotiropoulos SN (2016).  Incorporating
    outlier detection and replacement into a non-parametric framework for
    movement and distortion correction of diffusion MR images.  NeuroImage
    141:556-572.  (slice-wise dropouts)
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mri_suite.core.io import load_image, save_nifti, to_ants

logger = logging.getLogger(__name__)

__all__ = [
    "correct_motion",
    "rigid_register",
    "rigid_parameters",
    "framewise_displacement",
    "rotate_bvecs",
    "detect_outliers",
    "replace_outliers",
]

PARAM_NAMES = ("trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z")


# ---------------------------------------------------------------------------
# transform parameters
# ---------------------------------------------------------------------------


def _matrix_offset(transform: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(A, t, c) of an ANTs affine/rigid transform (object or .mat path)."""
    import ants

    tx = ants.read_transform(str(transform)) if isinstance(transform, (str, Path)) else transform
    p = np.asarray(tx.parameters, dtype=float)
    c = np.asarray(tx.fixed_parameters, dtype=float)
    if p.size == 12:  # AffineTransform / MatrixOffset: 9 matrix entries + translation
        return p[:9].reshape(3, 3), p[9:12], c[:3]
    if p.size == 6:  # Euler3DTransform: rx, ry, rz, tx, ty, tz
        rx, ry, rz = p[:3]
        return _euler_matrix(rx, ry, rz), p[3:6], c[:3]
    raise ValueError(f"unsupported transform with {p.size} parameters")


def _euler_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def rigid_parameters(transform: Any) -> np.ndarray:
    """
    Six rigid-body parameters of an ANTs transform.

    Parameters
    ----------
    transform : ANTs transform, or path to its ``.mat`` file
        e.g. ``ants.registration(...)["fwdtransforms"][0]``.

    Returns
    -------
    array (6,) — trans_x, trans_y, trans_z (mm, LPS), rot_x, rot_y, rot_z (rad).
    For an affine transform the rotation is that of its nearest orthogonal
    matrix (polar decomposition), so scaling or shear do not leak into it.
    """
    A, t, _ = _matrix_offset(transform)
    u, _, vt = np.linalg.svd(A)
    R = u @ vt
    if np.linalg.det(R) < 0:  # reflection: not a motion
        raise ValueError("transform contains a reflection")
    ry = float(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0)))
    rx = float(np.arctan2(R[2, 1], R[2, 2]))
    rz = float(np.arctan2(R[1, 0], R[0, 0]))
    return np.array([*t, rx, ry, rz], dtype=float)


def framewise_displacement(params: np.ndarray, radius_mm: float = 50.0) -> np.ndarray:
    """
    Framewise displacement (Power et al. 2012).

    FD_i = Σ |Δ translation| + radius · Σ |Δ rotation| between volume i and
    volume i − 1 (FD_0 = 0).

    Parameters
    ----------
    params : array (n_volumes, 6)
        As returned by :func:`correct_motion` (mm and rad).
    radius_mm : float
        Radius of the sphere that converts rotations to displacement.
    """
    p = np.asarray(params, dtype=float)
    if p.ndim != 2 or p.shape[1] != 6:
        raise ValueError("params must have shape (n_volumes, 6)")
    d = np.abs(np.diff(p, axis=0, prepend=p[:1]))
    return d[:, :3].sum(1) + radius_mm * d[:, 3:].sum(1)


# ---------------------------------------------------------------------------
# motion correction
# ---------------------------------------------------------------------------


def _reference_index(reference: str | int, n: int) -> int:
    if reference == "first":
        return 0
    if reference == "middle":
        return n // 2
    if isinstance(reference, (int, np.integer)) and -n <= int(reference) < n:
        return int(reference) % n
    raise ValueError("reference must be 'first', 'middle' or a volume index")


def rigid_register(fixed: Any, moving: Any, mask: Any = None) -> dict:
    """
    ANTs rigid registration with settings for motion correction.

    Mattes mutual information over every voxel with a fixed random seed:
    ANTs' default samples 20 % of voxels at random, which leaves about half a
    degree of spurious rotation and differs from run to run.

    Returns the ``ants.registration`` result (``fwdtransforms``,
    ``warpedmovout``, ...).
    """
    import ants

    return ants.registration(
        fixed=fixed,
        moving=moving,
        type_of_transform="Rigid",
        mask=mask,
        aff_random_sampling_rate=1.0,
        random_seed=1,
        verbose=False,
    )


def correct_motion(
    series: str | Path,
    reference: str | int = "middle",
    mask: str | Path | np.ndarray | None = None,
    interpolation: str = "linear",
    outdir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Rigid-body motion correction of a 4-D series.

    Every volume is registered (6 degrees of freedom, Mattes mutual
    information, every voxel sampled, fixed random seed so results repeat)
    to a reference volume and resampled onto its grid.

    Parameters
    ----------
    series : path to a 4-D NIfTI
    reference : "middle" (default, as FSL MCFLIRT), "first" or a volume index
    mask : path or array, optional
        Region that drives the registration (e.g. the head), so moving
        background noise or a fixed coil does not pull the fit.
    interpolation : {"linear", "bspline", "sinc"}
        Resampling of the corrected volumes.
    outdir : optional
        Write ``<stem>_mc.nii.gz`` and ``<stem>_motion.tsv`` (the six
        parameters and FD per volume, with a header row).

    Returns
    -------
    dict
        ``corrected`` — array (x, y, z, t), ``motion_params`` — (t, 6),
        ``fd`` — (t,), ``reference_index``, ``transforms`` — list of ANTs
        transform files (reference → volume; empty entry for the reference),
        ``corrected_path`` and ``params_path`` (with ``outdir``).
    """
    import ants

    interp = {"linear": "linear", "bspline": "bSpline", "sinc": "lanczosWindowedSinc"}
    if interpolation not in interp:
        raise ValueError(f"interpolation must be one of {sorted(interp)}")
    data, geom = load_image(series, with_geometry=True)
    if data.ndim != 4:
        raise ValueError("correct_motion needs a 4-D series")
    bad = ~np.isfinite(data)
    if bad.any():
        logger.warning("[Motion] %d non-finite voxels set to 0 before registration", bad.sum())
        data = np.where(bad, 0.0, data).astype(np.float32)
    n = data.shape[-1]
    ref_i = _reference_index(reference, n)
    vols = [
        to_ants(np.ascontiguousarray(data[..., i]), geom.spacing, geom.placed_origin)
        for i in range(n)
    ]
    fixed = vols[ref_i]
    mask_img = None
    if mask is not None:
        m = load_image(mask, dtype=np.float32)
        mask_img = to_ants((m != 0).astype(np.float32), geom.spacing, geom.placed_origin)

    corrected = np.empty_like(data, dtype=np.float32)
    params = np.zeros((n, 6))
    transforms: list[str] = []
    for i, mov in enumerate(vols):
        if i == ref_i:
            corrected[..., i] = data[..., i]
            transforms.append("")
            continue
        reg = rigid_register(fixed, mov, mask=mask_img)
        tx = reg["fwdtransforms"][0]
        params[i] = rigid_parameters(tx)
        transforms.append(tx)
        corrected[..., i] = ants.apply_transforms(
            fixed, mov, [tx], interpolator=interp[interpolation]
        ).numpy()
    fd = framewise_displacement(params)
    logger.info(
        "[Motion] %d volumes, reference %d, mean FD %.3f mm, max %.3f mm",
        n,
        ref_i,
        fd.mean(),
        fd.max(),
    )

    out: dict[str, Any] = {
        "corrected": corrected,
        "motion_params": params,
        "fd": fd,
        "reference_index": ref_i,
        "transforms": transforms,
    }
    if outdir is not None:
        stem = _stem(series)
        Path(outdir).mkdir(parents=True, exist_ok=True)
        cpath = Path(outdir) / f"{stem}_mc.nii.gz"
        save_nifti(
            corrected,
            cpath,
            geometry=geom,
            sidecar={
                "MotionCorrection": "ANTs rigid, Mattes MI",
                "MotionReferenceVolume": ref_i,
                "MeanFramewiseDisplacement": float(fd.mean()),
            },
        )
        ppath = Path(outdir) / f"{stem}_motion.tsv"
        np.savetxt(
            ppath,
            np.column_stack([params, fd]),
            delimiter="\t",
            fmt="%.6f",
            header="\t".join([*PARAM_NAMES, "framewise_displacement"]),
            comments="",
        )
        out["corrected_path"], out["params_path"] = str(cpath), str(ppath)
    return out


def _stem(image: Any) -> str:
    name = Path(image).name
    return name[:-7] if name.endswith(".nii.gz") else Path(name).stem


# ---------------------------------------------------------------------------
# b-vector rotation
# ---------------------------------------------------------------------------


def rotate_bvecs(
    bvecs: np.ndarray,
    transforms: Sequence[Any],
    direction: np.ndarray | None = None,
) -> np.ndarray:
    """
    Rotate DWI gradient directions by each volume's motion correction.

    When a volume is moved back onto the reference, the diffusion gradient it
    was acquired with must turn with it (Leemans & Jones 2009).  The transform
    maps reference → volume with rotation A (LPS), so in the reference frame
    the gradient is Aᵀ g.  b-vectors in FSL convention are in voxel axes, with
    the first axis flipped when the image's voxel-to-world matrix has a
    positive determinant; both are handled here.

    Parameters
    ----------
    bvecs : array (n, 3) or (3, n)
        Unit gradient directions in FSL convention (b = 0 rows may be zero).
    transforms : sequence of n transforms (ANTs objects, ``.mat`` paths, or
        ``""``/``None`` for volumes that were not moved), e.g.
        ``correct_motion(...)["transforms"]``.
    direction : 3×3 array, optional
        The image's direction cosines (ANTs, LPS); default identity.

    Returns
    -------
    array, same shape as ``bvecs``.
    """
    b = np.asarray(bvecs, dtype=float)
    transposed = b.shape[0] == 3 and b.shape[1] != 3
    if transposed:
        b = b.T
    if b.ndim != 2 or b.shape[1] != 3:
        raise ValueError("bvecs must have shape (n, 3) or (3, n)")
    if len(transforms) != b.shape[0]:
        raise ValueError(f"{len(transforms)} transforms for {b.shape[0]} b-vectors")
    D = np.eye(3) if direction is None else np.asarray(direction, dtype=float)[:3, :3]
    F = np.diag([-1.0, 1.0, 1.0]) if np.linalg.det(D) > 0 else np.eye(3)
    out = b.copy()
    for i, tx in enumerate(transforms):
        if tx is None or (isinstance(tx, str) and not tx) or not np.any(b[i]):
            continue
        A, _, _ = _matrix_offset(tx)
        u, _, vt = np.linalg.svd(A)
        R = u @ vt  # rotation part only
        out[i] = F @ D.T @ R.T @ D @ F @ b[i]
    return out.T if transposed else out


# ---------------------------------------------------------------------------
# outliers
# ---------------------------------------------------------------------------


def _groups(groups, n: int) -> np.ndarray:
    if groups is None:
        return np.zeros(n, dtype=int)
    g = np.asarray(groups)
    if g.shape != (n,):
        raise ValueError(f"groups must have one label per volume ({n})")
    return np.unique(g, return_inverse=True)[1]


def detect_outliers(
    series: str | Path | np.ndarray,
    mask: str | Path | np.ndarray | None = None,
    groups: Sequence | np.ndarray | None = None,
    z_threshold: float = 4.0,
    slice_axis: int = 2,
    volume_fraction: float = 0.1,
    min_voxels: int = 50,
) -> dict[str, Any]:
    """
    Find slice-wise signal dropouts and outlier volumes in a 4-D series.

    For every slice of every volume the mean signal in the mask is compared,
    on a log scale, with the same slice in the other volumes of its group:
    a robust z-score (median and MAD across the group) below −``z_threshold``
    marks a dropout (signal lost to motion during the diffusion encoding,
    a spike, or a failed shot).  A volume is an outlier when at least
    ``volume_fraction`` of its slices are.

    Parameters
    ----------
    series : 4-D path or array
    mask : path or array, optional
        Default: :func:`~mri_suite.preprocessing.spatial.foreground_mask` of
        the series mean.
    groups : one label per volume, optional
        Volumes that should look alike: e.g. b-values rounded to the shell for
        DWI (``np.round(bvals, -2)``), or the TI for an inversion-recovery
        series.  Default: one group (fMRI, ASL control/label pairs combined).
        Groups with fewer than 4 volumes are not tested.
    z_threshold : float
        Robust z below which a slice is a dropout.
    slice_axis : int
        Axis of the slices (the acquisition's slice direction).
    volume_fraction : float
        Fraction of tested slices that makes a volume an outlier.
    min_voxels : int
        Slices with fewer mask voxels are not tested.

    Returns
    -------
    dict
        ``outlier_slices`` — bool (n_slices, n_volumes), ``outlier_volumes`` —
        bool (n_volumes,), ``slice_z`` — robust z (n_slices, n_volumes; NaN
        where not tested), ``mask``.
    """
    data = load_image(series, dtype=np.float32)
    if data.ndim != 4:
        raise ValueError("detect_outliers needs a 4-D series")
    n = data.shape[-1]
    if mask is None:
        from mri_suite.preprocessing.spatial import foreground_mask

        m = foreground_mask(data.mean(axis=-1))["mask"]
    else:
        m = load_image(mask, dtype=None) != 0
        if m.shape != data.shape[:3]:
            raise ValueError(f"mask shape {m.shape} does not match series {data.shape[:3]}")
    d = np.moveaxis(data, slice_axis, 0)
    mm = np.moveaxis(m, slice_axis, 0)
    ns = d.shape[0]
    counts = mm.reshape(ns, -1).sum(1)
    means = np.full((ns, n), np.nan)
    for s in range(ns):
        if counts[s] >= min_voxels:
            means[s] = d[s][mm[s]].mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        logm = np.log(np.where(means > 0, means, np.nan))

    g = _groups(groups, n)
    z = np.full((ns, n), np.nan)
    for k in np.unique(g):
        cols = np.flatnonzero(g == k)
        if cols.size < 4:
            logger.info("[Outliers] group %d has %d volumes; not tested", k, cols.size)
            continue
        x = logm[:, cols]
        with warnings.catch_warnings():  # untested slices are all-NaN by design
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(x, axis=1, keepdims=True)
            mad = 1.4826 * np.nanmedian(np.abs(x - med), axis=1, keepdims=True)
        # floor the spread at 2 %, so near-identical volumes do not make
        # tiny fluctuations significant
        z[:, cols] = (x - med) / np.maximum(mad, 0.02)
    slices = np.nan_to_num(z, nan=0.0) < -z_threshold
    tested = np.isfinite(z).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(tested > 0, slices.sum(axis=0) / tested, 0.0)
    vols = frac >= volume_fraction
    logger.info(
        "[Outliers] %d dropout slices, %d outlier volumes of %d",
        int(slices.sum()),
        int(vols.sum()),
        n,
    )
    return {"outlier_slices": slices, "outlier_volumes": vols, "slice_z": z, "mask": m}


def replace_outliers(
    series: str | Path | np.ndarray,
    outlier_slices: np.ndarray,
    groups: Sequence | np.ndarray | None = None,
    slice_axis: int = 2,
    mask: np.ndarray | None = None,
    outdir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Replace dropout slices from the other volumes of the same group.

    Each flagged slice becomes the median of that slice over the group's
    unflagged volumes, scaled by the ratio of this volume's signal to the
    group median on its unflagged slices.  This keeps the volume's overall
    level but not direction-specific contrast (DWI) or temporal detail
    (fMRI): for model fitting, excluding the outliers is often better — use
    ``detect_outliers(...)["outlier_volumes"]`` to drop whole volumes.

    Parameters
    ----------
    series : 4-D path or array
    outlier_slices : bool (n_slices, n_volumes)
        From :func:`detect_outliers`.
    groups : as for :func:`detect_outliers`
    slice_axis : int
    mask : bool array, optional
        Where the scale ratio is measured (default: voxels > 0 in the median).
    outdir : optional
        Write ``<stem>_outliers_replaced.nii.gz`` (needs a path input).

    Returns
    -------
    dict
        ``replaced`` — array, ``n_replaced`` — slices replaced,
        ``not_replaced`` — bool (n_slices, n_volumes), flagged slices with no
        clean volume to copy from, ``replaced_path`` (with ``outdir``).
    """
    data = load_image(series, dtype=np.float32)
    if data.ndim != 4:
        raise ValueError("replace_outliers needs a 4-D series")
    n = data.shape[-1]
    d = np.moveaxis(data.copy(), slice_axis, 0)
    flags = np.asarray(outlier_slices, bool)
    if flags.shape != (d.shape[0], n):
        raise ValueError(f"outlier_slices must have shape {(d.shape[0], n)}")
    g = _groups(groups, n)
    m = None if mask is None else np.moveaxis(np.asarray(mask, bool), slice_axis, 0)
    not_replaced = np.zeros_like(flags)
    done = 0
    for v in np.flatnonzero(flags.any(axis=0)):
        peers = np.flatnonzero(g == g[v])
        for s in np.flatnonzero(flags[:, v]):
            clean = peers[~flags[s, peers]]
            clean = clean[clean != v]
            if clean.size == 0:
                not_replaced[s, v] = True
                continue
            med = np.median(d[s][..., clean], axis=-1)
            good = ~flags[:, v]
            good[s] = False
            ref = np.median(d[good][..., clean], axis=-1) if good.any() else None
            if ref is not None:
                sel = m[good] if m is not None else ref > 0
                num, den = d[good][..., v][sel].sum(), ref[sel].sum()
                scale = float(num / den) if den > 0 else 1.0
            else:
                scale = 1.0
            d[s][..., v] = med * scale
            done += 1
    replaced = np.moveaxis(d, 0, slice_axis)
    out: dict[str, Any] = {"replaced": replaced, "n_replaced": done, "not_replaced": not_replaced}
    if outdir is not None:
        if not isinstance(series, (str, Path)):
            raise ValueError("outdir needs series to be a file path (for its geometry)")
        path = Path(outdir) / f"{_stem(series)}_outliers_replaced.nii.gz"
        save_nifti(
            replaced,
            path,
            reference=series,
            sidecar={"OutlierReplacement": "group median, scaled", "ReplacedSlices": int(done)},
        )
        out["replaced_path"] = str(path)
    return out
