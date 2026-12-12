"""
spatial.py — Resampling, reorientation, cropping, foreground masks and phase unwrapping
=======================================================================================

Functions
---------
resample_image
    Resample to a voxel size or onto a reference image's grid (ANTs).
reorient_image
    Reorder and flip axes to a standard orientation such as RAS or LPS.
crop_to_mask / pad_image
    Crop to the bounding box of a mask, and pad back, keeping each voxel at
    the same position in physical space.
foreground_mask
    Object (head, body, phantom) mask without deep learning: Otsu threshold,
    hole filling and largest connected component.
otsu_threshold
    The threshold that best separates an intensity histogram into two classes.
unwrap_phase
    Least-squares (Laplacian) phase unwrapping, solved with cosine
    transforms so the image edges need no periodicity.

Geometry
--------
Every function that changes the voxel grid returns the new
:class:`~mri_suite.core.io.ImageGeometry` and, with ``outdir``, writes a NIfTI
whose header places each voxel where it was in the scanner.  Inputs may be
NIfTI paths or ANTs images; arrays are accepted where geometry does not matter
(masks, unwrapping) or treated as 1 mm isotropic at the origin.

Orientation codes
-----------------
:func:`reorient_image` uses the NIfTI/nibabel convention: each letter names the
direction an axis *points to*, so ``"RAS"`` means i → Right, j → Anterior,
k → Superior (``nibabel.aff2axcodes``).  ANTs/ITK name the opposite end
(the same layout is "LPI" there); the conversion is done here.

References
----------
Otsu N (1979).  A threshold selection method from gray-level histograms.
    IEEE Trans Syst Man Cybern 9(1):62-66.
Schofield MA, Zhu Y (2003).  Fast phase unwrapping algorithm for
    interferometric applications.  Opt Lett 28(14):1194-1196.
Ghiglia DC, Romero LA (1994).  Robust two-dimensional weighted and unweighted
    phase unwrapping that uses fast transforms and iterative methods.
    J Opt Soc Am A 11(1):107-117.  (cosine-transform Poisson solver)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, cast

import numpy as np

from mri_suite.core.io import ImageGeometry, load_image, save_nifti, to_ants

logger = logging.getLogger(__name__)

__all__ = [
    "resample_image",
    "reorient_image",
    "crop_to_mask",
    "pad_image",
    "foreground_mask",
    "otsu_threshold",
    "unwrap_phase",
]

_INTERP = {
    "linear": "linear",
    "nearest": "nearestNeighbor",
    "label": "genericLabel",
    "bspline": "bSpline",
    "sinc": "lanczosWindowedSinc",
    "gaussian": "gaussian",
}
_OPPOSITE = {"R": "L", "L": "R", "A": "P", "P": "A", "S": "I", "I": "S"}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _as_ants(image: Any):
    """ANTs image from a path, an ANTs image, or an array (1 mm, origin 0)."""
    import ants

    if isinstance(image, (str, Path)):
        return ants.image_read(str(image))
    if isinstance(image, np.ndarray):
        return to_ants(np.ascontiguousarray(image))
    if hasattr(image, "spacing") and hasattr(image, "numpy"):
        return image
    raise TypeError("image must be a NIfTI path, an ANTs image or an array")


def _spatial(img) -> tuple[Any, list]:
    """Split a 4-D ANTs image into 3-D volumes (a 3-D image is one volume)."""
    import ants

    if img.dimension == 4:
        return img, ants.ndimage_to_list(img)
    return img, [img]


def _stem(image: Any, default: str = "image") -> str:
    if not isinstance(image, (str, Path)):
        return default
    name = Path(image).name
    return name[:-7] if name.endswith(".nii.gz") else Path(name).stem


def _finish(img, image, outdir, tag: str, key: str, sidecar: dict) -> dict[str, Any]:
    """Result dict (array + geometry), writing ``<stem>_<tag>.nii.gz`` if asked."""
    data = img.numpy()
    out: dict[str, Any] = {key: data, "geometry": ImageGeometry.from_ants(img)}
    if outdir is not None:
        path = Path(outdir) / f"{_stem(image)}_{tag}.nii.gz"
        save_nifti(data, path, geometry=out["geometry"], sidecar=sidecar)
        out[f"{key}_path"] = str(path)
    return out


# ---------------------------------------------------------------------------
# resampling and orientation
# ---------------------------------------------------------------------------


def resample_image(
    image: str | Path | Any,
    voxel_size: float | tuple[float, float, float] | None = None,
    reference: str | Path | Any | None = None,
    interpolation: str = "linear",
    outdir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Resample an image to a new voxel size or onto a reference grid.

    Give exactly one of ``voxel_size`` (keeps the origin and orientation; the
    field of view is kept to within one new voxel) or ``reference`` (the
    output has the reference's shape, spacing, origin and orientation, as
    needed to compare maps voxel by voxel).  A 4-D series is resampled volume
    by volume.

    Parameters
    ----------
    image : NIfTI path or ANTs image
    voxel_size : float or (dx, dy, dz) in mm
    reference : NIfTI path or ANTs image
    interpolation : {"linear", "nearest", "label", "bspline", "sinc", "gaussian"}
        Use ``"label"`` (or ``"nearest"``) for masks and label maps, so no new
        values are invented; ``"bspline"``/``"sinc"`` keep edges sharper on
        upsampling but can overshoot.
    outdir : optional
        Write ``<stem>_resampled.nii.gz``.

    Returns
    -------
    dict
        ``resampled`` — array, ``geometry`` — :class:`ImageGeometry`,
        ``resampled_path`` (with ``outdir``).
    """
    import ants

    if (voxel_size is None) == (reference is None):
        raise ValueError("give exactly one of voxel_size and reference")
    if interpolation not in _INTERP:
        raise ValueError(f"interpolation must be one of {sorted(_INTERP)}")
    img4, vols = _spatial(_as_ants(image))

    if reference is not None:
        ref = _as_ants(reference)
        if ref.dimension == 4:
            ref = ants.ndimage_to_list(ref)[0]
        out = [
            ants.resample_image_to_target(v, ref, interp_type=_INTERP[interpolation]) for v in vols
        ]
        target: dict[str, Any] = {
            "Reference": str(reference) if isinstance(reference, (str, Path)) else "image"
        }
    else:
        # The check above guarantees voxel_size is set when reference is None.
        vs = (
            (float(cast(float, voxel_size)),) * 3
            if np.isscalar(voxel_size)
            else tuple(map(float, cast(tuple[float, ...], voxel_size)))
        )
        if len(vs) != 3 or min(vs) <= 0:
            raise ValueError("voxel_size must be a positive number or three of them")
        # resample_image takes an integer code; route through the target form
        # instead so every interpolation name means the same in both modes
        out = []
        for v in vols:
            shape = [max(1, int(round(n * s / t))) for n, s, t in zip(v.shape, v.spacing, vs)]
            grid = ants.make_image(shape, 0.0, spacing=vs, origin=v.origin, direction=v.direction)
            out.append(ants.resample_image_to_target(v, grid, interp_type=_INTERP[interpolation]))
        target = {"VoxelSize": list(vs)}

    if img4.dimension == 4:
        arr = np.stack([o.numpy() for o in out], -1)
        g = ImageGeometry.from_ants(out[0])
        result: dict[str, Any] = {"resampled": arr, "geometry": g}
        if outdir is not None:
            path = Path(outdir) / f"{_stem(image)}_resampled.nii.gz"
            save_nifti(arr, path, geometry=g, sidecar={"Resampling": interpolation, **target})
            result["resampled_path"] = str(path)
        return result
    return _finish(
        out[0], image, outdir, "resampled", "resampled", {"Resampling": interpolation, **target}
    )


def reorient_image(
    image: str | Path | Any,
    orientation: str = "RAS",
    outdir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Reorder and flip the voxel axes to a standard orientation.

    Only the storage order changes: every voxel keeps its position in physical
    space, and no interpolation is done.

    Parameters
    ----------
    image : NIfTI path or ANTs image (3-D or 4-D)
    orientation : str
        Three letters, one from each of R/L, A/P, S/I, in the NIfTI (nibabel)
        convention — the direction each axis points to.  ``"RAS"`` (nibabel,
        FreeSurfer) or ``"LPS"`` (DICOM, ITK physical space) are common.
    outdir : optional
        Write ``<stem>_<orientation>.nii.gz``.

    Returns
    -------
    dict
        ``reoriented`` — array, ``geometry``, ``orientation`` — the input's
        code before reorienting, ``reoriented_path`` (with ``outdir``).
    """
    import ants

    code = orientation.upper()
    if len(code) != 3 or {_axis(c) for c in code} != {0, 1, 2}:
        raise ValueError("orientation needs one letter from each of R/L, A/P, S/I")
    itk = "".join(_OPPOSITE[c] for c in code)  # ANTs names the opposite end
    img4, vols = _spatial(_as_ants(image))
    before = "".join(_OPPOSITE[c] for c in ants.get_orientation(vols[0]))
    out = [ants.reorient_image2(v, itk) for v in vols]
    if img4.dimension == 4:
        arr = np.stack([o.numpy() for o in out], -1)
        g = ImageGeometry.from_ants(out[0])
        result: dict[str, Any] = {"reoriented": arr, "geometry": g}
        if outdir is not None:
            path = Path(outdir) / f"{_stem(image)}_{code}.nii.gz"
            save_nifti(arr, path, geometry=g, sidecar={"Orientation": code})
            result["reoriented_path"] = str(path)
    else:
        result = _finish(out[0], image, outdir, code, "reoriented", {"Orientation": code})
    result["orientation"] = before
    return result


def _axis(letter: str) -> int:
    return {"R": 0, "L": 0, "A": 1, "P": 1, "S": 2, "I": 2}.get(letter, -1)


# ---------------------------------------------------------------------------
# cropping and padding
# ---------------------------------------------------------------------------


def _shift_geometry(g: ImageGeometry, start: np.ndarray) -> ImageGeometry:
    """Geometry of a sub-grid whose voxel 0 is at index ``start`` of ``g``."""
    d = np.eye(3) if g.direction is None else np.asarray(g.direction)
    origin = np.asarray(g.origin) + d @ (np.asarray(g.spacing) * start)
    return ImageGeometry(spacing=g.spacing, origin=tuple(origin), direction=g.direction)


def crop_to_mask(
    image: str | Path | np.ndarray,
    mask: str | Path | np.ndarray,
    margin: int = 0,
    outdir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Crop an image to the bounding box of a mask, plus a margin.

    The origin moves so each voxel keeps its physical position.  Pass the
    returned ``restore_pad`` to :func:`pad_image` to get the original grid back.

    Parameters
    ----------
    image : path or array, 3-D or 4-D (the 4th axis is not cropped)
    mask : path or array, 3-D, nonzero inside
    margin : int
        Voxels kept around the box on every side (clipped at the edges).
    outdir : optional
        Write ``<stem>_crop.nii.gz``.

    Returns
    -------
    dict
        ``cropped`` — array, ``geometry``, ``bbox`` — ((start, stop) per axis),
        ``restore_pad`` — ((before, after) per axis), ``cropped_path``.
    """
    data, geom = load_image(image, with_geometry=True)
    m = load_image(mask, dtype=None) != 0
    if m.shape != data.shape[:3]:
        raise ValueError(f"mask shape {m.shape} does not match image {data.shape[:3]}")
    if not m.any():
        raise ValueError("mask is empty")
    idx = np.argwhere(m)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + 1 + margin, m.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    cropped = np.ascontiguousarray(data[sl])
    g = _shift_geometry(geom, lo)
    out: dict[str, Any] = {
        "cropped": cropped,
        "geometry": g,
        "bbox": tuple((int(a), int(b)) for a, b in zip(lo, hi)),
        "restore_pad": tuple((int(a), int(n - b)) for a, b, n in zip(lo, hi, m.shape)),
    }
    if outdir is not None:
        path = Path(outdir) / f"{_stem(image)}_crop.nii.gz"
        save_nifti(
            cropped, path, geometry=g, sidecar={"CropBoundingBox": [list(b) for b in out["bbox"]]}
        )
        out["cropped_path"] = str(path)
    return out


def pad_image(
    image: str | Path | np.ndarray,
    pad_width: int | tuple,
    value: float = 0.0,
    geometry: ImageGeometry | None = None,
    outdir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Pad the three spatial axes, moving the origin so voxels stay in place.

    Parameters
    ----------
    image : path or array (3-D or 4-D; the 4th axis is not padded)
    pad_width : int or ((before, after), ...) for the three spatial axes
        e.g. ``crop_to_mask(...)["restore_pad"]``.
    value : float
        Fill value.
    geometry : ImageGeometry, optional
        Geometry of an array input (e.g. ``crop_to_mask(...)["geometry"]``).
        Paths carry their own.
    outdir : optional
        Write ``<stem>_pad.nii.gz``.

    Returns
    -------
    dict
        ``padded`` — array, ``geometry``, ``padded_path`` (with ``outdir``).
    """
    data, geom = load_image(image, with_geometry=True)
    if geometry is not None and isinstance(image, np.ndarray):
        geom = geometry
    pw = (
        np.broadcast_to(np.asarray(pad_width, dtype=int), (3, 2))
        if np.ndim(pad_width) < 2
        else np.asarray(pad_width, dtype=int)
    )
    if pw.shape != (3, 2) or (pw < 0).any():
        raise ValueError("pad_width must be an int or three (before, after) pairs, ≥ 0")
    full = [tuple(p) for p in pw] + [(0, 0)] * (data.ndim - 3)
    padded = np.pad(data, full, constant_values=value)
    g = _shift_geometry(geom, -pw[:, 0])
    out: dict[str, Any] = {"padded": padded, "geometry": g}
    if outdir is not None:
        path = Path(outdir) / f"{_stem(image)}_pad.nii.gz"
        save_nifti(padded, path, geometry=g, sidecar={"PadWidth": pw.tolist()})
        out["padded_path"] = str(path)
    return out


# ---------------------------------------------------------------------------
# foreground mask
# ---------------------------------------------------------------------------


def otsu_threshold(values: np.ndarray, nbins: int = 256) -> float:
    """
    Otsu (1979) threshold: the cut that maximises between-class variance.

    Parameters
    ----------
    values : array of intensities (any shape; non-finite values ignored)
    nbins : int
        Histogram bins.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0 or v.min() == v.max():
        raise ValueError("otsu_threshold needs at least two distinct finite values")
    counts, edges = np.histogram(v, bins=nbins)
    centres = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(counts)
    w1 = w0[-1] - w0
    m0 = np.cumsum(counts * centres)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = w0 * w1 * (m0 / w0 - (m0[-1] - m0) / w1) ** 2
    return float(centres[int(np.nanargmax(between[:-1]))])


def foreground_mask(
    image: str | Path | np.ndarray,
    threshold: float | None = None,
    fill_holes: bool = True,
    largest_component: bool = True,
    closing: int = 1,
    erosion: int = 0,
    outdir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Mask of the imaged object (head, body, phantom) against background air.

    Otsu threshold → morphological closing → hole filling (slice by slice as
    well as in 3-D, so dark structures inside such as ventricles or bowel are
    kept) → largest connected component → optional erosion.  It needs no
    trained model and works for any contrast where the object is brighter than
    air; it is not a brain extraction (the skull and scalp are kept).

    Parameters
    ----------
    image : path or array, 3-D (a 4-D series uses its mean over volumes)
    threshold : float, optional
        Intensity cut; default Otsu on the nonzero voxels.
    fill_holes, largest_component : bool
    closing : int
        Iterations of binary closing before filling (joins thin gaps in the
        object's boundary; 0 to skip).
    erosion : int
        Iterations of binary erosion at the end (e.g. to drop the outer edge,
        where partial volume with air lowers values).
    outdir : optional
        Write ``<stem>_mask.nii.gz`` (uint8).

    Returns
    -------
    dict
        ``mask`` — boolean array, ``threshold``, ``mask_path`` (with ``outdir``).
    """
    from scipy import ndimage

    data = load_image(image, dtype=np.float32)
    if data.ndim == 4:
        data = data.mean(axis=-1)
    if data.ndim != 3:
        raise ValueError("foreground_mask needs a 3-D (or 4-D) image")
    if threshold is None:
        nz = data[(data != 0) & np.isfinite(data)]
        threshold = otsu_threshold(nz)
    mask = data > threshold
    st = ndimage.generate_binary_structure(3, 1)
    if closing:
        # pad first: closing's erosion would otherwise treat the outside of the
        # volume as background and strip an object that touches the edge
        c = int(closing)
        mask = ndimage.binary_closing(np.pad(mask, c), st, iterations=c)[c:-c, c:-c, c:-c]
    if fill_holes:
        mask = ndimage.binary_fill_holes(mask)
        for ax in range(3):  # holes that touch the volume edge in 3-D
            mask = np.stack(
                [ndimage.binary_fill_holes(s) for s in np.moveaxis(mask, ax, 0)], axis=0
            )
            mask = np.moveaxis(mask, 0, ax)
    if largest_component and mask.any():
        lab, n = ndimage.label(mask, st)
        if n > 1:
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            mask = lab == sizes.argmax()
    if erosion:
        mask = ndimage.binary_erosion(mask, st, iterations=erosion)
    out: dict[str, Any] = {"mask": mask.astype(bool), "threshold": float(threshold)}
    if outdir is not None:
        if not isinstance(image, (str, Path)):
            raise ValueError("outdir needs image to be a file path (for its geometry)")
        path = Path(outdir) / f"{_stem(image)}_mask.nii.gz"
        save_nifti(
            mask.astype(np.uint8),
            path,
            reference=image,
            dtype=np.uint8,
            sidecar={"MaskMethod": "Otsu threshold + morphology", "Threshold": float(threshold)},
        )
        out["mask_path"] = str(path)
    return out


# ---------------------------------------------------------------------------
# phase unwrapping
# ---------------------------------------------------------------------------


def _wrapped_laplacian(wrapped: np.ndarray) -> np.ndarray:
    """Divergence of the wrapped phase gradient, with mirrored (Neumann) edges.

    Each neighbour difference is wrapped into (−π, π] first, so where the true
    phase changes by less than π per voxel this equals the Laplacian of the
    true (unwrapped) phase exactly.
    """
    out = np.zeros_like(wrapped)
    for ax in range(wrapped.ndim):
        d = np.angle(np.exp(1j * np.diff(wrapped, axis=ax)))
        d = np.pad(d, [(1, 1) if a == ax else (0, 0) for a in range(wrapped.ndim)])
        out += np.diff(d, axis=ax)
    return out


def unwrap_phase(
    phase: np.ndarray,
    mask: np.ndarray | None = None,
    congruent: bool = True,
) -> np.ndarray:
    """
    Unwrap a 2-D or 3-D phase image by the Laplacian method.

    The Laplacian of the true phase is found from the wrapped phase without
    knowing the wraps: each difference between neighbouring voxels is wrapped
    into (−π, π], which recovers it exactly wherever the phase changes by less
    than π per voxel, and the divergence of those differences is the
    Laplacian.  The Poisson equation is then solved with discrete cosine
    transforms, which treat the image edges as mirrors rather than periodic.
    This is the unweighted least-squares unwrapper of Ghiglia & Romero (1994),
    the discrete form of the Laplacian method (Schofield & Zhu 2003).

    It is one pass and needs no quality map.  Noise and isolated phase
    singularities cause local, smooth errors rather than wrong regions;
    where the phase truly changes by more than π between neighbours (very
    large fields, very low SNR) the result there is unreliable.

    Parameters
    ----------
    phase : array (x, y[, z])
        Wrapped phase in radians (any range; it is wrapped into (−π, π]).
    mask : bool array, optional
        Region of interest.  Unwrapping uses the whole image (the Laplacian is
        local); the mask only selects the voxels that set the global 2π offset
        and zeroes the rest of the output.
    congruent : bool
        True (default): return wrapped phase + 2π·k, the integer k chosen from
        the Laplacian solution, so values differ from the input by exact
        multiples of 2π (what a field map in Hz needs).  False: return the
        Laplacian solution itself, which is smooth but carries small
        low-frequency errors where the wraps are dense — the form often fed
        straight into QSM background-field removal.

    Returns
    -------
    float32 array, same shape; the 2π offset makes the masked median nearest 0.
    """
    from scipy.fft import dctn, idctn

    ph = np.asarray(phase, dtype=np.float64)
    if ph.ndim not in (2, 3):
        raise ValueError("unwrap_phase needs a 2-D or 3-D array")
    m = np.ones(ph.shape, bool) if mask is None else np.asarray(mask, bool)
    if m.shape != ph.shape:
        raise ValueError(f"mask shape {m.shape} does not match phase {ph.shape}")
    wrapped = np.angle(np.exp(1j * ph))
    lap = _wrapped_laplacian(wrapped)

    eig = np.zeros(ph.shape)
    for ax, n in enumerate(ph.shape):
        k = np.arange(n).reshape([-1 if a == ax else 1 for a in range(ph.ndim)])
        eig = eig + (2 * np.cos(np.pi * k / n) - 2)
    coef = dctn(lap, type=2, norm="ortho")
    eig.flat[0] = 1.0
    coef = coef / eig
    coef.flat[0] = 0.0
    u = idctn(coef, type=2, norm="ortho")

    if congruent:
        # align u with the wrapped phase before rounding: the Laplacian
        # solution's mean is arbitrary
        offset = np.angle(np.mean(np.exp(1j * (u - wrapped))[m])) if m.any() else 0.0
        u = wrapped + 2 * np.pi * np.round((u - offset - wrapped) / (2 * np.pi))
    if m.any():
        u = u - 2 * np.pi * np.round(np.median(u[m]) / (2 * np.pi))
    return np.where(m, u, 0.0).astype(np.float32)
