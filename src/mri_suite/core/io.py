"""
Shared image I/O for mri_suite.

One place to read and write NIfTI images and their JSON sidecars, so every
module handles geometry, dtypes and provenance the same way.  This replaces
the per-module ``_load`` / ``_save`` / ``_save_nifti`` helpers, which are
being migrated here (see CHANGELOG).

Geometry is carried in :class:`ImageGeometry` (spacing, origin, direction),
matching what ANTs stores, so maps written here line up with their inputs.

Legacy ``(spacing, origin)`` call style
---------------------------------------
Many modules pass ``spacing`` and ``origin`` tuples from their loader to their
writer.  :func:`load_ants` returns the origin as a :class:`PlacedOrigin` -- a
plain tuple that also remembers the image's direction cosines -- so the
orientation travels with the origin and :func:`save_nifti` restores it, with no
change at the call sites.  A plain tuple origin still works (identity direction).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np

from mri_suite.core.provenance import _json_safe, build_provenance

_NIFTI_SUFFIXES = (".nii.gz", ".nii")


class PlacedOrigin(tuple):
    """
    An image origin (tuple of floats) that also carries the image orientation.

    Behaves exactly like a tuple for indexing, arithmetic via NumPy, equality and
    JSON.  ``direction`` holds the direction-cosine matrix (or ``None``).
    Slicing keeps the direction, so ``origin[:3]`` stays placed.
    """

    direction: np.ndarray | None

    def __new__(cls, values, direction=None):
        obj = super().__new__(cls, (float(v) for v in values))
        obj.direction = None if direction is None else np.asarray(direction, dtype=float)
        return obj

    def __getitem__(self, key):
        item = super().__getitem__(key)
        if isinstance(key, slice):
            n = len(item)
            d = self.direction
            return PlacedOrigin(item, None if d is None or d.shape[0] < n else d[:n, :n])
        return item

    def __reduce__(self):
        return (PlacedOrigin, (tuple(self), self.direction))


@dataclass(frozen=True)
class ImageGeometry:
    """Physical-space geometry of an image (first three spatial axes)."""

    spacing: tuple[float, ...] = (1.0, 1.0, 1.0)
    origin: tuple[float, ...] = (0.0, 0.0, 0.0)
    direction: np.ndarray | None = None  # 3x3 direction cosines; None = identity

    @classmethod
    def from_ants(cls, img: Any) -> ImageGeometry:
        nd = min(img.dimension, 3)
        return cls(
            spacing=tuple(float(s) for s in img.spacing[:nd]),
            origin=tuple(float(o) for o in img.origin[:nd]),
            direction=np.asarray(img.direction, dtype=float)[:nd, :nd],
        )

    @classmethod
    def from_parts(cls, spacing: Any, origin: Any) -> ImageGeometry:
        """Build from legacy ``(spacing, origin)``; uses a PlacedOrigin's direction."""
        return cls(
            spacing=tuple(float(s) for s in spacing),
            origin=tuple(float(o) for o in origin),
            direction=getattr(origin, "direction", None),
        )

    @property
    def placed_origin(self) -> PlacedOrigin:
        return PlacedOrigin(self.origin, self.direction)


def image_geometry(source: Any) -> ImageGeometry | None:
    """
    Geometry of ``source``, or ``None`` if it has none.

    ``source`` may be an :class:`ImageGeometry` (returned as-is), a path to a
    NIfTI file, an ANTs image, or an array / ``None`` (no geometry -> ``None``).

    Paths are read with ``ants.image_read`` so the direction matrix uses the
    same convention as everywhere else.  (``ants.image_header_info`` would avoid
    reading voxel data but reports the direction matrix transposed.)
    """
    if source is None or isinstance(source, np.ndarray):
        return None
    if isinstance(source, ImageGeometry):
        return source
    if hasattr(source, "spacing") and hasattr(source, "direction"):
        return ImageGeometry.from_ants(source)
    import ants  # deferred: ANTs is heavy to import

    return ImageGeometry.from_ants(ants.image_read(str(source)))


def sidecar_path(image_path: str | Path) -> Path:
    """``sub-01_T1map.nii.gz`` -> ``sub-01_T1map.json`` (same directory)."""
    p = Path(image_path)
    name = p.name
    for suffix in _NIFTI_SUFFIXES:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    else:
        name = p.stem
    return p.with_name(f"{name}.json")


def load_sidecar(image_path: str | Path) -> dict[str, Any]:
    """Read the JSON sidecar next to an image; empty dict if there is none."""
    p = sidecar_path(image_path)
    if not p.exists():
        return {}
    return json.loads(p.read_text())


@overload
def load_image(
    image: str | Path | np.ndarray,
    *,
    dtype: np.dtype | type | None = ...,
    with_geometry: Literal[False] = ...,
) -> np.ndarray: ...


@overload
def load_image(
    image: str | Path | np.ndarray,
    *,
    dtype: np.dtype | type | None = ...,
    with_geometry: Literal[True],
) -> tuple[np.ndarray, ImageGeometry]: ...


@overload
def load_image(
    image: str | Path | np.ndarray,
    *,
    dtype: np.dtype | type | None = ...,
    with_geometry: bool,
) -> np.ndarray | tuple[np.ndarray, ImageGeometry]: ...


def load_image(
    image: str | Path | np.ndarray,
    *,
    dtype: np.dtype | type | None = np.float32,
    with_geometry: bool = False,
) -> np.ndarray | tuple[np.ndarray, ImageGeometry]:
    """
    Load a NIfTI file (or pass an array through) as a NumPy array.

    Parameters
    ----------
    image
        Path to a NIfTI file, or an array (returned as-is, cast to ``dtype``).
    dtype
        Output dtype; ``None`` keeps the stored type.
    with_geometry
        Also return the :class:`ImageGeometry` (default geometry for arrays).
    """
    if isinstance(image, np.ndarray):
        arr = image if dtype is None else image.astype(dtype, copy=False)
        return (arr, ImageGeometry()) if with_geometry else arr

    import ants  # deferred: ANTs is heavy to import

    img = ants.image_read(str(image))
    arr = img.numpy()
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    if with_geometry:
        return arr, ImageGeometry.from_ants(img)
    return arr


def load_ants(
    path: str | Path,
    *,
    dtype: np.dtype | type | None = np.float32,
    all_axes: bool = False,
):
    """
    Legacy-style loader: ``(ants_image, array, spacing, origin)``.

    ``spacing`` and ``origin`` cover the first three axes (all axes if
    ``all_axes``); ``origin`` is a :class:`PlacedOrigin` carrying the direction
    cosines.  ``dtype=None`` keeps the stored data type.
    """
    import ants  # deferred: ANTs is heavy to import

    img = ants.image_read(str(path))
    n = img.dimension if all_axes else min(img.dimension, 3)
    arr = img.numpy()
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    spacing = tuple(float(x) for x in img.spacing[:n])
    origin = PlacedOrigin(img.origin[:n], np.asarray(img.direction, dtype=float)[:n, :n])
    return img, arr, spacing, origin


def to_ants(
    arr: np.ndarray,
    spacing: Any = None,
    origin: Any = None,
    *,
    like: Any = None,
    dtype: np.dtype | type = np.float32,
):
    """
    Build an in-memory ANTs image with full geometry (spacing, origin, direction).

    Either copy the geometry of ``like`` (an ANTs image) or use legacy
    ``spacing`` / ``origin`` (a :class:`PlacedOrigin` origin supplies the
    direction).  Extra array axes get spacing 1 / origin 0 / identity direction.
    """
    import ants  # deferred: ANTs is heavy to import

    data = np.asarray(arr).astype(dtype, copy=False)
    ndim = data.ndim
    if like is not None:
        geom = ImageGeometry.from_ants(like)
    else:
        geom = ImageGeometry.from_parts(
            spacing if spacing is not None else (1.0,) * min(ndim, 3),
            origin if origin is not None else (0.0,) * min(ndim, 3),
        )
    sp = list(geom.spacing[:ndim]) + [1.0] * max(0, ndim - len(geom.spacing))
    org = list(geom.origin[:ndim]) + [0.0] * max(0, ndim - len(geom.origin))
    kwargs: dict[str, Any] = {"spacing": sp, "origin": org}
    if geom.direction is not None:
        d = np.asarray(geom.direction, dtype=float)
        k = min(d.shape[0], ndim)
        direction = np.eye(ndim)
        direction[:k, :k] = d[:k, :k]
        kwargs["direction"] = direction
    return ants.from_numpy(data, **kwargs)


def save_nifti(
    arr: np.ndarray,
    path: str | Path,
    *,
    geometry: ImageGeometry | None = None,
    reference: str | Path | None = None,
    spacing: Any = None,
    origin: Any = None,
    sidecar: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | bool = True,
    dtype: np.dtype | type = np.float32,
) -> Path:
    """
    Write an array as NIfTI plus a JSON sidecar with provenance.

    Parameters
    ----------
    arr
        Image data.  Spatial axes first; 4-D arrays keep the 4th axis.
    path
        Output path (``.nii`` or ``.nii.gz``).  Parent directories are created.
    geometry
        Spacing/origin/direction to write.  Ignored if ``reference`` is given.
    reference
        Image whose geometry the output should copy (typically the input).
    spacing, origin
        Legacy alternative to ``geometry``.  If ``origin`` is a
        :class:`PlacedOrigin` its direction is written too.
    sidecar
        Extra sidecar keys (e.g. units, BIDS metadata).
    provenance
        ``True`` (default) records a basic provenance block; pass a dict from
        :func:`~mri_suite.core.provenance.build_provenance` for a full record
        (step, inputs, parameters); ``False`` writes no provenance.
    dtype
        On-disk dtype (default float32).
    """
    import ants  # deferred: ANTs is heavy to import

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if reference is not None:
        geometry = ImageGeometry.from_ants(ants.image_read(str(reference)))
    elif geometry is None and (spacing is not None or origin is not None):
        geometry = ImageGeometry.from_parts(
            spacing if spacing is not None else (1.0, 1.0, 1.0),
            origin if origin is not None else (0.0, 0.0, 0.0),
        )
    geometry = geometry or ImageGeometry()

    to_ants(arr, geometry.spacing, geometry.placed_origin, dtype=dtype).to_file(str(out))

    meta: dict[str, Any] = dict(sidecar or {})
    if provenance is True:
        meta["Provenance"] = build_provenance(hash_inputs=False)
    elif provenance:
        meta["Provenance"] = dict(provenance)
    if meta:
        sidecar_path(out).write_text(json.dumps(_json_safe(meta), indent=2))
    return out
