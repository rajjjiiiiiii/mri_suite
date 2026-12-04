"""
Shared image I/O for mri_suite.

One place to read and write NIfTI images and their JSON sidecars, so every
module handles geometry, dtypes and provenance the same way.  This replaces
the per-module ``_load`` / ``_save`` / ``_save_nifti`` helpers, which are
being migrated here (see CHANGELOG).

Geometry is carried in :class:`ImageGeometry` (spacing, origin, direction),
matching what ANTs stores, so maps written here line up with their inputs.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mri_suite.core.provenance import _json_safe, build_provenance

_NIFTI_SUFFIXES = (".nii.gz", ".nii")


@dataclass(frozen=True)
class ImageGeometry:
    """Physical-space geometry of an image (first three spatial axes)."""

    spacing: tuple[float, ...] = (1.0, 1.0, 1.0)
    origin: tuple[float, ...] = (0.0, 0.0, 0.0)
    direction: np.ndarray | None = None  # 3x3 direction cosines; None = identity

    @classmethod
    def from_ants(cls, img: Any) -> ImageGeometry:
        nd = min(img.dimension, 3)
        direction = np.asarray(img.direction)[:nd, :nd] if nd == 3 else None
        return cls(
            spacing=tuple(float(s) for s in img.spacing[:nd]),
            origin=tuple(float(o) for o in img.origin[:nd]),
            direction=direction,
        )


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


def save_nifti(
    arr: np.ndarray,
    path: str | Path,
    *,
    geometry: ImageGeometry | None = None,
    reference: str | Path | None = None,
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
    geometry = geometry or ImageGeometry()

    data = np.asarray(arr).astype(dtype, copy=False)
    ndim = data.ndim
    spacing = list(geometry.spacing[: min(ndim, 3)])
    origin = list(geometry.origin[: min(ndim, 3)])
    # pad for 4-D (time/volume axis)
    while len(spacing) < ndim:
        spacing.append(1.0)
        origin.append(0.0)
    kwargs: dict[str, Any] = {"spacing": spacing, "origin": origin}
    if geometry.direction is not None and ndim >= 3:
        direction = np.eye(ndim)
        direction[:3, :3] = geometry.direction
        kwargs["direction"] = direction
    ants.from_numpy(data, **kwargs).to_file(str(out))

    meta: dict[str, Any] = dict(sidecar or {})
    if provenance is True:
        meta["Provenance"] = build_provenance(hash_inputs=False)
    elif provenance:
        meta["Provenance"] = dict(provenance)
    if meta:
        sidecar_path(out).write_text(json.dumps(_json_safe(meta), indent=2))
    return out
