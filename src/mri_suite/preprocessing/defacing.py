"""
defacing.py — Remove facial features before sharing data
=========================================================
Structural MRI shows the face well enough to recognise someone from a 3-D
rendering, so data shared outside the study (public repositories, most
data-use agreements) should be defaced.  ``deface_image`` removes everything in
front of and below a plane that just clears the brain:

1. Project the brain mask onto the sagittal plane (anterior × superior, in
   world millimetres, so voxel order, spacing and obliquity do not matter).
2. Take the convex hull of that projection.  Of its edges, the one facing
   most nearly anterior-inferior is tangent to the brain on the face side.
3. Move that line ``buffer_mm`` away from the brain and zero every voxel
   beyond it, in every sagittal slice.

This is the Quickshear approach (Schimke & Hale 2011).  Because the plane is
tangent to the convex hull of the brain, no brain voxel can be removed; the
buffer also keeps the meninges and the frontal and temporal poles.

References
----------
Schimke N, Hale J. Quickshear defacing for neuroimages. Proceedings of the
2nd USENIX Conference on Health Security and Privacy, 2011.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from mri_suite.core.io import ImageGeometry, load_sidecar, save_nifti

logger = logging.getLogger(__name__)

__all__ = ["deface_image"]

# Anterior-inferior unit vector in the (anterior, superior) plane.
_FACE_DIR = np.array([1.0, -1.0]) / np.sqrt(2.0)


def _world_coords(img: Any) -> np.ndarray:
    """World (LPS, mm) coordinates of every voxel centre, shape (x, y, z, 3)."""
    shape = img.shape[:3]
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    d = np.asarray(img.direction, dtype=float)[:3, :3]
    sp = np.asarray(img.spacing[:3], dtype=float)
    return np.asarray(img.origin[:3], dtype=float) + (idx * sp) @ d.T


def _shear_line(points_as: np.ndarray) -> tuple[np.ndarray, float]:
    """Outward normal and offset of the hull edge facing anterior-inferior."""
    from scipy.spatial import ConvexHull

    pts = np.unique(np.round(points_as, 2), axis=0)
    if len(pts) < 3:
        raise ValueError("The brain mask is too small to define a defacing plane.")
    hull = ConvexHull(pts)
    v = pts[hull.vertices]  # counter-clockwise in 2-D
    nxt = np.roll(v, -1, axis=0)
    edge = nxt - v
    normals = np.stack([edge[:, 1], -edge[:, 0]], axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    k = int(np.argmax(normals @ _FACE_DIR))
    n = normals[k]
    return n, float(n @ v[k])


def deface_image(
    image: str,
    brain_mask: str | np.ndarray | None = None,
    buffer_mm: float = 10.0,
    outdir: str | None = None,
) -> dict:
    """
    Remove the face from a head image (Quickshear-style plane cut).

    Parameters
    ----------
    image : str
        3-D or 4-D NIfTI (T1w, T2w, FLAIR, ...).  Any voxel orientation.
    brain_mask : str, ndarray or None
        Brain mask.  A path may be on another grid (it is resampled with
        nearest neighbour); an array must match the image grid.  When None,
        the mask comes from ``segmentation.segment_brain_mask`` (needs the
        optional ``antspynet`` package).
    buffer_mm : float
        Distance between the brain and the cut, in mm.  Larger keeps more of
        the frontal bone and orbits; smaller removes more of the face.
    outdir : str or None
        If given, writes ``<stem>_defaced.nii.gz`` (with a sidecar recording
        the cut) and ``<stem>_defacemask.nii.gz`` (1 where voxels were removed).

    Returns
    -------
    dict with ``defaced`` (array), ``removed`` (bool array, 3-D),
    ``removed_fraction`` (of non-zero voxels in the first volume),
    ``plane_normal`` (unit vector, world LPS), ``plane_offset_mm`` and the
    output paths (None without ``outdir``).
    """
    import ants

    img = ants.image_read(str(image))
    data = img.numpy()
    shape3 = data.shape[:3]
    ref3 = (
        img
        if img.dimension == 3
        else ants.from_numpy(
            data[..., 0].astype(np.float32),
            spacing=img.spacing[:3],
            origin=img.origin[:3],
            direction=np.asarray(img.direction, dtype=float)[:3, :3],
        )
    )

    if brain_mask is None:
        try:
            from mri_suite.segmentation.segmentation_ml import segment_brain_mask

            mask = np.asarray(segment_brain_mask(str(image)), dtype=bool)
        except ImportError as exc:
            raise ImportError(
                "deface_image needs a brain mask: pass brain_mask=, or install "
                "the optional antspynet package for automatic brain extraction."
            ) from exc
    elif isinstance(brain_mask, np.ndarray):
        mask = np.asarray(brain_mask, dtype=bool)
    else:
        m_img = ants.image_read(str(brain_mask))
        if m_img.dimension > 3:
            raise ValueError("brain_mask must be 3-D.")
        if (
            m_img.shape != shape3
            or not np.allclose(m_img.spacing, ref3.spacing)
            or not np.allclose(m_img.origin, ref3.origin)
            or not np.allclose(m_img.direction, ref3.direction)
        ):
            m_img = ants.resample_image_to_target(m_img, ref3, interp_type="nearestNeighbor")
        mask = m_img.numpy() > 0.5
    if mask.shape != shape3:
        raise ValueError(f"brain_mask shape {mask.shape} does not match image {shape3}.")
    if not mask.any():
        raise ValueError("brain_mask is empty.")

    world = _world_coords(ref3)
    # LPS: anterior = -y, superior = +z.
    a_s = np.stack([-world[..., 1], world[..., 2]], axis=-1)
    n, offset = _shear_line(a_s[mask])
    facing = float(n @ _FACE_DIR)
    if facing < 0.5:
        warnings.warn(
            "The defacing plane does not face anterior-inferior "
            f"(alignment {facing:.2f}); check the image orientation and the brain mask.",
            UserWarning,
            stacklevel=2,
        )
    removed = (a_s @ n) > offset + float(buffer_mm)
    if (removed & mask).any():  # cannot happen for a convex-hull tangent
        raise RuntimeError("Defacing plane intersects the brain mask.")

    defaced = data.copy()
    defaced[removed] = 0
    first = data if data.ndim == 3 else data[..., 0]
    nonzero = first != 0
    frac = float((removed & nonzero).sum() / max(int(nonzero.sum()), 1))
    # Plane normal in world LPS: (a, s) = (-y, z).
    normal_lps = np.array([0.0, -n[0], n[1]])

    paths: dict[str, str | None] = {"defaced_path": None, "mask_path": None}
    if outdir is not None:
        Path(outdir).mkdir(parents=True, exist_ok=True)
        stem = Path(image).name.split(".")[0]
        defaced_path = str(Path(outdir) / f"{stem}_defaced.nii.gz")
        mask_path = str(Path(outdir) / f"{stem}_defacemask.nii.gz")
        paths["defaced_path"] = defaced_path
        paths["mask_path"] = mask_path
        meta = load_sidecar(image)
        meta["Defacing"] = {
            "Method": "Quickshear-style plane cut (Schimke & Hale 2011)",
            "BufferMM": float(buffer_mm),
            "PlaneNormalLPS": normal_lps.round(6).tolist(),
            "PlaneOffsetMM": round(offset + float(buffer_mm), 4),
            "RemovedFraction": round(frac, 6),
        }
        save_nifti(
            defaced,
            defaced_path,
            reference=image,
            sidecar=meta,
            dtype=data.dtype if np.issubdtype(data.dtype, np.floating) else np.float32,
        )
        save_nifti(
            removed.astype(np.uint8),
            mask_path,
            geometry=ImageGeometry.from_ants(ref3),
            sidecar={"Description": "Voxels removed by defacing"},
            dtype=np.uint8,
        )
    logger.info(f"[deface] removed {frac:.1%} of non-zero voxels (buffer {buffer_mm} mm)")
    return {
        "defaced": defaced,
        "removed": removed,
        "removed_fraction": frac,
        "plane_normal": normal_lps,
        "plane_offset_mm": offset + float(buffer_mm),
        **paths,
    }
