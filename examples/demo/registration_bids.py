"""Synthetic inputs for example 07 (registration, atlas ROIs, BIDS output).

A toy "template" head, a label atlas of 12 regions, and three subjects whose T1w is the
template shifted and slightly rescaled.  Parameter maps share the subject geometry.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .common import ellipsoid, rng, write_nifti

TIMEOUT = 300
SHAPE = (32, 32, 16)
FU_SHIFT = (0.8, -0.6, 0.0)


def _head(shape=SHAPE) -> np.ndarray:
    """Smooth T1w-like intensity: bright WM core, darker GM shell, dark ventricle."""
    brain = ellipsoid(shape, (0.85, 0.85, 0.85))
    wm = ellipsoid(shape, (0.5, 0.55, 0.5))
    ventricle = ellipsoid(shape, (0.15, 0.25, 0.2))
    img = np.where(brain, 0.6, 0.0) + np.where(wm, 0.35, 0.0) - np.where(ventricle, 0.5, 0.0)
    return ndi.gaussian_filter(img, 0.8) * 1000.0


def _atlas(shape=SHAPE) -> np.ndarray:
    """Labels 1-12: frontal/temporal/occipital by side, 4 deep blobs (7-10), WM (11, 12)."""
    x, y, z = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    brain = ellipsoid(shape, (0.85, 0.85, 0.85))
    left = x < 0
    lab = np.zeros(shape, dtype=np.int16)
    for cond, lo, hi in (
        (y > 0.2, 1, 2),
        ((y <= 0.2) & (z < 0), 3, 4),
        (y <= -0.3, 5, 6),
    ):
        sel = brain & cond
        lab[sel] = np.where(left, lo, hi)[sel]
    centres = ((-0.3, -0.1, -0.3), (0.3, -0.1, -0.3), (-0.2, 0.2, 0.2), (0.2, 0.2, 0.2))
    for k, (cx, cy, cz) in zip((7, 8, 9, 10), centres):
        lab[(((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) < 0.04) & brain] = k
    wm = ellipsoid(shape, (0.4, 0.4, 0.4)) & (lab != 0) & (lab < 7)
    lab[wm] = np.where(left, 11, 12)[wm]
    return lab


def _subject(base: np.ndarray, shift, scale: float, seed: int) -> np.ndarray:
    centre = np.array(base.shape) / 2
    moved = ndi.affine_transform(base, np.eye(3) * scale, offset=(1 - scale) * centre, order=1)
    moved = ndi.shift(moved, shift, order=1)
    return np.clip(moved + 5.0 * rng(seed).standard_normal(base.shape), 0, None)


def make(data_dir) -> None:
    base = _head()
    write_nifti(data_dir, "MNI152_T1_1mm.nii.gz", base)
    write_nifti(data_dir, "Hammers_n30_MNI152.nii.gz", _atlas())

    shifts = {"01": (1.5, -1.0, 0.5), "02": (-1.0, 1.5, 0.0), "03": (0.5, 0.5, -0.5)}
    scales = {"01": 1.03, "02": 0.97, "03": 1.0}
    for i, (sub, shift) in enumerate(shifts.items()):
        t1w = _subject(base, shift, scales[sub], seed=10 + i)
        write_nifti(data_dir, f"sub{sub}_ses-BL_T1w.nii.gz", t1w)
        # Follow-up: baseline with a small rigid shift and fresh noise
        fu = ndi.shift(t1w, FU_SHIFT, order=1) + 3.0 * rng(20 + i).standard_normal(t1w.shape)
        write_nifti(data_dir, f"sub{sub}_ses-FU_T1w.nii.gz", np.clip(fu, 0, None))
        mask = ndi.shift(ellipsoid(SHAPE, (0.85, 0.85, 0.85)).astype(float), shift, order=1) > 0.5
        write_nifti(data_dir, f"sub{sub}_brain_mask.nii.gz", mask)

        # Parameter maps: smooth, tissue-dependent, in subject geometry
        tissue = np.clip(t1w / 1000.0, 0, 1) * mask
        maps = {
            "T1map": 800 + 700 * (1 - tissue),
            "T2map": 70 + 60 * (1 - tissue),
            "FAmap": 0.2 + 0.5 * tissue,
            "Ktmap": 0.02 + 0.1 * (1 - tissue),
            "vemap": 0.1 + 0.3 * (1 - tissue),
            "CBFmap": 30 + 40 * (1 - tissue),
        }
        for name, arr in maps.items():
            write_nifti(data_dir, f"sub{sub}_{name}.nii.gz", arr * mask)
        if sub == "01":
            for name in ("T1map", "Ktmap"):
                shifted = ndi.shift(maps[name] * mask, FU_SHIFT, order=1)
                write_nifti(data_dir, f"sub01_ses-FU_{name}.nii.gz", shifted)
