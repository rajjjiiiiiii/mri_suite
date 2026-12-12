"""Synthetic inputs for example 16 (radiomics): a T1 map with a heterogeneous lesion.

The lesion is an ellipsoid whose T1 rises from ~1500 ms at the rim to ~2200 ms in a
necrotic core, with spatially smooth texture on top, so first-order, GLCM and shape
features all have something to measure.  The mask crosses the middle axial slice.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .common import SHAPE, ellipsoid, rng, tissue_maps, write_nifti


def make(data_dir) -> None:
    m = tissue_maps(SHAPE, seed=4)
    lesion = ellipsoid(SHAPE, (0.45, 0.35, 0.6)) & m["brain"]

    grids = np.meshgrid(*[np.linspace(-1, 1, n) for n in SHAPE], indexing="ij")
    depth = 1.0 - np.sqrt(sum((g / r) ** 2 for g, r in zip(grids, (0.45, 0.35, 0.6)))).clip(0, 1)

    texture = ndimage.gaussian_filter(rng(6).standard_normal(SHAPE), 1.0)
    texture /= texture.std()

    t1 = np.where(m["brain"], m["t1"], 0.0)
    t1[lesion] = 1500.0 + 700.0 * depth[lesion] + 80.0 * texture[lesion]

    write_nifti(data_dir, "sub01_T1_map.nii.gz", t1)
    write_nifti(data_dir, "sub01_tumour_mask.nii.gz", lesion.astype(np.float32))
