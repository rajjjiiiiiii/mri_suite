"""Synthetic inputs for example 17 (voxelwise group analysis).

Twenty "control" and twenty "MS" T1 maps on the small default grid.  Every subject gets a
smooth tissue-like T1 map (white matter ~800 ms, grey matter ~1300 ms) with a subject-specific
global offset and noise.  MS maps are ~90 ms longer in the white-matter core, so the t-test,
FDR, permutation and TFCE steps find a real, spatially extended effect.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

from .common import SHAPE, ellipsoid, rng, tissue_maps, write_nifti

TIMEOUT = 300

N_PER_GROUP = 20
MS_EFFECT_MS = 90.0


def make(data_dir) -> None:
    data_dir = Path(data_dir)
    m = tissue_maps(SHAPE, seed=5)
    brain = m["brain"]
    # Group-level template: tissue T1 without the per-voxel wiggle, so subjects differ only by their own noise.
    template = np.where(m["wm"], 800.0, np.where(m["gm"], 1300.0, np.where(m["csf"], 2500.0, 0.0)))
    hippo = ellipsoid(SHAPE, (0.25, 0.25, 0.4)) & brain

    write_nifti(data_dir, "group/MNI_brain_mask_2mm.nii.gz", brain.astype(np.float32), spacing=(2.0, 2.0, 2.0))
    write_nifti(data_dir, "group/MNI_hippocampus_bilateral_2mm.nii.gz", hippo.astype(np.float32), spacing=(2.0, 2.0, 2.0))

    r = rng(17)
    for group, folder, prefix, effect in (("control", "controls", "ctrl", 0.0), ("ms", "ms", "ms", MS_EFFECT_MS)):
        for i in range(N_PER_GROUP):
            noise = ndimage.gaussian_filter(r.standard_normal(SHAPE), 0.8) * 60.0
            offset = 25.0 * r.standard_normal()
            t1 = (template + offset + noise + effect * m["wm"]) * brain
            write_nifti(data_dir, f"{folder}/T1/{prefix}{i:02d}_T1.nii.gz", t1, spacing=(2.0, 2.0, 2.0))
