"""Synthetic inputs for example 28 (longitudinal change): baseline/follow-up T1, warp, normative maps, ROIs."""

from __future__ import annotations

import numpy as np

from .common import SHAPE, rng, tissue_maps, write_nifti

SPACING = (2.0, 2.0, 2.0)   # mm; the example passes the image spacing to the Jacobian


def _box_ellipsoid(centre, radius):
    grids = np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij")
    return sum(((g - c) / r) ** 2 for g, c, r in zip(grids, centre, radius)) <= 1.0


def make(data_dir) -> None:
    r = rng(28)
    m = tissue_maps(SHAPE, seed=28)
    brain = m["brain"]
    t1_bl = np.where(brain, m["t1"], 0.0)

    # Follow-up: 12 months later, T1 up about 1.5 % in the brain with voxel noise (ms)
    t1_fu = np.where(brain, t1_bl * 1.015 + 8.0 * r.standard_normal(SHAPE), 0.0)

    # ROIs (kept inside the brain)
    cx = [(n - 1) / 2 for n in SHAPE]
    hipp = _box_ellipsoid((cx[0] - 5, cx[1] + 2, cx[2]), (2.5, 2.5, 2.0)) & brain
    thal = _box_ellipsoid((cx[0] + 1, cx[1] - 1, cx[2]), (2.5, 2.5, 2.0)) & brain
    cortex = m["gm"]

    # Displacement field (mm): about 0.5 % linear shrinkage towards the centre, i.e. mild atrophy
    grids = np.meshgrid(*[(np.arange(n) - (n - 1) / 2) * s for n, s in zip(SHAPE, SPACING)], indexing="ij")
    warp = np.stack([-0.005 * g for g in grids], axis=-1) + 0.01 * r.standard_normal((*SHAPE, 3))

    # Normative (healthy control) change in T1: small mean, 15 ms spread
    norm_mean = np.where(brain, 5.0, 0.0)
    norm_std = np.where(brain, 15.0, 0.0)

    write_nifti(data_dir, "sub01_T1_BL.nii.gz", t1_bl, spacing=SPACING)
    write_nifti(data_dir, "sub01_T1_FU12M.nii.gz", t1_fu, spacing=SPACING)
    write_nifti(data_dir, "sub01_BL_to_FU_warp.nii.gz", warp, spacing=SPACING)
    write_nifti(data_dir, "ctrl_T1_change_mean.nii.gz", norm_mean, spacing=SPACING)
    write_nifti(data_dir, "ctrl_T1_change_std.nii.gz", norm_std, spacing=SPACING)
    write_nifti(data_dir, "sub01_brain_mask.nii.gz", brain, spacing=SPACING)
    write_nifti(data_dir, "hipp_mask.nii.gz", hipp, spacing=SPACING)
    write_nifti(data_dir, "thal_mask.nii.gz", thal, spacing=SPACING)
    write_nifti(data_dir, "cortex_mask.nii.gz", cortex, spacing=SPACING)
