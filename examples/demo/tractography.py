"""Synthetic inputs for example 22 (tractography): a fanning white-matter bundle along x."""

from __future__ import annotations

import numpy as np

from .common import ellipsoid, write_nifti

SHAPE = (32, 20, 10)
SPACING = (2.0, 2.0, 2.0)


def make(data_dir) -> None:
    wm = ellipsoid(SHAPE, (0.97, 0.85, 0.85))
    ny = SHAPE[1]
    y = np.arange(ny)
    # Fibre direction fans in the xy plane: angle grows linearly with y (up to +-20 degrees)
    theta = np.deg2rad(20.0) * (y - (ny - 1) / 2) / ((ny - 1) / 2)
    pev = np.zeros(SHAPE + (3,))
    pev[..., 0] = np.cos(theta)[None, :, None]
    pev[..., 1] = np.sin(theta)[None, :, None]

    lam1, lam_perp = 1.7e-3, 0.4e-3  # mm^2/s, a typical coherent bundle
    # D = lam_perp I + (lam1 - lam_perp) v v^T ; upper-triangular components
    dd = lam1 - lam_perp
    comps = [
        lam_perp + dd * pev[..., 0] ** 2,
        dd * pev[..., 0] * pev[..., 1],
        dd * pev[..., 0] * pev[..., 2],
        lam_perp + dd * pev[..., 1] ** 2,
        dd * pev[..., 1] * pev[..., 2],
        lam_perp + dd * pev[..., 2] ** 2,
    ]
    tensor = np.stack(comps, axis=-1) * wm[..., None]
    pev = pev * wm[..., None]

    md = (lam1 + 2 * lam_perp) / 3
    fa_val = np.sqrt(1.5 * ((lam1 - md) ** 2 + 2 * (lam_perp - md) ** 2) / (lam1**2 + 2 * lam_perp**2))
    fa = np.where(wm, fa_val, 0.0)

    # "Corticospinal" seed: a small block near the -x end of the bundle
    cy, cz = (SHAPE[1] - 1) / 2, (SHAPE[2] - 1) / 2
    yy, zz = np.meshgrid(np.arange(SHAPE[1]), np.arange(SHAPE[2]), indexing="ij")
    seed = np.zeros(SHAPE, bool)
    seed[3] = (np.abs(yy - cy) <= 2) & (np.abs(zz - cz) <= 1)
    seed &= wm

    write_nifti(data_dir, "sub01_DTI_tensor.nii.gz", tensor, spacing=SPACING)
    write_nifti(data_dir, "sub01_FA.nii.gz", fa, spacing=SPACING)
    write_nifti(data_dir, "sub01_PEV.nii.gz", pev, spacing=SPACING)
    write_nifti(data_dir, "sub01_WM_mask.nii.gz", wm.astype(np.float32), spacing=SPACING)
    write_nifti(data_dir, "sub01_CST_seed.nii.gz", seed.astype(np.float32), spacing=SPACING)
