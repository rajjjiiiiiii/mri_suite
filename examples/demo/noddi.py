"""Synthetic inputs for example 03 (NODDI): three subjects, one shared protocol."""

from __future__ import annotations

import numpy as np

from mri_suite.mapping.diffusion.noddi_mapping import NODDIModel

from .common import SHAPE, add_noise, tissue_maps, write_nifti

TIMEOUT = 300


def _shell_directions(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


def make(data_dir) -> None:
    m = tissue_maps(SHAPE)
    brain, wm, gm, csf, m0 = m["brain"], m["wm"], m["gm"], m["csf"], m["m0"]

    # Protocol: 5 b=0, 15 directions at b=1000, 30 directions at b=2000 (50 volumes)
    b_vals = np.r_[np.zeros(5), np.full(15, 1000.0), np.full(30, 2000.0)]
    b_vecs = np.vstack([np.zeros((5, 3)), _shell_directions(15), _shell_directions(30)])
    np.savetxt(f"{data_dir}/sub01_NODDI.bval", b_vals[None, :], fmt="%g")
    np.savetxt(f"{data_dir}/sub01_NODDI.bvec", b_vecs.T, fmt="%.6f")  # FSL layout (3, N)

    # Forward model: the NODDI signal for each tissue, fibres along x.
    model = NODDIModel()
    fibre = np.array([1.0, 0.0, 0.0])
    tissue = {  # region: (ficvf, ODI, fiso)
        "wm": (wm, (0.62, 0.18, 0.05)),  # coherent, dense neurites
        "gm": (gm, (0.33, 0.62, 0.10)),  # dispersed, sparse neurites
        "csf": (csf, (0.05, 0.50, 1.0)),  # pure free water
    }
    clean = np.zeros(SHAPE + (len(b_vals),))
    for region, (ficvf, odi, fiso) in tissue.values():
        clean[region] = model.predict(ficvf, odi, fiso, fibre, b_vals, b_vecs)
    clean *= m0[..., None]

    for k, sub in enumerate(("sub01", "sub02", "sub03")):
        noisy = add_noise(clean * (1 + 0.03 * k), 8.0, seed=10 + k, rician=True) * brain[..., None]
        write_nifti(data_dir, f"{sub}_NODDI.nii.gz", noisy)

    write_nifti(data_dir, "sub01_brain_mask.nii.gz", brain.astype(np.uint8))
    cst = wm.copy()
    cst[:6] = False  # a sub-region of white matter standing in for the corticospinal tract
    write_nifti(data_dir, "CST_mask.nii.gz", cst.astype(np.uint8))
