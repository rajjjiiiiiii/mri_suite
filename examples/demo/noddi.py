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

    # Forward model: the library's own dictionary atom for each tissue plus free water.
    model = NODDIModel(n_odi=20, n_ficvf=20).build(b_vals, b_vecs, verbose=False)

    def atom(i_odi: int, i_ficvf: int) -> np.ndarray:
        return model.dictionary[:, i_odi * model.n_ficvf + i_ficvf]

    ball = np.exp(-b_vals * model.d_iso)
    tissue = {  # region: (atom, free-water fraction)
        "wm": (wm, atom(3, 12), 0.05),  # coherent, dense neurites
        "gm": (gm, atom(12, 6), 0.10),  # dispersed, sparse neurites
        "csf": (csf, atom(10, 0), 1.0),  # pure free water
    }
    clean = np.zeros(SHAPE + (len(b_vals),))
    for region, a, fiso in tissue.values():
        clean[region] = (1 - fiso) * a + fiso * ball
    clean *= m0[..., None]

    for k, sub in enumerate(("sub01", "sub02", "sub03")):
        noisy = add_noise(clean * (1 + 0.03 * k), 8.0, seed=10 + k, rician=True) * brain[..., None]
        write_nifti(data_dir, f"{sub}_NODDI.nii.gz", noisy)

    write_nifti(data_dir, "sub01_brain_mask.nii.gz", brain.astype(np.uint8))
    cst = wm.copy()
    cst[:6] = False  # a sub-region of white matter standing in for the corticospinal tract
    write_nifti(data_dir, "CST_mask.nii.gz", cst.astype(np.uint8))
