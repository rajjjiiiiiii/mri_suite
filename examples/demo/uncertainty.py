"""Synthetic inputs for example 27 (uncertainty): an IR series, its T1 map and brain / GM masks."""

from __future__ import annotations

import numpy as np

from .common import add_noise, tissue_maps, write_nifti

# Smaller than the default volume: the voxelwise bootstrap does 200 fits per brain voxel.
SHAPE = (16, 16, 6)
TI_MS = [100, 300, 600, 1000, 2000, 3000]   # as in the example


def make(data_dir) -> None:
    m = tissue_maps(SHAPE, seed=27)
    brain = m["brain"]
    t1 = np.where(brain, m["t1"], 0.0)
    safe_t1 = np.where(brain, m["t1"], 1.0)

    # Magnitude inversion recovery, M0 about 1000 a.u. and noise sigma 10 a.u. (SNR 100 at TI = infinity)
    series = np.stack([np.abs(m["m0"] * (1 - 2 * np.exp(-ti / safe_t1))) for ti in TI_MS], axis=-1)
    series = add_noise(series, 10.0, seed=3, rician=True) * brain[..., None]

    write_nifti(data_dir, "sub01_IR_series.nii.gz", series, sidecar={"InversionTime": TI_MS})
    write_nifti(data_dir, "sub01_T1_map.nii.gz", t1)
    write_nifti(data_dir, "sub01_brain_mask.nii.gz", brain)
    write_nifti(data_dir, "sub01_GM_mask.nii.gz", m["gm"])
