"""Synthetic inputs for example 06 (synthetic MRI): quantitative maps and the raw contrasts they imply."""

from __future__ import annotations

import numpy as np

from .common import SHAPE, add_noise, tissue_maps, write_nifti


def make(data_dir) -> None:
    m = tissue_maps(SHAPE)
    brain, wm, csf = m["brain"], m["wm"], m["csf"]
    t1, t2, pd = np.where(brain, m["t1"], 0.0), np.where(brain, m["t2"], 0.0), m["m0"]

    # Quantitative maps
    write_nifti(data_dir, "sub01_T1map.nii.gz", t1)
    write_nifti(data_dir, "sub01_T2map.nii.gz", t2)
    write_nifti(data_dir, "sub01_PDmap.nii.gz", pd)
    write_nifti(data_dir, "sub01_T2starmap.nii.gz", 0.6 * t2)
    adc = np.where(wm, 0.7e-3, np.where(csf, 3.0e-3, 0.85e-3)) * brain
    write_nifti(data_dir, "sub01_ADCmap.nii.gz", adc)

    # Raw contrasts for SyntheticMRI.from_acquisition (TR = 5000 ms, the example's acq_params)
    safe_t1 = np.where(brain, t1, 1.0)
    safe_t2 = np.where(brain, t2, 1.0)
    tr = 5000.0

    def noisy(img, seed):
        return add_noise(img, 2.0, seed=seed) * brain

    for seed, ti in enumerate((300, 1000, 2000)):
        ir = np.abs(pd * np.exp(-10.0 / safe_t2) * (1 - 2 * np.exp(-ti / safe_t1) + np.exp(-tr / safe_t1)))
        write_nifti(data_dir, f"sub01_IR_TI{ti}.nii.gz", noisy(ir, 20 + seed))
    for seed, te in enumerate((10, 30, 80)):
        se = pd * (1 - np.exp(-tr / safe_t1)) * np.exp(-te / safe_t2)
        write_nifti(data_dir, f"sub01_SE_TE{te}.nii.gz", noisy(se, 30 + seed))
