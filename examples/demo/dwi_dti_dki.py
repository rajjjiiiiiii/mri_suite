"""Synthetic inputs for example 02 (ADC, IVIM, DTI, DKI, FWE-DTI)."""

from __future__ import annotations

import numpy as np

from .common import SHAPE, add_noise, tissue_maps, write_nifti

TIMEOUT = 300


def _gradient_dirs(n: int) -> np.ndarray:
    """``n`` roughly uniform unit vectors (Fibonacci sphere), shape (n, 3)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


def make(data_dir) -> None:
    m = tissue_maps(SHAPE)
    brain, wm, csf, m0 = m["brain"], m["wm"], m["csf"], m["m0"]
    # Mean diffusivity (mm^2/s): WM 0.7e-3, GM 0.85e-3, CSF 3e-3
    adc = np.where(wm, 0.7e-3, np.where(csf, 3.0e-3, 0.85e-3))
    mask = brain[..., None]

    def noisy(stack, seed):
        return add_noise(stack * mask, 5.0, seed=seed, rician=True) * mask

    # ADC: b = 0, 500, 1000
    b = np.array([0, 500, 1000.0])
    write_nifti(data_dir, "sub01_DWI.nii.gz", noisy(m0[..., None] * np.exp(-adc[..., None] * b), 1))

    # IVIM: perfusion fraction 10 % in brain, D* = 20e-3
    b = np.array([0, 10, 20, 50, 100, 200, 400, 800, 1000.0])
    f, dstar = 0.1, 20e-3
    sig = m0[..., None] * (
        f * np.exp(-b * (adc[..., None] + dstar)) + (1 - f) * np.exp(-b * adc[..., None])
    )
    write_nifti(data_dir, "sub01_IVIM.nii.gz", noisy(sig, 2))

    # DKI: K = 1 in tissue, 0 in CSF
    b = np.array([0, 500, 1000, 2000, 3000.0])
    k = np.where(csf, 0.0, 1.0)[..., None]
    a = adc[..., None]
    write_nifti(data_dir, "sub01_DKI.nii.gz", noisy(m0[..., None] * np.exp(-b * a + (b * a) ** 2 * k / 6), 3))

    # DTI: 1 b=0 + 30 directions at b = 1000.  WM is a prolate tensor along x, the rest isotropic.
    dirs = _gradient_dirs(30)
    bvals = np.r_[0.0, np.full(30, 1000.0)]
    bvecs = np.vstack([np.zeros((1, 3)), dirs])  # (N, 3)
    par = np.where(wm, 1.5e-3, adc)
    perp = np.where(wm, 0.3e-3, adc)
    cos2 = bvecs[:, 0] ** 2  # fibre along x
    d_g = perp[..., None] + (par - perp)[..., None] * cos2  # ADC along each gradient
    write_nifti(data_dir, "sub01_DTI.nii.gz", noisy(m0[..., None] * np.exp(-bvals * d_g), 4))
    np.savetxt(f"{data_dir}/sub01_DTI.bval", bvals[None, :], fmt="%g")
    np.savetxt(f"{data_dir}/sub01_DTI.bvec", bvecs.T, fmt="%.6f")  # FSL layout (3, N)
