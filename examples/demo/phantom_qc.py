"""Synthetic inputs for example 23 (phantom QC): ACR slice 5 (two repeats) and a NIST T1 map."""

from __future__ import annotations

import numpy as np

from mri_suite.qc.phantom_qc import NIST_T1_REFERENCE_3T_MS

from .common import rng, write_nifti

N = 240  # pixels per side
PIXEL_MM = 1.0
DIAMETER_MM = 190.0


def _disk(n, radius_px, centre=None):
    c = ((n - 1) / 2,) * 2 if centre is None else centre
    yy, xx = np.mgrid[:n, :n]
    return np.hypot(yy - c[0], xx - c[1]) <= radius_px


def _acquisition(seed: int) -> np.ndarray:
    """Water-filled disk (190 mm) with mild shading, 1 % N/2 ghosts along axis 0 and Rician noise."""
    r = rng(seed)
    radius_px = DIAMETER_MM / PIXEL_MM / 2
    yy, xx = np.mgrid[:N, :N]
    dist = np.hypot(yy - (N - 1) / 2, xx - (N - 1) / 2)
    shading = 1.0 - 0.06 * (dist / radius_px) ** 2  # centre-bright, ~6 % fall-off at the edge
    image = 1000.0 * shading * (dist <= radius_px)
    image = image + 0.01 * np.roll(image, N // 2, axis=0)
    sigma = 8.0
    return np.hypot(image + sigma * r.standard_normal(image.shape), sigma * r.standard_normal(image.shape))


def make(data_dir) -> None:
    sp = (PIXEL_MM, PIXEL_MM, 1.0)
    write_nifti(data_dir, "phantom_acr_slice5.nii.gz", _acquisition(1)[..., None], spacing=sp)
    write_nifti(data_dir, "phantom_acr_slice5_rep2.nii.gz", _acquisition(2)[..., None], spacing=sp)
    inner = _disk(N, DIAMETER_MM / PIXEL_MM / 2 - 5).astype(np.float32)  # excludes the wall
    write_nifti(data_dir, "phantom_acr_signal_mask.nii.gz", inner[..., None], spacing=sp)

    # NIST/CaliberMRI T1 array: 12 spheres on a ring, each at its 3 T reference value +- 3 %
    r = rng(23)
    n = 96
    centre = (n - 1) / 2
    t1_map = np.zeros((n, n))
    for i in range(1, 13):
        angle = 2 * np.pi * (i - 1) / 12
        c = (centre + 30 * np.sin(angle), centre + 30 * np.cos(angle))
        sphere = _disk(n, 4.0, c)
        t1_map[sphere] = NIST_T1_REFERENCE_3T_MS[i] * (1 + 0.03 * r.standard_normal())
        write_nifti(data_dir, f"phantom_sphere_{i:02d}_mask.nii.gz", sphere.astype(np.float32)[..., None])
    write_nifti(data_dir, "phantom_nist_t1_map.nii.gz", t1_map[..., None])
