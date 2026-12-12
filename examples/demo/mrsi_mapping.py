"""Synthetic inputs for example 26 (1H MRSI metabolite mapping): complex FIDs plus ROI masks."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from .common import SHAPE, ellipsoid, rng, write_nifti

# Must match the constants at the top of the example.
DWELL_S, CARRIER_MHZ, N_PTS = 1.0e-4, 127.7, 1024
T2STAR_S = 0.04            # Lorentzian decay of every line (about 8 Hz wide)

# (ppm, amplitude in normal tissue, amplitude in tumour)
PEAKS = {
    "NAA": (2.01, 10.0, 5.0),
    "Glx": (2.25, 3.0, 3.0),
    "Cr": (3.02, 8.0, 7.0),
    "Cho": (3.22, 9.0, 14.0),
    "mI": (3.56, 4.0, 4.0),
}
WATER = (4.70, 12.0)       # residual water after suppression


def make(data_dir) -> None:
    r = rng(26)
    brain = ellipsoid(SHAPE, (0.85, 0.85, 0.85))
    tumour = ellipsoid(SHAPE, (0.3, 0.3, 0.5)) & brain
    tumour = np.roll(tumour, 4, axis=0)
    normal = brain & ~np.roll(ellipsoid(SHAPE, (0.5, 0.5, 0.8)), 4, axis=0) & ellipsoid(SHAPE, (0.6, 0.6, 0.8))

    t = np.arange(N_PTS) * DWELL_S
    decay = np.exp(-t / T2STAR_S)
    fid = np.zeros((*SHAPE, N_PTS), dtype=np.complex64)
    shift_hz = r.uniform(-8, 8, SHAPE)        # per-voxel B0 offset
    for idx in np.ndindex(SHAPE):
        if not brain[idx]:
            continue
        sig = np.zeros(N_PTS, dtype=complex)
        for ppm, a_norm, a_tum in PEAKS.values():
            amp = a_tum if tumour[idx] else a_norm
            f_hz = (ppm - WATER[0]) * CARRIER_MHZ + shift_hz[idx]
            sig += amp * np.exp(2j * np.pi * f_hz * t)
        sig += WATER[1] * np.exp(2j * np.pi * shift_hz[idx] * t)
        fid[idx] = sig * decay
    noise = 0.05 * (r.standard_normal(fid.shape) + 1j * r.standard_normal(fid.shape))
    fid += (noise * brain[..., None]).astype(np.complex64)

    img = nib.Nifti1Image(fid, np.eye(4))
    nib.save(img, str(Path(data_dir) / "sub01_mrsi_fid.nii.gz"))
    write_nifti(data_dir, "sub01_brain_mask.nii.gz", brain)
    write_nifti(data_dir, "sub01_tumour_mask.nii.gz", tumour)
    write_nifti(data_dir, "sub01_normal_mask.nii.gz", normal)
