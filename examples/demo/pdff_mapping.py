"""Synthetic inputs for example 31 (PDFF mapping): complex and magnitude multi-echo GRE of a toy liver.

Forward model (the one the library fits):
    S(TE) = exp(i*phi) * (W*E_w + F*E_f*Psi(TE)) * exp((-R2* + i*2*pi*f_B0) * TE)
with the Hamilton 2011 liver fat spectrum Psi, a smooth PDFF map (about 5-35 %), R2* near 50 1/s,
a smooth field offset of a few tens of Hz, T1 weighting for FA 3 deg / TR 6 ms, and complex Gaussian
noise (so the magnitude image is Rician).  Everything outside the liver mask is noise only.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from mri_suite.mapping.body.pdff_mapping import FAT_PEAKS_LIVER

from .common import ellipsoid, rng, write_nifti

# Must match the constants at the top of the example.
TE_MS = [2.30, 3.45, 4.60, 5.75, 6.90, 8.05]
FLIP_DEG, TR_MS = 3.0, 6.0
T1_WATER_MS, T1_FAT_MS = 809.0, 371.0
SHAPE = (16, 16, 6)
SPACING = (2.5, 2.5, 5.0)
SIGMA = 1.5                     # noise per channel; liver signal is about 100, so SNR is about 65


def _ernst(t1_ms: float) -> float:
    e1, a = np.exp(-TR_MS / t1_ms), np.deg2rad(FLIP_DEG)
    return np.sin(a) * (1 - e1) / (1 - e1 * np.cos(a))


def make(data_dir) -> None:
    r = rng(31)
    liver = ellipsoid(SHAPE, (0.8, 0.8, 0.8))
    gx, gy, gz = np.meshgrid(*[np.linspace(-1, 1, n) for n in SHAPE], indexing="ij")

    pdff = np.clip(0.18 + 0.14 * gx + 0.04 * gy, 0.03, 0.4)      # smooth, 5-35 % across the liver
    r2s = 50.0 + 15.0 * gz                                         # 1/s
    f_b0 = 25.0 * gx - 15.0 * gy                                   # Hz, smooth
    phi = 0.6 * gx + 0.3 * gy                                      # receive phase (rad)

    # Water/fat amplitudes: S0 = 100 in total, fat fraction pdff = F/(W+F) before T1 weighting
    amp = 100.0 / (_ernst(T1_WATER_MS) * (1 - pdff) + _ernst(T1_FAT_MS) * pdff)
    w = amp * (1 - pdff) * _ernst(T1_WATER_MS)
    f = amp * pdff * _ernst(T1_FAT_MS)

    te_s = np.asarray(TE_MS) / 1000.0
    psi = sum(a * np.exp(2j * np.pi * hz * te_s) for a, hz in FAT_PEAKS_LIVER) / sum(a for a, _ in FAT_PEAKS_LIVER)
    te = te_s[None, None, None, :]
    sig = np.exp(1j * phi)[..., None] * (w[..., None] + f[..., None] * psi) * np.exp(
        (-r2s[..., None] + 2j * np.pi * f_b0[..., None]) * te
    )
    sig = sig * liver[..., None]
    sig = sig + SIGMA * (r.standard_normal(sig.shape) + 1j * r.standard_normal(sig.shape))

    nib.save(
        nib.Nifti1Image(sig.astype(np.complex64), np.diag([*SPACING, 1.0])),
        str(Path(data_dir) / "sub01_mGRE_complex.nii.gz"),
    )
    write_nifti(data_dir, "sub01_mGRE_magnitude.nii.gz", np.abs(sig), spacing=SPACING)
    write_nifti(data_dir, "sub01_liver_mask.nii.gz", liver, spacing=SPACING)
