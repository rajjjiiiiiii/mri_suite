"""Synthetic inputs for example 19 (liver R2*, LIC and PDFF at 1.5 T)."""

from __future__ import annotations

import numpy as np

from mri_suite.mapping.body.pdff_mapping import FAT_PEAKS_LIVER

from .common import SHAPE, add_noise, ellipsoid, rng, write_nifti

TE_MS = np.array([4.60, 6.90, 9.20, 11.50, 13.80, 16.10])
FIELD_T = 1.5


def make(data_dir) -> None:
    r = rng(19)
    liver = ellipsoid(SHAPE, (0.6, 0.7, 0.7))
    smooth = 1.0 + 0.1 * r.standard_normal(SHAPE)

    r2star = np.where(liver, 55.0 * smooth, 0.0)  # s^-1, mild iron load
    pdff = np.where(liver, 0.12 * smooth, 0.0)  # fraction
    s0 = np.where(liver, 1000.0, 0.0)

    # Multi-peak fat phasor (peak offsets in the library scale with field)
    amp = np.array([a for a, _ in FAT_PEAKS_LIVER])
    hz = np.array([f for _, f in FAT_PEAKS_LIVER]) * FIELD_T / 3.0
    amp = amp / amp.sum()
    psi = (amp[None, :] * np.exp(2j * np.pi * hz[None, :] * TE_MS[:, None] / 1000.0)).sum(axis=1)

    water = (1.0 - pdff)[..., None]
    fat = pdff[..., None]
    decay = np.exp(-r2star[..., None] * TE_MS / 1000.0)
    signal = s0[..., None] * np.abs(water + fat * psi) * decay
    signal = add_noise(signal, 4.0, seed=3, rician=True) * liver[..., None]

    write_nifti(data_dir, "sub01_mGRE.nii.gz", signal, spacing=(2.0, 2.0, 5.0))
    write_nifti(data_dir, "sub01_liver_mask.nii.gz", liver.astype(np.float32), spacing=(2.0, 2.0, 5.0))
    write_nifti(data_dir, "sub01_T1w.nii.gz", np.where(liver, 600.0, 100.0) * smooth, spacing=(2.0, 2.0, 5.0))
