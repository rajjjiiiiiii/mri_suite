"""Synthetic inputs for example 25 (hyperpolarized 13C pyruvate-to-lactate exchange)."""

from __future__ import annotations

import numpy as np

from mri_suite.mapping.hyperpolarized.hyperpolarized_mri import simulate_hp_exchange

from .common import add_noise, write_nifti

SHAPE = (8, 8, 4)
TR_S, N_FRAMES = 3.0, 20          # as in the example: 60 s window
T1_PYR, T1_LAC = 30.0, 25.0
SPACING = (10.0, 10.0, 10.0)


def make(data_dir) -> None:
    # Tumour in the +x end (high kPL), normal tissue in the -x end (low kPL).
    ix = np.arange(SHAPE[0])[:, None, None] * np.ones(SHAPE)
    iy = np.arange(SHAPE[1])[None, :, None] * np.ones(SHAPE)
    tumour = (ix >= 5) & (iy >= 2)
    normal = (ix <= 2) & (iy >= 2)
    kpl = np.where(tumour, 0.12, np.where(normal, 0.03, 0.05))

    pyr = np.zeros((*SHAPE, N_FRAMES))
    lac = np.zeros_like(pyr)
    for idx in np.ndindex(SHAPE):
        sim = simulate_hp_exchange(
            kPL=float(kpl[idx]), t1_pyr_s=T1_PYR, t1_lac_s=T1_LAC,
            n_timepoints=N_FRAMES, tr_s=TR_S, m0_pyr=1.0,
        )
        pyr[idx], lac[idx] = sim["pyruvate_signal"], sim["lactate_signal"]
    sigma = 1.0 / 20.0
    pyr = add_noise(pyr, sigma, seed=1, rician=True)
    lac = add_noise(lac, sigma, seed=2, rician=True)

    sc = {"RepetitionTime": TR_S}
    write_nifti(data_dir, "sub01_pyr_13C.nii.gz", pyr, spacing=SPACING, sidecar=sc)
    write_nifti(data_dir, "sub01_lac_13C.nii.gz", lac, spacing=SPACING, sidecar=sc)
    write_nifti(data_dir, "sub01_tumour_mask.nii.gz", tumour, spacing=SPACING)
    write_nifti(data_dir, "sub01_normal_mask.nii.gz", normal, spacing=SPACING)
