"""Synthetic inputs for example 24 (MR thermometry): a heated focus in muscle with phase drift."""

from __future__ import annotations

import numpy as np

from .common import SHAPE, ellipsoid, rng, write_nifti

N_FRAMES = 30
DT_S = 3.0
TE_S = 0.010
B0_T = 3.0
ALPHA_PPM_PER_C = -0.01
GAMMA_HZ_T = 42.577e6
PEAK_DT_C = 16.0  # temperature rise at the focus centre at the end of heating


def make(data_dir) -> None:
    r = rng(24)
    body = ellipsoid(SHAPE, (0.95, 0.95, 0.95))
    heat = ellipsoid(SHAPE, (0.3, 0.3, 0.5))
    background = body & ~ellipsoid(SHAPE, (0.6, 0.6, 0.8))  # unheated rim of muscle

    # Spatial profile of the heating (Gaussian around the centre), time course: ramp, then hold
    grids = np.meshgrid(*[np.linspace(-1, 1, n) for n in SHAPE], indexing="ij")
    profile = np.exp(-sum((g / 0.35) ** 2 for g in grids))
    time = np.arange(N_FRAMES) * DT_S
    ramp = np.clip(time / (0.6 * time[-1]), 0.0, 1.0)
    d_temp = PEAK_DT_C * profile[..., None] * ramp * body[..., None]  # (x, y, z, T)

    # PRF phase: dphi = 2 pi alpha[ppm] 1e-6 gamma B0 TE dT, plus slow global drift and noise
    rad_per_c = 2 * np.pi * ALPHA_PPM_PER_C * 1e-6 * GAMMA_HZ_T * B0_T * TE_S
    drift = 0.004 * np.arange(N_FRAMES)  # rad, uniform over the volume
    phase_ref = 0.5 * np.pi * np.sin(2 * np.pi * grids[0]) * body  # static phase of the baseline image
    phase = phase_ref[..., None] + rad_per_c * d_temp + drift + 0.01 * r.standard_normal(d_temp.shape)
    write_nifti(data_dir, "sub01_phase_baseline.nii.gz", phase_ref, spacing=(2.0, 2.0, 4.0))
    write_nifti(data_dir, "sub01_phase_series.nii.gz", phase * body[..., None], spacing=(2.0, 2.0, 4.0))

    # T1 series (ms): T1 grows by 1.4 ms per degree C; muscle T1 about 1200 ms at 3 T
    t1_ref = np.where(body, 1200.0, 0.0) * (1 + 0.02 * r.standard_normal(SHAPE))
    t1_series = t1_ref[..., None] + 1.4 * d_temp + 2.0 * r.standard_normal(d_temp.shape)
    write_nifti(data_dir, "sub01_T1_baseline.nii.gz", t1_ref, spacing=(2.0, 2.0, 4.0))
    write_nifti(data_dir, "sub01_T1_series.nii.gz", t1_series * body[..., None], spacing=(2.0, 2.0, 4.0))

    write_nifti(data_dir, "sub01_heated_region.nii.gz", heat.astype(np.float32), spacing=(2.0, 2.0, 4.0))
    write_nifti(data_dir, "sub01_muscle_background.nii.gz", background.astype(np.float32), spacing=(2.0, 2.0, 4.0))
