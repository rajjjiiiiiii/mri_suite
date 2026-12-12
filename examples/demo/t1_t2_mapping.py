"""Synthetic inputs for example 01 (T1 and T2 relaxometry)."""

from __future__ import annotations

import numpy as np

from .common import SHAPE, add_noise, tissue_maps, write_nifti

TIMEOUT = 300


def make(data_dir) -> None:
    m = tissue_maps(SHAPE)
    t1, t2, m0 = m["t1"], m["t2"], m["m0"]
    brain = m["brain"]
    ok_t1 = np.where(brain, t1, 1.0)
    ok_t2 = np.where(brain, t2, 1.0)

    def series(signal_of_x, xs):
        stack = np.stack([signal_of_x(x) for x in xs], axis=-1) * brain[..., None]
        return add_noise(stack, 3.0, seed=7) * brain[..., None]

    # Inversion recovery (magnitude), saturation recovery
    ti = [100, 300, 600, 1000, 1500, 2000, 3000]
    write_nifti(data_dir, "sub01_IR.nii.gz", series(lambda x: np.abs(m0 * (1 - 2 * np.exp(-x / ok_t1))), ti), sidecar={"InversionTime": ti})
    ts = [200, 500, 1000, 2000, 4000]
    write_nifti(data_dir, "sub01_SR.nii.gz", series(lambda x: m0 * (1 - np.exp(-x / ok_t1)), ts))

    # Variable flip angle SPGR
    fa, tr = [2, 5, 10, 15, 20], 4.2
    e1 = np.exp(-tr / ok_t1)

    def spgr(a):
        r = np.deg2rad(a)
        return m0 * np.sin(r) * (1 - e1) / (1 - e1 * np.cos(r))

    write_nifti(data_dir, "sub01_VFA.nii.gz", series(spgr, fa), sidecar={"FlipAngle": fa, "RepetitionTime": tr})

    # Look-Locker / MOLLI: A - B exp(-TI/T1*), B/A = 2 so T1* = T1
    ti_molli = [100, 200, 400, 800, 1200, 1800, 2500]
    write_nifti(data_dir, "sub01_MOLLI.nii.gz", series(lambda x: np.abs(m0 * (1 - 2 * np.exp(-x / ok_t1))), ti_molli))

    # T2 families
    write_nifti(data_dir, "sub01_T2SE.nii.gz", series(lambda x: m0 * np.exp(-x / ok_t2), [10, 30, 60, 90, 120]))
    write_nifti(data_dir, "sub01_T2GRE.nii.gz", series(lambda x: m0 * np.exp(-x / (0.6 * ok_t2)), [3, 9, 18, 30, 45]))
    write_nifti(data_dir, "sub01_T2prep.nii.gz", series(lambda x: m0 * np.exp(-x / ok_t2), [0, 24, 48, 96]))

    # Dense multi-echo SE: 15 % myelin water (T2 = 20 ms) plus the tissue T2
    te_me = list(range(10, 330, 10))
    write_nifti(
        data_dir,
        "sub01_T2ME.nii.gz",
        series(lambda x: m0 * (0.15 * np.exp(-x / 20.0) + 0.85 * np.exp(-x / ok_t2)), te_me),
    )

    # Spin-lock series: T1rho is longer than T2
    tsl = [5, 15, 30, 60, 100, 150]
    write_nifti(data_dir, "sub01_SL.nii.gz", series(lambda x: m0 * np.exp(-x / (1.5 * ok_t2)), tsl))
