"""Synthetic inputs for example 04 (DCE-MRI): SPGR dynamic series, VFA T1 series, B1 map, masks."""

from __future__ import annotations

import numpy as np

from mri_suite.dce.aif import population_aif
from mri_suite.dce.models import tofts

from .common import SHAPE, add_noise, ellipsoid, tissue_maps, write_nifti

TIMEOUT = 300

TR_MS = 5.0  # SPGR repetition time
FA_DCE = 15.0  # dynamic flip angle (deg)
FA_VFA = [2, 5, 10, 15, 20]  # T1-mapping flip angles (deg)
N_FRAMES, FRAME_S, T_ARRIVAL = 60, 5.0, 4  # 5 min of 5 s frames; bolus after frame 4
R1_RELAXIVITY, HCT = 4.5, 0.45  # Gd-DTPA at 3 T (mM^-1 s^-1), hematocrit


def _spgr(m0, r1_per_s, fa_deg):
    """SPGR signal for R1 in 1/s."""
    e = np.exp(-(TR_MS / 1000.0) * r1_per_s)
    a = np.deg2rad(fa_deg)
    return m0 * np.sin(a) * (1 - e) / (1 - np.cos(a) * e)


def make(data_dir) -> None:
    m = tissue_maps(SHAPE)
    brain, m0 = m["brain"], m["m0"]
    t1_s = m["t1"] / 1000.0
    tumor = ellipsoid(SHAPE, (0.3, 0.3, 0.5))
    aorta = np.zeros(SHAPE, dtype=bool)
    aorta[2:4, 2:4, 2:6] = True  # a small "vessel" in the corner of the volume
    brain = brain | aorta
    t1_s = np.where(tumor, 1.4, t1_s)
    t1_s = np.where(aorta, 1.65, t1_s)
    t1_s = np.where(brain, t1_s, 1.0)
    m0 = np.where(brain, np.maximum(m0, 800.0), 0.0)
    r10 = 1.0 / t1_s

    # Concentration curves
    t_s = np.arange(N_FRAMES) * FRAME_S
    t0 = t_s[T_ARRIVAL]
    cb = np.where(t_s > t0, population_aif(np.clip(t_s - t0, 0, None) / 60.0), 0.0)
    cp = cb / (1 - HCT)
    t_min = t_s / 60.0
    c_tumor = tofts(t_min, cp, Kt=0.25, ve=0.30)
    c_normal = tofts(t_min, cp, Kt=0.03, ve=0.15)
    conc = np.where(tumor[..., None], c_tumor, c_normal) * brain[..., None]
    conc = np.where(aorta[..., None], cb, conc)

    dce = _spgr(m0[..., None], r10[..., None] + R1_RELAXIVITY * conc, FA_DCE)
    dce = add_noise(dce, 0.01 * dce[..., 0].max(), seed=4) * brain[..., None]
    write_nifti(
        data_dir,
        "sub01_DCE.nii.gz",
        dce,
        sidecar={"RepetitionTime": TR_MS, "FlipAngle": FA_DCE},
    )

    # Variable flip angle series for T10, with a mild B1 inhomogeneity (actual / nominal flip angle)
    grids = np.meshgrid(*[np.linspace(-1, 1, n) for n in SHAPE], indexing="ij")
    b1 = 1.0 - 0.08 * (grids[0] ** 2 + grids[1] ** 2)
    vfa = np.stack([_spgr(m0, 1.0 / t1_s, b1 * fa) for fa in FA_VFA], axis=-1)
    vfa = add_noise(vfa, 0.005 * vfa.max(), seed=5) * brain[..., None]
    write_nifti(data_dir, "sub01_VFA.nii.gz", vfa, sidecar={"RepetitionTime": TR_MS, "FlipAngle": FA_VFA})
    write_nifti(data_dir, "sub01_B1ratio.nii.gz", np.where(brain, b1, 1.0))

    write_nifti(data_dir, "sub01_tumor.nii.gz", tumor.astype(np.uint8))
    write_nifti(data_dir, "sub01_aorta.nii.gz", aorta.astype(np.uint8))
