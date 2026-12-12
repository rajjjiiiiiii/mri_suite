"""Synthetic inputs for example 20 (cardiac MOLLI T1, T2*, ECV and AHA segments)."""

from __future__ import annotations

import numpy as np

from .common import SHAPE, add_noise, rng, write_nifti

TI_MS = np.array([100, 180, 260, 340, 1500, 1580, 1660], dtype=float)
TE_MS = np.array([1.5, 3.0, 4.5, 6.0, 7.5, 9.0])
SPACING = (1.5, 1.5, 8.0)


def _heart(shape):
    """Myocardial ring, LV blood pool and an AHA 16-segment label map (basal 6, mid 6, apical 4)."""
    nx, ny, nz = shape
    x, y = np.meshgrid(np.arange(nx) - (nx - 1) / 2, np.arange(ny) - (ny - 1) / 2, indexing="ij")
    radius = np.hypot(x, y)
    angle = (np.arctan2(y, x) + np.pi) / (2 * np.pi)  # 0..1 around the ring
    ring = (radius >= 5.0) & (radius < 8.5)
    blood2d = radius < 5.0
    myo = np.repeat(ring[..., None], nz, axis=2)
    blood = np.repeat(blood2d[..., None], nz, axis=2)
    labels = np.zeros(shape, dtype=np.float32)
    z_levels = np.array_split(np.arange(nz), 3)  # basal, mid, apical thirds
    first, n_seg = 1, (6, 6, 4)
    for zs, n in zip(z_levels, n_seg):
        seg = first + np.minimum((angle * n).astype(int), n - 1)
        for z in zs:
            labels[:, :, z] = np.where(ring, seg, 0)
        first += n
    return myo, blood, labels


def make(data_dir) -> None:
    myo, blood, labels = _heart(SHAPE)
    r = rng(20)
    both = myo | blood

    def ir_series(t1_myo, t1_blood):
        # Signed MOLLI signal S = A - B exp(-TI/T1*), B/A = 1.8 so T1 = 0.8 T1*
        t1 = np.where(myo, t1_myo, np.where(blood, t1_blood, 1.0)) * (1 + 0.03 * r.standard_normal(SHAPE))
        t1_star = t1 / 0.8
        a = np.where(both, 1000.0, 0.0)
        stack = a[..., None] * (1 - 1.8 * np.exp(-TI_MS / t1_star[..., None]))
        return add_noise(stack, 5.0, seed=5) * both[..., None]

    write_nifti(data_dir, "sub01_MOLLI.nii.gz", ir_series(1000.0, 1500.0), spacing=SPACING)
    write_nifti(data_dir, "sub01_MOLLI_post_gad.nii.gz", ir_series(450.0, 300.0), spacing=SPACING)

    # Multi-echo GRE: myocardial T2* 30 ms (R2* 33 s^-1), blood longer
    t2s = np.where(myo, 30.0, 60.0) * (1 + 0.05 * r.standard_normal(SHAPE))
    sig = 1000.0 * np.exp(-TE_MS / t2s[..., None]) * both[..., None]
    write_nifti(data_dir, "sub01_mGRE_cardiac.nii.gz", add_noise(sig, 3.0, seed=6, rician=True) * both[..., None], spacing=SPACING)

    write_nifti(data_dir, "sub01_myocardium_mask.nii.gz", myo.astype(np.float32), spacing=SPACING)
    write_nifti(data_dir, "sub01_LV_blood_mask.nii.gz", blood.astype(np.float32), spacing=SPACING)
    write_nifti(data_dir, "sub01_AHA_segments.nii.gz", labels, spacing=SPACING)
