"""Synthetic inputs for example 13 (atlas registration and ROI extraction).

The "template" is a toy head; each subject is the same head shifted by a voxel or two with
its own noise, so registration has something small to recover.  The two atlases split the
brain into left/right pairs of blocks, labelled the way ``HAMMERS_N30_LABELS`` and
``JHU_WM_LABELS`` number their ``_L`` / ``_R`` regions (odd = left, even = right).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .common import add_noise, rng, tissue_maps, write_nifti

TIMEOUT = 300
# SyN needs a few more slices than the default 24 x 24 x 8 volume: on it, ANTs
# registration sometimes fails with "error code 1" (seen on Linux CI).
SHAPE = (32, 32, 16)

SUBJECTS = {"sub01": (1, 0, 0), "sub02": (0, 1, 0), "sub03": (-1, 0, 1)}  # voxel shifts


def _t1w(m: dict) -> np.ndarray:
    """Toy T1-weighted contrast: white matter bright, grey matter mid, CSF dark."""
    img = 1.0 * m["wm"] + 0.6 * m["gm"] + 0.15 * m["csf"]
    return ndimage.gaussian_filter(img, 0.7) * 1000.0


def _blocks(mask: np.ndarray, n_rows: int, n_labels: int) -> np.ndarray:
    """Label ``mask`` by (hemisphere, y bin, z bin): left = odd label, right = even."""
    nx, ny, nz = mask.shape
    x, y, z = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    right = (x >= nx // 2).astype(int)
    block = (y * n_rows // ny) * 2 + (z * 2 // nz)
    labels = (2 * (block % (n_labels // 2)) + 1 + right) * mask
    return labels.astype(np.int16)


def make(data_dir) -> None:
    template = tissue_maps(SHAPE, seed=0)
    write_nifti(data_dir, "MNI152_T1_1mm.nii.gz", _t1w(template))
    write_nifti(data_dir, "Hammers_n30_MNI152.nii.gz", _blocks(template["brain"], 4, 16))
    write_nifti(data_dir, "JHU_WM_MNI152.nii.gz", _blocks(template["wm"], 2, 8))

    for i, (sub, shift) in enumerate(SUBJECTS.items()):
        m = {k: ndimage.shift(v.astype(float), shift, order=1) for k, v in template.items()}
        brain = m["brain"] > 0.5
        r = rng(10 + i)
        tag = f"{sub}_ses-BL"
        write_nifti(data_dir, f"{tag}_T1w.nii.gz", add_noise(_t1w(m), 15.0, seed=20 + i) * brain)
        write_nifti(data_dir, f"{tag}_brain_mask.nii.gz", brain.astype(np.float32))
        wm = m["wm"]
        maps = {
            "T1map": m["t1"],
            "T2map": m["t2"],
            "FAmap": 0.15 + 0.5 * wm,
            "MDmap": 0.9e-3 - 0.2e-3 * wm,
            "Ktmap": 0.12 + 0.05 * m["gm"],
            "CBFmap": 30.0 + 30.0 * m["gm"],
        }
        for name, arr in maps.items():
            arr = arr * (1.0 + 0.02 * r.standard_normal(arr.shape))
            write_nifti(data_dir, f"{tag}_{name}.nii.gz", arr * brain)
