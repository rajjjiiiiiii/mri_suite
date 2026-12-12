"""Synthetic inputs for example 09 (ARIA monitoring: FLAIR oedema, SWI microbleeds).

Two subjects.  sub01 has sessions BL (clean), W8 (a FLAIR-bright oedema patch and three
microbleeds on SWI) and W16 (smaller patch, same microbleeds).  sub02 has BL and W8.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .common import add_noise, ellipsoid, write_nifti

SHAPE = (
    48,
    48,
    24,
)  # large enough for the NAWM estimate and the example slice montage (z_mid +/- 5)
TIMEOUT = 300

# (centre as fraction of the half-extent, radius in voxels)
EDEMA = {"W8": ((0.35, 0.2, 0.0), 6.0), "W16": ((0.35, 0.2, 0.0), 3.5)}
BLEEDS = [(-0.4, 0.1, 0.0), (0.0, -0.45, 0.15), (0.2, 0.4, -0.2)]


def _ball(centre_frac, radius_vox):
    grids = np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij")
    centre = [(c + 1) * (n - 1) / 2 for c, n in zip(centre_frac, SHAPE)]
    return sum((g - c) ** 2 for g, c in zip(grids, centre)) <= radius_vox**2


def _session(seed, edema=None, bleeds=()):
    brain = ellipsoid(SHAPE, (0.85, 0.85, 0.85))
    wm = ellipsoid(
        SHAPE, (0.78, 0.78, 0.78)
    )  # most of the brain is WM, as the NAWM heuristic assumes
    gm = brain & ~wm
    # A smooth coil-like intensity gradient keeps the mid-percentile "white matter" band that
    # the NAWM estimate selects spatially coherent, as it is on a real T1w.
    bias = 1.0 + 0.25 * np.linspace(-1, 1, SHAPE[0])[:, None, None]
    t1w = np.where(wm, 800.0, np.where(gm, 550.0, 0.0)) * bias
    flair = np.where(wm, 600.0, np.where(gm, 700.0, 0.0))
    swi = np.where(wm, 900.0, np.where(gm, 850.0, 0.0))
    if edema is not None:
        flair = np.where(_ball(*edema) & brain, flair + 700.0, flair)
    for centre in bleeds:
        swi = np.where(_ball(centre, 2.2) & brain, 150.0, swi)
    smooth = lambda a: ndi.gaussian_filter(a, 0.6)  # noqa: E731
    return (
        add_noise(smooth(t1w), 12.0, seed=seed),
        add_noise(smooth(flair), 25.0, seed=seed + 1),
        add_noise(smooth(swi), 25.0, seed=seed + 2),
        brain,
    )


def _write(data_dir, sub, ses, seed, edema=None, bleeds=()):
    t1w, flair, swi, brain = _session(seed, edema, bleeds)
    write_nifti(data_dir, f"{sub}_ses-{ses}_T1w.nii.gz", t1w)
    write_nifti(data_dir, f"{sub}_ses-{ses}_FLAIR.nii.gz", flair)
    write_nifti(data_dir, f"{sub}_ses-{ses}_SWI.nii.gz", swi)
    return brain


def make(data_dir) -> None:
    brain = _write(data_dir, "sub01", "BL", 10)
    write_nifti(data_dir, "sub01_ses-BL_brain_mask.nii.gz", brain)
    # A mask "from FreeSurfer": the same brain, shrunk by one voxel
    write_nifti(data_dir, "sub01_FreeSurfer_brain_mask.nii.gz", ndi.binary_erosion(brain))
    _write(data_dir, "sub01", "W8", 20, EDEMA["W8"], BLEEDS)
    _write(data_dir, "sub01", "W16", 30, EDEMA["W16"], BLEEDS)
    _write(data_dir, "sub02", "BL", 40)
    _write(data_dir, "sub02", "W8", 50, ((-0.3, -0.2, 0.1), 3.0), BLEEDS[:1])
