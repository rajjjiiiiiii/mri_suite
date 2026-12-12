"""Synthetic inputs for example 11 (ANTsPyNet deep-learning segmentation).

The whole example calls pre-trained ANTsPyNet models, so it is skipped when ``antspynet`` is not
installed.  The inputs are a toy head (T1w, T2w, FLAIR, post-contrast T1, SWI, DWI b0, TOF-MRA,
Ktrans map); real models need real anatomy, so on this data they run but segment little of
interest.  Model weights are downloaded by ANTsPyNet on first use (network access needed).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .common import add_noise, ellipsoid, write_nifti

REQUIRES = ["antspynet"]
TIMEOUT = 300
SHAPE = (48, 48, 32)


def make(data_dir) -> None:
    brain = ellipsoid(SHAPE, (0.8, 0.8, 0.8))
    wm = ellipsoid(SHAPE, (0.55, 0.55, 0.55))
    csf = ellipsoid(SHAPE, (0.12, 0.2, 0.15))  # a "ventricle"
    head = ellipsoid(SHAPE, (0.95, 0.95, 0.95))
    smooth = lambda a: ndi.gaussian_filter(a.astype(float), 0.8)  # noqa: E731

    def contrast(wm_v, gm_v, csf_v, scalp_v=0.3):
        img = np.where(head, scalp_v, 0.0)
        img = np.where(brain, gm_v, img)
        img = np.where(wm, wm_v, img)
        img = np.where(csf, csf_v, img)
        return smooth(img) * 1000.0

    # (WM, GM, CSF) relative intensities
    images = {
        "T1w": contrast(0.9, 0.6, 0.15),
        "T2w": contrast(0.4, 0.55, 1.0),
        "FLAIR": contrast(0.45, 0.6, 0.1),
        "SWI": contrast(0.8, 0.75, 0.6),
        "DWI": contrast(0.5, 0.55, 0.3),
    }
    # Post-contrast T1: a small enhancing lesion
    lesion = np.roll(ellipsoid(SHAPE, (0.12, 0.12, 0.12)), 8, axis=0) & brain
    t1ce = images["T1w"] + 600.0 * smooth(lesion)
    images["T1ce"] = t1ce
    for k, (name, img) in enumerate(images.items()):
        write_nifti(data_dir, f"sub01_{name}.nii.gz", add_noise(img, 10.0, seed=k) * head)

    # TOF-MRA: bright tubular vessels on a dark background
    grids = np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij")
    vessel = ((grids[0] - SHAPE[0] / 2) ** 2 + (grids[1] - SHAPE[1] / 2) ** 2 < 4) | (
        (grids[1] - SHAPE[1] / 2) ** 2 + (grids[2] - SHAPE[2] / 2) ** 2 < 3
    )
    tof = np.where(brain, 200.0, 0.0) + 800.0 * (vessel & brain)
    write_nifti(data_dir, "sub01_TOF_MRA.nii.gz", add_noise(smooth(tof), 10.0, seed=9) * head)

    # Ktrans map (min^-1), higher in the lesion
    ktrans = np.where(brain, 0.02, 0.0) + 0.2 * lesion
    write_nifti(data_dir, "sub01_Ktmap.nii.gz", ktrans)
