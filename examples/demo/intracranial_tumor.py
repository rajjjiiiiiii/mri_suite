"""Synthetic inputs for example 14 (intracranial tumour analysis).

A toy head with one lesion made of three nested ellipsoids: an enhancing rim (ET), a necrotic
core and a FLAIR-bright oedema halo.  T1ce is bright in the rim, FLAIR in rim plus oedema, and
the parameter maps (Ktrans, CBV, ADC, CBF) are elevated or reduced the way a high-grade lesion
would be, so the threshold segmentation, rCBV and pseudoprogression steps get plausible input.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .common import SHAPE, add_noise, rng, tissue_maps, write_nifti

TIMEOUT = 300


def _lesion(shape):
    """Oedema halo, enhancing rim and necrotic core, centred in the right hemisphere."""
    grids = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    centre = (0.35, 0.0, 0.0)

    def blob(radius):
        return sum(((g - c) / radius) ** 2 for g, c in zip(grids, centre)) <= 1.0

    oedema = blob(0.50)
    outer = blob(0.32)
    core = blob(0.18)
    return oedema, outer & ~core, core


def make(data_dir) -> None:
    m = tissue_maps(SHAPE, seed=3)
    brain = m["brain"]
    oedema, rim, core = _lesion(SHAPE)
    oedema &= brain
    rim &= brain
    core &= brain
    halo = oedema & ~rim & ~core

    # Contralateral normal-appearing white matter: left side, inside the white-matter core.
    x = np.arange(SHAPE[0])[:, None, None] * np.ones(SHAPE)
    nawm = m["wm"] & (x < SHAPE[0] // 2 - 1) & ~oedema

    def noisy(a, sigma, seed):
        return add_noise(a, sigma, seed=seed) * brain

    t1 = 1000.0 * (0.9 * m["wm"] + 0.6 * m["gm"] + 0.15 * m["csf"])
    t1ce = t1 + 700.0 * rim + 100.0 * halo - 300.0 * core
    flair = 400.0 * m["wm"] + 500.0 * m["gm"] + 100.0 * m["csf"] + 600.0 * (halo | rim) + 300.0 * core
    sm = lambda a: ndimage.gaussian_filter(a, 0.6)

    write_nifti(data_dir, "sub01_ses-BL_T1w.nii.gz", noisy(sm(t1), 10.0, 1))
    write_nifti(data_dir, "sub01_ses-BL_T1ce.nii.gz", noisy(sm(t1ce), 10.0, 2))
    write_nifti(data_dir, "sub01_ses-BL_FLAIR.nii.gz", noisy(sm(flair), 10.0, 3))
    write_nifti(data_dir, "sub01_ses-BL_brain_mask.nii.gz", brain.astype(np.float32))
    write_nifti(data_dir, "sub01_ses-BL_nawm_mask.nii.gz", nawm.astype(np.float32))

    # BraTS-style labels (1 necrosis, 2 oedema, 4 enhancing); only read when antspynet is present.
    seg = 2 * halo + 4 * rim + 1 * core
    write_nifti(data_dir, "sub01_ses-BL_brats_seg.nii.gz", seg.astype(np.float32))

    r = rng(5)
    jitter = lambda a: a * (1.0 + 0.05 * r.standard_normal(SHAPE))
    kt = 0.02 + 0.03 * m["gm"] + 0.25 * rim + 0.05 * halo
    cbv = 2.5 * m["wm"] + 5.0 * m["gm"] + 9.0 * rim + 3.0 * halo + 0.5 * core
    adc = 0.8e-3 * m["wm"] + 0.9e-3 * m["gm"] + 3.0e-3 * m["csf"] + 0.5e-3 * rim + 1.6e-3 * halo + 2.0e-3 * core
    cbf = 25.0 * m["wm"] + 55.0 * m["gm"] + 90.0 * rim + 30.0 * halo
    for name, arr in (("Kt", kt), ("CBV", cbv), ("ADC", adc), ("CBF", cbf)):
        write_nifti(data_dir, f"sub01_ses-BL_{name}.nii.gz", jitter(arr) * brain)
