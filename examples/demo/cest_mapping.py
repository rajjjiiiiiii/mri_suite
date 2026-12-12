"""Synthetic inputs for example 18 (CEST mapping).

Z-spectra follow the three-pool Lorentzian model the example fits:

    Z(w) = 1 - sum_k A_k (G_k/2)^2 / ((w - w_k - df)^2 + (G_k/2)^2)

with water at 0 ppm, amide at +3.5 ppm and NOE at -3.5 ppm.  ``df`` is a smooth B0 offset
map (about +-0.25 ppm), the amide amplitude is doubled in a tumour ellipsoid, and a little
noise is added.  The saturated images are ``S = Z * S0``.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .common import SHAPE, rng, tissue_maps, write_nifti

# Must match OFFSETS_PPM in the example.
OFFSETS_PPM = np.array([-6.0, -5.0, -4.0, -3.5, -3.0, -2.0, -1.0, 0.0,
                        1.0, 2.0, 3.0, 3.5, 4.0, 5.0, 6.0])


def _lorentz(w, centre, amp, width):
    half2 = (width / 2.0) ** 2
    return amp * half2 / ((w - centre) ** 2 + half2)


def make(data_dir) -> None:
    m = tissue_maps(SHAPE, seed=7)
    brain = m["brain"]
    grids = np.meshgrid(*[np.linspace(-1, 1, n) for n in SHAPE], indexing="ij")

    def blob(centre, radius):
        return sum(((g - c) / radius) ** 2 for g, c in zip(grids, centre)) <= 1.0

    tumour = blob((0.35, 0.0, 0.0), 0.3) & brain
    normal = blob((-0.35, 0.0, 0.0), 0.3) & brain

    r = rng(18)
    b0 = ndimage.gaussian_filter(r.standard_normal(SHAPE), 3.0)
    b0 = 0.25 * b0 / np.abs(b0).max()                      # ppm
    amide = np.where(tumour, 0.06, 0.03)
    s0 = m["m0"] * brain + 1.0 * ~brain

    w = OFFSETS_PPM[None, None, None, :] - b0[..., None]   # offset relative to the shifted water line
    z = (1.0
         - _lorentz(w, 0.0, 0.90, 2.0)
         - _lorentz(w, 3.5, amide[..., None], 1.5)
         - _lorentz(w, -3.5, 0.04, 2.0))
    z = z + 0.003 * r.standard_normal(z.shape)
    series = z * s0[..., None] * brain[..., None]

    write_nifti(data_dir, "sub01_CEST_series.nii.gz", series)
    write_nifti(data_dir, "sub01_CEST_S0.nii.gz", s0 * brain)
    write_nifti(data_dir, "sub01_CEST_brain_mask.nii.gz", brain.astype(np.float32))
    write_nifti(data_dir, "sub01_tumour_mask.nii.gz", tumour.astype(np.float32))
    write_nifti(data_dir, "sub01_normal_tissue_mask.nii.gz", normal.astype(np.float32))
