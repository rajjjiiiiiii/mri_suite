"""
Example 36 — Distortion correction, defacing and template registration
=====================================================================
Correct EPI susceptibility distortion with a measured field map and without
one, deface a head image before sharing it, and normalise a subject to a
template so parameter maps can be warped with the saved transform.  Runnable
as is: everything is synthetic with known answers, in a temporary folder.

Sections
--------
  1.  EPI distortion with a field map (Jezzard & Balaban)
  2.  Fieldmap-less correction: SyN restricted to the PE axis (SyN-SDC)
  3.  Defacing (Quickshear-style plane cut)
  4.  Template registration and reusing its transform on a parameter map

Notes
-----
  - Prefer topup (a reverse phase-encode b=0) or a measured field map;
    SyN-SDC is for data that has neither.  Check its estimated field map.
  - Deface before data leave the study; keep the original for analysis.
  - Warp parameter maps with the saved composite transform rather than
    registering each map again.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

from mri_suite.preprocessing.defacing import deface_image
from mri_suite.preprocessing.distortion import (
    correct_distortion_fieldmap,
    correct_distortion_syn,
)
from mri_suite.registration.registration import apply_transform, register_to_template

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

OUT = Path(tempfile.mkdtemp(prefix="mri_suite_ex36_"))
TRT = 0.05                                  # TotalReadoutTime, s
rng = np.random.default_rng(0)


def save(arr, name, affine):
    path = OUT / name
    nib.save(nib.Nifti1Image(np.asarray(arr, dtype=np.float32), affine), str(path))
    return str(path)


def distort(truth, shift_vox, fine=8):
    """EPI forward model along axis 1: signal at y appears at y + shift(y)."""
    nx, ny, nz = truth.shape
    x, y, z = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    out = np.zeros(truth.shape)
    for k in range(fine):
        yy = y + (k + 0.5) / fine - 0.5
        val = map_coordinates(truth, [x, yy, z], order=1)
        yd = yy + map_coordinates(shift_vox, [x, yy, z], order=1)
        y0 = np.floor(yd).astype(int)
        fr = yd - y0
        for yi, wt in ((y0, 1 - fr), (y0 + 1, fr)):
            ok = (yi >= 0) & (yi < ny)
            np.add.at(out, (x[ok], yi[ok], z[ok]), (val * wt / fine)[ok])
    return out


# A small synthetic head: scalp, white and grey matter, ventricles.
shape = (56, 64, 24)
x, y, z = np.meshgrid(*[np.arange(n, dtype=float) for n in shape], indexing="ij")
head = ((x - 28) / 22) ** 2 + ((y - 32) / 27) ** 2 + ((z - 12) / 14) ** 2 < 1
brain = ((x - 28) / 18) ** 2 + ((y - 32) / 23) ** 2 + ((z - 12) / 11) ** 2 < 1
vent = (((x - 24) / 3) ** 2 + ((y - 32) / 8) ** 2 + ((z - 12) / 4) ** 2 < 1) \
    | (((x - 32) / 3) ** 2 + ((y - 32) / 8) ** 2 + ((z - 12) / 4) ** 2 < 1)
gm = brain & ~(((x - 28) / 15) ** 2 + ((y - 32) / 20) ** 2 + ((z - 12) / 8.5) ** 2 < 1)


def tissue(scalp, wm, g, csf):
    a = np.zeros(shape)
    a[head], a[brain], a[gm], a[vent] = scalp, wm, g, csf
    return a


t1 = tissue(60, 100, 70, 20)               # T1w contrast
b0 = tissue(30, 60, 80, 150)               # EPI b=0 (T2-like) contrast
aff = np.diag([2.0, 2.0, 2.0, 1.0])

# A frontal off-resonance blob (sinus-like), up to 60 Hz → 3 voxels of shift.
field_hz = 60 * np.exp(-((x - 28) ** 2 + (y - 10) ** 2) / 100.0)
epi = distort(b0, field_hz * TRT) + rng.normal(0, 2, shape)
epi_path = save(np.stack([epi, 0.6 * epi], -1), "sub-01_dwi.nii.gz", aff)
t1_path = save(t1, "sub-01_T1w.nii.gz", aff)


def err(a):
    return np.abs(a - b0)[brain].mean()


# =============================================================================
# 1. Field-map correction
# =============================================================================
print("1. Distortion correction with a measured field map")
fm_path = save(field_hz * 2 * np.pi, "sub-01_fieldmap_rad_s.nii.gz", aff)
fm = correct_distortion_fieldmap(epi_path, fm_path, phase_encoding_dir="j",
                                 total_readout_time=TRT, outdir=str(OUT))
print(f"   largest shift {fm['max_shift_vox']:.1f} voxels")
print(f"   mean error in brain: distorted {err(epi):.1f} → corrected "
      f"{err(fm['corrected'][..., 0]):.1f}")

# =============================================================================
# 2. Fieldmap-less correction (SyN-SDC)
# =============================================================================
print("\n2. Fieldmap-less correction: EPI registered to the T1w along PE only")
syn = correct_distortion_syn(epi_path, t1_path, phase_encoding_dir="j",
                             total_readout_time=TRT, outdir=str(OUT))
print(f"   mean error in brain: distorted {err(epi):.1f} → corrected "
      f"{err(syn['corrected'][..., 0]):.1f}")
est, true = syn["fieldmap_hz"][brain], field_hz[brain]
print(f"   estimated field: peak {est.max():.0f} Hz (true {true.max():.0f} Hz), "
      f"correlation with truth {np.corrcoef(est, true)[0, 1]:.2f}")
print("   (less accurate than a field map; it underestimates in uniform tissue)")

# =============================================================================
# 3. Defacing
# =============================================================================
print("\n3. Defacing a T1w before sharing")
hshape = (100, 120, 110)
haff = np.diag([2.0, 2.0, 2.0, 1.0])
haff[:3, 3] = -haff[:3, :3] @ (np.array(hshape) / 2)
ijk = np.stack(np.meshgrid(*[np.arange(n) for n in hshape], indexing="ij"), -1)
w = ijk @ haff[:3, :3].T + haff[:3, 3]                 # world mm, RAS
X, Y, Z = w[..., 0], w[..., 1], w[..., 2]
hhead = (X / 75) ** 2 + (Y / 95) ** 2 + (Z / 90) ** 2 < 1
hbrain = (X / 62) ** 2 + ((Y + 5) / 78) ** 2 + ((Z - 15) / 62) ** 2 < 1
nose = (X / 12) ** 2 + ((Y - 95) / 18) ** 2 + ((Z + 25) / 20) ** 2 < 1
chin = (X / 30) ** 2 + ((Y - 70) / 20) ** 2 + ((Z + 80) / 18) ** 2 < 1
himg = np.zeros(hshape)
himg[hhead | nose | chin] = 50
himg[hbrain] = 100
head_path = save(himg, "sub-01_acq-head_T1w.nii.gz", haff)
mask_path = save(hbrain, "sub-01_brainmask.nii.gz", haff)
dfc = deface_image(head_path, mask_path, buffer_mm=10, outdir=str(OUT))
out = dfc["defaced"]
print(f"   removed {dfc['removed_fraction']:.1%} of the head; "
      f"nose and chin removed: {(out[nose | chin] == 0).mean():.0%}; "
      f"brain voxels kept: {(out[hbrain] == himg[hbrain]).mean():.0%}")
print(f"   → {Path(dfc['defaced_path']).name}")

# =============================================================================
# 4. Template registration, then reuse the transform
# =============================================================================
print("\n4. Normalise to a template and warp a parameter map with the saved transform")
tpl_path = save(np.roll(t1, (3, -2, 1), axis=(0, 1, 2)), "template_T1w.nii.gz", aff)
reg = register_to_template(t1_path, tpl_path, str(OUT / "reg"), subject_id="01",
                           space_label="Example")
t1map = np.where(brain, 800.0, 0.0) + np.where(gm, 500.0, 0.0)     # a "T1 map", ms
t1map_path = save(t1map, "T1map.nii.gz", aff)
warped_map = apply_transform(t1map_path, reg["composite_transform"], tpl_path,
                             str(OUT / "reg"), subject_id="01")
warped_t1 = nib.load(reg["warped_image"]).get_fdata()
again_t1 = nib.load(apply_transform(t1_path, reg["composite_transform"], tpl_path,
                                    str(OUT / "reg"), subject_id="01")).get_fdata()
print(f"   reapplying the saved transform reproduces the registration: "
      f"max difference {np.abs(again_t1 - warped_t1).max():.3f}")
print(f"   T1 map in template space → {Path(warped_map).name}")

print(f"\nOutputs in {OUT}")
