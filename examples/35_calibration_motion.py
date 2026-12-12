"""
Example 35 — Calibration, motion correction and outliers
========================================================
Calibrate a T1 map against the NIST system phantom, match a follow-up scan's
intensities to baseline, motion-correct a 4-D series whose contrast changes
from volume to volume, and find and replace slice dropouts.  Runnable as is:
everything is synthetic with known answers, in a temporary folder.

Sections
--------
  1.  Phantom calibration of a T1 map (NIST/CaliberMRI spheres)
  2.  Cross-session intensity calibration (follow-up → baseline)
  3.  Motion correction of a multi-TI series, motion parameters and FD
  4.  Slice dropouts in a DWI-like series: detect and replace
  5.  Rotating b-vectors with the motion correction

Notes
-----
  - A phantom calibration belongs to one scanner, coil, protocol and software
    version: save it (it is plain JSON) and re-measure after changes.
  - Correct motion before fitting a model across volumes; rotate DWI
    b-vectors with the same transforms.
"""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, rotate, shift

from mri_suite.core.io import save_nifti
from mri_suite.preprocessing.calibration import (
    apply_calibration,
    calibrate_intensity,
    fit_phantom_calibration,
)
from mri_suite.preprocessing.motion import (
    correct_motion,
    detect_outliers,
    replace_outliers,
    rotate_bvecs,
)
from mri_suite.qc.phantom_qc import NIST_T1_REFERENCE_3T_MS

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

OUT = Path(tempfile.mkdtemp(prefix="mri_suite_ex35_"))
rng = np.random.default_rng(35)

SHAPE = (56, 56, 24)
x, y, z = np.meshgrid(*(np.linspace(-1, 1, s) for s in SHAPE), indexing="ij")
head = (x / 0.85) ** 2 + (y / 0.65) ** 2 + (z / 0.75) ** 2 < 1
tex = gaussian_filter(rng.normal(size=SHAPE), 1.5)
tex = (tex - tex[head].mean()) / tex[head].std()

# =============================================================================
# 1.  Phantom calibration
# =============================================================================
# The scanner's T1 protocol reads values as 1.08 · T1^0.97 (a B1 / slice-
# profile bias that grows with T1), with 1 % noise per sphere.  Fit on the
# spheres covering brain T1 at 3 T (roughly 200–2000 ms).

measured = {
    s: 1.08 * t1**0.97 * np.exp(rng.normal(0, 0.01)) for s, t1 in NIST_T1_REFERENCE_3T_MS.items()
}
cal = fit_phantom_calibration(
    measured, quantity="T1", value_range=(200, 2000), label="synthetic scanner, protocol A"
)
(OUT / "t1_calibration.json").write_text(json.dumps(cal, indent=2))
print("1. Phantom calibration (log model)")
print(f"   spheres used: {cal['spheres']}")
print(
    f"   alpha {cal['coefficients']['alpha']:.3f}, gain {np.exp(cal['coefficients']['beta']):.3f}"
)
print(
    f"   mean |error| {cal['mean_abs_error_pct_before']:.1f} % → "
    f"{cal['mean_abs_error_pct_after']:.2f} %"
)

true_t1 = np.where(head, 1100 + 250 * tex, 0.0)  # GM/WM-like range
scan_t1 = np.where(head, 1.08 * np.clip(true_t1, 1, None) ** 0.97, 0.0)
p = save_nifti(scan_t1, OUT / "sub_T1map.nii.gz")
fixed = apply_calibration(str(p), json.loads((OUT / "t1_calibration.json").read_text()), OUT)
err0 = np.abs(scan_t1 - true_t1)[head].mean()
err1 = np.abs(fixed["calibrated"] - true_t1)[head].mean()
print(f"   subject map: mean |error| {err0:.1f} ms → {err1:.1f} ms")

# =============================================================================
# 2.  Cross-session intensity calibration
# =============================================================================
# The follow-up T1w has 25 % more gain, an offset, and the head sits 3 voxels
# lower.  calibrate_intensity matches intensity distributions in the two head
# masks, so no registration is needed.

base = np.where(head, 500 + 120 * tex, 0.0)
follow = np.roll(np.where(head, 1.25 * base + 60 + rng.normal(0, 4, SHAPE), 0.0), 3, axis=2)
ic = calibrate_intensity(follow, base, mask=np.roll(head, 3, axis=2), reference_mask=head)
back = np.roll(ic["calibrated"], -3, axis=2)
print("\n2. Intensity calibration (linear)")
print(f"   fitted mapping: {ic['a']:.3f} · I + {ic['b']:.1f}   (true 0.800 · I − 48.0)")
print(
    f"   follow-up vs baseline in the head: mean |diff| "
    f"{np.abs(np.roll(follow, -3, axis=2) - base)[head].mean():.1f} → "
    f"{np.abs(back - base)[head].mean():.1f}"
)

# =============================================================================
# 3.  Motion correction of a multi-TI series
# =============================================================================
# Inversion recovery at four TIs: the contrast changes from volume to volume,
# so registration uses mutual information.  Known motion: shifts (voxels of
# 2 mm) and a 4° turn about z.

t1 = np.clip(1000 + 300 * tex, 400, None)
tis = [1200, 1800, 2400, 3000]
moves = [(0, 0, 0), (1.0, 0, 0), (0, -1.5, 0.5), 4.0]
vols = []
for ti, mv in zip(tis, moves):
    v = np.where(head, 800 * np.abs(1 - 2 * np.exp(-ti / t1)), 0.0)
    v = rotate(v, mv, axes=(0, 1), reshape=False, order=3) if np.isscalar(mv) else shift(v, mv)
    vols.append(v + rng.normal(0, 4, SHAPE))
series = save_nifti(np.stack(vols, -1), OUT / "multiTI.nii.gz", spacing=(2.0, 2.0, 2.0))
mc = correct_motion(str(series), reference="first", outdir=OUT)
print("\n3. Motion correction (reference: TI 1200)")
print("   vol  trans_x  trans_y  trans_z   rot_z(°)   FD (mm)    truth")
truth = ["still", "x +2 mm", "y −3, z +1 mm", "rot z +4°"]
for i, (prm, fd) in enumerate(zip(mc["motion_params"], mc["fd"])):
    print(
        f"   {i}   {prm[0]:7.2f}  {prm[1]:7.2f}  {prm[2]:7.2f}   {np.degrees(prm[5]):7.2f}"
        f"   {fd:7.2f}    {truth[i]}"
    )
print(f"   parameters written to {Path(mc['params_path']).name}")

# =============================================================================
# 4.  Slice dropouts in a DWI-like series
# =============================================================================
# 2 b=0 and 14 b=1000 volumes.  Volume 6 loses 70 % of slice 10; volume 11
# loses most of its slices (bulk motion during the diffusion encoding).
# Compare only volumes of the same shell: groups = rounded b-values.

bvals = np.array([0, 0] + [1000] * 14)
s0 = np.where(head, 900 + 150 * tex, 0.0)
dwi = s0[..., None] * np.where(bvals == 0, 1.0, 0.45 * np.exp(rng.normal(0, 0.04, 16)))
dwi = np.abs(dwi + rng.normal(0, 5, dwi.shape))
clean = dwi.copy()
dwi[:, :, 10, 6] *= 0.3
dwi[:, :, 3:20, 11] *= 0.4
out = detect_outliers(dwi, mask=head, groups=np.round(bvals, -2))
slices, vols_bad = out["outlier_slices"], out["outlier_volumes"]
print("\n4. Outliers")
print(f"   dropout slices found: {int(slices.sum())} of 18 (slice 3 has under 50 head")
print("   voxels — too few to test)")
print(f"   outlier volumes: {np.flatnonzero(vols_bad).tolist()} (true [11])")
rep = replace_outliers(dwi, slices, groups=np.round(bvals, -2), mask=head)
sl = (slice(None), slice(None), 10, 6)
print(
    f"   slice 10 of volume 6, mean |error| vs clean: "
    f"{np.abs(dwi[sl] - clean[sl])[head[..., 10]].mean():.1f} → "
    f"{np.abs(rep['replaced'][sl] - clean[sl])[head[..., 10]].mean():.1f}"
)
print("   (for fitting, dropping outlier volumes is often better than replacing)")

# =============================================================================
# 5.  b-vector rotation
# =============================================================================
# Volume 3 of section 3 turned 4° about z; a gradient along x for that volume
# is along (cos 4°, sin 4°, 0) in the reference frame (FSL convention).

g = rotate_bvecs(np.tile([1.0, 0.0, 0.0], (4, 1)), mc["transforms"])
print(f"\n5. Gradient [1, 0, 0] of volume 3 after correction: {np.round(g[3], 3).tolist()}")
print(f"   angle {np.degrees(np.arctan2(g[3, 1], g[3, 0])):.2f}° (truth 4°)")

print(f"\nOutputs in {OUT}")
