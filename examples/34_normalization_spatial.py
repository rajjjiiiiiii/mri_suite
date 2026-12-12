"""
Example 34 — Intensity normalization and spatial tools
======================================================
Put weighted images from different scanners on one intensity scale, and
resample, reorient, crop and mask images without losing their position in the
scanner.  Runnable as is: it builds synthetic T1-weighted brains with known
tissue labels in a temporary folder, so every number can be checked.

Sections
--------
  1.  Synthetic T1w brains from three "scanners" with different responses
  2.  Foreground mask (no deep learning), crop and pad back
  3.  Resample to 2 mm and reorient to RAS
  4.  Intensity normalization: z-score, reference tissue, WhiteStripe
  5.  Nyúl–Udupa standardization across scanners
  6.  Phase unwrapping: a B0 field map beyond the wrap limit

Notes
-----
  - Normalize weighted images (T1w, T2w, FLAIR) only.  Quantitative maps
    (T1, T2, ADC, PDFF, ...) already have physical units.
  - Run N4 bias-field correction before normalizing: every method assumes a
    tissue has one intensity across the image.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter

from mri_suite.core.io import save_nifti
from mri_suite.mapping.fieldmaps.b0_mapping import dual_echo_gre
from mri_suite.preprocessing.normalization import (
    apply_nyul,
    fit_nyul_landmarks,
    normalize_reference,
    normalize_whitestripe,
    normalize_zscore,
)
from mri_suite.preprocessing.spatial import (
    crop_to_mask,
    foreground_mask,
    pad_image,
    reorient_image,
    resample_image,
)

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

OUT = Path(tempfile.mkdtemp(prefix="mri_suite_ex34_"))
rng = np.random.default_rng(34)

# =============================================================================
# 1.  Synthetic T1w brains from three "scanners"
# =============================================================================
# A brain (CSF 15 %, GM 40 %, WM 45 %) inside a scalp shell, in air.  Each
# scanner sees the same anatomy through a different monotonic response:
# scanner A linear, B quadratic with an offset, C compressive.

SHAPE = (64, 64, 40)
SPACING = (1.0, 1.0, 1.5)
x, y, z = np.meshgrid(*(np.linspace(-1, 1, s) for s in SHAPE), indexing="ij")
r2 = x**2 + y**2 + (z / 0.9) ** 2
head, brain = r2 < 0.85**2, r2 < 0.7**2
field = gaussian_filter(rng.normal(size=SHAPE), 2.0)
q1, q2 = np.quantile(field[brain], [0.15, 0.55])
labels = np.zeros(SHAPE, np.int8)
labels[brain] = np.where(field[brain] < q1, 1, np.where(field[brain] < q2, 2, 3))
TISSUES = {1: "CSF", 2: "GM", 3: "WM"}

t1w = np.zeros(SHAPE)
t1w[head & ~brain] = 120.0  # scalp fat, brighter than WM on T1w
for lab, mu in {1: 30.0, 2: 70.0, 3: 100.0}.items():
    t1w[labels == lab] = mu
# real tissue is not uniform: ~6 % smooth texture within each tissue
texture = gaussian_filter(rng.normal(size=SHAPE), 1.5)
t1w *= 1 + 0.06 * texture / texture[brain].std()

scanners = {
    "A": lambda s: s,
    "B": lambda s: 0.02 * s**2 + 15.0,
    "C": lambda s: 40.0 * np.sqrt(s),
}
paths = {}
for name, response in scanners.items():
    noisy = np.where(head, response(t1w) + rng.normal(0, 3.0, SHAPE), 0.0)
    noisy = np.abs(noisy + rng.normal(0, 2.0, SHAPE))  # air noise floor
    paths[name] = save_nifti(
        noisy, OUT / f"t1w_{name}.nii.gz", spacing=SPACING, origin=(-32.0, -32.0, -30.0)
    )
save_nifti(brain.astype(np.uint8), OUT / "brain_mask.nii.gz", reference=paths["A"], dtype=np.uint8)


def tissue_medians(img: np.ndarray) -> str:
    return "  ".join(f"{TISSUES[k]} {np.median(img[labels == k]):7.2f}" for k in TISSUES)


print("1. Raw tissue medians (same anatomy, three scanners)")
for name, p in paths.items():
    print(f"   {name}: {tissue_medians(nib.load(p).get_fdata())}")

# =============================================================================
# 2.  Foreground mask, crop and pad back
# =============================================================================
# foreground_mask finds the head (not the brain: the scalp stays) by Otsu
# thresholding, hole filling and the largest connected component.

fg = foreground_mask(str(paths["A"]), outdir=OUT)
dice = 2 * (fg["mask"] & head).sum() / (fg["mask"].sum() + head.sum())
print(f"\n2. Foreground mask: threshold {fg['threshold']:.1f}, Dice vs true head {dice:.3f}")

crop = crop_to_mask(str(paths["A"]), fg["mask"], margin=2, outdir=OUT)
print(f"   cropped {SHAPE} → {crop['cropped'].shape}, bbox {crop['bbox']}")
back = pad_image(crop["cropped_path"], crop["restore_pad"])
inside = nib.load(paths["A"]).get_fdata()[tuple(slice(a, b) for a, b in crop["bbox"])]
print(
    f"   padded back to {back['padded'].shape}; cropped region unchanged: "
    f"{np.allclose(crop['cropped'], inside)}"
)
a0 = nib.load(paths["A"]).affine
a1 = nib.load(crop["cropped_path"]).affine
start = [b[0] for b in crop["bbox"]]
print(
    f"   world position of crop voxel 0 matches original voxel {start}: "
    f"{np.allclose(a1 @ [0, 0, 0, 1], a0 @ [*start, 1])}"
)

# =============================================================================
# 3.  Resample and reorient
# =============================================================================

res = resample_image(str(paths["A"]), voxel_size=2.0, outdir=OUT)
print(
    f"\n3. Resampled {SHAPE} at {SPACING} mm → {res['resampled'].shape} at "
    f"{res['geometry'].spacing} mm"
)
lab_path = save_nifti(labels, OUT / "labels.nii.gz", reference=paths["A"], dtype=np.uint8)
lab2 = resample_image(str(lab_path), reference=res["resampled_path"], interpolation="label")
print(
    f"   labels resampled with 'label' interpolation keep values "
    f"{sorted(np.unique(lab2['resampled']).astype(int).tolist())}"
)
ro = reorient_image(str(paths["A"]), "RAS", outdir=OUT)
print(
    f"   reoriented {ro['orientation']} → "
    f"{''.join(nib.aff2axcodes(nib.load(ro['reoriented_path']).affine))}"
)

# =============================================================================
# 4.  Normalization of one image at a time
# =============================================================================
# The plain z-score depends on the tissue mix in the mask; the reference-
# tissue ratio removes gain only; WhiteStripe z-scores against normal-
# appearing white matter found from the histogram.  WhiteStripe's unit is the
# SD of a narrow WM band (about 10 % of brain voxels), so other tissues land
# far from 0 — that is expected; what matters is that WM sits at ≈ 0 in every
# image.
print("\n4. One image at a time (brain mask)")
mask = str(OUT / "brain_mask.nii.gz")
for name, p in paths.items():
    zs = normalize_zscore(str(p), mask)["normalized"]
    rf = normalize_reference(str(p), labels == 3)["normalized"]
    ws = normalize_whitestripe(str(p), mask, contrast="T1", outdir=OUT)
    print(f"   {name} z-score      {tissue_medians(zs)}")
    print(f"   {name} WM ratio     {tissue_medians(rf)}")
    print(f"   {name} WhiteStripe  {tissue_medians(ws['normalized'])}   (WM peak {ws['peak']:.1f})")
print("   → WM is matched by all three; CSF and GM still differ between scanners,")
print("     because B and C respond nonlinearly.  That needs Nyúl–Udupa:")

# =============================================================================
# 5.  Nyúl–Udupa standardization
# =============================================================================
# Learn landmarks on scanners A and B; apply to all three, including C, which
# the landmarks never saw.

lm = fit_nyul_landmarks([str(paths["A"]), str(paths["B"])], [mask, mask])
print(f"\n5. Nyúl landmarks on [0, 100]: {np.round(lm['landmarks'], 1).tolist()}")
for name, p in paths.items():
    ny = apply_nyul(str(p), lm, mask, outdir=OUT)["normalized"]
    print(f"   {name}: {tissue_medians(ny)}")

# =============================================================================
# 6.  Phase unwrapping: a B0 map beyond the wrap limit
# =============================================================================
# With ΔTE = 2.46 ms the phase difference wraps beyond ±203 Hz.  The field
# here reaches about ±600 Hz in the brain (as near the sinuses at 7 T).

te1, te2 = 4.92, 7.38
b0 = 700.0 * x + 300.0 * y**2
for i, te in enumerate((te1, te2), 1):
    save_nifti(
        np.angle(np.exp(2j * np.pi * b0 * te * 1e-3)),
        OUT / f"phase{i}.nii.gz",
        reference=paths["A"],
    )
fm = dual_echo_gre(
    str(OUT / "phase1.nii.gz"),
    str(OUT / "phase2.nii.gz"),
    te1,
    te2,
    mask=mask,
    outdir=str(OUT),
    smooth_mm=0,
)
err = (fm["b0_hz"] - b0)[brain]
wrap = 1e3 / (te2 - te1)
err -= wrap * np.round(np.median(err) / wrap)
print(
    f"\n6. B0 truth spans {b0[brain].min():.0f} to {b0[brain].max():.0f} Hz "
    f"(wrap limit ±{wrap / 2:.0f} Hz)"
)
print(f"   unwrapped map: max error {np.abs(err).max():.2e} Hz")

print(f"\nOutputs in {OUT}")
