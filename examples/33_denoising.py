"""
Example 33 — Noise estimation and denoising
===========================================
Estimate the noise level of a scan, denoise a 4-D series with MP-PCA, correct
the Rician bias with the MP-PCA noise map, and denoise a single 3-D image with
non-local means.  Runnable as is: it builds a synthetic multi-b DWI series with
a known noise level in a temporary folder, so every number can be checked
against the truth.

Sections
--------
  1.  A synthetic DWI series with known σ
  2.  Noise σ: background (Rayleigh) and two-scan difference
  3.  MP-PCA denoising of the 4-D series, and its σ map
  4.  Rician bias correction with the σ map
  5.  The same steps inside preprocess_dwi(run_denoise=True)
  6.  Non-local means for a single 3-D image

Notes
-----
  - Run MP-PCA first, on raw data: Gibbs, motion, eddy and distortion
    correction resample the image and correlate the noise.
  - σ here is the Gaussian noise SD of each real/imaginary channel.  The raw
    SD of background magnitude is only ≈ 0.655σ (Rayleigh); the estimators
    below correct for that.
  - With parallel imaging the noise varies in space: use the MP-PCA σ map,
    not a single background value.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion

from mri_suite.core.io import ImageGeometry, load_image, save_nifti
from mri_suite.preprocessing.corrections_mri import correct_rician_bias, preprocess_dwi
from mri_suite.preprocessing.denoising import (
    denoise_mppca,
    denoise_nlmeans,
    estimate_noise_sigma,
)

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

rng = np.random.default_rng(0)
work = Path(tempfile.mkdtemp(prefix="mri_suite_denoise_"))
SIGMA = 25.0

# ---------------------------------------------------------------------------
# 1. Synthetic DWI series
# ---------------------------------------------------------------------------
print("=" * 70)
print("1. Synthetic DWI series (true σ = %.0f)" % SIGMA)
print("=" * 70)
shape = (64, 64, 16)
b_vals = np.repeat([0, 500, 1000, 2000], [4, 10, 10, 10]).astype(float)
x, y, _ = np.meshgrid(*(np.linspace(-1, 1, s) for s in shape), indexing="ij")
head = (x**2 + y**2) < 0.75**2
adc = np.where((x**2 + y**2) < 0.3**2, 3.0e-3, 0.8e-3)  # "CSF" centre, "tissue" around
s0 = np.where(head, 1000.0, 0.0)
truth = s0[..., None] * np.exp(-b_vals * adc[..., None])


def scan() -> np.ndarray:
    """One magnitude acquisition: complex Gaussian noise, then |.|."""
    noise = rng.normal(0, SIGMA, truth.shape) + 1j * rng.normal(0, SIGMA, truth.shape)
    return np.abs(truth + noise)


dwi = scan()
geometry = ImageGeometry((2.0, 2.0, 3.0))
dwi_path = save_nifti(dwi, work / "dwi.nii.gz", geometry=geometry, provenance=False)
print(f"  {dwi.shape[-1]} volumes, b = {sorted({int(b) for b in b_vals})} s/mm²")


def rmse(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - truth)[head] ** 2)))


# ---------------------------------------------------------------------------
# 2. Noise σ
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("2. Noise σ")
print("=" * 70)
raw_sd = dwi[..., 0][~head].std()
print(f"  raw SD of background      : {raw_sd:6.2f}   (≈ 0.655σ: not σ)")
print(f"  background, Rayleigh ML   : {estimate_noise_sigma(dwi):6.2f}")
repeat = scan()
diff = estimate_noise_sigma(dwi, "difference", mask=head, second_image=repeat)
print(f"  two-scan difference (NEMA): {diff:6.2f}")

# ---------------------------------------------------------------------------
# 3. MP-PCA
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("3. MP-PCA denoising")
print("=" * 70)
mp = denoise_mppca(str(dwi_path), outdir=work / "mppca", mask=head)
print(f"  RMSE vs truth   : {rmse(dwi):6.2f} -> {rmse(mp['denoised']):6.2f}")
print(f"  σ map (median)  : {np.median(mp['sigma_map'][head]):6.2f}")
# Components kept beyond each patch's mean: a flat region needs none.
print(f"  components kept : {np.median(mp['n_components'][head]):.1f} of {dwi.shape[-1]}")
print(f"  written         : {Path(mp['denoised_path']).name}, {Path(mp['sigma_path']).name}")

# ---------------------------------------------------------------------------
# 4. Rician bias correction with the σ map
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. Rician bias correction")
print("=" * 70)
# In "CSF" the signal falls to ~50 at b = 1000 (SNR 2) and ~2.5 at b = 2000
# (SNR 0.1); magnitude noise lifts both towards σ√(π/2) ≈ 31.  Which
# correction to use depends on the input:
#   koay          inverts the exact Rician mean: for denoised/averaged data
#   gudbjartsson  √(M² − σ²): for raw single acquisitions (the default)
#   moments       √(M² − 2σ²): unbiased for the mean of M²
# MP-PCA output estimates E[M], so koay is the right choice here.  Near zero
# SNR every correction depends strongly on σ, and the MP-PCA σ map reads low
# in CSF (magnitude noise there is narrower than Gaussian); with uniform noise
# the background σ from section 2 does better there.
csf = (adc > 2e-3) & head
b1000 = int(np.flatnonzero(b_vals == 1000)[0])
b2000 = int(np.flatnonzero(b_vals == 2000)[0])
print(f"  {'CSF':<18}{'b=1000':>8}{'b=2000':>8}")
print(f"  {'true':<18}{truth[csf][:, b1000].mean():8.1f}{truth[csf][:, b2000].mean():8.1f}")
print(f"  {'denoised':<18}{mp['denoised'][csf][:, b1000].mean():8.1f}"
      f"{mp['denoised'][csf][:, b2000].mean():8.1f}")
for method in ("koay", "gudbjartsson", "moments"):
    rc = correct_rician_bias(mp["denoised_path"], sigma=mp["sigma_path"],
                             outdir=str(work / f"rician_{method}"), method=method)
    out = load_image(rc["corrected_image"])[csf]
    print(f"  {'+ ' + method:<18}{out[:, b1000].mean():8.1f}{out[:, b2000].mean():8.1f}")
bg_sigma = estimate_noise_sigma(dwi)
rc = correct_rician_bias(mp["denoised_path"], sigma=bg_sigma,
                         outdir=str(work / "rician_bg"), method="koay")
out = load_image(rc["corrected_image"])[csf]
print(f"  {'+ koay, bg σ':<18}{out[:, b1000].mean():8.1f}{out[:, b2000].mean():8.1f}")

# ---------------------------------------------------------------------------
# 5. Inside the DWI pre-processing chain
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("5. preprocess_dwi(run_denoise=True)")
print("=" * 70)
# Gibbs, N4, topup and eddy are switched off here (no FSL, no gradient
# files); on real data leave them on.  MP-PCA runs first and its σ map
# feeds the Rician step (Koay, since the input is denoised).
pre = preprocess_dwi(str(dwi_path), "dwi.bval", "dwi.bvec", str(work / "pre"),
                     run_denoise=True, run_gibbs=False, run_n4=False,
                     run_b0=False, run_eddy=False)
print("  steps:", ", ".join(pre["intermediate_files"]))
print(f"  RMSE vs truth: {rmse(dwi):.2f} -> {rmse(load_image(pre['final_dwi'])):.2f}")

# ---------------------------------------------------------------------------
# 6. Non-local means for one 3-D image
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("6. Non-local means (single 3-D image)")
print("=" * 70)
t1w = np.abs(np.where(head, 600.0, 0.0) + rng.normal(0, 20, shape)
             + 1j * rng.normal(0, 20, shape))
nlm = denoise_nlmeans(t1w)["denoised"]
inner = binary_erosion(head, iterations=3)  # NLM smooths the tissue/air edge
print(f"  tissue SD: {t1w[inner].std():.1f} -> {nlm[inner].std():.1f}   "
      f"(mean {t1w[inner].mean():.1f} -> {nlm[inner].mean():.1f})")
print(f"\nFiles written to {work}")
