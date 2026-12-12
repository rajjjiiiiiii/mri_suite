"""
Example 26 — MR Spectroscopic Imaging Pipeline (mrsi_mapping.py)
=================================================================
Complete ¹H MRSI workflow from raw FID data through metabolite ratio
maps, B0 referencing, and clinical tumour characterisation.

Pipeline stages
---------------
  1.  Load MRSI FID data (4-D: x, y, z, n_timepoints) + dwell time
  2.  Apodise FIDs with a 5 Hz Lorentzian line-broadening window
  3.  Convert to spectra: zero-fill 2× → FFT → fftshift
  4.  Convert Hz axis to ppm (3 T: carrier = 127.7 MHz)
  5.  B0 frequency referencing — shift water peak to 4.7 ppm
  6.  Integrate metabolite peaks:
        NAA (2.01 ppm), Cr (3.02 ppm), Cho (3.22 ppm),
        mI (3.56 ppm), Glx (2.05–2.45 ppm envelope)
  7.  Compute metabolite and X/Cr ratio maps; apply brain mask
  8.  MRSIResult dataclass assembly
  9.  Spectrum plot of a representative voxel
  10. QuantSummary: tumour ROI metabolite ratios vs normal tissue

Physics background
------------------
  Magnetic resonance spectroscopic imaging (MRSI; also called chemical
  shift imaging, CSI) acquires spatially-resolved NMR spectra by
  phase-encoding k-space with additional phase-encode gradients.
  Each voxel contains a free induction decay (FID) that encodes the
  frequency signature of endogenous metabolites.

  Key ¹H metabolite resonances at 3 T (carrier = 127.7 MHz):
    NAA (N-acetylaspartate)   2.01 ppm — neuronal marker
    Cr  (creatine/PCr)        3.02 ppm — energy metabolism (reference)
    Cho (choline compounds)   3.22 ppm — membrane turnover
    mI  (myo-inositol)        3.56 ppm — glial marker / osmolyte
    Glx (glutamate + glutamine) 2.05–2.45 ppm — neurotransmitter pool

  Apodisation (Lorentzian line-broadening):
    FID_apod(t) = FID(t) · exp(−π · LB · t)
  where LB = 5 Hz.  This improves SNR at the cost of spectral resolution
  (~0.04 ppm broadening at 3 T).  Gaussian and exponential-Gaussian
  (Voigt) filters are alternatives (mri_suite implements only the
  Lorentzian window).

  Spectral processing chain:
    1. Zero-filling 2× doubles the number of frequency points; mri_suite
       pads to the next power of 2 at or above n · 2**n_zerofill (reduces
       spectral leakage and improves display interpolation; does not
       increase true resolution).
    2. FFT converts the time-domain FID to frequency-domain spectrum.
    3. fftshift centres DC (0 Hz / 4.7 ppm water) to the middle of
       the spectrum — standard for NMR display.

  ppm conversion (frequency offsets relative to the carrier, which sits
  on water):
    ppm = offset_Hz / carrier_MHz + 4.7
  At 3 T, carrier = 127.7 MHz for ¹H; 1 ppm = 127.7 Hz.

  B0 frequency referencing:
    The residual water peak (not fully suppressed) is identified and
    shifted to 4.70 ppm.  mri_suite applies one global shift found from
    the mean spectrum; voxel-level B0 inhomogeneity (typically ±5–50 Hz
    at 3 T in brain) would need per-voxel referencing.

  Clinical interpretation of metabolite ratios:
    NAA/Cr < 1.6  — neuronal loss / dysfunction (glioma, infarct, epilepsy)
    Cho/Cr > 2.0  — elevated membrane turnover (high-grade glioma,
                    radiation necrosis, active demyelination)
    mI/Cr elevation — reactive gliosis, Alzheimer's disease, low-grade glioma
    Glx/Cr changes — seizure foci (↑Glx), hepatic encephalopathy (↑Glx)
    Cho/NAA > 2.0  — sensitive marker of glioma infiltration (Howe 2003)

Analysis notes
--------------
  - Phase and frequency corrections should be performed per voxel before
    peak integration; automated algorithms use the water unsuppressed
    reference when available.
  - Lipid contamination from the scalp is the most common artefact in
    brain MRSI.  Outer-volume suppression (OVS) bands reduce but do not
    eliminate this.  Check voxels near the skull edge carefully.
  - Voxel bleeding (point spread function leakage) is significant for
    k-space weighted acquisitions (e.g., Hamming, 50% filter); effective
    voxel size is 2–3× the nominal voxel.
  - Creatine is widely used as an internal reference on the assumption
    that [Cr] is stable in normal brain (~8 mM).  This assumption fails
    in tumours (Cr can decrease) and contusions.  Use absolute
    quantification (LCModel, TARQUIN) when Cr stability is uncertain.
  - For absolute quantification: use an external or internal water
    reference to calibrate tissue water content (Gasparovic 2006).
"""

from __future__ import annotations

import logging
import os
import numpy as np
import matplotlib.pyplot as plt

from mri_suite.mapping.spectroscopy.mrsi_mapping import (
    apodise_fid,
    fid_to_spectrum,
    hz_to_ppm,
    correct_frequency_reference,
    integrate_peak,
    compute_metabolite_maps,
    MRSIResult,
)
from mri_suite.clinical.study_summary import QuantSummary

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths and acquisition parameters
# ─────────────────────────────────────────────────────────────────────────────

# 4-D FID data: (x, y, z, n_timepoints) — complex float32
MRSI_FID    = "data/sub01_mrsi_fid.nii.gz"

# Binary masks (same spatial grid as MRSI; partial volume allowed)
BRAIN_MASK  = "data/sub01_brain_mask.nii.gz"
TUMOUR_MASK = "data/sub01_tumour_mask.nii.gz"
NORMAL_MASK = "data/sub01_normal_mask.nii.gz"   # normal-appearing white/grey matter

OUTDIR      = "./mrsi/"

DWELL_S       = 1.0e-4    # dwell time = 0.1 ms (1/BW where BW = 10 kHz)
CARRIER_MHZ   = 127.7     # ¹H Larmor frequency at 3 T (MHz)
LB_HZ         = 5.0       # Lorentzian line-broadening (Hz)
N_ZEROFILL    = 1         # number of zero-fill doublings (1 → 2× length)

os.makedirs(OUTDIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load MRSI FID data
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. Load MRSI FID data (x, y, z, n_timepoints)")
print("=" * 60)

import ants
import nibabel as nib

# ANTs cannot read complex-valued NIfTI, so the FID is read with nibabel.
fid_4d      = np.asarray(nib.load(MRSI_FID).dataobj)     # (x, y, z, T) complex
brain_mask  = ants.image_read(BRAIN_MASK).numpy().astype(bool)
tumour_mask = ants.image_read(TUMOUR_MASK).numpy().astype(bool)
normal_mask = ants.image_read(NORMAL_MASK).numpy().astype(bool)

vol_shape  = fid_4d.shape[:3]     # (x, y, z)
n_pts      = fid_4d.shape[3]      # number of FID time points

# Spectral bandwidth and resolution
bw_hz       = 1.0 / DWELL_S       # acquisition bandwidth (Hz)
bw_ppm      = bw_hz / CARRIER_MHZ # bandwidth in ppm
spectral_res_hz  = bw_hz / n_pts  # Hz per point before zero-fill
spectral_res_ppm = spectral_res_hz / CARRIER_MHZ

print(f"\n  FID shape:          {fid_4d.shape}   (x, y, z, T)  dtype={fid_4d.dtype}")
print(f"  Dwell time:         {DWELL_S * 1e3:.2f} ms   → BW = {bw_hz:.0f} Hz "
      f"= {bw_ppm:.1f} ppm")
print(f"  FID points:         {n_pts}  "
      f"→ spectral resolution = {spectral_res_hz:.2f} Hz/pt = "
      f"{spectral_res_ppm:.4f} ppm/pt")
print(f"  After {N_ZEROFILL} zero-fill doubling(s): resolution ≈ "
      f"{spectral_res_hz / 2**N_ZEROFILL:.2f} Hz/pt (display only)")
print(f"\n  Voxel counts:")
print(f"    Brain:  {brain_mask.sum()}")
print(f"    Tumour: {tumour_mask.sum()}")
print(f"    Normal: {normal_mask.sum()}")

# FID sanity: first point amplitude (should be largest; FID decays with T2*)
fid_first_amp = np.abs(fid_4d[..., 0][brain_mask]).mean()
fid_last_amp  = np.abs(fid_4d[..., -1][brain_mask]).mean()
print(f"\n  FID first-point amplitude (mean, brain): {fid_first_amp:.2f}")
print(f"  FID last-point amplitude  (mean, brain): {fid_last_amp:.2f}")
print(f"  T2* decay ratio (last/first): {fid_last_amp / fid_first_amp:.3f}  "
      f"[< 0.1 expected for well-acquired FID]")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Apodise FIDs (5 Hz Lorentzian line-broadening)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. Apodise FIDs — 5 Hz Lorentzian window")
print("=" * 60)

# Apodisation window: w(t) = exp(−π · LB · t)
# Applied voxel-wise: FID_apod(x,y,z,t) = FID(x,y,z,t) · w(t)
#
# LB = 5 Hz adds 5 Hz FWHM to every resonance, translating to
# 0.039 ppm at 127.7 MHz carrier (3 T).  The metabolite peaks of
# interest are separated by ≥ 0.1 ppm so spectral overlap is acceptable.

t_axis = np.arange(n_pts) * DWELL_S     # (n_pts,) time axis in seconds
window = np.exp(-np.pi * LB_HZ * t_axis).astype(np.float32)

# apodise_fid applies the same Lorentzian window along the last axis.
fid_apod = apodise_fid(
    fid          = fid_4d,
    dwell_time_s = DWELL_S,
    lb_hz        = LB_HZ,
)

# Verify: apodised FID should decay more rapidly
fid_apod_last = np.abs(fid_apod[..., -1][brain_mask]).mean()
print(f"\n  Window peak:  {window[0]:.4f}   taper tail: {window[-1]:.6f}")
print(f"  Apodised FID last-point amplitude (mean, brain): {fid_apod_last:.2f}")
print(f"  Additional decay factor: {fid_apod_last / fid_last_amp:.4f}  "
      f"[≈ window tail = {window[-1]:.4f}]")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  FID to spectrum: zero-fill → FFT → fftshift
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. FID → spectrum (zero-fill 2×, FFT, fftshift)")
print("=" * 60)

# fid_to_spectrum pads the FID to the next power of 2 ≥ n_pts · 2**n_zerofill,
# applies FFT along the last axis, and fftshifts so DC (the carrier, on
# water at ~4.7 ppm) appears at the centre of the spectrum.
# (It can also apodise itself via apodise_hz=; here that was done in step 2.)
#
# Output: complex spectrum (x, y, z, n_spec) and its Hz axis (n_spec,)

spectra, freq_hz = fid_to_spectrum(
    fid          = fid_apod,
    dwell_time_s = DWELL_S,
    n_zerofill   = N_ZEROFILL,
)

n_spec = spectra.shape[3]
print(f"\n  Spectrum shape:   {spectra.shape}")
print(f"  Frequency axis:   {freq_hz[0]:.1f} to {freq_hz[-1]:.1f} Hz  "
      f"({len(freq_hz)} points, Δf = {freq_hz[1]-freq_hz[0]:.2f} Hz/pt)")
print(f"  Zero-fill:        {N_ZEROFILL} doubling(s)  "
      f"({n_pts} → {n_spec} points)")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Convert Hz axis to ppm (3 T: carrier = 127.7 MHz)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. Hz → ppm conversion (carrier = 127.7 MHz at 3 T)")
print("=" * 60)

# ppm = offset_Hz / carrier_MHz + water_ref_ppm   (water_ref_ppm = 4.7)
# At 3 T: 127.7 Hz per ppm
# Common reference: TMS (tetramethylsilane) = 0 ppm by convention;
# for in vivo ¹H MRSI, the water peak is used as reference at 4.70 ppm.

freq_ppm = hz_to_ppm(freq_hz, carrier_freq_mhz=CARRIER_MHZ, water_ref_ppm=4.70)

print(f"\n  ppm axis range:  [{freq_ppm[0]:.2f}, {freq_ppm[-1]:.2f}] ppm")
print(f"  Resolution:      {abs(freq_ppm[1]-freq_ppm[0]):.4f} ppm/pt")
print(f"  1 ppm = {CARRIER_MHZ:.1f} Hz at 3 T")

# Identify ppm indices for key metabolite windows
def ppm_idx(ppm_axis: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(ppm_axis - target)))

idx_water = ppm_idx(freq_ppm, 4.70)
idx_naa   = ppm_idx(freq_ppm, 2.01)
idx_cr    = ppm_idx(freq_ppm, 3.02)
idx_cho   = ppm_idx(freq_ppm, 3.22)
idx_mi    = ppm_idx(freq_ppm, 3.56)

print(f"\n  Peak indices on ppm axis:")
print(f"    Water  4.70 ppm → idx {idx_water}  "
      f"({freq_ppm[idx_water]:.3f} ppm)")
print(f"    NAA    2.01 ppm → idx {idx_naa}   "
      f"({freq_ppm[idx_naa]:.3f} ppm)")
print(f"    Cr     3.02 ppm → idx {idx_cr}   "
      f"({freq_ppm[idx_cr]:.3f} ppm)")
print(f"    Cho    3.22 ppm → idx {idx_cho}   "
      f"({freq_ppm[idx_cho]:.3f} ppm)")
print(f"    mI     3.56 ppm → idx {idx_mi}   "
      f"({freq_ppm[idx_mi]:.3f} ppm)")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  B0 frequency referencing (water peak → 4.7 ppm)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. B0 frequency referencing — water peak correction to 4.7 ppm")
print("=" * 60)

# correct_frequency_reference finds the water peak in the mean magnitude
# spectrum (over all voxels) inside a 4.5–5.0 ppm search window and
# circularly shifts every voxel's spectrum by the same integer number of
# points so that peak lands on the bin closest to reference_ppm (4.7 ppm)
# of the FIXED ppm axis.  The returned ppm axis is the input axis, unchanged
# and still monotonic, so every resonance is now read at its corrected
# chemical shift.  An integer-bin shift is an exact frequency offset of the
# FID (Fourier shift theorem): line shapes and peak areas are preserved and
# the residual error is at most half a bin (zero-fill to reduce it).  It is
# a single global correction (scanner drift), not a per-voxel B0 correction.
#
# Typical B0 variation in human brain MRSI at 3 T: ±10–50 Hz = ±0.08–0.39 ppm.
# Uncorrected offsets of even 0.1 ppm (12.8 Hz) can shift metabolite peaks
# into the integration window of their neighbours.

spectra_ref, ppm_ref = correct_frequency_reference(
    spectrum         = spectra,
    ppm_axis         = freq_ppm,
    water_window_ppm = (4.5, 5.0),   # search window for the water peak
    reference_ppm    = 4.70,         # where the water peak is moved to
)

# Global check: the mean-spectrum water peak before and after referencing.
def mean_water_peak_ppm(spec, ppm, window=(4.5, 5.0)):
    win = (ppm >= window[0]) & (ppm <= window[1])
    mean_mag = np.abs(spec[brain_mask]).mean(axis=0)
    return float(ppm[win][mean_mag[win].argmax()])

wp_before = mean_water_peak_ppm(spectra, freq_ppm)
wp_after  = mean_water_peak_ppm(spectra_ref, ppm_ref)
print(f"\n  Mean-spectrum water peak: {wp_before:.3f} ppm → {wp_after:.3f} ppm "
      f"(bin width {abs(ppm_ref[1] - ppm_ref[0]):.4f} ppm)")

# Per-voxel QC (plain NumPy, not a library feature): before referencing,
# where does each brain voxel's water peak sit relative to 4.70 ppm?
water_win     = (freq_ppm >= 4.2) & (freq_ppm <= 5.2)
water_pk_ppm  = freq_ppm[water_win][np.abs(spectra[..., water_win]).argmax(axis=-1)]
freq_shifts_hz = (water_pk_ppm - 4.70) * CARRIER_MHZ        # (x, y, z)

brain_shifts = freq_shifts_hz[brain_mask]
print(f"\n  Water-peak offsets from 4.70 ppm (brain voxels, N={brain_mask.sum()}):")
print(f"    Mean:   {brain_shifts.mean():.2f} Hz  "
      f"({brain_shifts.mean() / CARRIER_MHZ:.3f} ppm)")
print(f"    Std:    {brain_shifts.std():.2f} Hz")
print(f"    Max |offset|: {np.abs(brain_shifts).max():.2f} Hz  "
      f"({np.abs(brain_shifts).max() / CARRIER_MHZ:.3f} ppm)")
print(f"  (Offsets > 50 Hz may indicate poor shimming or non-water dominant peak)")

if np.abs(brain_shifts).max() > 50:
    print(f"  WARNING: Large frequency offsets detected in "
          f"{(np.abs(brain_shifts) > 50).sum()} voxels — inspect shimming quality.")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Integrate metabolite peaks
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. Integrate metabolite peaks: NAA, Cr, Cho, mI, Glx")
print("=" * 60)

# Peak integration: trapezoidal area under the magnitude spectrum |S|
# within a [ppm_min, ppm_max] window (centre ± half-width here).
# Integration widths are set to capture the full peak including J-coupling
# sidebands while avoiding overlap with neighbouring resonances.
#
# NAA singlet at 2.01 ppm: ±0.10 ppm window (CH3 group, narrow)
# Cr  singlet at 3.02 ppm: ±0.10 ppm
# Cho singlet at 3.22 ppm: ±0.10 ppm  — only ~0.20 ppm from Cr; careful
# mI  multiplet at 3.56 ppm: ±0.15 ppm (complex multiplet in reality)
# Glx envelope 2.05–2.45 ppm: integrate full range

metabolites = {
    "NAA":  {"center_ppm": 2.01, "half_width_ppm": 0.10},
    "Cr":   {"center_ppm": 3.02, "half_width_ppm": 0.10},
    "Cho":  {"center_ppm": 3.22, "half_width_ppm": 0.10},
    "mI":   {"center_ppm": 3.56, "half_width_ppm": 0.15},
    "Glx":  {"center_ppm": 2.25, "half_width_ppm": 0.20},
}
# (ppm_min, ppm_max) windows, the form compute_metabolite_maps() expects
ppm_windows = {
    m: (p["center_ppm"] - p["half_width_ppm"], p["center_ppm"] + p["half_width_ppm"])
    for m, p in metabolites.items()
}

peak_maps = {}
for metab, params in metabolites.items():
    ppm_min, ppm_max = ppm_windows[metab]
    integral = integrate_peak(
        spectrum  = spectra_ref,
        ppm_axis  = ppm_ref,
        ppm_min   = ppm_min,
        ppm_max   = ppm_max,
    )                                            # (x, y, z) real-valued
    peak_maps[metab] = np.where(brain_mask, integral, 0.0)   # no mask argument
    brain_vals = peak_maps[metab][brain_mask]
    print(f"\n  {metab:4s} ({params['center_ppm']:.2f} ppm ± "
          f"{params['half_width_ppm']:.2f} ppm):")
    print(f"    Brain mean: {brain_vals.mean():.4f}   "
          f"std: {brain_vals.std():.4f}   "
          f"max: {brain_vals.max():.4f}")
    print(f"    Voxels > 0: {(brain_vals > 0).sum()}  "
          f"({100*(brain_vals>0).sum()/brain_mask.sum():.1f}% of brain)")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Compute metabolite / Cr ratio maps; apply brain mask
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. Metabolite ratio maps: NAA/Cr, Cho/Cr, mI/Cr, Glx/Cr (+ Cho/NAA)")
print("=" * 60)

# compute_metabolite_maps integrates every window (same integrate_peak as
# step 6) and divides each map by the reference metabolite (Cr).  Voxels
# outside the mask, or with Cr ≤ 0, are set to 0.  Ratios are not clipped.
# Complex spectra are passed as-is: the magnitude |S| is integrated, so no
# phase correction is needed.
# Returns "{name}_map" and "{name}_Cr_ratio" arrays plus "ppm_axis".

ratio_result = compute_metabolite_maps(
    spectrum_4d = spectra_ref,
    ppm_axis    = ppm_ref,
    mask        = brain_mask,
    metabolites = ppm_windows,
    reference   = "Cr",
)

ratio_maps = {
    f"{m}/Cr": ratio_result[f"{m}_Cr_ratio"]
    for m in metabolites if m != "Cr"
}
# Only X/reference ratios are produced; Cho/NAA is computed here directly.
naa_map = ratio_result["NAA_map"]
ratio_maps["Cho/NAA"] = np.where(
    brain_mask & (naa_map > 0),
    ratio_result["Cho_map"] / np.where(naa_map > 0, naa_map, 1.0),
    0.0,
).astype(np.float32)

print(f"\n  Ratio statistics (brain voxels):")
for ratio_name, rmap in ratio_maps.items():
    vals = rmap[brain_mask]
    print(f"    {ratio_name:8s}:  mean={vals.mean():.3f}  "
          f"std={vals.std():.3f}  "
          f"median={np.median(vals):.3f}")

# Clinical reference ranges (normal brain at 3 T)
print(f"\n  Normal reference ranges (3 T, TE = 30–135 ms):")
print(f"    NAA/Cr: 1.6–2.0  "
      f"(< 1.6 = neuronal loss; see Howe FA 2003, NMR Biomed)")
print(f"    Cho/Cr: 1.0–1.5  "
      f"(> 2.0 = high membrane turnover / tumour)")
print(f"    Cho/NAA: < 1.0   "
      f"(> 2.0 = strong indicator of glioma infiltration)")
print(f"    mI/Cr:  0.4–0.8  "
      f"(elevated in reactive gliosis, low-grade glioma)")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  MRSIResult dataclass assembly
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. MRSIResult dataclass assembly")
print("=" * 60)

# MRSIResult holds the two headline ratio maps, a dict of all metabolite /
# ratio maps, and the ppm axis.  Spectra and acquisition parameters are not
# stored on it.
mrsi_result = MRSIResult(
    naa_cr_ratio    = ratio_maps["NAA/Cr"],    # (x,y,z)
    cho_cr_ratio    = ratio_maps["Cho/Cr"],    # (x,y,z)
    metabolite_maps = {k: v for k, v in ratio_result.items() if k != "ppm_axis"},
    ppm_axis        = ppm_ref,                 # (n_spec,) referenced ppm axis
)

print(f"\n  MRSIResult fields:")
print(f"    naa_cr_ratio    : {mrsi_result.naa_cr_ratio.shape}  "
      f"dtype={mrsi_result.naa_cr_ratio.dtype}")
print(f"    cho_cr_ratio    : {mrsi_result.cho_cr_ratio.shape}")
print(f"    ppm_axis        : {mrsi_result.ppm_axis.shape}  "
      f"[{mrsi_result.ppm_axis.min():.2f}, {mrsi_result.ppm_axis.max():.2f}] ppm")
print(f"    metabolite_maps : {list(mrsi_result.metabolite_maps.keys())}")
print(f"    (spectra {spectra_ref.shape};  carrier = {CARRIER_MHZ:.1f} MHz   "
      f"LB = {LB_HZ:.1f} Hz   dwell = {DWELL_S*1e3:.2f} ms)")


# ─────────────────────────────────────────────────────────────────────────────
# 9.  Representative voxel spectrum plot
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("9. Representative voxel spectrum (tumour centre)")
print("=" * 60)

# Select voxel at the centre of mass of the tumour mask
tum_coords  = np.array(np.where(tumour_mask)).T   # (N, 3)
tum_ctr     = tum_coords.mean(axis=0).astype(int)
tum_ctr     = np.clip(tum_ctr, 0,
                       np.array(vol_shape) - 1)
tx, ty, tz  = tum_ctr

# Also pick a representative normal voxel
nor_coords  = np.array(np.where(normal_mask)).T
nor_ctr     = nor_coords.mean(axis=0).astype(int)
nor_ctr     = np.clip(nor_ctr, 0, np.array(vol_shape) - 1)
nx, ny, nz  = nor_ctr

# Magnitude for display (no phase correction is applied in this pipeline,
# so the real part would mix absorption and dispersion line shapes).
spec_tum  = np.abs(spectra_ref[tx, ty, tz, :])
spec_nor  = np.abs(spectra_ref[nx, ny, nz, :])

print(f"\n  Tumour voxel index:  ({tx}, {ty}, {tz})")
print(f"  Normal voxel index:  ({nx}, {ny}, {nz})")
print(f"\n  Tumour voxel metabolite ratios:")
for rname, rmap in ratio_maps.items():
    print(f"    {rname:8s} = {rmap[tx, ty, tz]:.3f}")
print(f"\n  Normal voxel metabolite ratios:")
for rname, rmap in ratio_maps.items():
    print(f"    {rname:8s} = {rmap[nx, ny, nz]:.3f}")

# Plot spectra — display in ppm (decreasing left-to-right: NMR convention).
ppm_display_range = (0.5, 5.0)
disp        = (ppm_ref >= ppm_display_range[0]) & (ppm_ref <= ppm_display_range[1])
ppm_disp    = ppm_ref[disp]
spec_t_disp = spec_tum[disp]
spec_n_disp = spec_nor[disp]

# Normalise each spectrum to its own maximum for visual comparison
spec_t_disp = spec_t_disp / (np.abs(spec_t_disp).max() + 1e-12)
spec_n_disp = spec_n_disp / (np.abs(spec_n_disp).max() + 1e-12)

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

for ax, spec, label, color in [
    (axes[0], spec_t_disp, f"Tumour voxel ({tx},{ty},{tz})", "tomato"),
    (axes[1], spec_n_disp, f"Normal voxel ({nx},{ny},{nz})",  "steelblue"),
]:
    ax.plot(ppm_disp, spec, lw=0.9, color=color)
    ax.fill_between(ppm_disp, 0, spec, alpha=0.15, color=color)
    ax.axhline(0, color="k", lw=0.4, ls=":")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_title(label)
    # Annotate peak positions
    for met_name, ppm_ctr in [("NAA", 2.01), ("Cr", 3.02),
                                ("Cho", 3.22), ("mI", 3.56)]:
        ax.axvline(ppm_ctr, color="gray", lw=0.6, ls="--", alpha=0.7)
        ax.text(ppm_ctr, ax.get_ylim()[1] * 0.85, met_name,
                ha="center", fontsize=7, color="gray")

axes[1].set_xlabel("Chemical shift (ppm)")
axes[1].invert_xaxis()   # NMR convention: ppm increases right-to-left
fig.suptitle("¹H MRSI Representative Spectra — 3 T (drift-corrected)", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "sub01_mrsi_voxel_spectra.png"), dpi=150)
plt.close(fig)
print(f"\n  Representative voxel spectrum saved.")


# ─────────────────────────────────────────────────────────────────────────────
# 10. QuantSummary — tumour ROI vs normal tissue
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("10. QuantSummary — metabolite ratios: tumour vs normal")
print("=" * 60)

# Per-ROI statistics for all ratio maps
roi_stats: dict[str, dict[str, dict[str, float]]] = {}
for roi_label, roi_mask in [("tumour", tumour_mask), ("normal", normal_mask)]:
    roi_stats[roi_label] = {}
    for rname, rmap in ratio_maps.items():
        vals = rmap[roi_mask]
        roi_stats[roi_label][rname] = {
            "mean":   float(vals.mean()),
            "std":    float(vals.std()),
            "median": float(np.median(vals)),
        }

print(f"\n  Metabolite ratio summary (mean ± std):\n")
print(f"  {'Ratio':<10}  {'Tumour':>20}  {'Normal':>20}  {'Ratio T/N':>10}")
print(f"  {'-'*10}  {'-'*20}  {'-'*20}  {'-'*10}")
for rname in ratio_maps:
    t_mean = roi_stats['tumour'][rname]['mean']
    t_std  = roi_stats['tumour'][rname]['std']
    n_mean = roi_stats['normal'][rname]['mean']
    n_std  = roi_stats['normal'][rname]['std']
    t_n    = t_mean / n_mean if n_mean > 0 else float("nan")
    print(f"  {rname:<10}  {t_mean:>8.3f} ± {t_std:.3f}      "
          f"{n_mean:>8.3f} ± {n_std:.3f}    {t_n:>8.2f}×")

# Clinical interpretation
naa_cr_tum = roi_stats["tumour"]["NAA/Cr"]["mean"]
cho_cr_tum = roi_stats["tumour"]["Cho/Cr"]["mean"]
cho_naa    = roi_stats["tumour"].get("Cho/NAA", {}).get("mean", float("nan"))

print(f"\n  Clinical interpretation:")
if cho_cr_tum > 2.0 and naa_cr_tum < 1.6:
    print(f"    Cho/Cr = {cho_cr_tum:.2f} (> 2.0) + NAA/Cr = {naa_cr_tum:.2f} "
          f"(< 1.6):")
    print(f"    HIGH CONCERN for high-grade glioma.  Recommend biopsy / "
          f"advanced MRI (PWI, MRS absolute quantification).")
elif cho_cr_tum > 2.0:
    print(f"    Elevated Cho/Cr ({cho_cr_tum:.2f}) with preserved NAA —")
    print(f"    may indicate active demyelination, radiation necrosis, "
          f"or low-grade glioma.  Correlate with DWI and perfusion.")
elif naa_cr_tum < 1.6:
    print(f"    Reduced NAA/Cr ({naa_cr_tum:.2f}) without Cho elevation —")
    print(f"    suggests neuronal loss (infarct, non-enhancing glioma, "
          f"chronic epilepsy).")
else:
    print(f"    NAA/Cr and Cho/Cr within normal limits — "
          f"metabolically normal or non-specific.")

if not np.isnan(cho_naa) and cho_naa > 2.0:
    print(f"    Cho/NAA = {cho_naa:.2f} (> 2.0) — "
          f"additional marker of tumour infiltration (Howe 2003).")

# Build QuantSummary.  add_mrsi() takes the compute_metabolite_maps()
# output directly: NAA/Cr/Cho/mI/Glx maps ("{M}_map") and their Cr ratios
# ("{M}_Cr_ratio") become {M} and {M}_over_Cr columns.
qs = QuantSummary()
for roi_label, roi_mask in [("tumour", tumour_mask), ("normal", normal_mask)]:
    # Cho/NAA is not Cr-referenced, so it goes in as extra columns
    extra = {
        "Cho_over_NAA_mean": roi_stats[roi_label]["Cho/NAA"]["mean"],
        "Cho_over_NAA_std":  roi_stats[roi_label]["Cho/NAA"]["std"],
    }
    qs.add_mrsi(
        result     = ratio_result,
        roi_mask   = roi_mask,
        subject_id = "sub01",
        session_id = "BL",
        roi_label  = roi_label,
        extra_cols = extra,
    )

qs_csv = qs.write(os.path.join(OUTDIR, "sub01_mrsi_summary.csv"))
print(f"\n  QuantSummary CSV: {qs_csv}")
print(f"\nAll outputs in: {OUTDIR}")
