"""
Example 05 — ASL, MT, and MRS (asl_mapping.py, mt_mapping.py, mrs_mapping.py)
==============================================================================
Three specialty quantitative modules covering perfusion, magnetisation
transfer, and spectroscopy.

Pipeline stages
---------------
  ASL
  1.  pCASL or PASL: compute label-control difference image ΔM.
  2.  Single-PLD: solve the Buxton general kinetic model for CBF.
  3.  Multi-TI: jointly fit CBF + arterial transit time (ATT).
  4.  Write CBF maps (mL/100 g/min) and ATT maps (ms) to OUTDIR.

  MT
  5.  Load on-resonance and off-resonance saturation images.
  6.  Compute MTR = (M0 − Msat) / M0 per voxel; write MTR map.
  7.  qMT option: two-pool model fit → forward rate kf, bound pool
       fraction (BPF), T2r, T1f.

  MRS
  8.  Load DICOM / raw FID + acquisition sidecar; apodize and zero-fill.
  9.  Fit spectral peaks (Voigt line shape) → area, FWHM, ppm offset.
  10. Compute metabolite ratios (NAA/Cr, Cho/Cr, mI/Cr) and absolute
       concentrations via water-reference normalisation.

Physics background
------------------
  ASL — Buxton general kinetic model (Buxton 1998, MRM 40:383):
    ΔM(t) = 2 M0b · α · (f / λ) · ∫₀ᵗ r(τ) · m(τ) · exp(−R1a(t−τ)) dτ
  where α = labelling efficiency (0.85 for pCASL), f = CBF (mL/g/s),
  λ = blood-brain partition coefficient (≈ 0.9 mL/g), R1a = 1/T1b.
  For single-PLD pCASL the expression simplifies to a closed-form CBF
  estimate requiring only ΔM, M0, PLD, label duration τ, T1b, and α.

  MT — magnetisation transfer ratio:
    MTR = (M0 − Msat) / M0    [percent units]
  arises from dipolar coupling between free-water protons and semi-solid
  macromolecular protons.  Reduced MTR reflects myelin loss (MS, trauma)
  or protein denaturation.  The two-pool model (Henkelman 1993, MRM 29:759)
  separates bound pool fraction (BPF) from the exchange rate kf.

  MRS — in-vivo ¹H spectrum principal resonances at 3T:
    NAA  2.02 ppm — neuronal / axonal marker
    Cr   3.03 ppm — energy metabolism reference
    Cho  3.22 ppm — membrane turnover
    mI   3.56 ppm — glial marker / osmolyte
  Peaks are fitted with a Voigt line shape (Lorentzian × Gaussian).
  Absolute quantification uses an internal water reference corrected for
  tissue-water T1 and T2 relaxation (Gasparovic 2006, MRM 55:1219).

Analysis notes
--------------
  - For pCASL use PLD = 1.8 s in young adults; increase to 2.0 s in elderly
    or stroke patients (Alsop 2015 consensus, MRM 73:102).
  - Average ≥ 20 label-control pairs for reliable CBF maps; ≥ 40 pairs for
    voxel-wise statistical analysis (temporal SNR ≈ 1 % of M0).
  - MTR is sensitive to MT pulse parameters (offset frequency, B1 amplitude,
    pulse shape); always report these alongside MTR values for reproducibility.
  - For MRS, report linewidth (FWHM < 8 Hz at 3T), residual water fraction,
    and Cramér-Rao lower bounds (CRLB < 20 % is acceptable for NAA/Cr/Cho).
  - Water-reference absolute quantification requires tissue water content;
    use the T1w/T2w ratio or published species-specific normative values.
"""

import logging
import os

import numpy as np
import matplotlib.pyplot as plt

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# =============================================================================
# PART A — ASL: Arterial Spin Labeling (CBF mapping)
# =============================================================================

from mri_suite.mapping.perfusion.asl_mapping import calculate_cbf

print("=" * 60)
print("PART A — ASL Cerebral Blood Flow Mapping")
print("=" * 60)

# ── A1. Single-PLD pCASL (most common clinical protocol) ─────────────────────
# pCASL labels blood magnetically, then images after a post-label delay (PLD).
# The label-control difference ΔM is proportional to CBF.
#
# Standard clinical parameters (Alsop 2015 consensus):
#   PLD  = 1.8 s  (brain; use 2.0 s for elderly / stroke)
#   τ    = 1.8 s  (label duration)
#   T1b  = 1.65 s (blood T1 at 3T)
#   α    = 0.85   (labelling efficiency for pCASL)

out_pcasl = calculate_cbf(
    "data/sub01_pCASL_deltaM.nii.gz",   # 3-D or 4-D ΔM image
    model      = "pcasl",
    acq_params = {
        "pld_s":    1.8,
        "tau_s":    1.8,
        "m0_image": "data/sub01_M0.nii.gz",   # proton density reference
        "t1b_s":    1.65,    # blood T1 (s)
        "alpha":    0.85,    # labelling efficiency
        "lambda_":  0.9,     # blood-brain partition coefficient (mL/g)
    },
    outdir  = "./asl/",
    cbf_max = 200.0,   # physiological upper clip (mL/100g/min)
)

print(f"\npCASL CBF:")
print(f"  Mean: {out_pcasl['cbf'][out_pcasl['cbf']>0].mean():.1f} mL/100g/min")
print(f"  GM expected: ~60–80, WM expected: ~25–35 mL/100g/min")


# ── A2. Multi-TI pCASL (simultaneous CBF + ATT mapping) ─────────────────────
# Acquiring at multiple inflow times allows simultaneous estimation of CBF
# and arterial transit time (ATT).  ATT varies with age and vascular disease.
#
# Typical scheme: TI = 0.5, 1.0, 1.5, 2.0, 2.5, 3.0 s
# Each TI should have enough averages for adequate SNR (typically 10–20 repeats).

out_multi = calculate_cbf(
    "data/sub01_ASL_multiTI.nii.gz",    # 4-D image; 4th dim = TI volumes
    model      = "multi",
    acq_params = {
        "ti_s":     [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
        "tau_s":    1.8,
        "m0_image": "data/sub01_M0.nii.gz",
    },
    outdir  = "./asl/",
)

print(f"\nMulti-TI ASL:")
print(f"  CBF mean: {out_multi['cbf'][out_multi['cbf']>0].mean():.1f} mL/100g/min")
print(f"  ATT mean: {out_multi['att'][out_multi['att']>0].mean():.2f} s")
print(f"  Expected ATT: ~0.9–1.4 s in brain at 3T")


# ── A3. PASL (PICORE/Q2TIPS) ─────────────────────────────────────────────────
# Pulsed ASL labels a slab of blood proximal to the imaging slice.
# Higher labelling efficiency (α=0.98) but smaller labelled volume than pCASL.

out_pasl = calculate_cbf(
    "data/sub01_PASL_deltaM.nii.gz",
    model      = "pasl",
    acq_params = {
        "pld_s":    0.7,     # shorter PLD for PASL
        "tau_s":    0.8,     # label duration (ms slab thickness / blood velocity)
        "m0_image": "data/sub01_M0.nii.gz",
        "alpha":    0.98,    # higher efficiency for PASL
    },
    outdir = "./asl/",
)
print(f"\nPASL CBF mean: {out_pasl['cbf'][out_pasl['cbf']>0].mean():.1f} mL/100g/min")


# ── A4. Perfusion visualisation ───────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
z = out_pcasl["cbf"].shape[2] // 2
for ax, (arr, title, clim) in zip(axes, [
    (out_pcasl["cbf"], "pCASL CBF\n(mL/100g/min)", (0, 100)),
    (out_multi["cbf"], "Multi-TI CBF\n(mL/100g/min)", (0, 100)),
    (out_multi["att"], "Multi-TI ATT\n(s)", (0.5, 2.5)),
]):
    im = ax.imshow(arr[:, :, z].T, cmap="hot", origin="lower",
                   vmin=clim[0], vmax=clim[1])
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig("./asl/cbf_maps.png", dpi=150)
plt.close(fig)


# =============================================================================
# PART B — Magnetisation Transfer (mt_mapping.py)
# =============================================================================

from mri_suite.mapping.exchange.mt_mapping import calculate_mtr, calculate_ihmtr, calculate_qmt

print("\n" + "=" * 60)
print("PART B — Magnetisation Transfer")
print("=" * 60)


# ── B1. Simple MTR ───────────────────────────────────────────────────────────
# MT Ratio = (M0 - Msat) / M0 × 100 %
# Provides semi-quantitative myelin sensitivity.
# Normal WM: MTR ≈ 40–50%, GM ≈ 30–40%, CSF ≈ 0%.

out_mtr = calculate_mtr(
    mt_on   = "data/sub01_MT_on.nii.gz",    # MT-saturated image
    mt_off  = "data/sub01_MT_off.nii.gz",   # unsaturated reference (M0)
    outdir  = "./mt/",
)

print(f"\nMTR statistics:")
print(f"  Mean: {out_mtr['mtr'][out_mtr['mtr']>0].mean():.1f} %")


# ── B2. ihMTR (myelin-specific) ──────────────────────────────────────────────
# Dual-frequency irradiation isolates dipolar-coupled protons in myelin lipids.
# ihMTR is more specific to myelin than simple MTR.
# Requires single-frequency MT+ and MT-, dual-frequency MT±, and unsaturated M0.

out_ihmtr = calculate_ihmtr(
    mt_pos  = "data/sub01_MT_pos.nii.gz",   # single frequency, +offset
    mt_neg  = "data/sub01_MT_neg.nii.gz",   # single frequency, −offset
    mt_dual = "data/sub01_MT_dual.nii.gz",  # dual frequency, ±offset
    mt_off  = "data/sub01_MT_off.nii.gz",
    outdir  = "./mt/",
)
print(f"  ihMTR mean: {out_ihmtr['ihmtr'][out_ihmtr['ihmtr']>0].mean():.1f} %")


# ── B3. Quantitative MT (two-pool model) ─────────────────────────────────────
# Fits the Ramani/Sled two-pool model to a Z-spectrum.
# Key output: F = bound pool fraction (proportional to myelin content).
# Normal WM: F ≈ 0.10–0.15.  MS lesions: F ≈ 0.05–0.08.
#
# Requires: Z-spectrum at multiple frequency offsets (typically 7–15 offsets).
# Offsets should span both near-water (1–5 ppm) and far (>100 ppm for M0 ref).

offsets_ppm = [1, 2, 5, 10, 20, 50, 1000]   # ppm from water (1000 ppm ≈ M0)
B0_Hz       = 3.0 * 42.577e6                  # 3T Larmor frequency (Hz)

out_qmt = calculate_qmt(
    zspec_image  = "data/sub01_Zspec.nii.gz",  # 4-D: (x,y,z, N_offsets)
    offsets_ppm  = offsets_ppm,
    b0_hz        = B0_Hz,
    acq_params   = {
        "w1_hz":   500.0,    # B1 amplitude (Hz)
        "T1obs_s": 1.0,      # fixed observed T1 (s)
    },
    outdir = "./mt/",
)

print(f"\nqMT results (two-pool model):")
print(f"  Bound pool fraction F: {out_qmt['F'][out_qmt['F']>0].mean():.3f}")
print(f"  Exchange rate kf:      {out_qmt['kf'][out_qmt['kf']>0].mean():.1f} s⁻¹")
print(f"  Bound pool T2f:        {out_qmt['T2f'][out_qmt['T2f']>0].mean()*1e6:.0f} µs")


# =============================================================================
# PART C — MR Spectroscopy (mrs_mapping.py)
# =============================================================================

from mri_suite.mapping.spectroscopy.mrs_mapping import load_mrs_fid, fit_mrs_spectrum, build_basis_matrix

print("\n" + "=" * 60)
print("PART C — MR Spectroscopy")
print("=" * 60)


# ── C1. Load FID from scanner file ────────────────────────────────────────────
# Supported formats: .rda (Siemens), NIfTI-MRS, .npy (numpy array)

fid, header = load_mrs_fid("data/sub01_voxel.rda")
print(f"\nFID loaded: {len(fid)} points, sw={header.get('sw_hz', 'unknown')} Hz")


# ── C2. Fit with default brain basis set ─────────────────────────────────────
# Default metabolites: NAA, Cr, Cho, mI, Glx, Lac
# Fitting: NNLS for metabolite amplitudes + polynomial baseline

result_mrs = fit_mrs_spectrum(
    fid,
    header      = header,
    ppm_range   = (0.5, 4.2),    # fitting window (exclude water at 4.7 ppm)
    lw_hz       = 5.0,           # assumed Lorentzian linewidth for basis
    n_baseline  = 3,             # polynomial baseline order
    apodization = 5.0,           # exponential apodization (Hz) before FFT
)

print("\nMRS concentrations (relative units):")
for met, conc in result_mrs["concentrations"].items():
    print(f"  {met:8s}: {conc:.3f}")

print("\nClinical ratios:")
for ratio, val in result_mrs["ratios"].items():
    ref = {"NAA/Cr": (1.5, 2.5), "Cho/Cr": (0.6, 1.0), "NAA/Cho": (1.2, 2.5)}
    note = f"  [normal: {ref[ratio][0]:.1f}–{ref[ratio][1]:.1f}]" if ratio in ref else ""
    print(f"  {ratio:12s}: {val:.3f}{note}")

print(f"\nSNR: {result_mrs['snr']:.1f}")
print(f"Linewidth (NAA): {result_mrs['lw_hz_fitted']:.1f} Hz")


# ── C3. Custom basis set ──────────────────────────────────────────────────────
# You can provide your own basis spectra, e.g. from quantum mechanics simulation
# (GAMMA, VESPA) or from measured phantom FIDs.

custom_metabolites = {
    "NAA":  [(2.01, 1.0), (2.49, 0.1)],   # (ppm, relative_amplitude) pairs
    "Cr":   [(3.03, 1.0), (3.93, 0.6)],
    "Cho":  [(3.20, 1.0)],
    "GABA": [(1.89, 0.8), (2.28, 0.6), (3.01, 0.4)],  # GABA editing required
}
sw_hz = float(header.get("sw_hz", 2000.0))

# Build ppm axis from header
N      = len(fid)
sf_hz  = header.get("B0_T", 3.0) * 42.577e6
freq   = np.fft.fftshift(np.fft.fftfreq(N, 1.0/sw_hz))
ppm    = freq / sf_hz * 1e6 + 4.7
in_win = (ppm >= 0.5) & (ppm <= 4.2)

custom_basis, custom_names = build_basis_matrix(
    ppm_axis    = ppm[in_win],
    metabolites = custom_metabolites,
    lw_hz       = 5.0,
    sw_hz       = sw_hz,
)
print(f"\nCustom basis: {custom_names}, shape={custom_basis.shape}")


# ── C4. Spectrum plot ─────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(result_mrs["ppm_axis"], result_mrs["spectrum"], "k-",
        lw=1, label="Measured")
ax.plot(result_mrs["ppm_axis"], result_mrs["fitted"],   "r-",
        lw=2, label="LCModel fit", alpha=0.8)
ax.plot(result_mrs["ppm_axis"], result_mrs["residual"],
        "b-", lw=1, alpha=0.5, label="Residual")

# Label peaks
for met, ppm_peaks in {"NAA": [(2.01, "NAA")], "Cr": [(3.03, "Cr")],
                        "Cho": [(3.20, "Cho")], "mI": [(3.55, "mI")]}.items():
    for ppm_val, label in ppm_peaks:
        ax.axvline(ppm_val, color="gray", lw=0.5, ls="--", alpha=0.5)
        ax.text(ppm_val, ax.get_ylim()[1]*0.9, label, ha="center",
                fontsize=8, color="gray")

ax.invert_xaxis()   # MRS convention: ppm decreases left to right
ax.set_xlabel("Chemical Shift (ppm)")
ax.set_ylabel("Signal (a.u.)")
ax.set_title("MRS Spectrum — LCModel Fit")
ax.legend()
fig.tight_layout()
os.makedirs("./mrs/", exist_ok=True)
fig.savefig("./mrs/spectrum_fit.png", dpi=150)
plt.close(fig)

print("\nAll ASL, MT, and MRS outputs written.")
