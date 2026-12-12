"""
Example 21 — Physiological Noise Correction (physiological_noise.py)
=====================================================================
Complete RETROICOR physiological noise removal pipeline: cardiac R-peak
detection, respiratory phase estimation, regressor construction, variance
explained mapping, and HRV / RVT nuisance time-series.

Pipeline stages
---------------
  1.  Load BOLD 4D and physiological traces (cardiac PPG, respiratory bellows)
  2.  Compute cardiac phase per BOLD volume (R-peaks detected internally)
  3.  Compute respiratory phase (Glover 2000 histogram equalisation)
  4.  Build RETROICOR regressor matrix (cardiac order 3, resp order 4)
  5.  Compute HRV (running std of heart rate) and RVT
  6.  Apply RETROICOR to clean BOLD; report variance explained (R²) per voxel
  7.  PhysioRegressors class — build, DataFrame / TSV export, column names
  8.  QC plots: physio traces with detected peaks, regressor matrix heatmap

Physics background
------------------
  RETROICOR (Glover 2000) models physiological noise as a Fourier series
  in the instantaneous cardiac/respiratory phase at each BOLD volume:

      Cardiac:      Σ_{m=1}^{M} [a_m · cos(m·φ_c) + b_m · sin(m·φ_c)]
      Respiratory:  Σ_{n=1}^{N} [c_n · cos(n·φ_r) + d_n · sin(n·φ_r)]

  where φ_c = 2π · (t − t_prev_peak) / (t_next_peak − t_prev_peak) is the
  cardiac phase linearly interpolated between R-peaks, and φ_r is the
  histogram-equalised respiratory phase of Glover 2000 (Eq. 3):

      φ_r(t) = π · CDF(R(t)) · sgn(dR/dt)

  with R(t) the bellows amplitude normalised to [0, 1] and CDF its cumulative
  histogram (100 bins), so φ_r encodes breathing depth as well as direction.
  Both phases are evaluated directly at each volume acquisition time
  t_i = i·TR.

  Glover 2000 also describes cardiac × respiratory interaction terms;
  mri_suite does not build them (only the two main-effect Fourier series).

  Heart Rate Variability (HRV, Chang & Glover 2009):
      Heart rate (bpm) is estimated from successive R–R intervals and the
      regressor is its running standard deviation over a 6-s window.
      HRV reflects low-frequency autonomic fluctuations that can alias into
      the BOLD signal at resting-state frequencies.

  Respiratory Volume per unit Time (RVT, Birn 2006):
      RVT = (peak envelope − trough envelope) × respiratory rate
  RVT modulates arterial CO₂ and drives a global BOLD response.  Birn 2006
  convolves RVT with a respiration response function; mri_suite returns the
  unconvolved RVT, linearly interpolated at the volume times.

Analysis notes
--------------
  - Physio sampling rate should be ≥ 200 Hz (recommended 400 Hz) to accurately
    detect R-peaks; lower rates alias cardiac harmonics into the BOLD signal.
  - mri_suite infers the physio sampling rate from the trace length and the
    scan duration (n_volumes × TR), so each trace must cover exactly the BOLD
    acquisition — trim pre-/post-scan samples first.
  - RETROICOR order: cardiac M = 3, respiratory N = 4 follows Glover 2000;
    the library default is M = N = 2.  Higher orders rarely improve fit but
    increase degrees-of-freedom cost.
  - Inspect the detected R-peaks and respiratory peaks visually before
    computing regressors; missed or false peaks produce corrupted regressors
    that can increase rather than decrease BOLD noise.
  - Variance explained (R²) per voxel should be highest near large vessels
    (brainstem, thalamus) and near the chest wall; low R² throughout suggests
    poor physio recording quality.
  - RETROICOR is complementary to motion scrubbing (FD / DVARS); apply both —
    motion correction first, then physiological noise regression.
  - For acquisitions without physio recordings, use aCompCor (WM + CSF
    principal components) as a fallback; it captures cardiac / respiratory
    variance captured by white-matter signal fluctuations.

Data requirements
-----------------
  - BOLD_4D   : "data/sub01_bold.nii.gz"           — 4D NIfTI, TR = 2 s
  - CARDIAC   : "data/sub01_cardiac_ppg.txt"        — 1-D PPG trace, 400 Hz
  - RESP      : "data/sub01_respiratory.txt"        — 1-D bellows trace, 400 Hz
  - TR_S      : 2.0   — BOLD repetition time (seconds)
  - PHYSIO_SR : 400.0 — physio sampling rate (Hz)
  - OUTDIR    : "./physio/"

Expected outputs
----------------
  - physio/sub01_BL_retroicor_regressors.tsv — regressor matrix (T × n_reg)
  - physio/sub01_BL_clean_bold.nii.gz        — RETROICOR-corrected BOLD
  - physio/sub01_BL_r2_map.nii.gz            — variance explained map
  - physio/sub01_BL_physio_qc.png            — traces + peaks QC figure
  - physio/sub01_BL_regressor_heatmap.png    — regressor correlation heatmap
  - physio/sub01_BL_physio_summary.csv       — QuantSummary CSV
"""

from __future__ import annotations

import logging
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless — no display required
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

from mri_suite.analysis.physiological_noise import (
    # Phase estimation
    cardiac_phase,
    respiratory_phase,
    # Regressor construction
    build_retroicor_regressors,
    # HRV and RVT
    compute_hrv,
    compute_rvt,
    # BOLD cleaning
    apply_retroicor,
    # High-level class
    PhysioRegressors,
)
from mri_suite.clinical.study_summary import QuantSummary
from mri_suite.core.io import save_nifti

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Paths — replace with real files
# ─────────────────────────────────────────────────────────────────────────────

# Resting-state BOLD (4D NIfTI, preprocessed, native space or MNI)
BOLD_4D   = "data/sub01_bold.nii.gz"

# Physiological traces recorded simultaneously with BOLD acquisition
CARDIAC   = "data/sub01_cardiac_ppg.txt"    # 1-D PPG trace at PHYSIO_SR Hz
RESP      = "data/sub01_respiratory.txt"    # 1-D bellows trace at PHYSIO_SR Hz

TR_S      = 2.0     # BOLD repetition time (seconds)
PHYSIO_SR = 400.0   # physio sampling rate (Hz) — used here for QC / plotting

# RETROICOR regressor orders (Glover 2000 recommends cardiac M=3, resp N=4)
CARDIAC_ORDER = 3
RESP_ORDER    = 4

OUTDIR      = "./physio/"
SUBJECT_ID  = "sub01"
SESSION_ID  = "BL"

os.makedirs(OUTDIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load BOLD 4D and physiological traces
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. Load BOLD and physiological traces")
print("=" * 60)

import ants

bold_img = ants.image_read(BOLD_4D)
bold_arr = bold_img.numpy().astype(np.float32)   # (x, y, z, T)
n_vols   = bold_arr.shape[3]

# Load physio traces — plain text, one sample per line
cardiac_trace = np.loadtxt(CARDIAC, dtype=np.float64)   # (N_physio,)
resp_trace    = np.loadtxt(RESP,    dtype=np.float64)   # (N_physio,)

# Expected physio samples for the scan duration
expected_samples = int(n_vols * TR_S * PHYSIO_SR)

print(f"\n  BOLD shape:           {bold_arr.shape}")
print(f"  TR:                   {TR_S} s")
print(f"  Volumes (T):          {n_vols}")
print(f"  Physio SR:            {PHYSIO_SR} Hz")
print(f"  Cardiac trace length: {len(cardiac_trace)} samples  "
      f"(expected ≈ {expected_samples})")
print(f"  Resp trace length:    {len(resp_trace)} samples")

# The library infers the physio sampling rate as len(trace) / (n_vols × TR),
# so the traces must span exactly the BOLD acquisition.  Here we assume the
# recording starts at the first volume and drop any trailing samples.
if len(cardiac_trace) > expected_samples or len(resp_trace) > expected_samples:
    print(f"  Trimming traces to the scan duration ({expected_samples} samples)")
    cardiac_trace = cardiac_trace[:expected_samples]
    resp_trace    = resp_trace[:expected_samples]

print(f"  Cardiac range:        {cardiac_trace.min():.0f} – "
      f"{cardiac_trace.max():.0f}  a.u.")
print(f"  Resp range:           {resp_trace.min():.3f} – "
      f"{resp_trace.max():.3f}  a.u.")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  R-peak detection and cardiac phase per BOLD volume
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. R-peak detection and cardiac phase")
print("=" * 60)

# cardiac_phase detects R-peaks in the PPG trace (scipy find_peaks: height
# above the trace mean, ≥ 400 ms apart) and builds the cardiac phase by
# linear interpolation between adjacent R-peaks:
#
#   φ_c(t) = 2π · (t − t_R_prev) / (t_R_next − t_R_prev)
#
# The phase is evaluated analytically at each volume acquisition time
# t_i = i·TR (no sawtooth resampling, which would smear the 2π wrap) and
# returned as one value in radians [0, 2π) per volume.  Volumes before the
# first / after the last R-peak extrapolate with the first / last RR interval.

card_phase = cardiac_phase(cardiac_trace, tr_s=TR_S, n_volumes=n_vols)  # (T,)

# cardiac_phase returns only the phase.  For QC we repeat the same peak
# detection here to get the R-peak positions and the heart rate.
fs_eff = len(cardiac_trace) / (n_vols * TR_S)          # rate the library infers
r_peak_idx, _ = find_peaks(cardiac_trace,
                           height=cardiac_trace.mean(),
                           distance=max(int(0.4 * fs_eff), 1))
rr_s       = np.diff(r_peak_idx) / fs_eff
heart_rate = 60.0 / rr_s                                # beat-to-beat HR (bpm)

mean_hr = heart_rate.mean()
print(f"\n  R-peaks detected:   {len(r_peak_idx)}")
print(f"  Mean heart rate:    {mean_hr:.1f} bpm  "
      f"(expected 50–100 bpm at rest)")
print(f"  HR range:           {heart_rate.min():.1f} – {heart_rate.max():.1f} bpm")
print(f"  Cardiac phase range: {card_phase.min():.3f} – {card_phase.max():.3f} rad")

# Warn on implausible HR (motion artefact or poor contact)
if mean_hr < 40 or mean_hr > 120:
    print(f"  WARNING: mean HR {mean_hr:.1f} bpm outside plausible resting range.")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Respiratory phase (Glover 2000 histogram equalisation)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. Respiratory phase — Glover histogram equalisation")
print("=" * 60)

# The default method="glover" follows Glover 2000 (Eq. 3): the bellows
# amplitude R(t) is normalised to [0, 1] and histogram-equalised over
# n_bins = 100 bins, and the sign comes from a ~1 s smoothed derivative:
#
#   φ_r(t) = π · CDF(R(t)) · sgn(dR/dt)        (returned mod 2π)
#
# φ_r ≈ 0 at end-expiration and ±π at peak inspiration, so inhalation maps
# to (0, π) and exhalation to (π, 2π).  Unlike a pure timing phase it also
# encodes breathing depth: a shallow breath never reaches ±π.  No bandpass
# filter is applied, so filter a noisy bellows trace (e.g. 0.05–0.5 Hz)
# before this step.
#
# method="hilbert" (angle of the analytic signal of the demeaned trace) is
# available as an alternative purely timing-based phase estimate.

resp_phase = respiratory_phase(resp_trace, tr_s=TR_S, n_volumes=n_vols,
                               method="glover", n_bins=100)            # (T,)
resp_phase_hilbert = respiratory_phase(resp_trace, tr_s=TR_S,
                                       n_volumes=n_vols, method="hilbert")

# respiratory_phase returns only the phase.  For QC, estimate the breathing
# rate from breath peaks (≥ 1.5 s apart, i.e. ≤ 40 breaths/min).
resp_peaks, _ = find_peaks(resp_trace - resp_trace.mean(),
                           distance=max(int(1.5 * fs_eff), 1))
resp_rate = fs_eff / np.diff(resp_peaks)                # breath-to-breath (Hz)

print(f"\n  Respiratory phase range:  {resp_phase.min():.3f} – "
      f"{resp_phase.max():.3f} rad  (Glover)")
print(f"  Hilbert phase range:      {resp_phase_hilbert.min():.3f} – "
      f"{resp_phase_hilbert.max():.3f} rad")
# Circular correlation-like agreement between the two estimates
agree = np.abs(np.mean(np.exp(1j * (resp_phase - resp_phase_hilbert))))
print(f"  Glover vs Hilbert phase agreement |⟨e^iΔφ⟩|: {agree:.3f}  "
      f"(1 = constant offset only)")
print(f"  Mean resp rate:           {resp_rate.mean():.3f} Hz  "
      f"({resp_rate.mean()*60:.1f} breaths/min)")
print(f"  Resp rate range:          {resp_rate.min():.3f} – "
      f"{resp_rate.max():.3f} Hz")
print(f"  (Normal resting breathing: 0.15–0.35 Hz / 9–21 breaths/min)")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Build RETROICOR regressor matrix
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. Build RETROICOR regressor matrix")
print("=" * 60)

# build_retroicor_regressors works from the raw traces (it computes both
# phases internally) and constructs the Fourier series regressors:
#
#   For cardiac order M: 2M regressors  [cos(m·φ_c), sin(m·φ_c)] for m=1…M
#   For resp order N:    2N regressors  [cos(n·φ_r), sin(n·φ_r)] for n=1…N
#
# With M=3, N=4: 6 cardiac + 8 resp = 14 regressors (no interaction terms).

retro_matrix = build_retroicor_regressors(
    cardiac_trace,
    resp_trace,
    tr_s          = TR_S,
    n_volumes     = n_vols,
    cardiac_order = CARDIAC_ORDER,
    resp_order    = RESP_ORDER,
)                                                       # (T, n_reg)

# Column names in the same order (and naming) PhysioRegressors uses
retro_columns = ([f"cardiac_{f}{m}" for m in range(1, CARDIAC_ORDER + 1)
                  for f in ("cos", "sin")] +
                 [f"resp_{f}{m}" for m in range(1, RESP_ORDER + 1)
                  for f in ("cos", "sin")])
n_reg = retro_matrix.shape[1]

print(f"\n  Regressor matrix shape: {retro_matrix.shape}")
print(f"  Number of regressors:   {n_reg}")
print(f"  Columns: {retro_columns}")
print(f"\n  Cardiac regressors: {CARDIAC_ORDER * 2}  "
      f"(M={CARDIAC_ORDER}, cos+sin for each harmonic)")
print(f"  Resp regressors:    {RESP_ORDER * 2}  "
      f"(N={RESP_ORDER}, cos+sin for each harmonic)")

# Check regressor collinearity (max |r| between pairs, excluding self)
corr_matrix = np.corrcoef(retro_matrix.T)
np.fill_diagonal(corr_matrix, 0)
max_cross_r = np.nanmax(np.abs(corr_matrix))
print(f"\n  Max cross-regressor |r|: {max_cross_r:.3f}  "
      f"(< 0.5 acceptable; > 0.8 suggests redundancy)")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Compute HRV and RVT
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. HRV and RVT computation")
print("=" * 60)

# HRV: heart rate (bpm) from successive R–R intervals, then its running
# standard deviation within a sliding window (default 6 s; Chang & Glover
# 2009), linearly interpolated at each volume acquisition time.  HRV reflects autonomic
# modulation of cardiac pace and is used as a nuisance regressor.

hrv_series = compute_hrv(cardiac_trace, tr_s=TR_S, n_volumes=n_vols,
                         window_s=6.0)                  # (T,) bpm

print(f"\n  HRV (running HR std) — mean ± std: "
      f"{hrv_series.mean():.2f} ± {hrv_series.std():.2f} bpm")

# RVT: Respiratory Volume per unit Time = amplitude envelope × rate.
# compute_rvt returns the raw (unconvolved) RVT, linearly interpolated at
# the volume times; convolving
# with a respiration response function (Birn 2006) is not done here.

rvt_series = compute_rvt(resp_trace, tr_s=TR_S, n_volumes=n_vols)  # (T,)

print(f"\n  RVT — mean ± std: "
      f"{rvt_series.mean():.3f} ± {rvt_series.std():.3f}  a.u.")
print(f"  (RVT variance explains ~3–8% of whole-brain BOLD variance; "
      f"Birn 2006)")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Apply RETROICOR and report variance explained (R²)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. Apply RETROICOR — variance explained per voxel")
print("=" * 60)

# apply_retroicor builds the RETROICOR regressors (plus HRV and RVT columns)
# from the raw traces, fits them with an intercept to each voxel time series
# via OLS and returns the residuals.
# R² per voxel reports the fraction of BOLD variance accounted for by
# physio noise; this forms a useful QC map.
#
# BOLD voxels with R² > 0.3 typically lie in large vessels (internal carotid,
# superior sagittal sinus) or regions adjacent to pulsating arteries.

# Brain mask (voxels with non-trivial mean signal)
bold_mean  = bold_arr.mean(axis=3)
brain_mask = bold_mean > bold_arr.mean() * 0.1

retroicor_out = apply_retroicor(
    bold_arr,
    cardiac_trace,
    resp_trace,
    tr_s          = TR_S,
    cardiac_order = CARDIAC_ORDER,
    resp_order    = RESP_ORDER,
    include_hrv   = True,
    include_rvt   = True,
    mask          = brain_mask,
)

# The model includes an intercept, so 'bold_cleaned' is mean-free inside the
# mask.  Add the voxel mean back for tSNR and for the saved image.
clean_bold = retroicor_out["bold_cleaned"]               # (x, y, z, T) float32
clean_bold[brain_mask] += bold_mean[brain_mask][:, None]
r2_map     = retroicor_out["r2_map"]                     # (x, y, z)
full_regs  = retroicor_out["regressors"]                 # (T, n_reg + 2)
print(f"\n  Regressors used: {full_regs.shape[1]} "
      f"({n_reg} RETROICOR + HRV + RVT)")

r2_brain   = r2_map[brain_mask]

print(f"\n  Clean BOLD shape: {clean_bold.shape}")
print(f"  R² summary (brain voxels, N={brain_mask.sum()}):")
print(f"    Mean R²:   {r2_brain.mean():.3f}")
print(f"    Median R²: {np.median(r2_brain):.3f}")
print(f"    Max R²:    {r2_brain.max():.3f}")
print(f"    Voxels R² > 0.20: {(r2_brain > 0.20).sum():5d}  "
      f"(likely large vessels)")
print(f"    Voxels R² > 0.10: {(r2_brain > 0.10).sum():5d}  "
      f"(pial / CSF pulsation)")

# tSNR improvement after physio noise removal
tsnr_before = (bold_mean /
               (bold_arr.std(axis=3) + 1e-6))[brain_mask]
tsnr_after  = (clean_bold.mean(axis=3) /
               (clean_bold.std(axis=3) + 1e-6))[brain_mask]
tsnr_gain   = (tsnr_after - tsnr_before) / (tsnr_before + 1e-6) * 100

print(f"\n  tSNR improvement after RETROICOR:")
print(f"    tSNR before: {tsnr_before.mean():.1f}")
print(f"    tSNR after:  {tsnr_after.mean():.1f}")
print(f"    Median gain: {np.median(tsnr_gain):+.1f}%  "
      f"(positive = improvement)")

clean_path = save_nifti(clean_bold, os.path.join(
    OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_clean_bold.nii.gz"), reference=BOLD_4D)
r2_path = save_nifti(r2_map, os.path.join(
    OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_r2_map.nii.gz"), reference=BOLD_4D)
print(f"\n  Clean BOLD saved: {clean_path}")
print(f"  R² map saved:     {r2_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  PhysioRegressors class — build, DataFrame export, column names
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. PhysioRegressors class — DataFrame export")
print("=" * 60)

# PhysioRegressors provides a tidy API: give it the raw traces, call build()
# once to compute all regressors, then export to a pandas DataFrame (and from
# there to a BIDS-style TSV).

physio_regs = PhysioRegressors(cardiac_trace, resp_trace,
                               tr_s=TR_S, n_volumes=n_vols)
physio_regs.build(
    cardiac_order = CARDIAC_ORDER,
    resp_order    = RESP_ORDER,
    include_hrv   = True,
    include_rvt   = True,
)

print(f"\n  PhysioRegressors column names ({physio_regs.n_regressors}):")
for col in physio_regs.column_names_:
    print(f"    {col}")

# DataFrame representation for downstream modelling
df = physio_regs.to_dataframe()
print(f"\n  DataFrame shape: {df.shape}  (rows=volumes, cols=regressors)")
print(f"  DataFrame head:\n{df.head(3).to_string()}")

# Export to TSV (BIDS-compatible physio regressors file)
tsv_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_retroicor_regressors.tsv")
df.to_csv(tsv_path, sep="\t", index=False)
print(f"\n  Regressors TSV saved: {tsv_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  QC plots — physio traces with peaks + regressor heatmap
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. QC plots")
print("=" * 60)

# ── Plot 1: cardiac and respiratory traces with detected events ──────────────
t_physio = np.arange(len(cardiac_trace)) / fs_eff     # time axis in seconds

fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=False)

# Cardiac PPG with R-peak markers
t_cardiac_window = min(30.0, t_physio[-1])  # show first 30 s
n_samples_window = int(t_cardiac_window * fs_eff)
ax = axes[0]
ax.plot(t_physio[:n_samples_window],
        cardiac_trace[:n_samples_window],
        lw=0.8, color="steelblue", label="PPG")
peaks_in_window = r_peak_idx[r_peak_idx < n_samples_window]
ax.scatter(peaks_in_window / fs_eff,
           cardiac_trace[peaks_in_window],
           color="red", s=20, zorder=5, label="R-peaks")
ax.set_ylabel("PPG (a.u.)")
ax.set_title(f"{SUBJECT_ID} — Cardiac PPG trace (first {t_cardiac_window:.0f} s)")
ax.legend(fontsize=8)

# Respiratory bellows
ax = axes[1]
ax.plot(t_physio[:n_samples_window],
        resp_trace[:n_samples_window],
        lw=0.8, color="coral", label="Bellows")
ax.set_ylabel("Resp (a.u.)")
ax.set_title("Respiratory bellows trace")
ax.legend(fontsize=8)

# RETROICOR regressor matrix (first 6 regressors over all volumes)
t_bold = np.arange(n_vols) * TR_S
ax = axes[2]
for col_i, col_name in enumerate(retro_columns[:6]):
    ax.plot(t_bold, retro_matrix[:, col_i],
            lw=0.7, label=col_name, alpha=0.8)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Regressor value")
ax.set_title("RETROICOR regressors (first 6 — cardiac harmonics)")
ax.legend(fontsize=7, ncol=3)

fig.tight_layout()
qc_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_physio_qc.png")
fig.savefig(qc_path, dpi=150)
plt.close(fig)
print(f"\n  Physio QC figure saved: {qc_path}")

# ── Plot 2: regressor correlation heatmap ────────────────────────────────────
corr_full = np.corrcoef(retro_matrix.T)

fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(corr_full, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
ax.set_xticks(range(n_reg))
ax.set_xticklabels(retro_columns, rotation=75, ha="right", fontsize=7)
ax.set_yticks(range(n_reg))
ax.set_yticklabels(retro_columns, fontsize=7)
ax.set_title(f"{SUBJECT_ID} — RETROICOR regressor correlation matrix")
fig.colorbar(im, ax=ax, label="Pearson r")
fig.tight_layout()
heatmap_path = os.path.join(OUTDIR,
                            f"{SUBJECT_ID}_{SESSION_ID}_regressor_heatmap.png")
fig.savefig(heatmap_path, dpi=150)
plt.close(fig)
print(f"  Regressor heatmap saved: {heatmap_path}")

# ── QuantSummary ─────────────────────────────────────────────────────────────
qs = QuantSummary()
qs.add_maps(
    maps = {"R2_physio": r2_map},
    roi_mask   = brain_mask,
    subject_id = SUBJECT_ID,
    session_id = SESSION_ID,
    roi_label  = "brain",
    extra_cols = {
        "mean_hr_bpm":      float(heart_rate.mean()),
        "mean_resp_hz":     float(resp_rate.mean()),
        "hrv_mean_bpm":     float(hrv_series.mean()),
        "rvt_mean":         float(rvt_series.mean()),
        "n_r_peaks":        int(len(r_peak_idx)),
        "n_retroicor_regs": int(n_reg),
        "median_r2_brain":  float(np.median(r2_brain)),
        "median_tsnr_gain_pct": float(np.median(tsnr_gain)),
    },
)

print(repr(qs))
qs_csv = qs.write(os.path.join(OUTDIR,
                               f"{SUBJECT_ID}_{SESSION_ID}_physio_summary.csv"))
print(f"\n  QuantSummary CSV: {qs_csv}")
print(f"\nAll outputs in: {OUTDIR}")
