"""
Example 21 — Physiological Noise Correction (physiological_noise.py)
=====================================================================
Complete RETROICOR physiological noise removal pipeline: cardiac R-peak
detection, respiratory phase estimation, regressor construction, variance
explained mapping, and HRV / RVT nuisance time-series.

Pipeline stages
---------------
  1.  Load BOLD 4D and physiological traces (cardiac PPG, respiratory bellows)
  2.  Detect R-peaks from PPG; compute cardiac phase per BOLD volume
  3.  Compute respiratory phase via Hilbert transform
  4.  Build RETROICOR regressor matrix (cardiac order 3, resp order 4)
  5.  Compute HRV (rolling std of heart rate) and RVT
  6.  Apply RETROICOR to clean BOLD; report variance explained (R²) per voxel
  7.  PhysioRegressors class — build, DataFrame export, column names
  8.  QC plots: physio traces with detected peaks, regressor matrix heatmap

Physics background
------------------
  RETROICOR (Glover 2000) models physiological noise as a Fourier series
  in the instantaneous cardiac/respiratory phase at each BOLD volume:

      Cardiac:      Σ_{m=1}^{M} [a_m · cos(m·φ_c) + b_m · sin(m·φ_c)]
      Respiratory:  Σ_{n=1}^{N} [c_n · cos(n·φ_r) + d_n · sin(n·φ_r)]

  where φ_c = 2π · (t − t_prev_peak) / (t_next_peak − t_prev_peak) is the
  cardiac phase linearly interpolated between R-peaks, and φ_r is obtained via
  the angle of the Hilbert transform of the respiratory trace.

  Including interaction terms (cardiac × respiratory, order 1) captures
  coupled physiological modulation.

  Heart Rate Variability (HRV):
      HRV (SDNN) = standard deviation of successive R–R intervals.
      Rolling HRV reflects low-frequency autonomic fluctuations that can
      alias into the BOLD signal at resting-state frequencies.

  Respiratory Volume per unit Time (RVT):
      RVT = (peak_resp − trough_resp) / respiratory_period
  RVT modulates arterial CO₂ and drives a global BOLD response; including
  RVT convolved with an impulse response function (IRF) removes this global
  confound (Birn 2006).

Analysis notes
--------------
  - Physio sampling rate should be ≥ 200 Hz (recommended 400 Hz) to accurately
    detect R-peaks; lower rates alias cardiac harmonics into the BOLD signal.
  - RETROICOR order: cardiac M = 3, respiratory N = 4, interaction = 1 is the
    standard (Glover 2000); higher orders rarely improve fit but increase
    degrees-of-freedom cost.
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
  - physio/sub01_retroicor_regressors.tsv   — regressor matrix (T × n_reg)
  - physio/sub01_clean_bold.nii.gz          — RETROICOR-corrected BOLD
  - physio/sub01_r2_map.nii.gz             — variance explained map
  - physio/sub01_physio_qc.png             — traces + peaks QC figure
  - physio/sub01_regressor_heatmap.png     — regressor correlation heatmap
  - physio/sub01_physio_summary.csv        — QuantSummary CSV
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless — no display required
import matplotlib.pyplot as plt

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

# ─────────────────────────────────────────────────────────────────────────────
# Paths — replace with real files
# ─────────────────────────────────────────────────────────────────────────────

# Resting-state BOLD (4D NIfTI, preprocessed, native space or MNI)
BOLD_4D   = "data/sub01_bold.nii.gz"

# Physiological traces recorded simultaneously with BOLD acquisition
CARDIAC   = "data/sub01_cardiac_ppg.txt"    # 1-D PPG trace at PHYSIO_SR Hz
RESP      = "data/sub01_respiratory.txt"    # 1-D bellows trace at PHYSIO_SR Hz

TR_S      = 2.0     # BOLD repetition time (seconds)
PHYSIO_SR = 400.0   # physio sampling rate (Hz)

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
bold_arr = bold_img.numpy()                 # float32, (x, y, z, T)
n_vols   = bold_arr.shape[3]

# Load physio traces — plain text, one sample per line
cardiac_trace = np.loadtxt(CARDIAC, dtype=np.float32)   # (N_physio,)
resp_trace    = np.loadtxt(RESP,    dtype=np.float32)   # (N_physio,)

# Expected physio samples for the scan duration
expected_samples = int(n_vols * TR_S * PHYSIO_SR)

print(f"\n  BOLD shape:           {bold_arr.shape}")
print(f"  TR:                   {TR_S} s")
print(f"  Volumes (T):          {n_vols}")
print(f"  Physio SR:            {PHYSIO_SR} Hz")
print(f"  Cardiac trace length: {len(cardiac_trace)} samples  "
      f"(expected ≈ {expected_samples})")
print(f"  Resp trace length:    {len(resp_trace)} samples")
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

# cardiac_phase detects R-peaks in the PPG trace (bandpass filter + peak
# detection) and computes the instantaneous cardiac phase at each BOLD volume
# onset by linear interpolation between adjacent R-peaks:
#
#   φ_c(t) = 2π · (t − t_R_prev) / (t_R_next − t_R_prev)
#
# The function returns the phase in radians [0, 2π) for each of the T volumes
# plus the R-peak sample indices and the instantaneous heart rate time series.

card_phase_out = cardiac_phase(
    ppg_trace      = cardiac_trace,
    n_bold_vols    = n_vols,
    tr_s           = TR_S,
    physio_sr      = PHYSIO_SR,
    peak_min_dist  = int(PHYSIO_SR * 0.4),  # minimum R-R of 400 ms (150 bpm cap)
    peak_height_pct = 0.6,                   # peak must be > 60 % of trace max
)

r_peak_idx   = card_phase_out["r_peak_indices"]     # sample indices in physio trace
card_phase   = card_phase_out["cardiac_phase"]      # (T,) radians
heart_rate   = card_phase_out["heart_rate_bpm"]     # (T,) instantaneous HR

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
# 3.  Respiratory phase via Hilbert transform
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. Respiratory phase — Hilbert transform")
print("=" * 60)

# Respiratory phase is estimated from the analytic signal of the filtered
# bellows trace using the Hilbert transform (Glover 2000):
#
#   φ_r(t) = angle[H{resp_filtered}(t)]
#
# where H{·} is the Hilbert transform.  Bandpass filtering (0.05–0.5 Hz)
# isolates the respiratory cycle before phase extraction.

resp_phase_out = respiratory_phase(
    resp_trace  = resp_trace,
    n_bold_vols = n_vols,
    tr_s        = TR_S,
    physio_sr   = PHYSIO_SR,
    low_hz      = 0.05,    # lower cutoff — removes DC drift in bellows signal
    high_hz     = 0.50,    # upper cutoff — removes cardiac frequency bleeding
)

resp_phase = resp_phase_out["respiratory_phase"]    # (T,) radians
resp_rate  = resp_phase_out["respiratory_rate_hz"]  # (T,) instantaneous resp rate

print(f"\n  Respiratory phase range:  {resp_phase.min():.3f} – "
      f"{resp_phase.max():.3f} rad")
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

# build_retroicor_regressors constructs the Fourier series regressors:
#
#   For cardiac order M: 2M regressors  [cos(m·φ_c), sin(m·φ_c)] for m=1…M
#   For resp order N:    2N regressors  [cos(n·φ_r), sin(n·φ_r)] for n=1…N
#   Interaction terms:   4 regressors  (cardiac×resp, order 1 each)
#
# Default: M=3 (6 cardiac), N=4 (8 resp), + 4 interaction = 18 regressors.
# Include interaction=True for full Glover 2000 model.

retro_out = build_retroicor_regressors(
    cardiac_phase  = card_phase,
    resp_phase     = resp_phase,
    cardiac_order  = CARDIAC_ORDER,
    resp_order     = RESP_ORDER,
    include_interaction = True,
)

retro_matrix  = retro_out["regressors"]        # (T, n_reg)
retro_columns = retro_out["column_names"]      # list of str, length n_reg
n_reg = retro_matrix.shape[1]

print(f"\n  Regressor matrix shape: {retro_matrix.shape}")
print(f"  Number of regressors:   {n_reg}")
print(f"  Columns: {retro_columns}")
print(f"\n  Cardiac regressors: {CARDIAC_ORDER * 2}  "
      f"(M={CARDIAC_ORDER}, cos+sin for each harmonic)")
print(f"  Resp regressors:    {RESP_ORDER * 2}  "
      f"(N={RESP_ORDER}, cos+sin for each harmonic)")
print(f"  Interaction terms:  {n_reg - CARDIAC_ORDER*2 - RESP_ORDER*2}  "
      f"(cardiac×resp, order 1)")

# Check regressor collinearity (max |r| between pairs, excluding self)
corr_matrix = np.corrcoef(retro_matrix.T)
np.fill_diagonal(corr_matrix, 0)
max_cross_r = np.abs(corr_matrix).max()
print(f"\n  Max cross-regressor |r|: {max_cross_r:.3f}  "
      f"(< 0.5 acceptable; > 0.8 suggests redundancy)")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Compute HRV and RVT
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. HRV and RVT computation")
print("=" * 60)

# HRV (rolling SDNN):  standard deviation of R–R intervals within a sliding
# window (default 30 s).  HRV reflects parasympathetic modulation of cardiac
# pace; reduced HRV is associated with stress, fatigue, and autonomic dysfunction.
# Interpolated to BOLD volume rate for use as a nuisance regressor.

hrv_out = compute_hrv(
    r_peak_indices = r_peak_idx,
    physio_sr      = PHYSIO_SR,
    n_bold_vols    = n_vols,
    tr_s           = TR_S,
    window_s       = 30.0,          # rolling window width
)

hrv_series = hrv_out["hrv_rmssd"]  # (T,) RMSSD at each BOLD volume
hrv_sdnn   = hrv_out["hrv_sdnn"]   # (T,) SDNN at each BOLD volume

print(f"\n  HRV (RMSSD) — mean ± std: "
      f"{hrv_series.mean():.1f} ± {hrv_series.std():.1f} ms")
print(f"  HRV (SDNN)  — mean ± std: "
      f"{hrv_sdnn.mean():.1f} ± {hrv_sdnn.std():.1f} ms")
print(f"  (RMSSD 20–80 ms typical in healthy adults at rest)")

# RVT: Respiratory Volume per unit Time = amplitude × rate
# RVT is convolved with an RVT impulse response function (6-s lag kernel,
# Birn 2006) and added as a nuisance regressor.

rvt_out = compute_rvt(
    resp_trace  = resp_trace,
    physio_sr   = PHYSIO_SR,
    n_bold_vols = n_vols,
    tr_s        = TR_S,
    convolve_irf = True,     # convolve with 6-s RVT response function
)

rvt_series  = rvt_out["rvt"]            # (T,) RVT trace (a.u.)
rvt_convolved = rvt_out["rvt_conv"]     # (T,) convolved RVT

print(f"\n  RVT (raw)  — mean ± std: "
      f"{rvt_series.mean():.3f} ± {rvt_series.std():.3f}  a.u.")
print(f"  RVT (conv) — mean ± std: "
      f"{rvt_convolved.mean():.3f} ± {rvt_convolved.std():.3f}  a.u.")
print(f"  (RVT variance explains ~3–8% of whole-brain BOLD variance; "
      f"Birn 2006)")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Apply RETROICOR and report variance explained (R²)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. Apply RETROICOR — variance explained per voxel")
print("=" * 60)

# apply_retroicor fits the RETROICOR regressor matrix to each voxel time series
# via OLS and subtracts the fitted physiological component.
# R² per voxel reports the fraction of BOLD variance accounted for by
# physio noise; this forms a useful QC map.
#
# BOLD voxels with R² > 0.3 typically lie in large vessels (internal carotid,
# superior sagittal sinus) or regions adjacent to pulsating arteries.

retroicor_out = apply_retroicor(
    bold_4d    = bold_arr,
    regressors = retro_matrix,
    extra_regressors = np.column_stack([rvt_convolved, hrv_series]),
)

clean_bold  = retroicor_out["clean_bold"]    # (x, y, z, T) float32
r2_map      = retroicor_out["r_squared"]     # (x, y, z)
beta_matrix = retroicor_out["betas"]         # (x, y, z, n_reg + 2)

# Summary statistics over brain voxels (non-zero mean)
brain_mask = bold_arr.mean(axis=3) > bold_arr.mean() * 0.1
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
tsnr_before = (bold_arr.mean(axis=3) /
               (bold_arr.std(axis=3) + 1e-6))[brain_mask]
tsnr_after  = (clean_bold.mean(axis=3) /
               (clean_bold.std(axis=3) + 1e-6))[brain_mask]
tsnr_gain   = (tsnr_after - tsnr_before) / (tsnr_before + 1e-6) * 100

print(f"\n  tSNR improvement after RETROICOR:")
print(f"    tSNR before: {tsnr_before.mean():.1f}")
print(f"    tSNR after:  {tsnr_after.mean():.1f}")
print(f"    Median gain: {np.median(tsnr_gain):+.1f}%  "
      f"(positive = improvement)")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  PhysioRegressors class — build, DataFrame export, column names
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. PhysioRegressors class — DataFrame export")
print("=" * 60)

# PhysioRegressors provides a tidy API: build all regressors in one call and
# export to a pandas DataFrame or TSV (BIDS physio-regressors format).

physio_regs = PhysioRegressors(
    cardiac_phase  = card_phase,
    resp_phase     = resp_phase,
    hrv_rmssd      = hrv_series,
    rvt_convolved  = rvt_convolved,
    cardiac_order  = CARDIAC_ORDER,
    resp_order     = RESP_ORDER,
    include_interaction = True,
)

print(f"\n  PhysioRegressors column names ({len(physio_regs.column_names)}):")
for col in physio_regs.column_names:
    print(f"    {col}")

# Export to TSV (BIDS-compatible physio regressors file)
tsv_path = os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_retroicor_regressors.tsv")
physio_regs.to_tsv(tsv_path)
print(f"\n  Regressors TSV saved: {tsv_path}")

# DataFrame representation for downstream modelling
df = physio_regs.to_dataframe()
print(f"\n  DataFrame shape: {df.shape}  (rows=volumes, cols=regressors)")
print(f"  DataFrame head:\n{df.head(3).to_string()}")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  QC plots — physio traces with peaks + regressor heatmap
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. QC plots")
print("=" * 60)

# ── Plot 1: cardiac and respiratory traces with detected events ──────────────
t_physio = np.arange(len(cardiac_trace)) / PHYSIO_SR   # time axis in seconds

fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=False)

# Cardiac PPG with R-peak markers
t_cardiac_window = min(30.0, t_physio[-1])  # show first 30 s
n_samples_window = int(t_cardiac_window * PHYSIO_SR)
ax = axes[0]
ax.plot(t_physio[:n_samples_window],
        cardiac_trace[:n_samples_window],
        lw=0.8, color="steelblue", label="PPG")
peaks_in_window = r_peak_idx[r_peak_idx < n_samples_window]
ax.scatter(peaks_in_window / PHYSIO_SR,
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
        "hrv_rmssd_ms":     float(hrv_series.mean()),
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
