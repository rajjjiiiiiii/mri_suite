"""
Example 16 — Radiomic Feature Extraction (radiomics.py)
========================================================
IBSI-compliant radiomic feature extraction from quantitative MRI maps,
covering first-order statistics, GLCM texture, morphological shape
descriptors, wavelet sub-band statistics, and the high-level RoiRadiomics
class with multi-ROI batch export.

Pipeline stages
---------------
  1.  Load T1 map and tumour ROI mask (NIfTI via ANTs)
  2.  First-order IBSI features — mean, std, skewness, kurtosis, entropy,
      energy, and percentiles (P10, P25, P50, P75, P90)
  3.  GLCM Haralick texture features — contrast, correlation, homogeneity,
      energy, ASM, dissimilarity (averaged over 13 directions, 64 grey levels)
  4.  Shape features — volume (mm³), surface area (mm²), sphericity,
      elongation, flatness, maximum 3-D diameter
  5.  Wavelet features — pywt Haar DWT decomposition, per-subband statistics
  6.  RoiRadiomics class — compute all feature groups, save CSV, convert to
      pandas DataFrame
  7.  Multi-ROI loop (tumour core, whole tumour, peri-tumoural oedema)
  8.  QuantSummary integration

Physics background
------------------
  IBSI (Image Biomarker Standardisation Initiative, Zwanenburg 2020) defines
  a reference standard for radiomic features computed from medical images.
  All feature definitions and discretisation steps follow IBSI chapter 3.

  GLCM (Grey-Level Co-occurrence Matrix, Haralick 1973): a 2-D histogram
  P(i,j) counting how often intensity level i appears adjacent to level j
  within a specified displacement vector δ.  For 3-D volumes the standard
  uses 13 unique directions (all face-, edge-, and corner-adjacent pairs);
  features are averaged across directions for rotation invariance.

  With a 64-bin grey-level discretisation:
    Contrast   = Σ(i,j) (i-j)² P(i,j)
    Correlation = Σ(i,j) [(i-μ_i)(j-μ_j) / (σ_i σ_j)] P(i,j)
    Homogeneity = Σ(i,j) P(i,j) / (1 + |i-j|)
    Energy      = Σ(i,j) P(i,j)²         (= ASM, Angular Second Moment)
    Dissimilarity = Σ(i,j) |i-j| P(i,j)

  Shape features are derived from the surface mesh (marching cubes) and
  inertia tensor eigenvalues (λ₁ ≥ λ₂ ≥ λ₃):
    Sphericity  = (π^(1/3) · (6V)^(2/3)) / A    (= 1 for a perfect sphere)
    Elongation  = sqrt(λ₃ / λ₂)
    Flatness    = sqrt(λ₃ / λ₁)

  Wavelet features use a 1-level Haar DWT applied separably along x, y, z
  to produce 8 sub-bands (LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH).  First-
  order statistics are extracted from each sub-band inside the ROI.

  Clinical note: in glioma grading (WHO 2021) GLCM energy and T1 enhancement
  radiomic signatures from the tumour core discriminate grade II from IV with
  AUC ~ 0.82–0.89 (Kickingereder 2019).  Peri-tumoural oedema radiomic
  features independently predict IDH mutation status.

Analysis notes
--------------
  - Grey-level discretisation: use a fixed bin-width (e.g. 25 ms for T1 maps)
    rather than a fixed bin count to preserve absolute intensity meaning.
    This script uses the ``n_bins=64`` default for illustration.
  - Normalise the ROI before wavelet decomposition; boundary padding should
    use ``mode='symmetric'`` to reduce Gibbs ringing artefacts.
  - Shape features require an isotropic or near-isotropic voxel size; resample
    to 1 mm isotropic before computing volume/surface area for consistency
    across scan protocols.
  - The RoiRadiomics CSV output is IBSI-tagged so feature labels can be
    cross-referenced directly with the IBSI reference sheet.
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from mri_suite.processing.radiomics import (
    # First-order statistics
    first_order_features,
    # Texture
    glcm_features,
    # Morphology
    shape_features,
    # Wavelet sub-band statistics
    wavelet_features,
    # High-level class
    RoiRadiomics,
)
from mri_suite.clinical.study_summary import QuantSummary

# ─────────────────────────────────────────────────────────────────────────────
# Paths — replace with real files
# ─────────────────────────────────────────────────────────────────────────────

# T1 relaxometry map (ms, same grid as the tumour mask)
T1_MAP   = "data/sub01_T1_map.nii.gz"

# Binary tumour mask (1 = ROI voxels, 0 = background)
ROI_MASK = "data/sub01_tumour_mask.nii.gz"

OUTDIR     = "./radiomics/"
SUBJECT_ID = "sub01"
SESSION_ID = "BL"

os.makedirs(OUTDIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load T1 map and tumour ROI mask
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. Load T1 map and tumour ROI mask")
print("=" * 60)

import ants

t1_img  = ants.image_read(T1_MAP)
t1_arr  = t1_img.numpy().astype(np.float32)    # (x, y, z) in ms
vox_mm  = np.array(t1_img.spacing)             # voxel dimensions (mm)

roi_img  = ants.image_read(ROI_MASK)
roi_mask = roi_img.numpy().astype(bool)         # boolean ROI array

# Sanity check: grids must be identical
assert t1_arr.shape == roi_mask.shape, (
    f"Grid mismatch: T1 map {t1_arr.shape} vs ROI {roi_mask.shape}"
)

n_roi_vox = roi_mask.sum()
roi_vol_mm3 = n_roi_vox * float(np.prod(vox_mm))

print(f"\n  T1 map shape:      {t1_arr.shape}")
print(f"  Voxel size (mm):   {vox_mm}")
print(f"  ROI voxels:        {n_roi_vox}")
print(f"  ROI volume (mm³):  {roi_vol_mm3:.1f}")
print(f"  T1 in ROI — mean:  {t1_arr[roi_mask].mean():.1f} ms  "
      f"std: {t1_arr[roi_mask].std():.1f} ms")
print(f"  T1 range in ROI:   [{t1_arr[roi_mask].min():.1f},  "
      f"{t1_arr[roi_mask].max():.1f}] ms")
print(f"\n  Clinical note: T1 > 2000 ms in enhancing glioma suggests necrosis;")
print(f"  T1 1500–2000 ms is typical active tumour core at 3T.")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  First-order IBSI features
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. First-order IBSI features")
print("=" * 60)

# First-order features are computed on the intensity values extracted from
# within the ROI mask.  IBSI discretises values into N bins before computing
# entropy and energy; this step uses a 64-bin fixed-count discretisation.
#
# Feature definitions (IBSI §3.3):
#   Mean      = (1/N) Σ x_i
#   Std       = sqrt[ (1/(N-1)) Σ (x_i - μ)² ]
#   Skewness  = (1/N) Σ [(x_i - μ)/σ]³       — positive = right tail
#   Kurtosis  = (1/N) Σ [(x_i - μ)/σ]⁴ - 3   — excess kurtosis (0 = Gaussian)
#   Entropy   = -Σ_k p_k log₂(p_k)            — histogram bin probabilities
#   Energy    = Σ_k p_k²                       — = e^(-Entropy * log2) for FBN
#   Percentiles: P10, P25, P50 (median), P75, P90

fo = first_order_features(
    image         = t1_arr,
    mask          = roi_mask,
    n_bins        = 64,
    bin_width_ms  = None,   # set to 25.0 for absolute T1-map discretisation
)

print(f"\n  Mean:       {fo['mean']:.2f} ms")
print(f"  Std:        {fo['std']:.2f} ms")
print(f"  Skewness:   {fo['skewness']:.4f}  "
      f"({'right-tailed: necrotic core likely' if fo['skewness'] > 0.5 else 'symmetric distribution'})")
print(f"  Kurtosis:   {fo['kurtosis']:.4f}  "
      f"({'leptokurtic: heterogeneous ROI' if fo['kurtosis'] > 0 else 'platykurtic'})")
print(f"  Entropy:    {fo['entropy']:.4f} bits  "
      f"(higher = more heterogeneous texture)")
print(f"  Energy:     {fo['energy']:.6f}  (lower = more uniform intensity)")
print(f"\n  Percentiles:")
for pct in [10, 25, 50, 75, 90]:
    print(f"    P{pct:2d}: {fo[f'p{pct}']:.1f} ms")
print(f"\n  IQR (P75-P25): {fo['p75'] - fo['p25']:.1f} ms  "
      f"(robust spread, not influenced by outliers)")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  GLCM Haralick texture features
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. GLCM Haralick texture features")
print("=" * 60)

# The GLCM is built for 13 3-D displacement directions (δ=1 voxel spacing),
# then averaged across directions for rotation invariance.
# Grey-level matrix is 64×64 (n_levels=64).
#
# Contrast:     high values → large local intensity variations (heterogeneous)
# Correlation:  ≈1 → grey levels of adjacent voxels are strongly correlated
# Homogeneity:  high → similar grey levels in neighbouring voxels (uniform)
# Energy / ASM: high → fewer dominant grey-level pairs (ordered texture)
# Dissimilarity: similar to contrast but linear rather than squared difference

glcm = glcm_features(
    image     = t1_arr,
    mask      = roi_mask,
    n_levels  = 64,
    delta     = 1,      # displacement = 1 voxel
    symmetric = True,   # symmetrise P(i,j) with P(j,i) per IBSI
    normalise = True,   # each co-occurrence matrix sums to 1
)

print(f"\n  Contrast:      {glcm['contrast']:.4f}  "
      f"(high → heterogeneous local texture)")
print(f"  Correlation:   {glcm['correlation']:.4f}  "
      f"(near 1 → smooth gradient structure)")
print(f"  Homogeneity:   {glcm['homogeneity']:.4f}  "
      f"(near 1 → uniform neighbourhood)")
print(f"  Energy (ASM):  {glcm['energy']:.6f}  "
      f"(sqrt(ASM) = angular second moment)")
print(f"  Dissimilarity: {glcm['dissimilarity']:.4f}")
print(f"\n  Clinical note: in glioblastoma, GLCM energy < 0.002 and contrast")
print(f"  > 300 are associated with aggressive tumour phenotype (WHO grade IV).")
print(f"  Homogeneity < 0.05 suggests significant intra-tumoural heterogeneity.")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Shape features
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. Shape features")
print("=" * 60)

# Shape features are derived from the binary ROI mask using:
#   - Marching cubes surface mesh (volume, surface area)
#   - Inertia tensor eigenvalues (elongation, flatness)
#   - Pairwise Euclidean distances between surface mesh vertices (max diameter)
#
# Sphericity = (π^(1/3) · (6V)^(2/3)) / A
#   = 1 for a perfect sphere; decreases with irregular geometry.
#   Values < 0.7 suggest lobulated or infiltrative margin.
#
# Elongation  = sqrt(λ₃/λ₂)   where λ₁ ≥ λ₂ ≥ λ₃ are inertia eigenvalues
# Flatness    = sqrt(λ₃/λ₁)
#   Near 1 → compact, near 0 → disc/needle-like shape.

shp = shape_features(
    mask        = roi_mask,
    voxel_mm    = vox_mm,
    mesh_method = "marching_cubes",    # alternative: "voxel_counting"
)

print(f"\n  Volume:        {shp['volume_mm3']:.1f} mm³  "
      f"({shp['volume_mm3']/1000:.2f} cm³)")
print(f"  Surface area:  {shp['surface_area_mm2']:.1f} mm²")
print(f"  Sphericity:    {shp['sphericity']:.4f}  "
      f"({'compact tumour' if shp['sphericity'] > 0.7 else 'irregular / infiltrative margin'})")
print(f"  Elongation:    {shp['elongation']:.4f}  "
      f"(near 1 = equi-axial, near 0 = rod-like)")
print(f"  Flatness:      {shp['flatness']:.4f}  "
      f"(near 1 = equi-axial, near 0 = disc-like)")
print(f"  Max diameter:  {shp['max_diameter_mm']:.1f} mm  "
      f"(longest axis across surface vertices)")
print(f"\n  Compactness (V / A^1.5): {shp['compactness']:.6f}")
print(f"  Clinical note: tumours with sphericity > 0.85 tend to be meningiomas")
print(f"  or well-encapsulated metastases; low sphericity < 0.5 is a red flag")
print(f"  for high-grade glioma with infiltrative borders (Louis 2021).")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Wavelet features
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. Wavelet features (Haar 1-level DWT)")
print("=" * 60)

# A 1-level separable Haar DWT decomposes the 3-D image into 8 sub-bands:
#   LLL — low-pass in all three dimensions (approximation)
#   LLH, LHL, HLL, LHH, HLH, HHL, HHH — combinations of high-pass (H)
#       and low-pass (L) filters encoding edges and textures at multiple
#       orientations.
#
# First-order statistics (mean, std, energy) are extracted from each sub-band
# within the ROI after applying the same mask (resampled to the sub-band grid
# by nearest-neighbour interpolation).
#
# Wavelet features capture multi-scale texture information not available in
# direct first-order or GLCM features.  The HHH sub-band is sensitive to
# point-like heterogeneities; LLL captures coarse-scale intensity gradients.

wav = wavelet_features(
    image    = t1_arr,
    mask     = roi_mask,
    wavelet  = "haar",
    level    = 1,
    mode     = "symmetric",   # boundary padding mode
    stats    = ["mean", "std", "energy", "skewness"],
)

print(f"\n  Sub-band statistics (Haar level-1):")
subband_order = ["LLL", "LLH", "LHL", "LHH", "HLL", "HLH", "HHL", "HHH"]
for sb in subband_order:
    m   = wav[f"{sb}_mean"]
    s   = wav[f"{sb}_std"]
    en  = wav[f"{sb}_energy"]
    sk  = wav[f"{sb}_skewness"]
    print(f"    {sb}: mean={m:8.2f}  std={s:7.2f}  "
          f"energy={en:.4e}  skew={sk:+.3f}")

print(f"\n  Note: LLL mean should approximate the direct first-order mean")
print(f"  (both ≈ {fo['mean']:.1f} ms for a single-level decomposition).")
print(f"  High HHH energy indicates fine-scale heterogeneity — a marker")
print(f"  of tumour micro-architecture complexity.")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  RoiRadiomics class — all feature groups, CSV export, DataFrame
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. RoiRadiomics — compute all features, save CSV, DataFrame")
print("=" * 60)

# RoiRadiomics bundles first_order, glcm, shape, and wavelet into a single
# call and adds IBSI-compliant feature tags and metadata columns.

rr = RoiRadiomics(
    image          = t1_arr,
    mask           = roi_mask,
    voxel_mm       = vox_mm,
    subject_id     = SUBJECT_ID,
    session_id     = SESSION_ID,
    roi_label      = "tumour_core",
    image_modality = "T1_map_ms",
    n_bins         = 64,
    wavelet        = "haar",
)

feature_dict = rr.compute()
n_features   = len(feature_dict)

csv_path = rr.save_csv(os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_radiomics.csv"))
df       = rr.to_dataframe()

print(f"\n  Total features extracted: {n_features}")
print(f"  Feature groups: {list(rr.feature_groups)}")
print(f"  CSV saved to: {csv_path}")
print(f"\n  DataFrame shape: {df.shape}  (1 row × {df.shape[1]} columns)")
print(f"  First 10 feature names:")
for i, col in enumerate(df.columns[:10]):
    print(f"    [{i:2d}] {col}: {df[col].iloc[0]}")
print(f"  ...")

# The full DataFrame is ready for downstream ML pipelines (e.g. scikit-learn).
# Drop metadata columns and impute/normalise before fitting a classifier.
feature_cols = [c for c in df.columns
                if c not in ("subject_id", "session_id", "roi_label",
                             "image_modality")]
print(f"\n  Numeric feature columns: {len(feature_cols)}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Multi-ROI loop — tumour core, whole tumour, peri-tumoural oedema
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. Multi-ROI loop (three tumour sub-regions)")
print("=" * 60)

# Three clinically meaningful ROIs in glioma (BraTS convention):
#   TC  — Tumour Core (enhancing + necrotic core)
#   WT  — Whole Tumour (TC + oedema/invasion)
#   ET  — Enhancing Tumour only
#
# In this example we use placeholder mask paths; replace with real NIFTI files.
# Peri-tumoural oedema = WT ∖ TC (set difference) computed on the fly.

roi_definitions = {
    "tumour_core":       "data/sub01_tumour_core_mask.nii.gz",
    "whole_tumour":      "data/sub01_whole_tumour_mask.nii.gz",
    "peritumoural_oedema": "data/sub01_oedema_mask.nii.gz",
}

all_rows = []

for roi_label, mask_path in roi_definitions.items():
    # ── In practice: load real mask for each sub-region ──
    # roi_img  = ants.image_read(mask_path)
    # roi_mask_i = roi_img.numpy().astype(bool)
    #
    # For the skeleton we simulate with a random sub-region mask:
    rng_roi = np.random.default_rng(abs(hash(roi_label)) % (2**32))
    sim_mask = rng_roi.random(t1_arr.shape) > 0.85   # ~15% of voxels in ROI

    rr_i = RoiRadiomics(
        image          = t1_arr,
        mask           = sim_mask,
        voxel_mm       = vox_mm,
        subject_id     = SUBJECT_ID,
        session_id     = SESSION_ID,
        roi_label      = roi_label,
        image_modality = "T1_map_ms",
        n_bins         = 64,
        wavelet        = "haar",
    )
    feat_i = rr_i.compute()
    df_i   = rr_i.to_dataframe()
    all_rows.append(df_i)

    # Summarise key features per sub-region
    print(f"\n  ROI: {roi_label}")
    print(f"    N voxels:   {sim_mask.sum()}")
    print(f"    FO mean:    {feat_i['first_order_mean']:.2f} ms")
    print(f"    FO entropy: {feat_i['first_order_entropy']:.4f} bits")
    print(f"    GLCM homogeneity: {feat_i['glcm_homogeneity']:.4f}")
    print(f"    Sphericity: {feat_i['shape_sphericity']:.4f}")

# Concatenate all sub-region rows into one multi-ROI DataFrame
multi_roi_df = pd.concat(all_rows, ignore_index=True)
multi_roi_csv = os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_multi_roi_radiomics.csv")
multi_roi_df.to_csv(multi_roi_csv, index=False)
print(f"\n  Multi-ROI DataFrame shape: {multi_roi_df.shape}")
print(f"  Saved to: {multi_roi_csv}")

# Inter-ROI heterogeneity index: coefficient of variation of mean T1 across
# sub-regions (higher CoV → greater spatial heterogeneity).
mean_t1_per_roi = multi_roi_df["first_order_mean"].values
cov_inter_roi = mean_t1_per_roi.std() / mean_t1_per_roi.mean() * 100
print(f"\n  Inter-ROI T1 heterogeneity (CoV): {cov_inter_roi:.1f}%")
print(f"  (CoV > 15% suggests significant spatial T1 gradients in the tumour,")
print(f"   consistent with mixed viable/necrotic/oedematous tissue.)")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  QuantSummary integration
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. QuantSummary integration")
print("=" * 60)

qs = QuantSummary()

# Push all scalar features from the primary tumour-core extraction
qs.add_radiomics(
    feature_dict = feature_dict,
    subject_id   = SUBJECT_ID,
    session_id   = SESSION_ID,
    roi_label    = "tumour_core",
    extra_cols   = {
        "image_modality": "T1_map_ms",
        "n_bins":         64,
        "wavelet":        "haar",
        "roi_vox":        int(roi_mask.sum()),
        "roi_vol_mm3":    float(roi_vol_mm3),
    },
)

print(repr(qs))
qs_csv = qs.write(os.path.join(OUTDIR,
                               f"{SUBJECT_ID}_{SESSION_ID}_radiomics_summary.csv"))
print(f"\n  QuantSummary CSV: {qs_csv}")


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation — Z-slice of T1 map with ROI overlay
# ─────────────────────────────────────────────────────────────────────────────

# Find the axial slice with the largest ROI cross-section
roi_counts = roi_mask.sum(axis=(0, 1))
best_slice = int(np.argmax(roi_counts))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

im0 = axes[0].imshow(t1_arr[:, :, best_slice].T, cmap="gray",
                     origin="lower", aspect="equal")
plt.colorbar(im0, ax=axes[0], label="T1 (ms)")
axes[0].set_title(f"T1 map — slice z={best_slice}")
axes[0].axis("off")

axes[1].imshow(t1_arr[:, :, best_slice].T, cmap="gray",
               origin="lower", aspect="equal")
axes[1].contour(roi_mask[:, :, best_slice].T, levels=[0.5],
                colors="red", linewidths=1.0)
axes[1].set_title("T1 map + ROI contour")
axes[1].axis("off")

fig.suptitle(f"{SUBJECT_ID} — Tumour Radiomics Overview", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, f"{SUBJECT_ID}_{SESSION_ID}_roi_overlay.png"),
            dpi=150)
plt.close(fig)
print(f"\n  ROI overlay figure saved.")


# ─────────────────────────────────────────────────────────────────────────────
# Multi-subject cohort loop skeleton
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("Multi-subject cohort loop skeleton")
print("=" * 60)

# Parallelise with joblib.Parallel(n_jobs=-1) for large cohorts.
# One row per subject × session × ROI is appended to the cohort QuantSummary.

cohort = [
    {"id": "sub01", "sessions": ["BL", "FU6M"]},
    {"id": "sub02", "sessions": ["BL", "FU6M"]},
    {"id": "sub03", "sessions": ["BL"]},
]

cohort_qs = QuantSummary()

for subj in cohort:
    sub_id = subj["id"]
    for ses_id in subj["sessions"]:
        # ── In practice: load real T1 map and ROI mask ──
        # t1_path  = f"data/{sub_id}/{ses_id}_T1_map.nii.gz"
        # roi_path = f"data/{sub_id}/{ses_id}_tumour_mask.nii.gz"
        # t1_arr_i  = ants.image_read(t1_path).numpy().astype(np.float32)
        # roi_mask_i = ants.image_read(roi_path).numpy().astype(bool)
        #
        # Simulate:
        rng_s = np.random.default_rng(hash((sub_id, ses_id)) % (2**32))
        sim_t1   = rng_s.uniform(800, 2400, (30, 30, 30)).astype(np.float32)
        sim_roi  = rng_s.random((30, 30, 30)) > 0.80
        sim_vox  = np.array([1.0, 1.0, 1.0])

        rr_s = RoiRadiomics(
            image          = sim_t1,
            mask           = sim_roi,
            voxel_mm       = sim_vox,
            subject_id     = sub_id,
            session_id     = ses_id,
            roi_label      = "tumour_core",
            image_modality = "T1_map_ms",
        )
        feat_s = rr_s.compute()

        cohort_qs.add_radiomics(
            feature_dict = feat_s,
            subject_id   = sub_id,
            session_id   = ses_id,
            roi_label    = "tumour_core",
        )

        print(f"  {sub_id}  {ses_id}: "
              f"T1_mean={feat_s['first_order_mean']:.1f} ms  "
              f"entropy={feat_s['first_order_entropy']:.3f} bits  "
              f"sphericity={feat_s['shape_sphericity']:.3f}")

cohort_csv = cohort_qs.write(os.path.join(OUTDIR, "cohort_radiomics_summary.csv"))
print(f"\n  Cohort QuantSummary: {len(cohort_qs)} rows → {cohort_csv}")

print(f"\nAll outputs in: {OUTDIR}")
