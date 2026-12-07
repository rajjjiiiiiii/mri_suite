"""
mri_suite.preprocessing — Image corrections (bias field, Gibbs, Rician bias, distortion,
motion, Dixon, ...), denoising (MP-PCA, non-local means), intensity normalization
(z-score, WhiteStripe, Nyúl–Udupa, reference tissue), calibration (phantom-based map
calibration, cross-session intensity calibration), motion correction and outlier handling
for 4-D series, and spatial tools (resample, reorient, crop/pad, foreground mask, phase
unwrapping).
"""

from __future__ import annotations

__all__ = ["calibration", "corrections_mri", "denoising", "motion", "normalization", "spatial"]
