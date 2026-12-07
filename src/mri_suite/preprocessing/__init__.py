"""
mri_suite.preprocessing — Image corrections (bias field, Gibbs, Rician bias, distortion,
motion, Dixon, ...), denoising (MP-PCA, non-local means), intensity normalization
(z-score, WhiteStripe, Nyúl–Udupa, reference tissue) and spatial tools (resample,
reorient, crop/pad, foreground mask, phase unwrapping).
"""

from __future__ import annotations

__all__ = ["corrections_mri", "denoising", "normalization", "spatial"]
