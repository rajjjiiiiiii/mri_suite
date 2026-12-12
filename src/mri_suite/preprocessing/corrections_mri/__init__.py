"""
corrections_mri.py — MRI Image Corrections
===========================================
A unified module for the most common retrospective MRI corrections.
Each function is self-contained, reads and writes NIfTI files following
the same conventions as the rest of mri-suite, and includes a detailed
explanation of the physics and when the correction is necessary.

Corrections implemented
-----------------------
  1. Gibbs ringing              — k-space truncation oscillations       (DWI: first)
  2. Rician noise bias          — magnitude MRI noise floor bias        (DWI: second)
  3. Bias field (N4ITK)         — multiplicative receive-coil inhomogeneity
  4. Gradient nonlinearity      — geometric distortion from gradient imperfections
  5. B0 distortion (EPI)        — susceptibility distortion in DWI/fMRI
  6. Eddy current + DWI motion  — per-volume distortion and rigid motion (DWI: last)

  Note on DWI pipeline order (Tournier et al. 2019):
    Gibbs → Rician → N4(b=0) → B0 distortion → Eddy
    See preprocess_dwi() which runs steps in this correct order.
    The function ordering below (N4 listed as #3) matches the module
    structure, not the recommended DWI pipeline sequence.
  7. Nyquist ghost (N/2 ghost)  — EPI phase alternation ghost
  8. bSSFP banding              — off-resonance dark bands in balanced SSFP
  9. Slice-timing               — inter-slice acquisition delay in 2-D fMRI/EPI
  10. Thermal / B0 drift        — centre-frequency drift over long acquisitions
  11. Fat/water Dixon            — chemical-shift fat-water separation
  12. Physiological noise        — cardiac/respiratory signal fluctuations (fMRI)

  Denoising (MP-PCA, non-local means) and noise σ estimation are in
  :mod:`mri_suite.preprocessing.denoising`.

Dependencies
------------
  antspyx  — N4ITK bias field correction, image registration
  scipy    — signal processing, optimisation
  nibabel  — k-space Gibbs correction (via Fourier operations)
  numpy    — all array operations

Optional / external
-------------------
  FSL topup / eddy   — more accurate B0 and eddy correction for large datasets.
                       Wrapped here via subprocess when available in PATH.
  MRtrix3 mrdegibbs  — alternative Gibbs correction (also wrapped).

References
----------
Tustison NJ et al. (2010). N4ITK: Improved N3 bias correction. IEEE TMI.
Kellner E et al. (2016). Gibbs-ringing artifact removal based on local
    subvoxel-shifts. Magn Reson Med 76(5):1574-1581.
Veraart J et al. (2016). Diffusion MRI noise mapping using random matrix theory.
    Magn Reson Med 76(5):1582-1593.  (noise σ maps for Rician correction;
    MP-PCA itself is in mri_suite.preprocessing.denoising)
Jovicich J et al. (2006). Reliability in multi-site structural MRI studies:
    effects of gradient non-linearity correction on phantom and human data.
    Neuroimage 30(2):436-443.
Andersson JLR & Sotiropoulos SN (2016). An integrated approach to correction
    for off-resonance effects and subject movement in diffusion MR imaging.
    Neuroimage 125:1063-1078.  (FSL eddy)
Glover GH et al. (2000). Image‐based method for retrospective correction of
    physiological motion effects in fMRI. Magn Reson Med 44(1):162-167.
    (RETROICOR)

Quick start
-----------
    from mri_suite.preprocessing.corrections_mri import (
        correct_bias_field,
        correct_gibbs_ringing,
        correct_rician_bias,
        correct_b0_distortion,
        correct_eddy_motion,
    )

    # Bias field correction (nearly always first step)
    out = correct_bias_field("sub01_T1w.nii.gz", outdir="./corrected/")

    # Gibbs ringing on a DWI series
    out = correct_gibbs_ringing("sub01_DWI.nii.gz", outdir="./corrected/")

    # Eddy + motion correction for DTI
    out = correct_eddy_motion(
        dwi_image  = "sub01_DTI.nii.gz",
        bval_file  = "sub01_DTI.bval",
        bvec_file  = "sub01_DTI.bvec",
        b0_mask    = "sub01_brain_mask.nii.gz",
        outdir     = "./corrected/",
    )
"""

from __future__ import annotations

import logging

from .artifacts import correct_bssfp_banding as correct_bssfp_banding
from .artifacts import correct_gibbs_ringing as correct_gibbs_ringing
from .artifacts import correct_nyquist_ghost as correct_nyquist_ghost
from .dixon import (
    correct_dixon as correct_dixon,
)
from .dwi import (
    preprocess_dwi as preprocess_dwi,
)
from .geometric import correct_b0_distortion as correct_b0_distortion
from .geometric import correct_b0_drift as correct_b0_drift
from .geometric import correct_gradient_nonlinearity as correct_gradient_nonlinearity
from .intensity import correct_bias_field as correct_bias_field
from .intensity import correct_rician_bias as correct_rician_bias
from .motion_physio import correct_eddy_motion as correct_eddy_motion
from .motion_physio import correct_physiological_noise as correct_physiological_noise
from .motion_physio import correct_slice_timing as correct_slice_timing

logger = logging.getLogger(__name__)

__all__ = [
    "correct_bias_field",
    "correct_gibbs_ringing",
    "correct_rician_bias",
    "correct_gradient_nonlinearity",
    "correct_b0_distortion",
    "correct_eddy_motion",
    "correct_nyquist_ghost",
    "correct_bssfp_banding",
    "correct_slice_timing",
    "correct_b0_drift",
    "correct_dixon",
    "correct_physiological_noise",
    "preprocess_dwi",
]
