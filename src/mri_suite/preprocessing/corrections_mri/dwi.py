"""The DWI preprocessing chain."""

from __future__ import annotations

import os
from pathlib import Path

from ._common import _load
from .artifacts import correct_gibbs_ringing
from .geometric import correct_b0_distortion
from .intensity import correct_bias_field, correct_rician_bias
from .motion_physio import correct_eddy_motion

# ============================================================================
# Convenience: apply all pre-processing corrections for a DWI pipeline
# ============================================================================

def preprocess_dwi(
    dwi_image:     str,
    bval_file:     str,
    bvec_file:     str,
    outdir:        str,
    t1w:           str | None  = None,
    blip_up:       str | None  = None,
    blip_down:     str | None  = None,
    run_denoise:   bool        = False,
    rician_sigma:  str         = "mppca",
    run_n4:        bool        = True,
    run_gibbs:     bool        = True,
    run_rician:    bool        = True,
    run_b0:        bool        = True,
    run_eddy:      bool        = True,
    phase_encoding_dir: str    = "j",
    total_readout_time: float  = 0.05,
) -> dict:
    """
    Apply the recommended DWI pre-processing chain in the correct order.

    Recommended pipeline order (Caruyer & Deriche 2013; Tournier et al. 2019)
    -----------------------------------------------------------------------
    0. MP-PCA denoising       — optional (``run_denoise=True``); on raw data,
                                before anything resamples it.  Its σ map is
                                then used by the Rician step (Koay method,
                                for denoised data).
    1. Gibbs ringing          — remove before Rician correction
    2. Rician noise bias      — remove before any fitting
    3. N4 bias field          — applied to b=0 volume (or T1w reference)
    4. B0 distortion          — requires blip-up/down or fieldmap
    5. Eddy + motion          — last geometric correction

    Ordering matters because:
      - Gibbs must come first: motion correction and eddy both resample the
        image, spreading the oscillations into the tissue.
      - Rician should be before motion correction: registration of noisy volumes
        is less accurate.
      - Eddy should be last: it jointly models remaining geometric distortions.

    Parameters
    ----------
    dwi_image : str
    bval_file, bvec_file : str
    outdir : str
    t1w : str or None
        T1w image for N4 mask derivation.
    blip_up, blip_down : str or None
        b=0 volumes for topup B0 correction.
    run_denoise : bool
        Run MP-PCA denoising first (default False, so results match earlier
        versions).  Recommended for most DWI (Tournier et al. 2019).
    rician_sigma : {"mppca", "auto"}
        σ for the Rician step after denoising.  "mppca" (default): the MP-PCA
        σ map, which follows spatially varying noise (parallel imaging), but
        reads low where the signal is near zero in most volumes (CSF at high
        b, ~15 % low in simulation), leaving some floor there.  "auto": one σ
        from the background air of the raw input, more accurate when the
        noise is uniform (no parallel imaging).  Without ``run_denoise`` σ is always "auto".
    run_gibbs, run_n4, ... : bool
        Toggle each correction step (one ``run_<step>`` flag per step).
    phase_encoding_dir : str
    total_readout_time : float

    Returns
    -------
    dict with keys:
        'final_dwi'          : str   path to fully corrected DWI
        'final_bvecs'        : str   path to rotated .bvec
        'intermediate_files' : dict  paths to each intermediate
    """
    os.makedirs(outdir, exist_ok=True)
    intermediate = {}
    current      = dwi_image
    sigma: float | str = "auto"

    if rician_sigma not in ("mppca", "auto"):
        raise ValueError(f"rician_sigma must be 'mppca' or 'auto', got {rician_sigma!r}")

    # Step 0: MP-PCA denoising (raw data, before any resampling)
    if run_denoise:
        from mri_suite.preprocessing.denoising import denoise_mppca, estimate_noise_sigma

        if rician_sigma == "auto" and run_rician:
            # denoising smooths the background, so it is no longer Rayleigh:
            # estimate σ from the raw input
            sigma = estimate_noise_sigma(_load(current)[0])
        r = denoise_mppca(current, outdir=outdir)
        current                       = r["denoised_path"]
        if rician_sigma == "mppca":
            sigma                     = r["sigma_path"]
        intermediate["denoise"]       = current
        intermediate["noise_sigma"]   = r["sigma_path"]

    # Step 1: Gibbs
    if run_gibbs:
        r = correct_gibbs_ringing(current, outdir=outdir)
        current                       = r["corrected_image"]
        intermediate["gibbs"]         = current

    # Step 2: Rician
    if run_rician:
        # MP-PCA output estimates E[M]: invert the Rician mean (Koay).  Raw
        # data: the single-sample Gudbjartsson correction.
        r = correct_rician_bias(current, sigma=sigma, outdir=outdir,
                                method="koay" if run_denoise else "gudbjartsson")
        current                       = r["corrected_image"]
        intermediate["rician"]        = current

    # Step 3: N4 bias field (on b=0)
    if run_n4 and t1w:
        r = correct_bias_field(t1w, outdir=outdir)
        intermediate["n4_t1w"]        = r["corrected_image"]

    # Step 4: B0 distortion
    if run_b0 and blip_up and blip_down:
        r = correct_b0_distortion(
            current, outdir=outdir, method="topup",
            blip_up=blip_up, blip_down=blip_down,
            phase_encoding_dir=phase_encoding_dir,
            total_readout_time=total_readout_time,
        )
        current                       = r["corrected_image"]
        intermediate["b0_topup"]      = current
        topup_base                    = str(Path(outdir) / "topup")
    else:
        topup_base                    = None

    # Step 5: Eddy + motion
    if run_eddy:
        r = correct_eddy_motion(
            current, bval_file, bvec_file, outdir=outdir,
            topup_base=topup_base,
        )
        current                        = r["corrected_image"]
        final_bvecs                    = r["corrected_bvecs"]
        intermediate["eddy"]           = current
    else:
        final_bvecs                    = bvec_file

    return {
        "final_dwi":          current,
        "final_bvecs":        final_bvecs,
        "intermediate_files": intermediate,
    }
