"""Geometric corrections: gradient nonlinearity, B0 distortion and B0 drift."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import warnings
from pathlib import Path

import ants
import numpy as np

from mri_suite.core.io import save_nifti, to_ants

from ._common import _load, _out, _require_fsl, _save

logger = logging.getLogger(__name__)


# ============================================================================
# 4. Gradient nonlinearity correction
# ============================================================================


def correct_gradient_nonlinearity(
    image: str,
    grad_file: str | None = None,
    outdir: str = "./",
    method: str = "warp",
) -> dict:
    """
    Correct geometric distortion from gradient field nonlinearity.

    Physics
    -------
    MRI gradients are designed to be linear but in practice deviate from
    linearity at the edges of the field of view, typically by 5–15% at 20 cm
    from isocentre.  The deviation causes:
      - Spatial stretching or compression at the periphery
      - Signal pile-up (voxels appear brighter where gradients are compressed)
      - Apparent shape changes in structures > 10 cm from isocentre

    This is the dominant source of geometric inaccuracy in multi-site qMRI
    studies and in stereotactic radiosurgery planning.

    Correction approaches
    ---------------------
    The definitive correction requires the vendor-supplied gradient warp
    coefficients (a spherical harmonic expansion of the gradient field).
    These are available for most Siemens scanners as a .grad file and for
    GE scanners as a .coef file.

    When coefficients are unavailable:
      - 'phantom': measure distortion from a grid phantom scan and apply
        the measured displacement field directly.
      - 'warp': apply a pre-computed displacement field provided by the user.
      - 'none': return the image unchanged with a warning.

    Parameters
    ----------
    image : str
        Path to NIfTI to correct.
    grad_file : str or None
        Path to a gradient coefficient file (.grad / .coef) OR a pre-computed
        displacement field NIfTI (x, y, z, 3).  If None, correction is skipped.
    outdir : str
    method : str
        'coefficients' — use grad_file as a spherical harmonic expansion.
        'warp'         — use grad_file as a displacement field NIfTI.
        'none'         — pass through with warning.

    Returns
    -------
    dict with keys:
        'corrected_image' : str
        'method'          : str
        'applied'         : bool   False when method='none'
    """
    os.makedirs(outdir, exist_ok=True)
    out_corr = _out(outdir, image, "GradCorr")

    if method == "none" or grad_file is None:
        warnings.warn(
            "Gradient nonlinearity correction skipped: no gradient coefficient "
            "file provided.  Geometric accuracy may be reduced at the image "
            "periphery (>10 cm from isocentre).  Obtain the gradient warp "
            "coefficients from your scanner vendor.",
            UserWarning,
            stacklevel=2,
        )
        shutil.copy(image, out_corr)
        return {"corrected_image": out_corr, "method": "none", "applied": False}

    if method == "warp":
        # Apply a pre-computed displacement field via ANTs
        logger.info(f"[GradCorr] Applying displacement field: {Path(grad_file).name} …")
        fixed = ants.image_read(image)
        warped = ants.apply_transforms(
            fixed=fixed,
            moving=fixed,
            transformlist=[grad_file],
            interpolator="linear",
        )
        arr, sp, or_, meta = _load(image)
        _save(
            warped.numpy(),
            sp,
            or_,
            out_corr,
            {**meta, "GradientNonlinearityCorrection": "DisplacementField", "WarpFile": grad_file},
        )

    elif method == "coefficients":
        # Full spherical-harmonic expansion — requires GradUnwarp (HCP tool)
        gradunwarp = shutil.which("gradient_unwarp.py")
        if gradunwarp is None:
            raise RuntimeError(
                "gradient_unwarp.py not found in PATH.  "
                "Install the HCP gradunwarp tool: "
                "https://github.com/Washington-University/gradunwarp"
            )
        logger.info(f"[GradCorr] HCP gradient_unwarp.py: {Path(image).name} …")
        try:
            subprocess.run(
                [
                    gradunwarp,
                    image,
                    out_corr,
                    "siemens",
                    "--gradfile",
                    grad_file,
                    "--warpout",
                    _out(outdir, image, "GradWarp"),
                ],
                check=True,
            )
        except subprocess.CalledProcessError as e:
            logger.warning(f"External tool failed: {e.cmd[0]}: {e}")

    else:
        raise ValueError(f"Unknown method '{method}'. Choose 'warp', 'coefficients', or 'none'.")

    logger.info(f"  Corrected image → {Path(out_corr).name}")
    return {"corrected_image": out_corr, "method": method, "applied": True}


# ============================================================================
# 5. B0 distortion correction (EPI)
# ============================================================================


def correct_b0_distortion(
    dwi_image: str,
    outdir: str,
    method: str = "topup",
    fieldmap: str | None = None,
    fieldmap_mag: str | None = None,
    phase_encoding_dir: str = "j",
    total_readout_time: float = 0.05,
    blip_up: str | None = None,
    blip_down: str | None = None,
    brain_mask: str | None = None,
    t1w: str | None = None,
    t1w_mask: str | None = None,
) -> dict:
    """
    Correct susceptibility-induced geometric distortion in EPI sequences.

    Physics
    -------
    EPI (echo planar imaging — used for DWI, fMRI, DSC) encodes k-space with
    very short gradient pulses and a long readout train.  Local B0
    inhomogeneities (from tissue/air susceptibility differences) accumulate
    phase error proportional to their magnitude × readout time.  Since EPI
    encodes the phase direction slowly (one line per TR), the phase direction
    is disproportionately affected: typical distortion is 5–30 mm near the
    frontal sinuses and temporal lobes.

    The distortion field δ(r) maps true position r to observed position r':
        r' = r + δ(r) × readout_time × γ × ΔB0(r) / (2π)

    Correction methods
    ------------------
    'topup' (default) — FSL topup: requires two EPI volumes acquired with
        reversed phase-encoding polarity (blip-up and blip-down).  The field
        is estimated from the geometric mismatch between the two volumes.
        Most accurate method; standard in HCP and UK Biobank preprocessing.

    'fieldmap' — uses a separately acquired B0 fieldmap (phase difference
        image in radians + magnitude for brain extraction).  Less accurate
        than topup but requires only one EPI acquisition.

    'syn' — fieldmap-less: registers the EPI to the subject's T1w with a
        deformation restricted to the phase-encode axis (SyN-SDC, Wang et al.
        2017; see ``preprocessing.distortion.correct_distortion_syn``).  No
        additional acquisition needed; least accurate of the three.

    Parameters
    ----------
    dwi_image : str
        4-D EPI NIfTI to correct.
    outdir : str
    method : str
        'topup', 'fieldmap', or 'syn'.
    fieldmap : str or None
        Path to B0 fieldmap in rad/s (for method='fieldmap').
    fieldmap_mag : str or None
        Magnitude image accompanying the fieldmap (for brain extraction).
    phase_encoding_dir : str
        Phase encoding direction: 'i', 'j', 'k', or with '-' suffix for
        reversed (e.g. 'j-').  'j' = A→P (most common for brain EPI).
    total_readout_time : float
        EPI total readout time in seconds.  Extracted from BIDS JSON sidecar
        if a .json file matching the NIfTI name is present.
        Typical values: 0.03–0.08 s.
    blip_up : str or None
        Path to phase-forward (blip-up) b=0 volume (for method='topup').
    blip_down : str or None
        Path to phase-reversed (blip-down) b=0 volume (for method='topup').
    brain_mask : str or None
        Brain mask (for method='topup').
    t1w : str or None
        The subject's T1w image (for method='syn').
    t1w_mask : str or None
        Brain mask on the T1w grid (optional, for method='syn').

    Returns
    -------
    dict with keys:
        'corrected_image'  : str
        'fieldmap_hz'      : str   estimated field in Hz (method='topup': a
                                   path; method='syn': an array)
        'shift_vox'        : array shift along PE in voxels ('fieldmap', 'syn')
        'method'           : str
    """
    os.makedirs(outdir, exist_ok=True)
    out_corr = _out(outdir, dwi_image, "B0corr")

    # Try to read TotalReadoutTime from sidecar
    _, sp, or_, meta = _load(dwi_image)
    trt = meta.get("TotalReadoutTime", total_readout_time)

    if method == "topup":
        topup_exe = _require_fsl("topup")
        apply_exe = _require_fsl("applytopup")
        if blip_up is None or blip_down is None:
            raise ValueError(
                "method='topup' requires blip_up and blip_down b=0 images.  "
                "Acquire one EPI volume with standard phase encoding and one "
                "with reversed phase encoding (e.g. A→P and P→A)."
            )

        logger.info(f"[B0corr] FSL topup ({phase_encoding_dir}) …")

        # Write acqparams.txt  (FSL topup format: [x y z readout_time])
        pe_vecs = {
            "i": [1, 0, 0],
            "i-": [-1, 0, 0],
            "j": [0, 1, 0],
            "j-": [0, -1, 0],
            "k": [0, 0, 1],
            "k-": [0, 0, -1],
        }
        if phase_encoding_dir not in pe_vecs:
            raise ValueError(
                f"Unrecognised phase_encoding_dir '{phase_encoding_dir}'. "
                f"Choose from: {list(pe_vecs.keys())}"
            )
        pe_fwd = pe_vecs[phase_encoding_dir]
        pe_rev = [-v for v in pe_fwd]

        acqparams = os.path.join(outdir, "acqparams.txt")
        with open(acqparams, "w") as fh:
            fh.write(" ".join(map(str, pe_fwd)) + f" {trt:.6f}\n")
            fh.write(" ".join(map(str, pe_rev)) + f" {trt:.6f}\n")

        # Merge blip-up and blip-down b=0 volumes
        merged_b0 = os.path.join(outdir, "merged_b0.nii.gz")
        fslmerge = _require_fsl("fslmerge")
        try:
            subprocess.run([fslmerge, "-t", merged_b0, blip_up, blip_down], check=True)
        except subprocess.CalledProcessError as e:
            logger.warning(f"External tool failed: {e.cmd[0]}: {e}")

        # Run topup
        topup_base = os.path.join(outdir, "topup")
        fieldmap_hz = os.path.join(outdir, "fieldmap_hz.nii.gz")
        try:
            subprocess.run(
                [
                    topup_exe,
                    f"--imain={merged_b0}",
                    f"--datain={acqparams}",
                    "--config=b02b0.cnf",
                    f"--out={topup_base}",
                    f"--fout={fieldmap_hz}",
                    "--verbose",
                ],
                check=True,
            )
        except subprocess.CalledProcessError as e:
            logger.warning(f"External tool failed: {e.cmd[0]}: {e}")

        # Apply topup to the full DWI series
        index_file = os.path.join(outdir, "index.txt")
        n_vols = (
            ants.image_read(dwi_image).shape[3] if ants.image_read(dwi_image).dimension == 4 else 1
        )
        with open(index_file, "w") as fh:
            fh.write(" ".join(["1"] * n_vols) + "\n")

        apply_args = [
            apply_exe,
            f"--imain={dwi_image}",
            f"--datain={acqparams}",
            f"--inindex={index_file}",
            f"--topup={topup_base}",
            f"--out={out_corr}",
            "--method=jac",
        ]
        if brain_mask:
            apply_args.append(f"--mask={brain_mask}")
        try:
            subprocess.run(apply_args, check=True)
        except subprocess.CalledProcessError as e:
            logger.warning(f"External tool failed: {e.cmd[0]}: {e}")

        _save(
            ants.image_read(out_corr).numpy(),
            sp,
            or_,
            out_corr,
            {
                **meta,
                "B0DistortionCorrection": "FSL-topup",
                "PhaseEncodingDirection": phase_encoding_dir,
                "TotalReadoutTime": trt,
            },
        )

        return {"corrected_image": out_corr, "fieldmap_hz": fieldmap_hz, "method": "topup"}

    elif method in ("fieldmap", "syn"):
        from mri_suite.preprocessing.distortion import (
            correct_distortion_fieldmap,
            correct_distortion_syn,
        )

        pe = meta.get("PhaseEncodingDirection", phase_encoding_dir)
        if method == "fieldmap":
            if fieldmap is None:
                raise ValueError("method='fieldmap' requires fieldmap path (rad/s).")
            logger.info("[B0corr] Fieldmap-based distortion correction …")
            res = correct_distortion_fieldmap(
                dwi_image,
                fieldmap,
                phase_encoding_dir=pe,
                total_readout_time=trt,
                fieldmap_units="rad/s",
            )
            label = "Fieldmap"
        else:
            if t1w is None:
                raise ValueError("method='syn' requires the subject's T1w image (t1w=).")
            logger.info("[B0corr] Fieldmap-less SyN distortion correction …")
            res = correct_distortion_syn(
                dwi_image,
                t1w,
                phase_encoding_dir=pe,
                t1w_mask=t1w_mask,
                total_readout_time=trt,
            )
            label = "SyN-SDC (fieldmap-less)"
        save_nifti(
            res["corrected"],
            out_corr,
            reference=dwi_image,
            sidecar={
                **meta,
                "B0DistortionCorrection": label,
                "PhaseEncodingDirection": pe,
                "TotalReadoutTime": trt,
            },
        )
        out = {"corrected_image": out_corr, "method": method, "shift_vox": res["shift_vox"]}
        if method == "syn":
            out["fieldmap_hz"] = res["fieldmap_hz"]
        return out

    else:
        raise ValueError(f"Unknown method '{method}'. Choose 'topup', 'fieldmap', or 'syn'.")


# ============================================================================
# 10. B0 thermal drift correction
# ============================================================================


def correct_b0_drift(
    image: str,
    outdir: str = "./",
    navigator_indices: list[int] | None = None,
    method: str = "navigator",
) -> dict:
    """
    Correct scanner centre-frequency drift during long acquisitions.

    Physics
    -------
    The main B0 field drifts slowly during a scan session due to:
      - Gradient coil heating (eddy current heating of the cryostat)
      - Room temperature fluctuations
      - Magnet cryogen boil-off

    Typical drift rates: 0.1–2 Hz/min at 3T, faster in the first 15 minutes.
    Over a 30-minute acquisition this can accumulate to 30–60 Hz, equivalent
    to ~0.07–0.14 ppm — enough to shift the water-fat boundary by a voxel
    in spectroscopy or to cause apparent T2* lengthening in GRE sequences.

    Navigator correction:
      Interleaved navigator echoes (non-phase-encoded single FID or EPI line)
      measure the centre frequency at each TR.  A linear or polynomial fit
      to the navigator frequency track is applied to the main images.

    Volume-based correction (when no navigator):
      Register each volume rigidly to the first; the estimated translation
      in the frequency-encode direction approximates the frequency drift.

    Parameters
    ----------
    image : str
        4-D NIfTI (time series).
    outdir : str
    navigator_indices : list of int or None
        Indices of navigator volumes in the 4-D series (if interleaved).
        If None, a linear drift is estimated from volume registration.
    method : str
        'navigator' or 'registration'.

    Returns
    -------
    dict with keys:
        'corrected_image' : str
        'drift_hz'        : list of float   estimated drift at each volume (Hz)
        'method'          : str
    """
    os.makedirs(outdir, exist_ok=True)
    arr, sp, or_, meta = _load(image)

    if arr.ndim != 4:
        raise ValueError(f"Expected 4-D image, got {arr.ndim}-D.")

    nt = arr.shape[3]
    logger.info(f"[B0Drift] Estimating drift over {nt} volumes …")

    drift_hz = [0.0] * nt

    if method == "registration":
        # Estimate translational displacement of each volume relative to the first.
        # Translation along the frequency-encode axis (axis 0) is a proxy for B0
        # drift.  Converting voxels → Hz requires PixelBandwidth from the sidecar.
        bw_hz_per_vox = float(meta.get("PixelBandwidth", 0.0))
        fixed = to_ants(arr[..., 0].astype(np.float32), sp, or_)
        # Single registration pass: store warped images and extract drift estimate
        corrected = np.zeros_like(arr)
        corrected[..., 0] = arr[..., 0]
        for v in range(1, nt):
            moving = to_ants(arr[..., v].astype(np.float32), sp, or_)
            reg = ants.registration(
                fixed=fixed, moving=moving, type_of_transform="Translation", verbose=False
            )
            corrected[..., v] = reg["warpedmovout"].numpy()
            # Extract translation from the ITK transform file when available
            try:
                import itk

                tfm = itk.transformread(reg["fwdtransforms"][0])[0]
                params = list(tfm.GetParameters())
                # ITK Translation transform: params are [tx, ty, tz] in mm
                shift_mm = float(params[0])  # frequency-encode axis
                shift_vox = shift_mm / sp[0]  # mm → voxels
                drift_hz[v] = shift_vox * bw_hz_per_vox if bw_hz_per_vox else float("nan")
            except (ImportError, RuntimeError, ValueError, IndexError, AttributeError):
                # itk unavailable or transform not readable
                # Store nan to make clear this was not measured (not 0)
                drift_hz[v] = float("nan")

    else:
        warnings.warn(
            "Navigator-based drift correction requires interleaved navigator "
            "echoes that are typically not stored in standard NIfTI exports.  "
            "Falling back to registration-based correction.",
            UserWarning,
            stacklevel=2,
        )
        return correct_b0_drift(image, outdir, navigator_indices=None, method="registration")

    out_corr = _out(outdir, image, "DriftCorr")
    _save(
        corrected,
        sp,
        or_,
        out_corr,
        {**meta, "B0DriftCorrection": method, "EstimatedDriftHz": drift_hz},
    )
    logger.info(f"  Corrected image → {Path(out_corr).name}")
    return {"corrected_image": out_corr, "drift_hz": drift_hz, "method": method}
