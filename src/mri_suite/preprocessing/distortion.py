"""
distortion.py — EPI susceptibility distortion correction
=========================================================
EPI images are stretched and compressed along the phase-encode (PE) axis
wherever the B0 field is off resonance: a voxel with field offset ``f`` (Hz)
appears ``f × TotalReadoutTime`` voxels away from its true position, and the
signal piles up or thins out where that shift changes from voxel to voxel.

Functions
---------
correct_distortion_fieldmap   Undistort with a measured B0 field map.
correct_distortion_syn        Undistort without a field map or a reverse
                              phase-encode scan, by registering the EPI to the
                              subject's T1w with a deformation allowed only
                              along the PE axis ("SyN-SDC").
fieldmap_to_displacement      Convert a field map to the displacement field
                              that undoes the distortion.

``corrections_mri.correct_b0_distortion`` calls these for
``method="fieldmap"`` and ``method="syn"``; ``method="topup"`` (FSL) remains
the most accurate when a reverse phase-encode scan exists.

Conventions
-----------
``phase_encoding_dir`` uses BIDS ``PhaseEncodingDirection`` values: ``"i"``,
``"j"``, ``"k"`` (positive polarity) or ``"i-"``, ``"j-"``, ``"k-"``.  These
name *voxel* axes; the image direction matrix maps them to world space, so
oblique and flipped acquisitions are handled.  A positive field shifts signal
towards the positive PE direction (the FSL/BIDS convention).

References
----------
Jezzard P, Balaban RS. Correction for geometric distortion in echo planar
images from B0 field variations. Magn Reson Med 1995;34:65-73.

Wang S, Peterson DJ, Gatenby JC, et al. Evaluation of field map and nonlinear
registration methods for correction of susceptibility artifacts in diffusion
MRI. Front Neuroinform 2017;11:17.  (SyN-SDC; also used by fMRIPrep.)
"""

from __future__ import annotations

import logging
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from mri_suite.core.io import ImageGeometry, load_ants, save_nifti, to_ants

logger = logging.getLogger(__name__)

__all__ = [
    "correct_distortion_fieldmap",
    "correct_distortion_syn",
    "fieldmap_to_displacement",
]

_PE_AXES = {"i": 0, "j": 1, "k": 2}

# SyN-SDC settings.  Without total-field smoothing SyN over-fits contrast
# differences between EPI and T1w (on synthetic heads the shift error grew
# from 0.3 to 2.6 voxels with more iterations); these settings recovered known
# shifts to ~0.2 voxel and added < 0.4 voxel where there was no distortion.
_SYN_ITERATIONS = (100, 70, 50, 20)
_SYN_FLOW_SIGMA = 6.0
_SYN_TOTAL_SIGMA = 3.0


def _pe_axis(phase_encoding_dir: str) -> tuple[int, int]:
    """Return (voxel axis, polarity ±1) for a BIDS PhaseEncodingDirection."""
    pe = str(phase_encoding_dir).strip()
    if pe not in ("i", "j", "k", "i-", "j-", "k-"):
        raise ValueError(
            f"phase_encoding_dir must be one of i, j, k, i-, j-, k-; got {phase_encoding_dir!r}"
        )
    return _PE_AXES[pe[0]], (-1 if pe.endswith("-") else 1)


def _direction(img: Any) -> np.ndarray:
    return np.asarray(img.direction, dtype=float)[:3, :3]


def _stem(path: str | Path) -> str:
    return Path(path).name.split(".")[0]


def _as_3d_ants(img: Any) -> Any:
    """First volume of a 3-D or 4-D ANTs image, as a 3-D ANTs image."""
    import ants

    if img.dimension == 3:
        return img
    arr = img.numpy()[..., 0]
    return ants.from_numpy(
        arr, spacing=img.spacing[:3], origin=img.origin[:3], direction=_direction(img)
    )


def fieldmap_to_displacement(
    fieldmap_hz: Any,
    phase_encoding_dir: str,
    total_readout_time: float,
) -> tuple[Any, np.ndarray]:
    """
    Displacement field that undoes the distortion of a measured field map.

    Parameters
    ----------
    fieldmap_hz : ANTsImage
        B0 field offset in Hz, on the EPI grid.
    phase_encoding_dir : str
        BIDS PhaseEncodingDirection of the EPI (``"j"``, ``"j-"``, ...).
    total_readout_time : float
        BIDS TotalReadoutTime in seconds.

    Returns
    -------
    field : ANTsImage
        Vector image (3 components, world mm) for
        ``ants.transform_from_displacement_field``: the corrected image at x
        is the distorted image sampled at ``x + field(x)``.
    shift_vox : ndarray
        Signed shift along the PE voxel axis, in voxels.
    """
    import ants

    axis, sign = _pe_axis(phase_encoding_dir)
    if not total_readout_time or total_readout_time <= 0:
        raise ValueError("total_readout_time must be a positive number of seconds.")
    f = fieldmap_hz.numpy().astype(np.float64)
    shift_vox = sign * f * float(total_readout_time)
    step_world = _direction(fieldmap_hz)[:, axis] * float(fieldmap_hz.spacing[axis])
    disp = shift_vox[..., None] * step_world[None, None, None, :]
    field = ants.from_numpy(
        disp.astype(np.float32),
        spacing=fieldmap_hz.spacing[:3],
        origin=fieldmap_hz.origin[:3],
        direction=_direction(fieldmap_hz),
        has_components=True,
    )
    return field, shift_vox


def _apply_field(
    series: np.ndarray, ref: Any, field: Any, jac: np.ndarray | None, interpolation: str
) -> np.ndarray:
    """Warp every volume of ``series`` (x, y, z[, t]) through ``field``."""
    import ants

    tx = ants.transform_from_displacement_field(field)
    vols = series[..., None] if series.ndim == 3 else series
    out = np.empty(vols.shape, dtype=np.float32)
    for v in range(vols.shape[3]):
        im = to_ants(vols[..., v].astype(np.float32), like=ref)
        w = ants.apply_ants_transform_to_image(tx, im, ref, interpolation=interpolation).numpy()
        out[..., v] = w if jac is None else w * jac
    return out[..., 0] if series.ndim == 3 else out


def _jacobian_from_shift(shift_vox: np.ndarray, axis: int) -> np.ndarray:
    """Intensity modulation 1 + d(shift)/d(PE index), clipped at zero."""
    return np.clip(1.0 + np.gradient(shift_vox, axis=axis), 0.0, None).astype(np.float32)


def correct_distortion_fieldmap(
    epi: str,
    fieldmap: str,
    phase_encoding_dir: str = "j",
    total_readout_time: float | None = None,
    fieldmap_units: str = "rad/s",
    jacobian: bool = True,
    outdir: str | None = None,
) -> dict:
    """
    Undistort an EPI series with a measured B0 field map.

    Each voxel is moved back by ``f × TotalReadoutTime`` voxels along the PE
    axis (Jezzard & Balaban 1995).  With ``jacobian=True`` the intensities are
    also scaled by ``1 + ∂shift/∂y``, which undoes the pile-up and thinning of
    signal (FSL ``applytopup --method=jac`` does the same).

    Parameters
    ----------
    epi : str
        3-D or 4-D EPI NIfTI.
    fieldmap : str
        Field map NIfTI.  Resampled onto the EPI grid if its grid differs;
        it should already be aligned to the EPI.
    phase_encoding_dir : str
        BIDS PhaseEncodingDirection of the EPI.  Read from the EPI sidecar
        when present.
    total_readout_time : float or None
        Seconds.  Read from the EPI sidecar (``TotalReadoutTime``) when None.
    fieldmap_units : {"rad/s", "Hz"}
    jacobian : bool
        Apply the intensity (Jacobian) correction.
    outdir : str or None
        If given, writes ``<stem>_sdc.nii.gz`` and ``<stem>_sdc-shift.nii.gz``
        (shift in voxels along the PE axis).

    Returns
    -------
    dict with ``corrected`` (array), ``shift_vox`` (array), ``max_shift_vox``,
    ``corrected_path`` and ``shift_path`` (None without ``outdir``).
    """
    import ants

    from mri_suite.core.io import load_sidecar

    meta = load_sidecar(epi)
    phase_encoding_dir = meta.get("PhaseEncodingDirection", phase_encoding_dir)
    trt = total_readout_time if total_readout_time is not None else meta.get("TotalReadoutTime")
    if trt is None:
        raise ValueError("total_readout_time is required (not found in the EPI sidecar).")
    if fieldmap_units not in ("rad/s", "Hz"):
        raise ValueError("fieldmap_units must be 'rad/s' or 'Hz'.")
    axis, _ = _pe_axis(phase_encoding_dir)

    epi_img, arr, _, _ = load_ants(epi)
    ref = _as_3d_ants(epi_img)
    fm = ants.image_read(str(fieldmap))
    fm = _as_3d_ants(fm)
    if (
        fm.shape != ref.shape
        or not np.allclose(fm.spacing, ref.spacing)
        or not np.allclose(fm.origin, ref.origin)
        or not np.allclose(_direction(fm), _direction(ref))
    ):
        fm = ants.resample_image_to_target(fm, ref, interp_type="linear")
    fm_hz = fm.numpy().astype(np.float64)
    if fieldmap_units == "rad/s":
        fm_hz = fm_hz / (2.0 * np.pi)
    fm_hz_img = to_ants(fm_hz.astype(np.float32), like=ref)

    field, shift_vox = fieldmap_to_displacement(fm_hz_img, phase_encoding_dir, float(trt))
    jac = _jacobian_from_shift(shift_vox, axis) if jacobian else None
    corrected = _apply_field(arr, ref, field, jac, "linear")

    out_path = shift_path = None
    if outdir is not None:
        Path(outdir).mkdir(parents=True, exist_ok=True)
        out_path = str(Path(outdir) / f"{_stem(epi)}_sdc.nii.gz")
        shift_path = str(Path(outdir) / f"{_stem(epi)}_sdc-shift.nii.gz")
        side = {
            **meta,
            "B0DistortionCorrection": "Fieldmap",
            "PhaseEncodingDirection": phase_encoding_dir,
            "TotalReadoutTime": float(trt),
            "JacobianModulation": bool(jacobian),
        }
        save_nifti(corrected, out_path, reference=epi, sidecar=side)
        save_nifti(
            shift_vox.astype(np.float32),
            shift_path,
            geometry=ImageGeometry.from_ants(ref),
            sidecar={"Units": "voxels along PE", "PhaseEncodingDirection": phase_encoding_dir},
        )
    return {
        "corrected": corrected,
        "shift_vox": shift_vox,
        "max_shift_vox": float(np.abs(shift_vox).max()),
        "corrected_path": out_path,
        "shift_path": shift_path,
    }


def correct_distortion_syn(
    epi: str,
    t1w: str,
    phase_encoding_dir: str = "j",
    t1w_mask: str | None = None,
    reference_volume: int = 0,
    total_readout_time: float | None = None,
    jacobian: bool = True,
    metric: str = "mattes",
    outdir: str | None = None,
) -> dict:
    """
    Fieldmap-less distortion correction ("SyN-SDC").

    For EPI without a field map or a reverse phase-encode scan.  The subject's
    T1w is first aligned rigidly to the EPI reference volume, then the EPI is
    registered to it with SyN restricted to the PE axis, so the deformation
    can only stretch and compress along the direction the distortion acts in
    (Wang et al. 2017; the same idea as fMRIPrep's fieldmap-less option).  The
    warp is applied to every volume.

    Less accurate than ``topup`` or a measured field map: the registration
    has to tell distortion from contrast differences, and it can only see a
    shift where the anatomy has edges along the PE axis, so it underestimates
    distortion in regions of uniform tissue.  It is still much better than no
    correction near the sinuses and temporal lobes.  Check the estimated
    field map (``fieldmap_hz``) for plausibility.

    Parameters
    ----------
    epi : str
        3-D or 4-D EPI NIfTI (DWI, fMRI, ASL, DSC).
    t1w : str
        The subject's T1w (any grid; skull-stripped works best).
    phase_encoding_dir : str
        BIDS PhaseEncodingDirection.  Read from the EPI sidecar when present.
        Only the axis matters here, not its polarity.
    t1w_mask : str or None
        Brain mask on the T1w grid; restricts the registration metric.
    reference_volume : int
        Volume of a 4-D EPI used for the registration (the b=0 for DWI).
    total_readout_time : float or None
        Seconds; read from the sidecar when None.  Only needed for the
        estimated field map in Hz.
    jacobian : bool
        Scale intensities by the warp's Jacobian determinant.
    metric : str
        SyN similarity metric; ``"mattes"`` (mutual information) copes with
        the different contrast of EPI and T1w.  ``"CC"`` can work better if
        the T1w is contrast-inverted first.
    outdir : str or None
        If given, writes ``<stem>_sdc.nii.gz``, the warp
        (``<stem>_sdc-warp.nii.gz``) and, with a readout time, the estimated
        field map (``<stem>_sdc-fieldmap.nii.gz``, Hz).

    Returns
    -------
    dict with ``corrected``, ``shift_vox`` (estimated shift along PE),
    ``fieldmap_hz`` (None without a readout time), ``t1w_in_epi`` (array) and
    the output paths (None without ``outdir``).
    """
    import ants

    from mri_suite.core.io import load_sidecar
    from mri_suite.preprocessing.motion import rigid_register

    meta = load_sidecar(epi)
    phase_encoding_dir = meta.get("PhaseEncodingDirection", phase_encoding_dir)
    trt = total_readout_time if total_readout_time is not None else meta.get("TotalReadoutTime")
    axis, sign = _pe_axis(phase_encoding_dir)

    epi_img, arr, _, _ = load_ants(epi)
    if arr.ndim == 4:
        if not 0 <= reference_volume < arr.shape[3]:
            raise ValueError(f"reference_volume {reference_volume} out of range")
        ref_arr = arr[..., reference_volume]
    else:
        ref_arr = arr
    ref = ants.from_numpy(
        ref_arr.astype(np.float32),
        spacing=epi_img.spacing[:3],
        origin=epi_img.origin[:3],
        direction=_direction(epi_img),
    )

    t1 = _as_3d_ants(ants.image_read(str(t1w)))
    t1_mask = ants.image_read(str(t1w_mask)) if t1w_mask is not None else None

    # 1. T1w → EPI, rigid (mutual information copes with the contrast).
    rig = rigid_register(ref, t1)
    t1_epi = rig["warpedmovout"]
    mask_epi = None
    if t1_mask is not None:
        mask_epi = ants.apply_transforms(
            ref, t1_mask, rig["fwdtransforms"], interpolator="nearestNeighbor"
        )

    # 2. EPI → T1w(in EPI grid), SyN restricted to the PE axis in world space.
    pe_world = _direction(ref)[:, axis]
    k = int(np.argmax(np.abs(pe_world)))
    tilt = float(np.degrees(np.arccos(min(1.0, abs(pe_world[k])))))
    if tilt > 25.0:
        warnings.warn(
            f"The phase-encode axis is {tilt:.0f}° from the nearest world axis; "
            "the SyN deformation is restricted to that world axis, so the "
            "correction is approximate for this oblique acquisition.",
            UserWarning,
            stacklevel=2,
        )
    restrict = tuple(1.0 if i == k else 0.0 for i in range(3))
    with tempfile.TemporaryDirectory() as tmp:
        reg = ants.registration(
            fixed=t1_epi,
            moving=ref,
            type_of_transform="SyNOnly",
            syn_metric=metric,
            mask=mask_epi,
            restrict_transformation=restrict,
            reg_iterations=_SYN_ITERATIONS,
            flow_sigma=_SYN_FLOW_SIGMA,
            total_sigma=_SYN_TOTAL_SIGMA,
            outprefix=str(Path(tmp) / "sdc_"),
            random_seed=1,
            verbose=False,
        )
        warp_file = next(f for f in reg["fwdtransforms"] if f.endswith(".nii.gz"))
        warp = ants.image_read(warp_file)
        jac = None
        if jacobian:
            jac = ants.create_jacobian_determinant_image(ref, warp_file, do_log=False).numpy()
            jac = np.clip(jac, 0.0, None).astype(np.float32)

    disp = warp.numpy()  # (x, y, z, 3), world mm
    step_world = _direction(ref)[:, axis] * float(ref.spacing[axis])
    # Correction samples the EPI at x + disp; the distortion shift is the same.
    shift_vox = (disp @ step_world) / float(step_world @ step_world)
    fieldmap_hz = None if not trt else (sign * shift_vox / float(trt))
    corrected = _apply_field(arr, ref, warp, jac, "linear")

    paths: dict[str, str | None] = {
        "corrected_path": None,
        "warp_path": None,
        "fieldmap_path": None,
    }
    if outdir is not None:
        Path(outdir).mkdir(parents=True, exist_ok=True)
        stem = _stem(epi)
        corrected_path = str(Path(outdir) / f"{stem}_sdc.nii.gz")
        paths["corrected_path"] = corrected_path
        side = {
            **meta,
            "B0DistortionCorrection": "SyN-SDC (fieldmap-less)",
            "PhaseEncodingDirection": phase_encoding_dir,
            "SDCMetric": metric,
            "JacobianModulation": bool(jacobian),
            "SDCReferenceT1w": str(t1w),
        }
        save_nifti(corrected, corrected_path, reference=epi, sidecar=side)
        warp_path = str(Path(outdir) / f"{stem}_sdc-warp.nii.gz")
        paths["warp_path"] = warp_path
        ants.image_write(warp, warp_path)
        if fieldmap_hz is not None and trt is not None:
            fieldmap_path = str(Path(outdir) / f"{stem}_sdc-fieldmap.nii.gz")
            paths["fieldmap_path"] = fieldmap_path
            save_nifti(
                fieldmap_hz.astype(np.float32),
                fieldmap_path,
                geometry=ImageGeometry.from_ants(ref),
                sidecar={
                    "Units": "Hz",
                    "Description": "Field map estimated by SyN-SDC",
                    "TotalReadoutTime": float(trt),
                },
            )
    return {
        "corrected": corrected,
        "shift_vox": shift_vox,
        "fieldmap_hz": fieldmap_hz,
        "t1w_in_epi": t1_epi.numpy(),
        "phase_encoding_dir": phase_encoding_dir,
        **paths,
    }
