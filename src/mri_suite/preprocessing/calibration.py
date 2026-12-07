"""
calibration.py — Phantom-based map calibration and cross-session intensity calibration
======================================================================================

Functions
---------
fit_phantom_calibration
    Fit a scanner's bias in a quantitative map (T1, T2, ...) from phantom
    spheres of known value (NIST/CaliberMRI system phantom by default).
apply_calibration
    Correct a subject's map with that fit; the calibration is recorded in the
    output's sidecar.
calibrate_intensity
    Match a weighted image's intensities to a reference scan of the same
    subject and protocol (e.g. baseline of a longitudinal study), by a robust
    linear fit or a quantile mapping.

Phantom calibration
-------------------
Measured values are modelled as a function of the reference values:

* ``"log"`` (default): measured = exp(β) · referenceᵅ, a straight line in
  log–log space.  Relaxation times span two decades (T1 22–1989 ms in the NIST
  phantom), and most sequence biases (B1, slice profile, imperfect spoiling)
  are closer to proportional than additive, so this fits the whole range with
  two parameters.
* ``"linear"``: measured = a · reference + b, for a narrow range of values.

The calibration inverts that model.  Fit only over the range of values your
tissue spans (``value_range``): spheres far outside it can pull the fit, and
a calibration should not be extrapolated far beyond the spheres used.

A calibration is valid for the scanner, coil, protocol and software version
it was measured with.  Record it (it is a JSON-serialisable dict) and re-measure
after upgrades.

References
----------
Stupic KF, Ainslie M, Boss MA, et al. (2021).  A standard system phantom for
    magnetic resonance imaging.  Magn Reson Med 86(3):1194-1211.
Keenan KE, Ainslie M, Barker AJ, et al. (2018).  Quantitative magnetic
    resonance imaging phantoms: a review and the need for a system phantom.
    Magn Reson Med 79(1):48-61.
"""

from __future__ import annotations

import datetime as _dt
import logging
from pathlib import Path
from typing import Any

import numpy as np

from mri_suite.core.io import load_image, save_nifti

logger = logging.getLogger(__name__)

__all__ = ["fit_phantom_calibration", "apply_calibration", "calibrate_intensity"]


def _sphere_values(measured, sphere_masks) -> dict[int, float]:
    if isinstance(measured, dict):
        return {int(k): float(v) for k, v in measured.items()}
    arr = load_image(measured, dtype=np.float64)
    if sphere_masks is None:
        raise ValueError("sphere_masks is required when measured is a map")
    out = {}
    for sid, m in sphere_masks.items():
        m = np.asarray(load_image(m, dtype=None)) != 0
        if m.shape != arr.shape:
            raise ValueError(f"sphere_masks[{sid}] shape {m.shape} != map shape {arr.shape}")
        v = arr[m]
        v = v[np.isfinite(v)]
        out[int(sid)] = float(np.median(v)) if v.size else float("nan")
    return out


def fit_phantom_calibration(
    measured: dict[int, float] | str | Path | np.ndarray,
    reference: dict[int, float] | None = None,
    sphere_masks: dict[int, Any] | None = None,
    quantity: str = "T1",
    model: str = "log",
    value_range: tuple[float, float] | None = None,
    field_T: float = 3.0,
    label: str = "",
) -> dict[str, Any]:
    """
    Fit a calibration from phantom spheres of known value.

    Parameters
    ----------
    measured : dict {sphere: value} or a map (path/array) with ``sphere_masks``
        Values measured on the scanner with the protocol to calibrate.  From a
        map, each sphere's median is used.
    reference : dict {sphere: value}, optional
        True values.  Default: the built-in NIST/CaliberMRI 3 T table for
        ``quantity`` (``mri_suite.qc.phantom_qc``); pass the values from your
        phantom's certificate (they depend on temperature and lot) when you
        have them.
    sphere_masks : dict {sphere: mask}, optional
        Needed when ``measured`` is a map.
    quantity : {"T1", "T2"} or any name when ``reference`` is given
    model : {"log", "linear"}
        See the module notes.
    value_range : (low, high), optional
        Use only spheres whose reference value lies in this range.
    field_T : float
        Recorded with the calibration; the built-in tables are for 3 T.
    label : str
        Free text stored with the calibration (scanner, coil, protocol).

    Returns
    -------
    dict (JSON-serialisable)
        ``model``, ``coefficients`` (``alpha``, ``beta`` for log; ``a``, ``b``
        for linear), ``quantity``, ``spheres`` used, ``reference``,
        ``measured``, ``error_pct_before`` and ``error_pct_after`` per sphere,
        ``mean_abs_error_pct_before``/``_after``, ``value_range``,
        ``field_T``, ``label``, ``created``.
    """
    if model not in ("log", "linear"):
        raise ValueError("model must be 'log' or 'linear'")
    q = quantity.upper() if reference is None else quantity
    if reference is None:
        from mri_suite.qc.phantom_qc import NIST_T1_REFERENCE_3T_MS, NIST_T2_REFERENCE_3T_MS

        tables = {"T1": NIST_T1_REFERENCE_3T_MS, "T2": NIST_T2_REFERENCE_3T_MS}
        if q not in tables:
            raise ValueError("quantity must be 'T1' or 'T2' without a reference table")
        reference = tables[q]
        if field_T != 3.0:
            logger.warning("[Calibration] built-in NIST values are for 3 T; field_T=%g", field_T)
    meas = _sphere_values(measured, sphere_masks)
    ids = sorted(
        s
        for s in meas
        if s in reference
        and np.isfinite(meas[s])
        and meas[s] > 0
        and reference[s] > 0
        and (value_range is None or value_range[0] <= reference[s] <= value_range[1])
    )
    if len(ids) < 3:
        raise ValueError(f"need at least 3 usable spheres, have {len(ids)}")
    x = np.array([float(reference[s]) for s in ids])
    y = np.array([meas[s] for s in ids])
    if model == "log":
        alpha, beta = np.polyfit(np.log(x), np.log(y), 1)
        coef = {"alpha": float(alpha), "beta": float(beta)}
    else:
        a, b = np.polyfit(x, y, 1)
        coef = {"a": float(a), "b": float(b)}
    cal: dict[str, Any] = {
        "model": model,
        "coefficients": coef,
        "quantity": q,
        "spheres": ids,
        "reference": {s: float(reference[s]) for s in ids},
        "measured": {s: float(meas[s]) for s in ids},
        "value_range": None if value_range is None else [float(v) for v in value_range],
        "field_T": float(field_T),
        "label": label,
        "created": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
    }
    corrected = _invert(y, cal)
    cal["error_pct_before"] = {s: float(100 * (m - r) / r) for s, m, r in zip(ids, y, x)}
    cal["error_pct_after"] = {s: float(100 * (c - r) / r) for s, c, r in zip(ids, corrected, x)}
    cal["mean_abs_error_pct_before"] = float(
        np.mean(np.abs(list(cal["error_pct_before"].values())))
    )
    cal["mean_abs_error_pct_after"] = float(np.mean(np.abs(list(cal["error_pct_after"].values()))))
    logger.info(
        "[Calibration] %s %s fit on %d spheres: mean |error| %.1f%% → %.1f%%",
        q,
        model,
        len(ids),
        cal["mean_abs_error_pct_before"],
        cal["mean_abs_error_pct_after"],
    )
    return cal


def _invert(values: np.ndarray, cal: dict[str, Any]) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    c = cal["coefficients"]
    if cal["model"] == "log":
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.exp((np.log(v) - c["beta"]) / c["alpha"])
        return np.where(v > 0, out, np.nan)
    if cal["model"] == "linear":
        return (v - c["b"]) / c["a"]
    raise ValueError(f"unknown calibration model {cal['model']!r}")


def apply_calibration(
    image: str | Path | np.ndarray,
    calibration: dict[str, Any],
    outdir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Correct a quantitative map with a phantom calibration.

    Parameters
    ----------
    image : path or array
        A map in the same units and from the same protocol as the phantom
        measurement.
    calibration : dict
        From :func:`fit_phantom_calibration` (or the same dict read back from
        JSON).
    outdir : optional
        Write ``<stem>_calibrated.nii.gz``; the sidecar records the
        calibration (model, coefficients, spheres, label, date).

    Returns
    -------
    dict
        ``calibrated`` — array (NaN where the log model meets values ≤ 0),
        ``n_outside_range`` — voxels beyond the reference range of the spheres
        used (extrapolated), ``calibrated_path`` (with ``outdir``).
    """
    data = load_image(image, dtype=np.float64)
    out = _invert(data, calibration)
    ref = np.asarray(list(calibration["reference"].values()), dtype=float)
    finite = np.isfinite(out) & (data != 0)
    outside = int(np.sum(finite & ((out < ref.min()) | (out > ref.max()))))
    if outside:
        logger.info(
            "[Calibration] %d voxels beyond the calibrated range %.4g–%.4g",
            outside,
            ref.min(),
            ref.max(),
        )
    result: dict[str, Any] = {"calibrated": out.astype(np.float32), "n_outside_range": outside}
    if outdir is not None:
        if not isinstance(image, (str, Path)):
            raise ValueError("outdir needs image to be a file path (for its geometry)")
        name = Path(image).name
        stem = name[:-7] if name.endswith(".nii.gz") else Path(name).stem
        path = Path(outdir) / f"{stem}_calibrated.nii.gz"
        keep = (
            "model",
            "coefficients",
            "quantity",
            "spheres",
            "value_range",
            "field_T",
            "label",
            "created",
            "mean_abs_error_pct_before",
            "mean_abs_error_pct_after",
        )
        save_nifti(
            result["calibrated"],
            path,
            reference=image,
            sidecar={"PhantomCalibration": {k: calibration.get(k) for k in keep}},
        )
        result["calibrated_path"] = str(path)
    return result


def calibrate_intensity(
    image: str | Path | np.ndarray,
    reference_image: str | Path | np.ndarray,
    mask: str | Path | np.ndarray | None = None,
    reference_mask: str | Path | np.ndarray | None = None,
    method: str = "linear",
    quantiles: tuple[float, ...] = tuple(np.linspace(5, 95, 19)),
    outdir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Match a weighted image's intensities to a reference scan.

    Use it to remove scanner gain and drift between sessions of the same
    subject and protocol (e.g. follow-up to baseline) before comparing
    signal intensities.  It compares intensity *distributions* in the masks,
    so the two images need not be registered — but the masks should cover the
    same anatomy, and real change between sessions (a growing lesion) should
    be small relative to the masked volume or masked out.

    Parameters
    ----------
    image, reference_image : path or array
    mask, reference_mask : path or array, optional
        Region measured in each image (default: nonzero voxels; the reference
        mask defaults to ``mask`` when shapes match).
    method : {"linear", "quantile"}
        "linear": reference ≈ a · image + b, least squares on matching
        quantiles (removes gain and offset; robust to a few changed voxels).
        "quantile": piecewise-linear mapping of the quantiles onto the
        reference's (also removes nonlinear differences, but can absorb real
        change).
    quantiles : percentiles used for the fit
    outdir : optional
        Write ``<stem>_intensitycal.nii.gz`` with the mapping in the sidecar.

    Returns
    -------
    dict
        ``calibrated``, ``method``, ``a``/``b`` (linear) or
        ``image_quantiles``/``reference_quantiles`` (quantile),
        ``calibrated_path``.
    """
    if method not in ("linear", "quantile"):
        raise ValueError("method must be 'linear' or 'quantile'")
    q = np.asarray(quantiles, dtype=float)
    if q.ndim != 1 or q.size < 3 or np.any(np.diff(q) <= 0) or q[0] < 0 or q[-1] > 100:
        raise ValueError("quantiles must be ≥ 3 increasing percentiles in [0, 100]")
    data = load_image(image, dtype=np.float64)
    ref = load_image(reference_image, dtype=np.float64)

    def _mask(m, arr):
        if m is None:
            return np.isfinite(arr) & (arr != 0)
        mm = np.asarray(load_image(m, dtype=None)) != 0
        if mm.shape != arr.shape:
            raise ValueError(f"mask shape {mm.shape} does not match image {arr.shape}")
        return mm & np.isfinite(arr)

    m = _mask(mask, data)
    if reference_mask is None and mask is not None and ref.shape == data.shape:
        reference_mask = mask
    rm = _mask(reference_mask, ref)
    if m.sum() < 10 or rm.sum() < 10:
        raise ValueError("masks need at least 10 voxels")
    xi = np.percentile(data[m], q)
    xr = np.percentile(ref[rm], q)
    params: dict[str, Any] = {"method": method}
    if method == "linear":
        a, b = np.polyfit(xi, xr, 1)
        if not a > 0:
            raise ValueError("intensity mapping is not increasing; check the masks")
        out = a * data + b
        params.update(a=float(a), b=float(b))
    else:
        xi_s = np.maximum.accumulate(xi + np.arange(xi.size) * 1e-9 * max(abs(xi[-1]), 1.0))
        out = np.interp(data, xi_s, xr)
        lo = (xr[1] - xr[0]) / (xi_s[1] - xi_s[0])
        hi = (xr[-1] - xr[-2]) / (xi_s[-1] - xi_s[-2])
        out = np.where(data < xi_s[0], xr[0] + (data - xi_s[0]) * lo, out)
        out = np.where(data > xi_s[-1], xr[-1] + (data - xi_s[-1]) * hi, out)
        params.update(image_quantiles=xi.tolist(), reference_quantiles=xr.tolist())
    out = np.where(data == 0, 0.0, out)  # keep zero-filled background zero
    result: dict[str, Any] = {"calibrated": out.astype(np.float32), **params}
    if outdir is not None:
        if not isinstance(image, (str, Path)):
            raise ValueError("outdir needs image to be a file path (for its geometry)")
        name = Path(image).name
        stem = name[:-7] if name.endswith(".nii.gz") else Path(name).stem
        path = Path(outdir) / f"{stem}_intensitycal.nii.gz"
        side = {"IntensityCalibration": dict(params)}
        if isinstance(reference_image, (str, Path)):
            side["IntensityCalibration"]["Reference"] = str(reference_image)
        save_nifti(result["calibrated"], path, reference=image, sidecar=side)
        result["calibrated_path"] = str(path)
    return result
