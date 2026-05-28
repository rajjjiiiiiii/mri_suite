"""
dsc_mapping.py — Dynamic Susceptibility Contrast (DSC) Perfusion MRI
=====================================================================
Estimates CBF, CBV, and MTT from T2* signal drop during first-pass
gadolinium contrast.  DSC complements DCE-MRI in oncology and stroke:
DSC measures blood flow via the first-pass bolus; DCE measures vascular
permeability via tracer kinetics.

Pipeline
--------
  1. Signal-to-concentration conversion  ΔR2*(t) = -ln(S(t)/S0) / TE
  2. AIF detection from a high-ΔR2* ROI (e.g. MCA territory)
  3. Deconvolution: Ct(t) = CBF · (AIF ⊛ h(t))  where h is the residue function
  4. CBF  = max(R(t))     [mL/100g/min]
  5. CBV  = ∫ Ct dt / ∫ AIF dt     [mL/100g]
  6. MTT  = CBV / CBF              [s]

Deconvolution methods
---------------------
  svd       Standard circular SVD (Ostergaard 1996) — fast, widely validated
  csvd      Block-circulant SVD (Wu 2003) — corrects delay/dispersion

References
----------
Ostergaard L et al. (1996). High resolution measurement of cerebral blood
flow using intravascular tracer bolus passages. MRM 36(5):715-725.

Wu O et al. (2003). Tracer arrival timing-insensitive technique for
estimating flow in MR perfusion-weighted imaging using singular value
decomposition with a block-circulant deconvolution matrix. MRM 50(1):164-174.

Boxerman JL et al. (2020). Consensus recommendations for a dynamic
susceptibility contrast MRI protocol for use in high-grade gliomas.
Neuro Oncol 22(9):1262-1275.
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from pathlib import Path

import ants
import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "calculate_dsc",
    "signal_to_dr2star",
    "detect_aif_voxels",
    "deconvolve_svd",
    "dsc_stats",
]


# ============================================================================
# I/O helpers
# ============================================================================

def _load(path: str):
    """Load NIfTI; return (array_float32, spacing, origin, json_meta)."""
    im   = ants.image_read(path)
    arr  = im.numpy().astype(np.float32)
    sp   = tuple(im.spacing[:3])
    or_  = tuple(im.origin[:3])
    jp   = Path(path).with_suffix("").with_suffix(".json")
    meta = json.loads(jp.read_text()) if jp.exists() else {}
    return im, arr, sp, or_, meta


def _save(arr, sp, or_, path, meta=None):
    """Write float32 NIfTI and JSON sidecar."""
    ants.from_numpy(arr.astype(np.float32),
                    spacing=(list(sp) + [1.0]*(arr.ndim-len(sp)))[:arr.ndim], origin=(list(or_) + [0.0]*(arr.ndim-len(or_)))[:arr.ndim]).to_file(path)
    jp = Path(path).with_suffix("").with_suffix(".json")
    jp.write_text(json.dumps(meta or {}, indent=2, default=str))
    return str(path)


def _out(outdir, src, tag):
    p    = Path(src)
    stem = p.name.split(".")[0]
    ext  = "." + ".".join(p.name.split(".")[1:])
    return str(Path(outdir) / f"{stem}_{tag}{ext}")


# ============================================================================
# 1. Signal → ΔR2* concentration curve
# ============================================================================

def signal_to_dr2star(
    signal:     np.ndarray,
    te_ms:      float,
    contrast_tp: int,
) -> np.ndarray:
    """
    Convert DSC signal intensity to ΔR2*(t) concentration curves.

    The relationship between signal and transverse relaxation is:

        S(t) = S0 · exp(-TE · ΔR2*(t))
        ΔR2*(t) = -ln(S(t) / S0) / TE

    where S0 is the mean pre-contrast signal and TE is the echo time (s).

    Parameters
    ----------
    signal      : np.ndarray (x, y, z, t)   4-D DSC signal intensity.
    te_ms       : float                      Echo time (ms).
    contrast_tp : int                        Last pre-contrast frame index.

    Returns
    -------
    dr2star : np.ndarray (x, y, z, t)   ΔR2* curves (s⁻¹).
    """
    te_s = te_ms * 1e-3
    s0   = signal[..., :contrast_tp + 1].mean(axis=-1, keepdims=True)
    s0   = np.where(s0 > 0, s0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        dr2 = -np.log(np.maximum(signal / s0, 1e-6)) / te_s
    return dr2.astype(np.float32)


# ============================================================================
# 2. AIF detection
# ============================================================================

def detect_aif_voxels(
    dr2star:     np.ndarray,
    contrast_tp: int,
    n_voxels:    int  = 10,
    mask:        np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Automatically detect AIF voxels from the ΔR2* time series.

    Selects the n_voxels with the highest peak ΔR2* and earliest arrival
    time — characteristics of large draining arteries (e.g. MCA).

    Parameters
    ----------
    dr2star     : np.ndarray (x, y, z, t)   ΔR2* concentration curves.
    contrast_tp : int                        Last pre-contrast frame index.
    n_voxels    : int                        Number of AIF voxels to select.
    mask        : np.ndarray or None         Brain mask.

    Returns
    -------
    aif_curve : np.ndarray (t,)   Mean AIF across selected voxels.
    aif_mask  : np.ndarray (x,y,z) bool   Mask of selected AIF voxels.
    """
    post = dr2star[..., contrast_tp:]     # (x, y, z, t_post)
    peak_dr2 = post.max(axis=-1)          # (x, y, z)
    peak_tp  = post.argmax(axis=-1)       # frame of peak

    if mask is not None:
        peak_dr2 = peak_dr2 * mask

    # Score: high peak AND early arrival
    score = peak_dr2 / (peak_tp + 1.0)
    flat  = score.ravel()
    top_idx = np.argsort(flat)[-n_voxels:]

    aif_mask = np.zeros(dr2star.shape[:3], dtype=bool)
    np.put(aif_mask, top_idx, True)

    dr2_2d  = dr2star.reshape(-1, dr2star.shape[-1])
    aif_curve = dr2_2d[aif_mask.ravel(), :].mean(axis=0)

    logger.info(f"[DSC] AIF: {n_voxels} voxels selected, "
                f"peak ΔR2*={aif_curve.max():.2f} s⁻¹ at frame {aif_curve.argmax()}")
    return aif_curve, aif_mask


# ============================================================================
# 3. SVD deconvolution
# ============================================================================

def deconvolve_svd(
    ct:          np.ndarray,
    aif:         np.ndarray,
    dt:          float,
    svd_threshold: float = 0.10,
    block_circulant: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Deconvolve tissue concentration from the AIF via SVD.

    Solves the Volterra integral equation:

        Ct(t) = CBF · (AIF ⊛ R)(t)

    where R(t) is the residue function (R(0) = 1, R(t) → 0).

    Standard SVD (Ostergaard 1996) assumes the AIF arrives before Ct.
    Block-circulant SVD (Wu 2003) is delay-insensitive but slower.

    Parameters
    ----------
    ct           : np.ndarray (N_vox, N_tp)   Tissue ΔR2* curves.
    aif          : np.ndarray (N_tp,)         AIF ΔR2* curve.
    dt           : float                       Frame duration (s).
    svd_threshold: float    Fraction of max singular value to threshold.
    block_circulant : bool  Use cSVD (delay-insensitive).  Default False.

    Returns
    -------
    cbf_map : np.ndarray (N_vox,)   CBF in scaled units (mL/100g/min after
                                    multiplying by kappa = 1/(rho·kappa_H)).
    r_map   : np.ndarray (N_vox, N_tp)   Residue function R(t).
    """
    N_tp = len(aif)

    # Build the convolution matrix A (Toeplitz / circulant)
    if block_circulant:
        # Circular extension: place AIF in first column of circulant matrix
        aif_ext = np.zeros(2 * N_tp)
        aif_ext[:N_tp] = aif
        A = np.zeros((2 * N_tp, 2 * N_tp))
        for i in range(2 * N_tp):
            A[:, i] = np.roll(aif_ext, i)
        A = A[:N_tp, :N_tp] * dt
    else:
        A = np.zeros((N_tp, N_tp))
        for i in range(N_tp):
            A[i:, i] = aif[:N_tp - i]
        A *= dt

    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    threshold = svd_threshold * s[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        s_inv = np.where(s >= threshold, 1.0 / s, 0.0)
    A_inv     = (Vt.T * s_inv) @ U.T    # (N_tp, N_tp)

    # Apply to all voxels
    r_map   = ct @ A_inv.T              # (N_vox, N_tp)
    cbf_map = r_map.max(axis=-1)        # CBF proportional to peak residue

    return cbf_map, r_map


# ============================================================================
# 4. Complete pipeline
# ============================================================================

def calculate_dsc(
    dsc_image:      str,
    te_ms:          float,
    contrast_tp:    int,
    frame_duration: float | None = None,
    mask:           str | None   = None,
    aif_mask:       str | None   = None,
    svd_threshold:  float        = 0.10,
    use_csvd:       bool         = False,
    outdir:         str          = "./",
    cbf_scale:      float        = 6000.0,
) -> dict:
    """
    Full DSC perfusion pipeline.

    Parameters
    ----------
    dsc_image     : str    4-D DSC NIfTI (x, y, z, t).
    te_ms         : float  Echo time in ms (from NIfTI sidecar if available).
    contrast_tp   : int    Last pre-contrast frame index (0-based).
    frame_duration: float or None   TR in seconds.  Read from header if None.
    mask          : str or None     Brain mask NIfTI.
    aif_mask      : str or None     Pre-defined AIF mask NIfTI.
                    Auto-detected from peak ΔR2* if not provided.
    svd_threshold : float  SVD regularisation threshold.  Default 0.10.
    use_csvd      : bool   Use block-circulant SVD (delay-insensitive).
    outdir        : str    Output directory.
    cbf_scale     : float  Scaling constant to convert SVD output to
                    mL/100g/min.  The standard value 6000 = 60 (s→min) × 100
                    (g→100g) and assumes the AIF and tissue curves have the
                    same units.  Requires calibration against an absolute
                    reference for quantitative CBF.

    Returns
    -------
    dict with keys:
        'cbf'   : np.ndarray (x,y,z)   CBF (mL/100g/min, scaled)
        'cbv'   : np.ndarray (x,y,z)   CBV (mL/100g, scaled)
        'mtt'   : np.ndarray (x,y,z)   MTT (s)
        'cbf_path', 'cbv_path', 'mtt_path' : str   Output NIfTI paths
    """
    os.makedirs(outdir, exist_ok=True)
    _, sig, sp, or_, meta = _load(dsc_image)

    n_tp = sig.shape[-1]
    if frame_duration is None:
        frame_duration = float(meta.get("RepetitionTime", meta.get("TR", 1.5)))
    dt = frame_duration

    # Brain mask
    if mask is not None:
        _, mask_arr, _, _, _ = _load(mask)
        brain = mask_arr.astype(bool)
    else:
        s0     = sig[..., :contrast_tp + 1].mean(axis=-1)
        brain  = s0 > float(np.percentile(s0[s0 > 0], 10)) if s0.any() else np.ones(sig.shape[:3], bool)

    logger.info(f"[DSC] Signal → ΔR2* (TE={te_ms} ms) …")
    dr2 = signal_to_dr2star(sig, te_ms, contrast_tp)

    # AIF
    if aif_mask is not None:
        _, aif_mask_arr, _, _, _ = _load(aif_mask)
        aif_bool  = aif_mask_arr.astype(bool)
        aif_curve = dr2.reshape(-1, n_tp)[aif_bool.ravel(), :].mean(axis=0)
        logger.info(f"[DSC] AIF from provided mask ({aif_bool.sum()} voxels)")
    else:
        logger.info("[DSC] Auto-detecting AIF voxels …")
        aif_curve, aif_bool = detect_aif_voxels(dr2, contrast_tp, mask=brain)

    # Reshape to (N_vox, N_tp) over brain mask
    dr2_2d   = dr2.reshape(-1, n_tp)
    brain_1d = brain.ravel()
    ct       = dr2_2d[brain_1d, :]

    logger.info(f"[DSC] SVD deconvolution ({ct.shape[0]} voxels, "
                f"{'cSVD' if use_csvd else 'SVD'}) …")
    cbf_1d, r_1d = deconvolve_svd(ct, aif_curve, dt,
                                   svd_threshold=svd_threshold,
                                   block_circulant=use_csvd)

    # CBV = ∫Ct dt / ∫AIF dt  (trapezoid integration)
    aif_integral = float(np.trapz(aif_curve, dx=dt))
    if abs(aif_integral) < 1e-9:
        warnings.warn("DSC AIF integral is near zero. Check AIF selection.", UserWarning, stacklevel=2)
        aif_integral = 1.0
    cbv_1d = np.trapz(ct, dx=dt, axis=-1) / aif_integral

    # MTT = CBV / CBF (avoid divide by zero)
    with np.errstate(divide="ignore", invalid="ignore"):
        mtt_1d = np.where(cbf_1d > 0, cbv_1d / cbf_1d, 0.0)

    # Reshape back to 3-D
    spatial = sig.shape[:3]
    cbf_map = np.zeros(spatial, dtype=np.float32)
    cbv_map = np.zeros(spatial, dtype=np.float32)
    mtt_map = np.zeros(spatial, dtype=np.float32)
    cbf_map.ravel()[brain_1d] = (cbf_1d * cbf_scale).astype(np.float32)
    cbv_map.ravel()[brain_1d] = (cbv_1d * cbf_scale / 60.0).astype(np.float32)
    mtt_map.ravel()[brain_1d] = mtt_1d.astype(np.float32)

    # Clip physiological ranges
    cbf_map = np.clip(cbf_map, 0, 400)      # mL/100g/min: max ~400 in normal brain
    cbv_map = np.clip(cbv_map, 0, 10)       # mL/100g: normal WM ~2, GM ~4
    mtt_map = np.clip(mtt_map, 0, 30)       # seconds

    logger.info(f"[DSC] CBF  mean={cbf_map[brain].mean():.1f} mL/100g/min")
    logger.info(f"[DSC] CBV  mean={cbv_map[brain].mean():.2f} mL/100g")
    logger.info(f"[DSC] MTT  mean={mtt_map[brain].mean():.1f} s")

    base_meta = {**meta, "DSCMethod": "cSVD" if use_csvd else "SVD",
                 "SVD_threshold": svd_threshold, "TE_ms": te_ms,
                 "FrameDuration_s": dt, "ContrastTP": contrast_tp}

    cbf_path = _out(outdir, dsc_image, "CBF")
    cbv_path = _out(outdir, dsc_image, "CBV")
    mtt_path = _out(outdir, dsc_image, "MTT")
    _save(cbf_map, sp, or_, cbf_path, {**base_meta, "Units": "mL/100g/min"})
    _save(cbv_map, sp, or_, cbv_path, {**base_meta, "Units": "mL/100g"})
    _save(mtt_map, sp, or_, mtt_path, {**base_meta, "Units": "s"})

    return {
        "cbf": cbf_map, "cbv": cbv_map, "mtt": mtt_map,
        "cbf_path": cbf_path, "cbv_path": cbv_path, "mtt_path": mtt_path,
        "aif_curve": aif_curve,
    }


# ============================================================================
# 5. DSC statistics
# ============================================================================

def dsc_stats(
    cbf: np.ndarray,
    cbv: np.ndarray,
    mtt: np.ndarray,
    mask: np.ndarray,
    rois: dict | None = None,
) -> dict:
    """
    Compute DSC summary statistics over a brain or tumour ROI.

    Parameters
    ----------
    cbf, cbv, mtt : np.ndarray   Perfusion maps.
    mask          : np.ndarray   Boolean brain mask.
    rois          : dict or None {roi_name: bool_mask}

    Returns
    -------
    dict with keys:
        'cbf_mean', 'cbv_mean', 'mtt_mean' in brain mask
        'roi_stats' if rois provided

    Reference values (healthy adult brain)
    ----------------------------------------
    CBF  grey matter  ~50–80 mL/100g/min
    CBF  white matter ~20–30 mL/100g/min
    CBV  grey matter  ~4 mL/100g
    CBV  white matter ~2 mL/100g
    MTT  ~4–8 s
    """
    vals = {
        "cbf_mean": float(np.mean(cbf[mask])),
        "cbf_std":  float(np.std(cbf[mask])),
        "cbv_mean": float(np.mean(cbv[mask])),
        "cbv_std":  float(np.std(cbv[mask])),
        "mtt_mean": float(np.mean(mtt[mask])),
        "mtt_std":  float(np.std(mtt[mask])),
        "n_voxels": int(mask.sum()),
    }
    if rois:
        roi_stats = {}
        for roi_name, roi_mask in rois.items():
            m = roi_mask.astype(bool) & mask
            if not m.any():
                roi_stats[roi_name] = {}
                continue
            roi_stats[roi_name] = {
                "cbf_mean": float(np.mean(cbf[m])),
                "cbv_mean": float(np.mean(cbv[m])),
                "mtt_mean": float(np.mean(mtt[m])),
                "n_voxels": int(m.sum()),
            }
        vals["roi_stats"] = roi_stats
    return vals
