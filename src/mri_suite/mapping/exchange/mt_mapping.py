"""
Magnetisation Transfer Mapping — MT, qMT
=========================================
Quantitative magnetisation transfer (qMT) mapping for myelin assessment.

Models
------
  Tag   | Acquisition             | Key outputs
  ------|-------------------------|------------------------------------------
  mtr   | Single MT-on / MT-off  | MT Ratio (MTR, %)
  ihmt  | Dual-frequency ihMT    | ihMT Ratio (ihMTR, %) — myelin-specific
  qmt   | Multi-offset Z-spectrum | F (bound pool fraction), kf, T2f, T1obs

MTR = (M0 - Msat) / M0 * 100

qMT uses the Ramani / Sled two-pool model:
    Free pool (water)  ↔  Bound pool (macromolecular / myelin)
    Exchange rate kf (free→bound), kb = kf * F / (1-F)
    Bound pool T2f characterised by super-Lorentzian lineshape

References
----------
Wolff SD & Balaban RS (1989). Magnetization transfer contrast (MTC) and
tissue water proton relaxation in vivo. Magn Reson Med 10(1):135-44.

Ramani A et al. (2002). Precise estimate of fundamental in-vivo MT parameters
in human brain in clinically feasible times. Magn Reson Imaging 20(10):721-31.

Sled JG & Pike GB (2000). Quantitative interpretation of magnetization
transfer in spoiled FLASH MRI sequences. JMRI 21(9):2160-2173.

Quick start
-----------
    from mri_suite.mapping.exchange.mt_mapping import calculate_mtr, calculate_qmt

    # Simple MTR
    out = calculate_mtr("mt_on.nii.gz", "mt_off.nii.gz")

    # Quantitative MT (multi-offset)
    out = calculate_qmt("zspec.nii.gz",
                        offsets_ppm=[1, 2, 5, 10, 20, 50, 1000],
                        b0_hz=127.7e6 * 3.0)
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import ants
import numpy as np
from scipy.optimize import curve_fit

from mri_suite.core.fitting import warn_failed_fits
from mri_suite.core.io import load_ants, save_nifti
from mri_suite.core.parallel import map_voxels

logger = logging.getLogger(__name__)

# ============================================================================
# I/O helpers (consistent with other mapping modules)
# ============================================================================
__all__ = [
    "calculate_mtr",
    "calculate_ihmtr",
    "calculate_qmt",
]


def _load(path):
    _, arr, sp, or_ = load_ants(path, dtype=None)
    return arr, sp, or_


def _save(arr, spacing, origin, path, meta):
    save_nifti(arr, path, spacing=spacing, origin=origin, sidecar=meta)


def _out(outdir, img_path, suffix):
    stem = img_path.name.split(".")[0]
    ext = "." + ".".join(img_path.name.split(".")[1:])
    return Path(outdir) / f"{stem}-mt{suffix}{ext}"


# ============================================================================
# MTR — simple ratio map
# ============================================================================


def calculate_mtr(
    mt_on: str,
    mt_off: str,
    outdir: str = "./",
    mask: np.ndarray | None = None,
) -> dict:
    """
    Compute the MT Ratio (MTR) from paired MT-on and MT-off images.

        MTR (%) = (M0 - Msat) / M0 * 100

    Parameters
    ----------
    mt_on : str     Path to MT-saturated (Msat) NIfTI.
    mt_off : str    Path to unsaturated reference (M0) NIfTI.
    outdir : str    Output directory.
    mask : np.ndarray or None
        Boolean (x,y,z) mask.  Defaults to M0 > 0.

    Returns
    -------
    dict: 'mtr' (x,y,z), 'model': 'mtr', 'm0', 'msat'
    """
    os.makedirs(outdir, exist_ok=True)
    msat, sp, or_ = _load(mt_on)
    m0, _, _ = _load(mt_off)
    img_path = Path(mt_on)

    if mask is None:
        mask = m0 > 0

    with np.errstate(divide="ignore", invalid="ignore"):
        mtr = np.where(mask & (m0 > 0), (m0 - msat) / m0 * 100.0, 0.0)
    mtr = np.clip(mtr, 0.0, 100.0)

    _save(
        mtr, sp, or_, _out(outdir, img_path, "-mtr"), {"SeriesDescription": "MTR (%)", "Units": "%"}
    )

    return {"mtr": mtr, "model": "mtr", "m0": m0, "msat": msat}


# ============================================================================
# ihMTR — inhomogeneous MT ratio (myelin-specific)
# ============================================================================


def calculate_ihmtr(
    mt_pos: str,
    mt_neg: str,
    mt_dual: str | tuple[str, str],
    mt_off: str,
    outdir: str = "./",
    mask: np.ndarray | None = None,
) -> dict:
    """
    Compute the inhomogeneous MT Ratio (ihMTR; Varma et al. 2015).

        ihMTR (%) = (S+ + S− − S+− − S−+) / M0 × 100

    S+ and S− are single-frequency saturated images at +Δ and −Δ;
    S+− and S−+ are dual-frequency images (alternating ±Δ).  The
    difference between single- and dual-frequency saturation isolates
    dipolar-coupled protons (myelin lipids), making ihMTR specific to
    myelinated tissue.  When only one dual-frequency image is acquired,
    it is used for both dual terms (``2·S_dual``).

    Parameters
    ----------
    mt_pos  : str  Single-frequency image at +Δ (S+).
    mt_neg  : str  Single-frequency image at −Δ (S−).
    mt_dual : str or (str, str)
        Dual-frequency image, or the pair (S+−, S−+).
    mt_off  : str  Unsaturated M0 reference.
    outdir  : str  Output directory.
    mask    : np.ndarray or None

    Returns
    -------
    dict: 'ihmtr' (x,y,z) in percent, 'model': 'ihmtr'
    """
    os.makedirs(outdir, exist_ok=True)
    mp, sp, or_ = _load(mt_pos)
    mn, _, _ = _load(mt_neg)
    m0, _, _ = _load(mt_off)
    if isinstance(mt_dual, (list, tuple)):
        if len(mt_dual) != 2:
            raise ValueError("mt_dual must be one path or a pair (S+-, S-+)")
        d1, _, _ = _load(mt_dual[0])
        d2, _, _ = _load(mt_dual[1])
    else:
        d1, _, _ = _load(mt_dual)
        d2 = d1
    img_path = Path(mt_pos)

    if mask is None:
        mask = m0 > 0

    with np.errstate(divide="ignore", invalid="ignore"):
        ihmtr = np.where(mask & (m0 > 0), (mp + mn - d1 - d2) / m0 * 100.0, 0.0)
    # No lower clip: negative values are noise and must stay visible in stats.
    ihmtr = np.clip(ihmtr, -100.0, 100.0)

    _save(
        ihmtr,
        sp,
        or_,
        _out(outdir, img_path, "-ihmtr"),
        {"SeriesDescription": "ihMTR (%)", "Units": "%"},
    )

    return {"ihmtr": ihmtr, "model": "ihmtr"}


# ============================================================================
# qMT — two-pool model (Ramani / Sled)
# ============================================================================


def _super_lorentzian(offset_hz: np.ndarray, t2f_s: float) -> np.ndarray:
    """
    Super-Lorentzian lineshape for the bound (macromolecular) pool.

    Numerically integrates over the powder average of orientations.
    This is the standard lineshape for myelin-associated macromolecules.

    Parameters
    ----------
    offset_hz : (N,) frequency offsets in Hz
    t2f_s : float  bound pool T2 in seconds

    Returns
    -------
    G : (N,) lineshape values (normalised)
    """
    # Integration over theta from 0 to pi/2 (powder average by symmetry),
    # for all offsets at once: rows = offsets, columns = orientations.
    denom, safe, sin_theta, dtheta = _THETA_GRID
    df = np.asarray(offset_hz, dtype=float)[:, None]
    # Effective offset for each orientation: df_eff = df / |3cos²θ - 1|
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        gauss = np.where(
            safe,
            np.sqrt(2.0 / np.pi)
            * t2f_s
            / denom
            * np.exp(-2.0 * (2 * np.pi * df * t2f_s / denom) ** 2),
            0.0,
        )
    return np.sum(gauss * sin_theta * dtheta, axis=1) * 2.0


def _theta_grid(n_theta: int = 200):
    theta = np.linspace(0, np.pi / 2, n_theta)
    denom = np.abs(3 * np.cos(theta) ** 2 - 1.0)
    return denom, denom > 1e-6, np.sin(theta), theta[1] - theta[0]


_THETA_GRID = _theta_grid()


def _qmt_model(offset_hz, F, kf, T2f, T1obs, T2free, w1_hz):
    """
    Two-pool qMT signal model (steady-state pulsed MT).

    Parameters
    ----------
    offset_hz : (N,) frequency offsets
    F     : float  bound pool fraction
    kf    : float  forward exchange rate (s⁻¹)
    T2f   : float  bound pool T2 (s)
    T1obs : float  observed T1 (s)
    T2free: float  free pool T2 (s)
    w1_hz : float  B1 amplitude in Hz (= flip_angle / (2π * pulse_duration))
    """
    # Detailed balance: kf·M0f = kb·M0b  →  kb = kf·(1−F)/F
    M0f, M0b = 1.0 - F, F
    kb = kf * M0f / max(M0b, 1e-6)
    R1obs = 1.0 / T1obs

    # Bound pool saturation rate (super-Lorentzian lineshape)
    G = _super_lorentzian(offset_hz, T2f)
    Wb = np.pi * w1_hz**2 * G  # saturation rate of bound pool

    # Free pool direct saturation (Lorentzian)
    Wf = (w1_hz / (2 * np.pi * offset_hz)) ** 2 / T2free

    # Two-pool Bloch–McConnell steady state (Henkelman 1993; Ramani 2002):
    #   0 = R1(M0f − Mf) − kf·Mf + kb·Mb − Wf·Mf
    #   0 = R1(M0b − Mb) − kb·Mb + kf·Mf − Wb·Mb
    Mf = (R1obs * M0f * (R1obs + kb + Wb) + kb * R1obs * M0b) / (
        (R1obs + kf + Wf) * (R1obs + kb + Wb) - kf * kb
    )
    # Normalise to the unsaturated free-pool signal (Wf = Wb = 0 → Mf = M0f)
    Mz = Mf / max(M0f, 1e-6)
    return Mz


def _fit_qmt_voxel(offsets_hz, ref_hz, T1obs, T2free, w1_hz, zspec):
    """Fit one normalised Z-spectrum; (0, 0, 0) when the fit fails."""
    offsets_all = np.append(offsets_hz, ref_hz)

    def _model_fn(off, F, kf, T2f):
        # one model call for the offsets and the large-offset reference
        sig = _qmt_model(offsets_all, F, kf, T2f, T1obs, T2free, w1_hz)
        # Normalise to value at large offset
        return sig[:-1] / max(sig[-1], 1e-9)

    try:
        popt, _ = curve_fit(
            _model_fn,
            offsets_hz,
            zspec,
            p0=[0.10, 20.0, 10e-6],
            bounds=([0.01, 1.0, 1e-7], [0.3, 200.0, 50e-6]),
            maxfev=2000,
        )
    except (RuntimeError, ValueError):
        return 0.0, 0.0, 0.0
    return float(popt[0]), float(popt[1]), float(popt[2])


def calculate_qmt(
    zspec_image: str,
    offsets_ppm: list[float],
    b0_hz: float,
    acq_params: dict | None = None,
    outdir: str = "./",
    mask: np.ndarray | None = None,
    n_jobs: int | None = None,
) -> dict:
    """
    Quantitative MT mapping using the two-pool Ramani/Sled model.

    Fits the Z-spectrum (MT signal vs frequency offset) per voxel to
    extract bound pool fraction (F), exchange rate (kf), and bound T2 (T2f).

    Parameters
    ----------
    zspec_image : str
        4-D NIfTI, 4th dim = MT-saturated volumes at each offset.
    offsets_ppm : list of float
        Frequency offsets in ppm (e.g. [1, 2, 5, 10, 50, 1000]).
        Must match 4th dimension of zspec_image.
        Include a large offset (>500 ppm) as the M0 reference.
    b0_hz : float
        Larmor frequency in Hz (= B0_T * 42.58e6 for ¹H).
        E.g. 3T → 127.74e6 Hz.
    acq_params : dict or None
        Optional keys:
            w1_hz   : float  B1 amplitude (Hz). Default 500.
            T1obs_s : float  Fixed observed T1 (s). Default 1.0.
    outdir : str
        Output directory.
    mask : np.ndarray or None
        Boolean (x,y,z) mask.
    n_jobs : int or None
        Worker processes for the voxel fits (default: ``MRI_SUITE_N_JOBS`` or
        all cores; ``1`` = serial).  Results do not depend on it.

    Returns
    -------
    dict with keys: 'F', 'kf', 'T2f', 'model': 'qmt'
    """
    if acq_params is None:
        acq_params = {}
    os.makedirs(outdir, exist_ok=True)

    img_path = Path(zspec_image)
    im = ants.image_read(zspec_image)
    arr = im.numpy()  # (x, y, z, N_offsets)
    sp = tuple(im.spacing[:3])
    or_ = tuple(im.origin[:3])

    offsets_hz = np.array(offsets_ppm) * b0_hz / 1e6
    assert arr.shape[3] == len(offsets_hz), "Offsets must match 4th dim"

    # Use largest offset as M0 reference
    m0_idx = int(np.argmax(np.abs(offsets_ppm)))
    m0_vol = arr[..., m0_idx]

    if mask is None:
        mask = m0_vol > 0

    w1_hz = float(acq_params.get("w1_hz", 500.0))
    T1obs = float(acq_params.get("T1obs_s", 1.0))
    T2free = float(acq_params.get("T2free_s", 0.03))

    nx, ny, nz = arr.shape[:3]
    N = nx * ny * nz
    F_map = np.zeros(N, dtype=np.float32)
    kf_map = np.zeros(N, dtype=np.float32)
    T2f_map = np.zeros(N, dtype=np.float32)

    z_flat = arr.reshape(N, -1)
    m0_flat = m0_vol.ravel()

    voxels = np.where(mask.ravel() & (m0_flat > 0))[0]
    logger.info(f"[qMT] Fitting {len(voxels):,} voxels …")

    zspecs = z_flat[voxels] / m0_flat[voxels, None]  # normalise to M0
    fits = np.asarray(
        map_voxels(
            _fit_qmt_voxel,
            zspecs,
            before=(offsets_hz, offsets_hz[m0_idx], T1obs, T2free, w1_hz),
            n_jobs=n_jobs,
            label="qMT",
        ),
        dtype=float,
    ).reshape(-1, 3)
    F_map[voxels], kf_map[voxels], T2f_map[voxels] = fits.T
    # a fit that converged has F >= 0.01 (its lower bound)
    warn_failed_fits(logger, "qMT fit", fits[:, 0] == 0, "F, kf and T2f are 0 there")

    F_map = F_map.reshape(nx, ny, nz)
    kf_map = kf_map.reshape(nx, ny, nz)
    T2f_map = T2f_map.reshape(nx, ny, nz)

    base_json = {}
    jp = img_path.parent / f"{img_path.name.split('.')[0]}.json"
    if jp.exists():
        base_json = json.loads(jp.read_text())

    for arr_out, suffix, desc, units in [
        (F_map, "-F", "qMT Bound Pool Fraction", "fraction"),
        (kf_map, "-kf", "qMT Exchange Rate (s-1)", "s-1"),
        (T2f_map, "-T2f", "qMT Bound Pool T2 (s)", "s"),
    ]:
        _save(
            arr_out,
            sp,
            or_,
            _out(outdir, img_path, suffix),
            {**base_json, "SeriesDescription": desc, "Units": units},
        )

    logger.info("[qMT] Done.")
    return {"F": F_map, "kf": kf_map, "T2f": T2f_map, "model": "qmt"}
