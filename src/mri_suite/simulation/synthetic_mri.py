"""
synthetic_mri.py — Synthetic MRI (SyMRI-style)
================================================
Generate arbitrary MRI contrasts analytically from quantitative parameter
maps (T1, T2, PD) without re-acquiring the patient.

Physics
-------
Given voxel-wise T1 (ms), T2 (ms), and proton density (PD, a.u.) maps,
the signal for any pulse sequence can be computed by evaluating the
Bloch equation steady state or transient solution for that sequence.

Supported synthesis targets
---------------------------
  Sequence    | Signal model
  ------------|--------------------------------------------------------------
  SE          | PD * exp(-TE/T2) * (1 - exp(-TR/T1))
  IR-SE       | PD * exp(-TE/T2) * |1 - 2*exp(-TI/T1) + exp(-TR/T1)|
  FLAIR       | IR-SE with TI chosen so CSF is nulled (TI = T1_csf*ln(2))
  STIR        | IR-SE with TI chosen so fat is nulled
  GRE         | PD * sin(FA) * (1-E1)/(1-cos(FA)*E1) * exp(-TE/T2*)
  bSSFP       | PD * sin(FA) * (1-E1)/sqrt((1-E1*cos(FA))²+(E1*sin(FA))²)
  DWI (ADC)   | SE * exp(-b * ADC)   [requires ADC map]

Additionally a neural-network accelerated path is available when
the `synthetic_mri_model` optional extra is installed — see
`synthesise_nn()` for details.

Key reference
-------------
Warntjes M et al. (2008). Rapid magnetic resonance quantification on the
brain: Optimization for clinical usage. Magn Reson Med 60(2):320-329.
(Original SyMRI paper)

Quick start
-----------
    from mri_suite.simulation.synthetic_mri import SyntheticMRI

    # Build from existing quantitative maps
    syn = SyntheticMRI.from_maps(
        t1_map  = "sub01_T1map.nii.gz",   # ms
        t2_map  = "sub01_T2map.nii.gz",   # ms
        pd_map  = "sub01_PDmap.nii.gz",   # a.u.  (optional)
    )

    # Or fit directly from a multi-contrast acquisition
    syn = SyntheticMRI.from_acquisition(
        images      = ["sub01_TI300.nii.gz", "sub01_TI1000.nii.gz",
                       "sub01_TE10.nii.gz",  "sub01_TE80.nii.gz"],
        acq_params  = [
            {"type": "ir", "TI": 300,  "TE": 10,  "TR": 5000},
            {"type": "ir", "TI": 1000, "TE": 10,  "TR": 5000},
            {"type": "se", "TI": None, "TE": 10,  "TR": 5000},
            {"type": "se", "TI": None, "TE": 80,  "TR": 5000},
        ],
        outdir = "./qmaps/",
    )

    # Synthesise a FLAIR with TR=9000, TE=90, TI=2500 ms
    flair = syn.synthesise("FLAIR", TR=9000, TE=90)

    # Synthesise a T2-weighted SE
    t2w = syn.synthesise("SE", TR=5000, TE=80)

    # Write all standard clinical contrasts
    outfiles = syn.write_standard_contrasts(outdir="./synthetic/",
                                            subject_id="sub01")
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import ants
import numpy as np
from scipy.optimize import curve_fit
from tqdm import tqdm

from mri_suite.core.fitting import warn_failed_fits
from mri_suite.core.io import load_ants, to_ants
from mri_suite.core.species_params import get_tissue_relaxation as _sp_get_tissue

logger = logging.getLogger(__name__)

# ============================================================================
# Tissue relaxation values (used for CSF/fat nulling TI and QC)
# ============================================================================
# The dict below is kept for backward compatibility (tests, null_ti, synthesise).
# It holds human values at 3T — the most common use case.
# For species/field-specific values use the SyntheticMRI.null_ti() method
# with species= and field_T= arguments, or call
# species_params.get_tissue_relaxation() directly.

# (T1_ms, T2_ms) — human at 3T
__all__ = [
    "SyntheticMRI",
    "TISSUE_RELAXATION",
]
TISSUE_RELAXATION = {
    "CSF": (4500.0, 2200.0),
    "WhiteMatter": (1000.0, 80.0),
    "GrayMatter": (1400.0, 80.0),
    "Fat": (400.0, 100.0),
    "Muscle": (1400.0, 50.0),
    "BloodArterial": (1650.0, 250.0),
}

# Internal map from SyntheticMRI tissue names to species_params keys
_TISSUE_KEY_MAP = {
    "CSF": "CSF",
    "WhiteMatter": "WM",
    "GrayMatter": "GM",
    "Fat": "Fat",
    "Muscle": "GM",  # no muscle entry; GM is the closest proxy
    "BloodArterial": "Blood",
}


def _tissue_t1_ms(
    tissue: str,
    species: str = "human",
    field_T: float = 3.0,
) -> float:
    # Return T1 in ms for a tissue/species/field combination.
    # Falls back to the human-3T TISSUE_RELAXATION dict when species_params
    # does not cover the requested combination.
    sp_key = _TISSUE_KEY_MAP.get(tissue, tissue)
    try:
        return float(_sp_get_tissue(species, field_T, sp_key)["T1_ms"])
    except (KeyError, ValueError):
        fallback = TISSUE_RELAXATION.get(tissue)
        if fallback:
            return float(fallback[0])
        raise ValueError(
            f"Tissue '{tissue}' not found for species='{species}' at {field_T}T. "
            f"Available: {list(TISSUE_RELAXATION.keys())}"
        )


# ============================================================================
# Signal models — each returns an array the same shape as T1/T2/PD
# ============================================================================


def _se_signal(
    PD: np.ndarray,
    T1: np.ndarray,
    T2: np.ndarray,
    TR: float,
    TE: float,
) -> np.ndarray:
    """
    Spin-Echo (SE) signal:
        S = PD * (1 - exp(-TR/T1)) * exp(-TE/T2)

    Assumes 90° excitation followed by 180° refocusing.  The (1-E1) term
    accounts for incomplete T1 recovery between repetitions.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        E1 = np.where(T1 > 0, np.exp(-TR / T1), 0.0)
        E2 = np.where(T2 > 0, np.exp(-TE / T2), 0.0)
    return PD * (1.0 - E1) * E2


def _ir_se_signal(
    PD: np.ndarray,
    T1: np.ndarray,
    T2: np.ndarray,
    TR: float,
    TE: float,
    TI: float,
    magnitude: bool = True,
) -> np.ndarray:
    """
    Inversion Recovery Spin-Echo (IR-SE) signal:
        S = PD * exp(-TE/T2) * (1 - 2*exp(-TI/T1) + exp(-TR/T1))

    The factor 2 assumes perfect inversion (180° pulse).
    magnitude=True takes the absolute value, matching clinical magnitude images.

    Used to synthesise T1-FLAIR, STIR, and standard IR-SE contrasts.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        E1_TI = np.where(T1 > 0, np.exp(-TI / T1), 0.0)
        E1_TR = np.where(T1 > 0, np.exp(-TR / T1), 0.0)
        E2 = np.where(T2 > 0, np.exp(-TE / T2), 0.0)
    sig = PD * E2 * (1.0 - 2.0 * E1_TI + E1_TR)
    return np.abs(sig) if magnitude else sig


def _gre_signal(
    PD: np.ndarray,
    T1: np.ndarray,
    T2s: np.ndarray,
    TR: float,
    TE: float,
    FA: float,
) -> np.ndarray:
    """
    Spoiled Gradient Echo (GRE / FLASH) signal — Ernst equation:
        S = PD * sin(FA) * (1 - E1) / (1 - cos(FA)*E1) * exp(-TE/T2*)

    T2s is the effective transverse relaxation time T2* (ms).
    FA is the flip angle in degrees.
    """
    fa_rad = np.deg2rad(FA)
    with np.errstate(divide="ignore", invalid="ignore"):
        E1 = np.where(T1 > 0, np.exp(-TR / T1), 0.0)
        E2s = np.where(T2s > 0, np.exp(-TE / T2s), 0.0)
    cos_fa = np.cos(fa_rad)
    sin_fa = np.sin(fa_rad)
    denom = np.where(np.abs(1.0 - cos_fa * E1) > 1e-9, 1.0 - cos_fa * E1, np.nan)
    return PD * sin_fa * (1.0 - E1) / denom * E2s


def _bssfp_signal(
    PD: np.ndarray,
    T1: np.ndarray,
    T2: np.ndarray,
    TR: float,
    FA: float,
) -> np.ndarray:
    """
    Balanced SSFP (bSSFP) signal — on-resonance steady state:
        S = PD * sin(FA) * (1-E1) / sqrt((1-E1*cos(FA))² + (E1*sin(FA))²) * ...

    This is the Freeman-Hill approximation for the on-resonance bSSFP signal.
    Off-resonance banding is not modelled.

    Useful for synthesising cardiac or musculoskeletal bSSFP contrasts.
    """
    fa_rad = np.deg2rad(FA)
    with np.errstate(divide="ignore", invalid="ignore"):
        E1 = np.where(T1 > 0, np.exp(-TR / T1), 0.0)
        E2 = np.where(T2 > 0, np.exp(-TR / T2), 0.0)
    cos_fa = np.cos(fa_rad)
    sin_fa = np.sin(fa_rad)
    numer = PD * sin_fa * (1.0 - E1)
    denom = np.sqrt((1.0 - E1 * cos_fa) ** 2 + (E2 * sin_fa) ** 2)
    denom = np.where(denom > 1e-9, denom, np.nan)
    return numer / denom


def _dwi_signal(
    PD: np.ndarray,
    T1: np.ndarray,
    T2: np.ndarray,
    ADC: np.ndarray,
    TR: float,
    TE: float,
    b: float,
) -> np.ndarray:
    """
    Diffusion-Weighted SE signal:
        S = SE(TR, TE) * exp(-b * ADC)

    Requires an ADC map in mm²/s.
    """
    se = _se_signal(PD, T1, T2, TR, TE)
    dwi = se * np.exp(-b * ADC)
    return dwi


# Registry of synthesis functions
# Each entry: (function, required_maps, required_acq_params)
_SYNTH_REGISTRY: dict[str, tuple[Callable | None, list[str], list[str]]] = {
    "SE": (_se_signal, ["PD", "T1", "T2"], ["TR", "TE"]),
    "IR": (_ir_se_signal, ["PD", "T1", "T2"], ["TR", "TE", "TI"]),
    "FLAIR": (None, ["PD", "T1", "T2"], ["TR", "TE"]),  # TI auto
    "STIR": (None, ["PD", "T1", "T2"], ["TR", "TE"]),  # TI auto
    "GRE": (_gre_signal, ["PD", "T1", "T2s"], ["TR", "TE", "FA"]),
    "bSSFP": (_bssfp_signal, ["PD", "T1", "T2"], ["TR", "FA"]),
    "DWI": (_dwi_signal, ["PD", "T1", "T2", "ADC"], ["TR", "TE", "b"]),
}


# ============================================================================
# Fitting — recover T1, T2, PD from multi-contrast acquisition
# ============================================================================


#: T1 values (ms) tried as a second start, about 2 % apart.
_T1_GRID_MS = np.geomspace(100.0, 10000.0, 233)


def _ir_magnitude(ti, pd, t1, tr):
    """Magnitude inversion-recovery signal, without the T2 factor."""
    return np.abs(pd * (1 - 2 * np.exp(-ti / t1) + np.exp(-tr / t1)))


def _fit_ir_t1(
    ti: np.ndarray,
    tr: np.ndarray,
    signal: np.ndarray,
    pd0: float,
    spin_echo: tuple[float, float] | None = None,
):
    """
    ``(PD, T1)`` of the magnitude inversion-recovery signal, or ``None``.

    The magnitude hides the sign of the samples before the null, so the residual
    has a local minimum for each sign pattern and a fit from one start (T1 =
    1000 ms) can stop in the wrong one.  The best point of a T1 grid, with PD
    solved at each T1, gives a second start.  It is only fitted when it lies
    elsewhere, and only taken when it ends clearly lower, so voxels that already
    fitted well keep their result.

    Two inversion times leave no residual to choose by: each sign pattern can match
    both samples exactly.  ``spin_echo`` = (signal, TR) of the same tissue without
    inversion, at the echo time of ``signal``, then picks the solution whose PD
    agrees with it.
    """

    def _from(pd, t1):
        try:
            popt, _ = curve_fit(
                lambda ti_, pd_, t1_: _ir_magnitude(ti_, pd_, t1_, tr),
                ti,
                signal,
                p0=[pd, t1],
                bounds=([0.0, 100.0], [np.inf, 10000.0]),
                maxfev=2000,
            )
        except (RuntimeError, ValueError):
            return None
        return popt, float(np.sum((_ir_magnitude(ti, *popt, tr) - signal) ** 2))

    if not np.all(np.isfinite(signal)):
        return None
    best = _from(pd0, 1000.0)

    shape = _ir_magnitude(ti, 1.0, _T1_GRID_MS[:, None], tr)
    pd_grid = np.maximum(
        np.sum(shape * signal, axis=1) / np.maximum(np.sum(shape**2, axis=1), 1e-30), 0.0
    )
    sse = np.sum((pd_grid[:, None] * shape - signal) ** 2, axis=1)
    k = int(np.argmin(sse))
    if best is None or sse[k] < best[1] or abs(_T1_GRID_MS[k] / best[0][1] - 1) > 0.05:
        second = _from(float(pd_grid[k]), float(_T1_GRID_MS[k]))
        if second is not None and (best is None or second[1] < best[1] * (1.0 - 1e-6)):
            best = second

    if spin_echo is not None and np.unique(ti).size == 2:
        se_signal, se_tr = spin_echo
        padded = np.concatenate([[np.inf], sse, [np.inf]])
        minima = np.flatnonzero((sse <= padded[:-2]) & (sse <= padded[2:]))
        found = [best] + [_from(float(pd_grid[m]), float(_T1_GRID_MS[m])) for m in minima]
        fits = [f for f in found if f is not None]
        if fits:
            limit = min(f[1] for f in fits) + 1e-6 * float(np.sum(signal**2))
            best = min(
                (f for f in fits if f[1] <= limit),
                key=lambda f: abs(f[0][0] * (1 - np.exp(-se_tr / f[0][1])) - se_signal),
            )
    return None if best is None else (float(best[0][0]), float(best[0][1]))


def _fit_t1_t2_pd_pixel(
    signals: np.ndarray,
    acq_params: list[dict],
) -> tuple[float, float, float]:
    """
    Fit T1, T2, and PD from a set of signals acquired at known (TR, TE, TI).

    Uses a simplified two-stage approach:
      1. Estimate T2 from TE variation (signals with same TR/TI but different TE).
      2. Estimate T1 from TI variation (signals with same TR/TE but different TI).
      3. Estimate PD from the fully relaxed signal (long TR, shortest TE).

    Falls back to curve_fit over the full multi-contrast signal vector if
    fewer than 2 unique TE / TI values are found.

    Returns (T1_ms, T2_ms, PD_au), or zeros when a fit fails.  A stage the
    acquisition does not support is skipped and keeps its assumed value
    (T2 = 80 ms, T1 = 1000 ms); ``from_acquisition`` warns about that.
    """
    # Group by unique TEs for T2 estimate
    te_vals = np.array([p["TE"] for p in acq_params], dtype=float)
    tr_vals = np.array([p.get("TR", 5000.0) for p in acq_params], dtype=float)
    ti_vals = np.array([p.get("TI", -1.0) for p in acq_params], dtype=float)

    unique_te = np.unique(te_vals)
    unique_ti = np.unique(ti_vals[ti_vals > 0])

    T2_est = 80.0  # fallback
    T1_est = 1000.0
    PD_est = float(np.max(signals))
    s0_se = None  # spin-echo signal at TE = 0, once stage 1 has fitted it

    # Stage 1: T2 from TE series (SE-like, same TR, no inversion)
    se_mask = (ti_vals < 0) & (tr_vals == tr_vals.max())
    if se_mask.sum() >= 2 and unique_te.size >= 2:
        te_se = te_vals[se_mask]
        s_se = signals[se_mask]
        s_se = np.where(s_se > 0, s_se, 1e-9)
        try:
            popt, _ = curve_fit(
                lambda te, s0, t2: s0 * np.exp(-te / t2),
                te_se,
                s_se,
                p0=[float(s_se.max()), 80.0],
                bounds=([0.0, 1.0], [np.inf, 2000.0]),
                maxfev=2000,
            )
            PD_est = s0_se = float(popt[0])
            T2_est = float(popt[1])
        except (RuntimeError, ValueError):
            return 0.0, 0.0, 0.0

    # Stage 2: T1 from TI series (IR-SE, same TR/TE)
    if unique_ti.size >= 2:
        ir_mask = ti_vals > 0
        te_ir = te_vals[ir_mask]
        ti_ir = ti_vals[ir_mask]
        tr_ir = tr_vals[ir_mask]
        s_ir = signals[ir_mask]
        ref_te = float(te_ir.min())
        s_adj = s_ir * np.exp(te_ir / T2_est) * np.exp(-ref_te / T2_est)
        spin_echo = None
        if s0_se is not None:
            spin_echo = (s0_se * float(np.exp(-ref_te / T2_est)), float(tr_vals.max()))
        ir_fit = _fit_ir_t1(ti_ir, tr_ir, s_adj, PD_est, spin_echo)
        if ir_fit is None:
            return 0.0, 0.0, 0.0
        PD_est, T1_est = ir_fit

    return T1_est, T2_est, PD_est


# ============================================================================
# SyntheticMRI class
# ============================================================================


@dataclass
class SyntheticMRI:
    """
    Container for quantitative parameter maps used to synthesise contrasts.

    Attributes
    ----------
    T1  : np.ndarray (x, y, z)  T1 map in ms.
    T2  : np.ndarray (x, y, z)  T2 map in ms.
    PD  : np.ndarray (x, y, z)  Proton density map (a.u.).
    T2s : np.ndarray or None     T2* map in ms (for GRE synthesis).
    ADC : np.ndarray or None     ADC map in mm²/s (for DWI synthesis).
    spacing : tuple              Voxel spacing in mm.
    origin  : tuple              Image origin.
    meta    : dict               Provenance metadata.
    species : str                Subject species ('human', 'nhp', 'rodent').
                                 Controls auto-TI calculation for FLAIR/STIR.
    field_T : float              Scanner field strength in Tesla.
                                 Controls tissue T1 reference values.
    """

    T1: np.ndarray
    T2: np.ndarray
    PD: np.ndarray
    T2s: np.ndarray | None = None
    ADC: np.ndarray | None = None
    spacing: tuple = (1.0, 1.0, 1.0)
    origin: tuple = (0.0, 0.0, 0.0)
    meta: dict = field(default_factory=dict)
    species: str = "human"
    field_T: float = 3.0

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_maps(
        cls,
        t1_map: str,
        t2_map: str,
        pd_map: str | None = None,
        t2s_map: str | None = None,
        adc_map: str | None = None,
    ) -> SyntheticMRI:
        """
        Build a SyntheticMRI from pre-computed quantitative map NIfTIs.

        Parameters
        ----------
        t1_map : str    Path to T1 map (ms).
        t2_map : str    Path to T2 map (ms).
        pd_map : str or None
            Path to proton-density map.  If None, a uniform map
            (PD=1000 a.u.) is used — sufficient for qualitative synthesis.
        t2s_map : str or None   Path to T2* map (ms) for GRE synthesis.
        adc_map : str or None   Path to ADC map (mm²/s) for DWI synthesis.

        Returns
        -------
        SyntheticMRI
        """

        def _load(path):
            _, arr, sp, or_ = load_ants(path, dtype=None)
            return arr, sp, or_

        T1, sp, or_ = _load(t1_map)
        T2, _, _ = _load(t2_map)

        if pd_map is not None:
            PD, _, _ = _load(pd_map)
        else:
            warnings.warn(
                "No PD map provided.  Using uniform PD=1000.  "
                "Synthesised images will have correct contrast but arbitrary scale.",
                UserWarning,
                stacklevel=2,
            )
            PD = np.ones_like(T1) * 1000.0

        T2s = _load(t2s_map)[0] if t2s_map else None
        ADC = _load(adc_map)[0] if adc_map else None

        # Basic sanity check on loaded maps
        n_bad_t1 = int(((T1 < 100) | (T1 > 8000)).sum() - (T1 == 0).sum())
        n_bad_t2 = int(((T2 < 5) | (T2 > 3000)).sum() - (T2 == 0).sum())
        if n_bad_t1 > 0:
            warnings.warn(
                f"{n_bad_t1} T1 voxels outside physiological range [100, 8000] ms. "
                "Check map units (should be ms, stacklevel=2).",
                UserWarning,
                stacklevel=2,
            )
        if n_bad_t2 > 0:
            warnings.warn(
                f"{n_bad_t2} T2 voxels outside physiological range [5, 3000] ms. "
                "Check map units (should be ms, stacklevel=2).",
                UserWarning,
                stacklevel=2,
            )

        return cls(
            T1=T1,
            T2=T2,
            PD=PD,
            T2s=T2s,
            ADC=ADC,
            spacing=sp,
            origin=or_,
            meta={"t1_source": t1_map, "t2_source": t2_map},
        )

    @classmethod
    def from_acquisition(
        cls,
        images: list[str],
        acq_params: list[dict],
        outdir: str = "./qmaps/",
        mask: np.ndarray | None = None,
    ) -> SyntheticMRI:
        """
        Fit T1, T2, and PD from a set of multi-contrast images.

        Each entry in ``acq_params`` describes one image:
            type : 'se' or 'ir'
            TR   : repetition time (ms)
            TE   : echo time (ms)
            TI   : inversion time (ms)  — only for 'ir'

        Parameters
        ----------
        images : list of str
            Paths to NIfTI images in the same space and resolution.
        acq_params : list of dict
            Acquisition parameters for each image.  Length must match images.
        outdir : str
            Where to write the fitted T1, T2, PD maps.
        mask : np.ndarray or None
            Boolean (x, y, z).  Defaults to max signal > 0.

        Returns
        -------
        SyntheticMRI
        """
        assert len(images) == len(acq_params), "len(images) must equal len(acq_params)"
        assert len(images) >= 2, "At least 2 images required for fitting."

        os.makedirs(outdir, exist_ok=True)

        # Load all images
        stacks = []
        im0 = ants.image_read(images[0])
        sp = tuple(im0.spacing[:3])
        or_ = tuple(im0.origin[:3])

        for path in images:
            arr = ants.image_read(path).numpy()
            stacks.append(arr)

        stacks = np.stack(stacks, axis=-1)  # (x, y, z, N_contrasts)
        nx, ny, nz, nc = stacks.shape

        # Standardise acq_params: ensure TI key is present
        params_std = []
        for p in acq_params:
            entry = {
                "TE": float(p.get("TE", 10.0)),
                "TR": float(p.get("TR", 5000.0)),
                "TI": float(p["TI"]) if p.get("TI") else -1.0,
            }
            params_std.append(entry)

        if mask is None:
            mask = stacks.max(axis=-1) > 0

        N = nx * ny * nz
        T1_flat = np.zeros(N, dtype=np.float32)
        T2_flat = np.zeros(N, dtype=np.float32)
        PD_flat = np.zeros(N, dtype=np.float32)

        voxels = np.where(mask.ravel())[0]
        s_flat = stacks.reshape(N, nc)

        # Say so when the images cannot determine T1 or T2 (the stages of
        # _fit_t1_t2_pd_pixel are then skipped and the value is assumed).
        ti_all = np.array([p["TI"] for p in params_std])
        tr_all = np.array([p["TR"] for p in params_std])
        te_all = np.array([p["TE"] for p in params_std])
        t2_fitted = ((ti_all < 0) & (tr_all == tr_all.max())).sum() >= 2 and (
            np.unique(te_all).size >= 2
        )
        if not t2_fitted:
            logger.warning(
                "[SyntheticMRI] T2 cannot be fitted (it needs two spin-echo images at the "
                "longest TR and two echo times); T2 = 80 ms is assumed everywhere."
            )
        if np.unique(ti_all[ti_all > 0]).size < 2:
            logger.warning(
                "[SyntheticMRI] T1 cannot be fitted (it needs two inversion times); "
                "T1 = 1000 ms is assumed everywhere."
            )
        elif np.unique(ti_all[ti_all > 0]).size == 2 and not t2_fitted:
            logger.warning(
                "[SyntheticMRI] T1 is ambiguous from two inversion times alone; add a third "
                "one, or two spin-echo images at the longest TR."
            )

        logger.info(f"[SyntheticMRI] Fitting T1/T2/PD for {len(voxels):,} voxels …")
        for idx in tqdm(voxels):
            T1, T2, PD = _fit_t1_t2_pd_pixel(s_flat[idx], params_std)
            if T1 == 0:  # the fit failed: leave the voxel at 0, like background
                continue
            T1_flat[idx] = np.clip(T1, 100.0, 8000.0)
            T2_flat[idx] = np.clip(T2, 5.0, 3000.0)
            PD_flat[idx] = max(PD, 0.0)
        warn_failed_fits(
            logger, "Synthetic MRI fit", T1_flat[voxels] == 0, "T1, T2 and PD are 0 there"
        )

        T1_map = T1_flat.reshape(nx, ny, nz)
        T2_map = T2_flat.reshape(nx, ny, nz)
        PD_map = PD_flat.reshape(nx, ny, nz)

        # Save fitted maps
        for arr, name, units in [
            (T1_map, "T1map", "ms"),
            (T2_map, "T2map", "ms"),
            (PD_map, "PDmap", "a.u."),
        ]:
            out = Path(outdir) / f"{name}.nii.gz"
            to_ants(arr, sp, or_).to_file(str(out))
            (out.with_suffix("").with_suffix(".json")).write_text(
                json.dumps({"SeriesDescription": name, "Units": units})
            )

        logger.info("[SyntheticMRI] Done.")
        return cls(
            T1=T1_map, T2=T2_map, PD=PD_map, spacing=sp, origin=or_, meta={"fitted_from": images}
        )

    # ------------------------------------------------------------------
    # Synthesis
    # ------------------------------------------------------------------

    def synthesise(
        self,
        contrast: str,
        TR: float = 5000.0,
        TE: float = 10.0,
        TI: float | None = None,
        FA: float = 90.0,
        b: float = 1000.0,
        normalise: bool = True,
    ) -> np.ndarray:
        """
        Synthesise a target MRI contrast from the stored parameter maps.

        Parameters
        ----------
        contrast : str
            Target contrast.  One of: SE, IR, FLAIR, STIR, GRE, bSSFP, DWI.
        TR : float    Repetition time (ms).  Default 5000.
        TE : float    Echo time (ms).        Default 10.
        TI : float or None
            Inversion time (ms).  Required for IR; auto-computed for FLAIR/STIR.
        FA : float    Flip angle (degrees).  Used for GRE and bSSFP. Default 90.
        b  : float    b-value (s/mm²).       Used for DWI. Default 1000.
        normalise : bool
            If True, scale output to [0, 4095] (12-bit DICOM range).

        Returns
        -------
        np.ndarray (x, y, z)  Synthesised image.

        Raises
        ------
        ValueError
            If the contrast is not recognised or a required map is missing.
        """
        contrast = contrast.upper()

        # Guard against T1=0 or T2=0 in background/failed-fit voxels.
        # Zero relaxation times cause exp(-TE/T2) = 1 and exp(-TR/T1) = 1
        # (no decay), while inversion recovery exp(-TI/T1) → inf, producing
        # unphysical signal intensities.  Clamp to physiologically plausible
        # minimum values (1 ms T1, 0.5 ms T2) rather than silently returning nan/inf.
        T1 = np.maximum(self.T1, 1.0)  # min 1 ms
        T2 = np.maximum(self.T2, 0.5)  # min 0.5 ms
        PD = self.PD

        # ── Auto-compute TI for FLAIR and STIR ───────────────────────────────
        if contrast == "FLAIR":
            # TI that nulls CSF.  Uses species/field values from species_params
            # when self.species and self.field_T are set; otherwise falls back
            # to the human-3T value in TISSUE_RELAXATION.
            TI_use = self.null_ti("CSF", TR=TR) if TI is None else TI
            sig = _ir_se_signal(PD, T1, T2, TR, TE, TI_use)

        elif contrast == "STIR":
            # TI that nulls fat.
            TI_use = self.null_ti("Fat", TR=TR) if TI is None else TI
            sig = _ir_se_signal(PD, T1, T2, TR, TE, TI_use)

        elif contrast == "SE":
            sig = _se_signal(PD, T1, T2, TR, TE)

        elif contrast == "IR":
            if TI is None:
                raise ValueError("TI must be provided for IR contrast.")
            sig = _ir_se_signal(PD, T1, T2, TR, TE, TI)

        elif contrast == "GRE":
            T2s = np.maximum(self.T2s, 0.5) if self.T2s is not None else T2 * 0.8
            sig = _gre_signal(PD, T1, T2s, TR, TE, FA)

        elif contrast == "BSSFP":
            sig = _bssfp_signal(PD, T1, T2, TR, FA)

        elif contrast == "DWI":
            if self.ADC is None:
                raise ValueError(
                    "ADC map required for DWI synthesis. "
                    "Provide adc_map in SyntheticMRI.from_maps()."
                )
            sig = _dwi_signal(PD, T1, T2, self.ADC, TR, TE, b)

        else:
            raise ValueError(
                f"Unknown contrast '{contrast}'. Choose from: {list(_SYNTH_REGISTRY.keys())}"
            )

        # Replace NaN/Inf with 0
        sig = np.where(np.isfinite(sig), sig, 0.0)
        sig = np.clip(sig, 0.0, None)

        if normalise and sig.max() > 0:
            sig = sig / sig.max() * 4095.0

        return sig.astype(np.float32)

    # ------------------------------------------------------------------
    # Standard clinical contrast suite
    # ------------------------------------------------------------------

    # Clinically standard synthesis targets with typical parameters
    STANDARD_CONTRASTS: ClassVar[dict[str, tuple[str, dict[str, Any]]]] = {
        # Name         : (contrast, kwargs)
        "T1w_SE": ("SE", {"TR": 600.0, "TE": 10.0}),
        "T2w_SE": ("SE", {"TR": 5000.0, "TE": 90.0}),
        "PDw_SE": ("SE", {"TR": 5000.0, "TE": 10.0}),
        "FLAIR": ("FLAIR", {"TR": 9000.0, "TE": 90.0}),
        "STIR": ("STIR", {"TR": 4000.0, "TE": 60.0}),
        "T2w_GRE": ("GRE", {"TR": 500.0, "TE": 20.0, "FA": 30.0}),
        "T1w_GRE": ("GRE", {"TR": 50.0, "TE": 5.0, "FA": 70.0}),
        "DWI_b1000": ("DWI", {"TR": 5000.0, "TE": 80.0, "b": 1000.0}),
    }

    def write_standard_contrasts(
        self,
        outdir: str,
        subject_id: str = "sub",
        prefix: str = "",
    ) -> dict[str, Path]:
        """
        Synthesise and write all standard clinical contrasts to disk.

        Parameters
        ----------
        outdir : str
            Output directory.
        subject_id : str
            Subject label used in filenames.
        prefix : str
            Optional filename prefix.

        Returns
        -------
        dict {contrast_name: output_path}
        """
        os.makedirs(outdir, exist_ok=True)
        out_paths: dict[str, Path] = {}

        for name, (contrast, kwargs) in self.STANDARD_CONTRASTS.items():
            # Skip DWI if no ADC map available
            if contrast == "DWI" and self.ADC is None:
                warnings.warn(
                    f"Skipping {name}: no ADC map available. "
                    "Provide adc_map in SyntheticMRI.from_maps(, stacklevel=2).",
                    UserWarning,
                    stacklevel=2,
                )
                continue

            try:
                img = self.synthesise(contrast, **kwargs)
            except ValueError as e:
                warnings.warn(f"Skipping {name}: {e}", UserWarning, stacklevel=2)
                continue

            fname = f"{prefix}sub-{subject_id}_desc-{name}_synthetic.nii.gz"
            path = Path(outdir) / fname
            to_ants(img, self.spacing, self.origin).to_file(str(path))

            # JSON sidecar with synthesis provenance
            sidecar = {
                "SeriesDescription": f"Synthetic {name}",
                "SynthesisContrast": contrast,
                "SynthesisParams": kwargs,
                "SourceMaps": self.meta,
                "SoftwareName": "mri-suite SyntheticMRI",
            }
            path.with_suffix("").with_suffix(".json").write_text(
                json.dumps(sidecar, indent=2, default=str)
            )
            out_paths[name] = path
            logger.info(f"  Wrote {name} → {path.name}")

        logger.info(f"[SyntheticMRI] {len(out_paths)} contrasts written to '{outdir}'.")
        return out_paths

    # ------------------------------------------------------------------
    # Tissue nulling utilities
    # ------------------------------------------------------------------

    def null_ti(
        self,
        tissue: str = "CSF",
        TR: float = 9000.0,
        T1_override: float | None = None,
        species: str | None = None,
        field_T: float | None = None,
    ) -> float:
        """
        Compute the inversion time that nulls a target tissue.

        For long TR (TR >> T1):  TI_null ≈ T1_tissue * ln(2)
        For finite TR:           TI_null = T1_tissue * ln(2 / (1 + exp(-TR/T1)))

        Parameters
        ----------
        tissue : str
            Tissue name.  One of: 'CSF', 'WhiteMatter', 'GrayMatter', 'Fat',
            'Muscle', 'BloodArterial'.
        TR : float
            Repetition time (ms).
        T1_override : float or None
            Override the T1 for this tissue (ms).  Ignores species/field_T.
        species : str or None
            Species for T1 lookup.  Defaults to self.species ('human').
        field_T : float or None
            Field strength for T1 lookup.  Defaults to self.field_T (3.0).

        Returns
        -------
        TI_null : float  Inversion time in ms.
        """
        sp = species if species is not None else self.species
        fld = field_T if field_T is not None else self.field_T

        if T1_override is not None:
            T1 = float(T1_override)
        else:
            T1 = _tissue_t1_ms(tissue, sp, fld)

        TI = T1 * np.log(2.0 / (1.0 + np.exp(-TR / T1)))
        return float(TI)

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        shape = self.T1.shape
        has = [k for k, v in [("T2s", self.T2s), ("ADC", self.ADC)] if v is not None]
        extra = f", extra_maps={has}" if has else ""
        return f"SyntheticMRI(shape={shape}{extra})"
