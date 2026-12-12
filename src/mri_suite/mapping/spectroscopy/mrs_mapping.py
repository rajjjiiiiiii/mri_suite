"""
MRS Mapping — MR Spectroscopy Basis Spectrum Fitting
=====================================================
Fits a linear combination of metabolite basis spectra to MRS data,
yielding relative concentration estimates for key brain metabolites.

Approach
--------
Implements a simplified LCModel-style fitting:
  1. Frequency-domain least squares over a user-defined spectral range.
  2. A low-order polynomial baseline to account for broad macromolecule
     and residual water signals.
  3. Optional Lorentzian line broadening per metabolite (shared width or
     per-metabolite).

Metabolites supported
---------------------
The default basis set includes the standard clinical brain metabolites:
  NAA   — N-acetylaspartate   (neuronal marker)
  Cr    — Creatine + PCr      (energy metabolism)
  Cho   — Choline compounds   (membrane turnover)
  mI    — Myo-inositol        (glial marker)
  Glx   — Glutamate+Glutamine (excitatory neurotransmission)
  Lac   — Lactate             (anaerobic metabolism)

Custom basis spectra (e.g. from LCModel .basis files or simulated FIDs)
can be supplied via the `basis` parameter.

Ratios
------
The most clinically used ratios are computed automatically:
  NAA/Cr, Cho/Cr, NAA/Cho, mI/Cr, Glx/Cr

References
----------
Provencher SW (1993). Estimation of metabolite concentrations from localized
in vivo proton NMR spectra. Magn Reson Med 30(6):672-679. (LCModel)

Near J et al. (2021). Preprocessing, analysis and quantification in single-
voxel magnetic resonance spectroscopy: experts' consensus recommendations.
NMR Biomed 34(5):e4257.

Quick start
-----------
    from mri_suite.mapping.spectroscopy.mrs_mapping import fit_mrs_spectrum, load_mrs_fid

    # Load a single-voxel FID (time-domain)
    fid, header = load_mrs_fid("sub01.rda")   # or .sdat / .7 / .nii

    # Fit with default brain basis set
    result = fit_mrs_spectrum(fid, header)
    print(result['concentrations'])   # {'NAA': 8.2, 'Cr': 4.5, ...}
    print(result['ratios'])           # {'NAA/Cr': 1.82, ...}
"""



from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

logger = logging.getLogger(__name__)

# ============================================================================
# Default basis spectra (Lorentzian peaks at literature chemical shifts)
# Chemical shifts in ppm relative to TMS (4.7 ppm = water)
# ============================================================================

# (metabolite, [(ppm, relative_amplitude), ...])
__all__ = [
    "load_mrs_fid",
    "build_basis_matrix",
    "fit_mrs_spectrum",
]
_DEFAULT_PEAKS: dict[str, list[tuple[float, float]]] = {
    "NAA": [(2.01, 1.0), (2.49, 0.1), (2.67, 0.1)],
    "Cr":  [(3.03, 1.0), (3.93, 0.6)],
    "Cho": [(3.20, 1.0), (3.50, 0.1)],
    "mI":  [(3.55, 1.0), (3.27, 0.5), (4.06, 0.3)],
    "Glx": [(2.35, 1.0), (2.12, 0.8), (3.75, 0.5)],
    "Lac": [(1.31, 1.0), (4.10, 0.1)],
}

# Standard clinical ratios to compute
_DEFAULT_RATIOS = [
    ("NAA", "Cr"),
    ("Cho", "Cr"),
    ("NAA", "Cho"),
    ("mI",  "Cr"),
    ("Glx", "Cr"),
]


# ============================================================================
# Synthetic basis generation
# ============================================================================

def _lorentzian(ppm_axis: np.ndarray, centre_ppm: float,
                amplitude: float, lw_hz: float, sw_hz: float) -> np.ndarray:
    """Lorentzian peak on a ppm axis."""
    hz_axis = (centre_ppm - ppm_axis) * sw_hz   # convert ppm → Hz offset
    return amplitude * (lw_hz / 2.0) / (hz_axis ** 2 + (lw_hz / 2.0) ** 2)


def build_basis_matrix(
    ppm_axis:   np.ndarray,
    metabolites: dict[str, list[tuple[float, float]]] | None = None,
    lw_hz:      float = 5.0,
    sw_hz:      float = 2000.0,
) -> tuple[np.ndarray, list[str]]:
    """
    Build a basis matrix of Lorentzian metabolite spectra.

    Parameters
    ----------
    ppm_axis : (N,) chemical shift axis in ppm.
    metabolites : dict or None
        {metabolite_name: [(ppm, amplitude), ...]} peak definitions.
        Defaults to _DEFAULT_PEAKS (standard brain basis).
    lw_hz : float
        Lorentzian linewidth in Hz. Default 5 Hz.
    sw_hz : float
        Spectral width in Hz (for ppm → Hz conversion). Default 2000 Hz (3T ¹H).

    Returns
    -------
    basis : (N, K) array of K metabolite basis spectra.
    names : list of K metabolite names.
    """
    if metabolites is None:
        metabolites = _DEFAULT_PEAKS

    basis = []
    names = []
    for name, peaks in metabolites.items():
        spectrum = np.zeros(len(ppm_axis))
        for centre, amp in peaks:
            spectrum += _lorentzian(ppm_axis, centre, amp, lw_hz, sw_hz)
        # Normalise each basis spectrum to unit amplitude
        if spectrum.max() > 0:
            spectrum /= spectrum.max()
        basis.append(spectrum)
        names.append(name)

    return np.column_stack(basis), names


# ============================================================================
# FID loading
# ============================================================================

def load_mrs_fid(filepath: str) -> tuple[np.ndarray, dict]:
    """
    Load an MRS FID from common file formats.

    Supported formats:
        .rda     — Siemens raw data (ASCII + binary)
        .nii / .nii.gz — NIfTI-MRS format (recent standard)
        .npy     — numpy array (FID already extracted)

    Parameters
    ----------
    filepath : str

    Returns
    -------
    fid : np.ndarray  Complex FID time series.
    header : dict     Acquisition metadata (sw_hz, te_ms, tr_ms, B0_T, …).
    """
    p = Path(filepath)
    ext = "".join(p.suffixes).lower()

    if ext == ".npy":
        fid = np.load(filepath)
        return fid, {}

    if ".nii" in ext:
        try:
            import ants
            im  = ants.image_read(filepath)
            arr = im.numpy()
            # NIfTI-MRS stores real+imag as last two channels
            if arr.ndim >= 4 and arr.shape[-1] == 2:
                fid = arr[..., 0] + 1j * arr[..., 1]
            else:
                fid = arr.ravel().astype(complex)
            # Try JSON sidecar
            hdr = {}
            jp = p.parent / f"{p.name.split('.')[0]}.json"
            if jp.exists():
                hdr = json.loads(jp.read_text())
            return fid, hdr
        except ImportError:
            raise ImportError("antspyx required for NIfTI-MRS loading")

    if ext == ".rda":
        # Siemens .rda: ASCII header then binary FID
        with open(filepath, "rb") as fh:
            raw = fh.read()
        # Find header end marker
        end = raw.find(b">>> End of header <<<")
        header_bytes = raw[:end].decode("latin-1", errors="ignore")
        fid_bytes    = raw[end + 25:]

        header: dict = {}
        for line in header_bytes.splitlines():
            if ":" in line:
                k, _, v = line.partition(":")
                header[k.strip()] = v.strip()

        n_points = int(header.get("VectorSize", 1024))
        fid_vals = np.frombuffer(fid_bytes, dtype=np.float64)
        if len(fid_vals) >= 2 * n_points:
            fid = fid_vals[:n_points] + 1j * fid_vals[n_points:2 * n_points]
        else:
            fid = fid_vals.astype(complex)

        sw  = float(header.get("SweepWidth", 2000.0))
        te  = float(header.get("TE", 30.0))
        tr  = float(header.get("TR", 2000.0))
        return fid, {"sw_hz": sw, "te_ms": te, "tr_ms": tr}

    raise ValueError(
        f"Unsupported MRS file format: '{ext}'. "
        "Supported: .rda, .nii, .nii.gz, .npy"
    )


# ============================================================================
# Spectrum fitting
# ============================================================================

def fit_mrs_spectrum(
    fid:          np.ndarray,
    header:       dict | None = None,
    ppm_range:    tuple[float, float] = (0.5, 4.2),
    basis:        np.ndarray | None = None,
    basis_names:  list[str] | None = None,
    lw_hz:        float = 5.0,
    n_baseline:   int = 3,
    apodization:  float = 5.0,
) -> dict:
    """
    Fit a linear combination of basis spectra to an MRS FID.

    Steps
    -----
    1. Apodize the FID (exponential decay) to improve SNR.
    2. FFT to frequency domain, construct ppm axis.
    3. Non-negative least squares fit of basis + polynomial baseline
       over ppm_range.
    4. Compute metabolite ratios.

    Parameters
    ----------
    fid : np.ndarray
        Complex FID time series.
    header : dict or None
        Acquisition metadata.  Keys used: sw_hz (spectral width in Hz),
        B0_T (field strength).  Defaults: sw_hz=2000, B0_T=3.0.
    ppm_range : (float, float)
        Spectral fitting window in ppm.  Default (0.5, 4.2) excludes water.
    basis : np.ndarray or None
        (N_points, K) pre-built basis matrix.  If None, the default
        Lorentzian brain basis is generated automatically.
    basis_names : list of str or None
        Names corresponding to basis columns.
    lw_hz : float
        Lorentzian linewidth for auto-generated basis. Default 5 Hz.
    n_baseline : int
        Order of polynomial baseline. Default 3.
    apodization : float
        Exponential apodization in Hz. Default 5 Hz.

    Returns
    -------
    dict with keys:
        'concentrations' : dict {metabolite: relative_amplitude}
        'ratios'         : dict {'{A}/{B}': value}
        'spectrum'       : (N_pts,) real observed spectrum (fitted window)
        'fitted'         : (N_pts,) fitted spectrum
        'residual'       : (N_pts,) residual
        'ppm_axis'       : (N_pts,) ppm axis for fitted window
        'snr'            : float  signal-to-noise estimate
        'lw_hz_fitted'   : float  estimated linewidth of NAA peak
    """
    if header is None:
        header = {}

    sw_hz = float(header.get("sw_hz", 2000.0))
    B0_T  = float(header.get("B0_T",  3.0))
    sf_hz = B0_T * 42.577e6     # ¹H Larmor frequency

    N = len(fid)
    # Apodize: multiply by decaying exponential to reduce noise truncation
    t = np.arange(N) / sw_hz
    fid_apo = fid * np.exp(-np.pi * apodization * t)

    # FFT → complex spectrum; construct ppm axis
    spec_complex = np.fft.fftshift(np.fft.fft(fid_apo))
    freq_hz      = np.fft.fftshift(np.fft.fftfreq(N, 1.0 / sw_hz))
    ppm_axis     = freq_hz / sf_hz * 1e6 + 4.7   # reference to water at 4.7 ppm
    spec_real    = spec_complex.real

    # Restrict to fitting window
    in_range = (ppm_axis >= ppm_range[0]) & (ppm_axis <= ppm_range[1])
    ppm_fit  = ppm_axis[in_range]
    spec_fit = spec_real[in_range]
    N_fit    = int(in_range.sum())

    if N_fit < 10:
        warnings.warn("Fitting window contains fewer than 10 points.", UserWarning, stacklevel=2)

    # Build or validate basis matrix
    if basis is None:
        basis, basis_names = build_basis_matrix(
            ppm_fit, lw_hz=lw_hz, sw_hz=sw_hz
        )
    else:
        if basis_names is None:
            raise ValueError("basis_names is required when a custom basis is given")
        basis = basis[in_range, :]

    # Polynomial baseline columns
    ppm_norm  = (ppm_fit - ppm_fit.mean()) / max(ppm_fit.std(), 1e-9)
    baseline  = np.column_stack([ppm_norm ** i for i in range(n_baseline + 1)])

    # NNLS for metabolite columns; baseline can be negative so solve jointly
    # via unconstrained LS for baseline and NNLS for metabolites.
    # Two-step: NNLS metabolites first, then unconstrained baseline residual.
    coeffs_met, _ = nnls(basis, spec_fit)
    residual_1    = spec_fit - basis @ coeffs_met
    coeffs_bl, _, _, _ = np.linalg.lstsq(baseline, residual_1, rcond=None)

    fitted   = basis @ coeffs_met + baseline @ coeffs_bl
    residual = spec_fit - fitted

    # Concentrations (relative to NAA if present)
    concentrations = {name: float(coeffs_met[i])
                      for i, name in enumerate(basis_names)}

    # Normalise to Cr if present (most stable reference)
    ref_key = "Cr" if "Cr" in concentrations else None
    if ref_key and concentrations[ref_key] > 0:
        scale = concentrations[ref_key]
        concentrations_norm = {k: v / scale for k, v in concentrations.items()}
    else:
        concentrations_norm = concentrations.copy()

    # Ratios
    ratios = {}
    for a, b in _DEFAULT_RATIOS:
        if a in concentrations and b in concentrations:
            den = concentrations[b]
            ratios[f"{a}/{b}"] = (concentrations[a] / den
                                   if den > 0 else np.nan)

    # SNR estimate: max(spec) / std(residual)
    snr = float(spec_fit.max() / max(np.std(residual), 1e-12))

    # Linewidth estimate from NAA peak (2.01 ppm)
    naa_region = np.abs(ppm_fit - 2.01) < 0.2
    if naa_region.sum() > 3:
        naa_peak = float(spec_fit[naa_region].max())
        half_max = naa_peak / 2.0
        above    = ppm_fit[naa_region][spec_fit[naa_region] >= half_max]
        lw_ppm   = float(above[-1] - above[0]) if len(above) > 1 else np.nan
        lw_fitted_hz = lw_ppm * sf_hz / 1e6
    else:
        lw_fitted_hz = np.nan

    return {
        "concentrations":  concentrations,
        "concentrations_normalised": concentrations_norm,
        "ratios":          ratios,
        "spectrum":        spec_fit,
        "fitted":          fitted,
        "residual":        residual,
        "ppm_axis":        ppm_fit,
        "snr":             snr,
        "lw_hz_fitted":    lw_fitted_hz,
        "basis_names":     basis_names,
    }
