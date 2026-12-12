"""
Multi-voxel MR Spectroscopic Imaging (MRSI) Processing
=======================================================
FID-based MRSI pipeline: apodisation, zero-filling, FFT, frequency
referencing, baseline correction, peak integration, and metabolite maps.

Physics background
------------------
MRSI signals are acquired as free induction decays (FIDs) in the time
domain.  Each voxel of the k-space grid yields a time-domain FID
s(t) that encodes the resonance frequencies of all metabolites present.
The complex FID is Fourier-transformed to yield a complex spectrum
S(f).  Key processing steps:

1. **Apodisation** — multiply the FID by an exponential decay window
   exp(-π · lb · t) to suppress truncation sidebands at the cost of
   controlled line-broadening (Lorentzian).  lb is expressed in Hz.

2. **Zero-filling** — pad the FID with zeros before the FFT to
   interpolate the spectrum and improve apparent spectral resolution.
   Padding to the next power of 2 reduces FFT computation cost.

3. **Fourier transform** — np.fft.fft followed by np.fft.fftshift
   centres the zero-frequency component.  Frequencies are expressed
   as offsets relative to the carrier (Hz).

4. **Frequency referencing** — scanner-induced B0 drift shifts all
   peaks.  The water resonance at 4.7 ppm is used as a universal
   reference; the spectrum is shifted (on a fixed ppm axis) so the
   water peak falls on the bin nearest 4.7 ppm.

5. **Baseline correction** — smooth baseline artefacts (residual
   water, macromolecule background) are estimated by a polynomial
   or median filter and subtracted (not implemented in this module;
   users may pass pre-corrected spectra).

6. **Peak integration** — the area under a metabolite peak within its
   characteristic ppm window is computed via the trapezoid rule over
   |spectrum| (complex spectra are integrated in magnitude).

7. **Metabolite ratio** — ratios relative to a reference metabolite
   (usually total creatine, Cr) suppress spatial B1 and receiver
   coil sensitivty variations.

Standard ppm windows (1.5 T / 3 T / 7 T brain)
-----------------------------------------------
water:    4.5 – 5.0 ppm
NAA:      1.8 – 2.2 ppm  (N-acetyl aspartate, ~2.01 ppm)
Cr:       2.9 – 3.1 ppm  (creatine + phosphocreatine, ~3.02 ppm)
Cho:      3.1 – 3.3 ppm  (choline, ~3.22 ppm)
mI:       3.5 – 3.6 ppm  (myo-inositol, ~3.56 ppm)
Glx:      2.1 – 2.5 ppm  (glutamate + glutamine combined)
lactate:  1.2 – 1.4 ppm  (doublet, ~1.33 ppm)

References
----------
Provencher SW (1993). Estimation of metabolite concentrations from
localized in vivo proton NMR spectra. Magn Reson Med 30(6):672-9.

Near J et al. (2021). Preprocessing, analysis and quantification in
single-voxel magnetic resonance spectroscopy: experts' consensus
recommendations. NMR Biomed 34(5):e4257.

Oz G et al. (2014). Clinical proton MR spectroscopy in central nervous
system disorders. Radiology 270(3):658-79.

Quick start
-----------
    import numpy as np
    from mri_suite.mapping.spectroscopy.mrsi_mapping import fid_to_spectrum, hz_to_ppm
    from mri_suite.mapping.spectroscopy.mrsi_mapping import correct_frequency_reference, compute_metabolite_maps

    rng = np.random.default_rng(0)
    fid = rng.standard_normal((8, 8, 1, 512)).astype(np.complex64)

    spectrum, freq_hz = fid_to_spectrum(fid, dwell_time_s=1e-3, n_zerofill=1)
    ppm = hz_to_ppm(freq_hz, carrier_freq_mhz=127.7)

    spec_ref, ppm_ref = correct_frequency_reference(
        np.abs(spectrum), ppm
    )
    maps = compute_metabolite_maps(spec_ref, ppm_ref)
    print(maps["NAA_Cr_ratio"].shape)   # (8, 8, 1)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mri_suite.core.io import image_geometry, save_nifti

logger = logging.getLogger(__name__)

# ============================================================================
# Public API
# ============================================================================

__all__ = [
    "apodise_fid",
    "fid_to_spectrum",
    "hz_to_ppm",
    "correct_frequency_reference",
    "integrate_peak",
    "compute_metabolite_maps",
    "MRSIResult",
    "DEFAULT_PPM_WINDOWS",
]

# ============================================================================
# Constants
# ============================================================================

#: Default ppm integration windows for common brain metabolites.
DEFAULT_PPM_WINDOWS: dict[str, tuple[float, float]] = {
    "water": (4.5, 5.0),
    "NAA": (1.8, 2.2),
    "Cr": (2.9, 3.1),
    "Cho": (3.1, 3.3),
    "mI": (3.5, 3.6),
    "Glx": (2.1, 2.5),
    "lactate": (1.2, 1.4),
}


# ============================================================================
# I/O helpers
# ============================================================================


def _load_image(path: str) -> np.ndarray:
    """Load a NIfTI via ANTs and return a float32 numpy array."""
    import ants  # lazy import — antspyx not required for pure-numpy usage

    return ants.image_read(str(path)).numpy().astype(np.float32)


def _save_nifti(
    array: np.ndarray,
    outdir: str,
    filename: str,
    reference_path: str = "",
    geometry=None,
) -> None:
    """Save *array* in *outdir* (no-op when *outdir* is empty).

    Geometry comes from *geometry* or, failing that, from *reference_path*.
    """
    if not outdir:
        return
    out_path = Path(outdir) / filename
    save_nifti(array, out_path, geometry=geometry or image_geometry(reference_path or None))
    logger.debug("Saved NIfTI: %s", out_path)


# ============================================================================
# Dataclass
# ============================================================================


@dataclass
class MRSIResult:
    """Container for a complete MRSI pipeline result.

    Attributes
    ----------
    naa_cr_ratio : np.ndarray
        Voxel-wise NAA / Cr ratio map (x, y, z).
    cho_cr_ratio : np.ndarray
        Voxel-wise Cho / Cr ratio map (x, y, z).
    metabolite_maps : dict
        Raw integrated intensity maps per metabolite and ratio maps.
    ppm_axis : np.ndarray
        Chemical shift axis in ppm (n_freq,).
    """

    naa_cr_ratio: np.ndarray
    cho_cr_ratio: np.ndarray
    metabolite_maps: dict
    ppm_axis: np.ndarray


# ============================================================================
# Apodisation
# ============================================================================


def apodise_fid(
    fid: np.ndarray,
    dwell_time_s: float,
    lb_hz: float = 5.0,
) -> np.ndarray:
    """
    Multiply FID by an exponential Lorentzian apodisation window.

    The window is exp(-π · lb_hz · t) where t is the time axis
    reconstructed from the dwell time.  Apodisation reduces
    truncation sidebands (Gibbs ringing) at the cost of controlled
    line-broadening equal to *lb_hz* Hz.

    Parameters
    ----------
    fid : np.ndarray
        (..., n_timepoints) — last axis is the time domain.  May be
        real or complex.
    dwell_time_s : float
        Dwell time per sample in seconds (reciprocal of spectral width
        in Hz).
    lb_hz : float
        Lorentzian line-broadening factor in Hz.  Default 5.0 Hz.
        Set to 0.0 to disable apodisation.

    Returns
    -------
    np.ndarray
        Apodised FID, same shape and dtype as *fid*.
    """
    fid = np.asarray(fid)
    n_tp = fid.shape[-1]
    t = np.arange(n_tp, dtype=np.float64) * dwell_time_s
    window = np.exp(-np.pi * lb_hz * t)
    # Broadcast window over all leading spatial dimensions
    shape = (1,) * (fid.ndim - 1) + (n_tp,)
    return fid * window.reshape(shape)


# ============================================================================
# FID → spectrum
# ============================================================================


def fid_to_spectrum(
    fid: np.ndarray,
    dwell_time_s: float,
    n_zerofill: int = 0,
    apodise_hz: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a time-domain FID to a frequency-domain spectrum.

    Processing order:

    1. Optional apodisation (if *apodise_hz* > 0).
    2. Zero-filling to the next power of 2 (if *n_zerofill* > 0).
       n_zerofill=1 doubles the length; n_zerofill=2 quadruples it.
    3. FFT along the last axis followed by fftshift to centre DC.

    Parameters
    ----------
    fid : np.ndarray
        (..., n_timepoints) time-domain signal (real or complex).
    dwell_time_s : float
        Dwell time per sample in seconds.
    n_zerofill : int
        Number of zero-filling doublings.  0 = no zero-filling.
    apodise_hz : float
        Line-broadening factor passed to :func:`apodise_fid`.
        0.0 disables apodisation.

    Returns
    -------
    spectrum : np.ndarray
        (..., N) complex spectrum after FFT and fftshift.
    freq_hz : np.ndarray
        (N,) frequency axis in Hz (centred at 0 Hz).
    """
    fid = np.asarray(fid, dtype=np.complex128)

    if apodise_hz > 0.0:
        fid = apodise_fid(fid, dwell_time_s, lb_hz=apodise_hz)

    n_orig = fid.shape[-1]
    n_fft = n_orig
    if n_zerofill > 0:
        # Determine target length: next power of 2 at least 2^n_zerofill × n_orig
        target = n_orig * (2**n_zerofill)
        n_fft = int(2 ** np.ceil(np.log2(target)))

    # Zero-pad if needed
    if n_fft > n_orig:
        pad_width = [(0, 0)] * (fid.ndim - 1) + [(0, n_fft - n_orig)]
        fid = np.pad(fid, pad_width, mode="constant")

    spectrum = np.fft.fftshift(np.fft.fft(fid, n=n_fft, axis=-1), axes=-1)
    sw_hz = 1.0 / dwell_time_s
    freq_hz = np.fft.fftshift(np.fft.fftfreq(n_fft, d=dwell_time_s))

    logger.debug(
        "fid_to_spectrum: n_orig=%d, n_fft=%d, sw=%.1f Hz",
        n_orig,
        n_fft,
        sw_hz,
    )
    return spectrum, freq_hz


# ============================================================================
# Hz → ppm conversion
# ============================================================================


def hz_to_ppm(
    freq_hz: np.ndarray,
    carrier_freq_mhz: float,
    water_ref_ppm: float = 4.7,
) -> np.ndarray:
    """
    Convert frequency offsets in Hz to chemical shift in ppm.

    The conversion is:

        ppm = freq_hz / carrier_freq_mhz + water_ref_ppm

    where *carrier_freq_mhz* is the proton Larmor frequency at the
    scanner's B0 field (e.g. 127.7 MHz at 3 T, 63.9 MHz at 1.5 T,
    297.2 MHz at 7 T).

    Parameters
    ----------
    freq_hz : np.ndarray
        Frequency offsets in Hz (any shape).
    carrier_freq_mhz : float
        1H Larmor frequency in MHz at the static field strength B0.
    water_ref_ppm : float
        Chemical shift of the water resonance used as reference
        (default 4.7 ppm).

    Returns
    -------
    np.ndarray
        Chemical shift axis in ppm, same shape as *freq_hz*.
    """
    freq_hz = np.asarray(freq_hz, dtype=np.float64)
    return freq_hz / carrier_freq_mhz + water_ref_ppm


# ============================================================================
# Frequency referencing
# ============================================================================


def correct_frequency_reference(
    spectrum: np.ndarray,
    ppm_axis: np.ndarray,
    water_window_ppm: tuple[float, float] = (4.5, 5.0),
    reference_ppm: float = 4.7,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Align the water peak to *reference_ppm* (default 4.7 ppm).

    The water peak is located as the maximum of the (spatially averaged)
    magnitude spectrum within *water_window_ppm*.  The spectrum is then
    circularly shifted along the frequency axis by the integer number of
    bins that moves this peak onto the bin of the **fixed** ppm axis
    closest to *reference_ppm*.  The ppm axis itself is not modified, so
    after correction every resonance is read at its corrected chemical
    shift (frequency referencing as in Near et al. 2021, NMR Biomed
    34:e4257).

    Why an integer circular shift: for a DFT spectrum, a circular shift
    by k bins is exactly the spectrum of the FID multiplied by
    exp(i·2π·k·n/N), i.e. a pure frequency offset of k·SW/N Hz (Fourier
    shift theorem).  It therefore preserves line shape and peak areas
    exactly and works for complex, real-part or magnitude spectra alike,
    whereas sub-bin interpolation of magnitude spectra would distort the
    line shape.  The residual misalignment is at most half a bin; use
    zero-filling (:func:`fid_to_spectrum` ``n_zerofill``) to reduce it.
    Points shifted past one end of the spectral width wrap to the other
    end, exactly as aliasing does for a frequency-shifted FID.

    Parameters
    ----------
    spectrum : np.ndarray
        (..., n_freq) spectral array.  For multi-voxel data the last
        axis is the frequency axis; the shift is computed from the
        mean magnitude spectrum across leading dimensions and applied
        to all voxels.
    ppm_axis : np.ndarray
        (n_freq,) monotonic chemical shift axis in ppm.
    water_window_ppm : tuple of float
        (ppm_min, ppm_max) search window for the water peak.
        Default (4.5, 5.0).
    reference_ppm : float
        Chemical shift the water peak is moved to.  Default 4.7 ppm.

    Returns
    -------
    shifted_spectrum : np.ndarray
        Spectrum shifted so the water peak lies at *reference_ppm* on
        the returned axis.
    ppm_axis : np.ndarray
        The (unchanged, monotonic) ppm axis, returned for backward
        compatibility.
    """
    spectrum = np.asarray(spectrum)
    ppm_axis = np.asarray(ppm_axis, dtype=np.float64)

    ppm_lo, ppm_hi = water_window_ppm
    in_window = (ppm_axis >= ppm_lo) & (ppm_axis <= ppm_hi)

    if not np.any(in_window):
        logger.warning(
            "No ppm axis points fall within water window (%.2f, %.2f). "
            "Frequency referencing skipped.",
            ppm_lo,
            ppm_hi,
        )
        return spectrum, ppm_axis

    # Use mean magnitude over spatial dims for robust peak finding
    if spectrum.ndim > 1:
        mean_spec = np.abs(spectrum).mean(axis=tuple(range(spectrum.ndim - 1)))
    else:
        mean_spec = np.abs(spectrum)

    # Find peak within window
    window_indices = np.where(in_window)[0]
    peak_local = int(np.argmax(mean_spec[window_indices]))
    peak_idx = int(window_indices[peak_local])

    # Target index on the fixed axis: bin closest to the reference shift
    target_idx = int(np.argmin(np.abs(ppm_axis - reference_ppm)))

    shift = target_idx - peak_idx
    if shift == 0:
        return spectrum, ppm_axis

    # Move the data, not the labels: the axis stays fixed and monotonic.
    shifted_spectrum = np.roll(spectrum, shift, axis=-1)

    logger.debug(
        "Frequency reference correction: water %.4f -> %.4f ppm (shift=%+d bins).",
        ppm_axis[peak_idx],
        ppm_axis[target_idx],
        shift,
    )
    return shifted_spectrum, ppm_axis


# ============================================================================
# Peak integration
# ============================================================================


def integrate_peak(
    spectrum: np.ndarray,
    ppm_axis: np.ndarray,
    ppm_min: float,
    ppm_max: float,
) -> np.ndarray:
    """
    Integrate the absolute spectrum over a ppm window.

    Uses the trapezoid rule (``scipy.integrate.trapezoid`` when
    available, otherwise ``np.trapz``) to integrate ``|spectrum|``
    over the indices where ``ppm_min <= ppm_axis <= ppm_max``.

    Parameters
    ----------
    spectrum : np.ndarray
        (..., n_freq) spectral array.  Integration is performed along
        the last axis.
    ppm_axis : np.ndarray
        (n_freq,) chemical shift axis in ppm.
    ppm_min : float
        Lower bound of the integration window in ppm.
    ppm_max : float
        Upper bound of the integration window in ppm.

    Returns
    -------
    np.ndarray
        Integrated intensity map, shape = spectrum.shape[:-1].
        Returns an array of zeros if no ppm points fall in the window.
    """
    try:
        from scipy.integrate import trapezoid as _trapz
    except ImportError:
        _trapz = np.trapz  # type: ignore[attr-defined]

    ppm_axis = np.asarray(ppm_axis, dtype=np.float64)
    spectrum = np.asarray(spectrum)

    mask = (ppm_axis >= ppm_min) & (ppm_axis <= ppm_max)
    if not np.any(mask):
        logger.warning(
            "integrate_peak: no points in window [%.2f, %.2f] ppm.",
            ppm_min,
            ppm_max,
        )
        return np.zeros(spectrum.shape[:-1], dtype=np.float64)

    sub_spec = np.abs(spectrum[..., mask])
    sub_ppm = ppm_axis[mask]

    if sub_spec.shape[-1] == 1:
        # Single point — return zero (can't integrate a single sample)
        return np.zeros(spectrum.shape[:-1], dtype=np.float64)

    return _trapz(sub_spec, x=sub_ppm, axis=-1)


# ============================================================================
# Metabolite maps
# ============================================================================


def compute_metabolite_maps(
    spectrum_4d: np.ndarray,
    ppm_axis: np.ndarray,
    mask: np.ndarray | None = None,
    metabolites: dict | None = None,
    reference: str = "Cr",
    outdir: str = "",
    geometry: Any = None,
) -> dict:
    """
    Compute voxel-wise metabolite maps and ratios from MRSI spectra.

    For each metabolite in *metabolites* the function integrates the
    magnitude |spectrum| over the ppm window (via :func:`integrate_peak`)
    and builds a spatial intensity map.  Complex spectra are integrated
    in magnitude (phase-independent); real input (magnitude or phased
    real part) is integrated as |value|.
    Ratio maps (relative to *reference*) are computed for every
    non-reference metabolite.

    Parameters
    ----------
    spectrum_4d : np.ndarray
        (x, y, z, n_freq) complex, magnitude or real-part spectra.
        Complex input is integrated in magnitude, not truncated to its
        real part.
    ppm_axis : np.ndarray
        (n_freq,) chemical shift axis in ppm.
    mask : np.ndarray or None
        Boolean (x, y, z) mask.  Voxels outside the mask are set to 0
        in all output maps.  If ``None``, all voxels are included.
    metabolites : dict or None
        Mapping of ``{"name": (ppm_min, ppm_max)}`` pairs.  Defaults
        to ``DEFAULT_PPM_WINDOWS`` without the water entry:
        NAA, Cr, Cho, mI, Glx, lactate.
    reference : str
        Metabolite name used as the ratio denominator.  Must appear in
        *metabolites*.  Default ``"Cr"``.
    outdir : str
        Output directory for NIfTI maps.  Pass ``""`` (default) to
        suppress file output.

    geometry : str, ImageGeometry or None
        Geometry for saved maps: a reference NIfTI path (e.g. the
        source image) or an ImageGeometry.  Without it maps are written
        with 1 mm isotropic voxels at the origin.
    Returns
    -------
    dict
        ``{name}_map``     — (x, y, z) integrated intensity map.
        ``{name}_{ref}_ratio`` — (x, y, z) ratio map for each
                                  non-reference metabolite.
        ``ppm_axis``       — (n_freq,) echo of the input ppm axis.
    """
    _geom = image_geometry(geometry)
    spectrum_4d = np.asarray(spectrum_4d)
    # Keep complex spectra complex: integrate_peak integrates |S|, so
    # casting to float64 here would silently drop the imaginary part.
    if not np.iscomplexobj(spectrum_4d):
        spectrum_4d = spectrum_4d.astype(np.float64)
    ppm_axis = np.asarray(ppm_axis, dtype=np.float64)

    if spectrum_4d.ndim != 4:
        raise ValueError(f"spectrum_4d must be 4-D (x, y, z, n_freq); got {spectrum_4d.shape}")

    nx, ny, nz, n_freq = spectrum_4d.shape

    if metabolites is None:
        metabolites = {k: v for k, v in DEFAULT_PPM_WINDOWS.items() if k != "water"}

    if reference not in metabolites:
        raise ValueError(
            f"reference metabolite '{reference}' not found in metabolites dict. "
            f"Available: {list(metabolites.keys())}"
        )

    if mask is None:
        mask = np.ones((nx, ny, nz), dtype=bool)
    mask = np.asarray(mask, dtype=bool)

    result: dict = {}

    # ----------------------------------------------------------------
    # Integrate each metabolite window
    # ----------------------------------------------------------------
    for name, (ppm_lo, ppm_hi) in metabolites.items():
        integral = integrate_peak(spectrum_4d, ppm_axis, ppm_lo, ppm_hi)
        integral = np.where(mask, integral, 0.0).astype(np.float32)
        result[f"{name}_map"] = integral
        logger.debug(
            "Integrated %s [%.2f–%.2f ppm]; mean(mask)=%.4f",
            name,
            ppm_lo,
            ppm_hi,
            float(integral[mask].mean()) if mask.any() else 0.0,
        )
        _save_nifti(integral, outdir, f"{name}_map.nii.gz", geometry=_geom)

    # ----------------------------------------------------------------
    # Ratio maps
    # ----------------------------------------------------------------
    ref_map = result[f"{reference}_map"]
    with np.errstate(divide="ignore", invalid="ignore"):
        for name in metabolites:
            if name == reference:
                continue
            ratio = np.where(
                mask & (ref_map > 0),
                result[f"{name}_map"] / ref_map,
                0.0,
            ).astype(np.float32)
            ratio_key = f"{name}_{reference}_ratio"
            result[ratio_key] = ratio
            logger.debug(
                "Ratio %s/%s: mean(mask)=%.4f",
                name,
                reference,
                float(ratio[mask].mean()) if mask.any() else 0.0,
            )
            _save_nifti(ratio, outdir, f"{ratio_key}.nii.gz", geometry=_geom)

    result["ppm_axis"] = ppm_axis

    logger.info(
        "compute_metabolite_maps complete: %d metabolites, reference=%s.",
        len(metabolites),
        reference,
    )
    return result
