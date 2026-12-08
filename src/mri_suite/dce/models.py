"""
pydce.models
============
Forward signal models for DCE-MRI pharmacokinetic fitting.

All models use **time in minutes** and concentration in mM.
lmfit Model objects (MODEL_TOFTS, MODEL_TOFTS_EXTENDED, MODEL_AIF) are
module-level singletons constructed once and reused across all fits.
"""
__all__ = [
    "tofts",
    "tofts_extended",
    "patlak",
    "patlak_transform",
    "twocompartment",
    "aif",
    "_convolve_tofts",
    "_convolve_decay",
    "MODEL_TOFTS",
    "MODEL_TOFTS_EXTENDED",
    "MODEL_AIF",
    "MODEL_PATLAK",
    "MODEL_2CXM",
]


import numpy as np
from lmfit import Model

# SciPy renamed cumtrapz → cumulative_trapezoid in 1.11 and removed the old
# name in 1.14.  Import whichever is available so the code runs on both.
try:
    from scipy.integrate import cumulative_trapezoid as cumtrapz  # noqa: F401
except ImportError:
    pass  # SciPy < 1.11; cumtrapz available as scipy.integrate.cumtrapz


# ============================================================================
# Private convolution kernel
# ============================================================================

def _convolve_decay(t: np.ndarray, Cp: np.ndarray, K: float) -> np.ndarray:
    """
    Convolution of Cp with an exponential decay kernel exp(-K*t).

        result(t_i) = integral_0^{t_i}  Cp(tau) * exp(-K*(t_i - tau)) dtau

    Cp is treated as piecewise linear between samples and each interval is
    integrated *exactly* against the exponential, so the result is accurate
    for any time grid (uniform or not) and for fast kinetics (K·dt ≫ 1),
    where a trapezoid rule on the product would be badly biased.

    Parameters
    ----------
    t  : (N,) time (any unit; K in the inverse unit)
    Cp : (N,) plasma concentration (mM)
    K  : float  decay rate
    """
    t  = np.asarray(t, dtype=float)
    Cp = np.asarray(Cp, dtype=float)
    N  = len(t)
    out = np.zeros(N)
    if N < 2:
        return out
    dt = np.diff(t)                      # (N-1,)
    c0, c1 = Cp[:-1], Cp[1:]
    x = K * dt
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        E = np.exp(-x)
        # ∫_0^Δ [c0 + (c1-c0)s/Δ] e^{-K(Δ-s)} ds
        small = np.abs(x) < 1e-6
        g = np.where(
            small,
            dt * (c0 + c1) / 2.0,        # K → 0 limit (plain trapezoid)
            (c1 - (c1 - c0) * (1.0 - E) / np.where(small, 1.0, x)
             - c0 * E) / np.where(small, 1.0, K),
        )
    # out[i+1] = Σ_{j≤i} exp(-K (t_{i+1} - t_{j+1})) · g_j   (g_j ends at t_{j+1}),
    # computed by the recursion out[i+1] = E_i · out[i] + g_i: O(N) instead of
    # an (N-1)² decay matrix, equal to it within rounding (~1e-15 relative).
    acc = 0.0
    E_list, g_list = E.tolist(), g.tolist()
    vals = [0.0] * N
    for i in range(N - 1):
        acc = acc * E_list[i] + g_list[i]
        vals[i + 1] = acc
    out[:] = vals
    return out


def _convolve_tofts(t, Cp, Kt, ve):
    """
    Convolution of Cp with the Tofts impulse response exp(-(Kt/ve)·t).

    Kept for backward compatibility; delegates to :func:`_convolve_decay`.

    Parameters
    ----------
    t  : (N,) time vector in minutes
    Cp : (N,) plasma concentration in mM
    Kt : float  volume transfer constant (min⁻¹)
    ve : float  EES volume fraction

    Returns
    -------
    integral : (N,)  convolution result (before multiplication by Kt)
    """
    return _convolve_decay(t, Cp, Kt / ve)


# ============================================================================
# Tissue signal models
# ============================================================================

def tofts(t, Cp, Kt=0.1, ve=0.2):
    """
    Standard Tofts Model (two-compartment, no plasma term).

    Models tracer exchange between plasma and the extravascular extracellular
    space (EES) assuming fast exchange and negligible vascular contribution:

        C_t(t) = Kt * integral_0^t  exp(-(Kt/ve)*(t-tau)) * Cp(tau) dtau

    Appropriate when the plasma volume fraction vp is negligible relative
    to ve, which holds for most brain and tumour tissue at typical Gd doses.

    Parameters
    ----------
    t : np.ndarray, shape (N,)
        Time in **minutes**.
    Cp : np.ndarray, shape (N,)
        Plasma concentration in mM.
    Kt : float
        Volume transfer constant Ktrans (min⁻¹).  Reflects the rate of
        tracer transfer from plasma to EES per unit volume of tissue.
        Typical tumour range: 0.01 – 0.5 min⁻¹.
    ve : float
        EES volume fraction [0, 1].  Typical range: 0.1 – 0.5.

    Returns
    -------
    Ct : np.ndarray, shape (N,)
        Tissue concentration in mM.

    References
    ----------
    Tofts PS et al. (1999). Estimating kinetic parameters from dynamic
    contrast-enhanced T1-weighted MRI of a diffusable tracer: standardized
    quantities and symbols. JMRI 10(3):223-232.
    """
    return Kt * _convolve_tofts(t, Cp, Kt, ve)


def tofts_extended(t, Cp, Kt=0.1, ve=0.2, vp=0.1):
    """
    Extended Tofts Model (two-compartment with explicit plasma term).

    Adds a plasma compartment contribution vp·Cp(t) to the standard model:

        C_t(t) = vp*Cp(t)  +  Kt * integral_0^t exp(-(Kt/ve)*(t-tau)) * Cp(tau) dtau

    Use when the tissue has a significant vascular volume fraction (e.g.
    highly vascular tumours, liver, myocardium) or when early post-injection
    signal is being used for fitting.

    Parameters
    ----------
    t : np.ndarray, shape (N,)
        Time in **minutes**.
    Cp : np.ndarray, shape (N,)
        Plasma concentration in mM.
    Kt : float
        Volume transfer constant Ktrans (min⁻¹).
    ve : float
        EES volume fraction [0, 1].
    vp : float
        Plasma volume fraction [0, 1].  Typical range: 0.01 – 0.1.

    Returns
    -------
    Ct : np.ndarray, shape (N,)
        Tissue concentration in mM.

    References
    ----------
    Tofts PS (1997). Modeling tracer kinetics in dynamic Gd-DTPA MR imaging.
    JMRI 7(1):91-101.
    """
    # vp*Cp: instantaneous plasma contribution at each timepoint
    # Kt * conv: delayed EES contribution via exchange
    return vp * Cp + Kt * _convolve_tofts(t, Cp, Kt, ve)


# ============================================================================
# Bi-exponential AIF model (used for fitting a measured IDIF curve)
# ============================================================================

def aif(t, t0, d, a1, m1, a2, m2):
    """
    Bi-exponential AIF model for fitting a measured plasma curve.

    Models the post-bolus plasma concentration as the sum of two exponential
    decay components with a common bolus arrival offset t0:

        Cp(t) = d * (a1*exp(-m1*(t-t0))  +  a2*exp(-m2*(t-t0)))   for t >= t0

    Typically a1 >> a2 (fast first-pass peak) and m1 >> m2 (fast initial
    clearance vs slow recirculation washout).

    This function is used by pydce.aif_fitting.fit_aif() to smooth a noisy
    measured IDIF before using it as the input function for Tofts fitting.

    Parameters
    ----------
    t  : np.ndarray   Time vector (seconds, same units as t0).
    t0 : float        Bolus arrival time offset (seconds).
    d  : float        Dose scaling factor.
    a1 : float        Fast decay amplitude.
    m1 : float        Fast decay rate (s⁻¹).
    a2 : float        Slow decay amplitude.
    m2 : float        Slow decay rate (s⁻¹).

    Returns
    -------
    Cp : np.ndarray   Plasma concentration (mM).
    """
    t = np.asarray(t, dtype=float)
    dt = np.maximum(t - t0, 0.0)
    return np.where(t >= t0,
                    d * (a1 * np.exp(-m1 * dt) + a2 * np.exp(-m2 * dt)),
                    0.0)


# ============================================================================
# lmfit Model objects
# ============================================================================
# These are constructed once at import time.  lmfit.Model wraps the function
# and generates parameter objects automatically from its signature.
# independent_vars lists the variables that are passed directly to the fit
# (i.e. are NOT optimised) — everything else becomes a free parameter.

# Standard Tofts: free params = {Kt, ve}
MODEL_TOFTS = Model(
    tofts,
    independent_vars=['t', 'Cp'],
)

# Extended Tofts: free params = {Kt, ve, vp}
MODEL_TOFTS_EXTENDED = Model(
    tofts_extended,
    independent_vars=['t', 'Cp'],
)

# Bi-exponential AIF: free params = {t0, d, a1, m1, a2, m2}
# Used by aif_fitting.fit_aif() — not used in the main Tofts fitting loop.
MODEL_AIF = Model(
    aif,
    independent_vars=['t'],
)


# ============================================================================
# Patlak model (linearised, flow-limited / high-permeability regime)
# ============================================================================

def patlak_transform(t: np.ndarray, cp: np.ndarray, contrast_index: int = 0):
    """
    Compute Patlak transform variables from time-activity curves.

    The Patlak model assumes unidirectional tracer transfer from plasma to
    tissue (no back-transfer), yielding a linear relationship:

        Ct(t) / Cp(t) = Ki * integral_0^t Cp(τ)dτ / Cp(t) + Vp

    where Ki = Ktrans (influx constant, min⁻¹) and Vp = plasma volume fraction.

    This linearisation is valid in the permeability-limited regime and is
    more robust than full Tofts fitting when SNR is low.

    Parameters
    ----------
    t : (N,) time vector in minutes.
    cp : (N,) plasma concentration (mM).
    contrast_index : int
        Index of contrast arrival.

    Returns
    -------
    x : (N,) Patlak x-variable = ∫Cp dt / Cp (normalised cumulative AIF)
    """
    try:
        _trapz = np.trapezoid
    except AttributeError:
        _trapz = np.trapz

    # Cumulative integral of Cp from contrast arrival
    cp_integral = np.zeros(len(t))
    for i in range(int(contrast_index), len(t)):
        cp_integral[i] = _trapz(cp[int(contrast_index):i+1], t[int(contrast_index):i+1])

    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(cp > 0, cp_integral / cp, 0.0)
    return x


def patlak(t: np.ndarray, Cp: np.ndarray, Ki: float = 0.1, Vp: float = 0.05,
           contrast_index: int = 0) -> np.ndarray:
    """
    Patlak model tissue concentration (linearised Tofts for unidirectional transfer).

        Ct(t) = Ki * ∫Cp dt + Vp * Cp(t)

    Parameters
    ----------
    t : (N,) time in minutes.
    Cp : (N,) plasma concentration (mM).
    Ki : float   Influx constant (min⁻¹) ≈ Ktrans in permeability-limited regime.
    Vp : float   Plasma volume fraction.
    contrast_index : int

    Returns
    -------
    Ct : (N,) tissue concentration (mM).
    """
    try:
        _trapz = np.trapezoid
    except AttributeError:
        _trapz = np.trapz

    cp_integral = np.zeros(len(t))
    ci = int(contrast_index)
    for i in range(ci, len(t)):
        cp_integral[i] = _trapz(Cp[ci:i+1], t[ci:i+1])

    return Ki * cp_integral + Vp * Cp


class _PatlakModel(Model):
    """lmfit Model whose contrast_index is an input (default 0), never a parameter."""

    def fit(self, *args, **kwargs):
        kwargs.setdefault("contrast_index", 0)
        return super().fit(*args, **kwargs)

    def eval(self, *args, **kwargs):
        kwargs.setdefault("contrast_index", 0)
        return super().eval(*args, **kwargs)


MODEL_PATLAK = _PatlakModel(patlak, independent_vars=["t", "Cp", "contrast_index"])


# ============================================================================
# Two-Compartment Exchange Model (2CXM)
# ============================================================================

def twocompartment(t: np.ndarray, Cp: np.ndarray,
                   F: float = 0.5, PS: float = 0.2,
                   ve: float = 0.2, vp: float = 0.05) -> np.ndarray:
    """
    Two-Compartment Exchange Model (2CXM).

    Separates plasma flow (F) and permeability-surface area product (PS)
    — parameters that Tofts lumps into a single Ktrans.

    Ct is the convolution of Cp with a bi-exponential impulse response
    (Sourbron & Buckley 2011):

        Ct(t) = A+ · (Cp ⊛ e^{-K+ t}) + A− · (Cp ⊛ e^{-K− t})

    Parameters
    ----------
    t : (N,) time in minutes.
    Cp : (N,) plasma concentration (mM).
    F : float   Plasma flow (mL/min/mL tissue).
    PS : float  Permeability-surface area product (mL/min/mL tissue).
    ve : float  EES volume fraction.
    vp : float  Plasma volume fraction.

    Returns
    -------
    Ct : (N,) tissue concentration (mM).

    References
    ----------
    Sourbron SP & Buckley DL (2011). On the scope and interpretation of the
    Tofts models for DCE-MRI. Magn Reson Med 66(3):735-745.
    """
    # Two-compartment exchange (Sourbron & Buckley 2011, MRM 66:735):
    #   vp dCp/dt = Fp (Ca − Cp) − PS (Cp − Ce)
    #   ve dCe/dt = PS (Cp − Ce),        Ct = vp Cp + ve Ce
    Fp = F
    if vp <= 0 or ve <= 0:
        Ktrans = Fp * PS / (Fp + PS + 1e-12)
        return tofts_extended(t, Cp, Kt=Ktrans, ve=max(ve, 1e-6), vp=max(vp, 0.0))

    a = (Fp + PS) / vp
    b = PS / ve
    disc = np.sqrt(max((a + b) ** 2 - 4.0 * Fp * PS / (vp * ve), 0.0))
    K_plus  = 0.5 * (a + b + disc)
    K_minus = 0.5 * (a + b - disc)

    if K_plus - K_minus < 1e-12:
        # Degenerate (e.g. PS = 0): pure plasma compartment, h(t) = Fp·e^{-Fp t/vp}
        return Fp * _convolve_decay(t, Cp, Fp / vp)

    # Impulse response h(t) = A+ e^{-K+ t} + A- e^{-K- t}, with h(0) = Fp and
    # h'(0) = −Fp²/vp:  A± = Fp (±(Fp/vp − K∓)) / (K+ − K−)
    A_plus  = Fp * (Fp / vp - K_minus) / (K_plus - K_minus)
    A_minus = Fp * (K_plus - Fp / vp) / (K_plus - K_minus)

    return (A_plus  * _convolve_decay(t, Cp, K_plus)
          + A_minus * _convolve_decay(t, Cp, K_minus))


MODEL_2CXM = Model(twocompartment, independent_vars=["t", "Cp"])
