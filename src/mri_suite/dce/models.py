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

def _convolve_tofts(t, Cp, Kt, ve):
    """
    Vectorised numerical convolution of Cp with the Tofts impulse response.

    The Tofts tissue model requires computing the following integral at
    every timepoint t_i:

        C_t(t_i) = Kt * integral_0^{t_i}  exp(-(Kt/ve)*(t_i - tau)) * Cp(tau) dtau

    Naively this requires an O(N) Python loop over timepoints, each calling
    cumtrapz — an O(N²) algorithm overall.  Instead we build the full
    (N, N) lower-triangular decay matrix in one shot:

        decay[i, j] = exp(-(Kt/ve) * (t[i] - t[j]))   for j <= i
                    = 0                                  for j >  i

    then apply trapezoid weights and sum along axis=1 to get all N integrals
    simultaneously.  This is a single vectorised NumPy call rather than N
    calls to cumtrapz.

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
    N  = len(t)
    # dt[i] = t[i] - t[i-1]; dt[0] = 0 (first interval has no width)
    dt = np.diff(t, prepend=t[0])           # (N,)

    # Build the (N, N) matrix of time differences tau[i,j] = t[i] - t[j].
    # Entries where j > i are negative (future times relative to row i);
    # np.maximum(..., 0) clamps these to zero before the exp so they
    # contribute zero decay, matching the causal lower-triangular structure.
    tau   = t[:, None] - t[None, :]         # (N, N)  tau[i,j] = t[i]-t[j]
    decay = np.exp(-(Kt / ve) * np.maximum(tau, 0.0))
    decay = np.tril(decay)                  # zero the upper triangle explicitly

    # Broadcast Cp across all rows: integrand[i,j] = decay[i,j] * Cp[j]
    integrand = decay * Cp[None, :]         # (N, N)

    # Trapezoid weights for each row's definite integral [0, t[i]]:
    #   - Interior columns (0 < j < i): weight 1
    #   - Left boundary (j = 0):        weight 0.5
    #   - Right boundary (j = i):       weight 0.5
    weights       = np.tril(np.ones((N, N)))
    weights[:, 0] *= 0.5                    # halve the leftmost column
    idx           = np.arange(N)
    weights[idx, idx] *= 0.5               # halve the diagonal (right boundary)

    # Sum dt-weighted integrand along columns → one integral per row
    return np.sum(integrand * weights * dt[None, :], axis=1)


# ============================================================================
# Shared convolution kernel for exponential decay (used by 2CXM)
# ============================================================================

def _convolve_decay(t: np.ndarray, Cp: np.ndarray, K: float) -> np.ndarray:
    """
    Vectorised convolution of Cp with an exponential decay kernel exp(-K*t).

        result(t_i) = integral_0^{t_i}  Cp(tau) * exp(-K*(t_i - tau)) dtau

    Used by twocompartment() for each eigenvalue K_plus and K_minus.
    Shares the trapezoid-weight approach of _convolve_tofts so both the
    Tofts and 2CXM models have a single convolution implementation to maintain.

    Parameters
    ----------
    t  : (N,) time in minutes
    Cp : (N,) plasma concentration (mM)
    K  : float  decay rate (min^-1)
    """
    N        = len(t)
    dt       = np.diff(t, prepend=t[0])
    tau      = t[:, None] - t[None, :]
    with np.errstate(over='ignore'):   # exp(-K*tau) → 0 for large K*tau; handled by where
        decay = np.where(tau >= 0, np.exp(-K * tau), 0.0)
    w        = np.tril(np.ones((N, N)))
    diag_idx = np.arange(N)
    w[:, 0]               *= 0.5
    w[diag_idx, diag_idx] *= 0.5
    return np.sum(decay * Cp[None, :] * w * dt[None, :], axis=1)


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
    return d * (a1 * np.exp(-m1 * (t - t0)) + a2 * np.exp(-m2 * (t - t0)))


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

    return Ki * cp_integral + Vp * Cp


MODEL_PATLAK = Model(patlak, independent_vars=["t", "Cp"])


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

    The model has the analytical solution (Sourbron & Buckley 2012):

        Ct(t) = (vp * F_plus + ve * F_minus) * (Cp ⊛ exp(-K_plus*t))
              + (vp * F_minus + ve * F_plus) * (Cp ⊛ exp(-K_minus*t)) [simplified]

    Here we use the numerical convolution approach for generality.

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
    Sourbron SP & Buckley DL (2012). On the scope and interpretation of the
    Tofts models for DCE-MRI. Magn Reson Med 66(3):735-745.
    """
    # Transfer rate constants (Sourbron & Buckley 2012, Table I)
    Fp     = F                          # plasma flow rate (min⁻¹)
    Ep     = PS / (PS + F + 1e-12)      # extraction fraction
    Ktrans = F * Ep                     # effective Ktrans (min⁻¹)

    # Eigenvalues of the 2-compartment system
    a    = (Fp + PS) / vp
    b    = PS / ve
    disc = np.sqrt(max((a - b) ** 2 + 4.0 * PS * Fp / (vp * ve), 0.0))
    K_plus  = (a + b + disc) / 2.0
    K_minus = (a + b - disc) / 2.0

    if K_plus < 1e-9 or K_minus < 1e-9:
        # Degenerate — fall back to Extended Tofts
        return tofts_extended(t, Cp, Kt=Ktrans, ve=ve, vp=vp)

    # Amplitude coefficients from Sourbron & Buckley (2012) eq. 17:
    #   Ct(t) = A_plus * (Cp ⊛ exp(-K_plus*t)) + A_minus * (Cp ⊛ exp(-K_minus*t))
    #   A_plus  = F * (K_plus  - PS/ve) / (K_plus  - K_minus)
    #   A_minus = F * (PS/ve   - K_minus) / (K_plus - K_minus)
    b_ve    = PS / ve   # b in the eigenvalue equation
    A_plus  = Fp * (K_plus  - b_ve) / (K_plus - K_minus)
    A_minus = Fp * (b_ve - K_minus) / (K_plus - K_minus)

    # Numerical convolution for each eigenvalue.
    # Delegates to module-level _convolve_decay so both Tofts and 2CXM
    # share one convolution implementation — any fix propagates to both.
    Ct = (A_plus  * _convolve_decay(t, Cp, K_plus)
        + A_minus * _convolve_decay(t, Cp, K_minus))
    return Ct


MODEL_2CXM = Model(twocompartment, independent_vars=["t", "Cp"])
