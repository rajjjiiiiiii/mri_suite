"""
pydce.aif
=========
Arterial input function (AIF) models.

All functions return plasma concentration in mM as a function of time.
Time units are **minutes** throughout this module — callers must convert
from seconds before calling these functions.

Models
------
  population_aif  Parker et al. (2006)   — human, blood curve
  checkley        Checkley et al. (2003) — preclinical, plasma curve
  yankeelov       Yankeelov et al. (2003) — preclinical, plasma curve
  beaumont        ramp + bi-exponential   — preclinical, plasma curve (source unverified)

References
----------
Parker GJ et al. (2006). Experimentally-derived functional form for a
population-averaged high temporal-resolution arterial input function for
dynamic contrast-enhanced MRI. Magn Reson Med 56(5):993-1000.

Checkley D et al. (2003). Use of dynamic contrast-enhanced MRI to evaluate
acute treatment with ZD6474, a VEGF signalling inhibitor, in PC-3 prostate
tumours. Br J Cancer 89(10):1889-1895.

Yankeelov TE et al. (2003). Integration of quantitative DCE-MRI and ADC
mapping to monitor treatment response in human breast cancer. Magn Reson
Imaging 21(6):601-609.

beaumont: source not verified.  An earlier version of this docstring cited
Beaumont et al., Magn Reson Med 1998;40:108-116, which is a magnetization
transfer paper and not the origin of this AIF.  Check the parameters against
your own preclinical reference before relying on them.
"""
__all__ = [
    "population_aif",
    "checkley",
    "yankeelov",
    "beaumont",
]


import numpy as np

# ============================================================================
# Helper
# ============================================================================

def _gaussian(t: np.ndarray, A: float, T: float, sigma: float) -> np.ndarray:
    """Evaluate a Gaussian with amplitude A, centre T, and width sigma."""
    return (A / (sigma * np.sqrt(2 * np.pi))) * np.exp(-((t - T) ** 2) / (2 * sigma ** 2))


# ============================================================================
# Parker population AIF (human, blood)
# ============================================================================

def population_aif(
    t: np.ndarray,
    A1: float = 0.809,
    A2: float = 0.330,
    T1: float = 0.17046,
    T2: float = 0.365,
    sigma1: float = 0.0563,
    sigma2: float = 0.132,
    alpha: float = 1.050,
    beta: float = 0.1685,
    s: float = 38.078,
    tau: float = 0.483,
) -> np.ndarray:
    """
    Population-averaged AIF (Parker et al., 2006).

    Returns the blood concentration Cb(t). To obtain plasma concentration
    Cp, divide by (1 - Hct) where Hct is the hematocrit (default 0.45).

    Parameters
    ----------
    t : np.ndarray
        Time vector in **minutes**.
    A1, A2 : float
        Gaussian amplitudes (mM·min).
    T1, T2 : float
        Gaussian centres (min).
    sigma1, sigma2 : float
        Gaussian widths (min).
    alpha : float
        Exponential amplitude (mM).
    beta : float
        Exponential decay rate (min⁻¹).
    s : float
        Sigmoid slope.
    tau : float
        Sigmoid centre (min).

    Returns
    -------
    Cb : np.ndarray
        Blood concentration (mM), same shape as t.
    """
    t = np.asarray(t, dtype=float)
    g1  = _gaussian(t, A1, T1, sigma1)
    g2  = _gaussian(t, A2, T2, sigma2)
    exp = alpha * np.exp(-beta * t)
    sig = 1.0 + np.exp(-s * (t - tau))
    return g1 + g2 + (exp / sig)


# ============================================================================
# Preclinical AIF models (plasma curves, no Hct correction needed)
# ============================================================================

def checkley(
    t: np.ndarray,
    cidx: int,
    D: float = 0.3,
    a1: float = 11.95,
    a2: float = 4.67,
    m1: float = 0.0195 * 60,
    m2: float = 0.0009 * 60,
) -> np.ndarray:
    """
    Pre-clinical bi-exponential plasma AIF (Checkley et al., 2003).

    Default parameters assume a bolus dose of 0.3 mmol/kg.

    Parameters
    ----------
    t : np.ndarray
        Time vector in **minutes**.
    cidx : int
        Frame index of contrast agent arrival.
    D : float
        Dose scaling factor (mM·L/kg). Default 0.3.
    a1, a2 : float
        Amplitude coefficients (kg/L).
    m1, m2 : float
        Decay rate constants (min⁻¹).

    Returns
    -------
    Cp : np.ndarray
        Plasma concentration (mM), same shape as t.
    """
    t = np.asarray(t, dtype=float)
    nframes = t.size
    model_values = D * (a1 * np.exp(-m1 * t) + a2 * np.exp(-m2 * t))
    out = np.zeros(nframes)
    out[cidx:] = model_values[: nframes - cidx]
    return out


def yankeelov(
    t: np.ndarray,
    cidx: int,
    A: float = 0.6,
    B: float = 0.18,
    C: float = 0.45,
    D: float = 0.5,
    E: float = 0.013,
) -> np.ndarray:
    """
    Pre-clinical plasma AIF (Yankeelov et al., 2003).

    Default parameters assume a bolus dose of 0.3 mmol/kg.

    Parameters
    ----------
    t : np.ndarray
        Time vector in **minutes**.
    cidx : int
        Frame index of contrast agent arrival.
    A : float
        First-pass amplitude (mM). Default 0.6.
    B : float
        First-pass decay rate (min⁻¹). Default 0.18.
    C : float
        Recirculation amplitude (mM). Default 0.45.
    D : float
        Recirculation uptake rate (min⁻¹). Default 0.5.
    E : float
        Recirculation decay rate (min⁻¹). Default 0.013.

    Returns
    -------
    Cp : np.ndarray
        Plasma concentration (mM), same shape as t.
    """
    t = np.asarray(t, dtype=float)
    nframes = t.size
    model_values = (
        A * (t * np.exp(-t * B))
        + C * (1.0 - np.exp(-t * D)) * np.exp(-t * E)
    )
    out = np.zeros(nframes)
    out[cidx:] = model_values[: nframes - cidx]
    return out


def beaumont(
    t: np.ndarray,
    cidx: int,
    ta: float,
    tp: float,
    A1: float = 0.194,
    A2: float = 0.76,
    B1: float = 1.01,
    B2: float = 0.03,
) -> np.ndarray:
    """
    Pre-clinical plasma AIF with explicit bolus shape (source unverified;
    see the module references).

    Models the rising phase as a linear ramp from arrival (ta) to peak (tp),
    then a bi-exponential washout. More accurate than Checkley/Yankeelov when
    ta and tp can be measured from the data.

    Default parameters assume a bolus dose of 0.2 mmol/kg.

    Parameters
    ----------
    t : np.ndarray
        Time vector in **minutes**.
    cidx : int
        Frame index of contrast agent arrival.
    ta : float
        Arrival time of the bolus (minutes).
    tp : float
        Peak time of the bolus (minutes). Must be > ta.
    A1, A2 : float
        Bi-exponential amplitudes (mM).
    B1, B2 : float
        Bi-exponential decay rates (min⁻¹).

    Returns
    -------
    Cp : np.ndarray
        Plasma concentration (mM), same shape as t.
    """
    t = np.asarray(t, dtype=float)
    nframes = t.size
    dt = np.diff(t)[0]
    ttop = int(round((tp - ta) / dt))
    out = np.zeros(nframes)
    ramp_end = min(cidx + ttop, nframes)
    out[cidx:ramp_end] = (
        (A1 + A2) / (tp - ta)
    ) * (t[cidx:ramp_end] - ta)
    if ramp_end < nframes:
        out[ramp_end:] = (
            A1 * np.exp(-t[ramp_end:] * B1)
            + A2 * np.exp(-t[ramp_end:] * B2)
        )
    return out
