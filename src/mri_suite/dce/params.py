"""
pydce.params
============
Default analysis parameters and a relaxivity reference table.

All parameters live in DCE_DEFAULT_PARAMS.  Never import or mutate this
dict directly — always call init_params() which returns a deep copy.

Relaxivity reference
--------------------
Gd-DTPA (Magnevist) r1 relaxivity values from Pintaske et al. (2006)
and Rohrer et al. (2005), measured in human blood plasma at 37 °C:

  Field strength   r1 (mM⁻¹ s⁻¹)
  1.0 T            5.8
  1.5 T            4.9
  3.0 T            4.5   ← default (also Gd-DOTA at 3T)
  7.0 T            3.7

These values vary by ~10 % with temperature (lower at 37 °C vs 20 °C
used in many phantom studies).  Check the product insert for the specific
agent and field strength used in your study.

References
----------
Pintaske J et al. (2006). Relaxivity of gadopentetate dimeglumine (Magnevist),
gadobutrol (Gadovist), and gadobenate dimeglumine (MultiHance) in human blood
plasma at 0.2, 1.5, and 3 Tesla. Invest Radiol 41(3):213-21.

Rohrer M et al. (2005). Comparison of magnetic properties of MRI contrast
media solutions at different magnetic field strengths. Invest Radiol 40(11):715-24.
"""
__all__ = [
    "DCE_DEFAULT_PARAMS",
    "RELAXIVITY_TABLE",
    "init_params",
    "get_relaxivity",
]


import copy

# ---------------------------------------------------------------------------
# Relaxivity lookup table (r1, mM⁻¹ s⁻¹) at 37 °C, human blood plasma
# Keys are field strength in Tesla.  Used by get_relaxivity().
# ---------------------------------------------------------------------------
RELAXIVITY_TABLE = {
    # agent -> {field_T -> r1}
    'Gd-DTPA': {1.0: 5.8, 1.5: 4.9, 3.0: 4.5, 7.0: 3.7},
    'Gd-DOTA': {1.5: 4.3, 3.0: 4.5, 7.0: 3.5},
    'Gd-DOTA-BMA': {1.5: 4.3, 3.0: 4.2},
    'Gd-BOPTA': {1.5: 9.7, 3.0: 7.9},   # protein-binding agent; higher r1
}


def get_relaxivity(agent: str = 'Gd-DTPA', field_T: float = 3.0) -> float:
    """
    Look up the r1 relaxivity for a gadolinium agent at a given field strength.

    Linearly interpolates between tabulated values when the exact field
    strength is not in the table.

    Parameters
    ----------
    agent : str
        Contrast agent name.  One of: 'Gd-DTPA', 'Gd-DOTA', 'Gd-DOTA-BMA',
        'Gd-BOPTA'.  Default 'Gd-DTPA' (Magnevist).
    field_T : float
        Scanner field strength in Tesla.

    Returns
    -------
    r1 : float
        Relaxivity in mM⁻¹ s⁻¹.

    Raises
    ------
    KeyError
        If ``agent`` is not in the lookup table.
    """
    if agent not in RELAXIVITY_TABLE:
        raise KeyError(
            f'Agent \'{agent}\' not in RELAXIVITY_TABLE. '
            f'Available: {list(RELAXIVITY_TABLE.keys())}'
        )
    table = RELAXIVITY_TABLE[agent]
    fields = sorted(table.keys())

    # Exact match
    if field_T in table:
        return table[field_T]

    # Clamp to range edges
    if field_T <= fields[0]:
        return table[fields[0]]
    if field_T >= fields[-1]:
        return table[fields[-1]]

    # Linear interpolation between two bracketing entries
    for lo, hi in zip(fields[:-1], fields[1:]):
        if lo <= field_T <= hi:
            t = (field_T - lo) / (hi - lo)
            return table[lo] + t * (table[hi] - table[lo])

    return table[fields[-1]]  # fallback


# ---------------------------------------------------------------------------
# Default parameters
# ---------------------------------------------------------------------------

DCE_DEFAULT_PARAMS = {
    # ── Input masks ──────────────────────────────────────────────────────────
    'IDIF': {
        'enabled': False,
        'file':    '',       # path to NIfTI mask for image-derived AIF voxels
        'label':   None,     # integer label to select from multi-label mask
    },
    'ROI': {
        'enabled': False,
        'file':    '',       # path to NIfTI mask defining the tissue ROI
        'label':   None,     # integer label to select from multi-label mask
    },

    # ── T1 mapping ───────────────────────────────────────────────────────────
    'FixedT1': {
        'enabled': False,
        'Tissue':  None,     # ms or s (> 20 read as ms) — pre-contrast T1 in tissue
        'IDIF':    None,     # ms or s (> 20 read as ms) — T1 in blood / IDIF voxels
    },
    # VFA inter-frame registration: register each flip angle volume to the
    # first before fitting T1, to remove motion between acquisitions.
    'VFARegistration': {
        'enabled': False,
        'type_of_transform': 'Rigid',   # ANTs transform type
    },

    # ── Contrast agent ───────────────────────────────────────────────────────
    # r1 relaxivity of the contrast agent in mM⁻¹ s⁻¹.
    # See RELAXIVITY_TABLE above or use get_relaxivity() to look up the
    # value for your specific agent and field strength.
    # Default 4.5 = Gd-DTPA at 3T, 37 °C (blood plasma).
    'Relaxivity': 4.5,
    'Hematocrit': 0.45,   # fraction [0, 1]; used to convert blood→plasma conc

    # ── Kinetic model ─────────────────────────────────────────────────────────
    'Model': 'Standard',   # 'Standard' (Kt, ve), 'Extended' (Kt, ve, vp), 'Patlak' (Ki, Vp), '2CXM' (F, PS, ve, vp)

    # AIC-based model selection: when enabled, both Standard and Extended
    # Tofts are fitted per voxel and the model with lower AIC is chosen.
    # Adds AIC_Standard, AIC_Extended, and ModelSelected maps to the output.
    'ModelSelection': {
        'enabled': False,
    },

    # ── AIF ──────────────────────────────────────────────────────────────────
    'FrameDuration': None,   # seconds; override header value if unreliable
    'AIF':           None,   # str model name or np.ndarray of Cp values
    'AIFParams':     {},     # bi-exp fitted AIF params from fit_aif()

    # ── Motion correction (DCE series) ────────────────────────────────────────
    'MotionCorrection': {
        'enabled': True,
        'kwargs': {
            'verbose': True,
        },
    },

    'PreContrastIndex': None,  # index of last pre-contrast frame; auto-detected

    # ── B1 field correction ──────────────────────────────────────────────────
    # Corrects flip angle inhomogeneity before VFA T1 fitting.
    # 'file': B1 ratio map NIfTI (actual/nominal FA, values ~0-2).
    # 'scale': uniform scalar correction (used when no map is available).
    'B1Correction': {
        'enabled': False,
        'file':    '',
        'scale':   1.0,
    },

    # ── RF spoiling correction ───────────────────────────────────────────────
    # Preibisch & Deichmann (2009) correction for incomplete spoiling in VFA.
    # Only relevant for spoiled GRE sequences (not bSSFP).
    'RFSpoilingCorrection': {
        'enabled':   False,
        'phi0_deg':  117.0,  # RF spoiling increment; scanner-specific
    },

    # ── T1 map quality control ───────────────────────────────────────────────
    # Checks the fitted T1 map for physiologically implausible values before
    # concentration conversion.  Voxels outside [t1_min_ms, t1_max_ms] are
    # flagged in a QC mask and written to the output directory.
    'T1QC': {
        'enabled':    True,
        't1_min_ms':  100.0,   # below this → almost certainly a fitting artifact
        't1_max_ms':  5000.0,  # above this → noise / CSF / poor SNR
    },

    # ── Bolus arrival delay ──────────────────────────────────────────────────
    # Fits a voxel-wise delay tau (s) between the AIF and tissue CA arrival.
    'BolusDelay': {
        'enabled':    False,
        'tau_max_s':  30.0,
    },

    # ── Spatial p0 initialisation ────────────────────────────────────────────
    # Seeds Ktrans starting value from a fast voxel-wise AUC-ratio estimate.
    'SpatialInit': {
        'enabled':         False,
        'smooth_fwhm_vox': 2.0,
    },

    # ── Fit retry on failure ─────────────────────────────────────────────────
    'FitRetry': {
        'enabled':     True,
        'bound_scale': 5.0,
    },

    # ── ROI erosion (partial volume mitigation) ───────────────────────────────
    # Erodes the tissue ROI by ``erosion_voxels`` before fitting to exclude
    # boundary voxels that contain mixed tissue/background signal.
    'ROIErosion': {
        'enabled':       False,
        'erosion_voxels': 1,   # morphological erosion radius in voxels
    },

    # ── Exchange regime annotation ────────────────────────────────────────────
    # Adds exchange regime metadata to each output NIfTI sidecar JSON.
    # Ktrans equals the true PS product only in the permeability-limited
    # (slow-flow) regime.  When flow_rate_ml_min is provided, the extraction
    # fraction E and flow-corrected PS are estimated per the Renkin-Crone model.
    'ExchangeAnnotation': {
        'enabled':           False,
        'flow_rate_ml_min':  None,   # plasma flow F (mL/min/100g); None = skip PS
    },
}


def init_params() -> dict:
    """
    Return a deep copy of DCE_DEFAULT_PARAMS.

    Always use this function rather than importing DCE_DEFAULT_PARAMS
    directly.  Mutating the module-level dict would corrupt defaults for
    all subsequent DCE() calls in the same Python session.
    """
    return copy.deepcopy(DCE_DEFAULT_PARAMS)
