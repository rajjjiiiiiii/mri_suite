"""
species_params.py — Species- and Field-Strength-Specific MRI Parameters
========================================================================
Centralised reference tables for physical constants, tissue relaxation
values, and recommended acquisition parameters across three species and
multiple field strengths.

Supported species
-----------------
  'human'   — Homo sapiens (adult, 18–80 years)
  'nhp'     — Non-human primate (macaque: Macaca mulatta / M. fascicularis)
  'rodent'  — Rat (Rattus norvegicus) and Mouse (Mus musculus)

Supported field strengths
-------------------------
  Human:   1.5T, 3T (primary), 7T
  NHP:     3T (primary), 7T
  Rodent:  7T (primary), 9.4T, 11.7T, 14T

Usage
-----
    from mri_suite.processing.species_params import get_species_params, TISSUE_RELAXATION, SPECIES_TEMPLATES

    # Get full parameter set for macaque at 3T
    params = get_species_params("nhp", field_T=3.0)
    print(params["asl"]["t1b_s"])          # → 1.40
    print(params["asl"]["cbf_max"])        # → 200
    print(params["dce"]["relaxivity"])     # → 4.5
    print(params["noddi"]["d_par"])        # → 1.5e-3

    # Get tissue T1/T2 values for a specific species and field strength
    t1w_vals = TISSUE_RELAXATION["nhp"][3.0]
    print(t1w_vals["WM"]["T1_ms"])         # → 850

    # Get recommended template info
    info = SPECIES_TEMPLATES["nhp"]
    print(info["template_name"])           # → "NMT v2.0"
    print(info["atlas_name"])             # → "D99 Atlas v2.0"

References
----------
ASL constants:
  Alsop DC et al. (2015). Magn Reson Med 73:102-116. (human pCASL)
  Bhatt MB et al. (2009). NMR Biomed 22:514-522. (macaque blood T1)
  Petersen ET et al. (2006). Magn Reson Med 55:219-232. (rat ASL)
  Silva AC et al. (1999). Magn Reson Med 41:744-749. (rat ASL)

Tissue relaxation:
  Wansapura JP et al. (1999). JMRI 9:531-538. (human at 1.5/3T)
  Rooney WD et al. (2007). Magn Reson Med 57:308-318. (human at 7T)
  Dobre MC et al. (2007). Magn Reson Imaging 25:479-486. (macaque at 3T)
  Reese T et al. (1995). Magn Reson Med 34:786-789. (rat at 7T)
  Denic A et al. (2011). Magn Reson Med 65:1766-1773. (mouse at 9.4T)

NODDI diffusivity:
  Zhang H et al. (2012). NeuroImage 61:1000-1016. (human)
  Grussu F et al. (2017). NeuroImage 153:168-178. (human WM)
  Jbabdi S et al. (2015). NMR Biomed 28:1338-1353. (macaque)
  Jelescu IO et al. (2016). NMR Biomed 29:1373-1389. (mouse/rat at 9.4T)

Templates:
  Seidlitz J et al. (2018). Neuron 100:1400-1414. (NMT macaque template)
  Calabrese E et al. (2015). NeuroImage 112:188-196. (DSURQE mouse)
  Papp EA et al. (2014). NeuroImage 97:374-386. (Waxholm rat)
"""



from __future__ import annotations

# ============================================================================
# ASL physical constants by species and field strength
# ============================================================================

# fmt: off
__all__ = [
    "get_species_params",
    "get_asl_constants",
    "get_tissue_relaxation",
    "ASL_CONSTANTS",
    "TISSUE_RELAXATION",
    "NODDI_CONSTANTS",
    "DCE_RELAXIVITY",
    "DCE_AIF_RECOMMENDATION",
    "N4_PARAMS",
    "SPECIES_TEMPLATES",
    "ACQUISITION_PARAMS",
]
ASL_CONSTANTS: dict[str, dict] = {

    "human": {
        # Alsop et al. (2015) consensus values — 3T
        "T1_BLOOD_S":   {1.5: 1.35, 3.0: 1.65, 7.0: 2.10},
        "LAMBDA":        0.9,     # mL blood / mL tissue (species-conserved)
        "ALPHA_PCASL":  {1.5: 0.85, 3.0: 0.85, 7.0: 0.72},  # efficiency drops at 7T
        "ALPHA_PASL":    0.98,
        "CBF_NORMAL":    60.0,    # mL/100g/min, GM
        "CBF_MAX":       200.0,   # safe upper clip
        "ATT_TYPICAL_S": 1.2,     # s, typical arterial transit time
    },

    "nhp": {
        # Macaque (M. mulatta / M. fascicularis) values
        # Blood T1: Bhatt et al. 2009 (macaque, isosmotic saline)
        "T1_BLOOD_S":   {3.0: 1.40, 7.0: 1.85},
        "LAMBDA":        0.9,     # assumed same as human (similar body composition)
        "ALPHA_PCASL":  {3.0: 0.85, 7.0: 0.72},
        "ALPHA_PASL":    0.98,
        "CBF_NORMAL":    90.0,    # mL/100g/min — macaque GM ~1.5× human
        "CBF_MAX":       250.0,   # higher clip for NHP
        "ATT_TYPICAL_S": 0.9,     # shorter transit time (smaller brain)
    },

    "rodent": {
        # Rat values unless otherwise noted; mouse similar but higher CBF
        # Blood T1: rat at 7T ~1.5 s (Petersen et al. 2006)
        # Labelling efficiency for pCASL drops in rodents because short TR
        # means more RF pulses per unit time → higher SAR → reduce power
        "T1_BLOOD_S":   {4.7: 1.48, 7.0: 1.50, 9.4: 1.45, 11.7: 1.38, 14.0: 1.30},
        "LAMBDA":        0.9,
        "ALPHA_PCASL":  {4.7: 0.75, 7.0: 0.70, 9.4: 0.65, 11.7: 0.60, 14.0: 0.55},
        "ALPHA_PASL":    0.95,    # slightly lower due to imperfect slab profile
        "CBF_NORMAL":   180.0,    # mL/100g/min — rat GM ~3× human
        "CBF_MAX":       500.0,   # rodent CBF can exceed 400 in activation
        "ATT_TYPICAL_S": 0.3,     # very short — small brain volume
    },
}
# fmt: on


def get_asl_constants(
    species:  str,
    field_T:  float,
    model:    str = "pcasl",
) -> dict:
    """
    Return ASL physical constants appropriate for a species and field strength.

    Values are linearly interpolated between tabulated field strengths when
    the exact value is not in the table.

    Parameters
    ----------
    species : str
        'human', 'nhp', or 'rodent'.
    field_T : float
        Scanner field strength in Tesla.
    model : str
        'pcasl' or 'pasl'.  Affects labelling efficiency returned.

    Returns
    -------
    dict with keys:
        't1b_s'    : float   Blood T1 (s)
        'lambda_'  : float   Partition coefficient (mL/g)
        'alpha'    : float   Labelling efficiency
        'cbf_max'  : float   Safe upper CBF clip (mL/100g/min)
        'att_s'    : float   Typical arterial transit time (s)
        'notes'    : str     Provenance comment
    """
    if species not in ASL_CONSTANTS:
        raise ValueError(
            f"Unknown species '{species}'. Choose from: {list(ASL_CONSTANTS.keys())}"
        )
    c = ASL_CONSTANTS[species]

    # Interpolate T1_BLOOD_S
    t1b = _interp_field(c["T1_BLOOD_S"], field_T, f"ASL T1_BLOOD_S ({species})")

    # Labelling efficiency
    alpha_key = "ALPHA_PCASL" if model == "pcasl" else "ALPHA_PASL"
    alpha_raw = c[alpha_key]
    if isinstance(alpha_raw, dict):
        alpha = _interp_field(alpha_raw, field_T, f"ASL alpha ({species})")
    else:
        alpha = float(alpha_raw)

    return {
        "t1b_s":   t1b,
        "lambda_": float(c["LAMBDA"]),
        "alpha":   alpha,
        "cbf_max": float(c["CBF_MAX"]),
        "att_s":   float(c["ATT_TYPICAL_S"]),
        "notes":   (
            f"Species={species}, B0={field_T}T, model={model}. "
            "See species_params.ASL_CONSTANTS for references."
        ),
    }


# ============================================================================
# Tissue relaxation values by species and field strength
# ============================================================================

# Structure: TISSUE_RELAXATION[species][field_T][tissue] = {T1_ms, T2_ms, T2s_ms}
# Values in milliseconds.

TISSUE_RELAXATION: dict[str, dict[float, dict[str, dict]]] = {

    "human": {
        1.5: {
            "WM":   {"T1_ms": 840,  "T2_ms": 72,  "T2s_ms": 53},
            "GM":   {"T1_ms": 1200, "T2_ms": 95,  "T2s_ms": 66},
            "CSF":  {"T1_ms": 4200, "T2_ms": 1700,"T2s_ms": 1500},
            "Fat":  {"T1_ms": 288,  "T2_ms": 165, "T2s_ms": 50},
        },
        3.0: {
            "WM":   {"T1_ms": 1000, "T2_ms": 80,  "T2s_ms": 55},
            "GM":   {"T1_ms": 1400, "T2_ms": 80,  "T2s_ms": 40},
            "CSF":  {"T1_ms": 4500, "T2_ms": 2200,"T2s_ms": 2000},
            "Fat":  {"T1_ms": 400,  "T2_ms": 100, "T2s_ms": 35},
            "Blood":{"T1_ms": 1650, "T2_ms": 250, "T2s_ms": 50},
        },
        7.0: {
            "WM":   {"T1_ms": 1220, "T2_ms": 55,  "T2s_ms": 28},
            "GM":   {"T1_ms": 2130, "T2_ms": 45,  "T2s_ms": 22},
            "CSF":  {"T1_ms": 4425, "T2_ms": 2200,"T2s_ms": 1800},
            "Fat":  {"T1_ms": 430,  "T2_ms": 45,  "T2s_ms": 15},
        },
    },

    "nhp": {
        # Macaque values — primarily at 3T (Dobre et al. 2007)
        # 7T values are extrapolated from field-strength scaling trends
        3.0: {
            "WM":   {"T1_ms": 850,  "T2_ms": 75,  "T2s_ms": 40},
            "GM":   {"T1_ms": 1300, "T2_ms": 85,  "T2s_ms": 35},
            "CSF":  {"T1_ms": 3800, "T2_ms": 1900,"T2s_ms": 1700},
            "Fat":  {"T1_ms": 380,  "T2_ms": 90,  "T2s_ms": 30},
        },
        7.0: {
            "WM":   {"T1_ms": 1050, "T2_ms": 50,  "T2s_ms": 25},
            "GM":   {"T1_ms": 1800, "T2_ms": 40,  "T2s_ms": 20},
            "CSF":  {"T1_ms": 4200, "T2_ms": 2000,"T2s_ms": 1800},
            "Fat":  {"T1_ms": 400,  "T2_ms": 45,  "T2s_ms": 15},
        },
    },

    "rodent": {
        # Rat values at 7T (Reese et al. 1995; Denic et al. 2011 for mouse)
        # Mouse values are similar but slightly shorter T2 at very high field
        4.7: {
            "WM":   {"T1_ms": 700,  "T2_ms": 55,  "T2s_ms": 30},
            "GM":   {"T1_ms": 1500, "T2_ms": 60,  "T2s_ms": 28},
            "CSF":  {"T1_ms": 3500, "T2_ms": 1800,"T2s_ms": 1600},
        },
        7.0: {
            "WM":   {"T1_ms": 650,  "T2_ms": 45,  "T2s_ms": 22},
            "GM":   {"T1_ms": 1700, "T2_ms": 55,  "T2s_ms": 25},
            "CSF":  {"T1_ms": 3500, "T2_ms": 1800,"T2s_ms": 1600},
        },
        9.4: {
            "WM":   {"T1_ms": 600,  "T2_ms": 38,  "T2s_ms": 18},
            "GM":   {"T1_ms": 1700, "T2_ms": 48,  "T2s_ms": 20},
            "CSF":  {"T1_ms": 3200, "T2_ms": 1600,"T2s_ms": 1400},
        },
        11.7: {
            "WM":   {"T1_ms": 580,  "T2_ms": 32,  "T2s_ms": 14},
            "GM":   {"T1_ms": 1800, "T2_ms": 42,  "T2s_ms": 18},
            "CSF":  {"T1_ms": 3000, "T2_ms": 1500,"T2s_ms": 1300},
        },
        14.0: {
            "WM":   {"T1_ms": 560,  "T2_ms": 28,  "T2s_ms": 12},
            "GM":   {"T1_ms": 1900, "T2_ms": 38,  "T2s_ms": 16},
            "CSF":  {"T1_ms": 2800, "T2_ms": 1400,"T2s_ms": 1200},
        },
    },
}


def get_tissue_relaxation(
    species: str,
    field_T: float,
    tissue:  str,
) -> dict:
    """
    Return T1, T2, and T2* values for a tissue at a given field strength.

    Linearly interpolates between tabulated field strengths.

    Parameters
    ----------
    species : str      'human', 'nhp', or 'rodent'.
    field_T : float    Field strength in Tesla.
    tissue  : str      'WM', 'GM', 'CSF', 'Fat', or 'Blood'.

    Returns
    -------
    dict with keys: 'T1_ms', 'T2_ms', 'T2s_ms'
    """
    if species not in TISSUE_RELAXATION:
        raise ValueError(f"Unknown species '{species}'.")
    species_table = TISSUE_RELAXATION[species]

    fields = sorted(species_table.keys())
    if field_T <= fields[0]:
        table = species_table[fields[0]]
    elif field_T >= fields[-1]:
        table = species_table[fields[-1]]
    else:
        # Linear interpolation between bracketing field strengths
        for lo, hi in zip(fields[:-1], fields[1:]):
            if lo <= field_T <= hi:
                t   = (field_T - lo) / (hi - lo)
                t_lo = species_table[lo].get(tissue)
                t_hi = species_table[hi].get(tissue)
                if t_lo is None or t_hi is None:
                    table = species_table[lo if t_lo else hi]
                    break
                return {
                    k: round(t_lo[k] + t * (t_hi[k] - t_lo[k]), 1)
                    for k in t_lo
                }
        table = species_table[fields[-1]]

    if tissue not in table:
        raise KeyError(
            f"Tissue '{tissue}' not found for {species} at {field_T}T. "
            f"Available: {list(table.keys())}"
        )
    return dict(table[tissue])


# ============================================================================
# NODDI diffusivity constants
# ============================================================================

NODDI_CONSTANTS: dict[str, dict] = {
    "human": {
        # Zhang et al. 2012; Grussu et al. 2017
        "d_par":  1.7e-3,   # mm²/s  parallel diffusivity in axons
        "d_iso":  3.0e-3,   # mm²/s  free water (CSF) at 37 °C
        "notes":  "Standard human WM values (Zhang et al. 2012)",
    },
    "nhp": {
        # Jbabdi et al. 2015 — macaque at 3T
        # d_par slightly lower than human, reflecting different axon packing
        "d_par":  1.5e-3,
        "d_iso":  3.0e-3,
        "notes":  "Macaque WM values (Jbabdi et al. 2015, 3T)",
    },
    "rodent": {
        # Jelescu et al. 2016 — rat/mouse at 9.4T
        # d_par is lower at high field due to reduced diffusion time in short-TR EPI
        # and genuine difference in axon diameter distribution
        "d_par":  1.2e-3,
        "d_iso":  2.8e-3,   # slightly lower free-water diffusivity at very high B0
        "notes":  "Rodent WM values (Jelescu et al. 2016, 9.4T)",
    },
}


# ============================================================================
# DCE relaxivity by species and field strength
# ============================================================================
# These are r1 values (mM⁻¹ s⁻¹) for Gd-DTPA in blood plasma.
# Preclinical studies typically use Gd-DTPA at the same dose/kg as human.
# Relaxivity is independent of species (determined by contrast agent chemistry)
# but field-strength dependent.  Values from RELAXIVITY_TABLE in pydce/params.py.

DCE_RELAXIVITY: dict[str, float] = {
    # These values come from pydce.params.RELAXIVITY_TABLE["Gd-DTPA"]
    # Reproduced here for convenience
    1.0: 5.8,
    1.5: 4.9,
    3.0: 4.5,
    7.0: 3.7,
    9.4: 3.5,   # extrapolated — use with caution; measure phantom when possible
}

# Preclinical AIF recommendation by species
DCE_AIF_RECOMMENDATION: dict[str, str] = {
    "human":  "Parker",       # population AIF validated at 3T
    "nhp":    "IDIF",         # measure from aorta/iliac; no validated population NHP AIF
    "rodent": "IDIF",         # measure from aorta; use Checkley/Yankeelov as fallback
}


# ============================================================================
# N4 bias field correction parameters by species
# ============================================================================

N4_PARAMS: dict[str, dict] = {
    "human": {
        "shrink_factor":     4,
        "n_iterations":      [50, 50, 50, 50],
        "n_control_points":  [4, 4, 4],
        "notes": "Standard human brain N4 parameters",
    },
    "nhp": {
        # NHP brain is smaller — use less aggressive downsampling
        "shrink_factor":     3,
        "n_iterations":      [50, 50, 50, 50],
        "n_control_points":  [4, 4, 4],
        "notes": "Macaque brain — reduced shrink_factor to preserve small structures",
    },
    "rodent": {
        # Rodent brain is very small (~1.5 cm rat, ~1 cm mouse).
        # Shrink factor of 4 would downsample a 0.1mm isotropic rodent brain
        # to only ~4 voxels — always use 2 for rodents.
        "shrink_factor":     2,
        "n_iterations":      [50, 50, 50, 50],
        "n_control_points":  [4, 4, 4],
        "notes": "Rodent brain — shrink_factor=2 mandatory; brain too small for factor 4",
    },
}


# ============================================================================
# Template and atlas information by species
# ============================================================================

SPECIES_TEMPLATES: dict[str, dict] = {
    "human": {
        "template_name":   "MNI152 T1 1mm",
        "space_label":     "MNI152",
        "download_url":    "https://www.bic.mni.mcgill.ca/ServicesAtlases/ICBM152NLin2009",
        "atlas_name":      "Desikan-Killiany-Tourville (DKT) / Harvard-Oxford",
        "atlas_labels":    "Via parcellate_dkt() / parcellate_subcortical() in segmentation_ml",
        "registration_type": "SyN",
        "notes": (
            "Standard MNI152 space.  Use ANTsPyNet DKT/HOA parcellation "
            "directly — no atlas file needed."
        ),
    },
    "nhp": {
        "template_name":   "NMT v2.0 (NIMH Macaque Template)",
        "space_label":     "NMT2",
        "download_url":    "https://afni.nimh.nih.gov/NMT",
        "atlas_name":      "D99 Atlas v2.0 / CHARM v1",
        "atlas_labels":    (
            "D99: 91 cortical + 35 subcortical regions (Saleem & Logothetis 2012). "
            "CHARM: 6-level hierarchical atlas (Jung et al. 2021)."
        ),
        "registration_type": "SyN",
        "notes": (
            "Download NMT v2.0 from AFNI.  Use register_to_template() with "
            "template=NMT_v2.0_sym.nii.gz and space_label='NMT2'. "
            "For segmentation use register_to_template() + extract_atlas_rois() "
            "with the D99 label file — no ANTsPyNet models available for NHP."
        ),
    },
    "rodent_rat": {
        "template_name":   "Waxholm Space Rat Brain Atlas v4",
        "space_label":     "Waxholm",
        "download_url":    "https://www.nitrc.org/projects/whs-sd-atlas",
        "atlas_name":      "Waxholm Space Atlas (WHS)",
        "atlas_labels":    "76 brain regions at 0.0390625 mm isotropic resolution",
        "registration_type": "SyN",
        "notes": (
            "Download from NITRC.  Acquired at 9.4T with 39µm isotropic resolution. "
            "Register your in-vivo data to the WHS template using SyN. "
            "For mouse, use DSURQE or Allen CCFv3 instead."
        ),
    },
    "rodent_mouse": {
        "template_name":   "DSURQE Mouse Brain Template",
        "space_label":     "DSURQE",
        "download_url":    "https://wiki.mouseimaging.ca/display/MICePub/Mouse+Brain+Atlases",
        "atlas_name":      "DSURQE 40µm Atlas",
        "atlas_labels":    "582 brain regions from Allen CCFv3",
        "registration_type": "SyN",
        "notes": (
            "DSURQE (Dorr-Steadman-Ullmann-Richards-Qiu-Evans) is the recommended "
            "mouse brain template for multi-site studies. "
            "For cell-type annotation use Allen Mouse Brain Connectivity Atlas. "
            "ANTsPyNet mouse_brain_extraction() and mouse_brain_parcellation() "
            "are available — see segment_rodent_brain() in segmentation_ml.py."
        ),
    },
}


# ============================================================================
# Recommended acquisition parameters
# ============================================================================

ACQUISITION_PARAMS: dict[str, dict] = {
    "human": {
        "dwi": {
            "b_values":      [0, 1000],        # s/mm²  standard clinical
            "b_values_noddi": [0, 1000, 2000],
            "n_directions":   30,               # minimum for DTI
            "voxel_mm":       2.0,
        },
        "asl": {
            "pld_s":  1.8,
            "tau_s":  1.8,
            "model":  "pcasl",
        },
    },
    "nhp": {
        "dwi": {
            "b_values":      [0, 1500],        # slightly higher for smaller axons
            "b_values_noddi": [0, 1000, 3000],
            "n_directions":   60,               # smaller brain → need more directions
            "voxel_mm":       1.0,              # 1mm isotropic standard at 3T
        },
        "asl": {
            "pld_s":  1.2,   # shorter — smaller brain, faster bolus arrival
            "tau_s":  1.5,
            "model":  "pcasl",
        },
    },
    "rodent": {
        "dwi": {
            "b_values":      [0, 1000],        # similar to human (axon size similar)
            "b_values_noddi": [0, 1000, 3000],
            "n_directions":   30,
            "voxel_mm":       0.25,             # 250µm isotropic typical at 9.4T
        },
        "asl": {
            "pld_s":  0.3,   # very short — small brain
            "tau_s":  1.5,   # longer label to compensate low alpha
            "model":  "pasl", # pCASL more difficult in rodents; PASL still common
        },
    },
}


# ============================================================================
# Master parameter getter
# ============================================================================

def get_species_params(species: str, field_T: float = 3.0) -> dict:
    """
    Return a unified parameter dict for a species and field strength.

    Covers all modules in the mri-suite that have species-dependent settings.

    Parameters
    ----------
    species : str
        'human', 'nhp', or 'rodent'.
    field_T : float
        Scanner field strength in Tesla.

    Returns
    -------
    dict with top-level keys:
        'asl'         : ASL constants (t1b_s, lambda_, alpha, cbf_max, att_s)
        'dce'         : DCE parameters (relaxivity, aif_recommendation)
        'noddi'       : NODDI constants (d_par, d_iso)
        'tissue'      : Tissue relaxation (WM, GM, CSF T1/T2/T2s in ms)
        'corrections' : N4 parameters (shrink_factor, iterations)
        'template'    : Template/atlas information
        'acquisition' : Recommended acquisition parameters
        'field_T'     : Field strength used
        'species'     : Species label
    """
    if species not in ASL_CONSTANTS:
        raise ValueError(
            f"Unknown species '{species}'. Choose from: "
            f"{list(ASL_CONSTANTS.keys())}"
        )

    asl   = get_asl_constants(species, field_T, model="pcasl")
    noddi = NODDI_CONSTANTS[species].copy()

    # Relaxivity interpolation
    fields = sorted(DCE_RELAXIVITY.keys())
    if field_T <= fields[0]:
        relax = DCE_RELAXIVITY[fields[0]]
    elif field_T >= fields[-1]:
        relax = DCE_RELAXIVITY[fields[-1]]
    else:
        for lo, hi in zip(fields[:-1], fields[1:]):
            if lo <= field_T <= hi:
                t = (field_T - lo) / (hi - lo)
                relax = DCE_RELAXIVITY[lo] + t * (DCE_RELAXIVITY[hi] - DCE_RELAXIVITY[lo])
                break

    # Tissue values at this field
    tissue = {}
    for t_name in ["WM", "GM", "CSF"]:
        try:
            tissue[t_name] = get_tissue_relaxation(species, field_T, t_name)
        except (KeyError, ValueError):
            pass

    # Template selection
    if species == "rodent":
        template_key = "rodent_mouse"   # default to mouse; user can select rat
    else:
        template_key = species
    template_info = SPECIES_TEMPLATES.get(template_key, {})

    # N4 params
    n4 = N4_PARAMS[species].copy()

    acq = ACQUISITION_PARAMS.get(species, {})

    return {
        "asl":         asl,
        "dce": {
            "relaxivity":         round(relax, 2),
            "aif_recommendation": DCE_AIF_RECOMMENDATION[species],
        },
        "noddi":       noddi,
        "tissue":      tissue,
        "corrections": n4,
        "template":    template_info,
        "acquisition": acq,
        "field_T":     field_T,
        "species":     species,
    }


# ============================================================================
# Helper: field-strength interpolation
# ============================================================================

def _interp_field(table: dict, field_T: float, label: str = "") -> float:
    """Linearly interpolate a {field_T: value} dict at an arbitrary field."""
    if field_T <= 0:
        raise ValueError(
            f"field_T must be positive (got {field_T} T). "
            "Check your field strength units — expected Tesla (e.g. 3.0), not mT."
        )
    fields = sorted(table.keys())
    if field_T <= fields[0]:
        return float(table[fields[0]])
    if field_T >= fields[-1]:
        return float(table[fields[-1]])
    for lo, hi in zip(fields[:-1], fields[1:]):
        if lo <= field_T <= hi:
            t = (field_T - lo) / (hi - lo)
            return float(table[lo]) + t * (float(table[hi]) - float(table[lo]))
    return float(table[fields[-1]])
