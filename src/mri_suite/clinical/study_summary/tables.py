"""Units and the alias tables that map module result keys to summary columns."""

from __future__ import annotations

# ── Canonical units for each map key ────────────────────────────────────────
UNITS: dict[str, str] = {
    # T1 / T2 relaxometry
    "t1":            "ms",
    "t2":            "ms",
    "t1std":         "ms",
    "t2std":         "ms",
    "t1rho":         "ms",
    "t2rho":         "ms",
    "t2star":        "ms",
    "mwf":           "fraction",
    "iewf":          "fraction",
    # Diffusion
    "MD":            "mm2/s",
    "FA":            "dimensionless",
    "AD":            "mm2/s",
    "RD":            "mm2/s",
    "adc":           "mm2/s",
    "K":             "dimensionless",
    "mk":            "dimensionless",
    "D":             "mm2/s",
    "D_star":        "mm2/s",
    "f":             "fraction",
    "f_free":        "fraction",
    # NODDI
    "ficvf":         "fraction",
    "ODI":           "dimensionless",
    "fiso":          "fraction",
    # ASL perfusion
    "cbf":           "mL/100g/min",
    "att":           "s",
    # Magnetisation transfer
    "mtr":           "%",
    "ihmtr":         "%",
    "F":             "fraction",
    "kf":            "s-1",
    "T2f":           "s",
    # B0 / B1
    "b0_hz":         "Hz",
    "b0_rad_s":      "rad/s",
    "b1_ratio":      "dimensionless",
    "actual_fa_deg": "deg",
    # QSM
    "chi_ppm":       "ppm",
    # DSC perfusion
    "cbv":           "mL/100g",
    "mtt":           "s",
    # DCE pharmacokinetics
    "Kt":            "min-1",
    "ve":            "dimensionless",
    "kep":           "min-1",
    "vp":            "dimensionless",
    "IAUGCBN":       "mM·s",
    # fMRI
    "tsnr":          "dimensionless",
    "alff":          "Hz^0.5",
    "falff":         "dimensionless",
    "reho":          "dimensionless",
    "r_map":         "dimensionless",
    "z_map":         "dimensionless",
    # CEST — stored in percent; add_cest() converts cest_mapping fractions
    "mtr_asym":      "%",
    "apt_weighted":  "%",
    "noe_map":       "%",
    "wassr_b0":      "ppm",
    # Liver
    "r2star":        "1/s",
    "lic":           "mg/g dry",
    "pdff":          "fraction",
    # PDFF (dedicated module)
    "pdff_map":          "fraction",
    "water_map":         "a.u.",
    "fat_map":           "a.u.",
    "field_map_hz":      "Hz",
    "pdff_ci_lower":     "fraction",
    "pdff_ci_upper":     "fraction",
    "pdff_ci_width":     "fraction",
    "pdff_crlb":         "fraction",
    "r2star_crlb":       "1/s",
    # Cardiac
    "t1_native":     "ms",
    "t1_post":       "ms",
    "t2star_cardiac":"ms",
    "r2star_cardiac":"1/s",
    "ecv":           "fraction",
    # Tractography (bundle-level scalars)
    "fa_bundle":     "dimensionless",
    "md_bundle":     "mm2/s",
    "length_mm":     "mm",
    "total_length_mm": "mm",
    "n_streamlines": "count",
    # Thermometry
    "delta_t":       "degrees_C",
    "cem43":         "min",
    "t43_s":         "s",
    # Hyperpolarized MRI
    "kPL":           "1/s",
    "kPL_std":       "1/s",
    "kPL_r2":        "dimensionless",
    "aer":           "1/s",
    # MRSI metabolite maps
    "NAA":           "IU",
    "Cr":            "IU",
    "Cho":           "IU",
    "mI":            "IU",
    "Glx":           "IU",
    "lactate":       "IU",
    "NAA_over_Cr":   "dimensionless",
    "Cho_over_Cr":   "dimensionless",
    "mI_over_Cr":    "dimensionless",
    "Glx_over_Cr":   "dimensionless",
    "lactate_over_Cr": "dimensionless",
    # Longitudinal change
    "percent_change":    "%",
    "abs_change":        "same as parameter",
    "zscore":            "dimensionless",
    "annualised_rate":   "units/year",
    "annualised_rate_pct": "%/year",
    "jacobian_det":      "dimensionless",
    "baseline_mean":     "same as parameter",
    "followup_mean":     "same as parameter",
    # Phantom QC (scalar metrics, n_voxels=1)
    "snr":               "dimensionless",
    "piu_percent":       "%",
    "geometric_accuracy_ratio": "dimensionless",
    "measured_diameter_mm": "mm",
    "geometric_max_error_mm": "mm",
    "slice_thickness_mm": "mm",
    "ghost_percent":     "%",
    "nist_mean_abs_error": "%",
    # Uncertainty
    "estimate":          "same as parameter",
    "ci_width":          "same as parameter",
    "ci_lower":          "same as parameter",
    "ci_upper":          "same as parameter",
}

_STATS = ("mean", "median", "std", "p05", "p95", "n_voxels")

# ── Input alias tables ───────────────────────────────────────────────────────
#
# Each add_*() method resolves its CSV columns through an explicit table
#
#     {column_name: ((input_key, scale), (input_key, scale), ...)}
#
# The first input key present (in table order) wins; its value is multiplied
# by ``scale`` before statistics are computed.  The legacy key (identical to
# the column name) always comes first, so hand-built dicts keep working
# unchanged; the keys / dataclass fields returned by the producing module
# follow.  There is no fuzzy matching: a key that is not in a table is
# ignored.

_AliasTable = dict[str, tuple[tuple[str, float], ...]]

def _identity_table(*keys: str) -> _AliasTable:
    return {k: ((k, 1.0),) for k in keys}

_T1T2_TABLE = _identity_table("t1", "t2", "t1std", "t2std", "mwf", "iewf",
                              "t1rho", "t2rho", "t2star")

_DWI_TABLE = _identity_table("MD", "FA", "AD", "RD", "adc", "adc_std",
                             "K", "mk", "D", "D_star", "f",
                             "ficvf", "ODI", "fiso", "f_free")

_DWI_FLAG_KEYS = ("adc_msk", "dti_msk", "d_msk", "noddi_msk")

_ASL_TABLE = _identity_table("cbf", "att")

_MT_TABLE = _identity_table("mtr", "ihmtr", "F", "kf", "T2f")

_QSM_TABLE = _identity_table("chi_ppm")

_DSC_TABLE = _identity_table("cbf", "cbv", "mtt")

_B0_TABLE = _identity_table("b0_hz")

_B1_TABLE = _identity_table("b1_ratio", "actual_fa_deg")

_FMRI_TABLE = _identity_table("tsnr", "alff", "falff", "reho", "r_map", "z_map")

# CEST: cest_mapping returns fractions of S0; the CSV stores percent.
# Legacy keys are taken to be in percent already and are not rescaled.
_CEST_TABLE: _AliasTable = {
    "mtr_asym":     (("mtr_asym", 1.0), ("mtr_asym_map", 100.0),
                     ("mtr_asym_35_map", 100.0)),
    "apt_weighted": (("apt_weighted", 1.0), ("aptw_map", 100.0),
                     ("apt_map", 100.0)),
    "noe_map":      (("noe_map", 1.0), ("amplitude_noe", 100.0)),
    "wassr_b0":     (("wassr_b0", 1.0), ("b0_shift_ppm", 1.0)),
}

_LIVER_TABLE: _AliasTable = {
    "r2star": (("r2star", 1.0), ("r2star_map", 1.0)),
    "lic":    (("lic", 1.0), ("lic_map", 1.0)),
    "pdff":   (("pdff", 1.0), ("pdff_map", 1.0)),
}

_PDFF_TABLE = _identity_table(
    "pdff_map", "water_map", "fat_map", "r2star_map", "field_map_hz",
    "pdff_ci_lower", "pdff_ci_upper", "pdff_ci_width", "pdff_crlb",
    "r2star_crlb",
)

def _cardiac_table(t1_contrast: str) -> _AliasTable:
    native = t1_contrast == "native"
    t1_map = (("t1_map", 1.0),)
    return {
        "t1_native":      (("t1_native", 1.0),) + (t1_map if native else ()),
        "t1_post":        (("t1_post", 1.0),) + (() if native else t1_map),
        "t2star_cardiac": (("t2star_cardiac", 1.0), ("t2star", 1.0),
                           ("t2star_map", 1.0)),
        "r2star_cardiac": (("r2star_cardiac", 1.0), ("r2star_map", 1.0)),
        "ecv":            (("ecv", 1.0), ("ecv_map", 1.0)),
    }

_TRACT_MAP_TABLE = _identity_table("FA", "MD")

_TRACT_SCALAR_TABLE: _AliasTable = {
    "fa_bundle":       (("fa_mean", 1.0), ("mean_fa", 1.0)),
    "md_bundle":       (("md_mean", 1.0), ("mean_md", 1.0)),
    "length_mm":       (("length_mean", 1.0), ("mean_length_mm", 1.0)),
    "n_streamlines":   (("n_streamlines", 1.0),),
    "total_length_mm": (("total_length_mm", 1.0),),
}

_TRACT_STD_TABLE: _AliasTable = {
    "fa_bundle": (("fa_std", 1.0), ("std_fa", 1.0)),
    "md_bundle": (("md_std", 1.0), ("std_md", 1.0)),
    "length_mm": (("length_std", 1.0), ("std_length_mm", 1.0)),
}

_THERMO_TABLE: _AliasTable = {
    "delta_t": (("delta_t", 1.0), ("corrected_temperature", 1.0),
                ("delta_temperature", 1.0)),
    "cem43":   (("cem43", 1.0),),
    "t43_s":   (("t43_s", 1.0),),
}

_HP_TABLE: _AliasTable = {
    "kPL":     (("kPL", 1.0), ("kPL_map", 1.0)),
    "kPL_std": (("kPL_std", 1.0), ("kPL_std_map", 1.0)),
    "aer":     (("aer", 1.0), ("aer_map", 1.0), ("AER", 1.0)),
    "kPL_r2":  (("kPL_r2", 1.0), ("r2_map", 1.0)),
}

_MRSI_METABOLITES = ("NAA", "Cr", "Cho", "mI", "Glx", "lactate")

_MRSI_TABLE: _AliasTable = {
    **{m: ((m, 1.0), (f"{m}_map", 1.0)) for m in _MRSI_METABOLITES},
    **{f"{m}_over_Cr": ((f"{m}_over_Cr", 1.0), (f"{m}_Cr_ratio", 1.0))
       for m in _MRSI_METABOLITES if m != "Cr"},
}

# MRSIResult carries two ratio maps as named fields
_MRSI_TABLE["NAA_over_Cr"] += (("naa_cr_ratio", 1.0),)

_MRSI_TABLE["Cho_over_Cr"] += (("cho_cr_ratio", 1.0),)

_LONG_TABLE: _AliasTable = {
    "percent_change":      (("percent_change", 1.0), ("pct_change", 1.0),
                            ("pct_change_map", 1.0)),
    "abs_change":          (("abs_change", 1.0),),
    "zscore":              (("zscore", 1.0), ("z_map", 1.0)),
    "annualised_rate":     (("annualised_rate", 1.0), ("annual_rate", 1.0)),
    "annualised_rate_pct": (("annualised_rate_pct", 1.0),
                            ("annual_rate_pct", 1.0)),
    "jacobian_det":        (("jacobian_det", 1.0), ("jacobian", 1.0),
                            ("jacobian_map", 1.0)),
}

# One entry of longitudinal_roi_summary() (scalars per ROI)
_LONG_ROI_TABLE: _AliasTable = {
    "baseline_mean":   (("baseline_mean", 1.0),),
    "followup_mean":   (("followup_mean", 1.0),),
    "abs_change":      (("abs_change", 1.0),),
    "percent_change":  (("percent_change", 1.0), ("pct_change", 1.0)),
    "annualised_rate": (("annualised_rate", 1.0), ("annual_rate", 1.0)),
}

_PHANTOM_TABLE: _AliasTable = {
    "snr":                      (("snr", 1.0),),
    "piu_percent":              (("piu_percent", 1.0),),
    "geometric_accuracy_ratio": (("geometric_accuracy_ratio", 1.0),),
    "measured_diameter_mm":     (("measured_diameter_mm", 1.0),),
    "geometric_max_error_mm":   (("geometric_max_error_mm", 1.0),
                                 ("max_abs_error_mm", 1.0)),
    "ghost_percent":            (("ghost_percent", 1.0),),
    "slice_thickness_mm":       (("slice_thickness_mm", 1.0),
                                 ("measured_thickness_mm", 1.0)),
    "nist_mean_abs_error":      (("nist_mean_abs_error", 1.0),
                                 ("mean_abs_error", 1.0)),
}

_UNCERTAINTY_TABLE: _AliasTable = {
    "estimate": (("estimate", 1.0), ("estimate_map", 1.0)),
    "ci_lower": (("ci_lower", 1.0), ("ci_lower_map", 1.0)),
    "ci_upper": (("ci_upper", 1.0), ("ci_upper_map", 1.0)),
    "ci_width": (("ci_width", 1.0), ("ci_width_map", 1.0)),
}
