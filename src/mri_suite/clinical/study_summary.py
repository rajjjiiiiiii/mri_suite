"""
study_summary.py — Unified Study-Level Summary CSV
====================================================
Aggregates per-subject, per-session, per-ROI statistics from any
quantitative MRI module in the suite into a single tidy CSV.

Supports:
  - 3-D parameter maps: T1, T2, DTI, NODDI, ASL, MT, QSM, DSC, B0, B1, DCE
  - Scalar measurements: MRS metabolite concentrations and ratios
  - Graded categorical outputs: ARIA-E grade, ARIA-H grade
  - CEST, liver / PDFF, cardiac, thermometry, hyperpolarized-MRI (kPL),
    MRSI, longitudinal-change and uncertainty (CI) maps
  - Scalar outputs: tractography bundle statistics, radiomics features,
    phantom QC metrics
  - Any custom {param_name: np.ndarray} dict from user code

Output
------
One CSV row per ``add_*()`` call.  Columns are:

    subject_id | session_id | roi | analysis_date
    {param}_mean | {param}_median | {param}_std | {param}_p05 | {param}_p95 | {param}_n_voxels
    ... (one set per parameter)
    ... plus any extra columns passed via extra_cols=

Reproducibility statistics
--------------------------
``compute_icc(param)``  — ICC(2,1) across all subjects and sessions
``compute_cov(subject_id, param)``  — within-subject CoV across sessions

These are identical to the implementations in pydce.summary.StudySummary
(same statistical formula, same column naming convention) so a single
combined CSV can be analysed with either class.

Quick start
-----------
    from mri_suite.clinical.study_summary import QuantSummary
    import numpy as np

    summary = QuantSummary()

    # From a calculate_t1() result dict
    summary.add_t1_t2(t1_result, roi_mask=wm_mask,
                      subject_id="sub01", session_id="BL", roi_label="NAWM")

    # From a calculate_dti() result dict
    summary.add_dwi(dti_result, roi_mask=cc_mask,
                    subject_id="sub01", session_id="BL", roi_label="CC_genu")

    # From any arbitrary maps dict
    summary.add_maps(
        maps       = {"my_param": arr_3d},
        roi_mask   = mask_3d,
        units      = {"my_param": "ms"},
        subject_id = "sub01",
        session_id = "BL",
        roi_label  = "ROI",
    )

    summary.write("study_qmri.csv")
    print(summary.compute_icc("t1"))
    print(summary.compute_cov("sub01", "t1"))

Notes
-----
- The module-specific ``add_*`` methods accept the dicts and result
  dataclasses returned by the producing modules directly (e.g.
  ``add_cest(CESTResult)``, ``add_liver(fit_r2star(...))``), as well as
  hand-built dicts keyed by the CSV column names.  Input keys are mapped to
  columns through a fixed alias table per method (documented in each
  docstring).  A call that finds none of its accepted keys raises
  ``ValueError``; an accepted key holding an unusable value is skipped with
  a ``UserWarning``.  Use ``add_maps()`` for arbitrary column names.
- The CSV schema is an exact superset of pydce.summary.StudySummary: rows
  from both classes can be concatenated without column conflicts.
- MRS output (``add_mrs``) writes scalar values directly; ``n_voxels`` is
  set to 1 and std/p05/p95 are left blank.
- ARIA output (``add_aria``) writes categorical grades and volumes; no
  spatial ROI statistics are computed.

References
----------
Koo TK & Li MY (2016). A guideline of selecting and reporting intraclass
correlation coefficients for reliability research.
J Chiropr Med 15(2):155–163.
"""

from __future__ import annotations

__all__ = ["QuantSummary", "UNITS"]

import csv
import dataclasses
import numbers
import warnings
from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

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


# ── Internal helpers ─────────────────────────────────────────────────────────

def _roi_stats(arr: np.ndarray) -> dict[str, float]:
    """
    Compute robust summary statistics over finite, non-zero voxels.

    Returns mean, median, std, 5th percentile, 95th percentile, and n_voxels.
    All values are NaN when the masked array is empty.
    """
    vals = arr[np.isfinite(arr) & (arr != 0)]
    if vals.size == 0:
        return {s: np.nan for s in _STATS}
    return {
        "mean":     float(np.mean(vals)),
        "median":   float(np.median(vals)),
        "std":      float(np.std(vals)),
        "p05":      float(np.percentile(vals, 5)),
        "p95":      float(np.percentile(vals, 95)),
        "n_voxels": float(vals.size),
    }


def _scalar_stats(value: float) -> dict[str, float]:
    """Format a scalar measurement as a summary stats row (n_voxels=1)."""
    v = float(value)
    return {
        "mean":     v,
        "median":   v,
        "std":      np.nan,
        "p05":      np.nan,
        "p95":      np.nan,
        "n_voxels": 1.0,
    }


def _meta_row(subject_id: str, session_id: str, roi_label: str,
               extra_cols: dict | None) -> dict:
    """Build the metadata columns that begin every row."""
    row: dict[str, Any] = {
        "subject_id":    subject_id,
        "session_id":    session_id,
        "roi":           roi_label,
        "analysis_date": datetime.now().strftime("%Y-%m-%d"),
    }
    if extra_cols:
        row.update(extra_cols)
    return row


def _as_mapping(result: Any, method: str) -> dict[str, Any]:
    """Return a plain ``{name: value}`` view of a result dict or dataclass."""
    if isinstance(result, Mapping):
        return dict(result)
    if dataclasses.is_dataclass(result) and not isinstance(result, type):
        return {f.name: getattr(result, f.name)
                for f in dataclasses.fields(result)}
    raise TypeError(
        f"QuantSummary.{method}(): expected a dict or a result dataclass, "
        f"got {type(result).__name__}."
    )


def _merge_nested(source: dict[str, Any], *nested_keys: str) -> dict[str, Any]:
    """Lift the entries of nested result dicts (e.g. ``lorentzian_fits``)
    to the top level.  Top-level keys win on collision."""
    out = dict(source)
    for nk in nested_keys:
        sub = source.get(nk)
        if isinstance(sub, Mapping):
            for k, v in sub.items():
                out.setdefault(k, v)
    return out


def _is_real_scalar(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, numbers.Real):
        return True
    return (isinstance(value, np.ndarray) and value.ndim == 0
            and np.issubdtype(value.dtype, np.number)
            and not np.issubdtype(value.dtype, np.bool_))


def _describe(value: Any) -> str:
    if isinstance(value, np.ndarray):
        return f"ndarray shape={value.shape} dtype={value.dtype}"
    return type(value).__name__


def _resolve(
    source:  Mapping[str, Any],
    table:   _AliasTable,
    method:  str,
    *,
    maps:    bool = True,
    scalars: bool = False,
) -> tuple[dict[str, Any], dict[str, str]]:
    """
    Pick one value per column from *source* using an alias table.

    Returns ``(values, used)`` where ``values`` maps column name to a
    (scaled) ndarray or float and ``used`` maps column name to the input key
    it came from.  ``None`` values are skipped quietly (optional dataclass
    fields); values of an unsupported type are skipped with a warning.
    """
    values: dict[str, Any] = {}
    used: dict[str, str] = {}
    for column, aliases in table.items():
        for key, scale in aliases:
            if key not in source or source[key] is None:
                continue
            v = source[key]
            if maps and isinstance(v, np.ndarray) and v.ndim >= 1:
                values[column] = v * scale if scale != 1.0 else v
            elif scalars and _is_real_scalar(v):
                values[column] = float(v) * scale
            else:
                want = " or ".join(
                    w for w, ok in (("an array", maps), ("a real number", scalars))
                    if ok
                )
                warnings.warn(
                    f"QuantSummary.{method}(): ignoring {key!r} "
                    f"({_describe(v)}); expected {want}.",
                    UserWarning, stacklevel=3,
                )
                continue
            used[column] = key
            break
    return values, used


def _raise_nothing_found(source: Mapping[str, Any], table: _AliasTable,
                         method: str, hint: str = "") -> None:
    present = sorted(str(k) for k in source)
    accepted = "; ".join(
        f"{col} <- {' | '.join(k for k, _ in aliases)}"
        for col, aliases in table.items()
    )
    raise ValueError(
        f"QuantSummary.{method}(): none of the recognised parameters were "
        f"found, so nothing was recorded.\n"
        f"  keys present: {present}\n"
        f"  accepted (column <- input keys): {accepted}"
        + (f"\n  {hint}" if hint else "")
    )


def _masked_values(arr: Any, roi_mask: np.ndarray | None, param: str,
                   method: str) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    if roi_mask is None:
        return arr.ravel()
    mask = np.asarray(roi_mask, dtype=bool)
    if mask.shape != arr.shape:
        raise ValueError(
            f"QuantSummary.{method}(): map {param!r} has shape {arr.shape} "
            f"but roi_mask has shape {mask.shape}."
        )
    return arr[mask]


def _with_auto_extra(extra_cols: dict | None, auto: dict[str, Any]) -> dict | None:
    """Add metadata taken from the result; caller-supplied keys win."""
    auto = {k: v for k, v in auto.items()
            if v is not None and k not in (extra_cols or {})}
    if not auto:
        return extra_cols
    return {**(extra_cols or {}), **auto}


def _quality_roi(source: Mapping[str, Any], flag_keys: tuple[str, ...],
                 roi_mask: np.ndarray | None) -> np.ndarray | None:
    """
    Combine ``roi_mask`` with a module's fit-quality mask.

    The mapping modules return ``{param}msk`` / ``*_msk`` arrays that flag
    **failed or implausible** voxels with 1 (e.g. ``t1msk = (t1 == 0) |
    (t1 == t1_max) | ~isfinite(t1std)``).  Those voxels are excluded; the
    first flag key present is used.
    """
    good = None
    for key in flag_keys:
        flags = source.get(key)
        if flags is not None:
            good = ~(np.asarray(flags) != 0)
            break
    if roi_mask is not None:
        roi = np.asarray(roi_mask, dtype=bool)
        return roi if good is None else (good & roi)
    return good


# ── Main class ───────────────────────────────────────────────────────────────

class QuantSummary:
    """
    Accumulates per-subject quantitative MRI statistics and writes a tidy CSV.

    The class is module-agnostic: any combination of T1/T2 relaxometry, DWI,
    ASL, MT, QSM, DSC, B0, B1, DCE, MRS, ARIA, CEST, liver/PDFF, cardiac,
    tractography, radiomics, thermometry, hyperpolarized-MRI, MRSI,
    longitudinal, phantom-QC or uncertainty results can be added to the
    same summary.

    Each ``add_*()`` call appends one row to ``self.rows`` (except
    ``add_longitudinal`` given a ``longitudinal_roi_summary()`` list, which
    appends one row per ROI).  The CSV is written only when ``write()`` is
    called — no intermediate files are created.

    Input handling
    --------------
    Every module-specific ``add_*()`` accepts the dict (or result
    dataclass) returned by the matching module directly, as well as a
    hand-built dict keyed by the CSV column names.  Input keys are mapped to
    columns through a fixed per-method alias table (see each docstring).
    If none of the accepted keys is present an ``add_*()`` call raises
    ``ValueError`` listing the keys it was given and the keys it accepts;
    an accepted key holding a value of the wrong type is skipped with a
    ``UserWarning``.  Maps whose shape differs from ``roi_mask`` raise
    ``ValueError``.

    Reproducibility analysis
    ------------------------
    ``compute_icc(param)``  — two-way mixed ICC(2,1) across all subjects
    ``compute_cov(subject_id, param)``  — within-subject CoV across sessions

    Both methods read the ``{param}_mean`` column, so they work identically
    regardless of which ``add_*()`` method was used to populate the row.

    Attributes
    ----------
    rows : list of dict
        One dict per ``add_*()`` call.  Inspect directly for debugging.
    """

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def __len__(self) -> int:
        return len(self.rows)

    def __repr__(self) -> str:
        n_subjects = len({r["subject_id"] for r in self.rows})
        return (f"QuantSummary({len(self.rows)} rows, "
                f"{n_subjects} subjects, "
                f"{len(self._param_names())} parameters)")

    # ── Generic entry point ───────────────────────────────────────────────────

    def add_maps(
        self,
        maps:        dict[str, np.ndarray],
        roi_mask:    np.ndarray | None,
        subject_id:  str,
        session_id:  str        = "",
        roi_label:   str        = "ROI",
        params:      list[str] | None = None,
        units:       dict[str, str] | None = None,
        extra_cols:  dict | None = None,
    ) -> None:
        """
        Add summary statistics for any set of 3-D parameter maps.

        This is the lowest-level, key-agnostic method: every key of ``maps``
        (or of ``params``) becomes a column prefix verbatim.

        Parameters
        ----------
        maps : dict {param_name: np.ndarray (x,y,z)}
            Parameter maps.  Each array must have the same shape as
            ``roi_mask`` (``ValueError`` otherwise).
        roi_mask : np.ndarray (x,y,z) bool or None
            Boolean mask defining the ROI over which statistics are computed.
            If None, all finite non-zero voxels in each map are used.
        subject_id : str
        session_id : str
        roi_label  : str
        params : list of str or None
            Subset of ``maps`` keys to summarise.  None = all keys.  A name
            listed here but missing from ``maps`` yields NaN statistics.
        units : dict {param_name: unit_str} or None
            Written to the column header as ``{param}_units``.
            Merged with the module-wide ``UNITS`` table; caller values take
            precedence.
        extra_cols : dict or None
            Additional key-value pairs appended to the row (e.g. scanner,
            field_T, sequence_name).

        Returns
        -------
        None  (appends one row to self.rows)
        """
        row = _meta_row(subject_id, session_id, roi_label, extra_cols)

        effective_units = {**UNITS, **(units or {})}
        param_list = params if params is not None else list(maps.keys())
        if not param_list:
            warnings.warn(
                "QuantSummary.add_maps(): no maps given; the row contains "
                "metadata only.", UserWarning, stacklevel=2,
            )

        for param in param_list:
            arr = maps.get(param)
            if arr is None:
                for s in _STATS:
                    row[f"{param}_{s}"] = np.nan
                continue

            masked = _masked_values(arr, roi_mask, param, "add_maps")
            stats = _roi_stats(masked.reshape(-1))
            for s, v in stats.items():
                row[f"{param}_{s}"] = v

            if param in effective_units:
                row[f"{param}_units"] = effective_units[param]

        self.rows.append(row)

    # ── Shared machinery for the module-specific entry points ─────────────────

    def _record(
        self,
        values:      dict[str, Any],
        roi_mask:    np.ndarray | None,
        subject_id:  str,
        session_id:  str,
        roi_label:   str,
        extra_cols:  dict | None,
        method:      str,
    ) -> None:
        """Append one row: ROI statistics for arrays, scalar rows for floats."""
        row = _meta_row(subject_id, session_id, roi_label, extra_cols)
        empty_maps: list[str] = []
        n_maps = 0
        for param, v in values.items():
            if isinstance(v, np.ndarray):
                n_maps += 1
                stats = _roi_stats(_masked_values(v, roi_mask, param, method))
                if np.isnan(stats["n_voxels"]):
                    empty_maps.append(param)
            else:
                stats = _scalar_stats(v)
            for s, x in stats.items():
                row[f"{param}_{s}"] = x
            if param in UNITS:
                row[f"{param}_units"] = UNITS[param]
        if n_maps and len(empty_maps) == n_maps:
            warnings.warn(
                f"QuantSummary.{method}(): no finite, non-zero voxels inside "
                f"the ROI for {empty_maps}; the row's statistics are NaN.",
                UserWarning, stacklevel=3,
            )
        self.rows.append(row)

    def _add_table(
        self,
        result:      Any,
        table:       _AliasTable,
        method:      str,
        roi_mask:    np.ndarray | None,
        subject_id:  str,
        session_id:  str,
        roi_label:   str,
        extra_cols:  dict | None,
        *,
        scalars:     bool = False,
        hint:        str  = "",
    ) -> None:
        source = _as_mapping(result, method)
        values, _ = _resolve(source, table, method, scalars=scalars)
        if not values:
            _raise_nothing_found(source, table, method, hint)
        self._record(values, roi_mask, subject_id, session_id, roi_label,
                     extra_cols, method)

    # ── Module-specific entry points ──────────────────────────────────────────

    def add_t1_t2(
        self,
        result:      dict,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from ``calculate_t1()`` / ``calculate_t2()`` output
        (``mri_suite.mapping.relaxometry.t1_t2_mapping``), including the
        convenience wrappers (``calculate_t1_vfa``, ``calculate_t2_star``,
        ``calculate_t2_nnls``, ``calculate_t1rho`` ...).

        Voxels flagged in the module's quality mask (``t1msk`` / ``t2msk``,
        1 = failed fit or value at the upper bound) are excluded; the
        remaining voxels are intersected with ``roi_mask``.

        Columns: ``t1`` / ``t2`` (the map key is the parameter type, so
        T1rho and T2* fits are recorded under ``t1`` / ``t2``),
        ``t1std`` / ``t2std``, and ``mwf`` / ``iewf`` from
        ``calculate_t2_nnls``.  Hand-built dicts may also use ``t1rho``,
        ``t2rho`` and ``t2star``.

        Raises ``ValueError`` if none of these keys holds an array.
        """
        source = _as_mapping(result, "add_t1_t2")
        mask = _quality_roi(source, ("t1msk", "t2msk"), roi_mask)
        self._add_table(source, _T1T2_TABLE, "add_t1_t2", mask, subject_id,
                        session_id, roi_label, extra_cols)

    def add_dwi(
        self,
        result:      dict,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from any DWI module output.

        Covers ``calculate_adc()``, ``calculate_ivim()``, ``calculate_dti()``,
        ``calculate_dki()``, ``calculate_fwe_dti()``
        (``mri_suite.mapping.diffusion.dwi_mapping``) and
        ``calculate_noddi()`` (``...diffusion.noddi_mapping``).  Pass the
        dict directly.  Voxels flagged in the module's quality mask
        (``adc_msk``, ``dti_msk``, ``d_msk`` or ``noddi_msk``; 1 = failed or
        implausible fit) are excluded before ``roi_mask`` is applied.

        Columns (where present): MD, FA, AD, RD, adc, adc_std, K, mk, D,
        D_star, f, ficvf, ODI, fiso, f_free.

        Raises ``ValueError`` if none of these keys holds an array.
        """
        source = _as_mapping(result, "add_dwi")
        mask = _quality_roi(source, _DWI_FLAG_KEYS, roi_mask)
        self._add_table(source, _DWI_TABLE, "add_dwi", mask, subject_id,
                        session_id, roi_label, extra_cols)

    def add_asl(
        self,
        result:      dict,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from ``calculate_cbf()`` output
        (``mri_suite.mapping.perfusion.asl_mapping``).

        Columns: cbf, att.  Voxels flagged in ``cbf_msk`` (1 = CBF of 0 or
        at ``cbf_max``) are excluded before ``roi_mask`` is applied.

        Raises ``ValueError`` if neither key holds an array.
        """
        source = _as_mapping(result, "add_asl")
        mask = _quality_roi(source, ("cbf_msk",), roi_mask)
        self._add_table(source, _ASL_TABLE, "add_asl", mask, subject_id,
                        session_id, roi_label, extra_cols)

    def add_mt(
        self,
        result:      dict,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from ``calculate_mtr()``, ``calculate_ihmtr()`` or
        ``calculate_qmt()`` (``mri_suite.mapping.exchange.mt_mapping``).

        Columns: mtr, ihmtr, F, kf, T2f.

        Raises ``ValueError`` if none of these keys holds an array.
        """
        self._add_table(result, _MT_TABLE, "add_mt", roi_mask, subject_id,
                        session_id, roi_label, extra_cols)

    def add_qsm(
        self,
        result:      dict,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from ``calculate_qsm()`` output
        (``mri_suite.mapping.susceptibility.qsm_mapping``).

        Columns: chi_ppm.

        Example ROI labels for neurodegeneration studies: "putamen",
        "globus_pallidus", "substantia_nigra", "red_nucleus", "NAWM".

        Raises ``ValueError`` if ``chi_ppm`` is missing.
        """
        self._add_table(result, _QSM_TABLE, "add_qsm", roi_mask, subject_id,
                        session_id, roi_label, extra_cols)

    def add_dsc(
        self,
        result:      dict,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from ``calculate_dsc()`` output
        (``mri_suite.mapping.perfusion.dsc_mapping``).

        Columns: cbf, cbv, mtt.

        Raises ``ValueError`` if none of these keys holds an array.
        """
        self._add_table(result, _DSC_TABLE, "add_dsc", roi_mask, subject_id,
                        session_id, roi_label, extra_cols)

    def add_b0(
        self,
        result:      dict,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from ``dual_echo_gre()``, ``triple_echo_gre()`` or
        ``epi_based()`` (``mri_suite.mapping.fieldmaps.b0_mapping``).

        Columns: b0_hz.

        Typical use: track B0 homogeneity (std) per ROI across sites.

        Raises ``ValueError`` if ``b0_hz`` is missing.
        """
        self._add_table(result, _B0_TABLE, "add_b0", roi_mask, subject_id,
                        session_id, roi_label, extra_cols)

    def add_b1(
        self,
        result:      dict,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from ``double_angle()``, ``afi()`` or ``dream()``
        (``mri_suite.mapping.fieldmaps.b1_mapping``).

        Columns: b1_ratio, actual_fa_deg.

        Useful for tracking per-site B1 homogeneity and for verifying that
        VFA acquisitions have sufficient B1 accuracy before T1 fitting.

        Raises ``ValueError`` if neither key holds an array.
        """
        self._add_table(result, _B1_TABLE, "add_b1", roi_mask, subject_id,
                        session_id, roi_label, extra_cols)

    def add_dce(
        self,
        result,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from a ``DCEResult`` (output of ``DCE.run()``,
        ``mri_suite.dce``).

        Accepts either a DCEResult object (its ``.maps`` dict is used) or a
        plain ``{param: array}`` dict.  Every array in the dict becomes a
        column: Kt, ve, kep, vp, ChiSq, R2, IAUGCBN, any binned IAUGCBN keys,
        and any other maps.

        This is a drop-in replacement for pydce.summary.StudySummary.add_result()
        with a compatible column schema.

        Raises ``ValueError`` if no array is found.
        """
        maps_dict = result.maps if hasattr(result, "maps") else result
        source = _as_mapping(maps_dict, "add_dce")

        dce_keys = ["Kt", "ve", "kep", "vp", "ChiSq", "R2", "IAUGCBN"]
        all_keys = dce_keys + [k for k in source if k not in dce_keys]
        table = _identity_table(*[k for k in all_keys
                                  if isinstance(source.get(k), np.ndarray)])
        values, _ = _resolve(source, table, "add_dce")
        if not values:
            _raise_nothing_found(source, _identity_table(*dce_keys), "add_dce",
                                 "any other array-valued key is also accepted.")
        self._record(values, roi_mask, subject_id, session_id, roi_label,
                     extra_cols, "add_dce")

    def add_mrs(
        self,
        result:      dict,
        subject_id:  str         = "",
        session_id:  str         = "",
        roi_label:   str         = "voxel",
        extra_cols:  dict | None = None,
    ) -> None:
        """
        Add a row from ``fit_mrs_spectrum()`` output
        (``mri_suite.mapping.spectroscopy.mrs_mapping``).

        MRS output is per-voxel scalar, not a 3-D map, so spatial ROI
        statistics are not applicable.  Each metabolite concentration and
        ratio is written directly as the ``mean`` value; std/p05/p95 are
        left blank and ``n_voxels = 1``.

        Captured values:
          - ``concentrations``: dict {metabolite_name: float} → ``conc_{name}``
          - ``ratios``: dict {ratio_name: float}  e.g. "NAA/Cr" → ``NAA_over_Cr``
          - ``snr``: float
          - ``lw_hz_fitted``: float (NAA linewidth)

        Parameters
        ----------
        result : dict
            Return value of fit_mrs_spectrum().
        subject_id, session_id, roi_label, extra_cols : see add_maps().

        Raises
        ------
        ValueError
            If none of the above values is present.
        """
        result = _as_mapping(result, "add_mrs")
        row = _meta_row(subject_id, session_id, roi_label, extra_cols)
        n_recorded = 0

        # Concentrations dict
        conc = result.get("concentrations", {})
        if isinstance(conc, dict):
            for metabolite, value in conc.items():
                stats = _scalar_stats(value)
                for s, v in stats.items():
                    row[f"conc_{metabolite}_{s}"] = v
                row[f"conc_{metabolite}_units"] = "IU"
                n_recorded += 1

        # Ratios dict
        ratios = result.get("ratios", {})
        if isinstance(ratios, dict):
            for ratio_name, value in ratios.items():
                col = ratio_name.replace("/", "_over_")
                stats = _scalar_stats(value)
                for s, v in stats.items():
                    row[f"{col}_{s}"] = v
                row[f"{col}_units"] = "dimensionless"
                n_recorded += 1

        # SNR and linewidth
        for key, unit in [("snr", "dimensionless"), ("lw_hz_fitted", "Hz")]:
            if key in result and result[key] is not None:
                stats = _scalar_stats(float(result[key]))
                for s, v in stats.items():
                    row[f"{key}_{s}"] = v
                row[f"{key}_units"] = unit
                n_recorded += 1

        if n_recorded == 0:
            raise ValueError(
                "QuantSummary.add_mrs(): nothing to record — expected "
                "'concentrations' / 'ratios' dicts or 'snr' / 'lw_hz_fitted' "
                f"(fit_mrs_spectrum() output); keys present: "
                f"{sorted(map(str, result))}"
            )
        self.rows.append(row)

    def add_aria(
        self,
        result,
        subject_id:  str         = "",
        session_id:  str         = "",
        extra_cols:  dict | None = None,
    ) -> None:
        """
        Add a row from an ``ARIAResult`` (output of ``ARIAAnalysis.run()``,
        ``mri_suite.clinical.aria_analysis``) or an equivalent dict
        ``{"aria_e": {...}, "aria_h": {...}, "change": {...}}``.

        ARIA outputs are categorical grades and lesion volumes — not spatial
        maps — so no ROI mask or percentile statistics are computed.

        Captured fields:
          - aria_e_grade : str    "None" / "Mild" / "Moderate" / "Severe"
          - aria_e_n_lesions : int
          - aria_e_volume_mm3 : float
          - aria_e_max_diameter_mm : float
          - aria_h_grade : int    0–4
          - aria_h_n_mh : int     microhemorrhage count
          - aria_h_siderosis : bool
          - action : str  from ``change["action_required"]`` (the
            longitudinal comparison), else a top-level ``action`` key
          - aria_e_change : ``change["new_aria_e"]`` (bool), or the lesion
            count when a dict is given
          - aria_h_change_n_mh : ``change["aria_h_count_change"]``
          - aria_e_volume_change_mm3 : ``change["aria_e_volume_change_mm3"]``

        Raises ``ValueError`` if neither ``aria_e`` nor ``aria_h`` is present.
        """
        row = _meta_row(subject_id, session_id, "ARIA", extra_cols)

        # Support both ARIAResult objects and plain dicts
        if hasattr(result, "aria_e"):
            aria_e   = result.aria_e or {}
            aria_h   = result.aria_h or {}
            change   = getattr(result, "change", None) or {}
            action   = ""
        else:
            aria_e   = result.get("aria_e", {}) or {}
            aria_h   = result.get("aria_h", {}) or {}
            change   = result.get("change", {}) or {}
            action   = result.get("action", "")
        if not aria_e and not aria_h:
            raise ValueError(
                "QuantSummary.add_aria(): result has no 'aria_e' or 'aria_h' "
                "findings; expected an ARIAResult or a dict with those keys."
            )
        action = (change.get("action_required") or action
                  or aria_e.get("action") or aria_h.get("action", ""))

        new_e = change.get("new_aria_e", "")
        if isinstance(new_e, dict):
            new_e = new_e.get("n_lesions", np.nan)
        if "aria_h_count_change" in change:
            change_n_mh = change["aria_h_count_change"]
        elif isinstance(change.get("new_aria_h"), dict):
            change_n_mh = change["new_aria_h"].get("n_mh", np.nan)
        else:
            change_n_mh = change.get("new_aria_h", "")

        row.update({
            "aria_e_grade":           aria_e.get("grade", ""),
            "aria_e_n_lesions":       aria_e.get("n_lesions", 0),
            "aria_e_volume_mm3":      aria_e.get("total_volume_mm3", np.nan),
            "aria_e_max_diameter_mm": aria_e.get("max_diameter_mm", np.nan),
            "aria_h_grade":           aria_h.get("grade", ""),
            "aria_h_n_mh":            aria_h.get("n_microhemorrhages", 0),
            "aria_h_siderosis":       aria_h.get("siderosis_detected", False),
            "action":                 action,
            "aria_e_change":          new_e,
            "aria_h_change_n_mh":     change_n_mh,
        })
        if "aria_e_volume_change_mm3" in change:
            row["aria_e_volume_change_mm3"] = change["aria_e_volume_change_mm3"]
        self.rows.append(row)

    def add_fmri(
        self,
        result:      dict,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from ``mri_suite.analysis.fmri_analysis`` outputs.

        Columns: tsnr, alff, falff, reho, r_map, z_map.

        Combine results from compute_tsnr(), compute_alff(), compute_reho(),
        and seed_correlation() into a single merged dict before calling:

            result = {**tsnr_out, **alff_out, **reho_out, **fc_out}
            summary.add_fmri(result, roi_mask=gm_mask,
                             subject_id="sub01", session_id="rest1")

        Raises ``ValueError`` if none of these keys holds an array.
        """
        self._add_table(result, _FMRI_TABLE, "add_fmri", roi_mask, subject_id,
                        session_id, roi_label, extra_cols)

    def add_cest(
        self,
        result,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from ``mri_suite.mapping.exchange.cest_mapping`` output.

        Accepts a ``CESTResult``, the dicts returned by
        ``compute_mtr_asym()``, ``compute_apt_weighted()``,
        ``correct_b0_wassr()`` and ``fit_lorentzian()`` (merged or one at a
        time), or a hand-built dict with the column names.

        Columns (unit) and accepted input keys, first present wins:

        - ``mtr_asym`` (%): ``mtr_asym`` as is; ``mtr_asym_map``,
          ``mtr_asym_35_map`` × 100
        - ``apt_weighted`` (%): ``apt_weighted`` as is; ``aptw_map``,
          ``apt_map`` × 100
        - ``noe_map`` (%): ``noe_map`` as is; ``amplitude_noe`` (Lorentzian
          NOE amplitude, also read from ``CESTResult.lorentzian_fits``) × 100
        - ``wassr_b0`` (ppm): ``wassr_b0``, ``b0_shift_ppm``

        Units: the CSV stores CEST contrasts in **percent**.  cest_mapping
        returns fractions of S0, so its keys are multiplied by 100; the
        legacy column-name keys are assumed to be in percent already and are
        stored unchanged (no double scaling).  ``apt_map`` from
        ``compute_mtr_asym()`` is the asymmetry at its ``target_ppm``
        (3.5 ppm by default).

        Example
        -------
            z   = compute_zspectrum(cest_4d, s0, offsets, mask=brain)
            b0  = correct_b0_wassr(z["z_spectrum"], offsets, mask=brain)
            apt = compute_mtr_asym(b0["z_corrected"], offsets, mask=brain)
            summary.add_cest({**b0, **apt}, roi_mask=tumour,
                             subject_id="sub01", roi_label="tumour")

        Raises ``ValueError`` if none of the accepted keys holds an array.
        """
        source = _merge_nested(_as_mapping(result, "add_cest"),
                               "lorentzian_fits")
        self._add_table(source, _CEST_TABLE, "add_cest", roi_mask, subject_id,
                        session_id, roi_label, extra_cols)

    def add_liver(
        self,
        result,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "liver",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from ``mri_suite.mapping.body.liver_mapping`` (or
        ``pdff_mapping``) output.

        Accepts a ``LiverResult``, a ``PDFFResult``, the dicts returned by
        ``fit_r2star()``, ``estimate_lic()`` and ``compute_pdff_dixon()``
        (merged or one at a time), or a hand-built dict.

        Columns (unit) and accepted input keys, first present wins:

        - ``r2star`` (1/s): ``r2star``, ``r2star_map``
        - ``lic`` (mg/g dry): ``lic``, ``lic_map``
        - ``pdff`` (fraction): ``pdff``, ``pdff_map``

        PDFF is stored as a fraction [0, 1], as both modules return it.
        For a ``LiverResult``, ``steatosis_grade`` and ``iron_grade`` are
        added as extra columns (unless given in ``extra_cols``); for a
        ``PDFFResult`` its ``method`` is added as ``pdff_method``.

        Example
        -------
            r2  = fit_r2star(mge, te_ms, mask=liver)
            # 1.5 T: Wood 2005 is a 1.5 T calibration; TEs alternate in/opposed phase
            lic = estimate_lic(r2["r2star_map"], field_T=1.5, mask=liver)
            ff  = compute_pdff_dixon(mge, te_ms, b0_T=1.5, mask=liver)
            summary.add_liver({**ff, **r2, **lic}, roi_mask=liver,
                              subject_id="sub01", session_id="BL")

        Any subset of columns is accepted; raises ``ValueError`` if none of
        the accepted keys holds an array.
        """
        source = _as_mapping(result, "add_liver")
        auto = {"steatosis_grade": source.get("steatosis_grade"),
                "iron_grade":      source.get("iron_grade")}
        if dataclasses.is_dataclass(result) and isinstance(source.get("method"), str):
            auto["pdff_method"] = source["method"] or None
        extra_cols = _with_auto_extra(extra_cols, auto)
        self._add_table(source, _LIVER_TABLE, "add_liver", roi_mask,
                        subject_id, session_id, roi_label, extra_cols)

    def add_pdff(
        self,
        result,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "liver",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from ``mri_suite.mapping.body.pdff_mapping`` output
        (``PDFFResult`` or plain dict).

        Captures the PDFF maps produced by :func:`fit_pdff_3point`,
        :func:`fit_pdff_multiecho`, :func:`fit_pdff_magnitude_multipeak`,
        :func:`fit_pdff_complex_multipeak` or :func:`fit_pdff_ideal`,
        plus the uncertainty maps from :func:`bootstrap_pdff_ci` and
        :func:`compute_crlb_maps` (merge their dicts in).

        Accepts either:

        * A ``PDFFResult`` object — calls ``.as_dict()`` automatically and
          adds ``pdff_method``, ``t1_corrected`` and ``noise_corrected``
          extra columns.
        * A plain ``dict`` with any subset of the keys below.

        Columns (verbatim keys): ``pdff_map`` (fraction), ``water_map``,
        ``fat_map``, ``r2star_map``, ``field_map_hz``, ``pdff_ci_lower``,
        ``pdff_ci_upper``, ``pdff_ci_width``, ``pdff_crlb``,
        ``r2star_crlb``.  ``pdff_ci_width`` is derived from the CI bounds
        when they are present but the width is not.

        Usage
        -----
            result = fit_pdff_multiecho(echo_data, te_ms=[2.3, 4.6, 6.9])
            result = correct_t1_bias(result, flip_angle_deg=3., tr_ms=6.)
            summary.add_pdff(result, roi_mask=liver_mask,
                             subject_id="sub01", session_id="BL",
                             extra_cols={"b0_T": result.meta.get("b0_T", 3.0)})

        Raises ``ValueError`` if none of the accepted keys holds an array.
        """
        # Unwrap PDFFResult to a plain dict
        if hasattr(result, "as_dict"):
            maps_dict = result.as_dict()
            # Promote fit metadata into extra_cols if not already provided
            if extra_cols is None:
                extra_cols = {}
            if hasattr(result, "method") and "method" not in extra_cols:
                extra_cols = {**extra_cols, "pdff_method": result.method}
            if hasattr(result, "t1_corrected"):
                extra_cols = {**extra_cols,
                              "t1_corrected":   result.t1_corrected,
                              "noise_corrected": result.noise_corrected}
        else:
            maps_dict = _as_mapping(result, "add_pdff")

        values, _ = _resolve(maps_dict, _PDFF_TABLE, "add_pdff")
        if not values:
            _raise_nothing_found(maps_dict, _PDFF_TABLE, "add_pdff")
        if ("pdff_ci_width" not in values and "pdff_ci_lower" in values
                and "pdff_ci_upper" in values):
            values["pdff_ci_width"] = (np.asarray(values["pdff_ci_upper"], float)
                                       - np.asarray(values["pdff_ci_lower"], float))
        self._record(values, roi_mask, subject_id, session_id, roi_label,
                     extra_cols, "add_pdff")

    def add_cardiac(
        self,
        result,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "myocardium",
        extra_cols:  dict | None       = None,
        t1_contrast: str               = "native",
    ) -> None:
        """
        Add a row from ``mri_suite.mapping.body.cardiac_mapping`` output.

        Accepts a ``CardiacResult``, the dicts returned by
        ``fit_molli_t1()``, ``fit_t2star()`` and ``compute_ecv()`` (merged
        or one at a time), or a hand-built dict.

        Columns (unit) and accepted input keys, first present wins:

        - ``t1_native`` (ms): ``t1_native``; ``t1_map`` if
          ``t1_contrast="native"``
        - ``t1_post`` (ms): ``t1_post``; ``t1_map`` if ``t1_contrast="post"``
        - ``t2star_cardiac`` (ms): ``t2star_cardiac``, ``t2star``,
          ``t2star_map``
        - ``r2star_cardiac`` (1/s): ``r2star_cardiac``, ``r2star_map``
        - ``ecv`` (fraction): ``ecv``, ``ecv_map``

        Parameters
        ----------
        result : dict or CardiacResult
        roi_mask, subject_id, session_id, roi_label, extra_cols
            Standard metadata — see add_maps().
        t1_contrast : {"native", "post"}
            Which column a module ``t1_map`` (from ``fit_molli_t1``) is
            stored under.  Default ``"native"``.

        Notes
        -----
        The T1 fitting ``method`` (e.g. "MOLLI") is added as the
        ``t1_method`` extra column when present.

        Example
        -------
            t1  = fit_molli_t1(molli, ti_ms, mask=myo)
            t2s = fit_t2star(mge, te_ms, mask=myo)
            summary.add_cardiac({**t1, **t2s, **compute_ecv(...)},
                                roi_mask=myo, subject_id="sub01")

        Raises ``ValueError`` if none of the accepted keys holds an array.
        """
        if t1_contrast not in ("native", "post"):
            raise ValueError(
                f"add_cardiac(): t1_contrast must be 'native' or 'post', "
                f"got {t1_contrast!r}."
            )
        source = _as_mapping(result, "add_cardiac")
        method = source.get("method")
        extra_cols = _with_auto_extra(
            extra_cols, {"t1_method": method if isinstance(method, str) else None})
        self._add_table(source, _cardiac_table(t1_contrast), "add_cardiac",
                        roi_mask, subject_id, session_id, roi_label, extra_cols)

    def add_tractography(
        self,
        result:      dict,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "bundle",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from ``mri_suite.analysis.tractography`` output.

        Accepts two result shapes:

        1. **Map-based**: ``result`` contains 3-D ``FA`` / ``MD`` arrays;
           statistics are computed inside ``roi_mask`` (e.g. the voxels a
           bundle visits).  Columns: FA, MD.

        2. **Scalar-based**: the dict returned by ``bundle_statistics()``.
           ``roi_mask`` is ignored and ``n_voxels`` is 1.

           Columns and accepted input keys, first present wins:

           - ``fa_bundle``: ``fa_mean``, ``mean_fa``
           - ``md_bundle``: ``md_mean``, ``mean_md``
           - ``length_mm``: ``length_mean``, ``mean_length_mm``
           - ``n_streamlines``: ``n_streamlines``
           - ``total_length_mm``: ``total_length_mm``

           The ``{column}_std`` field is filled from ``fa_std``/``std_fa``,
           ``md_std``/``std_md`` and ``length_std``/``std_length_mm``.

        Example
        -------
            stats = bundle_statistics(streamlines, fa_map, voxel_size)
            summary.add_tractography(stats, subject_id="sub01",
                                     roi_label="CST_left")

        Raises ``ValueError`` if neither shape is recognised.
        """
        source = _as_mapping(result, "add_tractography")
        map_keys = [k for k in ("FA", "MD") if k in source
                    and isinstance(source[k], np.ndarray)
                    and source[k].ndim == 3]
        if map_keys:
            self._record({k: source[k] for k in map_keys}, roi_mask,
                         subject_id, session_id, roi_label, extra_cols,
                         "add_tractography")
            return

        values, _ = _resolve(source, _TRACT_SCALAR_TABLE, "add_tractography",
                             maps=False, scalars=True)
        if not values:
            _raise_nothing_found(
                source, {**_TRACT_MAP_TABLE, **_TRACT_SCALAR_TABLE},
                "add_tractography",
                "FA / MD must be 3-D arrays; the others are scalars from "
                "bundle_statistics().")
        stds, _ = _resolve(source, _TRACT_STD_TABLE, "add_tractography",
                           maps=False, scalars=True)
        self._record(values, None, subject_id, session_id, roi_label,
                     extra_cols, "add_tractography")
        row = self.rows[-1]
        for param, std in stds.items():
            if param in values:
                row[f"{param}_std"] = std

    def add_radiomics(
        self,
        result,
        subject_id:  str         = "",
        session_id:  str         = "",
        roi_label:   str         = "ROI",
        extra_cols:  dict | None = None,
    ) -> None:
        """
        Add a row from ``mri_suite.analysis.radiomics`` output.

        Radiomics features are per-ROI scalars (not 3-D maps), so no spatial
        statistics are computed.  Each feature value is stored directly as the
        ``mean`` column; std/p05/p95 are left blank and ``n_voxels = 1``.

        Supported result shapes:

        * the flat dict from ``RoiRadiomics.compute()`` — keys such as
          ``first_order_mean``, ``glcm_contrast``, ``shape_volume_mm3``,
          ``wavelet_...``;
        * a ``RoiRadiomics`` instance (``compute()`` is called if needed);
        * the dicts from ``first_order_features()``, ``glcm_features()``,
          ``shape_features()``, ``wavelet_features()`` (unprefixed names,
          so prefer ``RoiRadiomics`` when combining groups);
        * ``{"features": {feat_name: float, ...}}``.

        Feature names are written verbatim as column prefixes, e.g.
        ``glcm_contrast_mean``.  Non-numeric values are skipped.

        Example
        -------
            feats = RoiRadiomics(t1_map, lesion_mask, spacing).compute()
            summary.add_radiomics(feats, subject_id="sub01",
                                  roi_label="lesion")

        Raises ``ValueError`` if no numeric feature is found.
        """
        if hasattr(result, "compute") and not isinstance(result, Mapping):
            cached = getattr(result, "_cache", None)
            result = cached if cached is not None else result.compute()
        result = _as_mapping(result, "add_radiomics")

        row = _meta_row(subject_id, session_id, roi_label, extra_cols)

        # Unwrap nested {"features": {...}} if present
        features = result.get("features", result)
        if not isinstance(features, Mapping):
            features = result

        n_recorded = 0
        for feat_name, value in features.items():
            # Skip non-scalar values (arrays, nested dicts, strings, etc.)
            if isinstance(value, (np.ndarray, list, dict, str)) or value is None:
                continue
            try:
                stats = _scalar_stats(float(value))
            except (TypeError, ValueError):
                continue
            for s, v in stats.items():
                row[f"{feat_name}_{s}"] = v
            n_recorded += 1

        if n_recorded == 0:
            raise ValueError(
                "QuantSummary.add_radiomics(): no numeric features found; "
                f"keys present: {sorted(map(str, features))}"
            )
        self.rows.append(row)

    def add_thermometry(
        self,
        result,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
        frame:       int               = -1,
    ) -> None:
        """
        Add a row from ``mri_suite.mapping.thermometry.mri_thermometry`` output.

        Accepts a ``ThermometryResult``, the dicts returned by
        ``compute_prf_temperature()``, ``compute_t1_temperature()``,
        ``apply_referenceless_correction()`` and ``compute_thermal_dose()``
        (merged or one at a time), or a hand-built dict.

        Columns (unit) and accepted input keys, first present wins:

        - ``delta_t`` (degrees_C): ``delta_t``, ``corrected_temperature``,
          ``delta_temperature``
        - ``cem43`` (min): ``cem43``
        - ``t43_s`` (s): ``t43_s``

        A 4-D temperature-change series (x, y, z, t) is summarised at time
        index ``frame`` (default ``-1``, the last frame); the index used is
        recorded in the ``delta_t_frame`` extra column.  For a
        ``ThermometryResult`` the ``method`` and ``b0_T`` fields are added
        as ``thermometry_method`` / ``b0_T`` extra columns.

        Example
        -------
            prf  = compute_prf_temperature(phase, phase_ref, te_s, b0_T)
            dose = compute_thermal_dose(37.0 + prf["delta_temperature"], dt_s)
            summary.add_thermometry({**prf, **dose}, roi_mask=target,
                                    subject_id="sub01")

        Raises ``ValueError`` if none of the accepted keys holds an array.
        """
        source = _as_mapping(result, "add_thermometry")
        values, used = _resolve(source, _THERMO_TABLE, "add_thermometry")
        if not values:
            _raise_nothing_found(source, _THERMO_TABLE, "add_thermometry")
        auto: dict[str, Any] = {}
        if dataclasses.is_dataclass(result):
            auto["thermometry_method"] = source.get("method")
            auto["b0_T"] = source.get("b0_T")
        dt = values.get("delta_t")
        if dt is not None and dt.ndim == 4:
            n_t = dt.shape[3]
            idx = frame % n_t if -n_t <= frame < n_t else None
            if idx is None:
                raise IndexError(
                    f"add_thermometry(): frame={frame} out of range for "
                    f"{used['delta_t']!r} with {n_t} time points."
                )
            values["delta_t"] = dt[..., idx]
            auto["delta_t_frame"] = idx
        extra_cols = _with_auto_extra(extra_cols, auto)
        self._record(values, roi_mask, subject_id, session_id, roi_label,
                     extra_cols, "add_thermometry")

    def add_hp_mri(
        self,
        result,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from ``mri_suite.mapping.hyperpolarized.hyperpolarized_mri`` output.

        Accepts an ``HPResult``, the dict returned by ``fit_kPL()``, or a
        hand-built dict.  Scalars (e.g. from
        ``compute_apparent_exchange_rate()``) are stored as single values
        (``n_voxels = 1``).

        Columns (unit) and accepted input keys, first present wins:

        - ``kPL`` (1/s): ``kPL``, ``kPL_map``
        - ``kPL_std`` (1/s): ``kPL_std``, ``kPL_std_map``
        - ``aer`` (1/s): ``aer``, ``aer_map``, ``AER``
        - ``kPL_r2`` (dimensionless): ``kPL_r2``, ``r2_map``

        For an ``HPResult`` the ``method`` field is added as the
        ``hp_method`` extra column.

        Example
        -------
            fit = fit_kPL(pyr_4d, lac_4d, tr_s=3.0, mask=tumour)
            summary.add_hp_mri(fit, roi_mask=tumour, subject_id="sub01",
                               roi_label="tumour")

        Raises ``ValueError`` if none of the accepted keys is found.
        """
        source = _as_mapping(result, "add_hp_mri")
        if dataclasses.is_dataclass(result):
            extra_cols = _with_auto_extra(extra_cols,
                                          {"hp_method": source.get("method")})
        self._add_table(source, _HP_TABLE, "add_hp_mri", roi_mask, subject_id,
                        session_id, roi_label, extra_cols, scalars=True)

    def add_mrsi(
        self,
        result,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from ``mri_suite.mapping.spectroscopy.mrsi_mapping`` output.

        Accepts the dict returned by ``compute_metabolite_maps()``, an
        ``MRSIResult`` (its ``metabolite_maps`` dict and the
        ``naa_cr_ratio`` / ``cho_cr_ratio`` fields), or a hand-built dict.

        Columns (unit) and accepted input keys, first present wins:

        - ``{M}`` (IU): ``{M}``, ``{M}_map``
        - ``{M}_over_Cr`` (dimensionless): ``{M}_over_Cr``,
          ``{M}_Cr_ratio``; also ``naa_cr_ratio`` / ``cho_cr_ratio`` for
          NAA and Cho

        where M is one of NAA, Cr, Cho, mI, Glx, lactate (the
        ``DEFAULT_PPM_WINDOWS`` metabolites).  Only Cr-referenced ratios
        are recognised; for other references or custom metabolite names use
        ``add_maps()``.

        MRSI differs from single-voxel MRS (``add_mrs``) in that each
        metabolite is a 3-D spatial map, so full ROI statistics are computed.

        Example
        -------
            maps = compute_metabolite_maps(spectra, ppm, mask=brain)
            summary.add_mrsi(maps, roi_mask=tumour, subject_id="sub01",
                             roi_label="tumour")

        Raises ``ValueError`` if none of the accepted keys holds an array.
        """
        source = _merge_nested(_as_mapping(result, "add_mrsi"),
                               "metabolite_maps")
        self._add_table(source, _MRSI_TABLE, "add_mrsi", roi_mask, subject_id,
                        session_id, roi_label, extra_cols)

    def add_longitudinal(
        self,
        result,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from ``mri_suite.analysis.longitudinal`` output.

        Accepts a ``LongitudinalResult``, the dicts returned by
        ``compute_percent_change()``, ``compute_zscore_change()``,
        ``compute_annualised_rate()`` and ``compute_jacobian_determinant()``
        (merged or one at a time), or a hand-built dict.  Maps represent
        voxel-wise change between two time-points; ROI statistics summarise
        the distribution of change within ``roi_mask``.

        Columns (unit) and accepted input keys, first present wins:

        - ``percent_change`` (%): ``percent_change``, ``pct_change``,
          ``pct_change_map``
        - ``abs_change`` (parameter units): ``abs_change``
        - ``zscore``: ``zscore``, ``z_map``
        - ``annualised_rate`` (units/year): ``annualised_rate``,
          ``annual_rate``
        - ``annualised_rate_pct`` (%/year): ``annualised_rate_pct``,
          ``annual_rate_pct``
        - ``jacobian_det``: ``jacobian_det``, ``jacobian``, ``jacobian_map``

        The list returned by ``longitudinal_roi_summary()`` is also accepted:
        it adds **one scalar row per ROI** (``roi`` taken from each entry;
        columns baseline_mean, followup_mean, abs_change, percent_change,
        annualised_rate) and ``roi_mask`` / ``roi_label`` are not used.

        For a ``LongitudinalResult`` a positive ``interval_days`` is added as
        an extra column.

        Example
        -------
            pct = compute_percent_change(t1_bl, t1_fu, mask=brain)
            ann = compute_annualised_rate(t1_bl, t1_fu, interval_days=365)
            summary.add_longitudinal({**pct, **ann}, roi_mask=wm,
                                     subject_id="sub01", session_id="FU1")

        Raises ``ValueError`` if none of the accepted keys is found.
        """
        if isinstance(result, (list, tuple)):
            if roi_mask is not None:
                warnings.warn(
                    "QuantSummary.add_longitudinal(): roi_mask is ignored for "
                    "longitudinal_roi_summary() output.", UserWarning,
                    stacklevel=2,
                )
            if not result:
                raise ValueError(
                    "QuantSummary.add_longitudinal(): empty ROI summary list.")
            for entry in result:
                entry = _as_mapping(entry, "add_longitudinal")
                values, _ = _resolve(entry, _LONG_ROI_TABLE,
                                     "add_longitudinal", maps=False,
                                     scalars=True)
                if not values:
                    _raise_nothing_found(entry, _LONG_ROI_TABLE,
                                         "add_longitudinal")
                self._record(values, None, subject_id, session_id,
                             str(entry.get("roi", roi_label)), extra_cols,
                             "add_longitudinal")
            return

        source = _as_mapping(result, "add_longitudinal")
        if dataclasses.is_dataclass(result):
            interval = source.get("interval_days")
            extra_cols = _with_auto_extra(
                extra_cols,
                {"interval_days": interval if interval else None})
        self._add_table(source, _LONG_TABLE, "add_longitudinal", roi_mask,
                        subject_id, session_id, roi_label, extra_cols)

    def add_phantom_qc(
        self,
        result,
        subject_id:  str         = "",
        session_id:  str         = "",
        roi_label:   str         = "phantom",
        extra_cols:  dict | None = None,
    ) -> None:
        """
        Add a row from ``mri_suite.qc.phantom_qc`` output.

        Phantom QC metrics are whole-phantom scalars (not spatial maps), so
        no ROI mask is accepted.  Each metric is stored directly as the
        ``mean`` column; std/p05/p95 are left blank and ``n_voxels = 1``.

        Accepts the nested dict returned by ``acr_phantom_report()``, a
        ``PhantomQCResult`` (e.g. ``PhantomQCResult.from_report(report)``),
        the dicts from the individual ``measure_*()`` functions and
        ``compare_nist_spheres()``, or a hand-built flat dict.

        Columns (unit) and accepted input keys, first present wins:

        - ``snr``: ``snr``
        - ``piu_percent`` (%): ``piu_percent``
        - ``geometric_accuracy_ratio``: ``geometric_accuracy_ratio``
        - ``measured_diameter_mm`` (mm): ``measured_diameter_mm``
        - ``geometric_max_error_mm`` (mm): ``geometric_max_error_mm``,
          ``max_abs_error_mm`` (``measure_geometric_accuracy``)
        - ``ghost_percent`` (%): ``ghost_percent``
        - ``slice_thickness_mm`` (mm): ``slice_thickness_mm``,
          ``measured_thickness_mm``
        - ``nist_mean_abs_error`` (%): ``nist_mean_abs_error``,
          ``mean_abs_error`` (``compare_nist_spheres``)

        ``overall_passed`` (report / dataclass) is added as an extra column.

        Example
        -------
            report = acr_phantom_report(slice_2d, voxel_size_mm=0.98)
            summary.add_phantom_qc(report, subject_id="scanner_A",
                                   session_id="2024-05-01")

        Raises ``ValueError`` if none of the accepted keys is found.
        """
        source = _as_mapping(result, "add_phantom_qc")
        # acr_phantom_report() nests each metric dict one level down
        flat = {k: v for k, v in source.items() if not isinstance(v, Mapping)}
        for sub in source.values():
            if isinstance(sub, Mapping):
                for k, v in sub.items():
                    flat.setdefault(k, v)
        source = flat
        passed = source.get("overall_passed")
        extra_cols = _with_auto_extra(
            extra_cols,
            {"overall_passed": passed if isinstance(passed, (bool, np.bool_))
             else None})
        self._add_table(source, _PHANTOM_TABLE, "add_phantom_qc", None,
                        subject_id, session_id, roi_label, extra_cols,
                        scalars=True)

    def add_uncertainty(
        self,
        result,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from ``mri_suite.analysis.uncertainty`` output.

        Accepts an ``UncertaintyResult``, the dict returned by
        ``voxelwise_bootstrap_ci()`` (maps), the dicts returned by
        ``bootstrap_parameter_ci()`` / ``monte_carlo_parameter_ci()``
        (scalars, stored with ``n_voxels = 1``), or a hand-built dict.

        Columns (all in the units of the parameter) and accepted input
        keys, first present wins:

        - ``estimate``: ``estimate``, ``estimate_map``
        - ``ci_lower``: ``ci_lower``, ``ci_lower_map``
        - ``ci_upper``: ``ci_upper``, ``ci_upper_map``
        - ``ci_width``: ``ci_width``, ``ci_width_map``

        ``ci_width`` (the primary precision metric) is derived as
        ``ci_upper - ci_lower`` when absent.  ``ci_level``, ``method`` (as ``uq_method``)
        and ``n_iterations`` are added as extra columns when present.  Record
        the underlying parameter name via ``extra_cols``:

            uq = voxelwise_bootstrap_ci(fit_fn, series, x, mask)
            summary.add_uncertainty(uq, roi_mask=wm_mask,
                                    subject_id="sub01", roi_label="NAWM",
                                    extra_cols={"parameter": "t1"})

        Raises ``ValueError`` if none of the accepted keys is found.
        """
        source = _as_mapping(result, "add_uncertainty")
        auto = {"ci_level":     source.get("ci_level"),
                "uq_method":    source.get("method"),
                "n_iterations": source.get("n_iterations")}
        extra_cols = _with_auto_extra(extra_cols, auto)
        values, _ = _resolve(source, _UNCERTAINTY_TABLE, "add_uncertainty",
                             scalars=True)
        if not values:
            _raise_nothing_found(source, _UNCERTAINTY_TABLE, "add_uncertainty")

        # Derive ci_width on the fly when lower and upper are present
        lo, hi = values.get("ci_lower"), values.get("ci_upper")
        if "ci_width" not in values and lo is not None and hi is not None:
            if isinstance(lo, np.ndarray) == isinstance(hi, np.ndarray):
                values["ci_width"] = hi - lo

        self._record(values, roi_mask, subject_id, session_id, roi_label,
                     extra_cols, "add_uncertainty")

    # ── Output ────────────────────────────────────────────────────────────────

    def write(
        self,
        outfile:        str | Path,
        decimal_places: int = 4,
    ) -> Path:
        """
        Write accumulated rows to a CSV file.

        Parameters
        ----------
        outfile : str or Path
            Output path.  Parent directories are created automatically.
        decimal_places : int
            Rounding applied to all float columns.  Default 4.

        Returns
        -------
        Path  Path to the written file.

        Raises
        ------
        RuntimeError  If no rows have been added yet.
        """
        outfile = Path(outfile)
        outfile.parent.mkdir(parents=True, exist_ok=True)

        if not self.rows:
            raise RuntimeError(
                "QuantSummary.write(): no rows to write.  "
                "Call add_maps() / add_t1_t2() / etc. before write()."
            )

        # Union of all column names preserving insertion order
        all_keys: list[str] = []
        seen: set[str] = set()
        for row in self.rows:
            for k in row:
                if k not in seen:
                    all_keys.append(k)
                    seen.add(k)

        fmt = f"{{:.{decimal_places}f}}"

        with open(outfile, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=all_keys, extrasaction="ignore")
            writer.writeheader()
            for row in self.rows:
                formatted: dict[str, Any] = {}
                for k in all_keys:
                    v = row.get(k, "")
                    if isinstance(v, float):
                        formatted[k] = fmt.format(v) if np.isfinite(v) else ""
                    elif isinstance(v, np.floating):
                        formatted[k] = fmt.format(float(v)) if np.isfinite(v) else ""
                    else:
                        formatted[k] = v
                writer.writerow(formatted)

        return outfile

    # ── Reproducibility statistics ────────────────────────────────────────────

    def compute_icc(
        self,
        param: str,
        model: str = "ICC(2,1)",
    ) -> dict:
        """
        Intraclass Correlation Coefficient (ICC) for one parameter across all
        subjects and sessions.

        Implements two-way mixed-effects ICC(2,1) — absolute agreement —
        the standard for imaging test-retest reproducibility (Koo & Li 2016).

        Parameters
        ----------
        param : str
            Parameter name (e.g. "t1", "FA", "cbf", "Kt", "chi_ppm").
            The column ``{param}_mean`` must exist in at least two subjects
            with at least two sessions each.
        model : str
            ICC variant.  Only "ICC(2,1)" is implemented.

        Returns
        -------
        dict with keys:
            'icc'            : float  [0, 1]
            'n_subj'         : int
            'n_sess'         : int
            'interpretation' : str    "poor" / "moderate" / "good" / "excellent"

        Interpretation thresholds (Koo & Li 2016)
        ------------------------------------------
        < 0.50  poor  |  0.50–0.75  moderate  |  0.75–0.90  good  |  ≥ 0.90  excellent
        """
        col = f"{param}_mean"
        by_subject: dict = defaultdict(list)
        for row in self.rows:
            sid = row.get("subject_id", "unknown")
            val = row.get(col, np.nan)
            try:
                val = float(val)
            except (TypeError, ValueError):
                continue
            if np.isfinite(val):
                by_subject[sid].append(val)

        data = {k: v for k, v in by_subject.items() if len(v) >= 2}
        n_subj = len(data)

        if n_subj < 2:
            return {"icc": np.nan, "n_subj": n_subj, "n_sess": 0,
                    "interpretation": "insufficient data"}

        n_sess = min(len(v) for v in data.values())
        Y = np.array([v[:n_sess] for v in data.values()])   # (n, k)

        n, k       = Y.shape
        grand_mean = Y.mean()
        row_means  = Y.mean(axis=1)
        col_means  = Y.mean(axis=0)

        SSR = k * np.sum((row_means - grand_mean) ** 2)
        SSC = n * np.sum((col_means - grand_mean) ** 2)
        SST = np.sum((Y - grand_mean) ** 2)
        SSE = SST - SSR - SSC

        MSR = SSR / (n - 1)
        MSE = SSE / ((n - 1) * (k - 1))
        MSC = SSC / (k - 1)

        denom = MSR + (k - 1) * MSE + (k / n) * (MSC - MSE)
        icc_val = float(np.clip((MSR - MSE) / denom if denom > 0 else 0.0, 0.0, 1.0))

        interp = ("poor" if icc_val < 0.5 else
                  "moderate" if icc_val < 0.75 else
                  "good" if icc_val < 0.9 else
                  "excellent")

        return {"icc": icc_val, "n_subj": n_subj, "n_sess": n_sess,
                "interpretation": interp}

    def compute_cov(
        self,
        subject_id: str,
        param:      str,
    ) -> float:
        """
        Within-subject Coefficient of Variation across repeated sessions.

        CoV (%) = std / mean × 100

        Requires at least two rows with the matching ``subject_id``.

        Parameters
        ----------
        subject_id : str
        param : str
            Parameter name (e.g. "t1", "FA").

        Returns
        -------
        float  CoV in percent, or NaN if fewer than two sessions are found.
        """
        col  = f"{param}_mean"
        vals = [
            float(r[col]) for r in self.rows
            if r.get("subject_id") == subject_id
            and col in r
            and np.isfinite(float(r[col]))
        ]
        if len(vals) < 2:
            return float("nan")
        arr  = np.asarray(vals, dtype=float)
        mean = float(np.mean(arr))
        return float(np.std(arr) / mean * 100.0) if mean != 0 else float("nan")

    # ── Introspection helpers ─────────────────────────────────────────────────

    def _param_names(self) -> list[str]:
        """Return unique parameter base names (column prefixes)."""
        params: list[str] = []
        seen: set[str]    = set()
        for row in self.rows:
            for k in row:
                for suffix in _STATS:
                    if k.endswith(f"_{suffix}"):
                        base = k[: -(len(suffix) + 1)]
                        if base not in seen:
                            params.append(base)
                            seen.add(base)
        return params

    def subjects(self) -> list[str]:
        """Return unique subject IDs in insertion order."""
        seen: list[str] = []
        s: set[str] = set()
        for r in self.rows:
            sid = r.get("subject_id", "")
            if sid not in s:
                seen.append(sid)
                s.add(sid)
        return seen

    def sessions(self, subject_id: str | None = None) -> list[str]:
        """
        Return unique session IDs, optionally filtered by subject.
        """
        seen: list[str] = []
        s: set[str] = set()
        for r in self.rows:
            if subject_id and r.get("subject_id") != subject_id:
                continue
            sess = r.get("session_id", "")
            if sess not in s:
                seen.append(sess)
                s.add(sess)
        return seen

    def filter(
        self,
        subject_id: str | None = None,
        session_id: str | None = None,
        roi_label:  str | None = None,
    ) -> QuantSummary:
        """
        Return a new QuantSummary containing only matching rows.

        Parameters
        ----------
        subject_id, session_id, roi_label : str or None
            Filter criteria.  None means "any".

        Returns
        -------
        QuantSummary  New instance with the filtered subset of rows.
        """
        out = QuantSummary()
        for row in self.rows:
            if subject_id and row.get("subject_id") != subject_id:
                continue
            if session_id and row.get("session_id") != session_id:
                continue
            if roi_label  and row.get("roi") != roi_label:
                continue
            out.rows.append(row)
        return out
