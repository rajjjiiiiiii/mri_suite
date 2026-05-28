"""
study_summary.py — Unified Study-Level Summary CSV
====================================================
Aggregates per-subject, per-session, per-ROI statistics from any
quantitative MRI module in the suite into a single tidy CSV.

Supports:
  - 3-D parameter maps: T1, T2, DTI, NODDI, ASL, MT, QSM, DSC, B0, B1, DCE
  - Scalar measurements: MRS metabolite concentrations and ratios
  - Graded categorical outputs: ARIA-E grade, ARIA-H grade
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
- All ``add_*`` methods are thin wrappers around the generic ``add_maps()``.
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
from collections import defaultdict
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
    # CEST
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
    "ecv":           "fraction",
    # Tractography (bundle-level scalars)
    "fa_bundle":     "dimensionless",
    "md_bundle":     "mm2/s",
    "length_mm":     "mm",
    "n_streamlines": "count",
    # Thermometry
    "delta_t":       "degrees_C",
    "cem43":         "min",
    "t43_s":         "s",
    # Hyperpolarized MRI
    "kPL":           "1/s",
    "aer":           "dimensionless",
    # MRSI metabolite maps
    "NAA":           "IU",
    "Cr":            "IU",
    "Cho":           "IU",
    "mI":            "IU",
    "Glx":           "IU",
    "NAA_over_Cr":   "dimensionless",
    "Cho_over_Cr":   "dimensionless",
    "mI_over_Cr":    "dimensionless",
    # Longitudinal change
    "percent_change":    "%",
    "zscore":            "dimensionless",
    "annualised_rate":   "units/year",
    "jacobian_det":      "dimensionless",
    # Phantom QC (scalar metrics, n_voxels=1)
    "snr":               "dimensionless",
    "piu_percent":       "%",
    "geometric_accuracy_ratio": "dimensionless",
    "ghost_percent":     "%",
    "nist_mean_abs_error": "%",
    # Uncertainty
    "ci_width":          "same as parameter",
    "ci_lower":          "same as parameter",
    "ci_upper":          "same as parameter",
}

_STATS = ("mean", "median", "std", "p05", "p95", "n_voxels")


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


# ── Main class ───────────────────────────────────────────────────────────────

class QuantSummary:
    """
    Accumulates per-subject quantitative MRI statistics and writes a tidy CSV.

    The class is module-agnostic: any combination of T1/T2 relaxometry, DWI,
    ASL, MT, QSM, DSC, B0, B1, DCE, MRS, or ARIA results can be added to
    the same summary.

    Each ``add_*()`` call appends one row to ``self.rows``.  The CSV is
    written only when ``write()`` is called — no intermediate files are
    created.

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

        This is the lowest-level method — all other ``add_*()`` methods call
        it internally.

        Parameters
        ----------
        maps : dict {param_name: np.ndarray (x,y,z)}
            Parameter maps.  Each array must be the same spatial shape.
        roi_mask : np.ndarray (x,y,z) bool or None
            Boolean mask defining the ROI over which statistics are computed.
            If None, all finite non-zero voxels in each map are used.
        subject_id : str
        session_id : str
        roi_label  : str
        params : list of str or None
            Subset of ``maps`` keys to summarise.  None = all keys.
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

        for param in param_list:
            arr = maps.get(param)
            if arr is None:
                for s in _STATS:
                    row[f"{param}_{s}"] = np.nan
                continue

            arr = np.asarray(arr, dtype=float)
            if roi_mask is not None:
                masked = arr[roi_mask.astype(bool)]
            else:
                masked = arr.ravel()

            stats = _roi_stats(masked.reshape(-1))
            for s, v in stats.items():
                row[f"{param}_{s}"] = v

            if param in effective_units:
                row[f"{param}_units"] = effective_units[param]

        self.rows.append(row)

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
        Add a row from calculate_t1() or calculate_t2() output.

        Automatically applies the quality mask (``t1msk`` or ``t2msk``) if
        no explicit ``roi_mask`` is provided.

        Captured maps: t1, t2, t1std, t2std, mwf, iewf, t1rho, t2rho, t2star.

        Parameters
        ----------
        result : dict
            Return value of calculate_t1() or calculate_t2().
        roi_mask : np.ndarray or None
            Additional spatial ROI mask (e.g. atlas region).
            Combined with the quality mask via logical AND.
        subject_id, session_id, roi_label, extra_cols
            Standard metadata — see add_maps().
        """
        # Combine quality mask with any supplied ROI
        _qm1 = result.get("t1msk")
        _qm2 = result.get("t2msk")
        qmask = np.asarray(_qm1, dtype=bool) if _qm1 is not None else (
                np.asarray(_qm2, dtype=bool) if _qm2 is not None else None)
        if roi_mask is not None and qmask is not None:
            mask = qmask & np.asarray(roi_mask, dtype=bool)
        elif roi_mask is not None:
            mask = np.asarray(roi_mask, dtype=bool)
        else:
            mask = qmask

        candidate_keys = ["t1", "t2", "t1std", "t2std", "mwf", "iewf",
                          "t1rho", "t2rho", "t2star"]
        maps = {k: result[k] for k in candidate_keys if k in result
                and isinstance(result[k], np.ndarray)}

        self.add_maps(maps, mask, subject_id, session_id, roi_label,
                      extra_cols=extra_cols)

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

        Covers: calculate_adc(), calculate_ivim(), calculate_dti(),
        calculate_dki(), calculate_fwe_dti(), calculate_noddi().
        Pass the dict directly — only keys that exist and are numpy arrays
        are summarised.

        Captured maps (where present): MD, FA, AD, RD, adc, K, mk, D,
        D_star, f, ficvf, ODI, fiso, f_free.
        """
        _qm1 = result.get("adc_msk")
        _qm2 = result.get("noddi_msk")
        qmask = np.asarray(_qm1, dtype=bool) if _qm1 is not None else (
                np.asarray(_qm2, dtype=bool) if _qm2 is not None else None)
        if roi_mask is not None and qmask is not None:
            mask = qmask & np.asarray(roi_mask, dtype=bool)
        elif roi_mask is not None:
            mask = np.asarray(roi_mask, dtype=bool)
        else:
            mask = qmask

        candidate_keys = ["MD", "FA", "AD", "RD", "adc", "adc_std",
                          "K", "mk", "D", "D_star", "f",
                          "ficvf", "ODI", "fiso", "f_free"]
        maps = {k: result[k] for k in candidate_keys if k in result
                and isinstance(result[k], np.ndarray)}

        self.add_maps(maps, mask, subject_id, session_id, roi_label,
                      extra_cols=extra_cols)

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
        Add a row from calculate_cbf() output.

        Captured maps: cbf, att.

        The ``cbf_msk`` quality mask is applied automatically.
        """
        _qm = result.get("cbf_msk")
        qmask = np.asarray(_qm, dtype=bool) if _qm is not None else None
        if roi_mask is not None and qmask is not None:
            mask = qmask & np.asarray(roi_mask, dtype=bool)
        elif roi_mask is not None:
            mask = np.asarray(roi_mask, dtype=bool)
        else:
            mask = qmask

        maps = {k: result[k] for k in ("cbf", "att")
                if k in result and isinstance(result[k], np.ndarray)}
        self.add_maps(maps, mask, subject_id, session_id, roi_label,
                      extra_cols=extra_cols)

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
        Add a row from calculate_mtr(), calculate_ihmtr(), or calculate_qmt().

        Captured maps: mtr, ihmtr, F, kf, T2f.
        """
        candidate_keys = ["mtr", "ihmtr", "F", "kf", "T2f"]
        maps = {k: result[k] for k in candidate_keys if k in result
                and isinstance(result[k], np.ndarray)}
        self.add_maps(maps, roi_mask, subject_id, session_id, roi_label,
                      extra_cols=extra_cols)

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
        Add a row from calculate_qsm() output.

        Captured maps: chi_ppm.

        Example ROI labels for neurodegeneration studies: "putamen",
        "globus_pallidus", "substantia_nigra", "red_nucleus", "NAWM".
        """
        maps = {"chi_ppm": result["chi_ppm"]} if "chi_ppm" in result else {}
        self.add_maps(maps, roi_mask, subject_id, session_id, roi_label,
                      extra_cols=extra_cols)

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
        Add a row from calculate_dsc() output.

        Captured maps: cbf, cbv, mtt.
        """
        maps = {k: result[k] for k in ("cbf", "cbv", "mtt")
                if k in result and isinstance(result[k], np.ndarray)}
        self.add_maps(maps, roi_mask, subject_id, session_id, roi_label,
                      extra_cols=extra_cols)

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
        Add a row from dual_echo_gre(), triple_echo_gre(), or epi_based().

        Captured maps: b0_hz.

        Typical use: track B0 homogeneity (std_hz) per ROI across sites.
        """
        maps = {"b0_hz": result["b0_hz"]} if "b0_hz" in result else {}
        self.add_maps(maps, roi_mask, subject_id, session_id, roi_label,
                      extra_cols=extra_cols)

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
        Add a row from double_angle(), afi(), or dream() output.

        Captured maps: b1_ratio, actual_fa_deg.

        Useful for tracking per-site B1 homogeneity (mean_ratio, std_ratio,
        CoV_pct) and for verifying that VFA acquisitions have sufficient B1
        accuracy before T1 fitting.
        """
        maps = {k: result[k] for k in ("b1_ratio", "actual_fa_deg")
                if k in result and isinstance(result[k], np.ndarray)}
        self.add_maps(maps, roi_mask, subject_id, session_id, roi_label,
                      extra_cols=extra_cols)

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
        Add a row from a DCEResult (output of DCE.run()).

        Accepts either a DCEResult object (with ``.maps`` dict) or a plain
        ``{param: array}`` dict.  Captured maps: Kt, ve, kep, vp, ChiSq, R2,
        IAUGCBN, plus any binned IAUGCBN keys.

        This is a drop-in replacement for pydce.summary.StudySummary.add_result()
        with a compatible column schema.
        """
        if hasattr(result, "maps"):
            maps_dict = result.maps
            # Also capture binned IAUGCBN
            for label in getattr(result, "iaugcbn_bin_labels", []):
                if label in maps_dict:
                    pass  # already in maps_dict
        else:
            maps_dict = result

        dce_keys = ["Kt", "ve", "kep", "vp", "ChiSq", "R2", "IAUGCBN"]
        # Include any extra keys that exist in the maps dict
        all_keys = dce_keys + [k for k in maps_dict if k not in dce_keys]
        maps = {k: maps_dict[k] for k in all_keys
                if k in maps_dict and isinstance(maps_dict[k], np.ndarray)}

        self.add_maps(maps, roi_mask, subject_id, session_id, roi_label,
                      extra_cols=extra_cols)

    def add_mrs(
        self,
        result:      dict,
        subject_id:  str         = "",
        session_id:  str         = "",
        roi_label:   str         = "voxel",
        extra_cols:  dict | None = None,
    ) -> None:
        """
        Add a row from fit_mrs_spectrum() output.

        MRS output is per-voxel scalar, not a 3-D map, so spatial ROI
        statistics are not applicable.  Each metabolite concentration and
        ratio is written directly as the ``mean`` value; std/p05/p95 are
        left blank and ``n_voxels = 1``.

        Captured values:
          - concentrations: dict {metabolite_name: float}
          - ratios: dict {ratio_name: float}  e.g. "NAA/Cr"
          - snr: float
          - lw_hz_fitted: float (NAA linewidth)

        Parameters
        ----------
        result : dict
            Return value of fit_mrs_spectrum().
        subject_id, session_id, roi_label, extra_cols : see add_maps().
        """
        row = _meta_row(subject_id, session_id, roi_label, extra_cols)

        # Concentrations dict
        conc = result.get("concentrations", {})
        if isinstance(conc, dict):
            for metabolite, value in conc.items():
                stats = _scalar_stats(value)
                for s, v in stats.items():
                    row[f"conc_{metabolite}_{s}"] = v
                row[f"conc_{metabolite}_units"] = "IU"

        # Ratios dict
        ratios = result.get("ratios", {})
        if isinstance(ratios, dict):
            for ratio_name, value in ratios.items():
                col = ratio_name.replace("/", "_over_")
                stats = _scalar_stats(value)
                for s, v in stats.items():
                    row[f"{col}_{s}"] = v
                row[f"{col}_units"] = "dimensionless"

        # SNR and linewidth
        for key, unit in [("snr", "dimensionless"), ("lw_hz_fitted", "Hz")]:
            if key in result and result[key] is not None:
                stats = _scalar_stats(float(result[key]))
                for s, v in stats.items():
                    row[f"{key}_{s}"] = v
                row[f"{key}_units"] = unit

        self.rows.append(row)

    def add_aria(
        self,
        result,
        subject_id:  str         = "",
        session_id:  str         = "",
        extra_cols:  dict | None = None,
    ) -> None:
        """
        Add a row from an ARIAResult (output of ARIAAnalysis.run()).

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
          - action : str          "CONTINUE" / "CAUTION" / "WITHHOLD" / "DISCONTINUE"
          - change_e / change_h : str   longitudinal change vs baseline

        Parameters
        ----------
        result : ARIAResult or dict
            Output of ARIAAnalysis.run().
        subject_id, session_id, extra_cols : see add_maps().
        """
        row = _meta_row(subject_id, session_id, "ARIA", extra_cols)

        # Support both ARIAResult objects and plain dicts
        if hasattr(result, "aria_e"):
            aria_e   = result.aria_e
            aria_h   = result.aria_h
            action   = result.aria_e.get("action") or result.aria_h.get("action", "")
            change   = getattr(result, "change", {})
        else:
            aria_e   = result.get("aria_e", {})
            aria_h   = result.get("aria_h", {})
            action   = result.get("action", "")
            change   = result.get("change", {})

        row.update({
            "aria_e_grade":           aria_e.get("grade", ""),
            "aria_e_n_lesions":       aria_e.get("n_lesions", 0),
            "aria_e_volume_mm3":      aria_e.get("total_volume_mm3", np.nan),
            "aria_e_max_diameter_mm": aria_e.get("max_diameter_mm", np.nan),
            "aria_h_grade":           aria_h.get("grade", ""),
            "aria_h_n_mh":            aria_h.get("n_microhemorrhages", 0),
            "aria_h_siderosis":       aria_h.get("siderosis_detected", False),
            "action":                 action,
            "aria_e_change":          change.get("new_aria_e", {}).get("n_lesions", np.nan)
                                      if isinstance(change.get("new_aria_e"), dict)
                                      else change.get("new_aria_e", ""),
            "aria_h_change_n_mh":     change.get("new_aria_h", {}).get("n_mh", np.nan)
                                      if isinstance(change.get("new_aria_h"), dict)
                                      else change.get("new_aria_h", ""),
        })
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
        Add a row from fmri_analysis outputs.

        Captured maps: tsnr, alff, falff, reho, r_map, z_map.

        Combine results from compute_tsnr(), compute_alff(), compute_reho(),
        and seed_correlation() into a single merged dict before calling:

            result = {**tsnr_out, **alff_out, **reho_out, **fc_out}
            summary.add_fmri(result, roi_mask=gm_mask,
                             subject_id="sub01", session_id="rest1")
        """
        maps = {k: result[k] for k in ("tsnr", "alff", "falff", "reho", "r_map", "z_map")
                if k in result and isinstance(result[k], np.ndarray)}
        self.add_maps(maps, roi_mask, subject_id, session_id, roi_label,
                      extra_cols=extra_cols)

    def add_cest(
        self,
        result:      dict,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from fit_cest_spectrum() / cest_mapping output.

        Captured maps: mtr_asym, apt_weighted, noe_map, wassr_b0.

        Parameters
        ----------
        result : dict
            Return value of fit_cest_spectrum() or analyse_cest_series().
            Keys expected: ``mtr_asym``, ``apt_weighted``, ``noe_map``,
            ``wassr_b0``.  Any subset is accepted; missing keys are skipped.
        roi_mask, subject_id, session_id, roi_label, extra_cols
            Standard metadata — see add_maps().
        """
        candidate_keys = ["mtr_asym", "apt_weighted", "noe_map", "wassr_b0"]
        maps = {k: result[k] for k in candidate_keys
                if k in result and isinstance(result[k], np.ndarray)}
        self.add_maps(maps, roi_mask, subject_id, session_id, roi_label,
                      extra_cols=extra_cols)

    def add_liver(
        self,
        result:      dict,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "liver",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from liver_mapping output.

        Captured maps: r2star (iron), lic (liver iron concentration),
        pdff (proton density fat fraction).

        Combine results from fit_r2star_liver(), estimate_lic(), and
        fit_pdff() into a single dict before calling:

            result = {**r2star_out, **pdff_out}
            summary.add_liver(result, roi_mask=liver_mask,
                              subject_id="sub01", session_id="BL")

        Parameters
        ----------
        result : dict
            Dict with any combination of ``r2star``, ``lic``, ``pdff`` keys.
        roi_mask, subject_id, session_id, roi_label, extra_cols
            Standard metadata — see add_maps().
        """
        candidate_keys = ["r2star", "lic", "pdff"]
        maps = {k: result[k] for k in candidate_keys
                if k in result and isinstance(result[k], np.ndarray)}
        self.add_maps(maps, roi_mask, subject_id, session_id, roi_label,
                      extra_cols=extra_cols)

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
        Add a row from pdff_mapping output (PDFFResult or plain dict).

        Captures the full set of PDFF maps produced by
        :func:`fit_pdff_3point`, :func:`fit_pdff_multiecho`,
        :func:`fit_pdff_complex_multipeak`, or :func:`fit_pdff_ideal`,
        including optional CI and CRLB uncertainty maps.

        Accepts either:

        * A ``PDFFResult`` object — calls ``.as_dict()`` automatically.
        * A plain ``dict`` with any subset of the expected keys.

        Captured maps:
            ``pdff_map``, ``water_map``, ``fat_map``, ``r2star_map``,
            ``field_map_hz``, ``pdff_ci_lower``, ``pdff_ci_upper``,
            ``pdff_ci_width``, ``pdff_crlb``.

        Usage
        -----
            result = fit_pdff_multiecho(echo_data, te_ms=[2.3, 4.6, 6.9])
            result = correct_t1_bias(result, flip_angle_deg=3., tr_ms=6.)
            summary.add_pdff(result, roi_mask=liver_mask,
                             subject_id="sub01", session_id="BL",
                             extra_cols={"method": result.method,
                                         "b0_T": result.meta.get("b0_T", 3.0)})

        Parameters
        ----------
        result : PDFFResult or dict
            Output of any pdff_mapping fit function.
        roi_mask, subject_id, session_id, roi_label, extra_cols
            Standard metadata — see add_maps().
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
            maps_dict = result

        candidate_keys = [
            "pdff_map", "water_map", "fat_map", "r2star_map",
            "field_map_hz", "pdff_ci_lower", "pdff_ci_upper",
            "pdff_ci_width", "pdff_crlb",
        ]
        maps = {k: maps_dict[k] for k in candidate_keys
                if k in maps_dict and isinstance(maps_dict[k], np.ndarray)}
        self.add_maps(maps, roi_mask, subject_id, session_id, roi_label,
                      extra_cols=extra_cols)

    def add_cardiac(
        self,
        result:      dict,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "myocardium",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from cardiac_mapping output (MOLLI / ShMOLLI / T2*).

        Captured maps: t1_native, t1_post, t2star_cardiac, ecv.

        Parameters
        ----------
        result : dict
            Return value of fit_molli(), fit_shmolli(), fit_t2star(), or
            compute_ecv().  Keys may include ``t1_native``, ``t1_post``,
            ``t2star`` (aliased to ``t2star_cardiac`` automatically),
            ``ecv``.
        roi_mask, subject_id, session_id, roi_label, extra_cols
            Standard metadata — see add_maps().
        """
        # Accept t2star from cardiac module under the canonical cardiac key
        maps: dict[str, np.ndarray] = {}
        for k in ("t1_native", "t1_post", "ecv"):
            if k in result and isinstance(result[k], np.ndarray):
                maps[k] = result[k]
        # t2star may be keyed as "t2star" or "t2star_cardiac"
        for src_key, dst_key in [("t2star_cardiac", "t2star_cardiac"),
                                  ("t2star",         "t2star_cardiac")]:
            if src_key in result and isinstance(result[src_key], np.ndarray):
                maps["t2star_cardiac"] = result[src_key]
                break
        self.add_maps(maps, roi_mask, subject_id, session_id, roi_label,
                      extra_cols=extra_cols)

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
        Add a row from tractography / bundle_statistics output.

        Accepts two result shapes:

        1. **Map-based**: ``result`` contains 3-D FA/MD arrays plus ``roi_mask``
           to extract bundle-level statistics.  Keys: ``FA``, ``MD``.

        2. **Scalar-based**: ``result`` contains pre-computed bundle scalars
           (e.g. from ``bundle_statistics()``).  Keys: ``fa_mean``,
           ``fa_std``, ``md_mean``, ``md_std``, ``length_mean``,
           ``length_std``, ``n_streamlines``.

        In the scalar case ``roi_mask`` is ignored and ``n_voxels`` is set
        to 1.

        Parameters
        ----------
        result : dict
            Output of bundle_statistics() or a merged {FA_map, MD_map} dict.
        roi_mask, subject_id, session_id, roi_label, extra_cols
            Standard metadata — see add_maps().
        """
        # Prefer map-based path when 3-D arrays are present
        map_keys = [k for k in ("FA", "MD") if k in result
                    and isinstance(result[k], np.ndarray)
                    and result[k].ndim == 3]
        if map_keys:
            maps = {k: result[k] for k in map_keys}
            self.add_maps(maps, roi_mask, subject_id, session_id, roi_label,
                          extra_cols=extra_cols)
            return

        # Scalar path — build row directly from bundle_statistics() output
        row = _meta_row(subject_id, session_id, roi_label, extra_cols)
        scalar_map = {
            "fa_bundle":     result.get("fa_mean"),
            "md_bundle":     result.get("md_mean"),
            "length_mm":     result.get("length_mean"),
            "n_streamlines": result.get("n_streamlines"),
        }
        for param, value in scalar_map.items():
            if value is None:
                continue
            stats = _scalar_stats(float(value))
            for s, v in stats.items():
                row[f"{param}_{s}"] = v
            row[f"{param}_units"] = UNITS.get(param, "")
        # Also capture std values when available
        for param, std_key in [("fa_bundle", "fa_std"),
                                ("md_bundle", "md_std"),
                                ("length_mm", "length_std")]:
            if std_key in result and result[std_key] is not None:
                row[f"{param}_std"] = float(result[std_key])
        self.rows.append(row)

    def add_radiomics(
        self,
        result:      dict,
        subject_id:  str         = "",
        session_id:  str         = "",
        roi_label:   str         = "ROI",
        extra_cols:  dict | None = None,
    ) -> None:
        """
        Add a row from RoiRadiomics / radiomic feature extraction output.

        Radiomics features are per-ROI scalars (not 3-D maps), so no spatial
        statistics are computed.  Each feature value is stored directly as the
        ``mean`` column; std/p05/p95 are left blank and ``n_voxels = 1``.

        Supported result shapes:

        * ``{"features": {feat_name: float, ...}}``
        * ``{feat_name: float, ...}``  (flat dict, any non-array values)

        Feature names from ``pyradiomics`` / ``RoiRadiomics`` are written
        verbatim as column prefixes (e.g. ``original_firstorder_Mean``,
        ``original_glcm_Correlation``).

        Parameters
        ----------
        result : dict
            Return value of RoiRadiomics.compute() or a plain feature dict.
        subject_id, session_id, roi_label, extra_cols : see add_maps().
        """
        row = _meta_row(subject_id, session_id, roi_label, extra_cols)

        # Unwrap nested {"features": {...}} if present
        features: dict = result.get("features", result)

        for feat_name, value in features.items():
            # Skip non-scalar values (arrays, nested dicts, etc.)
            if isinstance(value, (np.ndarray, list, dict)):
                continue
            try:
                stats = _scalar_stats(float(value))
            except (TypeError, ValueError):
                continue
            for s, v in stats.items():
                row[f"{feat_name}_{s}"] = v

        self.rows.append(row)

    def add_thermometry(
        self,
        result:      dict,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from MRI thermometry output.

        Captured maps: delta_t (temperature change), cem43 (thermal dose),
        t43_s (time at ≥ 43 °C equivalent).

        Parameters
        ----------
        result : dict
            Return value of prfs_thermometry() or compute_cem43().
            Keys: ``delta_t``, ``cem43``, ``t43_s``.  Any subset accepted.
        roi_mask, subject_id, session_id, roi_label, extra_cols
            Standard metadata — see add_maps().
        """
        candidate_keys = ["delta_t", "cem43", "t43_s"]
        maps = {k: result[k] for k in candidate_keys
                if k in result and isinstance(result[k], np.ndarray)}
        self.add_maps(maps, roi_mask, subject_id, session_id, roi_label,
                      extra_cols=extra_cols)

    def add_mrsi(
        self,
        result:      dict,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from MRSI (MR spectroscopic imaging) output.

        Captured maps: NAA, Cr, Cho, mI, Glx (metabolite concentration maps)
        and NAA_over_Cr, Cho_over_Cr, mI_over_Cr (ratio maps).

        MRSI differs from single-voxel MRS (``add_mrs``) in that each
        metabolite is a 3-D spatial map rather than a scalar, so full ROI
        statistics (mean, median, std, percentiles) are computed.

        Parameters
        ----------
        result : dict
            Return value of fit_mrsi_grid() or fit_mrsi_lcmodel().
            Keys: ``NAA``, ``Cr``, ``Cho``, ``mI``, ``Glx``,
            ``NAA_over_Cr``, ``Cho_over_Cr``, ``mI_over_Cr``.
            Any subset is accepted.
        roi_mask, subject_id, session_id, roi_label, extra_cols
            Standard metadata — see add_maps().
        """
        candidate_keys = ["NAA", "Cr", "Cho", "mI", "Glx",
                          "NAA_over_Cr", "Cho_over_Cr", "mI_over_Cr"]
        maps = {k: result[k] for k in candidate_keys
                if k in result and isinstance(result[k], np.ndarray)}
        self.add_maps(maps, roi_mask, subject_id, session_id, roi_label,
                      extra_cols=extra_cols)

    def add_longitudinal(
        self,
        result:      dict,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from longitudinal change analysis output.

        Captured maps: percent_change, zscore, annualised_rate, jacobian_det.

        Typically the result of compare_longitudinal() or
        compute_annualised_change().  Maps represent voxel-wise change
        between two time-points; ROI statistics summarise the distribution
        of change within the specified mask.

        Parameters
        ----------
        result : dict
            Return value of compare_longitudinal() or
            compute_annualised_change().  Keys: ``percent_change``,
            ``zscore``, ``annualised_rate``, ``jacobian_det``.
            Any subset accepted.
        roi_mask, subject_id, session_id, roi_label, extra_cols
            Standard metadata — see add_maps().
        """
        candidate_keys = ["percent_change", "zscore",
                          "annualised_rate", "jacobian_det"]
        maps = {k: result[k] for k in candidate_keys
                if k in result and isinstance(result[k], np.ndarray)}
        self.add_maps(maps, roi_mask, subject_id, session_id, roi_label,
                      extra_cols=extra_cols)

    def add_phantom_qc(
        self,
        result:      dict,
        subject_id:  str         = "",
        session_id:  str         = "",
        roi_label:   str         = "phantom",
        extra_cols:  dict | None = None,
    ) -> None:
        """
        Add a row from phantom QC output.

        Phantom QC metrics are whole-phantom scalars (not spatial maps), so
        no ROI mask is accepted.  Each metric is stored directly as the
        ``mean`` column; std/p05/p95 are left blank and ``n_voxels = 1``.

        Captured scalars: snr, piu_percent, geometric_accuracy_ratio,
        ghost_percent, nist_mean_abs_error.

        Parameters
        ----------
        result : dict
            Return value of PhantomQC.run() or analyse_acr_phantom().
            Expected keys: ``snr``, ``piu_percent``,
            ``geometric_accuracy_ratio``, ``ghost_percent``,
            ``nist_mean_abs_error``.  Any subset accepted.
        subject_id, session_id, roi_label, extra_cols : see add_maps().
        """
        row = _meta_row(subject_id, session_id, roi_label, extra_cols)

        scalar_keys = ["snr", "piu_percent", "geometric_accuracy_ratio",
                       "ghost_percent", "nist_mean_abs_error"]
        for param in scalar_keys:
            value = result.get(param)
            if value is None:
                continue
            try:
                stats = _scalar_stats(float(value))
            except (TypeError, ValueError):
                continue
            for s, v in stats.items():
                row[f"{param}_{s}"] = v
            row[f"{param}_units"] = UNITS.get(param, "")

        self.rows.append(row)

    def add_uncertainty(
        self,
        result:      dict,
        roi_mask:    np.ndarray | None = None,
        subject_id:  str               = "",
        session_id:  str               = "",
        roi_label:   str               = "ROI",
        extra_cols:  dict | None       = None,
    ) -> None:
        """
        Add a row from uncertainty quantification output.

        Captured maps: ci_width, ci_lower, ci_upper (confidence interval
        maps from bootstrap or Bayesian posterior sampling).

        All three maps are recorded; ci_width = ci_upper - ci_lower is the
        primary metric for tracking estimation precision across subjects and
        sites.  ``roi_mask`` restricts statistics to the region of interest.

        The underlying parameter name is recorded via ``extra_cols`` if known:

            summary.add_uncertainty(
                result=uq_out,
                roi_mask=wm_mask,
                subject_id="sub01",
                session_id="BL",
                roi_label="NAWM",
                extra_cols={"parameter": "t1", "confidence_level": 0.95},
            )

        Parameters
        ----------
        result : dict
            Return value of bootstrap_ci() or bayesian_posterior_ci().
            Keys: ``ci_lower``, ``ci_upper``, ``ci_width``.
            ``ci_width`` is computed automatically if absent.
        roi_mask, subject_id, session_id, roi_label, extra_cols
            Standard metadata — see add_maps().
        """
        maps: dict[str, np.ndarray] = {}

        for k in ("ci_lower", "ci_upper", "ci_width"):
            if k in result and isinstance(result[k], np.ndarray):
                maps[k] = result[k]

        # Derive ci_width on the fly when lower and upper are present
        if "ci_width" not in maps and "ci_lower" in maps and "ci_upper" in maps:
            maps["ci_width"] = maps["ci_upper"] - maps["ci_lower"]

        self.add_maps(maps, roi_mask, subject_id, session_id, roi_label,
                      extra_cols=extra_cols)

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
