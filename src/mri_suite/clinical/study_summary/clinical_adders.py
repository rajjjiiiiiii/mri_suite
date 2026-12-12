"""QuantSummary add_* methods for relaxometry, diffusion, perfusion, field maps, DCE, MRS, ARIA, fMRI and CEST."""

from __future__ import annotations

import numpy as np

from .base import _SummaryBase
from .stats import (
    _as_mapping,
    _merge_nested,
    _meta_row,
    _quality_roi,
    _raise_nothing_found,
    _resolve,
    _scalar_stats,
)
from .tables import (
    _ASL_TABLE,
    _B0_TABLE,
    _B1_TABLE,
    _CEST_TABLE,
    _DSC_TABLE,
    _DWI_FLAG_KEYS,
    _DWI_TABLE,
    _FMRI_TABLE,
    _MT_TABLE,
    _QSM_TABLE,
    _T1T2_TABLE,
    _identity_table,
)


class _ClinicalAdders(_SummaryBase):
    """add_* methods for relaxometry, diffusion, perfusion, field maps, DCE, MRS, ARIA, fMRI and CEST."""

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
