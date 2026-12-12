"""QuantSummary add_* methods for liver, cardiac, tractography, radiomics, thermometry, hyperpolarized, MRSI, longitudinal, phantom QC and uncertainty."""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np

from .clinical_adders import _ClinicalAdders
from .stats import (
    _as_mapping,
    _merge_nested,
    _meta_row,
    _raise_nothing_found,
    _resolve,
    _scalar_stats,
    _with_auto_extra,
)
from .tables import (
    _HP_TABLE,
    _LIVER_TABLE,
    _LONG_ROI_TABLE,
    _LONG_TABLE,
    _MRSI_TABLE,
    _PDFF_TABLE,
    _PHANTOM_TABLE,
    _THERMO_TABLE,
    _TRACT_MAP_TABLE,
    _TRACT_SCALAR_TABLE,
    _TRACT_STD_TABLE,
    _UNCERTAINTY_TABLE,
    _cardiac_table,
)


class _BodyAndAdvancedAdders(_ClinicalAdders):
    """add_* methods for liver, cardiac, tractography, radiomics, thermometry, hyperpolarized, MRSI, longitudinal, phantom QC and uncertainty."""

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
