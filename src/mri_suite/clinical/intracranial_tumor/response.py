"""Response assessment and reporting: pseudoprogression, RANO, growth kinetics and the response summary."""

from __future__ import annotations

import csv
import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

from .constants import PSEUDOPROG_THRESHOLDS, RANO_MEASURABLE_MIN_MM, RANO_THRESHOLDS
from .masks import TumorMasks
from .measures import _pct_change

logger = logging.getLogger(__name__)


def classify_pseudoprogression(
    rcbv_et:   float | None = None,
    adc_et_mm2s: float | None = None,
    kt_et:     float | None = None,
    vol_change_pct: float | None = None,
    weeks_post_rt:  float | None = None,
) -> dict:
    """
    Rule-based pseudoprogression (PsP) vs true progression (TP) classifier.

    Applies published thresholds independently to each available biomarker
    and combines them by majority vote.  Any biomarker can be omitted
    (``None``) without affecting the others.

    Parameters
    ----------
    rcbv_et : float or None
        Relative CBV (normalised to contralateral NAWM) in the ET region.
    adc_et_mm2s : float or None
        Mean ADC in the ET region (mm²/s).
    kt_et : float or None
        Mean Ktrans in the ET region (min⁻¹).
    vol_change_pct : float or None
        Percentage change in ET volume from the prior timepoint.
        Positive = growth, negative = shrinkage.
    weeks_post_rt : float or None
        Weeks since completion of radiation therapy.  Pseudoprogression
        is most common in the first 12 weeks post-RT.

    Returns
    -------
    dict with keys:
        'classification' : str   'PsP', 'TP', 'Equivocal', or 'Insufficient_data'
        'confidence'     : str   'high', 'moderate', 'low'
        'votes_psp'      : int   Number of biomarkers favouring PsP
        'votes_tp'       : int   Number of biomarkers favouring TP
        'biomarker_calls': dict  Per-biomarker individual classification
        'rationale'      : list  Plain-English rationale lines
    """
    thr = PSEUDOPROG_THRESHOLDS
    calls: dict[str, str] = {}
    rationale: list[str] = []

    # rCBV
    if rcbv_et is not None:
        if rcbv_et < thr["rCBV_pseudoprog_max"]:
            calls["rCBV"] = "PsP"
            rationale.append(
                f"rCBV={rcbv_et:.2f} < {thr['rCBV_pseudoprog_max']:.2f} "
                f"(Mangla/Young threshold) → PsP"
            )
        elif rcbv_et >= thr["rCBV_true_prog_min"]:
            calls["rCBV"] = "TP"
            rationale.append(
                f"rCBV={rcbv_et:.2f} ≥ {thr['rCBV_true_prog_min']:.2f} → TP"
            )
        else:
            calls["rCBV"] = "Equivocal"
            rationale.append(f"rCBV={rcbv_et:.2f}: equivocal zone")

    # ADC
    if adc_et_mm2s is not None:
        if adc_et_mm2s >= thr["ADC_pseudoprog_min"]:
            calls["ADC"] = "PsP"
            rationale.append(
                f"ADC={adc_et_mm2s*1e3:.3f}×10⁻³ ≥ {thr['ADC_pseudoprog_min']*1e3:.3f} "
                f"(Asao threshold) → PsP"
            )
        elif adc_et_mm2s <= thr["ADC_true_prog_max"]:
            calls["ADC"] = "TP"
            rationale.append(
                f"ADC={adc_et_mm2s*1e3:.3f}×10⁻³ ≤ {thr['ADC_true_prog_max']*1e3:.3f} → TP"
            )
        else:
            calls["ADC"] = "Equivocal"
            rationale.append(f"ADC={adc_et_mm2s*1e3:.3f}×10⁻³: equivocal zone")

    # Ktrans (less validated — treated as supportive only)
    if kt_et is not None:
        if kt_et <= thr["Kt_pseudoprog_max"]:
            calls["Kt"] = "PsP"
            rationale.append(
                f"Ktrans={kt_et:.3f} ≤ {thr['Kt_pseudoprog_max']:.3f} → PsP (supportive)"
            )
        elif kt_et >= thr["Kt_true_prog_min"]:
            calls["Kt"] = "TP"
            rationale.append(
                f"Ktrans={kt_et:.3f} ≥ {thr['Kt_true_prog_min']:.3f} → TP (supportive)"
            )
        else:
            calls["Kt"] = "Equivocal"

    # Early volume change (6–8 weeks post-RT)
    if vol_change_pct is not None and weeks_post_rt is not None and weeks_post_rt <= 12:
        if vol_change_pct <= thr["early_vol_psp_max"] * 100:
            calls["vol_change"] = "PsP"
            rationale.append(
                f"Volume change={vol_change_pct:.1f}% at {weeks_post_rt:.0f} wks "
                f"(within PsP window <12 wks) → PsP"
            )
        elif vol_change_pct > thr["early_vol_psp_max"] * 100:
            calls["vol_change"] = "TP"
            rationale.append(
                f"Volume change={vol_change_pct:.1f}% at {weeks_post_rt:.0f} wks → TP"
            )

    if not calls:
        return {
            "classification":  "Insufficient_data",
            "confidence":      "low",
            "votes_psp":       0,
            "votes_tp":        0,
            "biomarker_calls": calls,
            "rationale":       ["No biomarkers supplied."],
        }

    votes_psp = sum(1 for v in calls.values() if v == "PsP")
    votes_tp  = sum(1 for v in calls.values() if v == "TP")
    n         = len(calls)

    if votes_psp > votes_tp and votes_psp >= (n + 1) // 2:
        classification = "PsP"
        confidence = "high" if votes_psp == n else "moderate"
    elif votes_tp > votes_psp and votes_tp >= (n + 1) // 2:
        classification = "TP"
        confidence = "high" if votes_tp == n else "moderate"
    else:
        classification = "Equivocal"
        confidence = "low"

    return {
        "classification":  classification,
        "confidence":      confidence,
        "votes_psp":       votes_psp,
        "votes_tp":        votes_tp,
        "biomarker_calls": calls,
        "rationale":       rationale,
    }

# ============================================================================
# RANOAssessor
# ============================================================================

class RANOAssessor:
    """
    RANO / RANO-BM response assessment for longitudinal tumour studies.

    Supports three criteria sets:
      * ``'RANO2010'``   — Updated RANO for high-grade glioma (Wen 2010).
                           Uses bi-dimensional product of the T1ce lesion.
      * ``'RANO_BM'``    — Brain metastases criteria (Lin 2015).
                           Uses the sum of longest diameters (RECIST-like).
      * ``'VOLUMETRIC'`` — 3-D volumetric adaptation (Ellingson 2017).
                           More reproducible than bi-dimensional.

    CR additionally requires ``off_steroids=True`` and a clinically stable
    patient.  Baselines below the 10 mm measurable-disease threshold are
    reported as ``'NonMeasurable'`` instead of PR/PD.

    Parameters
    ----------
    subject_id : str
    criteria   : str   One of 'RANO2010', 'RANO_BM', 'VOLUMETRIC'.
    baseline_tp : str   Label of the baseline timepoint.
    """

    def __init__(
        self,
        subject_id:   str = "sub",
        criteria:     str = "RANO2010",
        baseline_tp:  str = "BL",
    ) -> None:
        if criteria not in RANO_THRESHOLDS:
            raise ValueError(
                f"Unknown criteria '{criteria}'. "
                f"Choose from: {list(RANO_THRESHOLDS)}"
            )
        self.subject_id  = subject_id
        self.criteria    = criteria
        self.baseline_tp = baseline_tp
        self._thr        = RANO_THRESHOLDS[criteria]
        self._timepoints: list[dict] = []

    # ── data entry ────────────────────────────────────────────────────────

    def add_timepoint(
        self,
        timepoint_id:       str,
        et_volume_mm3:      float | None = None,
        nonenhancing_mm3:   float | None = None,
        bidim_product_mm2:  float | None = None,
        new_lesions:        bool = False,
        steroids_stable:    bool = True,
        clinically_stable:  bool = True,
        notes:              str = "",
        sum_longest_diam_mm: float | None = None,
        min_perp_diam_mm:   float | None = None,
        off_steroids:       bool = False,
    ) -> None:
        """
        Record a tumour measurement at one timepoint.

        For RANO2010/RANO_BM: supply ``bidim_product_mm2`` (the product of
        longest × perpendicular diameters in mm²).  For VOLUMETRIC, supply
        ``et_volume_mm3``.  Both can be provided.

        Parameters
        ----------
        timepoint_id       : str    e.g. 'BL', 'W8', 'W16', 'W24'.
        et_volume_mm3      : float  ET volume (mm³) for volumetric criteria.
        nonenhancing_mm3   : float  Non-enhancing FLAIR lesion (LGG only).
        bidim_product_mm2  : float  Longest × perpendicular diameter (mm²).
        new_lesions        : bool   Any new lesions detected → auto PD.
        steroids_stable    : bool   Steroid dose stable or decreasing.
        clinically_stable  : bool   No clinical deterioration.
        notes              : str
        sum_longest_diam_mm: float  Sum of longest diameters (mm); the
                                    RANO-BM metric.
        min_perp_diam_mm   : float  Smaller of the two perpendicular
                                    diameters (mm), used to check that the
                                    baseline lesion is measurable (≥ 10 mm).
        off_steroids       : bool   Off corticosteroids (or physiologic
                                    dose only); required for CR.
        """
        self._timepoints.append({
            "timepoint_id":      timepoint_id,
            "et_volume_mm3":     et_volume_mm3,
            "nonenhancing_mm3":  nonenhancing_mm3,
            "bidim_product_mm2": bidim_product_mm2,
            "new_lesions":       new_lesions,
            "steroids_stable":   steroids_stable,
            "clinically_stable": clinically_stable,
            "notes":             notes,
            "sum_longest_diam_mm": sum_longest_diam_mm,
            "min_perp_diam_mm":  min_perp_diam_mm,
            "off_steroids":      off_steroids,
        })
        logger.info(
            f"[RANO] {self.subject_id} {timepoint_id}: "
            f"vol={et_volume_mm3} mm³  bidim={bidim_product_mm2} mm²"
        )

    def add_from_masks(
        self,
        masks:       TumorMasks,
        timepoint_id: str,
        **kwargs,
    ) -> None:
        """
        Convenience wrapper: extract measurements directly from a TumorMasks
        object and call ``add_timepoint``.

        Parameters
        ----------
        masks        : TumorMasks
        timepoint_id : str
        **kwargs     : Passed to ``add_timepoint`` (new_lesions, steroids_stable …)
        """
        ld, pd = masks.bidim_diameters_mm("ET")
        kwargs.setdefault("sum_longest_diam_mm", masks.longest_diameter_mm("ET"))
        kwargs.setdefault("min_perp_diam_mm", min(ld, pd))
        self.add_timepoint(
            timepoint_id      = timepoint_id,
            et_volume_mm3     = masks.volume_mm3("ET"),
            nonenhancing_mm3  = masks.volume_mm3("PTOE"),
            bidim_product_mm2 = ld * pd,
            **kwargs,
        )

    # ── response assessment ───────────────────────────────────────────────

    def _get_baseline(self) -> dict | None:
        for tp in self._timepoints:
            if tp["timepoint_id"] == self.baseline_tp:
                return tp
        return None

    def _nadir(self, metric: str) -> float | None:
        """Smallest observed metric value (best response) since baseline."""
        values = [tp[metric] for tp in self._timepoints if tp[metric] is not None]
        return float(min(values)) if values else None

    def _classify(
        self,
        current:   float,
        baseline:  float,
        nadir:     float,
        new_lesions: bool,
        off_steroids: bool,
        clinically_stable: bool = True,
        thresholds: dict | None = None,
    ) -> str:
        """Apply RANO threshold rules and return CR/PR/SD/PD."""
        thr = thresholds or self._thr
        if new_lesions:
            return "PD"

        # Percent change from nadir (for PR/SD/PD per RANO — compared to nadir)
        pct_from_baseline = _pct_change(current, baseline)
        pct_from_nadir    = _pct_change(current, nadir)

        # CR: complete disappearance, off steroids, clinically stable
        if current <= 0.0 and off_steroids and clinically_stable:
            return "CR"

        if pct_from_nadir >= thr["PD"]["change_pct"]:
            return "PD"

        if pct_from_baseline <= thr["PR"]["change_pct"]:
            return "PR"

        return "SD"

    def assess(self) -> list[dict]:
        """
        Assess response at each non-baseline timepoint.

        Returns
        -------
        list of dicts, one per non-baseline timepoint:
            timepoint_id, response (CR/PR/SD/PD),
            pct_change_from_baseline, pct_change_from_nadir,
            et_volume_mm3, bidim_product_mm2, new_lesions, notes.
        """
        baseline = self._get_baseline()
        if baseline is None:
            warnings.warn(
                f"RANOAssessor: no baseline timepoint '{self.baseline_tp}' found. "
                "Add it first with add_timepoint().",
                UserWarning, stacklevel=2,
            )
            return []

        # Choose the primary metric based on criteria
        thr = self._thr
        if self.criteria == "VOLUMETRIC":
            metric = "et_volume_mm3"
        elif self.criteria == "RANO_BM":
            # Lin 2015: thresholds apply to the sum of longest diameters
            metric = "sum_longest_diam_mm"
        else:
            metric = "bidim_product_mm2"
            if baseline.get(metric) is None and baseline.get("et_volume_mm3") is not None:
                # Volume fallback must use the volumetric thresholds
                warnings.warn(
                    "RANOAssessor: no bi-dimensional product at baseline; "
                    "falling back to ET volume with VOLUMETRIC thresholds "
                    "(−65% / +40%).",
                    UserWarning, stacklevel=2,
                )
                metric = "et_volume_mm3"
                thr = RANO_THRESHOLDS["VOLUMETRIC"]

        # Measurable-disease check at baseline (RANO 2010 / RANO-BM)
        measurable = True
        if self.criteria == "RANO2010" and metric == "bidim_product_mm2":
            mpd = baseline.get("min_perp_diam_mm")
            if mpd is not None and mpd < RANO_MEASURABLE_MIN_MM:
                measurable = False
        elif self.criteria == "RANO_BM":
            sld = baseline.get("sum_longest_diam_mm")
            if sld is not None and sld < RANO_MEASURABLE_MIN_MM:
                measurable = False
        if not measurable:
            warnings.warn(
                "RANOAssessor: baseline lesion is below the 10 mm "
                "measurable-disease threshold; percentage-based PR/PD "
                "is not assessed (only new lesions → PD and complete "
                "response → CR).",
                UserWarning, stacklevel=2,
            )

        baseline_val = baseline.get(metric)
        if baseline_val is None or baseline_val == 0:
            warnings.warn(
                f"RANOAssessor: baseline {metric} is None or 0. "
                "Cannot compute percent change.",
                UserWarning, stacklevel=2,
            )
            return []

        results = []
        running_nadir = baseline_val

        for tp in self._timepoints:
            if tp["timepoint_id"] == self.baseline_tp:
                continue
            current_val = tp.get(metric)
            if current_val is None:
                results.append({
                    "timepoint_id":              tp["timepoint_id"],
                    "response":                  "Unknown",
                    "pct_change_from_baseline":  None,
                    "pct_change_from_nadir":     None,
                    "et_volume_mm3":             tp.get("et_volume_mm3"),
                    "bidim_product_mm2":         tp.get("bidim_product_mm2"),
                    "new_lesions":               tp["new_lesions"],
                    "criteria":                  self.criteria,
                    "notes":                     tp["notes"],
                })
                continue

            running_nadir = min(running_nadir, current_val)
            pct_bl = _pct_change(current_val, baseline_val)
            pct_nd = _pct_change(current_val, running_nadir)

            response = self._classify(
                current_val, baseline_val, running_nadir,
                tp["new_lesions"], tp.get("off_steroids", False),
                tp["clinically_stable"], thr,
            )
            if not measurable and response in ("PR", "PD") and not tp["new_lesions"]:
                response = "NonMeasurable"

            results.append({
                "subject_id":                self.subject_id,
                "timepoint_id":              tp["timepoint_id"],
                "response":                  response,
                "pct_change_from_baseline":  round(pct_bl, 1),
                "pct_change_from_nadir":     round(pct_nd, 1),
                "et_volume_mm3":             tp.get("et_volume_mm3"),
                "bidim_product_mm2":         tp.get("bidim_product_mm2"),
                "new_lesions":               tp["new_lesions"],
                "steroids_stable":           tp["steroids_stable"],
                "clinically_stable":         tp["clinically_stable"],
                "criteria":                  self.criteria,
                "metric":                    metric,
                "measurable_baseline":       measurable,
                "notes":                     tp["notes"],
            })

        return results

    def best_response(self) -> str:
        """Return the best response classification across all timepoints."""
        order = {"CR": 0, "PR": 1, "SD": 2, "NonMeasurable": 3, "PD": 4,
                 "Unknown": 5}
        results = self.assess()
        if not results:
            return "Unknown"
        return min((r["response"] for r in results), key=lambda x: order.get(x, 5))

    def save_csv(self, outfile: str) -> str:
        """Write the response table to CSV."""
        rows = self.assess()
        if not rows:
            return outfile
        Path(outfile).parent.mkdir(parents=True, exist_ok=True)
        with open(outfile, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return outfile

    def __repr__(self) -> str:
        n_tp = len(self._timepoints)
        br   = self.best_response() if n_tp > 1 else "N/A"
        return (
            f"RANOAssessor(subject={self.subject_id!r}, criteria={self.criteria!r}, "
            f"n_timepoints={n_tp}, best_response={br!r})"
        )

# ============================================================================
# TumorGrowthKinetics
# ============================================================================

class TumorGrowthKinetics:
    """
    Longitudinal tumour growth modelling.

    Fits an exponential growth/decay model to serial ET volumes to estimate:
      * TGKR — tumour growth kinetics rate (mm³/day, net growth rate)
      * VDT  — volumetric doubling time (days)
      * k    — exponential growth constant (day⁻¹), negative = shrinkage
      * Treatment response onset — first timepoint with significant shrinkage

    Also computes non-parametric metrics:
      * Early volume change (EVC): % change at the first post-treatment scan
      * Best overall volume change

    Model
    -----
    V(t) = V0 × exp(k × t)

    where t is days from baseline and k is estimated by log-linear regression.
    VDT = ln(2) / k (defined only when k > 0, i.e. growing tumour).

    Parameters
    ----------
    subject_id : str
    """

    def __init__(self, subject_id: str = "sub") -> None:
        self.subject_id  = subject_id
        self._data: list[dict] = []   # list of {days, volume_mm3, timepoint_id}

    def add_timepoint(
        self,
        timepoint_id: str,
        volume_mm3:   float,
        days:         float,
    ) -> None:
        """
        Record a tumour volume measurement.

        Parameters
        ----------
        timepoint_id : str    e.g. 'BL', 'W6', 'W12', 'W24'.
        volume_mm3   : float  ET (or WT) volume in mm³.
        days         : float  Days from treatment start (or from baseline).
        """
        self._data.append({
            "timepoint_id": timepoint_id,
            "volume_mm3":   float(volume_mm3),
            "days":         float(days),
        })
        self._data.sort(key=lambda x: x["days"])

    def fit(self) -> dict:
        """
        Fit exponential growth model and return kinetics parameters.

        Returns
        -------
        dict with keys:
            k_per_day       : float   Growth rate constant (day⁻¹)
            VDT_days        : float   Volumetric doubling time (NaN if k ≤ 0)
            TGKR_mm3_day    : float   Tumour growth kinetics rate (mm³/day)
            V0_mm3          : float   Fitted baseline volume (mm³)
            r_squared       : float   Fit quality
            early_vol_change_pct : float  % change at first post-BL timepoint
            best_vol_change_pct  : float  Best (most negative) % change
            n_timepoints    : int
        """
        if len(self._data) < 2:
            warnings.warn(
                "TumorGrowthKinetics.fit: ≥2 timepoints required.",
                UserWarning, stacklevel=2,
            )
            return {"n_timepoints": len(self._data)}

        times = np.array([d["days"] for d in self._data])
        vols  = np.array([d["volume_mm3"] for d in self._data])

        # Protect against zero/negative volumes
        vols_safe = np.maximum(vols, 0.1)
        log_v     = np.log(vols_safe)

        # Log-linear regression: log(V) = log(V0) + k*t
        if len(times) >= 2:
            slope, intercept, r, _, _ = scipy_stats.linregress(times, log_v)
        else:
            slope, intercept, r = 0.0, float(log_v[0]), 0.0

        k     = float(slope)
        V0    = float(np.exp(intercept))
        r2    = float(r ** 2)
        TGKR  = k * V0   # mm³/day at t=0

        VDT = float(np.log(2) / k) if k > 1e-6 else float("nan")

        # Non-parametric metrics
        v0_actual = vols[0]
        early_chg = (vols[1] - v0_actual) / (abs(v0_actual) + 1e-9) * 100.0 if len(vols) > 1 else float("nan")
        best_chg  = float(min((v - v0_actual) / (abs(v0_actual) + 1e-9) * 100.0 for v in vols[1:]) if len(vols) > 1 else float("nan"))

        return {
            "subject_id":           self.subject_id,
            "k_per_day":            round(k, 6),
            "VDT_days":             round(VDT, 1) if np.isfinite(VDT) else float("nan"),
            "TGKR_mm3_day":         round(TGKR, 2),
            "V0_mm3":               round(V0, 1),
            "r_squared":            round(r2, 4),
            "early_vol_change_pct": round(float(early_chg), 1),
            "best_vol_change_pct":  round(best_chg, 1),
            "n_timepoints":         len(self._data),
        }

    def predict(self, days: float) -> float:
        """
        Predict tumour volume at a future timepoint using the fitted model.

        Parameters
        ----------
        days : float  Days from baseline.

        Returns
        -------
        float  Predicted volume in mm³.
        """
        params = self.fit()
        return float(params["V0_mm3"] * np.exp(params["k_per_day"] * days))

    def __repr__(self) -> str:
        n = len(self._data)
        return (
            f"TumorGrowthKinetics(subject={self.subject_id!r}, "
            f"n_timepoints={n})"
        )

# ============================================================================
# TumorResponseSummary
# ============================================================================

class TumorResponseSummary:
    """
    Multi-parametric, multi-timepoint response summary for a single subject.

    Aggregates:
      * Volumetric data (TumorMasks at each timepoint)
      * Histogram data (TumorHistogram rows)
      * RANO response (RANOAssessor)
      * Growth kinetics (TumorGrowthKinetics)
      * Pseudoprogression call (classify_pseudoprogression)

    Produces a flat per-timepoint CSV suitable for merging into a
    cohort-level table.

    Parameters
    ----------
    subject_id  : str
    session_ids : list of str   Ordered list of session labels.
    """

    def __init__(
        self,
        subject_id:  str,
        session_ids: list[str] | None = None,
    ) -> None:
        self.subject_id  = subject_id
        self.session_ids = session_ids or []
        self._rows: list[dict] = []

    def add_timepoint(
        self,
        timepoint_id:    str,
        days_from_bl:    float,
        masks:           TumorMasks | None = None,
        histogram_rows:  list[dict] | None = None,
        rano_response:   str | None = None,
        psp_result:      dict | None = None,
        extra:           dict | None = None,
    ) -> None:
        """
        Add all data for one imaging timepoint.

        Parameters
        ----------
        timepoint_id   : str
        days_from_bl   : float    Days from baseline.
        masks          : TumorMasks or None
        histogram_rows : list of dicts from TumorHistogram.compute()
        rano_response  : str or None  'CR', 'PR', 'SD', 'PD'
        psp_result     : dict from classify_pseudoprogression() or None
        extra          : dict   Any additional key-value pairs.
        """
        row: dict[str, Any] = {
            "subject_id":    self.subject_id,
            "timepoint_id":  timepoint_id,
            "days_from_bl":  days_from_bl,
        }

        if masks is not None:
            row.update(masks.summary())

        if rano_response is not None:
            row["rano_response"] = rano_response

        if psp_result is not None:
            row["psp_classification"] = psp_result.get("classification")
            row["psp_confidence"]     = psp_result.get("confidence")
            row["psp_votes_psp"]      = psp_result.get("votes_psp")
            row["psp_votes_tp"]       = psp_result.get("votes_tp")

        # Flatten histogram rows: pivot by (region, stat) → one column each
        if histogram_rows:
            for hrow in histogram_rows:
                region = hrow.get("region", "")
                param  = hrow.get("param", "")
                prefix = f"{param}_{region}"
                for k, v in hrow.items():
                    if k not in ("param", "units", "region"):
                        row[f"{prefix}_{k}"] = v

        if extra:
            row.update(extra)

        self._rows.append(row)

    def save_csv(self, outfile: str) -> str:
        """
        Write the summary table to a CSV file.

        All columns across all timepoints are included; missing values
        are written as empty strings.
        """
        if not self._rows:
            warnings.warn(
                "TumorResponseSummary.save_csv: no rows to write.",
                UserWarning, stacklevel=2,
            )
            return outfile

        # Collect all column names across all rows
        all_keys: list[str] = []
        seen: set = set()
        for row in self._rows:
            for k in row:
                if k not in seen:
                    all_keys.append(k)
                    seen.add(k)

        Path(outfile).parent.mkdir(parents=True, exist_ok=True)
        with open(outfile, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
            writer.writeheader()
            for row in self._rows:
                writer.writerow({k: row.get(k, "") for k in all_keys})

        logger.info(
            f"[TumorResponseSummary] {outfile}  "
            f"({len(self._rows)} rows × {len(all_keys)} cols)"
        )
        return outfile

    def to_quant_summary(self, summary, param_name: str = "ET_volume_mm3") -> None:
        """
        Push ET volumes into a ``study_summary.QuantSummary`` via ``add_maps``.

        Parameters
        ----------
        summary    : QuantSummary instance
        param_name : str   Parameter key to add (default 'ET_volume_mm3').
        """
        for row in self._rows:
            val = row.get("vol_mm3_ET")
            if val is None or not np.isfinite(val):
                continue
            summary.add_maps(
                maps       = {param_name: np.array([val], dtype=np.float32)},
                roi_mask   = None,
                subject_id = self.subject_id,
                session_id = row.get("timepoint_id", ""),
                roi_label  = "ET",
            )

    def __repr__(self) -> str:
        n = len(self._rows)
        return (
            f"TumorResponseSummary("
            f"subject={self.subject_id!r}, "
            f"n_timepoints={n})"
        )
