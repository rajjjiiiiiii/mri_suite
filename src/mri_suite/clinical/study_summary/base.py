"""Row storage, the generic add_maps entry point, and output for QuantSummary."""

from __future__ import annotations

import csv
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Self

import numpy as np

from .stats import (
    _as_mapping,
    _masked_values,
    _meta_row,
    _raise_nothing_found,
    _resolve,
    _roi_stats,
    _scalar_stats,
)
from .tables import _STATS, UNITS, _AliasTable

# ── Main class ───────────────────────────────────────────────────────────────


class _SummaryBase:
    """Row storage, the generic add_maps entry point, and output (write, ICC, CoV, filtering)."""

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
    ) -> Self:
        """
        Return a new QuantSummary containing only matching rows.

        Parameters
        ----------
        subject_id, session_id, roi_label : str or None
            Filter criteria.  None means "any".

        Returns
        -------
        QuantSummary  New instance (same class as ``self``) with the filtered subset of rows.
        """
        out = type(self)()
        for row in self.rows:
            if subject_id and row.get("subject_id") != subject_id:
                continue
            if session_id and row.get("session_id") != session_id:
                continue
            if roi_label  and row.get("roi") != roi_label:
                continue
            out.rows.append(row)
        return out
