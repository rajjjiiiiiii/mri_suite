"""
pydce.summary
=============
Study-level summary CSV aggregating ROI statistics across subjects.

Each subject's DCEResult contributes one row per ROI containing mean,
median, std, 5th and 95th percentile for every parameter map.

Usage
-----
    from mri_suite.dce.summary import StudySummary

    summary = StudySummary()
    summary.add_result(result, subject_id='sub01', roi_label='Tumor')
    summary.add_result(result2, subject_id='sub02', roi_label='Tumor')
    summary.write('study_summary.csv')
"""

from __future__ import annotations

__all__ = [
    "StudySummary",
]


import csv
from datetime import datetime
from pathlib import Path

import numpy as np

# Parameters written to the study summary (in column order)
_SUMMARY_PARAMS = ['Kt', 've', 'kep', 'vp', 'ChiSq', 'R2', 'IAUGCBN']
_STATS          = ['mean', 'median', 'std', 'p05', 'p95', 'n_voxels', 'n_failed']


def _roi_stats(arr: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float]:
    """
    Summary statistics over the ROI voxels of arr.

    With a mask, every finite value inside it counts, zeros included (a
    fitted Ktrans of 0 is a real result).  Without one, the ROI is taken
    to be the non-zero voxels, as the pipeline leaves background at 0.
    NaN voxels inside the ROI are failed fits: they are counted in
    n_failed and left out of the statistics.
    """
    arr = np.asarray(arr, dtype=float)
    if mask is not None:
        roi = np.asarray(mask, dtype=bool).reshape(arr.shape)
    else:
        roi = arr != 0          # NaN != 0, so failed fits stay in the ROI
    vals = arr[roi & np.isfinite(arr)]
    n_failed = float(np.count_nonzero(roi & ~np.isfinite(arr)))
    if vals.size == 0:
        out = {s: np.nan for s in _STATS}
        out['n_voxels'] = 0.0
        out['n_failed'] = n_failed
        return out
    return {
        'mean':     float(np.mean(vals)),
        'median':   float(np.median(vals)),
        'std':      float(np.std(vals)),
        'p05':      float(np.percentile(vals, 5)),
        'p95':      float(np.percentile(vals, 95)),
        'n_voxels': float(vals.size),
        'n_failed': n_failed,
    }


class StudySummary:
    """
    Accumulates per-subject DCEResult statistics and writes a tidy CSV.

    Attributes
    ----------
    rows : list of dict
        One dict per add_result() call.
    """

    def __init__(self):
        self.rows: list[dict] = []

    def add_result(
        self,
        result,
        subject_id: str,
        roi_label: str = 'ROI',
        timepoint_id: str = '',
        extra_cols: dict | None = None,
        mask: np.ndarray | None = None,
    ) -> None:
        """
        Add one DCEResult to the summary.

        Parameters
        ----------
        result : DCEResult
            Output of DCE.run().
        subject_id : str
            Subject identifier written to the 'subject_id' column.
        roi_label : str
            ROI name written to the 'roi' column.
        timepoint_id : str
            Optional visit/timepoint label (e.g. 'BL', 'W4').
        extra_cols : dict or None
            Any additional key-value pairs to include in the row
            (e.g. {'dose_mmol_kg': 0.1, 'scanner': 'Prisma'}).
        mask : np.ndarray or None
            Boolean ROI mask with the maps' spatial shape.  Recommended:
            without it, the ROI is inferred as the non-zero voxels, which
            drops genuine zero estimates.
        """
        row: dict = {
            'subject_id':   subject_id,
            'roi':          roi_label,
            'timepoint':    timepoint_id,
            'analysis_date': datetime.now().strftime('%Y-%m-%d'),
        }

        if extra_cols:
            row.update(extra_cols)

        for param in _SUMMARY_PARAMS:
            if param not in result.maps:
                for stat in _STATS:
                    row[f'{param}_{stat}'] = np.nan
                continue
            stats = _roi_stats(result.maps[param], mask)
            for stat, val in stats.items():
                row[f'{param}_{stat}'] = val

        # Include binned IAUGCBN columns if present
        for label in getattr(result, 'iaugcbn_bin_labels', []):
            if label in result.maps:
                stats = _roi_stats(result.maps[label], mask)
                for stat, val in stats.items():
                    row[f'{label}_{stat}'] = val

        self.rows.append(row)

    def write(self, outfile: str | Path, decimal_places: int = 4) -> Path:
        """
        Write the accumulated summary to a CSV file.

        Parameters
        ----------
        outfile : str or Path
            Output path.
        decimal_places : int
            Rounding for numeric columns.

        Returns
        -------
        outfile : Path
        """
        outfile = Path(outfile)
        outfile.parent.mkdir(parents=True, exist_ok=True)

        if not self.rows:
            raise RuntimeError('No results added yet. Call add_result() first.')

        # Union of all keys across rows (preserves insertion order in Python 3.7+)
        all_keys: list[str] = []
        seen: set[str] = set()
        for row in self.rows:
            for k in row:
                if k not in seen:
                    all_keys.append(k)
                    seen.add(k)

        fmt = f'{{:.{decimal_places}f}}'

        with open(outfile, 'w', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=all_keys, extrasaction='ignore')
            writer.writeheader()
            for row in self.rows:
                formatted = {}
                for k in all_keys:
                    v = row.get(k, '')
                    if isinstance(v, float):
                        formatted[k] = fmt.format(v) if np.isfinite(v) else ''
                    else:
                        formatted[k] = v
                writer.writerow(formatted)

        return outfile

    def __len__(self) -> int:
        return len(self.rows)

    def compute_cov(
        self,
        subject_id: str,
        param: str = 'Kt',
    ) -> float:
        """
        Coefficient of Variation (CoV) across repeated measurements
        for one subject and one parameter.

        CoV = std / mean * 100 (%)

        Requires at least two rows with the same subject_id.

        Parameters
        ----------
        subject_id : str
            Subject whose repeated measurements are used.
        param : str
            Parameter name (e.g. 'Kt', 've').

        Returns
        -------
        cov : float  CoV in percent; NaN if fewer than 2 rows found.
        """
        col = f'{param}_mean'
        vals = [
            r[col] for r in self.rows
            if r.get('subject_id') == subject_id and col in r
            and np.isfinite(float(r[col]))
        ]
        if len(vals) < 2:
            return np.nan
        vals = np.array(vals, dtype=float)
        mean = float(np.mean(vals))
        return float(np.std(vals) / mean * 100) if mean != 0 else np.nan

    def compute_icc(
        self,
        param: str = 'Kt',
        model: str = 'ICC(2,1)',
    ) -> dict:
        """
        Intraclass Correlation Coefficient (ICC) across all subjects
        and timepoints for a given parameter.

        Implements the two-way mixed effects ICC(2,1) (absolute agreement),
        which is the standard for test-retest reproducibility in imaging
        (Koo & Li, 2016).

        Requires at least two timepoints per subject in self.rows.

        Parameters
        ----------
        param : str
            Parameter name (e.g. 'Kt', 've').
        model : str
            ICC model type.  Currently only 'ICC(2,1)' is implemented.

        Returns
        -------
        dict with keys:
            'icc'    : float  ICC point estimate [0, 1]
            'n_subj' : int    number of subjects
            'n_sess' : int    number of sessions per subject (assumed equal)
            'interpretation' : str  qualitative label (Koo & Li 2016)

        References
        ----------
        Koo TK & Li MY (2016). A guideline of selecting and reporting
        intraclass correlation coefficients for reliability research.
        J Chiropr Med 15(2):155-163.
        """
        col = f'{param}_mean'

        # Group rows by subject
        from collections import defaultdict
        by_subject: dict = defaultdict(list)
        for row in self.rows:
            sid = row.get('subject_id', 'unknown')
            val = row.get(col, np.nan)
            if np.isfinite(float(val)):
                by_subject[sid].append(float(val))

        # Keep only subjects with >= 2 timepoints
        data = {k: v for k, v in by_subject.items() if len(v) >= 2}
        n_subj = len(data)

        if n_subj < 2:
            return {'icc': np.nan, 'n_subj': n_subj, 'n_sess': 0,
                    'interpretation': 'insufficient data'}

        # Pad to equal length (use min sessions across subjects)
        n_sess = min(len(v) for v in data.values())
        Y = np.array([v[:n_sess] for v in data.values()])  # (n_subj, n_sess)

        # Two-way ANOVA components for ICC(2,1)
        grand_mean  = Y.mean()
        n, k        = Y.shape            # subjects, sessions
        row_means   = Y.mean(axis=1)     # subject means
        col_means   = Y.mean(axis=0)     # session means

        SSR = k * np.sum((row_means - grand_mean) ** 2)   # between subjects
        SSC = n * np.sum((col_means - grand_mean) ** 2)   # between sessions
        SST = np.sum((Y - grand_mean) ** 2)               # total
        SSE = SST - SSR - SSC                             # error

        MSR = SSR / (n - 1)
        MSE = SSE / ((n - 1) * (k - 1))
        MSC = SSC / (k - 1)        # noqa: F841 (used in 2-way formula)

        # ICC(2,1) absolute agreement
        icc_val = (MSR - MSE) / (MSR + (k - 1) * MSE + (k / n) * (MSC - MSE))
        icc_val = float(np.clip(icc_val, 0.0, 1.0))

        # Qualitative interpretation (Koo & Li 2016 thresholds)
        if icc_val < 0.5:
            interp = 'poor'
        elif icc_val < 0.75:
            interp = 'moderate'
        elif icc_val < 0.9:
            interp = 'good'
        else:
            interp = 'excellent'

        return {
            'icc': icc_val,
            'n_subj': n_subj,
            'n_sess': n_sess,
            'interpretation': interp,
        }

    def __repr__(self) -> str:
        return f'StudySummary({len(self.rows)} subjects/ROIs)'
