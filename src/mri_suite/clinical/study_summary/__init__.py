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

from .stats import _roi_stats as _roi_stats
from .stats import _scalar_stats as _scalar_stats
from .summary import (
    QuantSummary as QuantSummary,
)
from .tables import (
    UNITS as UNITS,
)

__all__ = ["QuantSummary", "UNITS"]
