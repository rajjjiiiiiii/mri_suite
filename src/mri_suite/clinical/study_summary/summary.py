"""QuantSummary: per-subject, per-ROI statistics from any module in one tidy table."""

from __future__ import annotations

from .body_adders import _BodyAndAdvancedAdders


class QuantSummary(_BodyAndAdvancedAdders):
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
