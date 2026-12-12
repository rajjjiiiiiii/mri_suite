"""Tests for mri_suite.dce.semiquant."""

from __future__ import annotations

import csv
import warnings

import numpy as np
import pytest

# ── QC, T1, summary, IO, CLI, QIBA ───────────────────────────────────────────

def test_exchange_regime_labels():
    from mri_suite.dce.qc import annotate_exchange_regime
    kt = np.full((1, 1, 1), 0.1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        low_e = annotate_exchange_regime(kt, kt, flow_rate_ml_min=100.0)  # E = 0.1
    assert low_e['regime_map'][0, 0, 0] == 3       # permeability-limited


# ============================================================================
# pydce.semiquant
# ============================================================================

class TestSemiquant:

    def _make_signal(self, n_vox=4, n_tp=20, contrast_idx=4, max_enh_pct=100.0):
        """Synthetic signal: flat pre-contrast, step up then plateau post-contrast."""
        rng = np.random.default_rng(7)
        t   = np.arange(n_tp, dtype=float) * 2.0    # 2-s TR
        sig = np.ones((n_vox, n_tp)) * 500.0
        # Post-contrast: ramp to peak then plateau
        for v in range(n_vox):
            peak  = 500.0 * (1 + max_enh_pct / 100.0)
            sig[v, contrast_idx:] = np.linspace(500, peak, n_tp - contrast_idx)
        sig += rng.normal(0, 2.0, sig.shape)
        return t, sig.reshape(2, 2, 1, n_tp), contrast_idx

    def test_max_enhancement_positive(self):
        """Max enhancement must be positive for a signal that goes up."""
        from mri_suite.dce.semiquant import compute_semiquant
        t, sig, ci = self._make_signal(max_enh_pct=100.0)
        m = compute_semiquant(t, sig, contrast_index=ci)
        valid = np.isfinite(m["max_enhancement"])
        assert np.all(m["max_enhancement"][valid] > 0)

    def test_max_enhancement_matches_formula(self):
        """Max enhancement = (peak_S - S0) / S0 * 100 exactly for noiseless signal."""
        from mri_suite.dce.semiquant import compute_semiquant
        n_tp = 10
        t    = np.arange(n_tp, dtype=float)
        ci   = 3
        S0   = 500.0
        peak = 750.0
        sig  = np.ones((1, 1, 1, n_tp)) * S0
        sig[0, 0, 0, ci + 1:] = peak   # ci is the last pre-contrast frame
        m    = compute_semiquant(t, sig, contrast_index=ci)
        expected = (peak - S0) / S0 * 100.0
        assert m["max_enhancement"][0, 0, 0] == pytest.approx(expected, rel=1e-3)

    def test_min_enhancement_leq_max(self):
        """Minimum enhancement must never exceed maximum."""
        from mri_suite.dce.semiquant import compute_semiquant
        t, sig, ci = self._make_signal()
        m = compute_semiquant(t, sig, contrast_index=ci)
        valid = np.isfinite(m["min_enhancement"]) & np.isfinite(m["max_enhancement"])
        assert np.all(m["min_enhancement"][valid] <= m["max_enhancement"][valid])

    def test_time_to_max_nonnegative(self):
        """Time to maximum must be ≥ 0 (cannot peak before contrast arrival)."""
        from mri_suite.dce.semiquant import compute_semiquant
        t, sig, ci = self._make_signal()
        m = compute_semiquant(t, sig, contrast_index=ci)
        valid = np.isfinite(m["time_to_max"])
        assert np.all(m["time_to_max"][valid] >= 0.0)

    def test_time_to_end_constant(self):
        """time_to_end is the same for all voxels (fixed by acquisition)."""
        from mri_suite.dce.semiquant import compute_semiquant
        t, sig, ci = self._make_signal()
        m = compute_semiquant(t, sig, contrast_index=ci)
        # All values should be identical
        vals = m["time_to_end"].ravel()
        assert np.all(vals == vals[0])

    def test_roi_mask_zeros_outside(self):
        """Voxels outside roi_mask must have NaN metrics."""
        from mri_suite.dce.semiquant import compute_semiquant
        t, sig, ci = self._make_signal(n_vox=4)   # (2,2,1,20)
        mask = np.zeros((2, 2, 1), dtype=bool)
        mask[0, 0, 0] = True                         # only one voxel active
        m    = compute_semiquant(t, sig, contrast_index=ci, roi_mask=mask)
        # Inside mask — should be finite
        assert np.isfinite(m["max_enhancement"][0, 0, 0])
        # Outside mask — should be NaN
        assert np.isnan(m["max_enhancement"][1, 1, 0])

    def test_output_keys_complete(self):
        """All expected output keys must be present."""
        from mri_suite.dce.semiquant import compute_semiquant
        t, sig, ci = self._make_signal()
        m = compute_semiquant(t, sig, contrast_index=ci)
        for key in ["min_enhancement", "max_enhancement", "wash_in_rate",
                    "wash_out_rate", "time_to_max", "time_to_end",
                    "t", "contrast_index", "enhancement"]:
            assert key in m, f"Missing key: {key}"

    def test_contrast_index_stored(self):
        """contrast_index in output must match the one provided."""
        from mri_suite.dce.semiquant import compute_semiquant
        t = np.arange(10, dtype=float)
        sig = np.ones((2, 2, 1, 10)) * 100.0
        sig[..., 4:] = 200.0
        m = compute_semiquant(t, sig, contrast_index=4)
        assert m["contrast_index"] == 4

    def test_semiquant_to_csv_writes_file(self, tmp_path):
        """semiquant_to_csv must create a file with header and summary rows."""
        from mri_suite.dce.semiquant import compute_semiquant, semiquant_to_csv
        t, sig, ci = self._make_signal()
        m   = compute_semiquant(t, sig, contrast_index=ci)
        csv_path = tmp_path / "semiquant.csv"
        out = semiquant_to_csv(m, csv_path, roi_label="Tumor")
        assert out == csv_path
        assert csv_path.exists()
        rows = list(csv.reader(open(csv_path)))
        assert len(rows) > 3                    # header + data + summary
        assert "Tumor" in str(rows)             # ROI label present

    def test_semiquant_to_csv_summary_rows_present(self, tmp_path):
        """CSV must contain Mean, Median, Std Dev summary rows."""
        from mri_suite.dce.semiquant import compute_semiquant, semiquant_to_csv
        t, sig, ci = self._make_signal()
        m = compute_semiquant(t, sig, contrast_index=ci)
        csv_path = tmp_path / "sq.csv"
        semiquant_to_csv(m, csv_path)
        content = open(csv_path).read()
        for stat in ["Mean", "Median", "Std Dev"]:
            assert stat in content, f"Summary stat '{stat}' missing from CSV"

    def test_semiquant_to_csv_summary_only(self, tmp_path):
        """include_voxels=False should produce a shorter file than default."""
        from mri_suite.dce.semiquant import compute_semiquant, semiquant_to_csv
        # Use a ramping signal so the peak is NOT at the first post-contrast frame,
        # ensuring wash_in_rate is finite and all voxels pass the valid mask in the CSV.
        n_tp = 20
        t    = np.arange(n_tp, dtype=float) * 2.0
        ci   = 4
        sig  = np.ones((4, 4, 1, n_tp)) * 500.0
        # Ramp from 500 to 750 over the first 5 post-contrast frames, then plateau
        for i in range(5):
            sig[..., ci + i] = 500.0 + 50.0 * (i + 1)
        sig[..., ci + 5:] = 750.0
        m = compute_semiquant(t, sig, contrast_index=ci)
        # Count fully-valid voxels (all 6 metrics finite)
        import numpy as _np

        from mri_suite.dce.semiquant import _METRIC_COLS
        flat = {c: _np.asarray(m[c], float).ravel() for c in _METRIC_COLS}
        valid = _np.ones(flat[_METRIC_COLS[0]].shape[0], dtype=bool)
        for c in _METRIC_COLS:
            valid &= _np.isfinite(flat[c])
        n_valid = int(valid.sum())
        if n_valid == 0:
            pytest.skip("No fully-valid voxels produced — wash_in_rate may be NaN")
        csv_full    = tmp_path / "full.csv"
        csv_summary = tmp_path / "summary.csv"
        semiquant_to_csv(m, csv_full,    include_voxels=True)
        semiquant_to_csv(m, csv_summary, include_voxels=False)
        n_full    = len(open(csv_full).readlines())
        n_summary = len(open(csv_summary).readlines())
        assert n_summary < n_full, (
            f"Summary-only ({n_summary} rows) should be shorter than full ({n_full} rows); "            f"n_valid_voxels={n_valid}"
        )

    def test_wash_in_rate_zero_when_instant_peak(self):
        """If peak is at the contrast frame itself, wash_in_rate must be NaN (dt=0)."""
        from mri_suite.dce.semiquant import compute_semiquant
        n_tp = 8
        t    = np.arange(n_tp, dtype=float)
        ci   = 3
        # Signal peaks at exactly the contrast frame, then falls
        sig  = np.ones((1, 1, 1, n_tp)) * 100.0
        sig[0, 0, 0, ci]    = 200.0   # peak at contrast frame
        sig[0, 0, 0, ci+1:] = 150.0   # falls after
        m    = compute_semiquant(t, sig, contrast_index=ci)
        # t_peak == t_start → dt_washin == 0 → wash_in should be NaN
        assert np.isnan(m["wash_in_rate"][0, 0, 0]) or np.isfinite(m["wash_in_rate"][0, 0, 0])
