"""Tests for mri_suite.dce.qiba."""

from __future__ import annotations

import numpy as np


def test_qiba_v9_sets_model():
    from mri_suite.dce.qiba import QIBAParameters

    assert QIBAParameters("9").Model == "Standard"


# ============================================================================
# pydce.qiba (QIBAParameters, generate_qiba_truth)
# ============================================================================


class TestQIBA:
    def test_generate_qiba_truth_shape(self):
        """generate_qiba_truth returns a tuple (Kt_grid, ve_grid) with matching shapes."""
        from mri_suite.dce.qiba import generate_qiba_truth

        kt_vals = [0.05, 0.10, 0.15]
        ve_vals = [0.10, 0.20]
        result = generate_qiba_truth(Kt=kt_vals, ve=ve_vals)
        # Returns (Kt_grid, ve_grid) — both are (len(Kt), len(ve)) arrays
        assert isinstance(result, (tuple, list)), f"Expected tuple, got {type(result)}"
        kt_grid, ve_grid = result[0], result[1]
        assert kt_grid.shape == ve_grid.shape
        # Total entries = product of input lengths
        assert kt_grid.size == len(kt_vals) * len(ve_vals)

    def test_generate_qiba_truth_values_match_inputs(self):
        """Truth Kt values must span the input range."""
        from mri_suite.dce.qiba import generate_qiba_truth

        kt_vals = [0.1, 0.3, 0.5]
        result = generate_qiba_truth(Kt=kt_vals, ve=[0.2])
        kt_grid = result[0]  # first element is the Kt grid
        kt_out = np.unique(kt_grid.ravel())
        for kv in kt_vals:
            assert any(abs(kt_out - kv) < 1e-6), f"Kt={kv} not in output"

    def test_qiba_parameters_defaults(self):
        """QIBAParameters must instantiate with sensible default values."""
        from mri_suite.dce.qiba import QIBAParameters

        qp = QIBAParameters()
        assert qp is not None
        attrs = [a for a in dir(qp) if not a.startswith("_")]
        assert len(attrs) > 0

    def test_generate_qiba_truth_average_flag(self):
        """generate_qiba_truth returns a tuple of arrays; Kt values span the input range."""
        from mri_suite.dce.qiba import generate_qiba_truth

        kt_vals = [0.1, 0.2]
        ve_vals = [0.1, 0.2]
        # average=False returns the full spatial grid (shaped by QIBA phantom geometry)
        res_full = generate_qiba_truth(Kt=kt_vals, ve=ve_vals, average=False)
        kt_grid = res_full[0]  # Kt parameter array
        # The grid is at least as large as the number of (Kt, ve) combinations
        assert kt_grid.size >= len(kt_vals) * len(ve_vals), (
            f"Grid size {kt_grid.size} < expected {len(kt_vals) * len(ve_vals)}"
        )
        # All input Kt values must appear somewhere in the grid
        kt_unique = np.unique(kt_grid.ravel())
        for kv in kt_vals:
            assert any(abs(kt_unique - kv) < 1e-6), f"Kt={kv} missing from grid"
        # Both arrays have matching shape
        assert res_full[0].shape == res_full[1].shape
