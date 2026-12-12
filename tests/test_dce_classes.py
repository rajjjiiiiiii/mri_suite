"""Tests for the DCE result classes."""

from __future__ import annotations

import numpy as np

# ============================================================================
# pydce.classes — DCEResult minimal stubs
# ============================================================================

class TestDCEResultStubs:
    """
    Smoke-tests for DCEResult that don't require a full DCE.run() call.
    Validates the result container's structure and basic method availability.
    """

    def _make_minimal_result(self):
        """Build a DCEResult-like dict the same way classes.py populates it."""
        import types

        from mri_suite.dce.classes import DCEResult
        r = DCEResult.__new__(DCEResult)
        r.maps    = {
            "Kt":  np.full((4, 4, 2), 0.10, dtype=np.float32),
            "ve":  np.full((4, 4, 2), 0.20, dtype=np.float32),
            "kep": np.full((4, 4, 2), 0.50, dtype=np.float32),
            "R2":  np.full((4, 4, 2), 0.95, dtype=np.float32),
        }
        # Minimal inputs stub
        r.inputs  = types.SimpleNamespace(
            t  = np.linspace(0, 300, 30),
            Cp = np.exp(-0.01 * np.linspace(0, 300, 30)),
        )
        r.header  = {"Spacing": (1.5, 1.5, 4.0, 1.0),
                     "Origin":  (0.0, 0.0, 0.0, 0.0)}
        r.semiquant = {}
        return r

    def test_dcresult_maps_keys(self):
        """DCEResult.maps must be a dict containing at minimum Kt and ve."""
        r = self._make_minimal_result()
        assert "Kt" in r.maps
        assert "ve" in r.maps

    def test_dcresult_maps_are_numpy(self):
        """All maps must be numpy arrays."""
        r = self._make_minimal_result()
        for name, arr in r.maps.items():
            assert isinstance(arr, np.ndarray), f"Map '{name}' is not ndarray"

    def test_dcresult_kep_equals_kt_over_ve(self):
        """kep = Kt / ve is a physical constraint; test with known values."""
        r = self._make_minimal_result()
        Kt  = r.maps["Kt"]
        ve  = r.maps["ve"]
        kep = r.maps["kep"]
        # For our stubbed values: kep = 0.10/0.20 = 0.50
        expected = Kt / ve
        assert np.allclose(kep, expected, rtol=0.05)

    def test_dcresult_compute_semiquant_via_patch(self):
        """compute_semiquant should be available on DCEResult after import."""
        from mri_suite.dce.classes import DCEResult
        assert hasattr(DCEResult, "compute_semiquant"), (
            "compute_semiquant not patched onto DCEResult. "
            "Check add_semiquant_to_result() call in classes.py."
        )

    def test_dcresult_semiquant_runs(self, tmp_path):
        """DCEResult.compute_semiquant must run and return expected keys."""
        r   = self._make_minimal_result()
        nt  = len(r.inputs.t)
        sig = np.ones((4, 4, 2, nt), dtype=np.float32) * 500.0
        sig[..., 4:] = 750.0   # step enhancement at frame 4

        metrics = r.compute_semiquant(
            signal_4d      = sig,
            contrast_index = 4,
        )
        assert "max_enhancement" in metrics
        assert np.all(metrics["max_enhancement"] > 0)
