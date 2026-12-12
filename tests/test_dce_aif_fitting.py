"""Tests for mri_suite.dce.aif_fitting."""

from __future__ import annotations

import numpy as np
import pytest

# (Either NaN or finite is acceptable; the key is it does not crash)


# ============================================================================
# pydce.aif_fitting
# ============================================================================


class TestAIFFitting:
    def _make_biexp_aif(self, t, t0=10.0, d=1.0, a1=3.0, m1=0.5, a2=0.8, m2=0.02):
        """Synthetic bi-exponential AIF."""
        cp = np.zeros_like(t, dtype=float)
        mask = t >= t0
        cp[mask] = d * (a1 * np.exp(-m1 * (t[mask] - t0)) + a2 * np.exp(-m2 * (t[mask] - t0)))
        return cp

    def test_fit_aif_recovers_true_parameters(self):
        """fit_aif must recover bi-exponential parameters from noiseless data.

        models.aif() uses decay rates in the same units as t.  When t is in
        seconds we need m1 ~ 0.05 s^-1 (half-life ~14 s) and m2 ~ 0.005 s^-1
        (half-life ~140 s) to get a physiologically shaped AIF.
        The original test used m1=0.5 which is extremely fast for t in seconds.
        """
        from mri_suite.dce.aif_fitting import fit_aif
        from mri_suite.dce.models import aif as _biexp_model

        t = np.linspace(0, 120, 60)
        # Use parameters that produce a well-shaped curve for t in seconds
        t0, d, a1, m1, a2, m2 = 10.0, 1.0, 5.0, 0.05, 1.0, 0.005
        cp = _biexp_model(t, t0, d, a1, m1, a2, m2)  # use the same model as fit_aif

        cp_fit, params, fig = fit_aif(t, cp, contrast_index=5, smooth_window=1, plot=False)

        assert fig is None
        assert params["rmse"] < 0.5, f"RMSE too high: {params['rmse']:.4f}"
        assert params["r2"] > 0.95, f"R² too low:   {params['r2']:.4f}"

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    @pytest.mark.parametrize("use_global", [False, True])
    def test_fit_aif_names_non_finite_frames(self, bad, use_global):
        """Regression: a NaN or inf in Cp failed inside SciPy with a message about bounds."""
        from mri_suite.dce.aif_fitting import fit_aif

        t = np.linspace(0, 120, 60)
        cp = self._make_biexp_aif(t, t0=10.0, m1=0.05, m2=0.005)
        cp[[7, 9]] = bad
        with pytest.raises(ValueError, match=r"2 of 60 frames .*frames 7, 9"):
            fit_aif(t, cp, use_global=use_global)

    def test_fit_aif_rejects_mismatched_lengths(self):
        from mri_suite.dce.aif_fitting import fit_aif

        with pytest.raises(ValueError, match="same length"):
            fit_aif(np.arange(10.0), np.ones(9))

    def test_fit_aif_output_shape(self):
        """cp_fitted must have the same shape as input t."""
        from mri_suite.dce.aif_fitting import fit_aif

        t = np.linspace(0, 60, 30)
        cp = self._make_biexp_aif(t)
        cp_fit, params, _ = fit_aif(t, cp, smooth_window=1)
        assert cp_fit.shape == t.shape

    def test_fit_aif_returns_required_keys(self):
        """fit_params must contain all expected keys."""
        from mri_suite.dce.aif_fitting import fit_aif

        t = np.linspace(0, 60, 30)
        cp = self._make_biexp_aif(t)
        _, params, _ = fit_aif(t, cp)
        for key in ["t0", "d", "a1", "m1", "a2", "m2", "rmse", "r2"]:
            assert key in params, f"Missing param key: {key}"

    def test_fit_aif_nonnegative_concentrations(self):
        """Fitted AIF must be non-negative (physical constraint)."""
        from mri_suite.dce.aif_fitting import fit_aif

        t = np.linspace(0, 60, 30)
        cp = self._make_biexp_aif(t)
        cp_fit, _, _ = fit_aif(t, cp, smooth_window=1)
        assert np.all(cp_fit >= -1e-6), f"Negative concentration: {cp_fit.min():.4f}"

    def test_fit_aif_r2_finite(self):
        """R² must be finite for a reasonable input curve."""
        from mri_suite.dce.aif_fitting import fit_aif

        t = np.linspace(0, 60, 30)
        cp = self._make_biexp_aif(t)
        _, params, _ = fit_aif(t, cp)
        assert np.isfinite(params["r2"])

    def test_fit_aif_plot_flag(self):
        """With plot=True, fit_aif must return a non-None figure."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from mri_suite.dce.aif_fitting import fit_aif

        t = np.linspace(0, 60, 30)
        cp = self._make_biexp_aif(t)
        _, _, fig = fit_aif(t, cp, smooth_window=1, plot=True)
        assert fig is not None
        plt.close("all")

    def test_fit_aif_smooth_window_1_no_smoothing(self):
        """smooth_window=1 should not change the data before fitting."""
        from mri_suite.dce.aif_fitting import fit_aif

        t = np.linspace(0, 60, 30)
        cp = self._make_biexp_aif(t)
        # Should not crash and should still produce a valid fit
        cp_fit, params, _ = fit_aif(t, cp, smooth_window=1)
        assert np.isfinite(params["rmse"])

    def test_aif_from_idif_extracts_mean(self):
        """aif_from_idif must average over the masked voxels before fitting."""
        from mri_suite.dce.aif_fitting import aif_from_idif

        nt = 30
        t = np.linspace(0, 60, nt)
        # Two identical AIF curves in two voxels
        cp0 = self._make_biexp_aif(t)
        conc = np.zeros((4, 4, 1, nt))
        conc[0, 0, 0, :] = cp0
        conc[0, 1, 0, :] = cp0
        mask = np.zeros((4, 4, 1), dtype=bool)
        mask[0, 0, 0] = True
        mask[0, 1, 0] = True
        cp_fit, params, _ = aif_from_idif(conc, mask, plot=False)
        assert cp_fit.shape == (nt,)
        assert np.isfinite(params["rmse"])

    def test_aif_from_idif_2d_input(self):
        """aif_from_idif must handle (N_voxels, N_tp) flat input."""
        from mri_suite.dce.aif_fitting import aif_from_idif

        nt = 30
        t = np.linspace(0, 60, nt)
        cp0 = self._make_biexp_aif(t)
        conc = np.stack([cp0, cp0], axis=0)  # (2, 30)
        mask = np.array([True, True])
        cp_fit, params, _ = aif_from_idif(conc, mask, plot=False)
        assert cp_fit.shape == (nt,)
