"""Tests for mri_suite.mapping.relaxometry."""

from __future__ import annotations

import json

import ants
import numpy as np
import pytest


def _write_nifti(arr, tmp_path, name):
    import ants

    path = str(tmp_path / name)
    ants.from_numpy(arr.astype(np.float32)).to_file(path)
    return path


class TestIRNullRobustness:
    TI = [100.0, 300.0, 600.0, 1000.0, 2000.0, 3000.0]

    def _phantom(self, seed=0):
        rng = np.random.default_rng(seed)
        t1 = np.broadcast_to(np.linspace(600, 1600, 16)[:, None, None], (16, 16, 2))
        ti = np.asarray(self.TI)
        sig = np.abs(1000 * (1 - 2 * np.exp(-ti / t1[..., None])))
        return t1, sig + rng.normal(0.0, 5.0, sig.shape)

    @pytest.mark.parametrize("model", ["ir4", "ir2"])
    def test_null_on_inversion_time_fits(self, tmp_path, model):
        """T1 = 867 ms has its null at 601 ms = TI[2]; it used to return T1 = 0."""
        from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t1

        t1, sig = self._phantom()
        path = _write_nifti(sig, tmp_path, f"{model}.nii.gz")
        out = calculate_t1(path, model, {"ti": self.TI}, outdir=str(tmp_path / "o"), n_jobs=1)
        fit = out["t1"]
        assert np.all(fit > 0)
        rel = np.abs(fit - t1) / t1
        assert np.max(rel[4]) < 0.05  # column at T1 = 867 ms
        assert np.median(rel) < 0.01

    def test_start_outside_bounds_is_moved_inside(self):
        from mri_suite.mapping.relaxometry.t1_t2_mapping import _feasible_start

        p = _feasible_start([5.0, 3.0, -2.0, 0.5], ([0, 1, 0, 1], [np.inf, 2, np.inf, np.inf]))
        np.testing.assert_array_equal(p, [5.0, 2.0, 0.0, 1.0])

    @pytest.mark.parametrize(
        "model, ti, max_err",
        [
            # the default start used to stop in a wrong basin for some voxels
            # (ir2: up to 53 % error on this TI set; ir4: up to 140 %)
            ("ir2", [30, 200, 500, 900, 1500, 2500], 0.05),
            ("ir4", [50, 150, 300, 600, 1000, 1600, 2500, 4000], 0.10),
        ],
    )
    def test_ir_fits_avoid_wrong_basin(self, model, ti, max_err):
        """Noisy signed IR curves over T1 = 200-3000 ms: no outliers."""
        from mri_suite.mapping.relaxometry.t1_t2_mapping import _T1_REGISTRY, _fit_pixel

        rng = np.random.default_rng(1)
        ti = np.asarray(ti, float)
        errs = []
        for t1 in np.linspace(200, 3000, 57):
            for _ in range(8):
                eff = 2.0 if model == "ir2" else rng.uniform(1.85, 2.0)
                sig = np.abs(1000 * (1 - eff * np.exp(-ti / t1))) + rng.normal(0, 5, ti.size)
                errs.append(abs(_fit_pixel(_T1_REGISTRY[model], ti, sig)[2] - t1) / t1)
        assert max(errs) < max_err

    def test_look_locker_restart(self):
        """Look-Locker |A - B exp(-TI*/T1*)|, T1 = T1*(B/A - 1)."""
        from mri_suite.mapping.relaxometry.t1_t2_mapping import _T1_REGISTRY, _fit_pixel

        ti = np.array([100, 300, 600, 1000, 2000, 3000.0])
        a, b, t1 = 1000.0, 1900.0, 1200.0
        t1s = t1 / (b / a - 1)
        sig = np.abs(a - b * np.exp(-ti / t1s))
        _, _, fit = _fit_pixel(_T1_REGISTRY["ll"], ti, sig)
        assert fit == pytest.approx(t1, rel=1e-3)


def _make_nifti(arr, tmp_path, name="test.nii.gz"):
    path = str(tmp_path / name)
    ants.from_numpy(arr.astype(np.float32)).to_file(path)
    stem = name.split(".")[0]
    (tmp_path / f"{stem}.json").write_text(json.dumps({
        "SeriesInstanceUID": "1.2.3.4.5",
        "SOPInstanceUID":    "1.2.3.4.6",
        "SeriesDescription": "TEST",
    }))
    return path


# ============================================================================
# T1rho / T2rho ground truth
# ============================================================================

class TestSpinLock:

    def test_t1rho_recovers_true_value(self, tmp_path):
        from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t1

        tsl        = np.array([5., 15., 30., 60., 100., 150.])
        true_t1rho = 45.0   # ms
        signal     = 800.0 * np.exp(-tsl / true_t1rho)
        im_arr     = np.tile(signal, (4, 4, 1, 1))
        path       = _make_nifti(im_arr, tmp_path, "t1rho.nii.gz")

        out = calculate_t1(path, "t1rho", {"ti": tsl},
                           outdir=str(tmp_path / "out"))
        vals = out["t1"][out["t1"] > 0]
        assert len(vals) > 0
        assert np.allclose(vals, true_t1rho, rtol=0.05), \
            f"T1rho error: mean={vals.mean():.1f} expected {true_t1rho}"

    def test_t2rho_recovers_true_value(self, tmp_path):
        from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t2

        tsl        = np.array([5., 10., 20., 40., 80.])
        true_t2rho = 35.0
        signal     = 600.0 * np.exp(-tsl / true_t2rho)
        im_arr     = np.tile(signal, (3, 3, 1, 1))
        path       = _make_nifti(im_arr, tmp_path, "t2rho.nii.gz")

        out = calculate_t2(path, "t2rho", {"te": tsl},
                           outdir=str(tmp_path / "out"))
        vals = out["t2"][out["t2"] > 0]
        assert np.allclose(vals, true_t2rho, rtol=0.05)
