"""
Regression tests for three fixes (2.2):

* closed-form magnitude Dixon with the wrong echo order (fails loudly now
  instead of returning PDFF = 0);
* magnitude inversion-recovery T1 fits on voxels whose signal null falls on
  an inversion time (returned T1 = 0), and local minima of the IR fits;
* the liver CLI refusing St Pierre's R2 calibration for GRE R2*.

Ground truth is simulated from the physics (complex water + fat signal,
signed inversion recovery), not from the code's own formulas.
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import pytest

# ── magnitude Dixon echo order ───────────────────────────────────────────────

GAMMA = 42.577478e6  # Hz/T
F_FAT_3T = -3.4e-6 * GAMMA * 3.0  # main fat peak at 3 T, Hz (~ -434 Hz)
TE_IP_FIRST = [2.30, 3.45, 4.60, 5.75, 6.90, 8.05]  # IP, OP, IP, ... at 3 T
TE_OP_FIRST = [1.15, 2.30, 3.45, 4.60, 5.75, 6.90]  # OP, IP, OP, ... at 3 T


def _dixon_signal(te_ms, shape=(8, 8, 2), r2s=40.0, sigma=2.0, seed=0, pdff=None):
    """Magnitude of the complex single-peak water + fat signal with R2* decay."""
    rng = np.random.default_rng(seed)
    if pdff is None:
        pdff = rng.uniform(0.05, 0.40, shape)
    te = np.asarray(te_ms) / 1000.0
    s = np.abs(
        1000 * (1 - pdff)[..., None] + 1000 * pdff[..., None] * np.exp(2j * np.pi * F_FAT_3T * te)
    ) * np.exp(-r2s * te)
    return pdff, s + rng.normal(0.0, sigma, s.shape)


class TestDixonEchoOrder:
    def test_correct_order_recovers_truth_without_warning(self):
        from mri_suite.mapping.body.liver_mapping import compute_pdff_dixon
        from mri_suite.mapping.body.pdff_mapping import fit_pdff_multiecho

        pdff, sig = _dixon_signal(TE_IP_FIRST)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            me = fit_pdff_multiecho(sig, TE_IP_FIRST).pdff_map
            lv = compute_pdff_dixon(sig, TE_IP_FIRST, b0_T=3.0, outdir="")["pdff_map"]
        assert np.median(np.abs(me - pdff)) < 0.01
        assert np.median(np.abs(lv - pdff)) < 0.01

    def test_compute_pdff_dixon_raises_on_reversed_order(self):
        from mri_suite.mapping.body.liver_mapping import compute_pdff_dixon

        _, sig = _dixon_signal(TE_OP_FIRST)
        with pytest.raises(ValueError, match="in phase"):
            compute_pdff_dixon(sig, TE_OP_FIRST, b0_T=3.0, outdir="")

    def test_compute_pdff_dixon_raises_on_wrong_field(self):
        """1.5 T IP/OP/IP timing (4.6/6.9/9.2 ms) is IP/IP/IP at 3 T."""
        from mri_suite.mapping.body.liver_mapping import compute_pdff_dixon

        te = [4.6, 6.9, 9.2]
        sig = np.full((2, 2, 1, 3), 500.0)
        with pytest.raises(ValueError, match="b0_T"):
            compute_pdff_dixon(sig, te, b0_T=3.0, outdir="")
        # the same echo times are correct at 1.5 T
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            compute_pdff_dixon(sig, te, b0_T=1.5, outdir="")

    def test_complex_input_is_not_checked(self):
        """The complex fit models any echo times; no order requirement."""
        from mri_suite.mapping.body.liver_mapping import compute_pdff_dixon

        te = np.asarray(TE_OP_FIRST) / 1000
        c = (800 + 200 * np.exp(2j * np.pi * F_FAT_3T * te)) * np.exp(-40 * te)
        sig = np.broadcast_to(c, (3, 3, 1, te.size)).astype(np.complex64)
        out = compute_pdff_dixon(sig, TE_OP_FIRST, b0_T=3.0, outdir="")  # no ValueError
        assert np.all(np.isfinite(out["pdff_map"]))

    def test_approximate_timing_warns(self):
        """Echoes ~0.15 cycle off in/opposed phase: warning, not error."""
        from mri_suite.core.fitting import check_dixon_echo_timing

        period = 1.0 / abs(F_FAT_3T)
        te = (np.array([1.0, 1.5, 2.0]) + 0.15) * period
        with pytest.warns(UserWarning, match="approximately"):
            check_dixon_echo_timing(te, 3.0)

    def test_exact_timing_is_silent(self):
        from mri_suite.core.fitting import check_dixon_echo_timing

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check_dixon_echo_timing(np.asarray(TE_IP_FIRST) / 1000, 3.0)

    @pytest.mark.parametrize("fn", ["fit_pdff_multiecho", "fit_pdff_3point"])
    def test_no_field_strength_warns_from_data(self, fn):
        from mri_suite.mapping.body import pdff_mapping

        pdff, sig = _dixon_signal(TE_OP_FIRST)
        with pytest.warns(UserWarning, match="opposed phase / in phase"):
            res = getattr(pdff_mapping, fn)(sig, TE_OP_FIRST)
        # this is the silent failure the warning is for
        assert float(np.max(res.pdff_map)) < 0.02 < float(np.min(pdff))

    @pytest.mark.parametrize("fn", ["fit_pdff_multiecho", "fit_pdff_3point"])
    def test_no_false_warning_on_water_only(self, fn):
        from mri_suite.mapping.body import pdff_mapping

        _, sig = _dixon_signal(TE_IP_FIRST, shape=(10, 10, 2), sigma=40.0,
                               pdff=np.zeros((10, 10, 2)))
        sig = np.abs(sig)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            getattr(pdff_mapping, fn)(sig, TE_IP_FIRST)


# ── inversion-recovery T1 ────────────────────────────────────────────────────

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


# ── liver CLI ────────────────────────────────────────────────────────────────

def test_liver_cli_rejects_st_pierre_for_r2star():
    from mri_suite.__main__ import _run_liver

    ns = argparse.Namespace(
        verbose=False, te_ms_json="[1, 2, 3]", input="unused.nii.gz",
        outdir="", lic_model="st_pierre2005", field_T=1.5,
    )
    with pytest.raises(SystemExit, match="R2"):
        _run_liver(ns)
