"""Tests for hyperpolarized_mri — all synthetic NumPy data, no file I/O."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from mri_suite.mapping.hyperpolarized.hyperpolarized_mri import (
    HPResult,
    compute_apparent_exchange_rate,
    correct_t1_relaxation,
    fit_kPL,
    simulate_hp_exchange,
)


def _ode_reference(
    kPL: float,
    t1_pyr_s: float = 30.0,
    t1_lac_s: float = 25.0,
    n: int = 20,
    tr_s: float = 3.0,
    m0_pyr: float = 1.0,
    m0_lac: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent truth: numerically integrate dP/dt = -(R1P+kPL)P,
    dL/dt = kPL*P - R1L*L with solve_ivp, sampled at t = 0, TR, 2TR, ..."""
    r1p, r1l = 1.0 / t1_pyr_s, 1.0 / t1_lac_s
    t = np.arange(n) * tr_s
    sol = solve_ivp(
        lambda _t, y: [-(r1p + kPL) * y[0], kPL * y[0] - r1l * y[1]],
        (0.0, t[-1]),
        [m0_pyr, m0_lac],
        t_eval=t,
        method="LSODA",
        rtol=1e-11,
        atol=1e-14,
    )
    return sol.y[0], sol.y[1]


# ============================================================================
# TestSimulateHPExchange
# ============================================================================


class TestSimulateHPExchange:
    """Tests for simulate_hp_exchange."""

    def test_output_shapes_correct(self):
        """pyruvate_signal, lactate_signal and time_s should all be (n_timepoints,)."""
        n = 15
        out = simulate_hp_exchange(kPL=0.05, n_timepoints=n, tr_s=3.0)
        assert out["pyruvate_signal"].shape == (n,)
        assert out["lactate_signal"].shape == (n,)
        assert out["time_s"].shape == (n,)

    def test_zero_kPL_no_lactate(self):
        """With kPL=0 and m0_lac=0, lactate must remain identically zero."""
        out = simulate_hp_exchange(kPL=0.0, n_timepoints=20, tr_s=3.0, m0_lac=0.0)
        np.testing.assert_allclose(out["lactate_signal"], 0.0, atol=1e-12)

    def test_pyruvate_decays_monotonically(self):
        """With kPL=0 pyruvate should decay monotonically (pure T1 decay)."""
        out = simulate_hp_exchange(kPL=0.0, t1_pyr_s=30.0, n_timepoints=20, tr_s=3.0)
        pyr = out["pyruvate_signal"]
        # Each step should be <= previous (allow tiny floating-point noise)
        assert np.all(np.diff(pyr) <= 1e-14)

    def test_lactate_builds_then_decays(self):
        """With kPL > 0 lactate should rise before eventually decaying."""
        out = simulate_hp_exchange(
            kPL=0.05,
            t1_pyr_s=30.0,
            t1_lac_s=25.0,
            n_timepoints=30,
            tr_s=2.0,
        )
        lac = out["lactate_signal"]
        # Lactate must have at least one rising step
        assert np.any(np.diff(lac) > 0), "Expected lactate to increase at some point."
        # And at least one falling step (after the peak)
        assert np.any(np.diff(lac) < 0), "Expected lactate to decrease at some point."

    def test_mass_conservation_approximate(self):
        """Total P+L should not exceed initial M0 at any time point."""
        kPL = 0.03
        m0 = 1.0
        out = simulate_hp_exchange(kPL=kPL, n_timepoints=25, tr_s=2.0, m0_pyr=m0)
        total = out["pyruvate_signal"] + out["lactate_signal"]
        # Total magnetisation is bounded above by M0 (losses only, no gain)
        assert np.all(total <= m0 + 1e-10), (
            f"Total P+L exceeded initial M0={m0} at some time point."
        )

    @pytest.mark.parametrize("kPL", [0.0, 0.02, 0.05, 0.1, 0.3])
    @pytest.mark.parametrize("tr_s", [1.0, 3.0, 5.0])
    def test_matches_ode_solution(self, kPL, tr_s):
        """Pyruvate and lactate must match an independent solve_ivp solution.

        The previous per-TR lactate update overestimated lactate by a factor
        exp((R1P + kPL)·TR) (≈ +28 % for kPL=0.05, TR=3 s).
        """
        n = 20
        out = simulate_hp_exchange(
            kPL=kPL,
            t1_pyr_s=30.0,
            t1_lac_s=25.0,
            n_timepoints=n,
            tr_s=tr_s,
            m0_pyr=1.0,
            m0_lac=0.1,
        )
        pyr_ref, lac_ref = _ode_reference(
            kPL,
            n=n,
            tr_s=tr_s,
            m0_pyr=1.0,
            m0_lac=0.1,
        )
        np.testing.assert_allclose(out["pyruvate_signal"], pyr_ref, rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose(out["lactate_signal"], lac_ref, rtol=1e-8, atol=1e-12)

    def test_continuous_through_degenerate_rate(self):
        """R1L - R1P - kPL = 0 is a removable singularity: lactate must be
        continuous across it and equal the ODE solution exactly there."""
        t1p, t1l = 30.0, 25.0
        k_crit = 1.0 / t1l - 1.0 / t1p
        lac = [
            simulate_hp_exchange(
                kPL=k_crit + dk,
                t1_pyr_s=t1p,
                t1_lac_s=t1l,
                n_timepoints=10,
                tr_s=3.0,
            )["lactate_signal"]
            for dk in (-1e-8, -1e-9, -1e-12, 0.0, 1e-12, 1e-9, 1e-8)
        ]
        for a, b in zip(lac[:-1], lac[1:]):
            np.testing.assert_allclose(a, b, rtol=1e-5)  # old code jumped ~11 %
        _, lac_ref = _ode_reference(k_crit, t1_pyr_s=t1p, t1_lac_s=t1l, n=10, tr_s=3.0)
        np.testing.assert_allclose(lac[3], lac_ref, rtol=1e-8, atol=1e-14)

    def test_kPL_echoed_in_output(self):
        """The returned dict should echo the input kPL value."""
        kPL = 0.07
        out = simulate_hp_exchange(kPL=kPL)
        assert out["kPL"] == pytest.approx(kPL)

    def test_time_axis_starts_at_zero(self):
        """Time axis should begin at 0."""
        out = simulate_hp_exchange(kPL=0.05, tr_s=3.0, n_timepoints=10)
        assert out["time_s"][0] == pytest.approx(0.0)

    def test_time_axis_step_equals_tr(self):
        """Consecutive time points should be separated by TR."""
        tr = 2.5
        out = simulate_hp_exchange(kPL=0.05, tr_s=tr, n_timepoints=10)
        diffs = np.diff(out["time_s"])
        np.testing.assert_allclose(diffs, tr, rtol=1e-12)


# ============================================================================
# TestFitKPL
# ============================================================================


class TestFitKPL:
    """Tests for fit_kPL."""

    def _simulate(self, kPL: float = 0.05, n: int = 20, tr: float = 3.0) -> dict:
        return simulate_hp_exchange(kPL=kPL, n_timepoints=n, tr_s=tr)

    @pytest.mark.parametrize("kPL_true", [0.01, 0.02, 0.05, 0.1, 0.2])
    def test_1d_recovers_known_kPL_from_ode_data(self, kPL_true):
        """Fit on solve_ivp-generated (not self-simulated) data is unbiased.

        Before the exact-propagator fix kPL=0.05 was recovered as ~0.040.
        """
        pyr, lac = _ode_reference(kPL_true, n=20, tr_s=3.0)
        result = fit_kPL(pyr, lac, tr_s=3.0, outdir="")
        assert result["kPL_map"] == pytest.approx(kPL_true, rel=1e-4)
        assert result["r2_map"] == pytest.approx(1.0, abs=1e-8)

    def test_zero_lactate_gives_near_zero_kPL(self):
        """All-zero lactate signal should yield kPL near zero."""
        sim = self._simulate(kPL=0.0)
        lac = np.zeros_like(sim["pyruvate_signal"])
        result = fit_kPL(sim["pyruvate_signal"], lac, tr_s=3.0, outdir="")
        assert result["kPL_map"] < 0.05

    def test_output_keys_present(self):
        """Returned dict must contain kPL_map, kPL_std_map, and r2_map."""
        sim = self._simulate()
        result = fit_kPL(sim["pyruvate_signal"], sim["lactate_signal"], tr_s=3.0, outdir="")
        assert "kPL_map" in result
        assert "kPL_std_map" in result
        assert "r2_map" in result

    def test_r2_in_unit_interval(self):
        """R² must be in [0, 1] for any input."""
        sim = self._simulate(kPL=0.04)
        result = fit_kPL(sim["pyruvate_signal"], sim["lactate_signal"], tr_s=3.0, outdir="")
        r2 = result["r2_map"]
        assert 0.0 <= r2 <= 1.0, f"R²={r2} is outside [0, 1]."

    def test_kPL_std_nonnegative(self):
        """Standard deviation of kPL must not be negative."""
        sim = self._simulate(kPL=0.06)
        result = fit_kPL(sim["pyruvate_signal"], sim["lactate_signal"], tr_s=3.0, outdir="")
        assert result["kPL_std_map"] >= 0.0

    def test_4d_output_shape(self):
        """4-D input should produce maps with the correct spatial shape."""
        nx, ny, nz, nt = 2, 2, 1, 20
        rng = np.random.default_rng(0)
        pyr4 = rng.random((nx, ny, nz, nt)).astype(np.float64)
        # Create a plausible lactate by applying small exchange
        lac4 = pyr4 * 0.1
        result = fit_kPL(pyr4, lac4, tr_s=3.0, outdir="")
        assert result["kPL_map"].shape == (nx, ny, nz)
        assert result["kPL_std_map"].shape == (nx, ny, nz)
        assert result["r2_map"].shape == (nx, ny, nz)

    def test_mask_zeros_outside_region(self):
        """Voxels outside the mask should have kPL=0 in the output map."""
        nx, ny, nz, nt = 3, 3, 1, 20
        sim = self._simulate(kPL=0.05, n=nt)
        pyr4 = np.tile(sim["pyruvate_signal"], (nx, ny, nz, 1))
        lac4 = np.tile(sim["lactate_signal"], (nx, ny, nz, 1))
        mask = np.zeros((nx, ny, nz), dtype=bool)
        mask[1, 1, 0] = True  # Only centre voxel active
        result = fit_kPL(pyr4, lac4, tr_s=3.0, mask=mask, outdir="")
        assert result["kPL_map"][0, 0, 0] == pytest.approx(0.0)
        assert result["kPL_map"][1, 1, 0] > 0.0


# ============================================================================
# TestComputeAER
# ============================================================================


class TestComputeAER:
    """Tests for compute_apparent_exchange_rate."""

    def test_zero_lactate_gives_zero_aer(self):
        """Zero lactate signal must yield AER = 0."""
        pyr = np.linspace(1.0, 0.2, 20)
        lac = np.zeros(20)
        aer = compute_apparent_exchange_rate(pyr, lac, tr_s=3.0)
        assert aer == pytest.approx(0.0, abs=1e-12)

    def test_aer_positive_for_nonzero_exchange(self):
        """Non-zero lactate and pyruvate signals should yield a positive AER."""
        sim = simulate_hp_exchange(kPL=0.05, n_timepoints=20, tr_s=3.0)
        aer = compute_apparent_exchange_rate(
            sim["pyruvate_signal"], sim["lactate_signal"], tr_s=3.0
        )
        assert aer > 0.0

    def test_aer_increases_with_kPL(self):
        """Higher kPL should produce a higher AER (monotone relationship)."""
        tr = 3.0
        n = 20
        aer_low = compute_apparent_exchange_rate(
            **{
                k: v
                for k, v in simulate_hp_exchange(kPL=0.02, n_timepoints=n, tr_s=tr).items()
                if k in ("pyruvate_signal", "lactate_signal")
            },
            tr_s=tr,
        )
        aer_high = compute_apparent_exchange_rate(
            **{
                k: v
                for k, v in simulate_hp_exchange(kPL=0.10, n_timepoints=n, tr_s=tr).items()
                if k in ("pyruvate_signal", "lactate_signal")
            },
            tr_s=tr,
        )
        assert aer_high > aer_low, (
            f"Expected AER to increase with kPL; got low={aer_low:.4f} high={aer_high:.4f}"
        )

    def test_zero_pyruvate_returns_zero(self):
        """Zero pyruvate AUC must not raise and must return 0."""
        pyr = np.zeros(15)
        lac = np.zeros(15)
        aer = compute_apparent_exchange_rate(pyr, lac, tr_s=3.0)
        assert aer == pytest.approx(0.0)


# ============================================================================
# TestCorrectT1Relaxation
# ============================================================================


class TestCorrectT1Relaxation:
    """Tests for correct_t1_relaxation."""

    def test_output_shape_preserved(self):
        """Output shape must match the input shape."""
        sig = np.linspace(1.0, 0.1, 25)
        corrected = correct_t1_relaxation(sig, t1_s=30.0, tr_s=2.0)
        assert corrected.shape == sig.shape

    def test_pure_t1_decay_gives_flat_corrected(self):
        """A signal that is exactly an exp(-t/T1) decay should correct to a flat array."""
        t1 = 30.0
        tr = 3.0
        n = 20
        t = np.arange(n) * tr
        sig = np.exp(-t / t1)  # pure T1 decay
        corrected = correct_t1_relaxation(sig, t1_s=t1, tr_s=tr)
        np.testing.assert_allclose(corrected, np.ones(n), rtol=1e-10)

    def test_overcorrection_grows_signal(self):
        """Using a T1 shorter than the true decay should over-correct, making
        the corrected signal grow over time."""
        t1_true = 30.0
        t1_short = 10.0  # shorter T1 → more aggressive correction
        tr = 3.0
        n = 20
        t = np.arange(n) * tr
        sig = np.exp(-t / t1_true)
        corrected = correct_t1_relaxation(sig, t1_s=t1_short, tr_s=tr)
        # The corrected signal must be monotonically increasing
        assert np.all(np.diff(corrected) >= -1e-14), (
            "Over-corrected signal should grow (or at least not fall) with time."
        )

    def test_t0_is_unchanged(self):
        """The correction envelope at t=0 is exp(0)=1, so signal[0] is unchanged."""
        sig = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        corrected = correct_t1_relaxation(sig, t1_s=20.0, tr_s=2.0)
        assert corrected[0] == pytest.approx(sig[0])


# ============================================================================
# TestHPResult
# ============================================================================


class TestHPResult:
    """Tests for the HPResult dataclass."""

    def test_dataclass_instantiation(self):
        """HPResult should instantiate without error given required fields."""
        kpl = np.array([0.05, 0.06])
        std = np.array([0.01, 0.01])
        result = HPResult(kPL_map=kpl, kPL_std_map=std)
        np.testing.assert_array_equal(result.kPL_map, kpl)
        np.testing.assert_array_equal(result.kPL_std_map, std)

    def test_method_field_default(self):
        """Default method should be 'bloch_mcconnell'."""
        result = HPResult(
            kPL_map=np.array([0.05]),
            kPL_std_map=np.array([0.01]),
        )
        assert result.method == "bloch_mcconnell"

    def test_aer_map_optional_none(self):
        """aer_map should default to None when not provided."""
        result = HPResult(
            kPL_map=np.zeros(5),
            kPL_std_map=np.zeros(5),
        )
        assert result.aer_map is None

    def test_method_field_custom(self):
        """HPResult should accept a custom method string."""
        result = HPResult(
            kPL_map=np.zeros(3),
            kPL_std_map=np.zeros(3),
            method="two_site_exchange",
        )
        assert result.method == "two_site_exchange"
