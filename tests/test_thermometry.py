"""
Tests for mri_thermometry — PRF-shift, T1-based, referenceless correction,
and CEM43 thermal dose.  All tests use synthetic NumPy data; no file I/O.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from mri_suite.mapping.thermometry.mri_thermometry import (
    ThermometryResult,
    apply_referenceless_correction,
    compute_prf_temperature,
    compute_t1_temperature,
    compute_thermal_dose,
)

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------
_ALPHA = -0.01e-6  # ppm/C -> dimensionless
_GAMMA = 42.577e6  # Hz/T
_B0 = 3.0  # T
_TE = 0.020  # s
_DT1_DT = 1.4  # ms/C


def _prf_denom(b0: float = _B0, te: float = _TE) -> float:
    """Denominator of the PRF formula for given B0 and TE."""
    return _ALPHA * _GAMMA * b0 * te * 2.0 * math.pi


# ============================================================================
# TestComputePRFTemperature
# ============================================================================


class TestComputePRFTemperature:
    """PRF-shift thermometry."""

    def test_zero_phase_difference_gives_zero_deltaT(self):
        """Identical phase_series and phase_reference => ΔT = 0 everywhere."""
        rng = np.random.default_rng(1)
        phase_ref = rng.uniform(-math.pi, math.pi, (4, 4, 3))
        out = compute_prf_temperature(
            phase_ref.copy(),
            phase_ref,
            te_s=_TE,
            b0_T=_B0,
            outdir="",
        )
        np.testing.assert_allclose(
            out["delta_temperature"],
            0.0,
            atol=1e-5,
            err_msg="Zero phase difference must give zero temperature change.",
        )

    def test_known_phase_recovers_expected_deltaT(self):
        """
        Uniform Δφ = 0.3 rad on a 1×1×1 volume must return the analytically
        computed ΔT.

        ΔT = Δφ / (α · γ · B0 · TE · 2π)
           = 0.3 / (-0.01e-6 * 42.577e6 * 3.0 * 0.020 * 2π)
        """
        delta_phi = 0.3  # rad
        expected_delta_T = delta_phi / _prf_denom(_B0, _TE)

        phase_ref = np.zeros((1, 1, 1))
        phase_series = np.full((1, 1, 1), delta_phi)

        out = compute_prf_temperature(
            phase_series,
            phase_ref,
            te_s=_TE,
            b0_T=_B0,
            outdir="",
        )
        np.testing.assert_allclose(
            float(out["delta_temperature"][0, 0, 0]),
            expected_delta_T,
            rtol=1e-5,
            err_msg="Known phase should recover the exact analytical ΔT.",
        )

    def test_output_shape_matches_spatial_dims_series(self):
        """4-D input (x,y,z,t) returns (x,y,z,t) temperature map."""
        phase_ref = np.zeros((5, 6, 4))
        phase_ser = np.zeros((5, 6, 4, 8))
        out = compute_prf_temperature(
            phase_ser,
            phase_ref,
            te_s=_TE,
            b0_T=_B0,
            outdir="",
        )
        assert out["delta_temperature"].shape == (5, 6, 4, 8)

    def test_output_shape_matches_spatial_dims_single(self):
        """3-D input (x,y,z) returns (x,y,z) temperature map."""
        phase_ref = np.zeros((5, 6, 4))
        phase_ser = np.zeros((5, 6, 4))
        out = compute_prf_temperature(
            phase_ser,
            phase_ref,
            te_s=_TE,
            b0_T=_B0,
            outdir="",
        )
        assert out["delta_temperature"].shape == (5, 6, 4)

    def test_mask_zeros_outside_roi(self):
        """Voxels outside the mask must be set to zero ΔT."""
        phase_ref = np.zeros((4, 4, 2))
        delta_phi = 0.5
        phase_ser = np.full((4, 4, 2), delta_phi)

        mask = np.zeros((4, 4, 2), dtype=bool)
        mask[0, 0, 0] = True  # only one voxel inside

        out = compute_prf_temperature(
            phase_ser,
            phase_ref,
            te_s=_TE,
            b0_T=_B0,
            mask=mask,
            outdir="",
        )
        dT = out["delta_temperature"]

        # Inside voxel must be non-zero (|ΔT| > 0)
        assert abs(float(dT[0, 0, 0])) > 0.0, "Masked-in voxel should have non-zero ΔT."
        # All outside voxels must be zero
        outside = ~mask
        np.testing.assert_array_equal(
            dT[outside],
            0.0,
            err_msg="Voxels outside mask must be zero.",
        )

    def test_b0_scaling_halves_deltaT(self):
        """
        Doubling B0 must halve ΔT for the same Δφ and TE.

        ΔT ∝ 1/B0  (everything else fixed).
        """
        phase_ref = np.zeros((2, 2, 2))
        phase_ser = np.full((2, 2, 2), 0.4)

        out_b0 = compute_prf_temperature(
            phase_ser,
            phase_ref,
            te_s=_TE,
            b0_T=_B0,
            outdir="",
        )
        out_2b0 = compute_prf_temperature(
            phase_ser,
            phase_ref,
            te_s=_TE,
            b0_T=_B0 * 2,
            outdir="",
        )

        dT_b0 = float(out_b0["delta_temperature"][0, 0, 0])
        dT_2b0 = float(out_2b0["delta_temperature"][0, 0, 0])

        np.testing.assert_allclose(
            abs(dT_2b0),
            abs(dT_b0) / 2.0,
            rtol=1e-5,
            err_msg="Doubling B0 should halve ΔT (PRF formula).",
        )


# ============================================================================
# TestComputeT1Temperature
# ============================================================================


class TestComputeT1Temperature:
    """T1-based thermometry."""

    def test_zero_t1_change_gives_zero_deltaT(self):
        """Identical t1_series and t1_reference => ΔT = 0 everywhere."""
        t1_ref = np.full((4, 4, 3), 1000.0)  # ms
        out = compute_t1_temperature(
            t1_ref.copy(),
            t1_ref,
            outdir="",
        )
        np.testing.assert_allclose(
            out["delta_temperature"],
            0.0,
            atol=1e-6,
            err_msg="Zero T1 change must give zero temperature change.",
        )

    def test_known_t1_change_recovers_deltaT(self):
        """
        ΔT1 = 7.0 ms with dT1/dT = 1.4 ms/°C must return ΔT = 5.0 °C exactly.
        """
        t1_ref = np.full((1, 1, 1), 1000.0)
        t1_ser = np.full((1, 1, 1), 1007.0)  # +7 ms

        out = compute_t1_temperature(
            t1_ser,
            t1_ref,
            dt1_dt_ms_per_C=_DT1_DT,
            outdir="",
        )
        np.testing.assert_allclose(
            float(out["delta_temperature"][0, 0, 0]),
            5.0,
            rtol=1e-6,
            err_msg="ΔT1=7 ms / (1.4 ms/°C) must equal exactly 5.0 °C.",
        )

    def test_output_shape_correct_series(self):
        """4-D T1 series returns 4-D temperature map."""
        t1_ref = np.ones((3, 3, 2)) * 800.0
        t1_ser = np.ones((3, 3, 2, 5)) * 810.0
        out = compute_t1_temperature(
            t1_ser,
            t1_ref,
            outdir="",
        )
        assert out["delta_temperature"].shape == (3, 3, 2, 5)

    def test_negative_t1_change_gives_negative_deltaT(self):
        """A T1 decrease (e.g. cooling after heating) must give negative ΔT."""
        t1_ref = np.full((2, 2, 2), 1000.0)
        t1_ser = np.full((2, 2, 2), 990.0)  # −10 ms

        out = compute_t1_temperature(
            t1_ser,
            t1_ref,
            dt1_dt_ms_per_C=_DT1_DT,
            outdir="",
        )
        assert (out["delta_temperature"] < 0).all(), (
            "Negative ΔT1 must produce negative temperature change."
        )

    def test_delta_t1_ms_key_correct(self):
        """The delta_t1_ms output must equal t1_series − t1_reference."""
        t1_ref = np.full((2, 2, 2), 900.0)
        t1_ser = np.full((2, 2, 2), 914.0)  # +14 ms

        out = compute_t1_temperature(t1_ser, t1_ref, outdir="")
        np.testing.assert_allclose(
            out["delta_t1_ms"],
            14.0,
            atol=1e-4,
            err_msg="delta_t1_ms must equal t1_series - t1_reference.",
        )


# ============================================================================
# TestApplyReferencelessCorrection
# ============================================================================


class TestApplyReferencelessCorrection:
    """Background drift correction."""

    def test_background_correction_removes_mean_drift(self):
        """
        After correction the mean temperature in the background ROI must
        be approximately zero.
        """
        delta_T = np.zeros((5, 5, 3))
        delta_T[2, 2, 1] = 10.0  # simulated hot spot

        # Background: a 2×2 corner with a known drift
        bg_mask = np.zeros((5, 5, 3), dtype=bool)
        bg_mask[0:2, 0:2, :] = True
        delta_T[0:2, 0:2, :] = 2.5  # drift

        out = apply_referenceless_correction(delta_T, bg_mask)
        corrected = out["corrected_temperature"]

        bg_mean_after = float(np.mean(corrected[bg_mask]))
        np.testing.assert_allclose(
            bg_mean_after,
            0.0,
            atol=1e-5,
            err_msg="Background mean must be ~0 after drift correction.",
        )

    def test_cold_background_returns_zero_correction(self):
        """
        If the background ROI is already at 0 °C, drift_correction_C must
        be 0 and the map must be unchanged.
        """
        delta_T = np.array([[[1.0, 2.0], [3.0, 4.0]]])  # shape (1,2,2)
        bg_mask = np.zeros((1, 2, 2), dtype=bool)
        bg_mask[0, 0, 0] = True  # background voxel at ΔT = 1.0
        # Override that voxel to be 0
        delta_T_copy = delta_T.copy()
        delta_T_copy[0, 0, 0] = 0.0

        out = apply_referenceless_correction(delta_T_copy, bg_mask)
        assert out["drift_correction_C"] == pytest.approx(0.0, abs=1e-7), (
            "Cold background must report zero drift."
        )

    def test_output_shape_preserved(self):
        """Corrected temperature must have the same shape as the input."""
        shape = (6, 7, 4)
        delta_T = np.random.default_rng(42).uniform(-5, 5, shape)
        bg_mask = np.zeros(shape, dtype=bool)
        bg_mask[0, :, :] = True

        out = apply_referenceless_correction(delta_T, bg_mask)
        assert out["corrected_temperature"].shape == shape, "Output shape must match input shape."

    def test_drift_value_equals_background_mean(self):
        """drift_correction_C must equal the mean of background voxels."""
        delta_T = np.full((3, 3, 3), 5.0)
        bg_mask = np.zeros((3, 3, 3), dtype=bool)
        bg_mask[1, 1, :] = True  # 3 voxels all at 5.0 C

        out = apply_referenceless_correction(delta_T, bg_mask)
        assert out["drift_correction_C"] == pytest.approx(5.0, rel=1e-6), (
            "drift_correction_C must equal the mean of background voxels."
        )


# ============================================================================
# TestComputeThermalDose
# ============================================================================


class TestComputeThermalDose:
    """CEM43 thermal dose computation."""

    def test_zero_temperature_series_gives_zero_cem43(self):
        """
        At T = 0 °C the CEM43 contribution is 0.25^43 ≈ 1e-26 min per
        minute (Sapareto & Dewey 1984: R = 0.25 below 43 °C), i.e.
        negligibly small but not mathematically zero.
        """
        temp = np.zeros((2, 2, 2, 1))  # 0 °C — effectively zero dose
        out = compute_thermal_dose(temp, dt_s=1.0)
        assert out["max_cem43"] < 1e-10, "CEM43 must be negligibly small at T = 0 °C."

    def test_known_temperature_gives_known_cem43(self):
        """
        Single voxel, T = 45 °C, dt_s = 60 s, n_steps = 1
        (Sapareto & Dewey 1984: R = 0.5 for T >= 43 °C):
            CEM43 = 0.5^(43 - 45) * 1 min = 4 min
        """
        expected_cem43 = 4.0  # min (exact)

        temp = np.full((1, 1, 1, 1), 45.0)
        out = compute_thermal_dose(temp, dt_s=60.0)

        np.testing.assert_allclose(
            float(out["cem43"][0, 0, 0]),
            expected_cem43,
            rtol=1e-6,
            err_msg="CEM43 at 45 °C for 1 minute must equal 4 min.",
        )

    @pytest.mark.parametrize(
        ("temp_c", "minutes", "expected_cem43"),
        [
            (43.0, 10.0, 10.0),  # reference temperature: 1:1
            (44.0, 1.0, 2.0),  # R = 0.5 at/above 43 °C
            (42.0, 4.0, 1.0),  # R = 0.25 below 43 °C
            (41.0, 16.0, 1.0),
            (46.0, 1.0, 8.0),
        ],
    )
    def test_sapareto_dewey_equivalences(self, temp_c, minutes, expected_cem43):
        """Constant-temperature equivalences from Sapareto & Dewey (1984),
        Int J Radiat Oncol Biol Phys 10:787 (R = 0.5 for T >= 43 °C,
        R = 0.25 below), split into 1-s frames."""
        n = int(minutes * 60)
        temp = np.full((1, 1, 1, n), temp_c)
        out = compute_thermal_dose(temp, dt_s=1.0)
        assert out["max_cem43"] == pytest.approx(expected_cem43, rel=1e-5)

    def test_mixed_history_sums_segments(self):
        """Piecewise history: 2 min at 42 °C + 1 min at 45 °C
        = 2*0.25 + 1*4 = 4.5 min."""
        temp = np.array([42.0, 42.0, 45.0]).reshape(1, 1, 1, 3)
        out = compute_thermal_dose(temp, dt_s=60.0)
        assert out["max_cem43"] == pytest.approx(4.5, rel=1e-6)

    def test_lethal_mask_only_where_cem43_above_240(self):
        """
        lethal_mask must be True only at voxels with CEM43 ≥ 240 min.
        We arrange a volume where voxel A accumulates > 240 min and voxel B
        does not.
        """
        # Voxel A: T=50 °C for 1 step of dt_s = 3600 s (1 h)
        # R=0.5, 0.5^(43-50) = 2^7 = 128 → *60 min = 7680 min
        # Voxel B: T=37 °C for same step => 0.25^6 * 60 ≈ 0.0146 min << 240

        temp = np.zeros((2, 1, 1, 1))
        temp[0, 0, 0, 0] = 50.0  # voxel A — very hot
        temp[1, 0, 0, 0] = 37.0  # voxel B — body temp

        out = compute_thermal_dose(temp, dt_s=3600.0)

        assert out["lethal_mask"][0, 0, 0], "Hot voxel must be lethal (CEM43 >= 240)."
        assert not out["lethal_mask"][1, 0, 0], "Body-temp voxel must NOT be lethal."

    def test_cem43_increases_with_temperature(self):
        """Higher temperature must produce larger CEM43 for the same exposure."""
        temp_warm = np.full((1, 1, 1, 3), 44.0)  # slightly above 43
        temp_hot = np.full((1, 1, 1, 3), 50.0)  # well above 43

        out_warm = compute_thermal_dose(temp_warm, dt_s=10.0)
        out_hot = compute_thermal_dose(temp_hot, dt_s=10.0)

        assert out_hot["max_cem43"] > out_warm["max_cem43"], (
            "Higher temperature must yield higher CEM43."
        )

    def test_mask_zeros_cem43_outside_roi(self):
        """Voxels outside mask must have CEM43 = 0 regardless of temperature."""
        temp = np.full((3, 3, 3, 4), 50.0)  # high temperature everywhere
        mask = np.zeros((3, 3, 3), dtype=bool)
        mask[1, 1, 1] = True  # only centre voxel is valid

        out = compute_thermal_dose(temp, dt_s=30.0, mask=mask)
        outside = ~mask
        np.testing.assert_array_equal(
            out["cem43"][outside],
            0.0,
            err_msg="CEM43 must be zero outside mask.",
        )
        assert out["cem43"][1, 1, 1] > 0.0, "Masked-in voxel must have CEM43 > 0."

    def test_cem43_output_shape_matches_spatial_dims(self):
        """cem43 output must have the spatial shape (x, y, z)."""
        temp = np.ones((5, 4, 3, 10)) * 37.0
        out = compute_thermal_dose(temp, dt_s=1.0)
        assert out["cem43"].shape == (5, 4, 3)


# ============================================================================
# TestThermometryResult
# ============================================================================


class TestThermometryResult:
    """ThermometryResult dataclass."""

    def test_dataclass_instantiation_prf(self):
        """PRF ThermometryResult must store method and b0_T correctly."""
        delta_T = np.zeros((4, 4, 3))
        result = ThermometryResult(
            delta_temperature=delta_T,
            method="prf",
            b0_T=3.0,
        )
        assert result.method == "prf"
        assert result.b0_T == pytest.approx(3.0)
        assert result.cem43 is None
        np.testing.assert_array_equal(result.delta_temperature, delta_T)

    def test_dataclass_instantiation_t1(self):
        """T1 ThermometryResult must store method and optional cem43."""
        delta_T = np.ones((3, 3, 2)) * 5.0
        cem43 = np.ones((3, 3, 2)) * 1.0
        result = ThermometryResult(
            delta_temperature=delta_T,
            method="t1",
            b0_T=None,
            cem43=cem43,
        )
        assert result.method == "t1"
        assert result.b0_T is None
        np.testing.assert_array_equal(result.cem43, cem43)

    def test_dataclass_defaults(self):
        """b0_T and cem43 default to None when not supplied."""
        result = ThermometryResult(
            delta_temperature=np.zeros((2, 2, 2)),
            method="prf",
        )
        assert result.b0_T is None
        assert result.cem43 is None
