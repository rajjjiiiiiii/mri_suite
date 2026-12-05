"""
test_liver.py — Tests for liver_mapping (PDFF, R2*, steatosis/iron grading)
============================================================================
All tests use synthetic data; no external files are required except for the
NIfTI-save tests, which write to pytest's tmp_path fixture.
"""
from __future__ import annotations

import numpy as np
import pytest

# ============================================================================
# TestFitR2Star
# ============================================================================

class TestFitR2Star:

    def _make_signal(self, r2star_s: float, te_ms, shape=(4, 4, 2), s0: float = 1000.0):
        """Synthetic mono-exponential magnitude signal."""
        te_s = np.asarray(te_ms) / 1000.0
        decay = np.exp(-te_s * r2star_s)                  # (n_echoes,)
        vol   = np.ones((*shape, len(te_ms)), dtype=np.float32)
        vol  *= (decay * s0)[np.newaxis, np.newaxis, np.newaxis, :]
        return vol

    def test_known_r2star_recovered_within_5pct(self):
        """Known R2*=50 s⁻¹ → recovered value within 5% of truth."""
        from mri_suite.mapping.body.liver_mapping import fit_r2star
        te_ms    = [1.2, 3.6, 6.0, 8.4, 10.8, 13.2]
        true_r2s = 50.0
        vol      = self._make_signal(true_r2s, te_ms)
        out      = fit_r2star(vol, te_ms, outdir="")
        r2s_mean = float(np.mean(out["r2star_map"][out["r2star_map"] > 0]))
        assert abs(r2s_mean - true_r2s) / true_r2s < 0.05

    def test_zero_r2star_no_decay(self):
        """Flat signal (no decay, R2*≈0) → fitted R2* ≈ 0."""
        from mri_suite.mapping.body.liver_mapping import fit_r2star
        te_ms = [1.2, 3.6, 6.0, 8.4]
        # Constant signal → R2* = 0
        vol   = np.ones((4, 4, 2, len(te_ms)), dtype=np.float32) * 500.0
        out   = fit_r2star(vol, te_ms, outdir="")
        # Allow small numerical noise; mean should be very close to 0
        assert float(np.mean(out["r2star_map"])) < 1.0   # < 1 s⁻¹

    def test_mask_restricts_fitting(self):
        """Voxels outside the mask must stay zero in all output maps."""
        from mri_suite.mapping.body.liver_mapping import fit_r2star
        te_ms = [1.2, 3.6, 6.0, 8.4]
        vol   = self._make_signal(80.0, te_ms, shape=(6, 6, 2))
        mask  = np.zeros((6, 6, 2), dtype=bool)
        mask[1:3, 1:3, :] = True
        out   = fit_r2star(vol, te_ms, mask=mask, outdir="")
        assert np.all(out["r2star_map"][~mask] == 0.0)

    def test_output_keys_present(self):
        """Return dict must contain all four expected keys."""
        from mri_suite.mapping.body.liver_mapping import fit_r2star
        te_ms = [1.2, 3.6, 6.0]
        vol   = self._make_signal(30.0, te_ms)
        out   = fit_r2star(vol, te_ms, outdir="")
        for key in ("r2star_map", "t2star_map", "s0_map", "r2star_std_map"):
            assert key in out, f"Missing key: {key}"

    def test_r2star_clipped_at_2000(self):
        """Very fast-decaying signal → R2* clipped at 2000 s⁻¹."""
        from mri_suite.mapping.body.liver_mapping import fit_r2star
        te_ms = [1.2, 3.6, 6.0, 8.4]
        # Extremely large R2* (5000 s⁻¹) makes signal ~ 0 by echo 2
        vol = self._make_signal(5000.0, te_ms)
        # Replace near-zero values with a small positive floor so log works
        vol = np.clip(vol, 1e-3, None)
        out = fit_r2star(vol, te_ms, outdir="")
        assert float(np.max(out["r2star_map"])) <= 2000.0


# ============================================================================
# TestEstimateLIC
# ============================================================================

class TestEstimateLIC:
    """
    Truth comes from the published calibrations, evaluated forwards:

    * Wood JC et al., Blood 2005;106:1460-5 (1.5 T GRE):
      LIC [mg Fe/g dry wt] = 0.0254 * R2* [1/s] + 0.202
    * St Pierre TG et al., Blood 2005;105:855-61 (1.5 T spin-echo R2):
      R2 [1/s] = 6.88 + 26.06 * LIC^0.701 - 0.438 * LIC^1.402

    (Before 2.2 wood2005 applied the inverse of Wood's line, so every
    realistic liver clipped to 40 mg/g; the old tests chose their inputs by
    inverting that same wrong formula and so could not catch it.)
    """

    @pytest.mark.parametrize(
        "r2star, lic_paper",
        [
            (40.0, 0.0254 * 40.0 + 0.202),     # 1.218
            (100.0, 0.0254 * 100.0 + 0.202),   # 2.742
            (250.0, 0.0254 * 250.0 + 0.202),   # 6.552
            (600.0, 0.0254 * 600.0 + 0.202),   # 15.442
        ],
    )
    def test_wood2005_matches_published_line(self, r2star, lic_paper):
        from mri_suite.mapping.body.liver_mapping import estimate_lic
        out = estimate_lic(np.full((2, 2, 1), r2star), field_T=1.5, model="wood2005")
        np.testing.assert_allclose(out["lic_map"], lic_paper, rtol=1e-5)

    def test_wood2005_normal_liver_is_normal(self):
        """Normal liver R2* at 1.5 T (~30-50 1/s) -> LIC ~1-1.5 mg/g, grade 0 (< 1.8)."""
        from mri_suite.mapping.body.liver_mapping import estimate_lic, grade_iron_overload
        r2s = np.linspace(30.0, 50.0, 8).reshape(2, 2, 2)
        out = estimate_lic(r2s, field_T=1.5)              # default model
        assert out["model_used"] == "wood2005"
        assert 0.9 < out["lic_map"].min() and out["lic_map"].max() < 1.5
        assert np.all(out["grade_map"] == 0)
        assert grade_iron_overload(out["lic_map"], np.ones(r2s.shape, bool))["grade"] == 0

    def test_wood2005_is_increasing_and_not_saturated(self):
        """Distinct clinical R2* values must give distinct, increasing LIC (no clip at 40)."""
        from mri_suite.mapping.body.liver_mapping import estimate_lic
        r2s = np.array([30.0, 100.0, 300.0, 800.0]).reshape(4, 1, 1)
        lic = estimate_lic(r2s)["lic_map"].ravel()
        assert np.all(np.diff(lic) > 0)
        assert lic.max() < 40.0

    def test_grade_assignment(self):
        """R2* = 190 1/s -> LIC = 5.03 mg/g (Wood) -> grade 2 (3.2-7.0)."""
        from mri_suite.mapping.body.liver_mapping import estimate_lic
        out = estimate_lic(np.full((4, 4, 2), 190.0), field_T=1.5, model="wood2005")
        assert np.all(out["grade_map"] == 2)

    def test_zero_r2star_gives_intercept_grade_0(self):
        """R2* = 0 -> Wood's intercept 0.202 mg/g -> grade 0."""
        from mri_suite.mapping.body.liver_mapping import estimate_lic
        out = estimate_lic(np.zeros((4, 4, 2)), field_T=1.5, model="wood2005")
        assert int(np.max(out["grade_map"])) == 0
        np.testing.assert_allclose(out["lic_map"], 0.202, rtol=1e-5)

    def test_mask_zeroes_outside(self):
        from mri_suite.mapping.body.liver_mapping import estimate_lic
        mask = np.zeros((2, 2, 1), bool)
        mask[0, 0, 0] = True
        out = estimate_lic(np.full((2, 2, 1), 100.0), mask=mask)
        assert out["lic_map"][0, 0, 0] > 0
        assert np.all(out["lic_map"][~mask] == 0)

    @pytest.mark.parametrize("lic_true", [0.5, 1.0, 3.2, 7.0, 15.0, 30.0])
    def test_st_pierre2005_inverts_published_r2_curve(self, lic_true):
        """R2 from St Pierre's published forward curve -> the LIC it came from."""
        from mri_suite.mapping.body.liver_mapping import estimate_lic
        r2 = 6.88 + 26.06 * lic_true**0.701 - 0.438 * lic_true**1.402
        with pytest.warns(UserWarning, match="R2"):
            out = estimate_lic(np.full((2, 2, 1), r2), model="st_pierre2005")
        np.testing.assert_allclose(out["lic_map"], lic_true, rtol=1e-4)

    def test_st_pierre2005_is_not_the_r2star_formula(self):
        """The R2 curve differs from Wood's R2* line (it used to be identical)."""
        from mri_suite.mapping.body.liver_mapping import estimate_lic
        r = np.full((1, 1, 1), 100.0)
        with pytest.warns(UserWarning):
            sp = float(estimate_lic(r, model="st_pierre2005")["lic_map"].ravel()[0])
        wood = float(estimate_lic(r, model="wood2005")["lic_map"].ravel()[0])
        assert abs(sp - wood) > 1.0

    def test_rydahl2018_coefficients_unchanged(self):
        """rydahl2018 keeps its (unverified) coefficients: LIC = 0.0309 R2* - 0.66."""
        from mri_suite.mapping.body.liver_mapping import estimate_lic
        out = estimate_lic(np.full((2, 2, 1), 100.0), field_T=3.0, model="rydahl2018")
        np.testing.assert_allclose(out["lic_map"], 0.0309 * 100.0 - 0.66, rtol=1e-5)

    def test_unknown_model_raises(self):
        from mri_suite.mapping.body.liver_mapping import estimate_lic
        with pytest.raises(ValueError):
            estimate_lic(np.ones((1, 1, 1)), model="nope")


# ============================================================================
# TestComputePDFFDixon
# ============================================================================

class TestComputePDFFDixon:

    def _make_3echo_magnitude(self, W: float, F: float, shape=(4, 4, 2)):
        """Ideal 3-point Dixon magnitude volume (no R2* decay, no B0)."""
        ip  = W + F       # in-phase  (echo 0 and 2)
        op  = abs(W - F)  # out-of-phase (echo 1)
        vol = np.zeros((*shape, 3), dtype=np.float32)
        vol[..., 0] = ip
        vol[..., 1] = op
        vol[..., 2] = ip
        return vol

    def test_known_water_fat_pdff_within_2pct(self):
        """W=800, F=200 → PDFF = 0.20; recovered within 2% absolute."""
        from mri_suite.mapping.body.liver_mapping import compute_pdff_dixon
        W, F  = 800.0, 200.0
        vol   = self._make_3echo_magnitude(W, F)
        te_ms = [2.3, 3.45, 4.6]
        out   = compute_pdff_dixon(vol, te_ms, b0_T=3.0, outdir="")
        pdff_mean = float(np.mean(out["pdff_map"]))
        expected  = F / (W + F)          # 0.20
        assert abs(pdff_mean - expected) < 0.02

    def test_pdff_in_range_zero_to_one(self):
        """PDFF values must lie in [0, 1] for any synthetic input."""
        from mri_suite.mapping.body.liver_mapping import compute_pdff_dixon
        rng  = np.random.default_rng(42)
        W    = rng.uniform(100, 1000, (4, 4, 2))
        F    = rng.uniform(0,   300, (4, 4, 2))
        ip   = (W + F).astype(np.float32)
        op   = np.abs(W - F).astype(np.float32)
        vol  = np.stack([ip, op, ip], axis=-1)
        out  = compute_pdff_dixon(vol, [2.3, 3.45, 4.6], b0_T=3.0, outdir="")
        assert float(np.min(out["pdff_map"])) >= 0.0
        assert float(np.max(out["pdff_map"])) <= 1.0 + 1e-6

    def test_output_keys_present(self):
        """Return dict must contain all five expected keys."""
        from mri_suite.mapping.body.liver_mapping import compute_pdff_dixon
        vol = self._make_3echo_magnitude(700.0, 100.0)
        out = compute_pdff_dixon(vol, [2.3, 3.45, 4.6], b0_T=3.0, outdir="")
        for key in ("pdff_map", "water_map", "fat_map", "r2star_map", "field_map_hz"):
            assert key in out, f"Missing key: {key}"

    def test_pure_water_pdff_near_zero(self):
        """Pure water signal (F=0) → PDFF ≈ 0."""
        from mri_suite.mapping.body.liver_mapping import compute_pdff_dixon
        vol = self._make_3echo_magnitude(W=1000.0, F=0.0)
        out = compute_pdff_dixon(vol, [2.3, 3.45, 4.6], b0_T=3.0, outdir="")
        pdff_mean = float(np.mean(out["pdff_map"]))
        assert pdff_mean == pytest.approx(0.0, abs=0.02)


# ============================================================================
# TestGradeHepaticSteatosis
# ============================================================================

class TestGradeHepaticSteatosis:

    def _uniform_pdff_vol(self, pdff_frac: float, shape=(4, 4, 2)):
        """Uniform PDFF volume (values in [0, 1])."""
        return np.full(shape, pdff_frac, dtype=np.float32)

    def _full_mask(self, shape=(4, 4, 2)):
        return np.ones(shape, dtype=bool)

    def test_pdff_2pct_is_grade_0(self):
        """PDFF = 2% → grade 0 (none, < 5%)."""
        from mri_suite.mapping.body.liver_mapping import grade_hepatic_steatosis
        out = grade_hepatic_steatosis(
            self._uniform_pdff_vol(0.02), self._full_mask()
        )
        assert out["grade"] == 0
        assert out["grade_str"] == "None"
        assert abs(out["mean_pdff_pct"] - 2.0) < 0.01

    def test_pdff_20pct_is_grade_1(self):
        """PDFF = 20% → grade 1 (mild, 5–33%)."""
        from mri_suite.mapping.body.liver_mapping import grade_hepatic_steatosis
        out = grade_hepatic_steatosis(
            self._uniform_pdff_vol(0.20), self._full_mask()
        )
        assert out["grade"] == 1
        assert out["grade_str"] == "Mild"

    def test_pdff_50pct_is_grade_2(self):
        """PDFF = 50% → grade 2 (moderate, 33–66%)."""
        from mri_suite.mapping.body.liver_mapping import grade_hepatic_steatosis
        out = grade_hepatic_steatosis(
            self._uniform_pdff_vol(0.50), self._full_mask()
        )
        assert out["grade"] == 2
        assert out["grade_str"] == "Moderate"

    def test_pdff_70pct_is_grade_3(self):
        """PDFF = 70% → grade 3 (severe, ≥ 66%)."""
        from mri_suite.mapping.body.liver_mapping import grade_hepatic_steatosis
        out = grade_hepatic_steatosis(
            self._uniform_pdff_vol(0.70), self._full_mask()
        )
        assert out["grade"] == 3
        assert out["grade_str"] == "Severe"


# ============================================================================
# TestGradeIronOverload
# ============================================================================

class TestGradeIronOverload:

    def _uniform_lic_vol(self, lic_val: float, shape=(4, 4, 2)):
        return np.full(shape, lic_val, dtype=np.float32)

    def _full_mask(self, shape=(4, 4, 2)):
        return np.ones(shape, dtype=bool)

    def test_lic_0p5_is_grade_0(self):
        """LIC = 0.5 mg/g → grade 0 (normal, 0–1.8)."""
        from mri_suite.mapping.body.liver_mapping import grade_iron_overload
        out = grade_iron_overload(
            self._uniform_lic_vol(0.5), self._full_mask()
        )
        assert out["grade"] == 0
        assert abs(out["mean_lic"] - 0.5) < 0.01

    def test_lic_5p0_is_grade_2(self):
        """LIC = 5.0 mg/g → grade 2 (moderate, 3.2–7.0)."""
        from mri_suite.mapping.body.liver_mapping import grade_iron_overload
        out = grade_iron_overload(
            self._uniform_lic_vol(5.0), self._full_mask()
        )
        assert out["grade"] == 2

    def test_grade_str_not_empty(self):
        """grade_str must be a non-empty string for any LIC value."""
        from mri_suite.mapping.body.liver_mapping import grade_iron_overload
        for lic_val in [0.5, 2.0, 5.0, 10.0, 20.0]:
            out = grade_iron_overload(
                self._uniform_lic_vol(lic_val), self._full_mask()
            )
            assert isinstance(out["grade_str"], str)
            assert len(out["grade_str"]) > 0, (
                f"grade_str is empty for LIC={lic_val}"
            )
