"""
test_group_analysis.py — Tests for group_analysis module
=========================================================
All tests use synthetic in-memory data (8×8×8 spatial grids, N=10 subjects).
No NIfTI files, no ANTs I/O, and no network access required.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats as scipy_stats

# Module under test
from mri_suite.analysis.group_analysis import (
    GroupAnalysis,
    effect_size_interpretation,
    fdr_correction,
    permutation_test,
    roi_mixed_effects,
    tfce,
    voxelwise_paired_change,
    voxelwise_ttest,
)

# ── Shared fixtures ───────────────────────────────────────────────────────────

SHAPE = (8, 8, 8)
N = 10
RNG = np.random.default_rng(0)


def _full_mask() -> np.ndarray:
    return np.ones(SHAPE, dtype=bool)


def _half_mask() -> np.ndarray:
    """Only the first four slices along x are True."""
    m = np.zeros(SHAPE, dtype=bool)
    m[:4, :, :] = True
    return m


# ============================================================================
# TestVoxelwiseTtest
# ============================================================================

class TestVoxelwiseTtest:

    def _make_groups(self, mean_a=1500.0, mean_b=1500.0, std=50.0):
        """Return (group_a, group_b, mask) with known means."""
        rng = np.random.default_rng(1)
        group_a = rng.normal(mean_a, std, (*SHAPE, N))
        group_b = rng.normal(mean_b, std, (*SHAPE, N))
        return group_a, group_b, _full_mask()

    def test_tstat_matches_scipy_spot_check(self):
        """t-value at a specific voxel must match scipy.stats.ttest_ind."""
        group_a, group_b, mask = self._make_groups(mean_a=1500, mean_b=1400)
        result = voxelwise_ttest(group_a, group_b, mask)

        vox = (2, 3, 4)
        a_vox = group_a[vox]   # (N,)
        b_vox = group_b[vox]

        t_expected, _ = scipy_stats.ttest_ind(a_vox, b_vox)
        assert abs(result["t_map"][vox] - t_expected) < 1e-6

    def test_paired_identical_data_t_zero(self):
        """Paired t-test on identical arrays must yield t ≈ 0 or NaN everywhere.

        scipy.stats.ttest_rel returns NaN (0/0) when all differences are zero,
        which is the statistically correct behaviour.  We accept both 0.0 and
        NaN as evidence of 'no difference'.
        """
        rng = np.random.default_rng(2)
        data = rng.normal(1000, 30, (*SHAPE, N))
        mask = _full_mask()
        result = voxelwise_ttest(data, data, mask, paired=True)
        t_in_mask = result["t_map"][mask]
        # Accept both 0.0 (perfect cancellation) and NaN (scipy 0/0 path).
        assert np.all((t_in_mask == 0.0) | np.isnan(t_in_mask)), (
            "Paired t-test on identical data should give t=0 or NaN everywhere"
        )

    def test_mask_restricts_output(self):
        """Voxels outside mask must have t=0.0 and p=1.0."""
        group_a, group_b, _ = self._make_groups(mean_a=1500, mean_b=1400)
        mask = _half_mask()
        result = voxelwise_ttest(group_a, group_b, mask)

        out_mask = ~mask
        assert np.all(result["t_map"][out_mask] == 0.0), \
            "t_map should be 0.0 outside mask"
        assert np.all(result["p_map"][out_mask] == 1.0), \
            "p_map should be 1.0 outside mask"

    def test_alternative_greater(self):
        """alternative='greater' p-values differ from two-sided."""
        group_a, group_b, mask = self._make_groups(mean_a=1500, mean_b=1400)
        r_two = voxelwise_ttest(group_a, group_b, mask, alternative="two-sided")
        r_gt  = voxelwise_ttest(group_a, group_b, mask, alternative="greater")
        # p_greater ≤ p_two-sided for positive t
        vox = (0, 0, 0)
        assert r_gt["p_map"][vox] <= r_two["p_map"][vox] + 1e-9

    def test_cohen_d_sign_correct(self):
        """Cohen's d sign should be positive when group_a > group_b."""
        group_a, group_b, mask = self._make_groups(mean_a=1600, mean_b=1400)
        result = voxelwise_ttest(group_a, group_b, mask)
        # The mean of the cohen_d map inside the mask should be positive
        d_in = result["cohen_d_map"][mask]
        assert float(np.mean(d_in)) > 0.0, \
            "Cohen's d should be positive when group_a has higher mean"


# ============================================================================
# TestPermutationTest
# ============================================================================

class TestPermutationTest:

    def test_identical_groups_mostly_nonsignificant(self):
        """When groups are identical, most voxels should have p > 0.05."""
        rng = np.random.default_rng(10)
        data = rng.normal(1000, 30, (*SHAPE, N))
        result = permutation_test(data, data, _full_mask(), n_perms=200,
                                  seed=42)
        sig_fraction = np.mean(result["p_perm"][_full_mask()] < 0.05)
        # Under the null we expect ≤ 5 % significant voxels (±noise with 200 perms)
        assert sig_fraction < 0.30, \
            f"Too many significant voxels under null: {sig_fraction:.2f}"

    def test_different_groups_significant(self):
        """Groups with large mean difference should yield many p < 0.05."""
        rng = np.random.default_rng(11)
        group_a = rng.normal(2000, 10, (*SHAPE, N))
        group_b = rng.normal(1000, 10, (*SHAPE, N))
        result = permutation_test(group_a, group_b, _full_mask(), n_perms=200,
                                  seed=42)
        sig_fraction = np.mean(result["p_perm"][_full_mask()] < 0.05)
        assert sig_fraction > 0.80, \
            f"Expected most voxels significant; got {sig_fraction:.2f}"

    def test_max_null_distribution_length(self):
        """max_null_distribution must have exactly n_perms entries."""
        rng = np.random.default_rng(12)
        data = rng.normal(1000, 30, (*SHAPE, N))
        n_perms = 150
        result = permutation_test(data, data, _full_mask(), n_perms=n_perms,
                                  seed=0)
        assert result["max_null_distribution"].shape == (n_perms,), \
            "max_null_distribution length must equal n_perms"


# ============================================================================
# TestFDRCorrection
# ============================================================================

class TestFDRCorrection:

    def test_all_p_one_no_significant_voxels(self):
        """All p=1.0 → no voxel should survive BH correction."""
        p_map = np.ones(SHAPE, dtype=float)
        result = fdr_correction(p_map, _full_mask(), alpha=0.05)
        assert not result["significant_mask"].any(), \
            "No voxels should be significant when all p=1.0"

    def test_all_p_tiny_all_significant(self):
        """All p=0.001 → all in-mask voxels should survive BH correction."""
        p_map = np.full(SHAPE, 0.001, dtype=float)
        result = fdr_correction(p_map, _full_mask(), alpha=0.05)
        assert result["significant_mask"][_full_mask()].all(), \
            "All voxels should be significant when all p=0.001"

    def test_bh_threshold_formula(self):
        """BH threshold follows k·alpha/m for a simple hand-crafted example."""
        mask = np.zeros(SHAPE, dtype=bool)
        mask[0, 0, :4] = True   # exactly 4 in-mask voxels
        p_map = np.ones(SHAPE, dtype=float)
        # Assign p-values: 0.01, 0.02, 0.04, 0.10
        in_vox = list(zip(*np.where(mask)))
        vals = [0.01, 0.02, 0.04, 0.10]
        for (x, y, z), v in zip(in_vox, vals):
            p_map[x, y, z] = v

        result = fdr_correction(p_map, mask, alpha=0.05, method="bh")
        # m=4, alpha=0.05
        # rank 1: p(1)=0.01 <= 1*0.05/4=0.0125  ✓
        # rank 2: p(2)=0.02 <= 2*0.05/4=0.025   ✓
        # rank 3: p(3)=0.04 <= 3*0.05/4=0.0375  ✗ → threshold = rank2 = 0.025
        # Voxels with p ≤ 0.025 should be significant (first two)
        sig = result["significant_mask"]
        sig_vals = [p_map[x, y, z] for (x, y, z) in in_vox if sig[x, y, z]]
        assert all(v <= 0.025 for v in sig_vals), \
            f"Unexpected significant p-values: {sig_vals}"

    def test_bonferroni_effective_alpha(self):
        """Bonferroni: per-voxel threshold is alpha/m."""
        mask = _full_mask()
        m = int(mask.sum())
        # Set half the voxels to just below alpha/m, rest to 1.0
        p_map = np.ones(SHAPE, dtype=float)
        threshold = 0.05 / m
        p_map[:4, :, :] = threshold * 0.5   # should be significant
        p_map[4:, :, :] = 1.0               # should not be significant
        result = fdr_correction(p_map, mask, alpha=0.05, method="bonferroni")
        sig = result["significant_mask"]
        assert sig[:4, :, :].all(), "Sub-threshold voxels should be significant"
        assert not sig[4:, :, :].any(), \
            "Above-threshold voxels should not be significant"


# ============================================================================
# TestTFCE
# ============================================================================

class TestTFCE:

    def test_zero_tmap_returns_zero_tfce(self):
        """A t-map of all zeros must produce a zero TFCE map."""
        t_map = np.zeros(SHAPE, dtype=float)
        result = tfce(t_map, _full_mask())
        assert np.all(result == 0.0), "TFCE of zero map must be zero"

    def test_positive_cluster_scores_nonzero(self):
        """Voxels in a positive cluster must receive nonzero TFCE scores."""
        t_map = np.zeros(SHAPE, dtype=float)
        t_map[2:6, 2:6, 2:6] = 3.0   # a 4×4×4 cluster of t=3
        result = tfce(t_map, _full_mask(), dh=0.5)
        cluster_scores = result[2:6, 2:6, 2:6]
        assert np.all(cluster_scores > 0.0), \
            "All cluster voxels should have TFCE > 0"
        # Outside the cluster should be zero
        assert result[0, 0, 0] == 0.0, "Non-cluster voxel should have TFCE = 0"

    def test_shape_preserved(self):
        """TFCE output must have the same shape as the input t-map."""
        t_map = np.random.default_rng(3).normal(1, 0.5, SHAPE)
        result = tfce(t_map, _full_mask(), dh=0.5)
        assert result.shape == SHAPE, \
            f"Expected shape {SHAPE}, got {result.shape}"


# ============================================================================
# TestROIMixedEffects
# ============================================================================

class TestROIMixedEffects:

    def _make_rows(self, n_subjects=12, mean_ctrl=1500.0, mean_ms=1300.0,
                   std=30.0, seed=20):
        """Build synthetic QuantSummary-style row dicts for two groups."""
        rng = np.random.default_rng(seed)
        rows = []
        for i in range(n_subjects // 2):
            for sess in ("BL", "FU"):
                rows.append({
                    "subject_id": f"ctrl_{i:02d}",
                    "session_id": sess,
                    "group": "ctrl",
                    "t1_mean": float(rng.normal(mean_ctrl, std)),
                })
        for i in range(n_subjects // 2):
            for sess in ("BL", "FU"):
                rows.append({
                    "subject_id": f"ms_{i:02d}",
                    "session_id": sess,
                    "group": "ms",
                    "t1_mean": float(rng.normal(mean_ms, std)),
                })
        return rows

    def test_clearly_different_groups_significant(self):
        """Groups with large T1 difference should yield p < 0.05."""
        rows = self._make_rows(mean_ctrl=1500, mean_ms=1100, std=20)
        result = roi_mixed_effects(rows, param="t1", group_col="group")
        assert result["p"] < 0.05, \
            f"Expected p < 0.05 for large group difference; got p={result['p']:.4f}"

    def test_same_distribution_nonsignificant(self):
        """Groups drawn from the same distribution should yield p > 0.05."""
        rng = np.random.default_rng(99)
        rows = []
        for i in range(20):
            grp = "A" if i < 10 else "B"
            rows.append({
                "subject_id": f"sub_{i:02d}",
                "session_id": "BL",
                "group": grp,
                "fa_mean": float(rng.normal(0.5, 0.02)),
            })
        result = roi_mixed_effects(rows, param="fa", group_col="group")
        assert result["p"] > 0.05, \
            f"Expected p > 0.05 for null groups; got p={result['p']:.4f}"

    def test_effect_size_interpretation_correct(self):
        """effect_size_interpretation must return expected labels."""
        assert effect_size_interpretation(0.0)  == "negligible"
        assert effect_size_interpretation(0.1)  == "negligible"
        assert effect_size_interpretation(0.3)  == "small"
        assert effect_size_interpretation(0.6)  == "medium"
        assert effect_size_interpretation(1.2)  == "large"
        assert effect_size_interpretation(-0.9) == "large"   # absolute value


# ============================================================================
# TestGroupAnalysis
# ============================================================================

class TestGroupAnalysis:

    def _make_ga(self, seed=30):
        rng = np.random.default_rng(seed)
        mask = _full_mask()
        ga = GroupAnalysis(mask=mask, n_perms=100)
        ga.add_group("ctrl",    rng.normal(1500, 50, (*SHAPE, N)))
        ga.add_group("patient", rng.normal(1400, 50, (*SHAPE, N)))
        return ga

    def test_add_group_stores_data(self):
        """add_group should store the array under the given name."""
        ga = self._make_ga()
        assert "ctrl" in ga._groups, "Group 'ctrl' should be stored"
        assert "patient" in ga._groups, "Group 'patient' should be stored"
        assert ga._groups["ctrl"].shape == (*SHAPE, N)

    def test_run_ttest_returns_expected_keys(self):
        """run_ttest should return a dict with t_map, p_map, df, cohen_d_map."""
        ga = self._make_ga()
        result = ga.run_ttest("ctrl", "patient")
        for key in ("t_map", "p_map", "df", "cohen_d_map"):
            assert key in result, f"Key '{key}' missing from run_ttest result"
        assert result["t_map"].shape == SHAPE

    def test_voxelwise_paired_change_sign(self):
        """mean_change_map sign should reflect followup > baseline."""
        rng = np.random.default_rng(40)
        baseline = rng.normal(1000, 10, (*SHAPE, N))
        # followup is clearly higher everywhere; add noise so paired diffs
        # have non-zero variance and avoid scipy precision-loss warnings.
        followup = baseline + 200.0 + rng.normal(0, 5, baseline.shape)
        mask = _full_mask()
        result = voxelwise_paired_change(baseline, followup, mask)

        mean_chg = result["mean_change_map"][mask]
        assert np.all(mean_chg > 0), \
            "mean_change_map should be positive when followup > baseline"

        pct_chg = result["pct_change_map"][mask]
        # baseline has std=10 so pct_change = 200/baseline varies ≈ ±1 %.
        # Use atol=0.5 to keep the test strict while tolerating the noise.
        assert np.allclose(pct_chg, 20.0, atol=0.5), \
            "pct_change_map should be ~20 % for +200 on baseline 1000"


# ============================================================================
# Max-T FWER permutation test (Nichols & Holmes 2002, Hum Brain Mapp 15:1)
# ============================================================================

class TestPermutationMaxT:

    def test_fwer_under_null_matches_alpha(self):
        """Under H0 (no group difference, 64 voxels) the probability of ANY
        false positive is the nominal level.  With n_perms=199 and p < 0.05
        the exact size is 9/200 = 0.045 (the old per-voxel p gave FWER ≈ 1)."""
        shape = (4, 4, 4)
        mask = np.ones(shape, dtype=bool)
        n_sim = 300
        hits = 0
        for s in range(n_sim):
            rng = np.random.default_rng(1000 + s)
            a = rng.normal(0, 1, (*shape, 6))
            b = rng.normal(0, 1, (*shape, 6))
            r = permutation_test(a, b, mask, n_perms=199, seed=s)
            hits += bool(r["significant_mask"].any())
        fwer = hits / n_sim
        se = np.sqrt(0.045 * 0.955 / n_sim)          # ≈ 0.012
        assert abs(fwer - 0.045) < 3 * se, f"FWER={fwer:.3f}"

    def test_matches_bruteforce_max_abs_t(self):
        """max_null and p_fwer equal an independent brute-force computation
        with scipy.stats.ttest_ind over the same label permutations."""
        shape = (3, 3, 2)
        mask = np.ones(shape, dtype=bool)
        rng = np.random.default_rng(5)
        a = rng.normal(0, 1, (*shape, 5))
        b = rng.normal(0, 1, (*shape, 7))
        a[0, 0, 0] += 2.0
        n_perms, seed = 60, 9
        r = permutation_test(a, b, mask, n_perms=n_perms, seed=seed)

        comb = np.concatenate([a, b], axis=-1).reshape(-1, 12)
        t_obs = scipy_stats.ttest_ind(a.reshape(-1, 5), b.reshape(-1, 7),
                                      axis=1).statistic
        prng = np.random.default_rng(seed)
        null = []
        for _ in range(n_perms):
            perm = prng.permutation(12)
            tp = scipy_stats.ttest_ind(comb[:, perm[:5]], comb[:, perm[5:]],
                                       axis=1).statistic
            null.append(np.max(np.abs(tp)))
        null = np.array(null)
        np.testing.assert_allclose(r["max_null_distribution"], null, rtol=1e-10)
        p_truth = np.array([(1 + np.sum(null >= abs(t))) / (1 + n_perms)
                            for t in t_obs])
        np.testing.assert_allclose(r["p_fwer"].ravel(), p_truth)
        np.testing.assert_allclose(r["p_perm"], r["p_fwer"])

    def test_p_never_zero_and_planted_effect_detected_both_signs(self):
        """Huge effects get p = 1/(n_perms+1), not 0; a negative effect is
        detected by the (default) two-sided test; null voxels are not."""
        shape = (5, 5, 4)
        mask = np.ones(shape, dtype=bool)
        rng = np.random.default_rng(21)
        a = rng.normal(0, 1, (*shape, 10))
        b = rng.normal(0, 1, (*shape, 10))
        a[0, 0, 0] += 6.0
        a[1, 1, 1] -= 6.0
        r = permutation_test(a, b, mask, n_perms=199, seed=1)
        p = r["p_perm"]
        assert p.min() > 0.0
        assert p[0, 0, 0] == pytest.approx(1 / 200)
        assert p[1, 1, 1] == pytest.approx(1 / 200)
        sig = r["significant_mask"]
        assert sig[0, 0, 0] and sig[1, 1, 1]
        assert sig.sum() <= 3
        # FWER p is never smaller than the uncorrected permutation p
        assert np.all(r["p_fwer"] >= r["p_uncorrected"] - 1e-12)
        assert r["p_uncorrected"].min() > 0.0

    def test_one_sided_alternatives(self):
        shape = (3, 3, 3)
        mask = np.ones(shape, dtype=bool)
        rng = np.random.default_rng(4)
        a = rng.normal(0, 1, (*shape, 8))
        b = rng.normal(0, 1, (*shape, 8))
        a[0, 0, 0] -= 6.0
        r_gt = permutation_test(a, b, mask, n_perms=199, alternative="greater")
        r_lt = permutation_test(a, b, mask, n_perms=199, alternative="less")
        assert not r_gt["significant_mask"][0, 0, 0]
        assert r_lt["significant_mask"][0, 0, 0]
        with pytest.raises(ValueError):
            permutation_test(a, b, mask, n_perms=5, alternative="both")
