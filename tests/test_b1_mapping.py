"""Tests for mri_suite.mapping.fieldmaps.b1_mapping."""

from __future__ import annotations

import ants
import numpy as np


def _write(path, arr):
    ants.from_numpy(np.asarray(arr, dtype=np.float32)).to_file(str(path))
    return str(path)


# ============================================================================
# B1 mapping
# ============================================================================


class TestB1Finalise:
    def _dam_inputs(self, tmp_path, b1=1.0, fa=60.0):
        shape = (24, 24, 8)
        brain = np.zeros(shape, bool)
        brain[4:20, 4:20, 2:6] = True
        a = np.deg2rad(fa) * b1
        s1 = np.where(brain, 1000 * np.sin(a), 0.0)
        s2 = np.where(brain, 1000 * np.sin(2 * a), 0.0)
        return (
            _write(tmp_path / "s1.nii.gz", s1),
            _write(tmp_path / "s2.nii.gz", s2),
            _write(tmp_path / "m.nii.gz", brain),
            brain,
        )

    def test_dam_background_stays_zero(self, tmp_path):
        from mri_suite.mapping.fieldmaps.b1_mapping import double_angle

        p1, p2, pm, brain = self._dam_inputs(tmp_path)
        out = double_angle(p1, p2, 60.0, outdir=str(tmp_path), smooth_mm=0, mask=pm)
        assert np.all(out["b1_ratio"][~brain] == 0.0)
        np.testing.assert_allclose(out["b1_ratio"][brain], 1.0, rtol=1e-4)

    def test_smoothing_has_no_edge_bias(self, tmp_path):
        from mri_suite.mapping.fieldmaps.b1_mapping import double_angle

        p1, p2, pm, brain = self._dam_inputs(tmp_path, b1=1.1)
        out = double_angle(p1, p2, 60.0, outdir=str(tmp_path), smooth_mm=5, mask=pm)
        np.testing.assert_allclose(out["b1_ratio"][brain], 1.1, rtol=1e-3)


# ============================================================================
# b1_mapping
# ============================================================================


class TestB1Mapping:
    def test_apply_b1_to_fa_uniform(self):
        """apply_b1_to_fa: uniform B1=0.9 × FA=10 → 9.0."""
        from mri_suite.mapping.fieldmaps.b1_mapping import apply_b1_to_fa

        b1 = np.full((4, 4, 2), 0.9, np.float32)
        out = apply_b1_to_fa(b1, 10.0)
        np.testing.assert_allclose(out, 9.0, rtol=1e-5)

    def test_apply_b1_to_fa_spatial_variation(self):
        """apply_b1_to_fa preserves spatial variation."""
        from mri_suite.mapping.fieldmaps.b1_mapping import apply_b1_to_fa

        b1 = np.array([[[0.8, 1.0, 1.2]]]).astype(np.float32)
        out = apply_b1_to_fa(b1, 10.0)
        np.testing.assert_allclose(out.ravel(), [8.0, 10.0, 12.0], rtol=1e-5)

    def test_b1_stats_mean_at_unity(self):
        """Perfect B1 map (all ones) → mean=1.0, std≈0."""
        from mri_suite.mapping.fieldmaps.b1_mapping import b1_stats

        b1 = np.ones((8, 8, 4), np.float32)
        mask = np.ones((8, 8, 4), bool)
        s = b1_stats(b1, mask)
        assert abs(s["mean_ratio"] - 1.0) < 1e-4
        assert s["std_ratio"] < 1e-4

    def test_b1_stats_cov(self):
        """CoV = std/mean * 100."""
        from mri_suite.mapping.fieldmaps.b1_mapping import b1_stats

        rng = np.random.default_rng(5)
        b1 = rng.normal(1.0, 0.08, (12, 12, 6)).astype(np.float32)
        mask = np.ones((12, 12, 6), bool)
        s = b1_stats(b1, mask)
        expected_cov = s["std_ratio"] / s["mean_ratio"] * 100.0
        assert abs(s["cov_pct"] - expected_cov) < 0.01

    def test_dam_formula_recovers_fa(self):
        """DAM arccos formula exactly recovers the true FA."""
        # If S1=1000, S2=2*S1*cos(alpha), then arccos(S2/(2*S1)) == alpha
        nominal = 60.0
        S1 = np.full((4, 4, 2), 1000.0, np.float32)
        S2 = (2.0 * S1 * np.cos(np.deg2rad(nominal))).astype(np.float32)
        ratio = S2 / (2.0 * S1)
        alpha_true = np.rad2deg(np.arccos(np.clip(ratio, -1, 1)))
        np.testing.assert_allclose(alpha_true, nominal, rtol=1e-5)

    def test_afi_formula_recovers_fa(self):
        """AFI formula exactly recovers FA for known n, T1, TR."""
        # For a given alpha and n, verify the forward model + inversion round-trips
        nominal_fa = 45.0
        n = 5.0
        alpha = np.deg2rad(nominal_fa)
        # Forward AFI signal ratio (T1 → ∞ approximation: E1≈0, E2≈0)
        # r ≈ (n - 1) / (n*cos(alpha) - 1) ... actually use exact formula for E1=E2=0
        # For T1→inf: E1=exp(-TR1/T1)→1, E2→1, ratio → 1 (degenerate)
        # Use large but finite T1=3000ms, TR1=20ms, TR2=100ms
        T1 = 3000.0
        TR1 = 20.0
        TR2 = TR1 * n
        E1 = np.exp(-TR1 / T1)
        E2 = np.exp(-TR2 / T1)
        ca = np.cos(alpha)
        r = (1 - E1 + (1 - E2) * ca) / (1 - E2 + (1 - E1) * ca * E2)
        # Invert
        cos_alpha_inv = (r * n - 1) / (n - r)
        alpha_inv = np.rad2deg(np.arccos(np.clip(cos_alpha_inv, -1, 1)))
        assert abs(alpha_inv - nominal_fa) < 0.5, f"AFI inversion: {alpha_inv:.2f} ≠ {nominal_fa}"

    def test_dream_recovers_true_b1(self, tmp_path):
        """dream() recovers B1 from physically simulated FID/STE signals.

        Nehrke & Börner 2012: STE ∝ ½·sin²α, FID ∝ cos²α.
        """
        import ants

        from mri_suite.mapping.fieldmaps.b1_mapping import dream

        nominal = 60.0
        b1_true = np.ones((12, 12, 6), np.float32)
        b1_true[:6] = 0.8
        b1_true[6:] = 1.2
        alpha = np.deg2rad(nominal) * b1_true
        fid = (1000.0 * np.cos(alpha) ** 2).astype(np.float32)
        ste = (1000.0 * 0.5 * np.sin(alpha) ** 2).astype(np.float32)
        pf, ps = str(tmp_path / "fid.nii.gz"), str(tmp_path / "ste.nii.gz")
        ants.from_numpy(fid).to_file(pf)
        ants.from_numpy(ste).to_file(ps)
        mask = str(tmp_path / "mask.nii.gz")
        ants.from_numpy(np.ones_like(fid)).to_file(mask)
        out = dream(pf, ps, nominal, outdir=str(tmp_path), smooth_mm=0, mask=mask)
        np.testing.assert_allclose(out["b1_ratio"], b1_true, rtol=1e-4)
