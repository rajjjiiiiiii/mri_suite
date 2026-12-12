"""
test_tractography.py — Tests for the tractography module
=========================================================
All tests use synthetic in-memory data; no NIfTI files or external tools needed.
"""

from __future__ import annotations

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Shared synthetic data fixtures
# ---------------------------------------------------------------------------

SHAPE = (20, 20, 20)
VOXEL_SIZE = (1.0, 1.0, 1.0)


def _make_straight_field():
    """PEV points in x-direction everywhere; high FA in a central 10-voxel cube."""
    pev_field = np.zeros((*SHAPE, 3), dtype=np.float32)
    pev_field[..., 0] = 1.0  # x direction

    fa_map = np.zeros(SHAPE, dtype=np.float32)
    fa_map[5:15, 5:15, 5:15] = 0.7  # high-FA core

    return pev_field, fa_map


def _make_prolate_tensor(shape=(4, 4, 4), dxx=2e-3, dyy=2e-4, dzz=2e-4):
    """Return a tensor array where all voxels have Dxx >> Dyy == Dzz (x-aligned)."""
    tensor_array = np.zeros((*shape, 6), dtype=np.float64)
    tensor_array[..., 0] = dxx  # Dxx
    tensor_array[..., 1] = 0.0  # Dxy
    tensor_array[..., 2] = 0.0  # Dxz
    tensor_array[..., 3] = dyy  # Dyy
    tensor_array[..., 4] = 0.0  # Dyz
    tensor_array[..., 5] = dzz  # Dzz
    return tensor_array


def _make_isotropic_tensor(shape=(4, 4, 4), d=1e-3):
    """Return a tensor array where all voxels are isotropic (Dxx=Dyy=Dzz=d)."""
    tensor_array = np.zeros((*shape, 6), dtype=np.float64)
    tensor_array[..., 0] = d  # Dxx
    tensor_array[..., 3] = d  # Dyy
    tensor_array[..., 5] = d  # Dzz
    return tensor_array


# ============================================================================
# TestExtractPrimaryEigenvector
# ============================================================================


class TestExtractPrimaryEigenvector:
    def test_output_shape(self):
        """extract_primary_eigenvector returns shape (x,y,z,3)."""
        from mri_suite.analysis.tractography import extract_primary_eigenvector

        tensor = _make_prolate_tensor(shape=(5, 6, 7))
        pev = extract_primary_eigenvector(tensor)
        assert pev.shape == (5, 6, 7, 3), f"Expected (5,6,7,3), got {pev.shape}"

    def test_prolate_tensor_pev_along_x(self):
        """Prolate tensor (Dxx >> Dyy=Dzz) -> PEV aligned with x-axis."""
        from mri_suite.analysis.tractography import extract_primary_eigenvector

        tensor = _make_prolate_tensor()
        pev = extract_primary_eigenvector(tensor)
        # All voxels should have PEV close to (1,0,0) or (-1,0,0)
        abs_x = np.abs(pev[..., 0])
        abs_y = np.abs(pev[..., 1])
        abs_z = np.abs(pev[..., 2])
        assert np.all(abs_x > 0.99), f"PEV x-component min={abs_x.min():.4f}, expected > 0.99"
        assert np.all(abs_y < 0.1), f"PEV y-component max={abs_y.max():.4f}"
        assert np.all(abs_z < 0.1), f"PEV z-component max={abs_z.max():.4f}"

    def test_isotropic_tensor_pev_is_unit(self):
        """
        Isotropic tensor has degenerate eigenvalues; PEV may point anywhere
        but must be a unit vector (or zero where eigenvalue <= 0 — here it
        should be nonzero since d > 0).
        """
        from mri_suite.analysis.tractography import extract_primary_eigenvector

        tensor = _make_isotropic_tensor(d=1e-3)
        pev = extract_primary_eigenvector(tensor)
        norms = np.linalg.norm(pev, axis=-1)
        # All norms should be approximately 1 (isotropic but positive-definite)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5, err_msg="Isotropic PEV norms not ~1")

    def test_pev_magnitude_approximately_one(self):
        """PEV at every voxel must be a unit vector (or zero) for prolate tensor."""
        from mri_suite.analysis.tractography import extract_primary_eigenvector

        tensor = _make_prolate_tensor(shape=(8, 8, 4))
        pev = extract_primary_eigenvector(tensor)
        norms = np.linalg.norm(pev, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5, err_msg="PEV norms not approximately 1")


# ============================================================================
# TestTrackStreamlineFACT
# ============================================================================


class TestTrackStreamlineFACT:
    def test_seed_in_high_fa_returns_streamline(self):
        """Seed in the high-FA core should return a non-None streamline."""
        from mri_suite.analysis.tractography import track_streamline_fact

        pev_field, fa_map = _make_straight_field()
        seed_mm = np.array([10.0, 10.0, 10.0])  # middle of high-FA core
        sl = track_streamline_fact(
            pev_field,
            fa_map,
            seed_mm,
            voxel_size=VOXEL_SIZE,
            step_mm=0.5,
            fa_threshold=0.2,
        )
        assert sl is not None, "Expected a streamline from valid seed"
        assert isinstance(sl, np.ndarray)
        assert sl.ndim == 2 and sl.shape[1] == 3

    def test_seed_in_low_fa_returns_none_or_short(self):
        """Seed in the low-FA border region should return None or a very short streamline."""
        from mri_suite.analysis.tractography import track_streamline_fact

        pev_field, fa_map = _make_straight_field()
        # Voxel (1,1,1) is outside the high-FA core (fa=0.0)
        seed_mm = np.array([1.0, 1.0, 1.0])
        sl = track_streamline_fact(
            pev_field,
            fa_map,
            seed_mm,
            voxel_size=VOXEL_SIZE,
            step_mm=0.5,
            fa_threshold=0.2,
        )
        # Either None or fewer than 3 points
        if sl is not None:
            assert len(sl) < 3, (
                f"Expected very short or None streamline from low-FA seed, got {len(sl)} points"
            )

    def test_streamline_stays_within_bounds(self):
        """All streamline points must be within the image field-of-view."""
        from mri_suite.analysis.tractography import track_streamline_fact

        pev_field, fa_map = _make_straight_field()
        seed_mm = np.array([10.0, 10.0, 10.0])
        sl = track_streamline_fact(
            pev_field,
            fa_map,
            seed_mm,
            voxel_size=VOXEL_SIZE,
            step_mm=0.5,
            fa_threshold=0.2,
        )
        assert sl is not None
        fov_mm = np.array(SHAPE, dtype=float)
        assert np.all(sl >= -0.6), "Streamline point below FOV lower bound"
        assert np.all(sl <= fov_mm + 0.6), "Streamline point above FOV upper bound"

    def test_length_does_not_exceed_max(self):
        """Streamline arc-length must not exceed max_length_mm."""
        from mri_suite.analysis.tractography import track_streamline_fact

        pev_field, fa_map = _make_straight_field()
        max_len = 8.0
        seed_mm = np.array([10.0, 10.0, 10.0])
        sl = track_streamline_fact(
            pev_field,
            fa_map,
            seed_mm,
            voxel_size=VOXEL_SIZE,
            step_mm=0.5,
            fa_threshold=0.2,
            max_length_mm=max_len,
        )
        if sl is not None and len(sl) >= 2:
            arc = float(np.linalg.norm(np.diff(sl, axis=0), axis=1).sum())
            # Allow up to two extra steps (one per direction in bidirectional FACT)
            assert arc <= max_len + 2.0, f"Streamline length {arc:.2f} mm exceeds max {max_len} mm"

    def test_direction_follows_pev(self):
        """
        For a uniform x-direction PEV field, the streamline should be
        predominantly horizontal (x-displacement >> y/z displacement).
        """
        from mri_suite.analysis.tractography import track_streamline_fact

        pev_field, fa_map = _make_straight_field()
        seed_mm = np.array([10.0, 10.0, 10.0])
        sl = track_streamline_fact(
            pev_field,
            fa_map,
            seed_mm,
            voxel_size=VOXEL_SIZE,
            step_mm=0.5,
            fa_threshold=0.2,
        )
        assert sl is not None and len(sl) >= 2
        total_disp = sl[-1] - sl[0]
        x_disp = abs(float(total_disp[0]))
        yz_disp = float(np.linalg.norm(total_disp[1:]))
        assert x_disp > yz_disp, (
            f"Expected x-displacement ({x_disp:.3f}) > yz-displacement ({yz_disp:.3f})"
        )


# ============================================================================
# TestTrackStreamlineRK4
# ============================================================================


class TestTrackStreamlineRK4:
    def test_rk4_same_direction_as_fact_for_straight_field(self):
        """For a uniform straight field, FACT and RK4 should give similar direction."""
        from mri_suite.analysis.tractography import track_streamline_fact, track_streamline_rk4

        pev_field, fa_map = _make_straight_field()
        seed_mm = np.array([10.0, 10.0, 10.0])
        sl_fact = track_streamline_fact(
            pev_field,
            fa_map,
            seed_mm,
            voxel_size=VOXEL_SIZE,
            step_mm=0.5,
            fa_threshold=0.2,
        )
        sl_rk4 = track_streamline_rk4(
            pev_field,
            fa_map,
            seed_mm,
            voxel_size=VOXEL_SIZE,
            step_mm=0.5,
            fa_threshold=0.2,
        )
        assert sl_fact is not None, "FACT returned None"
        assert sl_rk4 is not None, "RK4 returned None"

        disp_fact = sl_fact[-1] - sl_fact[0]
        disp_rk4 = sl_rk4[-1] - sl_rk4[0]
        # Dominant displacement should be along x for both
        assert abs(disp_fact[0]) > abs(disp_fact[1]), "FACT not x-dominant"
        assert abs(disp_rk4[0]) > abs(disp_rk4[1]), "RK4 not x-dominant"

    def test_rk4_seed_outside_mask_returns_none(self):
        """RK4: seed outside brain mask should return None."""
        from mri_suite.analysis.tractography import track_streamline_rk4

        pev_field, fa_map = _make_straight_field()
        brain_mask = np.zeros(SHAPE, dtype=bool)
        brain_mask[5:15, 5:15, 5:15] = True
        # Seed at (2,2,2) is outside the mask
        seed_mm = np.array([2.0, 2.0, 2.0])
        sl = track_streamline_rk4(
            pev_field,
            fa_map,
            seed_mm,
            voxel_size=VOXEL_SIZE,
            step_mm=0.5,
            fa_threshold=0.2,
            brain_mask=brain_mask,
        )
        assert sl is None, (
            f"Expected None for seed outside mask, got array of shape {sl.shape if sl is not None else 'N/A'}"
        )

    def test_rk4_output_shape(self):
        """RK4 streamline must be a 2-D array with 3 columns."""
        from mri_suite.analysis.tractography import track_streamline_rk4

        pev_field, fa_map = _make_straight_field()
        seed_mm = np.array([10.0, 10.0, 10.0])
        sl = track_streamline_rk4(
            pev_field,
            fa_map,
            seed_mm,
            voxel_size=VOXEL_SIZE,
            step_mm=0.5,
            fa_threshold=0.2,
        )
        assert sl is not None
        assert sl.ndim == 2, f"Expected 2-D array, got ndim={sl.ndim}"
        assert sl.shape[1] == 3, f"Expected 3 columns, got {sl.shape[1]}"

    def test_rk4_streamlines_are_smooth(self):
        """
        Consecutive step directions should be well-aligned (<= 45 deg).
        Tests smoothness of the RK4 path.
        """
        from mri_suite.analysis.tractography import track_streamline_rk4

        pev_field, fa_map = _make_straight_field()
        seed_mm = np.array([10.0, 10.0, 10.0])
        sl = track_streamline_rk4(
            pev_field,
            fa_map,
            seed_mm,
            voxel_size=VOXEL_SIZE,
            step_mm=0.5,
            fa_threshold=0.2,
            angle_threshold_deg=45.0,
        )
        assert sl is not None and len(sl) >= 3
        steps = np.diff(sl.astype(np.float64), axis=0)
        norms = np.linalg.norm(steps, axis=1, keepdims=True)
        unit_steps = steps / np.where(norms > 0, norms, 1.0)
        dots = np.einsum("ij,ij->i", unit_steps[:-1], unit_steps[1:])
        min_dot = float(dots.min())
        cos45 = float(np.cos(np.deg2rad(45.0)))
        assert min_dot >= cos45 - 0.05, (
            f"Step angle too sharp: min cos(angle)={min_dot:.3f}, threshold={cos45:.3f}"
        )


# ============================================================================
# TestTractProfile
# ============================================================================


class TestTractProfile:
    def _make_short_streamline(self):
        """A 5-point streamline along x-axis from (5,10,10) to (9,10,10)."""
        return np.array(
            [
                [5.0, 10.0, 10.0],
                [6.0, 10.0, 10.0],
                [7.0, 10.0, 10.0],
                [8.0, 10.0, 10.0],
                [9.0, 10.0, 10.0],
            ],
            dtype=np.float32,
        )

    def test_output_shape_equals_n_points(self):
        """tract_profile output length must equal n_points."""
        from mri_suite.analysis.tractography import tract_profile

        _, fa_map = _make_straight_field()
        sl = self._make_short_streamline()
        profile = tract_profile(sl, fa_map, voxel_size=VOXEL_SIZE, n_points=50)
        assert profile.shape == (50,), f"Expected shape (50,), got {profile.shape}"

    def test_profile_on_uniform_fa_returns_constant(self):
        """Streamline through a uniform-FA region returns a near-constant profile."""
        from mri_suite.analysis.tractography import tract_profile

        fa_map = np.full(SHAPE, 0.7, dtype=np.float32)
        sl = self._make_short_streamline()
        profile = tract_profile(sl, fa_map, voxel_size=VOXEL_SIZE, n_points=20)
        np.testing.assert_allclose(
            profile, 0.7, atol=0.01, err_msg="Expected ~0.7 everywhere in uniform FA map"
        )

    def test_profile_on_short_streamline(self):
        """tract_profile works on a minimal 2-point streamline."""
        from mri_suite.analysis.tractography import tract_profile

        _, fa_map = _make_straight_field()
        short_sl = np.array(
            [
                [6.0, 10.0, 10.0],
                [8.0, 10.0, 10.0],
            ],
            dtype=np.float32,
        )
        profile = tract_profile(short_sl, fa_map, voxel_size=VOXEL_SIZE, n_points=10)
        assert profile.shape == (10,), f"Short streamline profile shape wrong: {profile.shape}"
        assert np.all(np.isfinite(profile)), "Profile contains non-finite values"


# ============================================================================
# TestBundleStatistics
# ============================================================================


class TestBundleStatistics:
    def _make_bundle(self, n_streamlines=5):
        """Create a bundle of straight streamlines along x within the high-FA core."""
        pev_field, fa_map = _make_straight_field()
        bundle = []
        for i in range(n_streamlines):
            y = float(7 + i)
            sl = np.array(
                [
                    [6.0, y, 10.0],
                    [7.0, y, 10.0],
                    [8.0, y, 10.0],
                    [9.0, y, 10.0],
                    [10.0, y, 10.0],
                ],
                dtype=np.float32,
            )
            bundle.append(sl)
        return bundle, fa_map

    def test_n_streamlines_count_correct(self):
        """bundle_statistics n_streamlines matches input length."""
        from mri_suite.analysis.tractography import bundle_statistics

        bundle, fa_map = self._make_bundle(n_streamlines=7)
        stats = bundle_statistics(bundle, fa_map, voxel_size=VOXEL_SIZE)
        assert stats["n_streamlines"] == 7, f"Expected 7 streamlines, got {stats['n_streamlines']}"

    def test_mean_length_mm_positive(self):
        """mean_length_mm must be > 0 for a bundle with real streamlines."""
        from mri_suite.analysis.tractography import bundle_statistics

        bundle, fa_map = self._make_bundle(n_streamlines=4)
        stats = bundle_statistics(bundle, fa_map, voxel_size=VOXEL_SIZE)
        assert stats["mean_length_mm"] > 0, (
            f"mean_length_mm should be positive, got {stats['mean_length_mm']}"
        )

    def test_mean_fa_in_unit_interval(self):
        """mean_fa must be in [0, 1]."""
        from mri_suite.analysis.tractography import bundle_statistics

        bundle, fa_map = self._make_bundle(n_streamlines=3)
        stats = bundle_statistics(bundle, fa_map, voxel_size=VOXEL_SIZE)
        assert 0.0 <= stats["mean_fa"] <= 1.0, f"mean_fa={stats['mean_fa']} outside [0, 1]"

    def test_empty_bundle_handled_gracefully(self):
        """bundle_statistics on an empty list returns safe zero/nan values."""
        from mri_suite.analysis.tractography import bundle_statistics

        _, fa_map = _make_straight_field()
        stats = bundle_statistics([], fa_map, voxel_size=VOXEL_SIZE)
        assert stats["n_streamlines"] == 0
        assert stats["mean_length_mm"] == 0.0
        assert stats["total_length_mm"] == 0.0
        assert np.isnan(stats["mean_fa"]), "Expected NaN mean_fa for empty bundle"


# ============================================================================
# TestTractogramTrkIO — .trk save / load round trip (nibabel)
# ============================================================================


class TestTractogramTrkIO:
    @staticmethod
    def _streamlines():
        rng = np.random.default_rng(3)
        return [
            np.cumsum(rng.uniform(0.2, 1.5, size=(n, 3)), axis=0).astype(np.float32) + 2.0
            for n in (5, 12, 30)
        ]

    def test_default_round_trip_identity(self, tmp_path):
        """No affine: world mm == voxel-mm; nibabel load returns the points."""
        import nibabel as nib

        from mri_suite.analysis.tractography import Tractogram

        sls = self._streamlines()
        out = tmp_path / "t.trk"
        Tractogram(sls).to_trk(str(out))
        loaded = nib.streamlines.load(str(out))
        assert len(loaded.streamlines) == len(sls)
        for a, b in zip(sls, loaded.streamlines):
            np.testing.assert_allclose(b, a, atol=1e-4)

    def test_round_trip_with_oblique_affine(self, tmp_path):
        """With a NIfTI-style affine (rotation, flip, origin, anisotropic
        voxels) nibabel must return RAS mm = A @ [p / voxel_size, 1] computed
        independently here, and from_trk must give back the voxel-mm points."""
        import nibabel as nib

        from mri_suite.analysis.tractography import Tractogram

        vs = np.array([2.0, 2.0, 2.5])
        th = np.deg2rad(12.0)
        rot = np.array(
            [[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]]
        )
        affine = np.eye(4)
        affine[:3, :3] = rot @ np.diag(vs) @ np.diag([-1.0, 1.0, 1.0])  # LAS-ish
        affine[:3, 3] = [90.0, -126.0, -72.0]

        sls = self._streamlines()
        out = tmp_path / "oblique.trk"
        Tractogram(sls).to_trk(str(out), affine=affine, reference_shape=(40, 40, 30))

        loaded = nib.streamlines.load(str(out))
        np.testing.assert_allclose(loaded.header["voxel_to_rasmm"], affine, atol=1e-4)
        np.testing.assert_array_equal(loaded.header["dimensions"], [40, 40, 30])
        for p, ras in zip(sls, loaded.streamlines):
            idx = p / vs
            expected = idx @ affine[:3, :3].T + affine[:3, 3]
            np.testing.assert_allclose(ras, expected, atol=1e-3)

        back = Tractogram.from_trk(str(out))
        assert back.n_streamlines == len(sls)
        for a, b in zip(sls, back.streamlines):
            np.testing.assert_allclose(b, a, atol=1e-3)

    def test_voxel_size_without_affine(self, tmp_path):
        """voxel_size alone → affine diag(vs): RAS mm equals voxel-mm."""
        from mri_suite.analysis.tractography import Tractogram

        sls = self._streamlines()
        out = tmp_path / "vs.trk"
        Tractogram(sls).to_trk(str(out), voxel_size=(1.5, 1.5, 3.0))
        back = Tractogram.from_trk(str(out))
        assert back.metadata["voxel_size"] == pytest.approx((1.5, 1.5, 3.0))
        for a, b in zip(sls, back.streamlines):
            np.testing.assert_allclose(b, a, atol=1e-4)
