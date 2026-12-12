"""Tests for mri_suite.clinical.aria_analysis."""

from __future__ import annotations

import numpy as np
import pytest

# ============================================================================
# ARIA analysis ground truth tests
# ============================================================================


class TestARIA:
    def _make_brain(self, shape=(30, 30, 10)):
        """Ellipsoidal brain mask."""
        mask = np.zeros(shape, dtype=bool)
        cx, cy, cz = shape[0] // 2, shape[1] // 2, shape[2] // 2
        for x in range(shape[0]):
            for y in range(shape[1]):
                for z in range(shape[2]):
                    if ((x - cx) / cx * 1.2) ** 2 + ((y - cy) / cy * 1.2) ** 2 + (
                        (z - cz) / cz * 1.5
                    ) ** 2 < 1.0:
                        mask[x, y, z] = True
        return mask

    def test_grade_aria_e_none(self):
        from mri_suite.clinical.aria_analysis import _grade_aria_e

        assert _grade_aria_e(0, 0.0) == "None"

    def test_grade_aria_e_mild(self):
        from mri_suite.clinical.aria_analysis import _grade_aria_e

        assert _grade_aria_e(1, 30.0) == "Mild"

    def test_grade_aria_e_moderate_multi(self):
        from mri_suite.clinical.aria_analysis import _grade_aria_e

        assert _grade_aria_e(3, 30.0) == "Moderate"

    def test_grade_aria_e_moderate_large(self):
        from mri_suite.clinical.aria_analysis import _grade_aria_e

        assert _grade_aria_e(1, 70.0) == "Moderate"

    def test_grade_aria_e_severe(self):
        from mri_suite.clinical.aria_analysis import _grade_aria_e

        assert _grade_aria_e(6, 30.0) == "Severe"
        assert _grade_aria_e(1, 120.0) == "Severe"

    def test_grade_aria_h_none(self):
        from mri_suite.clinical.aria_analysis import _grade_aria_h

        assert _grade_aria_h(0, False) == 0

    def test_grade_aria_h_levels(self):
        from mri_suite.clinical.aria_analysis import _grade_aria_h

        assert _grade_aria_h(1, False) == 1
        assert _grade_aria_h(4, False) == 1
        assert _grade_aria_h(5, False) == 2
        assert _grade_aria_h(9, False) == 2
        assert _grade_aria_h(10, False) == 3
        assert _grade_aria_h(20, False) == 4

    def test_grade_aria_h_siderosis_always_grade4(self):
        from mri_suite.clinical.aria_analysis import _grade_aria_h

        # Superficial siderosis → Grade 4 regardless of MH count
        assert _grade_aria_h(0, True) == 4
        assert _grade_aria_h(15, True) == 4

    def test_detect_aria_e_finds_synthetic_lesion(self):
        """Inject a bright synthetic lesion and verify it is detected."""
        from mri_suite.clinical.aria_analysis import detect_aria_e

        shape = (40, 40, 10)
        brain = self._make_brain(shape)
        nawm = brain.copy()

        # Uniform FLAIR background
        flair_fu = np.ones(shape, dtype=np.float32) * 500.0
        flair_fu += np.random.default_rng(42).normal(0, 10, shape).astype(np.float32)

        # Inject a bright lesion (3×3×2 voxels = 18 voxels)
        flair_fu[18:21, 18:21, 4:6] = 1500.0

        result = detect_aria_e(
            flair_fu=flair_fu,
            flair_bl=None,
            brain_mask=brain,
            nawm_mask=nawm,
            spacing_mm=(1.0, 1.0, 2.0),
            sigma_factor=2.0,
            min_vol_mm3=5.0,
        )

        assert result["n_lesions"] >= 1, f"Expected ≥1 lesion, got {result['n_lesions']}"
        assert result["grade"] != "None", f"Grade should not be None: {result['grade']}"
        assert result["total_volume_mm3"] > 0

    def test_detect_aria_e_no_lesion(self):
        """Uniform FLAIR signal should produce no lesions."""
        from mri_suite.clinical.aria_analysis import detect_aria_e

        shape = (30, 30, 8)
        brain = self._make_brain(shape)
        flair = np.ones(shape, dtype=np.float32) * 500.0
        flair += np.random.default_rng(0).normal(0, 5, shape).astype(np.float32)

        result = detect_aria_e(
            flair_fu=flair,
            flair_bl=None,
            brain_mask=brain,
            nawm_mask=brain,
            spacing_mm=(1.0, 1.0, 1.0),
            sigma_factor=4.0,  # conservative threshold
            min_vol_mm3=10.0,
        )

        assert result["grade"] == "None", f"Expected None, got {result['grade']}"

    def test_detect_aria_e_subtraction_mode(self):
        """Baseline subtraction should suppress pre-existing signal."""
        from mri_suite.clinical.aria_analysis import detect_aria_e

        shape = (30, 30, 6)
        brain = self._make_brain(shape)
        # Pre-existing lesion present at both BL and FU — should be suppressed
        flair_bl = np.ones(shape, dtype=np.float32) * 500.0
        flair_bl[12:15, 12:15, 2:4] = 1200.0  # pre-existing
        flair_fu = flair_bl.copy()  # same at FU → net change = 0

        result = detect_aria_e(
            flair_fu=flair_fu,
            flair_bl=flair_bl,
            brain_mask=brain,
            nawm_mask=brain,
            spacing_mm=(1.0, 1.0, 2.0),
            sigma_factor=2.0,
            min_vol_mm3=5.0,
        )

        assert result["input_mode"] == "subtraction"
        assert result["n_lesions"] == 0, (
            f"Pre-existing lesion should be suppressed in subtraction mode, "
            f"got {result['n_lesions']}"
        )

    def test_detect_aria_h_finds_dark_lesion(self):
        """Inject a dark synthetic microhemorrhage and verify detection."""
        from mri_suite.clinical.aria_analysis import detect_aria_h

        shape = (30, 30, 8)
        brain = self._make_brain(shape)
        nawm = brain.copy()
        swi = np.ones(shape, dtype=np.float32) * 800.0
        swi += np.random.default_rng(1).normal(0, 15, shape).astype(np.float32)

        # Inject dark 2×2×2 voxel MH
        swi[14:16, 14:16, 3:5] = 100.0  # very dark

        result = detect_aria_h(
            swi_fu=swi,
            swi_bl=None,
            brain_mask=brain,
            nawm_mask=nawm,
            spacing_mm=(1.0, 1.0, 2.0),
            sigma_factor=2.0,
            min_mh_mm3=1.0,
            erosion_vox=0,  # no erosion so small MH survives
        )

        assert result["n_microhemorrhages"] >= 1, (
            f"Expected ≥1 MH, got {result['n_microhemorrhages']}"
        )
        assert result["grade"] >= 1

    def test_compute_aria_change(self):
        """Change computation should correctly propagate grade transitions."""
        from mri_suite.clinical.aria_analysis import compute_aria_change

        bl = {
            "aria_e": {
                "grade": "None",
                "total_volume_mm3": 0.0,
                "n_lesions": 0,
                "max_diameter_mm": 0.0,
            },
            "aria_h": {"grade": 0, "n_microhemorrhages": 0, "siderosis_detected": False},
        }
        fu = {
            "aria_e": {
                "grade": "Mild",
                "total_volume_mm3": 150.0,
                "n_lesions": 1,
                "max_diameter_mm": 35.0,
            },
            "aria_h": {"grade": 1, "n_microhemorrhages": 3, "siderosis_detected": False},
        }

        change = compute_aria_change(bl, fu)

        assert change["new_aria_e"] is True
        assert change["new_aria_h"] is True
        assert change["aria_e_volume_change_mm3"] == pytest.approx(150.0)
        assert change["aria_h_count_change"] == 3
        assert change["aria_e_grade_change"] == "None → Mild"
        assert "CAUTION" in change["action_required"]  # Mild → caution

    def test_action_severe_e(self):
        """Severe ARIA-E should trigger discontinuation."""
        from mri_suite.clinical.aria_analysis import _determine_action

        action = _determine_action("Severe", 0, True, False)
        assert "DISCONTINUE" in action

    def test_action_moderate_h(self):
        """Grade 2 ARIA-H should trigger withholding."""
        from mri_suite.clinical.aria_analysis import _determine_action

        action = _determine_action("None", 2, False, False)
        assert "WITHHOLD" in action

    def test_action_no_aria(self):
        """No ARIA should allow continuation."""
        from mri_suite.clinical.aria_analysis import _determine_action

        action = _determine_action("None", 0, False, False)
        assert "CONTINUE" in action

    def test_nawm_mask_non_empty(self):
        """NAWM mask returns non-empty result when the WM band survives erosion.

        _estimate_nawm_mask selects the 35th–65th percentile intensity range
        within the brain mask and erodes by 2 voxels.  For voxels to survive
        erosion the selected region must be a solid contiguous block at least
        5 voxels thick in every direction.

        Strategy: use a two-value image (500 = background, 750 = WM slab).
        The slab fills ~44% of the volume so it straddles the 35th–65th
        percentile range and is guaranteed to be selected.
        """
        from mri_suite.clinical.aria_analysis import _estimate_nawm_mask

        # 80×80×30 image: background=500, WM slab=750
        shape = (80, 80, 30)
        t1w = np.full(shape, 500.0, dtype=np.float32)
        # 30×30×20 WM slab — thick enough to survive 2-voxel erosion in all dims
        t1w[25:55, 25:55, 5:25] = 750.0
        brain = np.ones(shape, dtype=bool)
        nawm = _estimate_nawm_mask(t1w, brain)
        assert nawm.sum() > 0, (
            "NAWM mask is empty: a 30×30×20 solid WM slab should survive "
            "2-iteration morphological erosion."
        )
        assert nawm.sum() < brain.sum(), "NAWM should be a subset of brain"
