"""Tests for mri_suite.core.species_params."""

from __future__ import annotations

import numpy as np
import pytest

# ============================================================================
# species_params tests
# ============================================================================

class TestSpeciesParams:

    def test_get_species_params_human_3t(self):
        from mri_suite.core.species_params import get_species_params
        p = get_species_params("human", field_T=3.0)
        assert abs(p["asl"]["t1b_s"] - 1.65) < 0.01
        assert p["asl"]["cbf_max"] == 200.0
        assert abs(p["dce"]["relaxivity"] - 4.5) < 0.1
        assert p["dce"]["aif_recommendation"] == "Parker"
        assert p["noddi"]["d_par"] == pytest.approx(1.7e-3)
        assert p["corrections"]["shrink_factor"] == 4

    def test_get_species_params_nhp_3t(self):
        from mri_suite.core.species_params import get_species_params
        p = get_species_params("nhp", field_T=3.0)
        assert abs(p["asl"]["t1b_s"] - 1.40) < 0.01
        assert p["asl"]["cbf_max"] == 250.0
        assert p["dce"]["aif_recommendation"] == "IDIF"
        assert p["noddi"]["d_par"] == pytest.approx(1.5e-3)
        assert p["corrections"]["shrink_factor"] == 3

    def test_get_species_params_rodent_9_4t(self):
        from mri_suite.core.species_params import get_species_params
        p = get_species_params("rodent", field_T=9.4)
        assert p["asl"]["t1b_s"] == pytest.approx(1.45, abs=0.05)
        assert p["asl"]["cbf_max"] == 500.0
        assert p["dce"]["aif_recommendation"] == "IDIF"
        assert p["noddi"]["d_par"] == pytest.approx(1.2e-3)
        # CRITICAL: rodent N4 must use shrink_factor=2
        assert p["corrections"]["shrink_factor"] == 2

    def test_unknown_species_raises(self):
        from mri_suite.core.species_params import get_species_params
        with pytest.raises(ValueError, match="Unknown species"):
            get_species_params("elephant", field_T=3.0)

    def test_asl_constants_field_interpolation(self):
        """Blood T1 should interpolate between tabulated field strengths."""
        from mri_suite.core.species_params import get_asl_constants
        # Human T1_blood: 3T=1.65, 7T=2.10 → 5T should be between
        c5t = get_asl_constants("human", field_T=5.0)
        assert 1.65 < c5t["t1b_s"] < 2.10, f"T1b at 5T: {c5t['t1b_s']}"

    def test_asl_constants_clamp_low_field(self):
        """Below minimum tabulated field, return the lowest-field value."""
        from mri_suite.core.species_params import get_asl_constants
        c = get_asl_constants("human", field_T=0.5)
        assert c["t1b_s"] == pytest.approx(1.35, abs=0.01)

    def test_tissue_relaxation_human_wm_3t(self):
        from mri_suite.core.species_params import get_tissue_relaxation
        v = get_tissue_relaxation("human", 3.0, "WM")
        assert v["T1_ms"] == pytest.approx(1000, abs=50)
        assert v["T2_ms"] == pytest.approx(80,   abs=20)

    def test_tissue_relaxation_nhp_gm_3t(self):
        from mri_suite.core.species_params import get_tissue_relaxation
        v = get_tissue_relaxation("nhp", 3.0, "GM")
        h = get_tissue_relaxation("human", 3.0, "GM")
        # NHP GM T1 should be shorter than human GM T1
        assert v["T1_ms"] < h["T1_ms"]

    def test_tissue_relaxation_rodent_field_interpolation(self):
        """T1 at 8T should lie between 7T and 9.4T values."""
        from mri_suite.core.species_params import get_tissue_relaxation
        v7   = get_tissue_relaxation("rodent", 7.0, "WM")["T1_ms"]
        v9   = get_tissue_relaxation("rodent", 9.4, "WM")["T1_ms"]
        v8   = get_tissue_relaxation("rodent", 8.0, "WM")["T1_ms"]
        assert min(v7, v9) <= v8 <= max(v7, v9), \
            f"T1 at 8T ({v8}) not between 7T ({v7}) and 9.4T ({v9})"

    def test_tissue_relaxation_unknown_tissue_raises(self):
        from mri_suite.core.species_params import get_tissue_relaxation
        with pytest.raises(KeyError):
            get_tissue_relaxation("human", 3.0, "kidney")

    def test_aif_recommendations(self):
        from mri_suite.core.species_params import DCE_AIF_RECOMMENDATION
        assert DCE_AIF_RECOMMENDATION["human"]  == "Parker"
        assert DCE_AIF_RECOMMENDATION["nhp"]    == "IDIF"
        assert DCE_AIF_RECOMMENDATION["rodent"] == "IDIF"

    def test_n4_shrink_factor_ordering(self):
        """Rodent must have smallest shrink_factor."""
        from mri_suite.core.species_params import N4_PARAMS
        assert N4_PARAMS["rodent"]["shrink_factor"] < N4_PARAMS["nhp"]["shrink_factor"]
        assert N4_PARAMS["nhp"]["shrink_factor"]    < N4_PARAMS["human"]["shrink_factor"]

    def test_noddi_d_par_ordering(self):
        """d_par should decrease: human > nhp > rodent."""
        from mri_suite.core.species_params import NODDI_CONSTANTS
        assert NODDI_CONSTANTS["human"]["d_par"] > NODDI_CONSTANTS["nhp"]["d_par"]
        assert NODDI_CONSTANTS["nhp"]["d_par"]   > NODDI_CONSTANTS["rodent"]["d_par"]

    def test_species_templates_complete(self):
        from mri_suite.core.species_params import SPECIES_TEMPLATES
        for key in ["human", "nhp", "rodent_rat", "rodent_mouse"]:
            assert key in SPECIES_TEMPLATES
            assert "template_name" in SPECIES_TEMPLATES[key]
            assert "download_url"  in SPECIES_TEMPLATES[key]
            assert "atlas_name"    in SPECIES_TEMPLATES[key]

    def test_relaxivity_drops_with_field(self):
        """Gd-DTPA relaxivity must decrease as field increases."""
        from mri_suite.core.species_params import DCE_RELAXIVITY
        fields = sorted(DCE_RELAXIVITY.keys())
        for lo, hi in zip(fields[:-1], fields[1:]):
            assert DCE_RELAXIVITY[lo] >= DCE_RELAXIVITY[hi], \
                f"Relaxivity not monotone: {lo}T={DCE_RELAXIVITY[lo]}, {hi}T={DCE_RELAXIVITY[hi]}"

    def test_cbf_max_ordering(self):
        """CBF max clip: rodent > nhp > human."""
        from mri_suite.core.species_params import ASL_CONSTANTS
        assert ASL_CONSTANTS["rodent"]["CBF_MAX"] > ASL_CONSTANTS["nhp"]["CBF_MAX"]
        assert ASL_CONSTANTS["nhp"]["CBF_MAX"]    > ASL_CONSTANTS["human"]["CBF_MAX"]

    def test_builtin_labels_nhp(self):
        """NHP D99 labels should include hippocampus."""
        from mri_suite.registration.registration import _get_builtin_labels
        labels = _get_builtin_labels("nhp")
        assert labels is not None
        assert any("hippocampus" in v.lower() or "Hipp" in v
                   for v in labels.values())

    def test_builtin_labels_human_is_none(self):
        """Human uses DKT/HOA from segmentation_ml — no built-in labels."""
        from mri_suite.registration.registration import _get_builtin_labels
        assert _get_builtin_labels("human") is None

    def test_builtin_labels_rodent_mouse(self):
        from mri_suite.registration.registration import _get_builtin_labels
        labels = _get_builtin_labels("rodent_mouse")
        assert labels is not None
        assert any("hippocampal" in v.lower() for v in labels.values())

    def test_flair_null_ti_nhp_shorter_than_human(self):
        """NHP CSF T1 is shorter → FLAIR null TI must be shorter than human."""
        from mri_suite.core.species_params import get_tissue_relaxation
        TR = 9000.0
        t1_csf_human = get_tissue_relaxation("human", 3.0, "CSF")["T1_ms"]
        t1_csf_nhp   = get_tissue_relaxation("nhp",   3.0, "CSF")["T1_ms"]
        ti_human = t1_csf_human * np.log(2.0 / (1.0 + np.exp(-TR / t1_csf_human)))
        ti_nhp   = t1_csf_nhp   * np.log(2.0 / (1.0 + np.exp(-TR / t1_csf_nhp)))
        assert ti_nhp < ti_human, f"NHP FLAIR TI ({ti_nhp:.0f}) >= human ({ti_human:.0f})"
