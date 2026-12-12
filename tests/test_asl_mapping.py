"""Tests for mri_suite.mapping.perfusion.asl_mapping."""

from __future__ import annotations

import json

import ants
import numpy as np
import pytest


def _make_nifti(arr, tmp_path, name="test.nii.gz"):
    path = str(tmp_path / name)
    ants.from_numpy(arr.astype(np.float32)).to_file(path)
    stem = name.split(".")[0]
    (tmp_path / f"{stem}.json").write_text(
        json.dumps(
            {
                "SeriesInstanceUID": "1.2.3.4.5",
                "SOPInstanceUID": "1.2.3.4.6",
                "SeriesDescription": "TEST",
            }
        )
    )
    return path


# ============================================================================
# ASL ground truth
# ============================================================================


class TestASL:
    def test_pcasl_single_pld_recovers_cbf(self, tmp_path):
        from mri_suite.mapping.perfusion.asl_mapping import _quantify_single_pld

        # True CBF = 60 mL/100g/min
        true_cbf = 60.0
        pld, tau = 1.8, 1.8
        t1b, alpha, lam = 1.65, 0.85, 0.9

        m0 = 1000.0
        # Compute expected ΔM
        dm = (
            2
            * m0
            * alpha
            * t1b
            * true_cbf
            / 6000.0
            / lam
            * np.exp(-pld / t1b)
            * (1 - np.exp(-tau / t1b))
        )

        # Recover CBF
        cbf = _quantify_single_pld(
            np.array([dm]),
            np.array([m0]),
            pld,
            tau,
            t1b,
            alpha,
            lam,
        )
        assert abs(float(cbf[0]) - true_cbf) / true_cbf < 0.02

    def test_pcasl_raises_without_m0(self, tmp_path):

        from mri_suite.mapping.perfusion.asl_mapping import calculate_cbf

        arr = np.ones((4, 4, 1, 1), dtype=np.float32)
        path = _make_nifti(arr, tmp_path, "asl.nii.gz")
        with pytest.raises(ValueError, match="m0_image"):
            calculate_cbf(path, model="pcasl", acq_params={})
