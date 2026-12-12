"""End-to-end DCE pipeline tests."""

from __future__ import annotations

import warnings

import numpy as np

from mri_suite.dce import models
from mri_suite.dce.aif import population_aif


def _synthetic_dce(model="Standard"):
    from mri_suite.dce.classes import DCE, DCEImage
    from mri_suite.dce.params import init_params

    n_tp, fd, ci = 60, 5.0, 4
    t = np.arange(n_tp) * fd
    hct, r, T10, tr_ms, fa = 0.45, 4.5, 1.2, 5.0, 15.0
    cp = _parker_cp(t / 60, t[ci] / 60, hct)
    Kt = np.array([0.1, 0.25, 0.5, 1.2]).reshape(2, 2, 1)
    ve = np.array([0.2, 0.3, 0.4, 0.5]).reshape(2, 2, 1)
    if model == "Patlak":
        ct = np.stack(
            [models.patlak(t / 60, cp, Ki=k, Vp=0.02, contrast_index=ci) for k in Kt.ravel()]
        )
    else:
        ct = np.stack(
            [models.tofts(t / 60, cp, Kt=k, ve=v) for k, v in zip(Kt.ravel(), ve.ravel())]
        )
    R1 = 1 / T10 + r * ct
    th, TR = np.deg2rad(fa), tr_ms / 1000
    E = np.exp(-TR * R1)
    S = 1000 * np.sin(th) * (1 - E) / (1 - np.cos(th) * E)

    params = init_params()
    params.update(
        Model=model,
        AIF="Parker",
        PreContrastIndex=ci,
        FrameDuration=fd,
        Hematocrit=hct,
        Relaxivity=r,
    )
    params["FixedT1"].update(enabled=True, Tissue=T10 * 1000)  # ms
    params["MotionCorrection"]["enabled"] = False
    img = DCEImage.from_array(S.reshape(2, 2, 1, n_tp), TR=tr_ms, FlipAngle=fa)
    return DCE(img, params=params), Kt, ve


def _parker_cp(t_min, t_arrival_min, hct=0.45):
    """Parker plasma AIF anchored at t_arrival_min, zero up to it (t in min)."""
    cb = population_aif(np.clip(t_min - t_arrival_min, 0.0, None))
    return np.where(t_min > t_arrival_min, cb, 0.0) / (1 - hct)


def test_pipeline_recovers_ktrans_ve_on_3d_volume():
    dce, Kt, ve = _synthetic_dce("Standard")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = dce.run()
    np.testing.assert_allclose(res.maps["Kt"], Kt, rtol=1e-2)
    np.testing.assert_allclose(res.maps["ve"], ve, rtol=1e-2)
    np.testing.assert_allclose(res.maps["kep"], Kt / ve, rtol=2e-2)
    assert "KtveCondMask" in res.maps


def test_pipeline_spatial_init_with_a_partial_roi(tmp_path):
    """Regression: SpatialInit with an ROI smaller than the volume failed to reshape."""
    from mri_suite.core.io import ImageGeometry, save_nifti

    dce, Kt, ve = _synthetic_dce("Standard")
    roi = np.ones((2, 2, 1), bool)
    roi[0, 0, 0] = False
    roi_path = tmp_path / "roi.nii.gz"
    save_nifti(
        roi.astype(np.uint8),
        roi_path,
        geometry=ImageGeometry((1.0, 1.0, 1.0)),
        provenance=False,
        dtype=np.uint8,
    )
    from mri_suite.dce.classes import NIfTIMask

    dce.params["ROI"].update(enabled=True, file=str(roi_path))
    dce.ROI = NIfTIMask.from_file(str(roi_path))
    dce.params["SpatialInit"]["enabled"] = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = dce.run()
    np.testing.assert_allclose(res.maps["Kt"][roi], Kt[roi], rtol=1e-2)
    np.testing.assert_allclose(res.maps["ve"][roi], ve[roi], rtol=1e-2)


def test_pipeline_patlak_runs_without_kt_ve():
    dce, Kt, _ = _synthetic_dce("Patlak")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = dce.run()
    np.testing.assert_allclose(res.maps["Ki"], Kt, rtol=2e-2)
    assert "kep" not in res.maps
