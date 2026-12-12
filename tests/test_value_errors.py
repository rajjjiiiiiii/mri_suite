"""Boundary checks that raise ValueError with a clear message instead of failing on None."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from mri_suite.pipeline import Pipeline, PipelineError

# --- pipeline ---------------------------------------------------------------


def _pipeline(tmp_path, **extra) -> Pipeline:
    cfg = {
        "name": "t",
        "root": str(tmp_path),
        "steps": [
            {
                "name": "t1",
                "function": "mapping.relaxometry.t1_t2_mapping.calculate_t1",
                "inputs": {"input_image": "{subject_dir}/anat/x.nii.gz"},
                "params": {},
            }
        ],
    }
    cfg.update(extra)
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return Pipeline.from_yaml(path)


def test_output_dir_returns_the_resolved_output(tmp_path):
    pipe = _pipeline(tmp_path)
    assert pipe.output_dir == tmp_path / "derivatives" / "mri-suite"


def test_output_dir_without_output_raises_value_error(tmp_path):
    pipe = _pipeline(tmp_path)
    pipe.output = None
    with pytest.raises(ValueError, match="Pipeline.output is not set"):
        pipe.output_dir


def test_unit_maps_and_results_need_a_results_section(tmp_path):
    from mri_suite.pipeline import Unit, _unit_maps, _unit_results

    pipe = _pipeline(tmp_path)
    assert pipe.results is None
    with pytest.raises(ValueError, match="no 'results' section"):
        _unit_maps(pipe, Unit("sub-01"), set())
    with pytest.raises(ValueError, match="no 'results' section"):
        _unit_results(pipe, Unit("sub-01"))


def test_read_meta_without_a_source_input_raises(monkeypatch):
    import mri_suite.pipeline as pl

    monkeypatch.setattr(pl, "_meta_input", lambda spec, inputs: None)
    with pytest.raises(ValueError, match="cannot tell which step input"):
        pl._read_meta({"from_sidecar": "x"}, {"a": "b"})


def test_pipeline_error_is_a_value_error():
    assert issubclass(PipelineError, ValueError)


# --- relaxometry model spec -------------------------------------------------


def _nnls_like_spec():
    from mri_suite.mapping.relaxometry.t1_t2_mapping import ModelSpec

    return ModelSpec(
        name="NNLS",
        tag="nnls",
        param_type="t2",
        n_params=0,
        primary_index=-1,
        func=None,
        bounds=None,
        p0_fn=None,
        x_label="TE (ms)",
    )


def test_model_spec_without_function_raises_with_the_model_name():
    spec = _nnls_like_spec()
    with pytest.raises(ValueError, match="NNLS.*no forward function"):
        spec.require_func()
    with pytest.raises(ValueError, match="NNLS.*no start-value function"):
        spec.require_p0_fn()


def test_model_spec_with_functions_returns_them():
    from mri_suite.mapping.relaxometry.t1_t2_mapping import T2SE

    assert callable(T2SE.require_func())
    assert callable(T2SE.require_p0_fn())


# --- MRS -------------------------------------------------------------------


def test_mrs_custom_basis_needs_basis_names():
    from mri_suite.mapping.spectroscopy.mrs_mapping import fit_mrs_spectrum

    fid = np.exp(-np.arange(512) / 100.0) * np.exp(2j * np.pi * 50 * np.arange(512) / 2000.0)
    basis = np.ones((512, 3))
    with pytest.raises(ValueError, match="basis_names is required"):
        fit_mrs_spectrum(fid, basis=basis)


# --- corrections -----------------------------------------------------------


def test_dixon_needs_at_least_one_echo(tmp_path):
    from mri_suite.preprocessing.corrections_mri import correct_dixon

    with pytest.raises(ValueError, match="images_te is empty"):
        correct_dixon([], outdir=str(tmp_path))


# --- segmentation ----------------------------------------------------------


def test_brain_age_without_a_value_raises(monkeypatch):
    import mri_suite.segmentation.segmentation_ml.image_tools as seg

    class FakeApn:
        @staticmethod
        def brain_age(**kwargs):
            return {"predicted_age": None, "age": None}

    monkeypatch.setattr(seg, "_require_antspynet", lambda: FakeApn)
    monkeypatch.setattr(
        seg, "_load", lambda p: (object(), np.zeros((2, 2, 2)), (1, 1, 1), (0, 0, 0))
    )
    with pytest.raises(ValueError, match="contains no value"):
        seg.estimate_brain_age("t1.nii.gz")


def test_brain_age_reads_the_predicted_age(monkeypatch):
    import mri_suite.segmentation.segmentation_ml.image_tools as seg

    class FakeApn:
        @staticmethod
        def brain_age(**kwargs):
            return {"predicted_age": 41.5}

    monkeypatch.setattr(seg, "_require_antspynet", lambda: FakeApn)
    monkeypatch.setattr(
        seg, "_load", lambda p: (object(), np.zeros((2, 2, 2)), (1, 1, 1), (0, 0, 0))
    )
    assert seg.estimate_brain_age("t1.nii.gz")["predicted_age_years"] == 41.5
