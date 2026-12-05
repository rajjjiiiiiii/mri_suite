"""mri_suite.pipeline: YAML pipelines over a BIDS-style cohort."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import yaml

from mri_suite.__main__ import main
from mri_suite.core.io import ImageGeometry, save_nifti
from mri_suite.pipeline import Pipeline, PipelineError, Unit

TI = [100, 300, 600, 1000, 2000, 3000]
B = [0, 250, 500, 1000]


def _write(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_nifti(arr, path, geometry=ImageGeometry((2, 2, 3)), provenance=False)


@pytest.fixture
def bids(tmp_path):
    """sub-01 and sub-02 with IR-T1 + DWI; sub-03 has no DWI; sub-04 has two sessions."""
    rng = np.random.default_rng(0)
    shape = (6, 6, 2)
    ti = np.array(TI, float)
    b = np.array(B, float)
    root = tmp_path / "bids"
    (root).mkdir()
    (root / "dataset_description.json").write_text('{"Name": "t", "BIDSVersion": "1.9.0"}')
    for sub, sessions in [("01", [""]), ("02", [""]), ("03", [""]), ("04", ["ses-a", "ses-b"])]:
        for ses in sessions:
            d = root / f"sub-{sub}" / ses
            prefix = f"sub-{sub}" + (f"_{ses}" if ses else "")
            t1 = rng.uniform(600, 1800, shape)
            ir = np.abs(1000 * (1 - 2 * np.exp(-ti / t1[..., None])))
            _write(d / "anat" / f"{prefix}_IRT1.nii.gz", ir + rng.normal(0, 2, ir.shape))
            if sub != "03":
                adc = rng.uniform(0.5e-3, 2.5e-3, shape)
                _write(d / "dwi" / f"{prefix}_dwi.nii.gz", 1000 * np.exp(-b * adc[..., None]))
    return root


def _config(root, **extra):
    cfg = {
        "name": "test",
        "root": str(root),
        "steps": [
            {
                "name": "t1",
                "function": "mapping.relaxometry.t1_t2_mapping.calculate_t1",
                "inputs": {"input_image": "{subject_dir}/anat/{prefix}_*IRT1.nii.gz"},
                "params": {"model": "ir4", "acq_params": {"ti": TI}},
            },
            {
                "name": "adc",
                "function": "mapping.diffusion.dwi_mapping.calculate_adc",
                "inputs": {"input_image": "{subject_dir}/dwi/{prefix}_dwi.nii.gz"},
                "params": {"b_vals": B, "n_jobs": 1},
            },
        ],
    }
    cfg.update(extra)
    path = root.parent / "pipeline.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_discovers_subjects_and_sessions(bids):
    pipe = Pipeline.from_yaml(_config(bids))
    assert pipe.output == bids / "derivatives" / "mri-suite"
    assert [u.label for u in pipe.units()] == [
        "sub-01",
        "sub-02",
        "sub-03",
        "sub-04/ses-a",
        "sub-04/ses-b",
    ]
    assert [u.label for u in pipe.units(["02", "sub-04"])] == [
        "sub-02",
        "sub-04/ses-a",
        "sub-04/ses-b",
    ]
    with pytest.raises(PipelineError, match="sub-99"):
        pipe.units(["99"])


def test_plan_fills_templates_and_flags_missing(bids):
    plans = Pipeline.from_yaml(_config(bids)).plan(["03", "04"])
    by = {(p.unit.label, p.step.name): p for p in plans}
    t1 = by["sub-04/ses-a", "t1"]
    assert t1.kwargs["input_image"].endswith("sub-04/ses-a/anat/sub-04_ses-a_IRT1.nii.gz")
    assert t1.kwargs["outdir"].endswith("derivatives/mri-suite/sub-04/ses-a/t1")
    assert by["sub-03", "adc"].status == "missing"
    assert by["sub-03", "t1"].status == "ready"


@pytest.mark.parametrize(
    "step, message",
    [
        ({"function": "mapping.nope.calculate"}, "cannot import"),
        (
            {"function": "mapping.diffusion.dwi_mapping.calculate_adc", "params": {"bogus": 1}},
            "bogus",
        ),
        ({"function": "mapping.diffusion.dwi_mapping.calculate_adc"}, "missing a required"),
    ],
)
def test_invalid_steps_fail_before_running(bids, step, message):
    pipe = Pipeline.from_dict({"root": str(bids), "steps": [step]})
    with pytest.raises(PipelineError, match=message):
        pipe.plan()


def test_bad_config_is_rejected(bids):
    with pytest.raises(PipelineError, match="unknown placeholder"):
        Pipeline.from_dict(
            {"root": str(bids), "steps": [{"function": "x.y", "inputs": {"a": "{subjct}/x"}}]}
        )
    with pytest.raises(PipelineError, match="duplicate step"):
        Pipeline.from_dict({"steps": [{"function": "a.b"}, {"function": "c.b"}]})
    with pytest.raises(PipelineError, match="unknown top-level"):
        Pipeline.from_dict({"stpes": []})


def test_step_outputs_can_feed_later_steps(bids):
    pipe = Pipeline.from_dict(
        {
            "root": str(bids),
            "subjects": ["01"],
            "steps": [
                {
                    "name": "a",
                    "function": "mapping.diffusion.dwi_mapping.calculate_adc",
                    "inputs": {"input_image": "{subject_dir}/dwi/{prefix}_dwi.nii.gz"},
                    "params": {"b_vals": B},
                },
                {
                    "name": "b",
                    "function": "mapping.diffusion.dwi_mapping.calculate_adc",
                    "inputs": {"input_image": "{steps[a]}/*.nii.gz"},
                    "params": {"b_vals": B},
                },
            ],
        }
    )
    ctx = pipe.context(Unit("sub-01"))
    assert ctx["steps"]["a"] == str(pipe.output / "sub-01" / "a")


@pytest.mark.slow
def test_run_resume_and_summary(bids):
    cfg = _config(bids)
    pipe = Pipeline.from_yaml(cfg)
    summary = pipe.run(jobs=2)
    status = {(r.subject, r.session, r.step): r.status for r in summary.itertuples()}
    assert status[("sub-03", "", "adc")] == "missing"
    assert sum(s == "done" for s in status.values()) == 9
    out = pipe.output
    assert (out / "pipeline_summary.tsv").is_file()
    assert (out / "pipeline.yaml").is_file()
    desc = json.loads((out / "dataset_description.json").read_text())
    assert desc["DatasetType"] == "derivative" and desc["GeneratedBy"][0]["Name"] == "mri-suite"

    prov = json.loads((out / "sub-01" / "t1" / "provenance.json").read_text())
    assert prov["Step"] == "mri_suite.mapping.relaxometry.t1_t2_mapping.calculate_t1"
    assert prov["Inputs"][0]["SHA256"]
    assert prov["Parameters"]["model"] == "ir4"
    assert (out / "sub-01" / "pipeline.log").is_file()
    assert list((out / "sub-04" / "ses-b" / "adc").glob("*.nii.gz"))

    # second run: nothing to do
    again = pipe.run()
    assert set(again.loc[again.status != "missing", "status"]) == {"skipped"}

    # changed input -> only that step reruns
    dwi = bids / "sub-02" / "dwi" / "sub-02_dwi.nii.gz"
    os.utime(dwi, ns=(dwi.stat().st_atime_ns, dwi.stat().st_mtime_ns + 10**9))
    third = pipe.run(["02"])
    assert dict(zip(third.step, third.status)) == {"t1": "skipped", "adc": "done"}


@pytest.mark.slow
def test_cli_dry_run_and_run(bids, capsys):
    cfg = _config(bids)
    main(["run", str(cfg), "--dry-run", "--participant", "03"])
    out = capsys.readouterr().out
    assert "sub-03" in out and "missing" in out and "2 step runs planned, 1 with missing" in out
    assert not (bids / "derivatives").exists()

    main(["run", str(cfg), "--participant", "01"])
    assert "2 done" in capsys.readouterr().out


def test_example_pipeline_is_valid():
    from pathlib import Path

    example = Path(__file__).parents[1] / "examples" / "pipeline.yaml"
    assert Pipeline.from_yaml(example).validate() == []
