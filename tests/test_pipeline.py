"""mri_suite.pipeline: YAML pipelines over a BIDS-style cohort."""

from __future__ import annotations

import json
import os
import re

import numpy as np
import pytest
import yaml

from mri_suite.__main__ import main
from mri_suite.core.io import ImageGeometry, save_nifti
from mri_suite.pipeline import Pipeline, PipelineError, Unit, _read_meta, format_plan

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


# ---------------------------------------------------------------------------
# Acquisition settings from sidecars / .bval, and the cohort results table
# ---------------------------------------------------------------------------

T1_TRUE = {"sub-01": (900.0, 1500.0), "sub-02": (1100.0, 1700.0)}  # (left, right) ms
ADC_TRUE = {"sub-01": 1.0e-3, "sub-02": 1.5e-3}
TI_BY_SUBJECT = {"sub-01": [0.1, 0.3, 0.6, 1.0, 2.0, 3.0], "sub-02": [0.15, 0.4, 0.8, 1.6, 3.2]}
B_BY_SUBJECT = {"sub-01": [0, 250, 500, 1000], "sub-02": [0, 100, 400, 800, 1200]}


@pytest.fixture
def bids_meta(tmp_path):
    """
    sub-01/02: IR-T1 whose TIs (in seconds) are only in the sidecar and differ
    by subject, DWI with per-subject .bval/.bvec, a mask and a two-label atlas.
    Each half of the image has one known T1.  sub-03's sidecar has no
    InversionTime and it has no ROI files.
    """
    shape = (6, 6, 2)
    root = tmp_path / "bids"
    root.mkdir()
    (root / "dataset_description.json").write_text('{"Name": "t", "BIDSVersion": "1.9.0"}')
    labels = np.zeros(shape, np.int16)
    labels[:3] = 1
    labels[3:] = 2
    labels[0, 0] = 0  # background voxel
    for sub in ["sub-01", "sub-02", "sub-03"]:
        anat, dwi_dir = root / sub / "anat", root / sub / "dwi"
        ti_s = TI_BY_SUBJECT.get(sub, TI_BY_SUBJECT["sub-01"])
        left, right = T1_TRUE.get(sub, (1000.0, 1000.0))
        t1 = np.where(np.arange(6)[:, None, None] < 3, left, right) * np.ones(shape)
        ir = np.abs(1000 * (1 - 2 * np.exp(-1000 * np.array(ti_s) / t1[..., None])))
        _write(anat / f"{sub}_IRT1.nii.gz", ir)
        sidecar = {"RepetitionTime": 6.0}
        if sub != "sub-03":
            sidecar["InversionTime"] = ti_s
        (anat / f"{sub}_IRT1.json").write_text(json.dumps(sidecar))

        b = np.array(B_BY_SUBJECT.get(sub, B_BY_SUBJECT["sub-01"]), float)
        _write(
            dwi_dir / f"{sub}_dwi.nii.gz",
            1000 * np.exp(-b * ADC_TRUE.get(sub, 1e-3)) * np.ones(shape + b.shape),
        )
        (dwi_dir / f"{sub}_dwi.bval").write_text(" ".join(f"{v:g}" for v in b) + "\n")
        bvec = np.zeros((3, b.size))
        bvec[0, 1:] = 1
        np.savetxt(dwi_dir / f"{sub}_dwi.bvec", bvec, fmt="%g")
        if sub != "sub-03":
            _write(anat / f"{sub}_label-roi_mask.nii.gz", (labels > 0).astype(np.uint8))
            _write(anat / f"{sub}_dseg.nii.gz", labels)
    return root


def _meta_config(root, **extra):
    cfg = {
        "name": "meta",
        "root": str(root),
        "steps": [
            {
                "name": "t1",
                "function": "mapping.relaxometry.t1_t2_mapping.calculate_t1",
                "inputs": {"input_image": "{subject_dir}/anat/{prefix}_IRT1.nii.gz"},
                "params": {
                    "model": "ir4",
                    "acq_params": {"ti": {"from_sidecar": "InversionTime", "scale": 1000}},
                },
            },
            {
                "name": "adc",
                "function": "mapping.diffusion.dwi_mapping.calculate_adc",
                "inputs": {"input_image": "{subject_dir}/dwi/{prefix}_dwi.nii.gz"},
                "params": {"b_vals": {"from_bval": "input_image"}, "n_jobs": 1},
            },
        ],
        "results": {
            "rois": {
                "roi": "{subject_dir}/anat/{prefix}_label-roi_mask.nii.gz",
                "atlas": {
                    "path": "{subject_dir}/anat/{prefix}_dseg.nii.gz",
                    "labels": {1: "left", 2: "right"},
                },
            },
            "maps": {"t1": "*-t1.nii.gz", "adc": "*-adc.nii.gz"},
        },
    }
    cfg.update(extra)
    path = root.parent / "pipeline.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_params_from_sidecar_and_bval(bids_meta):
    pipe = Pipeline.from_yaml(_meta_config(bids_meta))
    plans = {(p.unit.subject, p.step.name): p for p in pipe.plan()}

    t1 = plans[("sub-02", "t1")]
    assert t1.kwargs["acq_params"]["ti"] == [150.0, 400.0, 800.0, 1600.0, 3200.0]
    assert t1.kwargs["model"] == "ir4"
    assert t1.metadata == {"acq_params.ti": [150.0, 400.0, 800.0, 1600.0, 3200.0]}
    assert plans[("sub-01", "t1")].kwargs["acq_params"]["ti"] == [100, 300, 600, 1000, 2000, 3000]
    assert plans[("sub-02", "adc")].kwargs["b_vals"] == B_BY_SUBJECT["sub-02"]

    # no InversionTime in sub-03's sidecar: that step is missing, the rest plans
    bad = plans[("sub-03", "t1")]
    assert bad.status == "missing"
    assert bad.missing == ["params.acq_params.ti: sub-03_IRT1.json has no InversionTime"]
    assert plans[("sub-03", "adc")].status == "ready"

    text = format_plan(list(plans.values()))
    assert "acq_params.ti = [150.0, 400.0" in text and "(from data)" in text
    assert "(params.acq_params.ti: sub-03_IRT1.json has no InversionTime)" in text


def test_sidecar_lookup_options(bids_meta):
    anat = "{subject_dir}/anat/{prefix}"
    step = {
        "name": "t1",
        "function": "mapping.relaxometry.t1_t2_mapping.calculate_t1",
        "inputs": {"input_image": [f"{anat}_IRT1.nii.gz", f"{anat}_IRT1.nii.gz"]},
        "params": {
            "model": "ir4",
            "acq_params": {
                "ti": {"from_sidecar": "InversionTime", "default": [1, 2]},
                "tr": {"from_sidecar": "RepetitionTime", "file": f"{anat}_IRT1.json"},
                "fa": {"from_sidecar": "FlipAngle", "file": f"{anat}_nope.json", "default": 90},
            },
        },
    }
    pipe = Pipeline.from_dict({"root": str(bids_meta), "steps": [step]})
    acq = {p.unit.subject: p.kwargs["acq_params"] for p in pipe.plan()}
    # a list input gives one value per file; default fills a missing key
    assert acq["sub-01"]["ti"] == [TI_BY_SUBJECT["sub-01"]] * 2
    assert acq["sub-03"]["ti"] == [[1, 2], [1, 2]]
    assert acq["sub-01"]["tr"] == 6.0
    assert acq["sub-01"]["fa"] == 90

    bvec = {
        "name": "adc",
        "function": "mapping.diffusion.dwi_mapping.calculate_adc",
        "inputs": {"input_image": "{subject_dir}/dwi/{prefix}_dwi.nii.gz"},
        "params": {"b_vals": {"from_bval": None, "scale": 1e-3}},
    }
    plan = Pipeline.from_dict({"root": str(bids_meta), "steps": [bvec]}).plan(["01"])[0]
    assert plan.kwargs["b_vals"] == [0.0, 0.25, 0.5, 1.0]
    dwi = plan.kwargs["input_image"]
    vecs = _read_meta({"from_bvec": "input_image"}, {"input_image": dwi})
    assert np.shape(vecs) == (3, 4) and vecs[0] == [0, 1, 1, 1]


@pytest.mark.parametrize(
    "params, message",
    [
        ({"b_vals": {"from_bval": "dwi"}}, "must name one of the step's inputs"),
        ({"b_vals": {"from_bval": "input_image", "from_sidecar": "X"}}, "not several"),
        ({"b_vals": {"from_bval": "input_image", "units": "s"}}, "unknown keys ['units']"),
        ({"b_vals": {"from_bval": "input_image", "input": "x"}}, "unknown keys ['input']"),
        ({"b_vals": {"from_sidecar": "X", "scale": "1000"}}, "scale must be a number"),
        ({"b_vals": {"from_sidecar": 3}}, "needs a key name"),
        ({"b_vals": {"from_bval": "input_image", "file": "a.bval"}}, "'file' only works"),
    ],
)
def test_bad_metadata_lookup_is_rejected(bids_meta, params, message):
    step = {
        "name": "adc",
        "function": "mapping.diffusion.dwi_mapping.calculate_adc",
        "inputs": {"input_image": "x.nii.gz", "mask": "m.nii.gz"},
        "params": params,
    }
    with pytest.raises(PipelineError, match=re.escape(message)):
        Pipeline.from_dict({"root": str(bids_meta), "steps": [step]})


@pytest.mark.parametrize(
    "results, message",
    [
        ({"maps": {}}, "'rois' must map"),
        ({"rois": {"a": "x.nii.gz"}, "maps": {"nope": "*"}}, "no step named ['nope']"),
        ({"rois": {"a": {"path": "x", "labels": {"one": "a"}}}}, "label values must be integers"),
        ({"rois": {"a": "{subjectdir}/x.nii.gz"}}, "unknown placeholder {subjectdir}"),
        ({"rois": {"a": "x"}, "format": "csv"}, "unknown keys ['format']"),
    ],
)
def test_bad_results_section_is_rejected(bids_meta, results, message):
    cfg = yaml.safe_load(_meta_config(bids_meta).read_text())
    cfg["results"] = results
    with pytest.raises(PipelineError, match=re.escape(message)):
        Pipeline.from_dict(cfg)


@pytest.mark.slow
def test_cohort_results_table(bids_meta, capsys):
    import pandas as pd

    cfg = _meta_config(bids_meta)
    pipe = Pipeline.from_yaml(cfg)
    summary = pipe.run()
    status = {(r.subject, r.step): r.status for r in summary.itertuples()}
    assert status == {
        ("sub-01", "t1"): "done",
        ("sub-01", "adc"): "done",
        ("sub-02", "t1"): "done",
        ("sub-02", "adc"): "done",
        ("sub-03", "t1"): "missing",
        ("sub-03", "adc"): "done",
    }
    prov = json.loads((pipe.output / "sub-02" / "t1" / "provenance.json").read_text())
    assert prov["Pipeline"]["FromMetadata"] == {
        "acq_params.ti": [150.0, 400.0, 800.0, 1600.0, 3200.0]
    }

    path = pipe.output / "cohort_results.csv"
    table = pd.read_csv(path).fillna({"session": "", "note": ""})
    assert list(table.columns) == [
        "subject",
        "session",
        "step",
        "map",
        "roi",
        "n",
        "n_nonfinite",
        "mean",
        "sd",
        "median",
        "p25",
        "p75",
        "min",
        "max",
        "file",
        "note",
    ]
    rows = {(r.subject, r.step, r.roi): r for r in table.itertuples()}
    # ground truth: each subject was fitted with its own TIs and b-values
    for sub, (left, right) in T1_TRUE.items():
        assert rows[(sub, "t1", "left")].n == 34  # 3*6*2 minus the background column [0, 0, :]
        assert rows[(sub, "t1", "right")].n == 36
        assert rows[(sub, "t1", "left")].median == pytest.approx(left, rel=1e-3)
        assert rows[(sub, "t1", "right")].median == pytest.approx(right, rel=1e-3)
        assert rows[(sub, "t1", "roi")].n == 70
        assert rows[(sub, "adc", "roi")].mean == pytest.approx(ADC_TRUE[sub], rel=1e-3)
        assert rows[(sub, "adc", "roi")].map.endswith("-adc")
    # sub-03: no T1 map, and no ROI files -> rows that say so
    assert ("sub-03", "t1", "roi") not in rows
    note = rows[("sub-03", "adc", "roi")].note
    assert note == "no ROI file for roi" and rows[("sub-03", "adc", "left")].n == 0
    assert len(table) == 2 * 2 * 3 + 3  # (sub-01, sub-02) x (t1, adc) x 3 ROIs + sub-03 adc

    # rebuilt from disk without running anything
    path.unlink()
    main(["run", str(cfg), "--results-only", "--participant", "01"])
    assert "6 result rows" in capsys.readouterr().out
    assert len(pd.read_csv(path)) == 6
