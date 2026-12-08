"""mri_suite.qc.report: HTML QC report over a pipeline run."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest
import yaml

from mri_suite.__main__ import main
from mri_suite.core.io import ImageGeometry, save_nifti
from mri_suite.pipeline import Pipeline
from mri_suite.qc.report import _robust_z, _roi_flags, cohort_report

B = [0, 250, 500, 1000]
SHAPE = (6, 6, 3)
# sub-06 is the outlier; sub-07 has no DWI; sub-08's .bval does not match its
# image (the fit fails); sub-05 has no ROI file.
ADC = {
    "sub-01": 1.00e-3,
    "sub-02": 1.05e-3,
    "sub-03": 0.95e-3,
    "sub-04": 1.02e-3,
    "sub-05": 0.98e-3,
    "sub-06": 2.00e-3,
    "sub-08": 1.00e-3,
}


def _write(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_nifti(arr, path, geometry=ImageGeometry((2, 2, 3)), provenance=False)


@pytest.fixture
def cohort(tmp_path):
    root = tmp_path / "bids"
    root.mkdir()
    (root / "dataset_description.json").write_text('{"Name": "t", "BIDSVersion": "1.9.0"}')
    mask = np.zeros(SHAPE, np.uint8)
    mask[1:5, 1:5] = 1
    b = np.array(B, float)
    for i in range(1, 9):
        sub = f"sub-{i:02d}"
        (root / sub / "anat").mkdir(parents=True)
        if sub != "sub-05":
            _write(root / sub / "anat" / f"{sub}_label-roi_mask.nii.gz", mask)
        if sub == "sub-07":
            continue
        dwi = 1000 * np.exp(-b * ADC[sub]) * np.ones(SHAPE + b.shape)
        _write(root / sub / "dwi" / f"{sub}_dwi.nii.gz", dwi)
        bvals = B[:3] if sub == "sub-08" else B
        (root / sub / "dwi" / f"{sub}_dwi.bval").write_text(" ".join(map(str, bvals)))

    cfg = {
        "name": "adc <qc>",
        "root": str(root),
        "steps": [
            {
                "name": "adc",
                "function": "mapping.diffusion.dwi_mapping.calculate_adc",
                "inputs": {"input_image": "{subject_dir}/dwi/{prefix}_dwi.nii.gz"},
                "params": {"b_vals": {"from_bval": "input_image"}, "n_jobs": 1},
            }
        ],
        "results": {
            "rois": {"roi": "{subject_dir}/anat/{prefix}_label-roi_mask.nii.gz"},
            "maps": {"adc": "*-adc.nii.gz"},
        },
    }
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_robust_z():
    z = _robust_z(np.array([1.0, 1.1, 0.9, 1.05, 0.95, 3.0]))
    assert abs(z[-1]) > 10 and np.all(np.abs(z[:-1]) < 2)
    # identical values: no spread, no outlier
    assert np.all(_robust_z(np.ones(6)) == 0)
    # most values identical: scaled by the mean deviation, the odd one still stands out
    assert _robust_z(np.array([1.0, 1, 1, 1, 1, 2]))[-1] > 3.5


def test_roi_flags_for_nonfinite_values_and_notes():
    table = pd.DataFrame(
        [
            {"subject": "sub-01", "session": "", "step": "t1", "map": "t1", "roi": "a",
             "n": 80, "n_nonfinite": 20, "note": ""},
            {"subject": "sub-02", "session": "", "step": "t1", "map": "t1", "roi": "a",
             "n": 99, "n_nonfinite": 1, "note": ""},
            {"subject": "sub-03", "session": "", "step": "t1", "map": "t1", "roi": "a",
             "n": 0, "n_nonfinite": 0, "note": "no ROI file for a"},
        ]
    )  # fmt: skip
    flags = _roi_flags(table, nonfinite_threshold=0.1)
    assert [(f["subject"], f["kind"]) for f in flags] == [
        ("sub-01", "nonfinite"),
        ("sub-03", "roi"),
    ]
    assert flags[0]["value"] == 0.2 and "20%" in flags[0]["message"]


@pytest.mark.slow
def test_cohort_report(cohort, capsys):
    pipe = Pipeline.from_yaml(cohort)
    pipe.run()
    # one step run made by an older version, one from a modified working copy
    prov_path = pipe.output / "sub-02" / "adc" / "provenance.json"
    prov = json.loads(prov_path.read_text())
    prov.update(Version="3.5.1", GitCommit="0123456789abcdef", GitDirty=True)
    prov_path.write_text(json.dumps(prov))

    main(["run", str(cohort), "--report-only"])
    assert "QC report ->" in capsys.readouterr().out
    page = (pipe.output / "qc_report.html").read_text()
    flags = pd.read_csv(pipe.output / "qc_flags.csv", dtype=str, keep_default_na=False)

    found = {(f.severity, f.kind, f.subject) for f in flags.itertuples()}
    assert found == {
        ("error", "failed", "sub-08"),
        ("warning", "missing", "sub-07"),
        ("warning", "outlier", "sub-06"),
        ("warning", "roi", "sub-05"),
        ("info", "versions", ""),
        ("info", "modified-code", ""),
    }
    assert list(flags.severity) == sorted(flags.severity, key=["error", "warning", "info"].index)
    failed = flags[flags.kind == "failed"].message.item()
    assert "b_vals length 3 != image 4th dim 4" in failed
    assert flags[flags.kind == "missing"].message.item().startswith("no file matches ")
    outlier = flags[flags.kind == "outlier"].iloc[0]
    assert (outlier["step"], outlier["map"], outlier["roi"]) == ("adc", "dwi-adc-adc", "roi")
    assert float(outlier.value) > 3.5

    # self-contained, escaped, and every section present
    assert page.startswith("<!DOCTYPE html>")
    assert not re.search(r"""(src|href)=['"](https?:|//|/)""", page)
    assert "QC report: adc &lt;qc&gt;" in page and "adc <qc>" not in page
    for anchor in ("flags", "status", "cohort", "maps", "provenance"):
        assert f"id='{anchor}'" in page
    # 6 thumbnails (sub-07 has no DWI, sub-08's fit failed) + colour bar + strip plot
    assert page.count("data:image/png;base64,") == 8
    assert page.count("class='card outlier'") == 1
    assert "class='s-failed'" in page and "class='s-missing'" in page
    assert "3.5.1 (0123456)" in page and "(modified)" in page
    # b-values read from each subject's .bval file are listed per subject
    assert "Read from each subject" in page and "[0.0, 250.0, 500.0, 1000.0]" in page


@pytest.mark.slow
def test_report_without_results_section(cohort, tmp_path):
    cfg = yaml.safe_load(cohort.read_text())
    del cfg["results"]
    pipe = Pipeline.from_dict(cfg)
    pipe.run(["01", "02"], report=True)
    page = (pipe.output / "qc_report.html").read_text()
    assert "Add a <code>results</code>" in page
    # no ROI filter: every NIfTI the step wrote is shown (ADC, its SD, mask, S0)
    assert page.count("<details open>") == 4
    # only the two subjects asked for, both fine (an "info" flag appears when the
    # test runs from a working copy with uncommitted changes)
    flags = pd.read_csv(pipe.output / "qc_flags.csv")
    assert set(flags.severity) <= {"info"}

    out = cohort_report(pipe, ["01"], path=tmp_path / "one.html")
    assert out == tmp_path / "one.html" and (tmp_path / "qc_flags.csv").is_file()
    assert "1 subject/session(s)" in out.read_text()
