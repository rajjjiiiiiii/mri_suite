"""
Example 32 — Cohort pipelines and parallel fitting
==================================================
Run several mapping steps for every subject of a BIDS dataset from one YAML
file, read each subject's acquisition settings from its own sidecars, collect
ROI statistics for the whole cohort into one table, and fit voxels on every
core.  Runnable as is: it builds a small synthetic BIDS dataset (3 subjects,
inversion-recovery T1 and multi-b DWI, with JSON sidecars, .bval files and a
mask) in a temporary folder.

Sections
--------
  1.  Build a synthetic BIDS dataset
  2.  Write a pipeline file
  3.  Check it (``--dry-run``): paths, arguments, what would run
  4.  Run it, from Python and from the command line
  5.  Rerun: finished steps are skipped; changed settings rerun
  6.  The outputs: per-step folders, provenance, summary table
  7.  Cohort results table: ROI statistics of every map, every subject
  8.  HTML QC report: flags, status, cohort plots, map gallery, provenance
  9.  Parallel voxel fitting (``n_jobs`` / ``MRI_SUITE_N_JOBS``)

Notes
-----
  - Step ``function`` is any mri_suite function, as a dotted path; ``inputs``
    are files (templated and checked to exist), ``params`` everything else.
  - Placeholders: {root} {output} {subject} {session} {subject_dir} {prefix}
    {steps[NAME]} (output folder of an earlier step NAME, same subject).
  - A subject missing a scan gets status ``missing`` for that step; the
    other steps and subjects still run.
  - ``{from_sidecar: KEY, scale: ...}`` and ``{from_bval: INPUT}`` read a
    parameter from each subject's own files, so subjects scanned with
    different TIs or b-values share one pipeline file.
  - ``jobs`` subjects run at a time; each step's voxel fits share the rest
    of the cores.  Parallel fits give the same numbers as serial ones.
  - Full format: ``help(mri_suite.pipeline)``; the template for a real
    dataset is ``examples/pipeline.yaml``.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mri_suite.core.io import ImageGeometry, save_nifti
from mri_suite.mapping.diffusion.dwi_mapping import calculate_adc
from mri_suite.pipeline import Pipeline, format_plan

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

rng = np.random.default_rng(0)
work = Path(tempfile.mkdtemp(prefix="mri_suite_cohort_"))
root = work / "bids"
geometry = ImageGeometry((2.0, 2.0, 4.0))
SHAPE = (24, 24, 4)
TI_MS = [100, 300, 600, 1000, 2000, 3000]
B_VALS = [0, 50, 100, 200, 500, 1000]

# ---------------------------------------------------------------------------
# 1. Synthetic BIDS dataset
# ---------------------------------------------------------------------------
print("=" * 70)
print("1. Synthetic BIDS dataset")
print("=" * 70)
(root).mkdir(parents=True)
(root / "dataset_description.json").write_text(
    json.dumps({"Name": "synthetic", "BIDSVersion": "1.9.0"})
)
# sub-02 was scanned with other TIs and b-values: the pipeline reads each
# subject's own from its sidecar (.json) and .bval file.
TI_BY_SUB = {"sub-02": [150, 400, 800, 1600, 3200]}
B_BY_SUB = {"sub-02": [0, 100, 300, 600, 900]}
mask = np.zeros(SHAPE, np.uint8)
mask[6:18, 6:18] = 1  # a square "lesion" ROI
for i, sub in enumerate(["sub-01", "sub-02", "sub-03"]):
    ti = np.asarray(TI_BY_SUB.get(sub, TI_MS), float)
    t1 = np.full(SHAPE, 900.0 + 150 * i)  # ms, differs by subject
    ir = np.abs(1000 * (1 - 2 * np.exp(-ti / t1[..., None])))
    ir += rng.normal(0, 5, ir.shape)
    anat = root / sub / "anat"
    anat.mkdir(parents=True)
    save_nifti(ir, anat / f"{sub}_IRT1.nii.gz", geometry=geometry, provenance=False)
    (anat / f"{sub}_IRT1.json").write_text(
        json.dumps({"InversionTime": (ti / 1000).tolist(), "RepetitionTime": 6.0})
    )
    save_nifti(mask, anat / f"{sub}_label-lesion_mask.nii.gz", geometry=geometry,
               provenance=False)
    if sub == "sub-03":
        continue  # no diffusion scan for this subject
    b = np.asarray(B_BY_SUB.get(sub, B_VALS), float)
    adc = np.full(SHAPE, 0.8e-3 + 0.2e-3 * i)  # mm^2/s
    dwi = 800 * np.exp(-b * adc[..., None])
    dwi = np.abs(dwi + rng.normal(0, 4, dwi.shape))
    (root / sub / "dwi").mkdir(parents=True)
    save_nifti(dwi, root / sub / "dwi" / f"{sub}_dwi.nii.gz", geometry=geometry,
               provenance=False)
    (root / sub / "dwi" / f"{sub}_dwi.bval").write_text(" ".join(f"{v:g}" for v in b))
for path in sorted(root.rglob("sub-*/*/*.*")):
    print(" ", path.relative_to(root))

# ---------------------------------------------------------------------------
# 2. Pipeline file
# ---------------------------------------------------------------------------
config = work / "pipeline.yaml"
config.write_text(f"""\
name: t1-adc
root: {root}
steps:
  - name: t1
    function: mapping.relaxometry.t1_t2_mapping.calculate_t1
    inputs:
      input_image: "{{subject_dir}}/anat/{{prefix}}_*IRT1.nii.gz"
    params:
      model: ir4
      acq_params:
        ti: {{from_sidecar: InversionTime, scale: 1000}}   # sidecar: s -> ms
  - name: adc
    function: mapping.diffusion.dwi_mapping.calculate_adc
    inputs:
      input_image: "{{subject_dir}}/dwi/{{prefix}}_dwi.nii.gz"
    params:
      b_vals: {{from_bval: input_image}}
results:
  rois:
    lesion: "{{subject_dir}}/anat/{{prefix}}_label-lesion_mask.nii.gz"
  maps:
    t1: "*-t1.nii.gz"
    adc: "*-adc.nii.gz"
""")
print("\n" + "=" * 70)
print("2. Pipeline file")
print("=" * 70)
print(config.read_text())

# ---------------------------------------------------------------------------
# 3. Dry run: everything is checked before anything runs
# ---------------------------------------------------------------------------
print("=" * 70)
print("3. Dry run")
print("=" * 70)
pipe = Pipeline.from_yaml(config)
problems = pipe.validate()  # unknown functions/arguments, bad templates
print("problems:", problems or "none")
print(format_plan(pipe.plan()))  # "(from data)": the TIs and b-values read per subject
# Same from the shell:  mri-suite run pipeline.yaml --dry-run

# ---------------------------------------------------------------------------
# 4. Run
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. Run (2 subjects at a time)")
print("=" * 70)
summary = pipe.run(jobs=2)
print(summary[["subject", "step", "status", "seconds"]].to_string(index=False))

# ---------------------------------------------------------------------------
# 5. Rerun: unchanged steps are skipped
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("5. Rerun from the command line")
print("=" * 70)
done = subprocess.run(
    [sys.executable, "-m", "mri_suite", "run", str(config), "--jobs", "2"],
    capture_output=True, text=True, check=True,
)
print(done.stdout.strip())
# Changing a step's settings or input files reruns that step only; --force
# reruns everything.

# ---------------------------------------------------------------------------
# 6. Outputs
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("6. Outputs")
print("=" * 70)
# <output>/<subject>[/<session>]/<step>/: the maps, a JSON sidecar per map,
# and the step's provenance.json.  Shown for one subject:
for path in sorted(pipe.output.glob("*.*")) + sorted((pipe.output / "sub-01").rglob("*.*")):
    print(" ", path.relative_to(pipe.output))
table = pd.read_csv(pipe.output / "pipeline_summary.tsv", sep="\t")
print(f"\npipeline_summary.tsv: {len(table)} rows; status counts "
      f"{table['status'].value_counts().to_dict()}")
record = json.loads(next(pipe.output.rglob("t1/provenance.json")).read_text())
print("a step's provenance.json records:", ", ".join(sorted(record)))

# ---------------------------------------------------------------------------
# 7. Cohort results table
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("7. Cohort results table")
print("=" * 70)
# Written after every run (cohort_results.csv); rebuild it from the outputs on
# disk with pipe.collect_results() or `mri-suite run pipeline.yaml --results-only`.
results = pd.read_csv(pipe.results_path())
cols = ["subject", "step", "map", "roi", "n", "mean", "sd", "median"]
print(results[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
t1_rows = results[results.step == "t1"].set_index("subject")["median"]
print("T1 medians (true 900 / 1050 / 1200 ms):",
      " / ".join(f"{t1_rows[s]:.0f}" for s in ["sub-01", "sub-02", "sub-03"]))

# ---------------------------------------------------------------------------
# 8. HTML QC report
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("8. HTML QC report")
print("=" * 70)
# One self-contained page to review (and archive with the study); the same
# from the shell: `mri-suite run pipeline.yaml --report` (or --report-only).
report = pipe.report()
flags = pd.read_csv(report.with_name("qc_flags.csv")).fillna("")
print(f"{report}  ({report.stat().st_size / 1024:.0f} KB)")
print("flags:", flags[["severity", "kind", "subject", "step"]].to_string(index=False))

# ---------------------------------------------------------------------------
# 9. Parallel voxel fitting
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("9. Parallel voxel fitting")
print("=" * 70)
# Fit functions take n_jobs: None (default) reads MRI_SUITE_N_JOBS and is
# serial without it; -1 uses every core.  Small images stay serial (process
# start-up would cost more than it saves).
big = np.full((64, 64, 8), 1.0e-3)
dwi = 800 * np.exp(-np.asarray(B_VALS) * big[..., None])
dwi = np.abs(dwi + rng.normal(0, 4, dwi.shape))
dwi_path = save_nifti(dwi, work / "big_dwi.nii.gz", geometry=geometry, provenance=False)

timings, maps = {}, {}
for n_jobs in (1, -1):
    t0 = time.perf_counter()
    out = calculate_adc(str(dwi_path), B_VALS, outdir=str(work / f"adc_{n_jobs}"),
                        n_jobs=n_jobs)
    timings[n_jobs] = time.perf_counter() - t0
    maps[n_jobs] = out["adc"]
print(f"serial: {timings[1]:.2f} s   all cores ({os.cpu_count()}): {timings[-1]:.2f} s")
print("identical maps:", bool(np.array_equal(maps[1], maps[-1])))
print(f"\nFiles written to {work}")
