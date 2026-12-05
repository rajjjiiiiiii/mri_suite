"""
Example 32 — Cohort pipelines and parallel fitting
==================================================
Run several mapping steps for every subject of a BIDS dataset from one YAML
file, and fit voxels on every core.  Runnable as is: it builds a small
synthetic BIDS dataset (3 subjects, inversion-recovery T1 and multi-b DWI) in
a temporary folder.

Sections
--------
  1.  Build a synthetic BIDS dataset
  2.  Write a pipeline file
  3.  Check it (``--dry-run``): paths, arguments, what would run
  4.  Run it, from Python and from the command line
  5.  Rerun: finished steps are skipped; changed settings rerun
  6.  The outputs: per-step folders, provenance, summary table
  7.  Parallel voxel fitting (``n_jobs`` / ``MRI_SUITE_N_JOBS``)

Notes
-----
  - Step ``function`` is any mri_suite function, as a dotted path; ``inputs``
    are files (templated and checked to exist), ``params`` everything else.
  - Placeholders: {root} {output} {subject} {session} {subject_dir} {prefix}
    {steps[NAME]} (output folder of an earlier step NAME, same subject).
  - A subject missing a scan gets status ``missing`` for that step; the
    other steps and subjects still run.
  - ``jobs`` subjects run at a time; each step's voxel fits share the rest
    of the cores.  Parallel fits give the same numbers as serial ones.
  - Full format: ``help(mri_suite.pipeline)``; the template for a real
    dataset is ``examples/pipeline.yaml``.
"""

from __future__ import annotations

import json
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
for i, sub in enumerate(["sub-01", "sub-02", "sub-03"]):
    t1 = np.full(SHAPE, 900.0 + 150 * i)  # ms, differs by subject
    ir = np.abs(1000 * (1 - 2 * np.exp(-np.asarray(TI_MS) / t1[..., None])))
    ir += rng.normal(0, 5, ir.shape)
    (root / sub / "anat").mkdir(parents=True)
    save_nifti(ir, root / sub / "anat" / f"{sub}_IRT1.nii.gz", geometry=geometry,
               provenance=False)
    if sub == "sub-03":
        continue  # no diffusion scan for this subject
    adc = np.full(SHAPE, 0.8e-3 + 0.2e-3 * i)  # mm^2/s
    dwi = 800 * np.exp(-np.asarray(B_VALS) * adc[..., None])
    dwi = np.abs(dwi + rng.normal(0, 4, dwi.shape))
    (root / sub / "dwi").mkdir(parents=True)
    save_nifti(dwi, root / sub / "dwi" / f"{sub}_dwi.nii.gz", geometry=geometry,
               provenance=False)
for path in sorted(root.rglob("*.nii.gz")):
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
      acq_params: {{ti: {TI_MS}}}
  - name: adc
    function: mapping.diffusion.dwi_mapping.calculate_adc
    inputs:
      input_image: "{{subject_dir}}/dwi/{{prefix}}_dwi.nii.gz"
    params:
      b_vals: {B_VALS}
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
print(format_plan(pipe.plan()))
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
# 7. Parallel voxel fitting
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("7. Parallel voxel fitting")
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
