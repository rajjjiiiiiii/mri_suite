"""
Example 30 — Command-line interface (``mri-suite`` / ``python -m mri_suite``)
=============================================================================
A runnable tour of the command-line interface.  It needs no data of your own:
it writes a tiny synthetic dataset to a temporary folder, runs real CLI
commands on it, and shows the Python call each command wraps.

Sections
--------
  1.  The version and the list of subcommands (read from the parser itself)
  2.  Options of each subcommand
  3.  T1 mapping from the CLI, and the same fit from Python
  4.  Liver R2* / iron (LIC) from the CLI
  5.  Log levels (-v / -q), parallel fitting and provenance
  6.  Cohort pipelines: ``mri-suite run`` (see Example 32)

Notes
-----
  - ``mri-suite`` is installed as a console script; ``python -m mri_suite`` is
    the same program and works without the script on ``PATH``.
  - Every mapping subcommand takes ``--outdir DIR`` (default ``output``) and
    ``-v/--verbose`` and ``-q/--quiet``, and writes ``provenance_<subcommand>.json`` to the
    output folder: the suite version, git commit, every argument and a
    SHA-256 of each input file.
  - Log level: WARNING by default, ``-v`` INFO, ``-vv`` DEBUG, ``-q`` errors
    only, ``-qq`` critical only.  Logs go to stderr and results to stdout, so
    ``mri-suite t1 ... > result.txt`` keeps the log off the file.
  - Voxel-wise fits run in parallel when ``MRI_SUITE_N_JOBS`` is set
    (``-1`` = all cores); results are identical to a serial run.
  - The CLI covers the common single-scan workflows.  Use the Python API for
    everything else (masks, intermediate results, other models).

Physics quick reference
-----------------------
  t1  ir4:     S(TI) = |A · (1 − B · exp(−TI / T1))| + C
  liver:       S(TE) = S0 · exp(−R2* · TE);  LIC from an R2* calibration:
               wood2005 (1.5 T, Wood 2005, the default) or rydahl2018
               (3 T; source unverified).  st_pierre2005 is an R2
               (spin-echo) calibration, so the CLI, which fits R2*, rejects it.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from mri_suite import __version__
from mri_suite.__main__ import build_parser
from mri_suite.core.io import ImageGeometry, save_nifti
from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t1

# The library reports progress through logging; show it.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def cli(*args: str, env: dict | None = None, show_stderr: bool = False) -> str:
    """Run ``python -m mri_suite ARGS`` and return its stdout (the results)."""
    cmd = [sys.executable, "-m", "mri_suite", *args]
    print("$ mri-suite " + " ".join(args))
    done = subprocess.run(
        cmd, capture_output=True, text=True, env={**os.environ, **(env or {})}, check=True
    )
    print(done.stdout.rstrip())
    if show_stderr:  # log records go to stderr
        print(f"[stderr, {len(done.stderr.splitlines())} lines]")
        ours = [ln for ln in done.stderr.splitlines() if " mri_suite" in ln]
        print("\n".join(ln[:150] for ln in ours[:4]))
    return done.stdout


work = Path(tempfile.mkdtemp(prefix="mri_suite_cli_"))
rng = np.random.default_rng(0)
geometry = ImageGeometry((1.5, 1.5, 3.0))

# ---------------------------------------------------------------------------
# 1. Version and subcommands
# ---------------------------------------------------------------------------
print("=" * 70)
print("1. Version and subcommands")
print("=" * 70)
cli("--version")

parser = build_parser()
subparsers = next(a for a in parser._actions if a.dest == "subcommand")
for name, help_text in (
    (c.dest, c.help) for c in subparsers._choices_actions
):
    print(f"  {name:<13} {help_text}")

# ---------------------------------------------------------------------------
# 2. Options of each subcommand (what `mri-suite <subcommand> --help` shows)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("2. Options of each subcommand")
print("=" * 70)
for name, sub in subparsers.choices.items():
    print(f"  {sub.format_usage().strip().removeprefix('usage: ')}")

# ---------------------------------------------------------------------------
# 3. T1 mapping: CLI and Python
# ---------------------------------------------------------------------------
# Synthetic inversion-recovery series: 16 x 16 x 2 voxels, T1 from 600 to
# 1600 ms across the image, 6 inversion times.
print("\n" + "=" * 70)
print("3. T1 mapping (inversion recovery, ir4 model)")
print("=" * 70)
ti_ms = [100, 300, 600, 1000, 2000, 3000]
t1_true = np.broadcast_to(np.linspace(600, 1600, 16)[:, None, None], (16, 16, 2))
signal = np.abs(1000 * (1 - 2 * np.exp(-np.asarray(ti_ms) / t1_true[..., None])))
signal += rng.normal(0, 5, signal.shape)
ir_path = save_nifti(signal.astype(np.float32), work / "sub01_IR.nii.gz", geometry=geometry)

# --acq-params takes a JSON string or the path of a .json file.
out = cli(
    "t1", str(ir_path),
    "--model", "ir4",
    "--acq-params", json.dumps({"ti": ti_ms}),
    "--outdir", str(work / "t1_cli"),
)

# The same fit from Python (the CLI calls exactly this function):
result = calculate_t1(
    str(ir_path), model="ir4", acq_params={"ti": ti_ms}, outdir=str(work / "t1_py")
)
t1_map = result["t1"]
err = np.median(np.abs(t1_map - t1_true) / t1_true)
print(f"\nPython API: median |T1 error| = {100 * err:.2f} %")
print(f"Outputs: {sorted(p.name for p in (work / 't1_py').glob('*.nii.gz'))}")

# ---------------------------------------------------------------------------
# 4. Liver R2* and iron concentration
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. Liver R2* and LIC")
print("=" * 70)
te_ms = [1.2, 2.4, 3.6, 4.8, 6.0, 7.2, 8.4, 9.6]
r2s_true = np.broadcast_to(np.linspace(40, 400, 16)[:, None, None], (16, 16, 2))  # s^-1
me = 800 * np.exp(-r2s_true[..., None] * np.asarray(te_ms) / 1000)
me = np.abs(me + rng.normal(0, 4, me.shape))
me_path = save_nifti(me.astype(np.float32), work / "sub01_mGRE.nii.gz", geometry=geometry)

cli(
    "liver", str(me_path),
    "--te-ms-json", json.dumps(te_ms),
    "--field-T", "1.5",
    "--lic-model", "wood2005",
    "--outdir", str(work / "liver"),
)
# Python: mapping.body.liver_mapping.fit_r2star(...) then estimate_lic(...).
# For fat fraction (PDFF) use the Python API: see Examples 19 and 31.

# ---------------------------------------------------------------------------
# 5. Logging, parallel fits, provenance
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("5. Log levels, parallel fitting, provenance")
print("=" * 70)
# Log records go to stderr, results to stdout.  Default level: WARNING.
#   -v  INFO     -vv  DEBUG     -q  errors only     -qq  critical only
t1_args = (
    "t1", str(ir_path), "--model", "ir4",
    "--acq-params", json.dumps({"ti": ti_ms}),
)
for flag in ("-q", "-v", "-vv"):
    cli(*t1_args, flag, "--outdir", str(work / f"t1_log{flag}"), show_stderr=True)
# MRI_SUITE_N_JOBS=-1 fits voxels on every core; same results as serial.
cli(
    "t1", str(ir_path), "--model", "ir4",
    "--acq-params", json.dumps({"ti": ti_ms}),
    "--outdir", str(work / "t1_parallel"),
    env={"MRI_SUITE_N_JOBS": "-1"},
)
record = json.loads((work / "t1_cli" / "provenance_t1.json").read_text())
print("\nprovenance_t1.json records:", ", ".join(sorted(record)))

# ---------------------------------------------------------------------------
# 6. Cohort pipelines
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("6. Cohort pipelines")
print("=" * 70)
print(
    "Run several steps for every subject in a BIDS dataset from one YAML file:\n"
    "  mri-suite run examples/pipeline.yaml --dry-run   # check, list what would run\n"
    "  mri-suite run examples/pipeline.yaml --jobs 4    # 4 subjects at a time\n"
    "Finished steps are skipped on rerun.  Example 32 runs one end to end."
)
print(f"\nmri_suite {__version__}; files written to {work}")
