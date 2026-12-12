"""
Run a YAML-defined pipeline of mri_suite steps over a cohort.

A pipeline file lists the steps to run for every subject (and session); the
runner finds the subjects, fills in each step's file paths, checks everything
before starting, and then runs the subjects in parallel.  Each step writes to
its own folder with a ``provenance.json``, so reruns skip finished work and
every output can be traced to the code, inputs and settings that made it.

Example ``pipeline.yaml``::

    name: relaxometry
    root: /data/study                 # BIDS dataset (sub-*/[ses-*/]...)
    # output: /data/study/derivatives/mri-suite   (the default)
    # subjects: [sub-01, sub-02]                  (default: every sub-* in root)

    steps:
      - name: t1
        function: mapping.relaxometry.t1_t2_mapping.calculate_t1
        inputs:
          input_image: "{subject_dir}/anat/{prefix}_*IRT1.nii.gz"
        params:
          model: ir4
          acq_params: {ti: [100, 300, 600, 1000, 2000, 3000]}

      - name: adc
        function: mapping.diffusion.dwi_mapping.calculate_adc
        inputs:
          input_image: "{subject_dir}/dwi/{prefix}_dwi.nii.gz"
        params:
          b_vals: [0, 500, 1000]

Then::

    mri-suite run pipeline.yaml --dry-run      # check paths and arguments
    mri-suite run pipeline.yaml --jobs 4       # 4 subjects at a time

Templates
---------
Strings under ``inputs`` and ``params`` may use these placeholders:

``{root}``         dataset root
``{output}``       pipeline output folder
``{subject}``      e.g. ``sub-01``
``{session}``      e.g. ``ses-01`` (empty when the dataset has no sessions)
``{subject_dir}``  ``{root}/{subject}[/{session}]``
``{prefix}``       ``sub-01_ses-01`` or ``sub-01`` (BIDS file-name prefix)
``{steps[NAME]}``  output folder of an earlier step ``NAME`` for this subject

An input that contains ``*``, ``?`` or ``[`` is a glob pattern and must match
exactly one file.  A missing input marks that step ``missing`` for that
subject (not every subject has every scan); the other steps still run.

Step options
------------
``function``     dotted path inside ``mri_suite`` (the ``mri_suite.`` prefix is optional)
``inputs``       arguments that are input files: templated and checked to exist
``params``       other arguments (strings are templated too)
``outdir_param`` argument that receives the step's output folder (default
                 ``outdir`` when the function has one; ``null`` for none)

Acquisition settings from the data
----------------------------------
A ``params`` value (at any depth) can be read per subject from the files
next to an input instead of being written into the pipeline::

    params:
      acq_params:
        ti: {from_sidecar: InversionTime, scale: 1000}      # s -> ms
      flip_angle: {from_sidecar: FlipAngle, input: vfa_image}
      tr: {from_sidecar: RepetitionTime, file: "{subject_dir}/anat/{prefix}_T1w.json"}
      b_vals: {from_bval: input_image}                      # FSL .bval next to the image
      b_vecs: {from_bvec: input_image}

``from_sidecar: KEY`` reads ``KEY`` from the input's BIDS JSON sidecar
(``sub-01_dwi.nii.gz`` -> ``sub-01_dwi.json``).  ``input`` names the step
input to read it from (needed only when the step has more than one); ``file``
gives a sidecar or image path instead (templated; a glob must match one
file).  An input that is a list of files gives a list of values, one per
file (e.g. one ``EchoTime`` per echo).  ``from_bval`` / ``from_bvec`` read
the FSL ``.bval`` / ``.bvec`` file next to the named input.  ``scale``
multiplies the values read; ``default`` is used when the key or file is
absent (and is not scaled).  Otherwise a missing value marks the step
``missing`` for that subject.  The values read are part of the rerun check,
shown by ``--dry-run`` and recorded in ``provenance.json``.

Cohort results table
--------------------
A ``results`` section collects region-of-interest statistics from every
step's output maps for every subject into one tidy CSV::

    results:
      rois:
        tumour: "{subject_dir}/anat/{prefix}_label-tumour_mask.nii.gz"
        organs:                                   # label image (atlas)
          path: "{root}/derivatives/seg/{subject}/{prefix}_dseg.nii.gz"
          labels: {1: liver, 2: spleen}
      maps:                         # optional; default: every NIfTI of every step
        t1: "*T1map*.nii.gz"
        adc: ["*ADC*.nii.gz"]
      file: cohort_results.csv      # optional; relative to the output folder

A mask ROI is its non-zero voxels; a label ROI gives one row per listed
label.  ROI paths take the same placeholders as inputs (``{steps[NAME]}``
for a mask made by a step).  The table (``subject, session, step, map, roi,
n, n_nonfinite, mean, sd, median, p25, p75, min, max, file, note``) is
written after every run and by ``mri-suite run --results-only``.  ``map`` is
the file name without the subject/session prefix, so the same map has the
same name for every subject.

QC report
---------
``mri-suite run pipeline.yaml --report`` (or ``--report-only``, or
:meth:`Pipeline.report`) writes ``qc_report.html``: a self-contained page with
the run status of every subject and step, automatic flags (failed or missing
steps, cohort outliers, non-finite ROI values, mixed software versions),
cohort strip plots, a gallery of every map on a shared colour scale with the
ROI outlined, and the provenance of each step.  See
:func:`mri_suite.qc.report.cohort_report`.
"""

from __future__ import annotations

import glob
import hashlib
import importlib
import inspect
import json
import logging
import os
import string
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SUMMARY_FILE = "pipeline_summary.tsv"
PROVENANCE_FILE = "provenance.json"
_GLOB_CHARS = set("*?[")
_PLACEHOLDERS = {"root", "output", "subject", "session", "subject_dir", "prefix", "steps"}
_META_KINDS = ("from_sidecar", "from_bval", "from_bvec")
_META_OPTIONS = {"input", "file", "scale", "default"}
RESULTS_FILE = "cohort_results.csv"
REPORT_FILE = "qc_report.html"
RESULT_COLUMNS = [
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
_NIFTI_SUFFIXES = (".nii.gz", ".nii")


class PipelineError(ValueError):
    """The pipeline file is invalid or cannot run as written."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    name: str
    function: str
    inputs: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    outdir_param: str | None = "outdir"

    def resolve(self):
        """Import and return the step's function."""
        module_name, _, attr = self.function.rpartition(".")
        try:
            return getattr(importlib.import_module(module_name), attr)
        except (ImportError, AttributeError) as exc:
            raise PipelineError(
                f"step {self.name!r}: cannot import {self.function}: {exc}"
            ) from exc


@dataclass(frozen=True)
class Unit:
    """One subject, or one subject-session: the steps run once per unit."""

    subject: str
    session: str = ""

    @property
    def prefix(self) -> str:
        return f"{self.subject}_{self.session}" if self.session else self.subject

    @property
    def label(self) -> str:
        return f"{self.subject}/{self.session}" if self.session else self.subject


def _bids_label(value: str, key: str) -> str:
    value = str(value)
    return value if value.startswith(f"{key}-") else f"{key}-{value}"


def _check_template(text: str, where: str) -> None:
    for _, name, _, _ in string.Formatter().parse(text):
        if name is not None and name.split("[")[0].split(".")[0] not in _PLACEHOLDERS:
            raise PipelineError(
                f"{where}: unknown placeholder {{{name}}} "
                f"(allowed: {', '.join(sorted(_PLACEHOLDERS))})"
            )


def _walk_strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for v in value.values():
            yield from _walk_strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _walk_strings(v)


def _is_meta(value: Any) -> bool:
    return isinstance(value, Mapping) and any(k in value for k in _META_KINDS)


def _walk_meta(value: Any, where: str):
    """Yield ``(where, spec)`` for every metadata lookup inside ``value``."""
    if _is_meta(value):
        yield where, value
    elif isinstance(value, Mapping):
        for k, v in value.items():
            yield from _walk_meta(v, f"{where}.{k}" if where else str(k))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _walk_meta(v, f"{where}[{i}]")


def _meta_input(spec: Mapping[str, Any], step_inputs: Mapping[str, Any]) -> str | None:
    """The step input a lookup reads from (``None`` when it uses ``file``)."""
    kind = next(k for k in _META_KINDS if k in spec)
    if "file" in spec:
        return None
    arg = spec.get("input") if kind == "from_sidecar" else spec[kind]
    if arg in (None, True) and len(step_inputs) == 1:
        return next(iter(step_inputs))
    return arg


def _check_meta(step: Step) -> None:
    for where, spec in _walk_meta(step.params, ""):
        here = f"step {step.name!r}: params.{where}"
        kinds = [k for k in _META_KINDS if k in spec]
        if len(kinds) > 1:
            raise PipelineError(f"{here}: use one of {kinds}, not several")
        kind = kinds[0]
        extra = set(spec) - _META_OPTIONS - {kind}
        if kind != "from_sidecar":
            extra |= {"input"} & set(spec)
        if extra:
            raise PipelineError(f"{here}: unknown keys {sorted(extra)} for {kind}")
        if kind == "from_sidecar" and not isinstance(spec[kind], str):
            raise PipelineError(f"{here}: from_sidecar needs a key name, e.g. EchoTime")
        if "file" in spec and (kind != "from_sidecar" or "input" in spec):
            raise PipelineError(f"{here}: 'file' only works with from_sidecar, without 'input'")
        if "scale" in spec and not isinstance(spec["scale"], (int, float)):
            raise PipelineError(f"{here}: scale must be a number")
        if "file" not in spec and _meta_input(spec, step.inputs) not in step.inputs:
            raise PipelineError(
                f"{here}: {kind} must name one of the step's inputs "
                f"{sorted(step.inputs)} (or use 'file')"
            )


@dataclass
class Pipeline:
    name: str
    steps: list[Step]
    root: Path | None = None
    output: Path | None = None
    subjects: list[str] | None = None
    sessions: list[str] | None = None
    source: Path | None = None  # the YAML file, if loaded from one
    results: Results | None = None

    def __post_init__(self) -> None:
        if not self.steps:
            raise PipelineError("pipeline has no steps")
        names = [s.name for s in self.steps]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise PipelineError(f"duplicate step names: {sorted(dupes)}")
        if self.output is None:
            self.output = (
                self.root / "derivatives" / "mri-suite" if self.root else Path("mri-suite-output")
            )

    # ── loading ────────────────────────────────────────────────────────────
    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any], *, base: Path | None = None) -> Pipeline:
        """Build from a parsed config; relative paths are taken from ``base``."""
        if not isinstance(cfg, Mapping):
            raise PipelineError("pipeline file must be a mapping at the top level")
        known = {
            "name",
            "description",
            "root",
            "bids_root",
            "output",
            "subjects",
            "sessions",
            "steps",
            "results",
        }
        unknown = set(cfg) - known
        if unknown:
            raise PipelineError(f"unknown top-level keys: {sorted(unknown)}")
        base = base or Path.cwd()

        def path(v):
            return None if v in (None, "") else (base / Path(str(v)).expanduser()).resolve()

        steps = []
        for i, raw in enumerate(cfg.get("steps") or []):
            if not isinstance(raw, Mapping) or "function" not in raw:
                raise PipelineError(f"step #{i + 1} needs a 'function'")
            extra = set(raw) - {"name", "function", "inputs", "params", "outdir_param"}
            if extra:
                raise PipelineError(f"step #{i + 1}: unknown keys {sorted(extra)}")
            func = str(raw["function"])
            if not func.startswith("mri_suite."):
                func = f"mri_suite.{func}"
            step = Step(
                name=str(raw.get("name") or func.rsplit(".", 1)[-1]),
                function=func,
                inputs=dict(raw.get("inputs") or {}),
                params=dict(raw.get("params") or {}),
                outdir_param=raw.get("outdir_param", "outdir"),
            )
            for s in _walk_strings([step.inputs, step.params]):
                _check_template(s, f"step {step.name!r}")
            _check_meta(step)
            steps.append(step)
        results = _parse_results(cfg.get("results"), {s.name for s in steps})

        return cls(
            name=str(cfg.get("name") or "pipeline"),
            steps=steps,
            root=path(cfg.get("root", cfg.get("bids_root"))),
            output=path(cfg.get("output")),
            subjects=[_bids_label(s, "sub") for s in cfg["subjects"]]
            if cfg.get("subjects")
            else None,
            sessions=[_bids_label(s, "ses") for s in cfg["sessions"]]
            if cfg.get("sessions")
            else None,
            results=results,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> Pipeline:
        import yaml

        path = Path(path).resolve()
        try:
            cfg = yaml.safe_load(path.read_text())
        except yaml.YAMLError as exc:
            raise PipelineError(f"{path}: invalid YAML: {exc}") from exc
        pipe = cls.from_dict(cfg or {}, base=path.parent)
        pipe.source = path
        return pipe

    # ── planning ───────────────────────────────────────────────────────────
    def units(self, participants: Iterable[str] | None = None) -> list[Unit]:
        """Subjects (and sessions) to process, in sorted order."""
        if self.subjects:
            subjects = list(self.subjects)
        elif self.root and self.root.is_dir():
            subjects = sorted(p.name for p in self.root.glob("sub-*") if p.is_dir())
        else:
            raise PipelineError("no subjects: give 'subjects' or a 'root' with sub-* folders")
        if participants:
            wanted = {_bids_label(p, "sub") for p in participants}
            unknown = wanted - set(subjects)
            if unknown:
                raise PipelineError(f"participants not found: {sorted(unknown)}")
            subjects = [s for s in subjects if s in wanted]

        units: list[Unit] = []
        for sub in subjects:
            if self.root and (self.root / sub).is_dir():
                sessions = sorted(p.name for p in (self.root / sub).glob("ses-*") if p.is_dir())
                if sessions and self.sessions:
                    sessions = [s for s in sessions if s in self.sessions]
                    if not sessions:
                        continue  # subject has none of the requested sessions
            else:
                sessions = list(self.sessions or [])
            if sessions:
                units.extend(Unit(sub, ses) for ses in sessions)
            else:
                units.append(Unit(sub))
        return units

    @property
    def output_dir(self) -> Path:
        """The output directory; ``__post_init__`` always sets it."""
        if self.output is None:
            raise ValueError("Pipeline.output is not set")
        return self.output

    def unit_dir(self, unit: Unit) -> Path:
        return (
            self.output_dir / unit.subject / unit.session
            if unit.session
            else self.output_dir / unit.subject
        )

    def step_dir(self, unit: Unit, step: Step) -> Path:
        return self.unit_dir(unit) / step.name

    def context(self, unit: Unit) -> dict[str, Any]:
        subject_dir = (self.root or Path(".")) / unit.subject
        if unit.session:
            subject_dir = subject_dir / unit.session
        return {
            "root": str(self.root or ""),
            "output": str(self.output),
            "subject": unit.subject,
            "session": unit.session,
            "subject_dir": str(subject_dir),
            "prefix": unit.prefix,
            "steps": {s.name: str(self.step_dir(unit, s)) for s in self.steps},
        }

    def validate(self) -> list[str]:
        """Check every step's function and arguments; return the problems found."""
        problems = []
        for step in self.steps:
            try:
                fn = step.resolve()
            except PipelineError as exc:
                problems.append(str(exc))
                continue
            sig = inspect.signature(fn)
            kwargs = {**step.params, **step.inputs}
            outdir_param = _outdir_param(step, sig)
            if outdir_param:
                kwargs[outdir_param] = "."
            problems += [
                f"step {step.name!r} ({step.function}): {p}" for p in _arg_problems(sig, kwargs)
            ]
            if step.outdir_param and step.outdir_param != "outdir" and not outdir_param:
                problems.append(f"step {step.name!r}: no argument named {step.outdir_param!r}")
        return problems

    def plan(self, participants: Iterable[str] | None = None) -> list[CallPlan]:
        """Resolve every step for every unit (no fitting happens here)."""
        problems = self.validate()
        if problems:
            raise PipelineError("invalid pipeline:\n  " + "\n  ".join(problems))
        plans = []
        for unit in self.units(participants):
            ctx = self.context(unit)
            for step in self.steps:
                plans.append(_plan_call(self, unit, step, ctx))
        return plans

    # ── running ────────────────────────────────────────────────────────────
    def run(
        self,
        participants: Iterable[str] | None = None,
        *,
        jobs: int = 1,
        force: bool = False,
        report: bool = False,
    ):
        """
        Run all steps for all units; return the summary as a DataFrame.

        ``jobs`` units run at a time (each step's voxel-wise fits share the
        remaining cores).  Finished steps whose inputs and settings have not
        changed are skipped unless ``force``.  ``report`` also writes the
        HTML QC report (:meth:`report`).
        """
        import pandas as pd

        from mri_suite.core.parallel import ENV_VAR, resolve_n_jobs

        plans = self.plan(participants)
        by_unit: dict[Unit, list[CallPlan]] = {}
        for p in plans:
            by_unit.setdefault(p.unit, []).append(p)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._write_dataset_files()

        jobs = min(resolve_n_jobs(jobs), max(1, len(by_unit)))
        inner = os.environ.get(ENV_VAR) or str(max(1, (os.cpu_count() or 1) // jobs))
        logger.info(
            "[pipeline %s] %d units x %d steps, %d at a time",
            self.name,
            len(by_unit),
            len(self.steps),
            jobs,
        )
        if jobs == 1:
            results = [_run_unit(u, ps, force, inner) for u, ps in by_unit.items()]
        else:
            from joblib import Parallel, delayed

            results = Parallel(n_jobs=jobs, backend="loky")(
                delayed(_run_unit)(u, ps, force, inner) for u, ps in by_unit.items()
            )
        summary = pd.DataFrame([r for unit_rows in results for r in unit_rows])
        summary.to_csv(self.output_dir / SUMMARY_FILE, sep="\t", index=False)
        if self.results:
            self.collect_results(participants)
        if report:
            self.report(participants)
        return summary

    def report(self, participants: Iterable[str] | None = None, **kwargs) -> Path:
        """Write the HTML QC report from the outputs on disk; return its path."""
        from mri_suite.qc.report import cohort_report

        return cohort_report(self, participants, **kwargs)

    # ── cohort results ─────────────────────────────────────────────────────
    def results_path(self) -> Path:
        if not self.results:
            raise PipelineError("the pipeline has no 'results' section")
        return self.output_dir / self.results.file

    def collect_results(self, participants: Iterable[str] | None = None):
        """
        ROI statistics of every step's output maps for every unit, as a tidy
        DataFrame (one row per unit x step x map x ROI), also written to
        ``results.file`` in the output folder.  Uses what is on disk, so it
        can be rebuilt without rerunning anything.
        """
        import pandas as pd

        if not self.results:
            raise PipelineError("the pipeline has no 'results' section")
        rows = []
        for unit in self.units(participants):
            rows += _unit_results(self, unit)
        table = pd.DataFrame(rows, columns=RESULT_COLUMNS)
        path = self.results_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
        logger.info("[pipeline %s] %d result rows -> %s", self.name, len(table), path)
        return table

    def _write_dataset_files(self) -> None:
        from mri_suite.core.provenance import bids_generated_by

        desc = self.output_dir / "dataset_description.json"
        if self.root and not desc.exists():
            desc.write_text(
                json.dumps(
                    {
                        "Name": f"mri-suite: {self.name}",
                        "BIDSVersion": "1.9.0",
                        "DatasetType": "derivative",
                        "GeneratedBy": [bids_generated_by()],
                        "SourceDatasets": [{"URL": self.root.as_uri()}],
                    },
                    indent=2,
                )
            )
        if self.source:
            (self.output_dir / "pipeline.yaml").write_text(self.source.read_text())


# ---------------------------------------------------------------------------
# Planning and running single calls
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CallPlan:
    unit: Unit
    step: Step
    outdir: Path
    kwargs: dict[str, Any]
    input_files: list[str]
    missing: list[str]  # input templates that matched no file
    outdir_param: str | None
    metadata: dict[str, Any] = field(default_factory=dict)  # params read from the data

    @property
    def status(self) -> str:
        return "missing" if self.missing else "ready"


def _arg_problems(sig: inspect.Signature, kwargs: Mapping[str, Any]) -> list[str]:
    params = sig.parameters
    takes_any = any(p.kind is p.VAR_KEYWORD for p in params.values())
    named = {n for n, p in params.items() if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    problems = []
    unknown = sorted(set(kwargs) - named) if not takes_any else []
    if unknown:
        problems.append(f"unknown argument(s) {unknown} (accepted: {sorted(named)})")
    required = [n for n in named if params[n].default is params[n].empty and n not in kwargs]
    if required:
        problems.append(f"missing a required argument: {', '.join(map(repr, required))}")
    return problems


def _outdir_param(step: Step, sig: inspect.Signature) -> str | None:
    if step.outdir_param and step.outdir_param in sig.parameters:
        return step.outdir_param
    return None


def _fill(value: Any, ctx: Mapping[str, Any]) -> Any:
    if isinstance(value, str):
        return value.format_map(ctx)
    if isinstance(value, Mapping):
        return {k: _fill(v, ctx) for k, v in value.items()}
    if isinstance(value, list):
        return [_fill(v, ctx) for v in value]
    return value


def _find_file(pattern: str) -> str | None:
    if _GLOB_CHARS & set(pattern):
        matches = sorted(glob.glob(pattern))
        if len(matches) > 1:
            raise PipelineError(f"{pattern!r} matches {len(matches)} files: {matches[:3]}...")
        return matches[0] if matches else None
    return pattern if Path(pattern).exists() else None


def _plan_call(pipe: Pipeline, unit: Unit, step: Step, ctx: Mapping[str, Any]) -> CallPlan:
    outdir = pipe.step_dir(unit, step)
    kwargs = _fill(step.params, ctx)
    files, missing = [], []
    for arg, template in step.inputs.items():
        filled = _fill(template, ctx)
        if isinstance(filled, list):
            found = [_find_file(f) for f in filled]
            missing += [f for f, hit in zip(filled, found) if hit is None]
            kwargs[arg] = found
            files += [f for f in found if f]
        else:
            hit = _find_file(filled)
            if hit is None:
                missing.append(filled)
            kwargs[arg] = hit
            files += [hit] if hit else []
    metadata: dict[str, Any] = {}
    if not missing:
        inputs = {arg: kwargs[arg] for arg in step.inputs}
        for arg in step.params:
            kwargs[arg] = _resolve_meta(kwargs[arg], inputs, arg, metadata, missing)
    outdir_param = _outdir_param(step, inspect.signature(step.resolve()))
    if outdir_param:
        kwargs[outdir_param] = str(outdir)
    return CallPlan(unit, step, outdir, kwargs, files, missing, outdir_param, metadata)


class _NoValue(LookupError):
    pass


def _resolve_meta(
    value: Any,
    inputs: Mapping[str, Any],
    where: str,
    found: dict[str, Any],
    problems: list[str],
) -> Any:
    """Replace metadata lookups inside a filled ``params`` value with the values read."""
    if _is_meta(value):
        try:
            found[where] = _read_meta(value, inputs)
        except _NoValue as exc:
            problems.append(f"params.{where}: {exc}")
            return None
        return found[where]
    if isinstance(value, Mapping):
        return {
            k: _resolve_meta(v, inputs, f"{where}.{k}", found, problems) for k, v in value.items()
        }
    if isinstance(value, list):
        return [
            _resolve_meta(v, inputs, f"{where}[{i}]", found, problems) for i, v in enumerate(value)
        ]
    return value


def _read_meta(spec: Mapping[str, Any], inputs: Mapping[str, Any]) -> Any:
    kind = next(k for k in _META_KINDS if k in spec)
    if "file" in spec:
        source = _find_file(spec["file"])
        if source is None:
            if "default" in spec:
                return spec["default"]
            raise _NoValue(f"no file matches {spec['file']}")
    else:
        key = _meta_input(spec, inputs)
        if key is None:
            raise ValueError(f"cannot tell which step input to read the metadata from: {spec}")
        source = inputs[key]
    sources = source if isinstance(source, list) else [source]
    values = []
    for src in sources:
        try:
            values.append(_scale(_read_one(kind, spec, src), spec.get("scale")))
        except _NoValue:
            if "default" not in spec:
                raise
            values.append(spec["default"])
    return values if isinstance(source, list) else values[0]


def _companion(image: str | Path, suffix: str) -> Path:
    from mri_suite.core.io import sidecar_path

    p = Path(image)
    return p if p.name.endswith(suffix) else sidecar_path(p).with_suffix(suffix)


def _read_one(kind: str, spec: Mapping[str, Any], source: str) -> Any:
    if kind == "from_sidecar":
        path = _companion(source, ".json")
        if not path.is_file():
            raise _NoValue(f"no sidecar {path.name}")
        meta = json.loads(path.read_text())
        if spec[kind] not in meta:
            raise _NoValue(f"{path.name} has no {spec[kind]}")
        return meta[spec[kind]]
    import numpy as np

    path = _companion(source, ".bval" if kind == "from_bval" else ".bvec")
    if not path.is_file():
        raise _NoValue(f"no {path.name}")
    return np.loadtxt(path, ndmin=1 if kind == "from_bval" else 2).tolist()


def _scale(value: Any, scale: float | None) -> Any:
    if scale is None:
        return value
    if isinstance(value, list):
        return [_scale(v, scale) for v in value]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(f"{value * scale:.12g}")  # 0.3 s * 1000 -> 300.0, not 300.00000000000006
    raise _NoValue(f"cannot scale non-numeric value {value!r}")


def _spec_hash(plan: CallPlan) -> str:
    """Changes when the function, arguments or input files change."""
    stats = []
    for f in plan.input_files:
        st = Path(f).stat()
        stats.append([f, st.st_size, st.st_mtime_ns])
    blob = json.dumps(
        {"function": plan.step.function, "kwargs": plan.kwargs, "inputs": stats},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def _is_done(plan: CallPlan, spec: str) -> bool:
    prov = plan.outdir / PROVENANCE_FILE
    try:
        return json.loads(prov.read_text()).get("Pipeline", {}).get("SpecHash") == spec
    except (OSError, ValueError):
        return False


def _run_call(plan: CallPlan, force: bool) -> dict[str, Any]:
    from mri_suite.core.provenance import build_provenance, write_provenance_json

    row = {
        "subject": plan.unit.subject,
        "session": plan.unit.session,
        "step": plan.step.name,
        "status": "",
        "seconds": 0.0,
        "outdir": str(plan.outdir),
        "message": "",
    }
    if plan.missing:
        row.update(status="missing", message="; ".join(plan.missing))
        return row
    spec = _spec_hash(plan)
    if not force and _is_done(plan, spec):
        row["status"] = "skipped"
        return row

    plan.outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        plan.step.resolve()(**plan.kwargs)
    except Exception as exc:  # noqa: BLE001  (one failed fit must not stop the cohort)
        logger.exception("[%s] %s failed", plan.unit.label, plan.step.name)
        row.update(status="failed", message=f"{type(exc).__name__}: {exc}")
        return row
    finally:
        row["seconds"] = round(time.perf_counter() - t0, 2)

    record = build_provenance(
        step=plan.step.function,
        inputs=plan.input_files,
        parameters={k: v for k, v in plan.kwargs.items() if k != plan.outdir_param},
        extra={
            "Pipeline": {
                "Step": plan.step.name,
                "Subject": plan.unit.subject,
                "Session": plan.unit.session or None,
                "SpecHash": spec,
                "Seconds": row["seconds"],
                "FromMetadata": plan.metadata or None,
            }
        },
    )
    write_provenance_json(plan.outdir / PROVENANCE_FILE, record)
    row["status"] = "done"
    return row


def _run_unit(unit: Unit, plans: list[CallPlan], force: bool, inner_jobs: str) -> list[dict]:
    """Run one unit's steps in order (in a worker process when ``jobs > 1``)."""
    from mri_suite.core.parallel import ENV_VAR

    old_env = os.environ.get(ENV_VAR)
    os.environ[ENV_VAR] = inner_jobs
    log_path = plans[0].outdir.parent / "pipeline.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    old_level = root.level
    root.addHandler(handler)
    root.setLevel(min(old_level or logging.INFO, logging.INFO))
    try:
        rows = []
        for plan in plans:
            row = _run_call(plan, force)
            logger.info(
                "[%s] %-12s %s %s", unit.label, plan.step.name, row["status"], row["message"]
            )
            rows.append(row)
        return rows
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)
        handler.close()
        if old_env is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = old_env


def format_plan(plans: list[CallPlan]) -> str:
    """Human-readable dry-run table."""
    lines = []
    for p in plans:
        lines.append(f"{p.unit.label:20s} {p.step.name:14s} {p.status}")
        for arg, v in p.kwargs.items():
            if arg in p.step.inputs and v is not None:
                lines.append(f"{'':20s}   {arg} = {v}")
        for where, v in p.metadata.items():
            lines.append(f"{'':20s}   {where} = {v}  (from data)")
        for m in p.missing:
            what = m if ": " in m and not _GLOB_CHARS & set(m) else f"no file matches {m}"
            lines.append(f"{'':20s}   ({what})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Cohort results table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Roi:
    name: str
    path: str  # template
    labels: dict[int, str] | None = None  # None: non-zero voxels are the ROI


@dataclass(frozen=True)
class Results:
    rois: list[Roi]
    maps: dict[str, list[str]] | None = None  # step -> globs; None: every NIfTI
    file: str = RESULTS_FILE


def _parse_results(raw: Any, step_names: set[str]) -> Results | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise PipelineError("results: must be a mapping with 'rois'")
    extra = set(raw) - {"rois", "maps", "file"}
    if extra:
        raise PipelineError(f"results: unknown keys {sorted(extra)}")
    if not isinstance(raw.get("rois"), Mapping) or not raw["rois"]:
        raise PipelineError("results: 'rois' must map ROI names to mask paths")
    rois = []
    for name, spec in raw["rois"].items():
        where = f"results.rois.{name}"
        if isinstance(spec, str):
            spec = {"path": spec}
        if not isinstance(spec, Mapping) or "path" not in spec:
            raise PipelineError(f"{where}: give a path, or a mapping with 'path' and 'labels'")
        if set(spec) - {"path", "labels"}:
            raise PipelineError(f"{where}: unknown keys {sorted(set(spec) - {'path', 'labels'})}")
        _check_template(str(spec["path"]), where)
        labels = spec.get("labels")
        if labels is not None:
            if not isinstance(labels, Mapping) or not labels:
                raise PipelineError(f"{where}: labels must map label values to names")
            try:
                labels = {int(k): str(v) for k, v in labels.items()}
            except (TypeError, ValueError) as exc:
                raise PipelineError(f"{where}: label values must be integers") from exc
        rois.append(Roi(str(name), str(spec["path"]), labels))
    maps = raw.get("maps")
    if maps is not None:
        if not isinstance(maps, Mapping):
            raise PipelineError("results.maps: must map step names to file patterns")
        unknown = set(maps) - step_names
        if unknown:
            raise PipelineError(f"results.maps: no step named {sorted(unknown)}")
        maps = {str(k): [v] if isinstance(v, str) else [str(x) for x in v] for k, v in maps.items()}
    file = str(raw.get("file") or RESULTS_FILE)
    return Results(rois, maps, file)


def _map_name(path: Path, unit: Unit | None = None) -> str:
    """File name without the NIfTI suffix or the unit's ``sub-XX[_ses-YY]_`` prefix."""
    name = path.name
    for suffix in _NIFTI_SUFFIXES:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    else:
        name = path.stem
    if unit is not None and name.startswith(f"{unit.prefix}_"):
        name = name[len(unit.prefix) + 1 :]
    return name


def _load_array(path: str | Path):
    from typing import cast

    import nibabel as nib
    import numpy as np

    data = np.asanyarray(cast(nib.Nifti1Image, nib.load(str(path))).dataobj)
    while data.ndim > 3 and data.shape[-1] == 1:
        data = data[..., 0]
    return data


def _roi_stats(values) -> dict[str, Any]:
    import numpy as np

    values = np.asarray(values, float)
    finite = values[np.isfinite(values)]
    row: dict[str, Any] = {"n": int(finite.size), "n_nonfinite": int(values.size - finite.size)}
    if finite.size:
        p25, median, p75 = np.percentile(finite, [25, 50, 75])
        row.update(
            mean=float(finite.mean()),
            sd=float(finite.std(ddof=1)) if finite.size > 1 else float("nan"),
            median=float(median),
            p25=float(p25),
            p75=float(p75),
            min=float(finite.min()),
            max=float(finite.max()),
        )
    return row


def _unit_maps(pipe: Pipeline, unit: Unit, exclude: set[Path]) -> list[tuple[str, Path]]:
    if pipe.results is None:
        raise ValueError("the pipeline has no 'results' section")
    found = []
    for step in pipe.steps:
        outdir = pipe.step_dir(unit, step)
        if pipe.results.maps is not None and step.name not in pipe.results.maps:
            continue
        patterns = (pipe.results.maps or {}).get(step.name, ["*.nii.gz", "*.nii"])
        if not outdir.is_dir():
            continue
        paths = sorted({p.resolve() for pat in patterns for p in outdir.glob(pat) if p.is_file()})
        found += [(step.name, p) for p in paths if p not in exclude]
    return found


def _unit_results(pipe: Pipeline, unit: Unit) -> list[dict[str, Any]]:
    import numpy as np

    if pipe.results is None:
        raise ValueError("the pipeline has no 'results' section")
    ctx = pipe.context(unit)
    rois = []
    for roi in pipe.results.rois:
        path = _find_file(_fill(roi.path, ctx))
        rois.append((roi, Path(path).resolve() if path else None))
    maps = _unit_maps(pipe, unit, {p for _, p in rois if p})
    masks: dict[str, Any] = {}
    rows = []
    base = {"subject": unit.subject, "session": unit.session}
    for step_name, map_path in maps:
        data = _load_array(map_path)
        rel = os.path.relpath(map_path, pipe.output)
        for roi, roi_path in rois:
            names = list(roi.labels.values()) if roi.labels else [roi.name]
            where = {**base, "step": step_name, "map": _map_name(map_path, unit), "file": rel}
            note = ""
            if roi_path is None:
                note = f"no ROI file for {roi.name}"
            elif data.ndim != 3:
                note = f"skipped: {data.ndim}-D map"
            else:
                if roi.name not in masks:
                    masks[roi.name] = _load_array(roi_path)
                mask = masks[roi.name]
                if mask.shape != data.shape:
                    note = f"ROI {roi.name} shape {mask.shape} != map shape {data.shape}"
            if note:
                rows += [{**where, "roi": n, "n": 0, "n_nonfinite": 0, "note": note} for n in names]
                continue
            if roi.labels:
                for value, label in roi.labels.items():
                    sel = np.rint(mask) == value
                    rows.append({**where, "roi": label, **_roi_stats(data[sel]), "note": ""})
            else:
                rows.append({**where, "roi": roi.name, **_roi_stats(data[mask != 0]), "note": ""})
    return rows
