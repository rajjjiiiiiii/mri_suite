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


@dataclass
class Pipeline:
    name: str
    steps: list[Step]
    root: Path | None = None
    output: Path | None = None
    subjects: list[str] | None = None
    sessions: list[str] | None = None
    source: Path | None = None  # the YAML file, if loaded from one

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
            steps.append(step)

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

    def unit_dir(self, unit: Unit) -> Path:
        return (
            self.output / unit.subject / unit.session
            if unit.session
            else self.output / unit.subject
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
    ):
        """
        Run all steps for all units; return the summary as a DataFrame.

        ``jobs`` units run at a time (each step's voxel-wise fits share the
        remaining cores).  Finished steps whose inputs and settings have not
        changed are skipped unless ``force``.
        """
        import pandas as pd

        from mri_suite.core.parallel import ENV_VAR, resolve_n_jobs

        plans = self.plan(participants)
        by_unit: dict[Unit, list[CallPlan]] = {}
        for p in plans:
            by_unit.setdefault(p.unit, []).append(p)

        self.output.mkdir(parents=True, exist_ok=True)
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
        summary.to_csv(self.output / SUMMARY_FILE, sep="\t", index=False)
        return summary

    def _write_dataset_files(self) -> None:
        from mri_suite.core.provenance import bids_generated_by

        desc = self.output / "dataset_description.json"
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
            (self.output / "pipeline.yaml").write_text(self.source.read_text())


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
    outdir_param = _outdir_param(step, inspect.signature(step.resolve()))
    if outdir_param:
        kwargs[outdir_param] = str(outdir)
    return CallPlan(unit, step, outdir, kwargs, files, missing, outdir_param)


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
        for m in p.missing:
            lines.append(f"{'':20s}   (no file matches {m})")
    return "\n".join(lines)
