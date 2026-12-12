"""The examples, the notebook and the README's code samples stay in step with the API.

Most examples read the user's own scans, so they cannot run in CI.  Instead
this checks them statically against the installed package:

* every ``mri_suite`` name they import exists;
* every call to an ``mri_suite`` function or class binds to its real
  signature (no unknown keyword, no missing required argument);
* every third-party module they import is installed, unless it is an
  optional extra or is imported inside ``try: ... except ImportError``.

It cannot check what the code does with a result; run an example on real
data for that.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import json
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))

# Optional third-party packages an example may need but CI does not install.
OPTIONAL = {"antspynet", "tensorflow", "torch", "totalsegmentator", "pydicom", "dipy"}

pytestmark = pytest.mark.skipif(
    not EXAMPLES and not NOTEBOOKS, reason="examples/ not in this checkout"
)


@dataclass
class Source:
    name: str
    tree: ast.Module
    where: callable  # line number -> human-readable location


def _example(path: Path) -> Source:
    return Source(path.name, ast.parse(path.read_text()), lambda n: f"{path.name}:{n}")


def _notebook(path: Path) -> Source:
    """All code cells as one module (cells share names), magics removed."""
    lines: list[str] = []
    origin: list[tuple[int, int]] = []  # per line: (cell index, line in cell)
    for i, cell in enumerate(json.loads(path.read_text())["cells"]):
        if cell["cell_type"] != "code":
            continue
        for j, line in enumerate("".join(cell["source"]).splitlines(), 1):
            stripped = line.lstrip()
            lines.append("" if stripped.startswith(("%", "!")) else line)
            origin.append((i, j))
        lines.append("")
        origin.append((i, 0))

    def where(n: int) -> str:
        cell, line = origin[n - 1]
        return f"{path.name} cell {cell} line {line}"

    return Source(path.name, ast.parse("\n".join(lines)), where)


def _readme(path: Path) -> Source:
    """All ```python blocks of a Markdown file as one module, like notebook cells."""
    lines: list[str] = []
    origin: list[int] = []  # per line: line number in the Markdown file
    block = False
    for n, line in enumerate(path.read_text().splitlines(), 1):
        fence = line.strip()
        if not block and fence == "```python":
            block = True
            continue
        if block and fence == "```":
            block = False
            lines.append("")
            origin.append(n)
            continue
        if block:
            lines.append(line)
            origin.append(n)

    return Source(path.name, ast.parse("\n".join(lines)), lambda k: f"{path.name}:{origin[k - 1]}")


README = ROOT / "README.md"
SOURCES = (
    [_example(p) for p in EXAMPLES]
    + [_notebook(p) for p in NOTEBOOKS]
    + ([_readme(README)] if README.exists() else [])
)


def _guarded_imports(tree: ast.Module) -> set[int]:
    """ids of import nodes inside ``try`` blocks that catch ImportError."""
    guarded: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        caught = {ast.unparse(h.type) if h.type is not None else "" for h in node.handlers}
        if caught & {"", "ImportError", "ModuleNotFoundError", "Exception"} or any(
            "ImportError" in c for c in caught
        ):
            for stmt in node.body:
                for sub in ast.walk(stmt):
                    if isinstance(sub, (ast.Import, ast.ImportFrom)):
                        guarded.add(id(sub))
    return guarded


def _resolve(module: str, attr: str | None):
    mod = importlib.import_module(module)
    if attr is None:
        return mod
    if hasattr(mod, attr):
        return getattr(mod, attr)
    return importlib.import_module(f"{module}.{attr}")


def _problems(src: Source) -> list[str]:
    problems: list[str] = []
    names: dict[str, object] = {}
    guarded = _guarded_imports(src.tree)

    # Collect imported names first; calls are checked against them below.
    for node in ast.walk(src.tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            top = node.module.split(".")[0]
            if top == "mri_suite":
                for a in node.names:
                    try:
                        names[a.asname or a.name] = _resolve(node.module, a.name)
                    except Exception as e:  # noqa: BLE001 - report any failure
                        problems.append(
                            f"{src.where(node.lineno)}: cannot import {a.name} from "
                            f"{node.module} ({type(e).__name__}: {e})"
                        )
            elif (
                id(node) not in guarded
                and top not in OPTIONAL
                and importlib.util.find_spec(top) is None
            ):
                problems.append(f"{src.where(node.lineno)}: module {top!r} is not installed")
        elif isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                if top == "mri_suite":
                    try:
                        mod = importlib.import_module(a.name)
                    except Exception as e:  # noqa: BLE001
                        problems.append(f"{src.where(node.lineno)}: cannot import {a.name} ({e})")
                        continue
                    names[a.asname or top] = mod if a.asname else importlib.import_module(top)
                elif (
                    id(node) not in guarded
                    and top not in OPTIONAL
                    and importlib.util.find_spec(top) is None
                ):
                    problems.append(f"{src.where(node.lineno)}: module {top!r} is not installed")

    for node in ast.walk(src.tree):
        if not isinstance(node, ast.Call):
            continue
        target = _call_target(node.func, names)
        if target is None:
            continue
        label, obj = target
        if isinstance(obj, str):  # attribute missing from a module
            problems.append(f"{src.where(node.lineno)}: {obj}")
            continue
        if not callable(obj) or inspect.ismodule(obj):
            continue
        if any(isinstance(a, ast.Starred) for a in node.args) or any(
            k.arg is None for k in node.keywords
        ):
            continue  # *args / **kwargs: cannot check statically
        try:
            sig = inspect.signature(obj)
        except (TypeError, ValueError):
            continue
        try:
            sig.bind(*([None] * len(node.args)), **{k.arg: None for k in node.keywords})
        except TypeError as e:
            problems.append(f"{src.where(node.lineno)}: {label}{sig}: {e}")
    return problems


def _call_target(func: ast.expr, names: dict[str, object]):
    """(label, object) for a call to a known mri_suite name, else None."""
    if isinstance(func, ast.Name) and func.id in names:
        return func.id, names[func.id]
    # module.attr(...) or module.sub.attr(...)
    chain: list[str] = []
    node = func
    while isinstance(node, ast.Attribute):
        chain.append(node.attr)
        node = node.value
    if not (isinstance(node, ast.Name) and node.id in names and chain):
        return None
    obj = names[node.id]
    if not inspect.ismodule(obj):
        return None  # a method on an mri_suite object: not resolved statically
    path = [node.id]
    for attr in reversed(chain):
        path.append(attr)
        if not inspect.ismodule(obj):
            return None
        nxt = getattr(obj, attr, None)
        if nxt is None:
            try:
                nxt = importlib.import_module(f"{obj.__name__}.{attr}")
            except ImportError:
                return ".".join(path), f"{obj.__name__} has no attribute {attr!r}"
        obj = nxt
    return ".".join(path), obj


@pytest.mark.parametrize("src", SOURCES, ids=[s.name for s in SOURCES])
def test_example_matches_api(src):
    problems = _problems(src)
    assert not problems, f"{len(problems)} problem(s):\n  " + "\n  ".join(problems)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.name for p in NOTEBOOKS])
def test_notebook_has_no_outputs(path):
    """Notebooks are committed without outputs or execution counts (nbstripout does it)."""
    cells = json.loads(path.read_text())["cells"]
    dirty = [
        i
        for i, c in enumerate(cells)
        if c["cell_type"] == "code" and (c.get("outputs") or c.get("execution_count") is not None)
    ]
    assert not dirty, (
        f"{path.name} has outputs or execution counts in cells {dirty}; "
        "run `uv run pre-commit run nbstripout --all-files`"
    )


# Examples that build their own synthetic data run in full.
SELF_CONTAINED = [
    "30_cli_usage.py",
    "32_cohort_pipeline.py",
    "33_denoising.py",
    "34_normalization_spatial.py",
    "35_calibration_motion.py",
    "36_distortion_defacing_registration.py",
]


@pytest.mark.slow
@pytest.mark.parametrize("script", SELF_CONTAINED)
def test_self_contained_example_runs(script, tmp_path):
    import os
    import subprocess
    import sys

    env = {**os.environ, "MPLBACKEND": "Agg", "TMPDIR": str(tmp_path)}
    done = subprocess.run(
        [sys.executable, str(ROOT / "examples" / script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-3000:]
