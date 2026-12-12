"""Run the example scripts on synthetic data.

    python examples/run_example.py 01              # one example (number or file name)
    python examples/run_example.py 01 02 05        # several
    python examples/run_example.py --all           # all of them
    python examples/run_example.py --list          # what each example needs
    python examples/run_example.py 01 --keep       # keep the work folder and print its path

Each run happens in a fresh temporary folder.  If ``examples/demo/<name>.py`` exists (for
``NN_<name>.py``, so ``examples/demo/t1_t2_mapping.py`` goes with
``01_t1_t2_mapping.py``), its
``make(data_dir)`` writes the synthetic inputs to ``<work folder>/data`` first; the example
then runs there with ``MPLBACKEND=Agg``, so ``data/...`` paths and ``./output`` folders
resolve inside the temporary folder and nothing is written into the repository.

Examples that build their own data (30 and 32-36) need no generator.  A generator can set
``REQUIRES = ["antspynet", ...]``: the example is skipped when one of those packages is not
installed.  ``TIMEOUT = 300`` (seconds) raises the default of 180.

Exit code is 0 when no example failed (skips do not count as failures).
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_TIMEOUT = 180


def example_files() -> list[Path]:
    return sorted(p for p in HERE.glob("[0-9][0-9]_*.py"))


def _number(path: Path) -> str:
    return path.name[:2]


def _generator(path: Path):
    """The ``examples/demo/<name>.py`` module for ``NN_<name>.py``, or ``None`` if there is none."""
    name = path.stem[3:]
    if not (HERE / "demo" / f"{name}.py").exists():
        return None
    sys.path.insert(0, str(HERE))
    try:
        return importlib.import_module(f"demo.{name}")
    finally:
        sys.path.pop(0)


def _select(args: list[str]) -> list[Path]:
    files = example_files()
    if not args:
        return files
    chosen = []
    for a in args:
        match = [f for f in files if f.name == a or _number(f) == a.zfill(2) or f.stem == a]
        if not match:
            sys.exit(f"no example matches {a!r}")
        chosen.extend(match)
    return chosen


def run_one(path: Path, keep: bool = False) -> tuple[str, str, float]:
    """Returns (status, detail, seconds); status is PASS, FAIL or SKIP."""
    number = _number(path)
    gen = _generator(path)
    work = Path(tempfile.mkdtemp(prefix=f"example_{number}_"))
    start = time.time()
    try:
        timeout = DEFAULT_TIMEOUT
        if gen is not None:
            missing = [
                m for m in getattr(gen, "REQUIRES", []) if importlib.util.find_spec(m) is None
            ]
            if missing:
                return "SKIP", f"needs {', '.join(missing)}", 0.0
            timeout = getattr(gen, "TIMEOUT", DEFAULT_TIMEOUT)
            (work / "data").mkdir()
            gen.make(work / "data")
        env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"}
        try:
            done = subprocess.run(
                [sys.executable, str(path)],
                cwd=work,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return "FAIL", f"timed out after {timeout} s", time.time() - start
        seconds = time.time() - start
        if done.returncode != 0:
            tail = "\n".join((done.stderr or done.stdout).strip().splitlines()[-12:])
            return "FAIL", tail, seconds
        return "PASS", "", seconds
    finally:
        if keep:
            print(f"  work folder: {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("examples", nargs="*", help="numbers or file names (default with --all: all)")
    ap.add_argument("--all", action="store_true", help="run every example")
    ap.add_argument("--list", action="store_true", help="list examples and their generators")
    ap.add_argument("--keep", action="store_true", help="keep each work folder")
    args = ap.parse_args()

    if args.list:
        for f in example_files():
            gen = _generator(f)
            note = "self-contained" if gen is None else "generator"
            if gen is not None and getattr(gen, "REQUIRES", []):
                note += f" (needs {', '.join(gen.REQUIRES)})"
            print(f"{f.name:46s} {note}")
        return 0
    if not args.examples and not args.all:
        ap.print_usage()
        return 2

    failed = 0
    for path in _select([] if args.all else args.examples):
        status, detail, secs = run_one(path, keep=args.keep)
        print(f"{status:4s} {path.name:46s} {secs:6.1f} s" + (f"  {detail}" if status == "SKIP" else ""))
        if status == "FAIL":
            failed += 1
            print("\n".join("      " + line for line in detail.splitlines()))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
