"""Run the example scripts on synthetic data.

    python examples/run_example.py 01              # one example (number or file name)
    python examples/run_example.py 01 02 05        # several
    python examples/run_example.py --all           # all of them
    python examples/run_example.py --all -j 4      # all of them, four at a time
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
installed.  ``TIMEOUT = 900`` (seconds) raises the time limit above the default of 600.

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
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
# A guard against a hung example, not a speed target: CI runners vary, and four
# examples at a time can run 2-3x slower than one alone.
DEFAULT_TIMEOUT = 600
# The slowest examples (longest first), started first when examples run in parallel.
SLOW_FIRST = ["08", "32", "27", "15", "01", "33", "30"]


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


def _thread_env(threads: int | None) -> dict[str, str]:
    """Thread limits for one example when several run at once, so they do not oversubscribe."""
    if not threads:
        return {}
    n = str(threads)
    return {
        "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": n,  # ANTs registration
        "OMP_NUM_THREADS": n,
        "OPENBLAS_NUM_THREADS": n,
        "MKL_NUM_THREADS": n,
        "VECLIB_MAXIMUM_THREADS": n,
    }


def run_one(path: Path, keep: bool = False, threads: int | None = None) -> tuple[str, str, float]:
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
            timeout = max(DEFAULT_TIMEOUT, getattr(gen, "TIMEOUT", 0))
            (work / "data").mkdir()
            gen.make(work / "data")
        env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1", **_thread_env(threads)}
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
    ap.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=1,
        help="examples run at the same time (default 1); each gets an equal share of the CPUs",
    )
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

    paths = _select([] if args.all else args.examples)
    jobs = max(1, min(args.jobs, len(paths)))
    if jobs > 1:
        # Start the slowest examples first so they do not finish last on their own.
        paths.sort(key=lambda p: SLOW_FIRST.index(_number(p)) if _number(p) in SLOW_FIRST else 99)
    threads = max(1, (os.cpu_count() or 1) // jobs) if jobs > 1 else None

    def report(path: Path, result: tuple[str, str, float]) -> bool:
        status, detail, secs = result
        print(
            f"{status:4s} {path.name:46s} {secs:6.1f} s"
            + (f"  {detail}" if status == "SKIP" else "")
        )
        if status == "FAIL":
            print("\n".join("      " + line for line in detail.splitlines()))
        sys.stdout.flush()
        return status == "FAIL"

    start = time.time()
    failed = 0
    if jobs == 1:
        for path in paths:
            failed += report(path, run_one(path, keep=args.keep))
    else:
        # Each example runs in its own worker process (generators write images with ANTs,
        # which is safest kept to one thread of work per process). Results print as they
        # finish.
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(run_one, p, args.keep, threads): p for p in paths}
            for fut in as_completed(futures):
                failed += report(futures[fut], fut.result())
        print(
            f"{len(paths)} examples, {failed} failed, {time.time() - start:.0f} s with {jobs} jobs"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
