"""Run a notebook top to bottom and report every cell that fails.

    uv run python notebooks/run_notebook.py                 # the tutorial notebook
    uv run python notebooks/run_notebook.py other.ipynb     # another notebook
    uv run python notebooks/run_notebook.py --save out.ipynb   # keep the executed copy

The notebook is executed in memory in a temporary folder.  The committed file is never
changed and keeps no outputs (``nbstripout`` removes them on commit).  Execution does not
stop at the first error, so one run lists all the cells that need fixing.  The exit code is
1 if any cell failed.  Needs ``nbclient`` and ``ipykernel`` (both in the ``dev`` extra).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "mri_suite_examples.ipynb"


def run(path: Path, save: Path | None = None, timeout: int = 600) -> list[str]:
    """Execute ``path`` and return one message per failing cell (empty when all pass)."""
    nb = nbformat.read(path, as_version=4)
    with tempfile.TemporaryDirectory(prefix="notebook_run_") as work:
        client = NotebookClient(
            nb,
            timeout=timeout,
            kernel_name="python3",
            allow_errors=True,
            resources={"metadata": {"path": work}},
        )
        client.execute()
    if save is not None:
        nbformat.write(nb, save)
    problems = []
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            if out.output_type == "error":
                first = cell.source.strip().splitlines()[0][:70] if cell.source.strip() else ""
                problems.append(f"cell {i}: {out.ename}: {out.evalue[:300]}   [{first}]")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("notebook", nargs="?", type=Path, default=DEFAULT)
    ap.add_argument("--save", type=Path, help="write the executed copy (with outputs) here")
    ap.add_argument("--timeout", type=int, default=600, help="seconds per cell (default 600)")
    args = ap.parse_args()

    start = time.time()
    problems = run(args.notebook, args.save, args.timeout)
    seconds = time.time() - start
    for p in problems:
        print("FAIL", p)
    status = "FAIL" if problems else "PASS"
    print(f"{status} {args.notebook.name}: {len(problems)} failing cell(s), {seconds:.0f} s")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
