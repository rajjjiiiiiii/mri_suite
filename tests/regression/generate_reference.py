"""
Regenerate the stored reference outputs in ``tests/regression/reference/``.

    uv run python tests/regression/generate_reference.py            # all cases
    uv run python tests/regression/generate_reference.py adc ivim   # some cases

Only do this on purpose: when a change is *meant* to alter numerical results.
Record the change under "Changed" or "Fixed" in CHANGELOG.md (say which maps
change and by how much), and commit the new reference files with it.  The
manifest records the suite version, git commit and library versions that
produced each file, plus its SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference"
MANIFEST = REFERENCE / "manifest.json"
SCHEMA_VERSION = 1

sys.path.insert(0, str(HERE))
import phantoms  # noqa: E402

# Inputs echoed back by some functions: not results, not stored.
NOT_RESULTS = {"im"}


def stored_outputs(outputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: v for k, v in sorted(outputs.items()) if k not in NOT_RESULTS}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    import logging
    import platform

    from mri_suite._version import __version__, get_git_commit, is_dirty
    from mri_suite.core.provenance import dependency_versions

    logging.disable(logging.WARNING)
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("cases", nargs="*", help="case names (default: all)")
    args = ap.parse_args(argv)
    names = args.cases or list(phantoms.CASES)
    unknown = set(names) - set(phantoms.CASES)
    if unknown:
        ap.error(f"unknown cases: {sorted(unknown)}")

    REFERENCE.mkdir(exist_ok=True)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"Cases": {}}
    generated_with = {
        "Version": __version__,
        "GitCommit": get_git_commit(),
        "GitDirty": is_dirty(),
        "Python": platform.python_version(),
        "Platform": platform.platform(),
        "Dependencies": dict(dependency_versions()),
        "CreatedAt": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    with tempfile.TemporaryDirectory() as tmp:
        for name in names:
            case = phantoms.CASES[name]
            outputs = stored_outputs(phantoms.run_case(case, Path(tmp) / name))
            path = REFERENCE / f"{name}.npz"
            np.savez_compressed(path, **outputs)
            manifest["Cases"][name] = {
                "File": path.name,
                "SHA256": sha256(path),
                "Function": case.function,
                "Outputs": list(outputs),
                "GeneratedWith": generated_with,
            }
            print(f"{name:16s} {len(outputs)} outputs -> {path.relative_to(HERE)}")

    manifest = {
        "SchemaVersion": SCHEMA_VERSION,
        "Seed": phantoms.SEED,
        "Shape": list(phantoms.SHAPE),
        "Cases": dict(sorted(manifest["Cases"].items())),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"manifest: {MANIFEST.relative_to(HERE)}")


if __name__ == "__main__":
    main()
