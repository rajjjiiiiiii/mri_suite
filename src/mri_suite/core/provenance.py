"""
Provenance records for mri_suite outputs.

Every map the suite writes should be traceable back to the exact code,
inputs and settings that produced it.  :func:`build_provenance` collects that
information into a JSON-serialisable dict, which :func:`mri_suite.core.io.save_nifti`
stores in the map's JSON sidecar under the ``"Provenance"`` key.

Example sidecar fragment::

    "Provenance": {
      "Software": "mri-suite",
      "Version": "2.1.0",
      "GitCommit": "3f2c1e0…",
      "GitDirty": false,
      "Step": "t1_t2_mapping.calculate_t1",
      "Parameters": {"method": "IR", "val_max_ms": 5000},
      "Inputs": [{"Path": "sub-01_IRT1.nii.gz", "SHA256": "…"}],
      "Python": "3.12.8", "Platform": "macOS-15.2-arm64",
      "Dependencies": {"numpy": "2.1.3", "scipy": "1.14.1", …},
      "CommandLine": "mri-suite t1 sub-01_IRT1.nii.gz --method IR",
      "CreatedAt": "2026-12-04T15:02:11+00:00"
    }
"""

from __future__ import annotations

import functools
import hashlib
import json
import platform
import sys
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from mri_suite._version import __version__, get_git_commit, is_dirty

SOFTWARE_NAME = "mri-suite"
CODE_URL = None  # set to the repository URL once the project is hosted

# Runtime libraries whose versions can change numerical results.
_TRACKED_DEPENDENCIES = (
    "numpy",
    "scipy",
    "antspyx",
    "nibabel",
    "pydicom",
    "lmfit",
    "pandas",
)

# Files larger than this are hashed lazily only if explicitly requested.
_HASH_CHUNK = 1 << 20


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file, streamed in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_HASH_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


@functools.lru_cache(maxsize=8)
def dependency_versions(names: Iterable[str] = _TRACKED_DEPENDENCIES) -> dict[str, str]:
    """Installed versions of the given distributions (missing ones are skipped)."""
    out: dict[str, str] = {}
    for name in names:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            continue
    return out


def _json_safe(value: Any) -> Any:
    """Convert numpy scalars/arrays, Paths, sets etc. into JSON-friendly values."""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        np = None  # type: ignore[assignment]

    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if np is not None:
        if isinstance(value, np.ndarray):
            # Large arrays (images) are not parameters: record only their shape.
            if value.size > 64:
                return {"ndarray": {"shape": list(value.shape), "dtype": str(value.dtype)}}
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def describe_input(path: str | Path, *, hash_inputs: bool = True) -> dict[str, Any]:
    """Provenance entry for one input file."""
    p = Path(path)
    entry: dict[str, Any] = {"Path": str(p)}
    if p.is_file():
        entry["SizeBytes"] = p.stat().st_size
        if hash_inputs:
            entry["SHA256"] = sha256_file(p)
    else:
        entry["Missing"] = True
    return entry


def build_provenance(
    *,
    step: str | None = None,
    inputs: Iterable[str | Path] | None = None,
    parameters: Mapping[str, Any] | None = None,
    hash_inputs: bool = True,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build a provenance record for an output.

    Parameters
    ----------
    step
        Processing step that produced the output, e.g. ``"dwi_mapping.calculate_dti"``.
    inputs
        Input file paths.  Each is recorded with its size and (by default) SHA-256.
    parameters
        Settings used for the step.  Converted to JSON-safe values; arrays with
        more than 64 elements are recorded by shape only.
    hash_inputs
        Hash input files.  Turn off for very large inputs when speed matters.
    extra
        Any additional keys to record.
    """
    record: dict[str, Any] = {
        "Software": SOFTWARE_NAME,
        "Version": __version__,
        "GitCommit": get_git_commit(),
        "GitDirty": is_dirty(),
    }
    if CODE_URL:
        record["CodeURL"] = CODE_URL
    if step:
        record["Step"] = step
    if parameters:
        record["Parameters"] = _json_safe(parameters)
    if inputs:
        record["Inputs"] = [describe_input(p, hash_inputs=hash_inputs) for p in inputs]
    record.update(
        {
            "Python": platform.python_version(),
            "Platform": platform.platform(),
            "Dependencies": dict(dependency_versions()),
            "CommandLine": " ".join(sys.argv) if sys.argv and sys.argv[0] else None,
            "CreatedAt": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    )
    if extra:
        record.update(_json_safe(dict(extra)))
    return record


def bids_generated_by(name: str = SOFTWARE_NAME) -> dict[str, Any]:
    """``GeneratedBy`` entry for a BIDS derivatives ``dataset_description.json``."""
    entry: dict[str, Any] = {"Name": name, "Version": __version__}
    commit = get_git_commit()
    if commit:
        entry["Description"] = f"git commit {commit}" + (" (dirty)" if is_dirty() else "")
    if CODE_URL:
        entry["CodeURL"] = CODE_URL
    return entry


def write_provenance_json(path: str | Path, record: Mapping[str, Any]) -> Path:
    """Write a standalone provenance JSON file (e.g. one per pipeline run)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_json_safe(record), indent=2))
    return p
