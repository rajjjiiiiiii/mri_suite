"""Shared helpers: image loading and saving, and the FSL and MRtrix availability checks."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from mri_suite.core.io import load_ants, save_nifti


def _load(path: str) -> tuple[np.ndarray, tuple, tuple, dict]:
    _, arr, sp, or_ = load_ants(path)
    jp  = Path(path).parent / (Path(path).name.split(".")[0] + ".json")
    meta = json.loads(jp.read_text()) if jp.exists() else {}
    return arr, sp, or_, meta

def _save(arr: np.ndarray, sp: tuple, or_: tuple, path: str,
          meta: dict | None = None) -> None:
    save_nifti(arr, path, spacing=sp, origin=or_, sidecar=meta or {})

def _out(outdir: str, src: str, tag: str) -> str:
    p    = Path(src)
    stem = p.name.split(".")[0]
    ext  = "." + ".".join(p.name.split(".")[1:])
    return str(Path(outdir) / f"{stem}_{tag}{ext}")

def _require_fsl(tool: str) -> str:
    """Return the full path to an FSL tool, or raise if not found."""
    exe = shutil.which(tool)
    if exe is None:
        raise RuntimeError(
            f"FSL tool '{tool}' not found in PATH.  "
            "Install FSL (https://fsl.fmrib.ox.ac.uk) and add it to PATH, "
            "or use the pure-Python fallback where available."
        )
    return exe

def _require_mrtrix(tool: str) -> str:
    exe = shutil.which(tool)
    if exe is None:
        raise RuntimeError(
            f"MRtrix3 tool '{tool}' not found in PATH.  "
            "Install MRtrix3 (https://www.mrtrix.org) and add it to PATH."
        )
    return exe
