"""Shared helpers: image loading and saving, and the antspynet import check."""

from __future__ import annotations

from pathlib import Path

import ants
import numpy as np

from mri_suite.core.io import load_ants, save_nifti


def _load(path: str) -> tuple[ants.ANTsImage, np.ndarray, tuple, tuple]:
    return load_ants(path)

def _save(arr: np.ndarray, sp: tuple, or_: tuple, path: str,
          meta: dict | None = None) -> str:
    save_nifti(arr, path, spacing=sp, origin=or_, sidecar=meta or {})
    return path

def _out(outdir: str, src: str, tag: str) -> str:
    p    = Path(src)
    stem = p.name.split(".")[0]
    ext  = "." + ".".join(p.name.split(".")[1:])
    return str(Path(outdir) / f"{stem}_{tag}{ext}")

def _require_antspynet():
    """Import antspynet and raise a clear error if not installed."""
    try:
        import antspynet
        return antspynet
    except ImportError:
        raise ImportError(
            "antspynet is not installed.  Install it with:\n"
            "    pip install antspynet\n"
            "Note: antspynet requires TensorFlow.  For GPU support:\n"
            "    pip install tensorflow[and-cuda]"
        )
