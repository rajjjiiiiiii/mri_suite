"""Shared helpers: image loading and saving, and voxel volume."""

from __future__ import annotations

import ants
import numpy as np

from mri_suite.core.io import load_ants, save_nifti

# ============================================================================
# I/O helpers (private)
# ============================================================================

def _load(path: str) -> tuple[ants.ANTsImage, np.ndarray, tuple, tuple]:
    return load_ants(path, dtype=None)

def _save(arr: np.ndarray, sp: tuple, or_: tuple, path: str,
          meta: dict | None = None) -> None:
    save_nifti(arr, path, spacing=sp, origin=or_, sidecar=meta or {})

def _voxel_volume_mm3(spacing: tuple) -> float:
    """Voxel volume in mm³ from a 3-element spacing tuple."""
    return float(spacing[0]) * float(spacing[1]) * float(spacing[2])
