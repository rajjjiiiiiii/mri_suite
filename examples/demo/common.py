"""Helpers for the example data generators.  Keep this module small and dependency-light."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mri_suite.core.io import save_nifti

#: Default volume: small enough that every fit finishes in seconds.
SHAPE = (24, 24, 8)

#: Nominal tissue values at 3 T (ms), used by the generators.
T1_MS = {"wm": 800.0, "gm": 1300.0, "csf": 4000.0}
T2_MS = {"wm": 70.0, "gm": 90.0, "csf": 1500.0}


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def write_nifti(
    data_dir: str | Path,
    name: str,
    array: np.ndarray,
    *,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    sidecar: dict | None = None,
) -> Path:
    """Write ``array`` as ``data_dir/name`` (a ``.nii`` or ``.nii.gz``) plus its JSON sidecar.

    The sidecar carries the acquisition parameters (TI, TE, flip angles, ...) the
    mapping functions read when the example does not pass them explicitly.
    """
    return save_nifti(
        np.asarray(array, dtype=np.float32),
        Path(data_dir) / name,
        spacing=spacing,
        origin=(0.0, 0.0, 0.0),
        sidecar=sidecar or {},
        provenance=False,
    )


def ellipsoid(shape=SHAPE, radii=(0.42, 0.42, 0.42)) -> np.ndarray:
    """Boolean ellipsoid centred in the volume; ``radii`` are fractions of the half-extent."""
    grids = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    return sum((g / r) ** 2 for g, r in zip(grids, radii)) <= 1.0


def tissue_maps(shape=SHAPE, seed: int = 0) -> dict[str, np.ndarray]:
    """A toy head: ``brain`` mask, ``wm``, ``gm``, ``csf`` masks and T1/T2/M0 maps (ms).

    White matter fills a core ellipsoid, grey matter a shell around it and CSF the rest of
    the brain mask, with a little smooth variation so fits are not degenerate.
    """
    r = rng(seed)
    brain = ellipsoid(shape, (0.85, 0.85, 0.85))
    wm = ellipsoid(shape, (0.5, 0.5, 0.5))
    gm = brain & ~wm & ellipsoid(shape, (0.75, 0.75, 0.75))
    csf = brain & ~wm & ~gm
    wiggle = 1.0 + 0.04 * r.standard_normal(shape)
    t1 = np.zeros(shape)
    t2 = np.zeros(shape)
    for name, mask in (("wm", wm), ("gm", gm), ("csf", csf)):
        t1[mask] = T1_MS[name]
        t2[mask] = T2_MS[name]
    return {
        "brain": brain,
        "wm": wm,
        "gm": gm,
        "csf": csf,
        "t1": t1 * wiggle,
        "t2": t2 * wiggle,
        "m0": np.where(brain, 1000.0, 0.0) * (1.0 + 0.02 * r.standard_normal(shape)),
    }


def add_noise(signal: np.ndarray, sigma: float, seed: int = 1, rician: bool = False) -> np.ndarray:
    """Gaussian noise, or Rician (magnitude of complex noise) when ``rician`` is true."""
    r = rng(seed)
    if rician:
        return np.hypot(
            signal + sigma * r.standard_normal(signal.shape), sigma * r.standard_normal(signal.shape)
        )
    return signal + sigma * r.standard_normal(signal.shape)
