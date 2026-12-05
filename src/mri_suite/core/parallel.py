"""
Run an independent per-voxel fit over many voxels, in parallel.

Voxel-wise model fits (``curve_fit`` and friends) are independent, so they can
run on all CPU cores without changing any result: each voxel is fitted by the
same function with the same inputs, only in a different process.

Number of worker processes
--------------------------
``n_jobs`` argument  >  ``MRI_SUITE_N_JOBS`` environment variable  >  all cores.
``1`` runs serially in this process (no workers).  Small jobs (fewer than
``min_parallel`` voxels) always run serially: starting workers costs more than
it saves.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

ENV_VAR = "MRI_SUITE_N_JOBS"
DEFAULT_MIN_PARALLEL = 2_000


def resolve_n_jobs(n_jobs: int | None = None) -> int:
    """Number of worker processes to use (always >= 1)."""
    if n_jobs is None:
        env = os.environ.get(ENV_VAR, "").strip()
        n_jobs = int(env) if env else -1
    cpus = os.cpu_count() or 1
    if n_jobs < 0:  # joblib convention: -1 = all cores, -2 = all but one, ...
        n_jobs = max(1, cpus + 1 + n_jobs)
    return max(1, min(int(n_jobs), cpus))


def _apply_chunk(fn: Callable, signals: np.ndarray, before: tuple, after: tuple) -> list:
    return [fn(*before, s, *after) for s in signals]


def map_voxels(
    fn: Callable[..., Any],
    signals: np.ndarray,
    *,
    before: Sequence[Any] = (),
    after: Sequence[Any] = (),
    n_jobs: int | None = None,
    min_parallel: int | None = None,
    label: str = "fit",
) -> list:
    """
    Return ``[fn(*before, signals[i], *after) for i in range(len(signals))]``.

    Parameters
    ----------
    fn
        Per-voxel function.  Must be picklable for parallel runs (module-level
        functions are; closures and lambdas also work via joblib's cloudpickle).
    signals
        Array of shape ``(n_voxels, n_samples)``: one row per voxel.
    before, after
        Extra positional arguments placed before / after the signal.
    n_jobs
        Worker processes (see module docstring).
    min_parallel
        Below this many voxels, run serially (default ``DEFAULT_MIN_PARALLEL``).
    label
        Name used in log messages.

    Returns
    -------
    list
        One result per voxel, in voxel order, identical to a serial run.
    """
    signals = np.asarray(signals)
    n = len(signals)
    before, after = tuple(before), tuple(after)
    if min_parallel is None:
        min_parallel = DEFAULT_MIN_PARALLEL
    workers = resolve_n_jobs(n_jobs) if n >= min_parallel else 1
    t0 = time.perf_counter()

    if workers == 1:
        out = _apply_chunk(fn, signals, before, after)
    else:
        from joblib import Parallel, delayed

        # ~4 chunks per worker balances load without much scheduling overhead
        n_chunks = min(n, workers * 4)
        bounds = np.linspace(0, n, n_chunks + 1, dtype=int)
        chunks = [signals[a:b] for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
        parts = Parallel(n_jobs=workers, backend="loky")(
            delayed(_apply_chunk)(fn, c, before, after) for c in chunks
        )
        out = [r for part in parts for r in part]

    logger.info(
        "[%s] %d voxels in %.1f s (%d worker%s)",
        label,
        n,
        time.perf_counter() - t0,
        workers,
        "" if workers == 1 else "s",
    )
    return out
