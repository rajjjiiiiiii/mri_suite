"""Synthetic inputs for example 15 (resting-state and task fMRI).

Resting state: a slow (0.01-0.1 Hz) network signal shared by the grey-matter voxels, so the
PCC seed correlates with the rest of grey matter, on top of white noise and a little drift.
Task: right-hand and left-hand responses in two motor blobs, built by convolving the same
event list the example creates (``default_rng(42)``) with a double-gamma HRF.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.stats import gamma

from .common import SHAPE, ellipsoid, rng, tissue_maps, write_nifti

TIMEOUT = 300

TR_S = 2.0
N_REST = 80
N_TASK = 180
BASE = 1000.0


def _events() -> list[tuple[float, float, str]]:
    """Same event list as the example (seed 42, 60 trials, 4-8 s jitter)."""
    r = np.random.default_rng(42)
    out, t = [], 6.0
    for trial in range(60):
        if t + 2.0 > N_TASK * TR_S:
            break
        out.append((t, 2.0, "right_hand" if trial % 2 == 0 else "left_hand"))
        t += 2.0 + r.uniform(4.0, 8.0)
    return out


def _hrf(dt: float) -> np.ndarray:
    t = np.arange(0, 32, dt)
    h = gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6.0
    return h / h.max()


def _regressor(cond: str, n: int) -> np.ndarray:
    dt = 0.5
    grid = np.zeros(int(n * TR_S / dt))
    for onset, dur, c in _events():
        if c == cond:
            grid[int(onset / dt) : int((onset + dur) / dt)] = 1.0
    conv = np.convolve(grid, _hrf(dt))[: grid.size]
    return conv[:: int(TR_S / dt)][:n]


def _blob(centre, radius=0.28) -> np.ndarray:
    grids = np.meshgrid(*[np.linspace(-1, 1, n) for n in SHAPE], indexing="ij")
    return sum(((g - c) / radius) ** 2 for g, c in zip(grids, centre)) <= 1.0


def _bold(base, signal, noise_sd, seed):
    r = rng(seed)
    return base[..., None] * (1.0 + signal) + noise_sd * r.standard_normal(base.shape + (signal.shape[-1],))


def make(data_dir) -> None:
    m = tissue_maps(SHAPE, seed=2)
    brain, wm, gm, csf = m["brain"], m["wm"], m["gm"], m["csf"]
    pcc = _blob((0.0, -0.45, 0.2), 0.25) & gm
    if pcc.sum() < 3:  # make sure the seed is never empty on a tiny grid
        pcc = _blob((0.0, -0.45, 0.2), 0.4) & brain
    write_nifti(data_dir, "sub01_ses-BL_brain_mask.nii.gz", brain.astype(np.float32))
    write_nifti(data_dir, "sub01_ses-BL_WM_mask.nii.gz", wm.astype(np.float32))
    write_nifti(data_dir, "sub01_ses-BL_CSF_mask.nii.gz", csf.astype(np.float32))
    write_nifti(data_dir, "sub01_ses-BL_GM_mask.nii.gz", gm.astype(np.float32))
    write_nifti(data_dir, "sub01_ses-BL_PCC_seed.nii.gz", pcc.astype(np.float32))

    base = BASE * (0.7 * wm + 1.0 * gm + 1.3 * csf) * 1.0
    # --- resting state: band-limited network signal in grey matter, drift everywhere
    r = rng(11)
    freqs = np.fft.rfftfreq(N_REST, TR_S)
    spec = r.standard_normal(freqs.size) + 1j * r.standard_normal(freqs.size)
    spec[(freqs < 0.01) | (freqs > 0.10)] = 0
    network = np.fft.irfft(spec, N_REST)
    network /= network.std()
    drift = np.linspace(-1, 1, N_REST)
    sig = (0.012 * network[None, None, None, :] * gm[..., None]
           + 0.004 * drift[None, None, None, :] * brain[..., None])
    rest = _bold(base, sig, 6.0, 12) * brain[..., None]
    write_nifti(data_dir, "sub01_ses-BL_task-rest_bold.nii.gz", rest, sidecar={"RepetitionTime": TR_S})

    # --- task: two motor blobs, one per hand
    right = _blob((-0.45, 0.0, 0.2)) & gm
    left = _blob((0.45, 0.0, 0.2)) & gm
    sig = np.zeros(SHAPE + (N_TASK,))
    sig += 0.03 * right[..., None] * _regressor("right_hand", N_TASK)
    sig += 0.03 * left[..., None] * _regressor("left_hand", N_TASK)
    task = _bold(base, sig, 6.0, 13) * brain[..., None]
    write_nifti(data_dir, "sub01_ses-BL_task-motor_bold.nii.gz", task, sidecar={"RepetitionTime": TR_S})
