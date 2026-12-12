"""Synthetic inputs for example 21 (RETROICOR): BOLD series plus PPG and bellows traces."""

from __future__ import annotations

import numpy as np

from .common import SHAPE, ellipsoid, rng, write_nifti

TR_S = 2.0
N_VOLS = 60
PHYSIO_SR = 400.0


def make(data_dir) -> None:
    r = rng(21)
    duration = N_VOLS * TR_S
    n_samples = int(duration * PHYSIO_SR)
    t = np.arange(n_samples) / PHYSIO_SR

    # Heartbeat: ~65 bpm with a slow variation of the RR interval
    rr = 0.92 + 0.06 * r.standard_normal(int(duration / 0.8) + 10)
    beats = np.cumsum(rr)
    beats = beats[beats < duration]
    ppg = np.zeros(n_samples)
    for b in beats:  # one narrow pulse per beat
        ppg += np.exp(-0.5 * ((t - b) / 0.06) ** 2)
    ppg = 1000.0 * ppg + 20.0 * r.standard_normal(n_samples)
    np.savetxt(data_dir / "sub01_cardiac_ppg.txt", ppg, fmt="%.3f")

    # Breathing: ~0.25 Hz, slowly varying depth
    phase_r = 2 * np.pi * 0.25 * t + 0.3 * np.sin(2 * np.pi * 0.02 * t)
    resp = (1.0 + 0.2 * np.sin(2 * np.pi * 0.01 * t)) * np.sin(phase_r) + 0.02 * r.standard_normal(n_samples)
    np.savetxt(data_dir / "sub01_respiratory.txt", resp, fmt="%.4f")

    # BOLD: baseline + phase-locked cardiac and respiratory modulation + noise
    t_vol = np.arange(N_VOLS) * TR_S
    k = np.searchsorted(beats, t_vol) - 1
    k = np.clip(k, 0, len(beats) - 2)
    phi_c = 2 * np.pi * (t_vol - beats[k]) / (beats[k + 1] - beats[k])
    phi_r = np.interp(t_vol, t, phase_r)
    brain = ellipsoid(SHAPE, (0.85, 0.85, 0.85))
    gain = 1.0 + 0.5 * r.random(SHAPE)  # voxelwise sensitivity to physiology
    physio = 8.0 * np.cos(phi_c) + 5.0 * np.sin(2 * phi_c) + 10.0 * np.sin(phi_r) + 4.0 * np.cos(2 * phi_r)
    bold = 1000.0 + gain[..., None] * physio + 4.0 * r.standard_normal(SHAPE + (N_VOLS,))
    write_nifti(data_dir, "sub01_bold.nii.gz", bold * brain[..., None], spacing=(3.0, 3.0, 3.0))
