"""Synthetic inputs for example 05 (ASL perfusion, magnetisation transfer, MR spectroscopy)."""

from __future__ import annotations

import numpy as np

from .common import SHAPE, add_noise, tissue_maps, write_nifti

TIMEOUT = 300

T1B_S, LAMBDA = 1.65, 0.9  # blood T1 at 3 T (s), blood-brain partition coefficient
B0_HZ = 3.0 * 42.577e6  # 3 T Larmor frequency (Hz)


def _dm_single(cbf, m0, pld_s, tau_s, alpha):
    """Label-control difference for a single-PLD acquisition (inverse of the standard CBF formula)."""
    return cbf * 2 * alpha * T1B_S * m0 * (1 - np.exp(-tau_s / T1B_S)) * np.exp(-pld_s / T1B_S) / (6000 * LAMBDA)


def _dm_multi_ti(ti_s, cbf, att_s, tau_s, m0, alpha):
    """pCASL difference signal at inflow time ``ti_s`` (label arrives at ``att_s``)."""
    f = cbf / 6000.0
    t_in = np.where(ti_s > att_s, np.minimum(ti_s - att_s, tau_s), 0.0)
    dm = (
        2 * m0 * alpha * f * T1B_S / LAMBDA
        * np.exp(-att_s / T1B_S)
        * np.exp(-(ti_s - att_s - t_in) / T1B_S)
        * (1 - np.exp(-t_in / T1B_S))
    )
    return np.where(ti_s > att_s, dm, 0.0)


def _write_asl_mt(data_dir) -> None:
    m = tissue_maps(SHAPE)
    brain, wm, gm, m0 = m["brain"], m["wm"], m["gm"], m["m0"]
    tissue = (wm | gm)[..., None]

    def noisy(a, sigma, seed):
        return add_noise(a, sigma, seed=seed) * brain[..., None] if a.ndim == 4 else add_noise(a, sigma, seed=seed) * brain

    # --- ASL ---
    cbf = np.where(gm, 65.0, np.where(wm, 28.0, 0.0))
    att = np.where(gm, 0.9, 1.3)
    write_nifti(data_dir, "sub01_M0.nii.gz", m0)
    write_nifti(data_dir, "sub01_pCASL_deltaM.nii.gz", noisy(_dm_single(cbf, m0, 1.8, 1.8, 0.85), 0.3, 1))
    write_nifti(data_dir, "sub01_PASL_deltaM.nii.gz", noisy(_dm_single(cbf, m0, 0.7, 0.8, 0.98), 0.3, 2))
    ti = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    multi = np.stack([_dm_multi_ti(t, cbf, att, 1.8, m0, 0.85) for t in ti], axis=-1) * tissue
    write_nifti(data_dir, "sub01_ASL_multiTI.nii.gz", noisy(multi, 0.15, 3))

    # --- MT: MTR of 45 % in WM, 35 % in GM, 2 % in CSF ---
    mtr = np.where(wm, 0.45, np.where(gm, 0.35, 0.02))
    write_nifti(data_dir, "sub01_MT_off.nii.gz", noisy(m0, 3.0, 4))
    write_nifti(data_dir, "sub01_MT_on.nii.gz", noisy(m0 * (1 - mtr), 3.0, 5))
    # ihMT: single-frequency images S+ = S-, the dual-frequency image is lower by ihMTR / 2
    ih = np.where(wm, 0.05, np.where(gm, 0.02, 0.0))
    s1 = m0 * (1 - 0.7 * mtr)
    write_nifti(data_dir, "sub01_MT_pos.nii.gz", noisy(s1, 3.0, 6))
    write_nifti(data_dir, "sub01_MT_neg.nii.gz", noisy(s1, 3.0, 7))
    write_nifti(data_dir, "sub01_MT_dual.nii.gz", noisy(s1 - m0 * ih / 2, 3.0, 8))

    # qMT Z-spectrum from the library's own two-pool steady-state model (importing a private helper
    # keeps the synthetic data consistent with the fit; the offsets repeat example 05 section B3).
    from mri_suite.mapping.exchange.mt_mapping import _qmt_model

    offsets_hz = np.array([1, 2, 5, 10, 20, 50, 1000.0]) * B0_HZ / 1e6
    z = np.zeros(SHAPE + (len(offsets_hz),))
    for mask, f, kf, t2f in ((wm, 0.13, 25.0, 12e-6), (gm, 0.07, 18.0, 12e-6), (m["csf"], 0.02, 10.0, 12e-6)):
        spec = _qmt_model(offsets_hz, f, kf, t2f, 1.0, 0.03, 500.0)
        z[mask] = spec / _qmt_model(np.array([offsets_hz[-1]]), f, kf, t2f, 1.0, 0.03, 500.0)[0]
    write_nifti(data_dir, "sub01_Zspec.nii.gz", noisy(z * m0[..., None], 2.0, 9))


def _write_mrs(data_dir, n: int = 1024, sw_hz: float = 2000.0) -> None:
    """A Siemens-style .rda: ASCII header, end marker, float64 real block then imaginary block."""
    t = np.arange(n) / sw_hz
    sf = 3.0 * 42.577e6
    peaks = {  # ppm: amplitude  (NAA, Cr, Cho, mI)
        2.01: 1.0, 3.03: 0.6, 3.20: 0.25, 3.56: 0.3,
    }
    fid = np.zeros(n, dtype=complex)
    for ppm, amp in peaks.items():
        fid += amp * np.exp(2j * np.pi * (ppm - 4.7) * sf * 1e-6 * t) * np.exp(-np.pi * 6.0 * t)
    fid += 0.01 * (np.random.default_rng(11).standard_normal(n) + 1j * np.random.default_rng(12).standard_normal(n))
    header = f"VectorSize: {n}\nSweepWidth: {sw_hz}\nTE: 30\nTR: 2000\n>>> End of header <<<"
    with open(f"{data_dir}/sub01_voxel.rda", "wb") as fh:
        fh.write(header.encode("latin-1") + b"\r\n\r\n\r\n"[:4])
        fh.write(np.concatenate([fid.real, fid.imag]).astype(np.float64).tobytes())


def make(data_dir) -> None:
    _write_asl_mt(data_dir)
    _write_mrs(data_dir)
