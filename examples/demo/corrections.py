"""Synthetic inputs for example 10 (the MRI corrections).

One toy head with a smooth receive-bias field on the T1w, Rician noise (also in the background,
which the "auto" noise estimate needs), a DWI/DTI series with bval/bvec, an fMRI series with
cardiac and respiratory modulation plus their traces, four phase-cycled bSSFP volumes with
banding, blip-up/blip-down b0 pair, three Dixon echoes and a small gradient-warp displacement
field.
"""

from __future__ import annotations

import numpy as np

from .common import SHAPE, add_noise, rng, tissue_maps, write_nifti

TIMEOUT = 300

TR_FMRI = 2.0
N_FMRI = 80
FAT_HZ = 3.5e-6 * 3.0 * 42.577e6  # the chemical shift the library assumes at 3 T


def _gradient_dirs(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


def _rician(signal, sigma, seed):
    return add_noise(signal, sigma, seed=seed, rician=True)


def _write_traces(data_dir, seed):
    """Cardiac (~1.1 Hz) and respiratory (~0.25 Hz) traces, two columns: time (s), value."""
    r = rng(seed)
    t = np.arange(0, TR_FMRI * N_FMRI, 0.02)
    card = np.sin(2 * np.pi * 1.1 * t + 0.2 * np.cumsum(r.standard_normal(t.size)) * 0.02)
    resp = np.sin(2 * np.pi * 0.25 * t)
    np.savetxt(f"{data_dir}/sub01_cardiac.txt", np.column_stack([t, card]), fmt="%.5f")
    np.savetxt(f"{data_dir}/sub01_resp.txt", np.column_stack([t, resp]), fmt="%.5f")
    tr_times = np.arange(N_FMRI) * TR_FMRI
    return np.interp(tr_times, t, card), np.interp(tr_times, t, resp)


def make(data_dir) -> None:
    m = tissue_maps(SHAPE)
    brain, wm, csf, m0 = m["brain"], m["wm"], m["csf"], m["m0"]
    nx, ny, nz = SHAPE
    x = np.linspace(-1, 1, nx)[:, None, None]

    # T1w with a smooth multiplicative receive bias
    bias = 1.0 + 0.3 * x + 0.1 * np.linspace(-1, 1, ny)[None, :, None]
    t1w = np.where(wm, 800.0, np.where(csf, 150.0, 550.0)) * brain
    write_nifti(data_dir, "sub01_T1w.nii.gz", _rician(t1w * bias, 12.0, 1))
    write_nifti(data_dir, "sub01_brain_mask.nii.gz", brain)

    # Diffusion: DWI (b = 0, 800 x 5 directions), DTI (2 b=0 + 15 directions at b = 1000)
    adc = np.where(wm, 0.7e-3, np.where(csf, 3.0e-3, 0.85e-3))
    dirs = _gradient_dirs(5)
    b = np.r_[0.0, np.full(5, 800.0)]
    sig = m0[..., None] * np.exp(-b * adc[..., None]) * brain[..., None]
    write_nifti(data_dir, "sub01_DWI.nii.gz", _rician(sig, 6.0, 2))

    dirs = _gradient_dirs(15)
    bvals = np.r_[0.0, 0.0, np.full(15, 1000.0)]
    bvecs = np.vstack([np.zeros((2, 3)), dirs])
    par = np.where(wm, 1.5e-3, adc)
    perp = np.where(wm, 0.3e-3, adc)
    d_g = perp[..., None] + (par - perp)[..., None] * bvecs[:, 0] ** 2
    sig = m0[..., None] * np.exp(-bvals * d_g) * brain[..., None]
    write_nifti(data_dir, "sub01_DTI.nii.gz", _rician(sig, 6.0, 3))
    np.savetxt(f"{data_dir}/sub01_DTI.bval", bvals[None, :], fmt="%g")
    np.savetxt(f"{data_dir}/sub01_DTI.bvec", bvecs.T, fmt="%.6f")  # FSL layout (3, N)

    # Blip-up / blip-down b0 pair: the same b0 shifted by +/- 1 voxel along y
    b0 = m0 * brain
    for name, shift in (("blipup", 1), ("blipdown", -1)):
        write_nifti(
            data_dir, f"sub01_{name}_b0.nii.gz", _rician(np.roll(b0, shift, axis=1), 6.0, 4 + shift)
        )

    # fMRI: 3 % BOLD-like baseline plus cardiac and respiratory modulation
    card, resp = _write_traces(data_dir, 5)
    mod = 1.0 + 0.02 * card + 0.02 * resp
    bold = 1.0 + 0.01 * rng(6).standard_normal(N_FMRI)
    fmri = 1000.0 * brain[..., None] * (mod * bold)
    write_nifti(
        data_dir,
        "sub01_fMRI.nii.gz",
        add_noise(fmri, 5.0, seed=7) * brain[..., None],
        sidecar={"RepetitionTime": TR_FMRI},
    )

    # bSSFP: |(1 - a) / (1 - a exp(i (phi + theta)))| with a smooth off-resonance phi
    phi = 4 * np.pi * (x + 0.3 * np.linspace(-1, 1, ny)[None, :, None]) * np.ones(SHAPE)
    a = 0.85
    for deg in (0, 90, 180, 270):
        s = m0 * np.abs((1 - a) / (1 - a * np.exp(1j * (phi + np.deg2rad(deg))))) * brain
        write_nifti(data_dir, f"sub01_bSSFP_phase{deg}.nii.gz", _rician(s, 3.0, 10 + deg))

    # Dixon: water 70 %, fat 30 % in the brain mask region, 1.5 T-style echoes used by the example
    water = 0.7 * m0 * brain
    fat = 0.3 * m0 * brain
    for k, te_ms in enumerate((2.46, 1.23, 3.69), start=1):
        s = np.abs(water + fat * np.exp(2j * np.pi * FAT_HZ * te_ms * 1e-3))
        write_nifti(data_dir, f"sub01_Dixon_TE{k}.nii.gz", _rician(s, 3.0, 20 + k))

    # Gradient-warp displacement field (mm): grows towards the edges, up to 0.6 voxel
    import ants

    grids = np.meshgrid(*[np.linspace(-1, 1, n) for n in SHAPE], indexing="ij")
    field = np.stack([0.6 * g**3 for g in grids], axis=-1).astype(np.float32)
    ants.from_numpy(field, has_components=True).to_file(str(data_dir) + "/scanner_gradwarp.nii.gz")
