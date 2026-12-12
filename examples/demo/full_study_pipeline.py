"""Synthetic inputs for example 08 (full multi-modal study pipeline).

Five subjects x two sessions (BL, W4).  Each session gets T1w, IR, T2-SE, DCE + VFA + B1 map,
DWI, DTI, NODDI and pCASL + M0, all from simple forward models on a toy head with a small
tumour whose Ktrans drops a little between sessions.  Layout: ``data/<sub>/<ses>/<sub>_<ses>_X``.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from mri_suite.dce import aif as dce_aif
from mri_suite.dce.models import tofts
from mri_suite.mapping.diffusion.noddi_mapping import NODDIModel

from .common import add_noise, tissue_maps, write_nifti
from .registration_bids import _atlas, _head, _subject

TIMEOUT = 600
SHAPE = (32, 32, 16)  # SyN needs a few more slices than the default volume

# Acquisition parameters; the example uses the same values.
TI_IR = [100, 300, 600, 1000, 2000, 3000]
TE_T2 = [10, 30, 60, 90, 120]
FA_VFA = [2, 5, 10, 15, 20]
TR_MS = 4.2
DCE_FA = 15.0
N_DCE, DT_S, CONTRAST_TP = 36, 3.0, 4
R1_GD = 4.5  # relaxivity, mM^-1 s^-1 (Gd-DTPA, 3 T)
HCT = 0.45
PLD_S, TAU_S = 1.8, 1.8

SUBJECTS = [f"sub{i:02d}" for i in range(1, 6)]
SESSIONS = ["BL", "W4"]


def _protocol_noddi():
    """3 b0, 15 directions at b=1000 and 30 at b=2000 (FSL layout is written by the caller)."""

    def dirs(n):
        i = np.arange(n) + 0.5
        phi = np.arccos(1 - 2 * i / n)
        theta = np.pi * (1 + 5**0.5) * i
        return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)

    b = np.r_[np.zeros(3), np.full(15, 1000.0), np.full(30, 2000.0)]
    v = np.vstack([np.zeros((3, 3)), dirs(15), dirs(30)])
    return b, v


def _spgr(m0, r1, alpha_deg, tr_ms):
    a = np.deg2rad(alpha_deg)
    e = np.exp(-(tr_ms / 1000.0) * r1)
    return m0 * np.sin(a) * (1 - e) / (1 - np.cos(a) * e)


def _write_bvals(path_stem, b, v):
    np.savetxt(f"{path_stem}.bval", b[None, :], fmt="%g")
    np.savetxt(f"{path_stem}.bvec", v.T, fmt="%.6f")  # FSL layout (3, N)


def make(data_dir) -> None:
    from pathlib import Path

    data_dir = Path(data_dir)
    rs = np.random.default_rng(8)
    base = _head(SHAPE)
    write_nifti(data_dir, "MNI152_T1_1mm.nii.gz", base)
    write_nifti(data_dir, "Hammers_n30_MNI152.nii.gz", _atlas(SHAPE))

    m = tissue_maps(SHAPE)
    brain, wm, csf, m0_tissue = m["brain"], m["wm"], m["csf"], m["m0"]
    mask4 = brain[..., None]

    # Gradient protocol and NODDI atoms (shared by all subjects)
    b_nod, v_nod = _protocol_noddi()
    fibre = np.array([1.0, 0.0, 0.0])
    noddi = NODDIModel()
    noddi_signals = {  # (ficvf, ODI, fiso) per tissue
        "wm": noddi.predict(0.71, 0.23, 0.0, fibre, b_nod, v_nod),
        "gm": noddi.predict(0.43, 0.52, 0.0, fibre, b_nod, v_nod),
        "csf": noddi.predict(0.05, 0.52, 0.9, fibre, b_nod, v_nod),
    }
    b_dti = np.r_[0.0, np.full(15, 1000.0)]
    v_dti = np.vstack([np.zeros((1, 3)), _protocol_noddi()[1][3:18]])

    # Plasma input: same Parker model the example asks for
    t_s = np.arange(N_DCE) * DT_S
    t0 = t_s[CONTRAST_TP]
    cb = dce_aif.population_aif(np.clip(t_s - t0, 0.0, None) / 60.0)
    cp = np.where(t_s > t0, cb, 0.0) / (1 - HCT)

    for s_idx, sub in enumerate(SUBJECTS):
        for w_idx, ses in enumerate(SESSIONS):
            seed = 100 * s_idx + 10 * w_idx
            folder = data_dir / sub / ses
            folder.mkdir(parents=True, exist_ok=True)
            name = f"{sub}_{ses}"

            def out(suffix, arr, **kw):
                write_nifti(folder, f"{name}_{suffix}.nii.gz", arr, **kw)

            # --- anatomy: T1w (shifted head), brain mask ----------------------------------
            shift = tuple(rs.uniform(-1.0, 1.0, 3))
            out("T1w", _subject(base, shift, 1.0, seed))
            out("brain_mask", ndi.shift(brain.astype(float), shift, order=1) > 0.5)

            # --- tumour and per-subject tissue variation ----------------------------------
            centre = np.array([0.35 * (-1) ** s_idx, 0.1 * (s_idx - 2), 0.0])
            grids = np.meshgrid(*[np.linspace(-1, 1, n) for n in SHAPE], indexing="ij")
            dist2 = sum(((g - c) / r) ** 2 for g, c, r in zip(grids, centre, (0.3, 0.3, 0.5)))
            tumour = (dist2 <= 1.0) & brain
            out("tumor", tumour)
            vary = 1.0 + 0.03 * np.random.default_rng(seed).standard_normal(SHAPE)
            t1 = np.where(tumour, 1500.0, m["t1"]) * vary
            t2 = np.where(tumour, 110.0, m["t2"]) * vary
            t1 = np.where(brain, t1, 1.0)
            t2 = np.where(brain, t2, 1.0)
            m0 = m0_tissue

            def noisy(stack, sigma, k, rician=False):
                return add_noise(stack * mask4, sigma, seed=seed + k, rician=rician) * mask4

            # --- relaxometry ----------------------------------------------------------------
            ir = np.stack([np.abs(m0 * (1 - 2 * np.exp(-ti / t1))) for ti in TI_IR], -1)
            out("IR", noisy(ir, 3.0, 1), sidecar={"InversionTime": TI_IR})
            se = np.stack([m0 * np.exp(-te / t2) for te in TE_T2], -1)
            out("T2SE", noisy(se, 3.0, 2), sidecar={"EchoTime": TE_T2})

            # --- DCE: VFA T1 + B1 map + dynamic series --------------------------------------
            b1 = (
                1.0
                + 0.08
                * ndi.gaussian_filter(np.random.default_rng(seed + 3).standard_normal(SHAPE), 3)
                * 4
            )
            out("B1ratio", np.where(brain, b1, 1.0))
            r10 = 1000.0 / t1  # s^-1
            vfa = np.stack([_spgr(m0, r10, fa * b1, TR_MS) for fa in FA_VFA], -1)
            out("VFA", noisy(vfa, 2.0, 4), sidecar={"FlipAngle": FA_VFA, "RepetitionTime": TR_MS})

            kt = np.where(tumour, 0.25 * (0.8 if ses == "W4" else 1.0), 0.01)
            ve = np.where(tumour, 0.35, 0.1)
            t_min = t_s / 60.0
            ct = np.zeros(SHAPE + (N_DCE,))
            for idx in np.argwhere(brain):
                i = tuple(idx)
                ct[i] = tofts(t_min, cp, Kt=float(kt[i]), ve=float(ve[i]))
            dce = np.stack(
                [_spgr(m0, r10 + R1_GD * ct[..., k], DCE_FA * b1, TR_MS) for k in range(N_DCE)], -1
            )
            out("DCE", noisy(dce, 2.0, 5), sidecar={"FlipAngle": DCE_FA, "RepetitionTime": TR_MS})

            # --- DWI / DTI ---------------------------------------------------------------------
            adc = np.where(tumour, 1.4e-3, np.where(wm, 0.7e-3, np.where(csf, 3.0e-3, 0.85e-3)))
            b = np.array([0, 500, 1000.0])
            out("DWI", noisy(m0[..., None] * np.exp(-adc[..., None] * b), 5.0, 6, rician=True))
            par = np.where(wm, 1.5e-3, adc)
            perp = np.where(wm, 0.3e-3, adc)
            cos2 = v_dti[:, 0] ** 2  # white matter fibres along x
            d_g = perp[..., None] + (par - perp)[..., None] * cos2
            out("DTI", noisy(m0[..., None] * np.exp(-b_dti * d_g), 5.0, 7, rician=True))
            _write_bvals(str(folder / f"{name}_DTI"), b_dti, v_dti)

            # --- NODDI: the model signal of each tissue, white matter fibres along x ---------
            sig = np.zeros(SHAPE + (len(b_nod),))
            for region, params in (
                (wm & ~csf, noddi_signals["wm"]),
                (~wm & ~csf, noddi_signals["gm"]),
                (csf, noddi_signals["csf"]),
            ):
                sig[region] = params
            out("NODDI", noisy(m0[..., None] * sig, 5.0, 8, rician=True))
            _write_bvals(str(folder / f"{name}_NODDI"), b_nod, v_nod)

            # --- pCASL: CBF 60 mL/100g/min in GM, 25 in WM, forward model of the quantification --
            cbf = np.where(tumour, 90.0, np.where(wm, 25.0, np.where(csf, 0.0, 60.0)))
            t1b, alpha, lam = 1.65, 0.85, 0.9
            dm = (
                (cbf / 6000.0)
                * 2
                * alpha
                * t1b
                * m0
                * (1 - np.exp(-TAU_S / t1b))
                * np.exp(-PLD_S / t1b)
                / lam
            )
            out("pCASL", add_noise(dm, 0.5, seed=seed + 9) * brain)
            out("M0", m0)
