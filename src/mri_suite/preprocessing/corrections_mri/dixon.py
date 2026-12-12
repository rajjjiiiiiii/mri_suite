"""Dixon fat-water separation."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from ._common import _load, _out, _save

logger = logging.getLogger(__name__)


# ============================================================================
# 11. Dixon fat/water separation
# ============================================================================

def correct_dixon(
    images_te: list[tuple[str, float]],
    outdir:    str  = "./",
    method:    str  = "2point",
    b0_hz:     float = 127.74e6,
) -> dict:
    """
    Separate fat and water signal components using the Dixon technique.

    Physics
    -------
    Fat (predominantly CH₂ groups) and water (OH₂) precess at different
    Larmor frequencies due to chemical shift.  At 3T the difference is:

        Δf = 3.5 ppm × 127.74 MHz ≈ 447 Hz

    When TE is chosen such that fat and water are in-phase or opposed-phase:

        In-phase:    S_IP = W + F              TE_IP = 1/Δf × n  (n = 0, 1, 2, …)
        Opposed-phase: S_OP = W - F            TE_OP = 1/(2Δf) × (2n+1)

    Then: W = (S_IP + S_OP)/2,  F = (S_IP - S_OP)/2

    For body quantification (liver fat fraction, bone marrow):
        FF = F / (W + F)

    Multi-point Dixon with ≥3 TEs additionally estimates the B0 map,
    enabling accurate separation even when off-resonance is present.

    Parameters
    ----------
    images_te : list of (path, TE_ms) tuples
        List of (NIfTI path, echo time in ms) pairs, sorted by TE.
        2-point:  provide 2 TEs (in-phase and opposed-phase).
        3+ point: provide ≥3 TEs for B0-corrected separation.
    outdir : str
    method : str
        '2point'  — simple in/opposed-phase (no B0 correction)
        '3point'  — 3-echo IDEAL-style separation with B0 estimation
    b0_hz : float
        Larmor frequency in Hz.  Default 127.74 MHz (3T ¹H).

    Returns
    -------
    dict with keys:
        'water_image'   : str   path to W NIfTI
        'fat_image'     : str   path to F NIfTI
        'fat_fraction'  : str   path to FF = F/(W+F) NIfTI
        'b0_map_hz'     : str   path to estimated B0 offset map (3-point only)
        'method'        : str
    """
    os.makedirs(outdir, exist_ok=True)
    logger.info(f"[Dixon] {method} fat-water separation ({len(images_te)} echoes) …")

    # Load all echoes
    if not images_te:
        raise ValueError("images_te is empty; at least one (path, TE) pair is required")
    stacks = []
    te_ms  = []
    sp: tuple = ()
    or_: tuple = ()
    meta: dict = {}
    for path, te in sorted(images_te, key=lambda x: x[1]):
        arr, sp, or_, meta = _load(path)
        stacks.append(arr.astype(np.complex64))
        te_ms.append(te)

    te_s    = np.array(te_ms) * 1e-3   # ms → s
    fat_hz  = 3.5e-6 * b0_hz           # chemical shift of fat (Hz)

    if method == "2point":
        if len(stacks) < 2:
            raise ValueError("2-point Dixon requires exactly 2 images.")
        S_ip = stacks[0]   # in-phase
        S_op = stacks[1]   # opposed-phase (may need |S| — use real if complex)
        W    = np.abs((S_ip + S_op) / 2.0).astype(np.float32)
        F    = np.abs((S_ip - S_op) / 2.0).astype(np.float32)
        b0_map = None

    elif method == "3point":
        if len(stacks) < 3:
            raise ValueError("3-point Dixon requires ≥3 images.")
        # IDEAL-style iterative estimation
        # Initial B0 estimate from phase of ratio S1/S0
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio  = stacks[1] / np.where(np.abs(stacks[0]) > 0, stacks[0], 1.0 + 0j)
        delta_te = te_s[1] - te_s[0]
        b0_est   = np.angle(ratio) / (2 * np.pi * delta_te)   # Hz

        # Iterative IDEAL (3 iterations)
        W = np.zeros(stacks[0].shape, dtype=np.complex64)
        F = np.zeros(stacks[0].shape, dtype=np.complex64)
        for _ in range(3):
            A = np.stack([
                np.exp(2j * np.pi * b0_est * te) * np.ones(stacks[0].shape)
                for te in te_s
            ], axis=0)                                   # (N_te, x, y, z)
            B = np.stack([
                np.exp(2j * np.pi * (b0_est + fat_hz) * te) * np.ones(stacks[0].shape)
                for te in te_s
            ], axis=0)
            S = np.stack(stacks, axis=0)                 # (N_te, x, y, z)
            # Per-voxel 2-param LS: [W, F] at each voxel
            for x in range(stacks[0].shape[0]):
                for y in range(stacks[0].shape[1]):
                    for z in range(stacks[0].shape[2]):
                        A_v = np.column_stack([A[:, x, y, z], B[:, x, y, z]])
                        s_v = S[:, x, y, z]
                        try:
                            wf, _, _, _ = np.linalg.lstsq(A_v, s_v, rcond=None)
                            W[x, y, z]  = wf[0]
                            F[x, y, z]  = wf[1]
                        except np.linalg.LinAlgError:
                            pass
            # Update B0 from residual phase
            S_pred = np.sum(
                A * W[np.newaxis, ...] + B * F[np.newaxis, ...], axis=0
            )
            residual_phase = np.angle(np.sum(
                np.conj(S) * S_pred[np.newaxis, ...], axis=0
            ))
            b0_est += residual_phase / (2 * np.pi * te_s.mean())

        W      = np.abs(W).astype(np.float32)
        F      = np.abs(F).astype(np.float32)
        b0_map = b0_est.real.astype(np.float32)
    else:
        raise ValueError(f"Unknown method '{method}'. Choose '2point' or '3point'.")

    # Fat fraction
    with np.errstate(divide="ignore", invalid="ignore"):
        ff = np.where(W + F > 0, F / (W + F), 0.0).astype(np.float32)
    ff = np.clip(ff, 0.0, 1.0)

    # Save
    ref = images_te[0][0]
    out_W  = _out(outdir, ref, "Dixon_water")
    out_F  = _out(outdir, ref, "Dixon_fat")
    out_FF = _out(outdir, ref, "Dixon_FF")
    _save(W,  sp, or_, out_W,  {**meta, "Dixon": method, "Component": "Water"})
    _save(F,  sp, or_, out_F,  {**meta, "Dixon": method, "Component": "Fat"})
    _save(ff, sp, or_, out_FF, {**meta, "Dixon": method, "Component": "FatFraction", "Units": "fraction"})
    logger.info(f"  Water → {Path(out_W).name}")
    logger.info(f"  Fat   → {Path(out_F).name}")
    logger.info(f"  FF    → {Path(out_FF).name}  (mean={ff[ff>0].mean()*100:.1f}%)")

    result = {"water_image": out_W, "fat_image": out_F,
              "fat_fraction": out_FF, "method": method}

    if b0_map is not None:
        out_B0 = _out(outdir, ref, "Dixon_B0hz")
        _save(b0_map, sp, or_, out_B0,
              {**meta, "Dixon": method, "Component": "B0fieldmap", "Units": "Hz"})
        result["b0_map_hz"] = out_B0

    return result
