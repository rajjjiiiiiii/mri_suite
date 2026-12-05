"""
Reference phantoms for regression testing.

Each :class:`Case` builds a small synthetic volume from *known* parameter maps
(the ground truth), simulates the acquisition with its textbook signal
equation, runs one mri_suite mapping function on it, and says which outputs
should recover which truth map.  Inputs are regenerated from a fixed seed, so
only the expected outputs are stored (``reference/*.npz``).

The signal equations here are written independently of the fitting code on
purpose: a bug in a model function cannot hide by being used for both the
simulation and the fit.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SHAPE = (8, 8, 2)  # 128 voxels: fast, below the parallel threshold
SPACING = (1.5, 1.5, 3.0)


@dataclass(frozen=True)
class Check:
    """Output ``output`` should match truth map ``truth`` within tolerance."""

    output: str
    truth: str
    rel: float | None = None  # median |rel error| bound
    abs: float | None = None  # median |abs error| bound
    known_issue: str | None = None  # expected to fail until this is fixed


@dataclass(frozen=True)
class Case:
    name: str
    function: str  # dotted path, for reporting
    build: Callable[[np.random.Generator], dict[str, np.ndarray]]
    run: Callable[[dict[str, Any], Path], dict]
    checks: tuple[Check, ...]
    # Looser stability tolerance, (rtol, atol as a fraction of the map's peak),
    # for outputs that are not reproducible to 1e-5 across BLAS builds, such as
    # uncertainties of a poorly determined parameter.  Keep it to diagnostics.
    stability: dict[str, tuple[float, float]] = field(default_factory=dict)


def _save(arr: np.ndarray, path: Path) -> str:
    from mri_suite.core.io import ImageGeometry, save_nifti

    save_nifti(arr, path, geometry=ImageGeometry(SPACING), provenance=False)
    return str(path)


def _noise(rng: np.random.Generator, shape, sigma: float) -> np.ndarray:
    return rng.normal(0.0, sigma, shape)


def _rician(rng, signal, sigma):
    return np.abs(signal + _noise(rng, signal.shape, sigma) + 1j * _noise(rng, signal.shape, sigma))


# ── relaxometry ────────────────────────────────────────────────────────────
TI = np.array([50, 150, 300, 600, 1000, 1600, 2500, 4000.0])  # ms


def _ir(rng):
    t1 = rng.uniform(500, 2000, SHAPE)
    m0 = rng.uniform(800, 1200, SHAPE)
    sig = np.abs(m0[..., None] * (1 - 2 * np.exp(-TI / t1[..., None])))
    return {"T1": t1, "M0": m0, "signal": _rician(rng, sig, 5.0)}


FA = np.array([2, 4, 8, 12, 16, 20.0])  # degrees
TR = 15.0  # ms


def _vfa(rng):
    t1 = rng.uniform(500, 2000, SHAPE)
    m0 = rng.uniform(800, 1200, SHAPE)
    a = np.deg2rad(FA)
    e1 = np.exp(-TR / t1)[..., None]
    sig = m0[..., None] * np.sin(a) * (1 - e1) / (1 - np.cos(a) * e1)
    return {"T1": t1, "M0": m0, "signal": sig + _noise(rng, sig.shape, 0.2)}


TE_SE = np.arange(10, 170, 10.0)  # ms


def _t2se(rng):
    t2 = rng.uniform(40, 150, SHAPE)
    m0 = rng.uniform(800, 1200, SHAPE)
    sig = m0[..., None] * np.exp(-TE_SE / t2[..., None])
    return {"T2": t2, "M0": m0, "signal": sig + _noise(rng, sig.shape, 3.0)}


TE_GRE = np.array([2, 5, 8, 12, 16, 20, 25, 30, 40.0])  # ms


def _t2star(rng):
    t2s = rng.uniform(15, 60, SHAPE)
    m0 = rng.uniform(800, 1200, SHAPE)
    sig = m0[..., None] * np.exp(-TE_GRE / t2s[..., None])
    return {"T2s": t2s, "R2s": 1000.0 / t2s, "signal": sig + _noise(rng, sig.shape, 3.0)}


# ── diffusion ──────────────────────────────────────────────────────────────
B_ADC = np.array([0, 200, 500, 800, 1000.0])
B_IVIM = np.array([0, 10, 20, 40, 80, 120, 200, 400, 600, 800, 1000.0])
B_DKI = np.array([0, 500, 1000, 1500, 2000, 2500.0])


def _adc(rng):
    adc = rng.uniform(0.5e-3, 2.5e-3, SHAPE)
    s0 = rng.uniform(800, 1200, SHAPE)
    sig = s0[..., None] * np.exp(-B_ADC * adc[..., None])
    return {"ADC": adc, "S0": s0, "signal": sig + _noise(rng, sig.shape, 2.0)}


def _ivim(rng):
    d = rng.uniform(0.6e-3, 1.5e-3, SHAPE)
    ds = rng.uniform(15e-3, 40e-3, SHAPE)
    f = rng.uniform(0.05, 0.25, SHAPE)
    s0 = np.full(SHAPE, 1000.0)
    b = B_IVIM
    sig = s0[..., None] * (
        f[..., None] * np.exp(-b * ds[..., None]) + (1 - f[..., None]) * np.exp(-b * d[..., None])
    )
    return {"D": d, "Dstar": ds, "f": f, "signal": sig + _noise(rng, sig.shape, 1.0)}


def _dki(rng):
    d = rng.uniform(0.7e-3, 1.5e-3, SHAPE)
    k = rng.uniform(0.4, 1.2, SHAPE)
    s0 = np.full(SHAPE, 1000.0)
    b = B_DKI
    sig = s0[..., None] * np.exp(-b * d[..., None] + (b * d[..., None]) ** 2 * k[..., None] / 6)
    return {"D": d, "K": k, "signal": sig + _noise(rng, sig.shape, 1.0)}


def _dirs(n: int) -> np.ndarray:
    """Deterministic, roughly uniform unit vectors (golden-spiral half-sphere)."""
    i = np.arange(n) + 0.5
    z = 1 - i / n
    phi = np.pi * (1 + 5**0.5) * i
    r = np.sqrt(1 - z**2)
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


DTI_DIRS = _dirs(30)
B_DTI = np.r_[0.0, 0.0, np.full(30, 1000.0)]
BVEC_DTI = np.r_[np.zeros((2, 3)), DTI_DIRS]


def _dti(rng):
    # axially symmetric tensors with random orientation
    l1 = rng.uniform(1.2e-3, 1.8e-3, SHAPE)
    l23 = rng.uniform(0.3e-3, 0.7e-3, SHAPE)
    v = rng.normal(size=SHAPE + (3,))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    D = l23[..., None, None] * np.eye(3) + (l1 - l23)[..., None, None] * (
        v[..., :, None] * v[..., None, :]
    )
    gDg = np.einsum("ni,...ij,nj->...n", BVEC_DTI, D, BVEC_DTI)
    sig = 1000.0 * np.exp(-B_DTI * gDg)
    md = (l1 + 2 * l23) / 3
    fa = np.sqrt(0.5) * np.sqrt((l1 - l23) ** 2 * 2) / np.sqrt(l1**2 + 2 * l23**2)
    return {"MD": md, "FA": fa, "signal": sig + _noise(rng, sig.shape, 2.0)}


# ── body ───────────────────────────────────────────────────────────────────
TI_MOLLI = np.array([100, 180, 260, 1100, 1180, 1260, 2100, 3100.0])


def _molli(rng):
    # Signed (phase-sensitive / polarity-restored) signal: fit_molli_t1 fits
    # A - B*exp(-TI/T1*) without abs(), so it needs signed input.
    t1 = rng.uniform(800, 1600, SHAPE)
    a = rng.uniform(800, 1200, SHAPE)
    b = a * rng.uniform(1.8, 1.95, SHAPE)  # B/A < 2: Look-Locker steady state
    t1s = t1 / (b / a - 1)
    sig = a[..., None] - b[..., None] * np.exp(-TI_MOLLI / t1s[..., None])
    return {"T1": t1, "T1star": t1s, "signal": sig + _noise(rng, sig.shape, 2.0)}


TE_LIVER = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0])  # ms


def _r2star(rng):
    r2s = rng.uniform(30, 400, SHAPE)  # 1/s, normal to heavy iron
    s0 = rng.uniform(800, 1200, SHAPE)
    sig = s0[..., None] * np.exp(-TE_LIVER / 1000 * r2s[..., None])
    return {"R2s": r2s, "signal": sig + _noise(rng, sig.shape, 2.0)}


# in-phase / opposed-phase echoes at 3 T for a single fat peak at -3.4 ppm
F_FAT = -3.4e-6 * 42.577e6 * 3.0  # Hz
TE_DIXON = np.array([2.30, 3.45, 4.60, 5.75, 6.90, 8.05])  # ms; IP, OP, IP, ...


def _pdff(rng):
    pdff = rng.uniform(0.02, 0.40, SHAPE)
    r2s = rng.uniform(30, 80, SHAPE)
    total = 1000.0
    w, f = total * (1 - pdff), total * pdff
    te = TE_DIXON / 1000
    phase = np.exp(2j * np.pi * F_FAT * te)
    sig = np.abs(w[..., None] + f[..., None] * phase) * np.exp(-r2s[..., None] * te)
    return {"PDFF": pdff, "signal": sig + _noise(rng, sig.shape, 1.0)}


# ── perfusion ──────────────────────────────────────────────────────────────
ASL = {"pld_s": 1.8, "tau_s": 1.8, "t1b_s": 1.65, "alpha": 0.85, "lambda_": 0.9}


def _asl(rng):
    cbf = rng.uniform(20, 80, SHAPE)  # mL/100 g/min
    m0 = rng.uniform(1500, 2500, SHAPE)
    p = ASL
    # white-paper single-PLD pCASL model (Alsop et al. 2015), solved for dM
    dm = (
        cbf
        * 2
        * p["alpha"]
        * m0
        * p["t1b_s"]
        * np.exp(-p["pld_s"] / p["t1b_s"])
        * (1 - np.exp(-p["tau_s"] / p["t1b_s"]))
        / (6000 * p["lambda_"])
    )
    return {"CBF": cbf, "M0": m0, "signal": dm}


def _mtr(rng):
    mtr = rng.uniform(20, 50, SHAPE)  # percent
    off = rng.uniform(800, 1200, SHAPE)
    return {"MTR": mtr, "off": off, "on": off * (1 - mtr / 100)}


# ── runners ────────────────────────────────────────────────────────────────
def _t1(model, acq):
    def run(d, out):
        from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t1

        return calculate_t1(_save(d["signal"], out / "in.nii.gz"), model, acq, outdir=str(out))

    return run


def _t2(model, acq):
    def run(d, out):
        from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t2

        return calculate_t2(_save(d["signal"], out / "in.nii.gz"), model, acq, outdir=str(out))

    return run


def _run_adc(d, out):
    from mri_suite.mapping.diffusion.dwi_mapping import calculate_adc

    return calculate_adc(_save(d["signal"], out / "in.nii.gz"), B_ADC, outdir=str(out))


def _run_ivim(d, out):
    from mri_suite.mapping.diffusion.dwi_mapping import calculate_ivim

    return calculate_ivim(_save(d["signal"], out / "in.nii.gz"), B_IVIM, outdir=str(out))


def _run_dki(d, out):
    from mri_suite.mapping.diffusion.dwi_mapping import calculate_dki

    return calculate_dki(_save(d["signal"], out / "in.nii.gz"), B_DKI, outdir=str(out))


def _run_dti(d, out):
    from mri_suite.mapping.diffusion.dwi_mapping import calculate_dti

    return calculate_dti(_save(d["signal"], out / "in.nii.gz"), B_DTI, BVEC_DTI, outdir=str(out))


def _run_molli(d, out):
    from mri_suite.mapping.body.cardiac_mapping import fit_molli_t1

    return fit_molli_t1(_save(d["signal"], out / "in.nii.gz"), TI_MOLLI, outdir="")


def _run_cardiac_t2star(d, out):
    from mri_suite.mapping.body.cardiac_mapping import fit_t2star

    return fit_t2star(_save(d["signal"], out / "in.nii.gz"), TE_GRE, outdir=str(out))


def _run_r2star(d, out):
    from mri_suite.mapping.body.liver_mapping import fit_r2star

    return fit_r2star(_save(d["signal"], out / "in.nii.gz"), TE_LIVER, outdir=str(out))


def _run_pdff(d, out):
    from mri_suite.mapping.body.pdff_mapping import fit_pdff_multiecho

    res = fit_pdff_multiecho(_save(d["signal"], out / "in.nii.gz"), TE_DIXON, outdir=str(out))
    return {k: getattr(res, k) for k in ("pdff_map", "water_map", "fat_map", "r2star_map")}


# Six-peak liver fat spectrum (ppm relative to water, relative amplitude), as in
# the ISMRM fat-water toolbox (Hamilton et al. 2011; Yu et al. 2008).
FAT_PPM = np.array([-3.80, -3.40, -2.60, -1.94, -0.39, 0.60])
FAT_AMP = np.array([0.087, 0.693, 0.128, 0.004, 0.039, 0.048])
FAT_HZ_3T = FAT_PPM * 42.577 * 3.0
TE_MULTI = np.array([1.2, 2.2, 3.2, 4.2, 5.2, 6.2])  # ms, not tied to IP/OP times


def _pdff_multipeak(rng):
    pdff = rng.uniform(0.02, 0.45, SHAPE)
    r2s = rng.uniform(30, 250, SHAPE)
    te = TE_MULTI / 1000
    psi = (FAT_AMP * np.exp(2j * np.pi * FAT_HZ_3T * te[:, None])).sum(axis=1) / FAT_AMP.sum()
    sig = np.abs(1000 * (1 - pdff)[..., None] + 1000 * pdff[..., None] * psi)
    sig = sig * np.exp(-r2s[..., None] * te)
    return {"PDFF": pdff, "R2s": r2s, "signal": _rician(rng, sig, 2.0)}


def _run_pdff_magnitude_multipeak(d, out):
    from mri_suite.mapping.body.pdff_mapping import fit_pdff_magnitude_multipeak

    res = fit_pdff_magnitude_multipeak(
        _save(d["signal"], out / "in.nii.gz"),
        TE_MULTI,
        b0_T=3.0,
        fat_peaks=list(zip(FAT_AMP, FAT_HZ_3T)),
        outdir=str(out),
    )
    return {k: getattr(res, k) for k in ("pdff_map", "water_map", "fat_map", "r2star_map")}


def _pdff_complex(rng, single_peak=False):
    # Complex data needs spatial structure: a smooth field map (up to ~±200 Hz)
    # and a smooth receive phase, as on a scanner.  PDFF up to 0.9: complex
    # data resolves fat-dominant voxels, magnitude data cannot.
    yy, xx, zz = np.meshgrid(*[np.linspace(-1, 1, n) for n in SHAPE], indexing="ij")
    pdff = np.clip(0.45 + 0.4 * np.sin(2.5 * xx) * np.cos(2 * yy), 0.02, 0.9)
    pdff = pdff + rng.uniform(-0.01, 0.01, SHAPE)
    r2s = 50 + 40 * (xx + 1)
    field = 200 * (xx * yy + 0.5 * xx**2 - 0.3 * yy + 0.1 * zz)
    phase = 0.8 + 1.5 * xx - yy
    te = TE_MULTI / 1000
    if single_peak:  # liver_mapping's model: one fat peak at -440 Hz (3 T)
        psi = np.exp(2j * np.pi * -440.0 * te)
    else:
        psi = (FAT_AMP * np.exp(2j * np.pi * FAT_HZ_3T * te[:, None])).sum(axis=1) / FAT_AMP.sum()
    sig = np.exp(1j * phase)[..., None] * (
        1000 * (1 - pdff)[..., None] + 1000 * pdff[..., None] * psi
    )
    sig = sig * np.exp((-r2s[..., None] + 2j * np.pi * field[..., None]) * te)
    noise = _noise(rng, sig.shape, 3.0) + 1j * _noise(rng, sig.shape, 3.0)
    return {"PDFF": pdff, "R2s": r2s, "B0": field, "signal": sig + noise}


def _complex_runner(name):
    def run(d, out):
        from mri_suite.mapping.body import pdff_mapping

        # complex arrays are passed directly (NIfTI via ANTs is real-valued)
        res = getattr(pdff_mapping, name)(
            d["signal"], TE_MULTI, b0_T=3.0, fat_peaks=list(zip(FAT_AMP, FAT_HZ_3T)), outdir=""
        )
        keys = ("pdff_map", "water_map", "fat_map", "r2star_map", "field_map_hz")
        return {k: getattr(res, k) for k in keys}

    return run


def _run_liver_complex(d, out):
    from mri_suite.mapping.body.liver_mapping import compute_pdff_dixon

    return compute_pdff_dixon(d["signal"], TE_MULTI, b0_T=3.0, outdir="")


def _run_pdff_3point(d, out):
    from mri_suite.mapping.body.pdff_mapping import fit_pdff_3point

    res = fit_pdff_3point(_save(d["signal"], out / "in.nii.gz"), TE_DIXON, outdir=str(out))
    return {k: getattr(res, k) for k in ("pdff_map", "water_map", "fat_map")}


def _run_liver_dixon(d, out):
    from mri_suite.mapping.body.liver_mapping import compute_pdff_dixon

    return compute_pdff_dixon(_save(d["signal"], out / "in.nii.gz"), TE_DIXON, outdir=str(out))


def _run_asl(d, out):
    import warnings

    from mri_suite.mapping.perfusion.asl_mapping import calculate_cbf

    acq = {**ASL, "m0_image": _save(d["M0"], out / "m0.nii.gz")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return calculate_cbf(_save(d["signal"], out / "dm.nii.gz"), "pcasl", acq, outdir=str(out))


def _run_mtr(d, out):
    from mri_suite.mapping.exchange.mt_mapping import calculate_mtr

    return calculate_mtr(
        _save(d["on"], out / "on.nii.gz"), _save(d["off"], out / "off.nii.gz"), outdir=str(out)
    )


CASES: dict[str, Case] = {
    c.name: c
    for c in [
        Case(
            "t1_ir",
            "t1_t2_mapping.calculate_t1[ir4]",
            _ir,
            _t1("ir4", {"ti": list(TI)}),
            (Check("t1", "T1", rel=0.02),),
        ),
        Case(
            "t1_vfa",
            "t1_t2_mapping.calculate_t1[vfa]",
            _vfa,
            _t1("vfa", {"fa_deg": list(FA), "tr_ms": TR}),
            (Check("t1", "T1", rel=0.03),),
        ),
        Case(
            "t2_se",
            "t1_t2_mapping.calculate_t2[t2se]",
            _t2se,
            _t2("t2se", {"te": list(TE_SE)}),
            (Check("t2", "T2", rel=0.02),),
        ),
        Case(
            "t2_star",
            "t1_t2_mapping.calculate_t2[t2s]",
            _t2star,
            _t2("t2s", {"te": list(TE_GRE)}),
            (Check("t2", "T2s", rel=0.03),),
            # The offset C is poorly determined (its standard error is about its
            # value), so it and the covariance-derived errors vary ~1e-4 by BLAS.
            stability={"params": (1e-3, 1e-4), "errors": (1e-3, 1e-4), "t2std": (1e-3, 1e-4)},
        ),
        Case("adc", "dwi_mapping.calculate_adc", _adc, _run_adc, (Check("adc", "ADC", rel=0.02),)),
        Case(
            "ivim",
            "dwi_mapping.calculate_ivim",
            _ivim,
            _run_ivim,
            (Check("D", "D", rel=0.05), Check("f", "f", abs=0.02)),
        ),
        Case(
            "dki",
            "dwi_mapping.calculate_dki",
            _dki,
            _run_dki,
            (Check("adc", "D", rel=0.03), Check("K", "K", rel=0.10)),
        ),
        Case(
            "dti",
            "dwi_mapping.calculate_dti",
            _dti,
            _run_dti,
            (Check("MD", "MD", rel=0.02), Check("FA", "FA", abs=0.02)),
        ),
        Case(
            "molli",
            "cardiac_mapping.fit_molli_t1",
            _molli,
            _run_molli,
            (Check("t1_map", "T1", rel=0.02),),
        ),
        Case(
            "cardiac_t2star",
            "cardiac_mapping.fit_t2star",
            _t2star,
            _run_cardiac_t2star,
            (Check("t2star_map", "T2s", rel=0.03),),
        ),
        Case(
            "liver_r2star",
            "liver_mapping.fit_r2star",
            _r2star,
            _run_r2star,
            (Check("r2star_map", "R2s", rel=0.03),),
        ),
        Case(
            "pdff",
            "pdff_mapping.fit_pdff_multiecho",
            _pdff,
            _run_pdff,
            (Check("pdff_map", "PDFF", abs=0.005),),
        ),
        Case(
            "pdff_magnitude_multipeak",
            "pdff_mapping.fit_pdff_magnitude_multipeak",
            _pdff_multipeak,
            _run_pdff_magnitude_multipeak,
            (Check("pdff_map", "PDFF", abs=0.005), Check("r2star_map", "R2s", rel=0.03)),
        ),
        Case(
            "pdff_complex",
            "pdff_mapping.fit_pdff_complex_multipeak",
            _pdff_complex,
            _complex_runner("fit_pdff_complex_multipeak"),
            (
                Check("pdff_map", "PDFF", abs=0.005),
                Check("field_map_hz", "B0", abs=1.0),
                Check("r2star_map", "R2s", rel=0.03),
            ),
        ),
        Case(
            "pdff_ideal",
            "pdff_mapping.fit_pdff_ideal",
            _pdff_complex,
            _complex_runner("fit_pdff_ideal"),
            (
                Check("pdff_map", "PDFF", abs=0.005),
                Check("field_map_hz", "B0", abs=1.0),
                Check("r2star_map", "R2s", rel=0.03),
            ),
        ),
        Case(
            "liver_pdff_complex",
            "liver_mapping.compute_pdff_dixon[complex]",
            lambda rng: _pdff_complex(rng, single_peak=True),
            _run_liver_complex,
            (Check("pdff_map", "PDFF", abs=0.005), Check("field_map_hz", "B0", abs=1.0)),
        ),
        Case(
            "pdff_3point",
            "pdff_mapping.fit_pdff_3point",
            _pdff,
            _run_pdff_3point,
            (Check("pdff_map", "PDFF", abs=0.03),),
        ),
        Case(
            "liver_pdff_dixon",
            "liver_mapping.compute_pdff_dixon",
            _pdff,
            _run_liver_dixon,
            (Check("pdff_map", "PDFF", abs=0.005),),
        ),
        Case(
            "asl_pcasl",
            "asl_mapping.calculate_cbf[pcasl]",
            _asl,
            _run_asl,
            (Check("cbf", "CBF", rel=0.001),),
        ),
        Case("mtr", "mt_mapping.calculate_mtr", _mtr, _run_mtr, (Check("mtr", "MTR", rel=0.001),)),
    ]
}

SEED = 20261204


def simulate(case: Case) -> dict[str, np.ndarray]:
    """Truth maps and simulated inputs for ``case`` (same every call)."""
    seed = SEED + sum(map(ord, case.name))
    return case.build(np.random.default_rng(seed))


def run_case(case: Case, workdir: Path) -> dict[str, np.ndarray]:
    """Run ``case`` and return its array outputs (as float64)."""
    workdir.mkdir(parents=True, exist_ok=True)
    out = case.run(simulate(case), workdir)
    return {
        k: np.asarray(v, dtype=np.float64)
        for k, v in out.items()
        if isinstance(v, np.ndarray) and v.shape[:3] == SHAPE and v.dtype.kind in "fiub"
    }
