"""Synthetic inputs for example 12 (species adaptation: human, NHP, rat, mouse).

Each species gets a toy head in its own folder (``human/``, ``nhp/``, ``rodent/``) plus a template
and a label atlas in ``templates/``.  Sections of the example call ANTsPyNet; when it is not
installed they print ``skipped`` and the rest runs.  The ASL difference images are built from the
species constants (blood T1, labelling efficiency, partition coefficient) with the same
quantification formula the library inverts, so the CBF maps come out near the values below.
"""

from __future__ import annotations

import numpy as np

from mri_suite.core.species_params import get_species_params
from mri_suite.mapping.diffusion.noddi_mapping import NODDIModel

from .common import add_noise, ellipsoid, tissue_maps, write_nifti
from .full_study_pipeline import _protocol_noddi, _write_bvals
from .registration_bids import _atlas, _head, _subject

TIMEOUT = 600
SHAPE = (32, 32, 16)  # SyN needs a few more slices than the default volume

CBF_GM = {"human": 60.0, "nhp": 90.0, "rodent": 200.0}  # mL/100g/min


def _asl(folder, prefix, species, field_T, shift_seed):
    """M0 and a single-delay ASL difference image for ``species``."""
    p = get_species_params(species, field_T)
    m = tissue_maps(SHAPE, seed=shift_seed)
    brain, wm, csf, m0 = m["brain"], m["wm"], m["csf"], m["m0"]
    cbf = np.where(csf, 0.0, np.where(wm, 0.4, 1.0) * CBF_GM[species]) * brain
    asl = p["acquisition"]["asl"]
    t1b, alpha, lam = p["asl"]["t1b_s"], p["asl"]["alpha"], p["asl"]["lambda_"]
    pld, tau = asl["pld_s"], asl["tau_s"]
    dm = (cbf / 6000.0) * 2 * alpha * t1b * m0 * (1 - np.exp(-tau / t1b)) * np.exp(-pld / t1b) / lam
    write_nifti(folder, f"{prefix}_M0.nii.gz", m0)
    write_nifti(folder, f"{prefix}_ASL.nii.gz", add_noise(dm, 0.3, seed=shift_seed) * brain)


def _dwi(folder, prefix, species, field_T, seed):
    """Multi-shell NODDI series from the species' own model (its d_par and d_iso)."""
    p = get_species_params(species, field_T)["noddi"]
    b, v = _protocol_noddi()
    model = NODDIModel(d_par=p["d_par"], d_iso=p["d_iso"])
    fibre = np.array([1.0, 0.0, 0.0])
    m = tissue_maps(SHAPE, seed=seed)
    brain, wm, csf, m0 = m["brain"], m["wm"], m["csf"], m["m0"]
    sig = np.zeros(SHAPE + (len(b),))
    sig[wm] = model.predict(0.71, 0.23, 0.0, fibre, b, v)  # (ficvf, ODI, fiso)
    sig[~wm & ~csf] = model.predict(0.43, 0.52, 0.0, fibre, b, v)
    sig[csf & ~wm] = model.predict(0.05, 0.52, 0.0, fibre, b, v)
    write_nifti(
        folder,
        f"{prefix}_DWI.nii.gz",
        add_noise(m0[..., None] * sig * brain[..., None], 5.0, seed=seed, rician=True),
    )
    _write_bvals(f"{folder}/{prefix}", b, v)


def _anatomy(folder, name, base, shift, scale, seed):
    write_nifti(folder, name, _subject(base, shift, scale, seed))


def make(data_dir) -> None:
    from pathlib import Path

    data_dir = Path(data_dir)
    for sub in ("human", "nhp", "rodent", "templates"):
        (data_dir / sub).mkdir()

    # Templates and atlases (one toy head and one label set shared by all species)
    base = _head(SHAPE)
    atlas = _atlas(SHAPE)
    for name in (
        "MNI152_T1_1mm.nii.gz",
        "NMT_v2.0_sym.nii.gz",
        "WHS_SD_rat_T2star_v1.01.nii.gz",
        "DSURQE_40micron_average.nii.gz",
    ):
        write_nifti(data_dir / "templates", name, base)
    for name in (
        "D99_atlas_v2.nii.gz",
        "WHS_SD_rat_atlas_v4.nii.gz",
        "DSURQE_40micron_labels.nii.gz",
    ):
        write_nifti(data_dir / "templates", name, atlas)

    # Human
    _anatomy(data_dir / "human", "sub01_T1w.nii.gz", base, (1.0, -0.5, 0.0), 1.02, 1)
    _asl(data_dir / "human", "sub01", "human", 3.0, 11)

    # NHP (macaque): T1w, ASL, DWI, and a Ktrans map that the example warps to the template
    _anatomy(data_dir / "nhp", "macaque01_T1w.nii.gz", base, (-1.0, 1.0, 0.0), 0.98, 2)
    _asl(data_dir / "nhp", "macaque01", "nhp", 3.0, 12)
    _dwi(data_dir / "nhp", "macaque01", "nhp", 3.0, 22)
    brain = ellipsoid(SHAPE, (0.85, 0.85, 0.85))
    write_nifti(
        data_dir / "nhp",
        "macaque01_Ktmap.nii.gz",
        np.where(brain, 0.03, 0.0) + 0.1 * ellipsoid(SHAPE, (0.3, 0.3, 0.3)),
    )

    # Rodent: rat T2w + PASL + bvals, mouse T2w + DWI
    _anatomy(data_dir / "rodent", "rat01_T2w.nii.gz", base, (0.5, 1.0, 0.0), 1.0, 3)
    _asl(data_dir / "rodent", "rat01", "rodent", 9.4, 13)
    b, v = _protocol_noddi()
    _write_bvals(str(data_dir / "rodent" / "rat01"), b, v)
    _anatomy(data_dir / "rodent", "mouse01_T2w.nii.gz", base, (-0.5, -1.0, 0.0), 1.0, 4)
    _dwi(data_dir / "rodent", "mouse01", "rodent", 9.4, 24)
