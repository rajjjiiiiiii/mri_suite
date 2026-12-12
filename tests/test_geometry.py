"""
Output maps must sit in the same physical space as their inputs.

Every test writes an *oblique* input (rotated 20° about z, anisotropic voxels,
shifted origin), runs a public function with an output directory, and checks
each written map's spacing, origin and direction cosines.  Before mri-suite
2.1 most maps lost the orientation, and cardiac/liver/PDFF/thermometry/
hyperpolarized maps lost all geometry (1 mm voxels at the origin).
"""

from __future__ import annotations

import json

import ants
import numpy as np
import pytest

from mri_suite.core.io import ImageGeometry, load_ants, save_nifti, to_ants

TH = np.deg2rad(20)
DIRECTION = np.array(
    [[np.cos(TH), -np.sin(TH), 0.0], [np.sin(TH), np.cos(TH), 0.0], [0.0, 0.0, 1.0]]
)
SPACING = (1.5, 1.5, 3.0)
ORIGIN = (10.0, -20.0, 30.0)
GEOM = ImageGeometry(SPACING, ORIGIN, DIRECTION)
SHAPE = (6, 6, 2)
rng = np.random.default_rng(7)


def write_input(path, arr):
    save_nifti(arr, path, geometry=GEOM, provenance=False)
    return str(path)


def assert_same_space(outdir, expected_min=1):
    maps = sorted(outdir.rglob("*.nii*"))
    assert len(maps) >= expected_min, f"expected maps in {outdir}"
    for m in maps:
        im = ants.image_read(str(m))
        assert np.allclose(im.spacing[:3], SPACING), (m.name, im.spacing)
        assert np.allclose(im.origin[:3], ORIGIN), (m.name, im.origin)
        assert np.allclose(np.asarray(im.direction)[:3, :3], DIRECTION, atol=1e-5), m.name
        sidecar = m.with_name(m.name.split(".")[0] + ".json")
        assert "Provenance" in json.loads(sidecar.read_text()), f"no provenance for {m.name}"


@pytest.fixture
def multi_echo(tmp_path):
    te = np.array([2.30, 3.45, 4.60, 5.75, 6.90, 8.05])  # in/opposed phase at 3 T
    sig = 1000 * np.exp(-te / 30.0) * np.ones(SHAPE + (te.size,)) + rng.normal(
        0, 1, SHAPE + (te.size,)
    )
    return write_input(tmp_path / "me.nii.gz", sig), te


@pytest.fixture
def inversion_recovery(tmp_path):
    ti = np.array([100, 300, 600, 1000, 2000.0])
    sig = np.abs(1000 * (1 - 2 * np.exp(-ti / 1000.0))) * np.ones(SHAPE + (ti.size,))
    return write_input(tmp_path / "ir.nii.gz", sig + rng.normal(0, 1, sig.shape)), ti


# ── core helpers ────────────────────────────────────────────────────────────


def test_load_ants_origin_carries_direction(tmp_path):
    p = write_input(tmp_path / "x.nii.gz", np.zeros(SHAPE))
    _, _, sp, org = load_ants(p)
    assert np.allclose(sp, SPACING)
    assert np.allclose(org, ORIGIN)
    assert np.allclose(org.direction, DIRECTION)
    assert np.allclose(org[:3].direction, DIRECTION)  # survives slicing


def test_legacy_spacing_origin_roundtrip(tmp_path):
    p = write_input(tmp_path / "x.nii.gz", np.zeros(SHAPE))
    _, arr, sp, org = load_ants(p)
    save_nifti(arr, tmp_path / "out" / "y.nii.gz", spacing=sp, origin=org)
    assert_same_space(tmp_path / "out")


def test_to_ants_like_and_4d_padding(tmp_path):
    p = write_input(tmp_path / "x.nii.gz", np.zeros(SHAPE))
    ref = ants.image_read(p)
    img = to_ants(np.zeros(SHAPE + (3,)), like=ref)
    assert img.dimension == 4
    assert np.allclose(np.asarray(img.direction)[:3, :3], DIRECTION)
    assert img.spacing[3] == 1.0


def test_plain_tuple_origin_still_works(tmp_path):
    save_nifti(np.zeros(SHAPE), tmp_path / "x.nii.gz", spacing=SPACING, origin=ORIGIN)
    im = ants.image_read(str(tmp_path / "x.nii.gz"))
    assert np.allclose(im.origin, ORIGIN)
    assert np.allclose(im.direction, np.eye(3))


# ── modules that write maps from a path input ──────────────────────────────


def test_t1_mapping(tmp_path, inversion_recovery):
    from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t1

    path, ti = inversion_recovery
    calculate_t1(path, "ir4", {"ti": list(ti)}, outdir=str(tmp_path / "out"))
    assert_same_space(tmp_path / "out", 3)


def test_cardiac_molli(tmp_path, inversion_recovery):
    from mri_suite.mapping.body.cardiac_mapping import fit_molli_t1

    path, ti = inversion_recovery
    fit_molli_t1(path, list(ti), outdir=str(tmp_path / "out"))
    assert_same_space(tmp_path / "out", 5)


@pytest.mark.parametrize(
    "func",
    [
        "mapping.body.cardiac_mapping.fit_t2star",
        "mapping.body.liver_mapping.fit_r2star",
        "mapping.body.liver_mapping.compute_pdff_dixon",
        "mapping.body.pdff_mapping.fit_pdff_multiecho",
        "mapping.body.pdff_mapping.fit_pdff_magnitude_multipeak",
        "mapping.body.pdff_mapping.fit_pdff_ideal",  # real input -> magnitude multipeak
    ],
)
def test_multi_echo_modules(tmp_path, multi_echo, func):
    import importlib

    mod, name = func.rsplit(".", 1)
    fn = getattr(importlib.import_module(f"mri_suite.{mod}"), name)
    path, te = multi_echo
    fn(path, list(te), outdir=str(tmp_path / "out"))
    assert_same_space(tmp_path / "out")


def test_mtr(tmp_path):
    from mri_suite.mapping.exchange.mt_mapping import calculate_mtr

    on = write_input(tmp_path / "on.nii.gz", 800 + rng.normal(0, 5, SHAPE))
    off = write_input(tmp_path / "off.nii.gz", 1000 + rng.normal(0, 5, SHAPE))
    calculate_mtr(on, off, outdir=str(tmp_path / "out"))
    assert_same_space(tmp_path / "out")


# ── array-only modules: geometry passed explicitly ──────────────────────────


def test_thermometry_geometry_param(tmp_path):
    from mri_suite.mapping.thermometry.mri_thermometry import compute_prf_temperature

    ref = write_input(tmp_path / "ref.nii.gz", np.zeros(SHAPE))
    phase = rng.uniform(-0.1, 0.1, SHAPE)
    compute_prf_temperature(
        phase, np.zeros(SHAPE), te_s=0.01, b0_T=3.0, outdir=str(tmp_path / "out"), geometry=ref
    )
    assert_same_space(tmp_path / "out")


def test_hyperpolarized_geometry_param(tmp_path):
    from mri_suite.mapping.hyperpolarized.hyperpolarized_mri import fit_kPL, simulate_hp_exchange

    sim = simulate_hp_exchange(kPL=0.05, n_timepoints=20, tr_s=2.0)
    pyr = np.broadcast_to(sim["pyruvate_signal"], (2, 2, 1, sim["pyruvate_signal"].size)).copy()
    lac = np.broadcast_to(sim["lactate_signal"], (2, 2, 1, sim["lactate_signal"].size)).copy()
    fit_kPL(pyr, lac, tr_s=2.0, outdir=str(tmp_path / "out"), geometry=GEOM)
    assert_same_space(tmp_path / "out")


def test_mrsi_geometry_param(tmp_path):
    from mri_suite.mapping.spectroscopy.mrsi_mapping import compute_metabolite_maps

    ppm = np.linspace(4.0, 0.5, 256)
    spec = np.zeros(SHAPE + (ppm.size,))
    for centre, amp in [(2.01, 10.0), (3.03, 6.0), (3.22, 4.0)]:
        spec += amp * np.exp(-((ppm - centre) ** 2) / 0.002)
    compute_metabolite_maps(spec, ppm, outdir=str(tmp_path / "out"), geometry=GEOM)
    assert_same_space(tmp_path / "out")


def test_group_analysis_geometry_param(tmp_path):
    from mri_suite.analysis import group_analysis

    cls = next(
        getattr(group_analysis, n)
        for n in dir(group_analysis)
        if isinstance(getattr(group_analysis, n), type)
        and hasattr(getattr(group_analysis, n), "write_results")
    )
    pytest.importorskip("ants")
    obj = cls.__new__(cls)
    obj._last_ttest = {"t_map": rng.normal(size=SHAPE), "p_map": rng.uniform(size=SHAPE)}
    obj.write_results(str(tmp_path / "out"), geometry=GEOM)
    assert_same_space(tmp_path / "out", 2)


def test_without_geometry_arrays_keep_old_default(tmp_path):
    """Array-only calls without geometry behave as before (1 mm, origin 0)."""
    from mri_suite.mapping.thermometry.mri_thermometry import compute_prf_temperature

    compute_prf_temperature(
        np.zeros(SHAPE), np.zeros(SHAPE), te_s=0.01, b0_T=3.0, outdir=str(tmp_path / "out")
    )
    (m,) = (tmp_path / "out").glob("*.nii.gz")
    im = ants.image_read(str(m))
    assert np.allclose(im.spacing, 1.0) and np.allclose(im.origin, 0.0)
