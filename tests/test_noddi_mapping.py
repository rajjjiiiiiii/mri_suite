"""NODDI: known-answer tests of the Watson kernels, the per-voxel fit and calculate_noddi."""

from __future__ import annotations

import ants
import numpy as np
import pytest
from scipy.special import erf

from mri_suite.mapping.diffusion import noddi_mapping as nm
from mri_suite.mapping.diffusion.noddi_mapping import NODDIModel, calculate_noddi


def _directions(n: int, seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal((n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def protocol():
    """6 b=0, 30 directions at b=1000, 60 at b=2000 (a common NODDI protocol)."""
    b = np.r_[np.zeros(6), np.full(30, 1000.0), np.full(60, 2000.0)]
    g = np.vstack([np.zeros((6, 3)), _directions(30, 0), _directions(60, 1)])
    return b, g


@pytest.fixture(scope="module")
def model(protocol):
    return NODDIModel().build(*protocol, verbose=False)


# --- kernels ---------------------------------------------------------------


def test_isotropic_watson_stick_is_the_spherical_mean():
    """At ODI = 1 (kappa = 0) a dispersed stick is the powder average of a stick."""
    b = np.array([500.0, 1000.0, 2000.0, 3000.0])
    d = 1.7e-3
    s = nm._dispersed_signal(b, np.full(4, 0.3), kappa=0.0, d_par=d, d_perp=0.0)
    exact = np.sqrt(np.pi / (4 * b * d)) * erf(np.sqrt(b * d))
    np.testing.assert_allclose(s, exact, rtol=1e-4)


def test_very_coherent_watson_stick_is_a_stick():
    """At large kappa the dispersed stick approaches exp(-b d (g . mu)^2)."""
    b = np.full(5, 2000.0)
    c = np.linspace(0, 1, 5)
    s = nm._dispersed_signal(b, c, kappa=400.0, d_par=1.7e-3, d_perp=0.0)
    np.testing.assert_allclose(s, np.exp(-b * 1.7e-3 * c**2), atol=5e-3)


def test_zeppelin_with_equal_diffusivities_is_a_ball():
    b = np.array([1000.0, 2000.0])
    s = nm._dispersed_signal(b, np.array([0.2, 0.9]), kappa=5.0, d_par=1e-3, d_perp=1e-3)
    np.testing.assert_allclose(s, np.exp(-b * 1e-3), rtol=1e-12)


def test_atoms_match_the_direct_model(model, protocol):
    """The tabulated kernels reproduce the model computed directly, for any fibre axis."""
    b, g = protocol
    mu = np.array([0.3, -0.5, 0.8])
    atoms = model.atoms(mu)
    i_odi, i_ficvf = 5, 11
    direct = model.predict(model.ficvf_grid[i_ficvf], model.odi_grid[i_odi], 0.0, mu)
    np.testing.assert_allclose(atoms[:, i_odi * model.n_ficvf + i_ficvf], direct, atol=2e-4)
    assert model.dictionary.shape == (len(b), model.n_odi * model.n_ficvf)


# --- per-voxel fit -----------------------------------------------------------

CASES = [  # ficvf, ODI, fiso
    (0.60, 0.15, 0.05),
    (0.40, 0.40, 0.10),
    (0.70, 0.10, 0.00),
    (0.30, 0.30, 0.60),
    (0.50, 0.25, 0.20),
]


@pytest.mark.parametrize(("ficvf", "odi", "fiso"), CASES)
def test_noiseless_voxel_recovers_all_three_fractions(model, protocol, ficvf, odi, fiso):
    b, _ = protocol
    mu = _directions(1, int(1000 * ficvf + 100 * odi))[0]
    s = 800.0 * model.predict(ficvf, odi, fiso, mu)
    direction = nm._principal_directions(s[None], b, model.b_vecs)[0]
    assert abs(direction @ mu) > 0.999
    fit = nm._fit_noddi_pixel(s, model, direction)
    np.testing.assert_allclose(fit, (ficvf, odi, fiso), atol=0.015)


def test_white_matter_free_water_is_not_saturated(model):
    """Regression: the old estimate read all b >= 1500 signal as free water (fiso 0.95)."""
    mu = np.array([1.0, 0.0, 0.0])
    s = 1000.0 * model.predict(0.65, 0.12, 0.0, mu)
    ficvf, odi, fiso = nm._fit_noddi_pixel(s, model, mu)
    assert fiso < 0.02
    assert ficvf == pytest.approx(0.65, abs=0.02)


def test_pure_free_water_is_fiso_one(model):
    s = 1000.0 * model.predict(0.5, 0.5, 1.0, np.array([0.0, 0.0, 1.0]))
    assert nm._fit_noddi_pixel(s, model, np.array([0.0, 0.0, 1.0]))[2] == pytest.approx(
        1.0, abs=1e-3
    )


def test_voxel_without_signal_is_zero(model, protocol):
    b, _ = protocol
    assert nm._fit_noddi_pixel(np.zeros(len(b)), model, np.array([1.0, 0, 0])) == (0.0, 0.0, 0.0)


# --- whole volume ------------------------------------------------------------


def test_calculate_noddi_recovers_two_tissues(tmp_path, model, protocol):
    """White matter along y and dispersed grey matter, low noise, through the public API."""
    b, g = protocol
    shape = (6, 4, 2)
    wm = np.zeros(shape, bool)
    wm[:3] = True
    truth = {True: (0.65, 0.15, 0.05), False: (0.35, 0.55, 0.15)}
    fibre = {True: np.array([0.0, 1.0, 0.0]), False: np.array([1.0, 1.0, 0.0]) / np.sqrt(2)}
    rng = np.random.default_rng(3)
    img = np.zeros(shape + (len(b),))
    for region in (True, False):
        img[wm == region] = 1000.0 * model.predict(*truth[region], fibre[region])
    img += 2.0 * rng.standard_normal(img.shape)  # SNR 500 at b = 0
    path = tmp_path / "dwi.nii.gz"
    ants.from_numpy(img.astype(np.float32)).to_file(str(path))

    out = calculate_noddi(str(path), b, g, model=model, outdir=str(tmp_path / "o"), verbose=False)
    for region in (True, False):
        sel = wm == region
        got = [np.median(out[k][sel]) for k in ("ficvf", "ODI", "fiso")]
        np.testing.assert_allclose(got, truth[region], atol=0.05)
        assert np.all(np.abs(out["fibre_dir"][sel] @ fibre[region]) > 0.99)
