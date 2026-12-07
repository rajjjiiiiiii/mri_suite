"""Noise estimation and denoising, checked against synthetic data with known σ."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import binary_erosion

from mri_suite.core.io import image_geometry, load_image, save_nifti
from mri_suite.preprocessing.denoising import (
    background_mask,
    denoise_mppca,
    denoise_nlmeans,
    estimate_noise_sigma,
)

SHAPE = (40, 40, 12)
B_VALUES = np.repeat([0, 500, 1000, 2000], [3, 7, 7, 7]).astype(float)


def _phantom():
    """Low-rank DWI series in a cylinder ('head') surrounded by air."""
    x, y, _ = np.meshgrid(*(np.linspace(-1, 1, s) for s in SHAPE), indexing="ij")
    head = (x**2 + y**2) < 0.7**2
    adc = np.where((x**2 + y**2) < 0.35**2, 0.7e-3, 1.0e-3) + 0.3e-3 * (x > 0.2)
    s0 = np.where(head, 1000.0 + 200 * y, 0.0)
    return head, s0[..., None] * np.exp(-B_VALUES * adc[..., None])


def _magnitude(truth, sigma, seed):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, truth.shape) + 1j * rng.normal(0, sigma, truth.shape)
    return np.abs(truth + noise)


@pytest.fixture(scope="module")
def phantom():
    return _phantom()


@pytest.mark.parametrize("sigma", [5.0, 20.0])
def test_background_sigma_is_rayleigh_corrected(phantom, sigma):
    head, truth = phantom
    noisy = _magnitude(truth, sigma, seed=1)
    est = estimate_noise_sigma(noisy)
    assert est == pytest.approx(sigma, rel=0.03)
    # the raw background SD (what the old estimators returned) is ~0.655 σ
    raw = noisy[..., 0][background_mask(noisy)].std()
    assert raw == pytest.approx(0.655 * sigma, rel=0.05)


def test_background_mask_finds_air(phantom):
    head, truth = phantom
    bg = background_mask(_magnitude(truth, 10.0, seed=2))
    assert not (bg & head).any()
    assert bg.sum() > 0.95 * (~head).sum()


def test_zero_filled_voxels_are_not_background(phantom):
    head, truth = phantom
    noisy = _magnitude(truth, 10.0, seed=3)
    noisy[:5] = 0.0  # zero-filled band outside the reconstructed FOV
    assert estimate_noise_sigma(noisy) == pytest.approx(10.0, rel=0.03)


def test_difference_method(phantom):
    head, truth = phantom
    a = _magnitude(truth, 15.0, seed=4)
    b = _magnitude(truth, 15.0, seed=5)
    est = estimate_noise_sigma(a, "difference", mask=head, second_image=b)
    assert est == pytest.approx(15.0, rel=0.03)


def test_estimate_noise_sigma_errors(phantom):
    _, truth = phantom
    noisy = _magnitude(truth, 10.0, seed=6)
    with pytest.raises(ValueError, match="second_image"):
        estimate_noise_sigma(noisy, "difference")
    with pytest.raises(ValueError, match="Unknown method"):
        estimate_noise_sigma(noisy, "mad")
    with pytest.raises(ValueError, match="Too few background"):
        estimate_noise_sigma(noisy, mask=np.zeros(SHAPE, bool))
    tissue = 500 + np.random.default_rng(17).normal(0, 5, (20, 20, 5))
    with pytest.raises(ValueError, match="No Rayleigh"):
        estimate_noise_sigma(tissue)


@pytest.mark.parametrize("sigma", [10.0, 30.0])
def test_mppca_recovers_sigma_and_reduces_error(phantom, sigma):
    head, truth = phantom
    noisy = _magnitude(truth, sigma, seed=7)
    out = denoise_mppca(noisy, mask=head)
    assert np.isfinite(out["denoised"]).all()
    assert np.median(out["sigma_map"][head]) == pytest.approx(sigma, rel=0.06)

    def rmse(a):
        return np.sqrt(np.mean((a - truth)[head] ** 2))

    assert rmse(out["denoised"]) < rmse(noisy) / 3
    # a low-rank phantom keeps only a couple of components
    assert np.median(out["n_components"][head]) <= 3


def test_mppca_leaves_voxels_outside_mask(phantom):
    head, truth = phantom
    noisy = _magnitude(truth, 10.0, seed=8).astype(np.float32)
    mask = np.zeros(SHAPE, bool)
    mask[15:25, 15:25, 4:8] = True
    out = denoise_mppca(noisy, mask=mask)
    far = np.ones(SHAPE, bool)
    far[11:29, 11:29, :] = False  # patches centred within 2 voxels of the mask reach 4 voxels out
    np.testing.assert_array_equal(out["denoised"][far], noisy[far])
    assert (out["sigma_map"][far] == 0).all()


def test_mppca_noise_free_signal_is_unchanged(phantom):
    _, truth = phantom
    out = denoise_mppca(truth)
    np.testing.assert_allclose(out["denoised"], truth, atol=1e-2 * truth.max())


def test_mppca_raises_patch_for_many_volumes():
    rng = np.random.default_rng(9)
    data = rng.normal(100, 5, (12, 12, 12, 130))
    out = denoise_mppca(data, patch_radius=1)  # 27 voxels < 130 volumes -> r = 3
    assert out["denoised"].shape == data.shape


def test_mppca_input_checks():
    with pytest.raises(ValueError, match="4-D"):
        denoise_mppca(np.zeros((10, 10, 10)))
    with pytest.raises(ValueError, match="smaller than"):
        denoise_mppca(np.zeros((4, 40, 40, 6)))


def test_mppca_writes_maps_in_input_geometry(phantom, tmp_path):
    head, truth = phantom
    src = save_nifti(
        _magnitude(truth, 10.0, seed=10),
        tmp_path / "dwi.nii.gz",
        spacing=(2.0, 2.0, 3.0),
        provenance=False,
    )
    out = denoise_mppca(str(src), outdir=tmp_path / "out", mask=head)
    for key in ("denoised_path", "sigma_path"):
        assert image_geometry(out[key]).spacing == image_geometry(src).spacing
    assert load_image(out["sigma_path"]).shape == SHAPE
    np.testing.assert_allclose(load_image(out["denoised_path"]), out["denoised"], rtol=1e-6)


def test_nlmeans_reduces_noise_inside_tissue(phantom, tmp_path):
    head, _ = phantom
    vol = np.where(head, 600.0, 0.0)  # NLM blurs sharp edges; measure away from them
    noisy = _magnitude(vol, 10.0, seed=11)
    inner = binary_erosion(head, iterations=3)
    out = denoise_nlmeans(noisy)
    assert out["denoised"].shape == vol.shape
    resid = out["denoised"][inner] - vol[inner]
    assert np.std(resid) < np.std(noisy[inner] - vol[inner]) / 1.5
    assert abs(np.mean(resid)) < 0.01 * vol[inner].mean()

    src = save_nifti(noisy, tmp_path / "t1.nii.gz", provenance=False)
    out = denoise_nlmeans(str(src), outdir=tmp_path)
    assert load_image(out["denoised_path"]).shape == vol.shape


def test_nlmeans_4d_and_errors(phantom):
    _, truth = phantom
    out = denoise_nlmeans(_magnitude(truth[..., :2], 10.0, seed=12))
    assert out["denoised"].shape == SHAPE + (2,)
    with pytest.raises(ValueError, match="noise_model"):
        denoise_nlmeans(truth[..., 0], noise_model="Poisson")
    with pytest.raises(ValueError, match="file path"):
        denoise_nlmeans(truth[..., 0], outdir="x")


# --- wiring into existing functions ---------------------------------------


def test_pdff_estimate_noise_sigma_is_rayleigh_corrected(phantom):
    from mri_suite.mapping.body.pdff_mapping import estimate_noise_sigma as pdff_sigma

    head, truth = phantom
    noisy = _magnitude(truth[..., :6], 12.0, seed=13)  # treat as 6 echoes
    assert pdff_sigma(noisy) == pytest.approx(12.0, rel=0.03)
    assert pdff_sigma(noisy, background_mask=~head) == pytest.approx(12.0, rel=0.03)


def test_pdff_estimate_noise_sigma_warns_without_background(phantom):
    from mri_suite.mapping.body.pdff_mapping import estimate_noise_sigma as pdff_sigma

    tissue = np.full((20, 20, 5), 500.0) + np.random.default_rng(14).normal(0, 5, (20, 20, 5))
    with pytest.warns(UserWarning, match="No background"):
        assert pdff_sigma(tissue) > 0


def test_rician_correction_auto_and_sigma_map(phantom, tmp_path):
    from mri_suite.preprocessing.corrections_mri import correct_rician_bias

    head, truth = phantom
    noisy = _magnitude(truth, 20.0, seed=15)
    src = save_nifti(noisy, tmp_path / "dwi.nii.gz", provenance=False)

    auto = correct_rician_bias(str(src), outdir=str(tmp_path / "auto"))
    assert auto["sigma_used"] == pytest.approx(20.0, rel=0.03)

    sigma_map = np.where(head, 20.0, 0.0)
    out = correct_rician_bias(
        str(src), sigma=sigma_map, outdir=str(tmp_path / "map"), method="moments"
    )
    assert out["sigma_used"] == pytest.approx(20.0)
    corrected = load_image(out["corrected_image"])
    # moments: sqrt(M^2 - 2σ^2) removes the Rician bias of E[M^2] at low SNR
    low = head[..., None] & (truth < 120)  # SNR < 6
    assert (
        abs(np.mean(corrected[low] ** 2 - truth[low] ** 2))
        < abs(np.mean(noisy[low] ** 2 - truth[low] ** 2)) / 5
    )
    np.testing.assert_array_equal(corrected[~head], noisy[~head].astype(np.float32))

    with pytest.raises(ValueError, match="sigma map shape"):
        correct_rician_bias(str(src), sigma=np.ones((3, 3, 3)), outdir=str(tmp_path))


def test_preprocess_dwi_runs_mppca_first(phantom, tmp_path):
    from mri_suite.preprocessing.corrections_mri import preprocess_dwi

    head, truth = phantom
    src = save_nifti(_magnitude(truth, 20.0, seed=16), tmp_path / "dwi.nii.gz", provenance=False)
    out = preprocess_dwi(
        str(src),
        "unused.bval",
        "unused.bvec",
        str(tmp_path / "pre"),
        run_denoise=True,
        run_gibbs=False,
        run_n4=False,
        run_b0=False,
        run_eddy=False,
    )
    assert set(out["intermediate_files"]) == {"denoise", "noise_sigma", "rician"}
    sigma = load_image(out["intermediate_files"]["noise_sigma"])
    assert np.median(sigma[head]) == pytest.approx(20.0, rel=0.06)
    final = load_image(out["final_dwi"])
    assert np.sqrt(np.mean((final - truth)[head] ** 2)) < 20.0 / 2


# --- Rician noise floor -----------------------------------------------------


def _rician(a, sigma, shape, seed):
    rng = np.random.default_rng(seed)
    return np.abs(a + rng.normal(0, sigma, shape) + 1j * rng.normal(0, sigma, shape))


@pytest.mark.parametrize("snr", [2.0, 5.0, 20.0])
def test_gudbjartsson_is_unbiased_on_raw_samples(snr):
    from mri_suite.preprocessing.denoising import rician_bias_correct

    m = _rician(snr, 1.0, 200_000, seed=20)
    assert rician_bias_correct(m, 1.0).mean() == pytest.approx(snr, abs=0.05)
    assert m.mean() - snr > 0.4 / snr  # the uncorrected floor (≈ σ²/2A) is real


@pytest.mark.parametrize("snr", [0.5, 1.0, 2.0, 5.0])
def test_koay_is_nearly_unbiased_on_averaged_magnitudes(snr):
    from mri_suite.preprocessing.denoising import rician_bias_correct

    mbar = _rician(snr, 1.0, (20_000, 16), seed=21).mean(axis=1)  # ≈ E[M]
    # residual at SNR ≤ 1 (≈ −0.05) comes from inverting a curved E[M] on noisy input
    assert rician_bias_correct(mbar, 1.0, "koay").mean() == pytest.approx(snr, abs=0.07)
    # Gudbjartsson leaves a floor on such input at low SNR
    if snr <= 1.0:
        assert rician_bias_correct(mbar, 1.0).mean() - snr > 0.15


def test_moments_is_unbiased_for_mean_square():
    from mri_suite.preprocessing.denoising import rician_bias_correct

    m = _rician(3.0, 1.0, 200_000, seed=22)
    out = rician_bias_correct(m, 1.0, "moments")
    assert np.mean(m**2 - 2.0) == pytest.approx(9.0, abs=0.05)
    assert out.mean() < 3.0  # per voxel it over-corrects


def test_rician_bias_correct_maps_and_errors():
    from mri_suite.preprocessing.denoising import rician_bias_correct

    m = np.full((4, 4, 2), 10.0)
    s = np.ones((4, 4, 2))
    s[0] = 0.0  # zero σ leaves the value unchanged
    out = rician_bias_correct(m, s, "koay")
    np.testing.assert_allclose(out[0], 10.0)
    assert (out[1:] < 10.0).all()
    assert rician_bias_correct(np.array([1000.0]), 1.0, "koay")[0] == pytest.approx(
        np.sqrt(1000.0**2 - 1.0), rel=1e-6
    )  # beyond the table: high-SNR limit
    with pytest.raises(ValueError, match="Unknown method"):
        rician_bias_correct(m, 1.0, "vst")


def test_correct_rician_bias_vst_alias_is_gudbjartsson(phantom, tmp_path):
    from mri_suite.preprocessing.corrections_mri import correct_rician_bias

    _, truth = phantom
    src = save_nifti(_magnitude(truth, 20.0, seed=23), tmp_path / "dwi.nii.gz", provenance=False)
    new = correct_rician_bias(str(src), sigma=20.0, outdir=str(tmp_path / "a"))
    assert new["method"] == "gudbjartsson"
    with pytest.warns(DeprecationWarning, match="gudbjartsson"):
        old = correct_rician_bias(str(src), sigma=20.0, outdir=str(tmp_path / "b"), method="vst")
    np.testing.assert_array_equal(
        load_image(old["corrected_image"]), load_image(new["corrected_image"])
    )


def test_preprocess_dwi_rician_sigma_option(phantom, tmp_path):
    import json

    from mri_suite.preprocessing.corrections_mri import preprocess_dwi

    _, truth = phantom
    src = save_nifti(_magnitude(truth, 20.0, seed=24), tmp_path / "dwi.nii.gz", provenance=False)
    off = dict(run_gibbs=False, run_n4=False, run_b0=False, run_eddy=False)
    out = preprocess_dwi(
        str(src),
        "x.bval",
        "x.bvec",
        str(tmp_path / "auto"),
        run_denoise=True,
        rician_sigma="auto",
        **off,
    )
    side = json.loads(
        Path(out["intermediate_files"]["rician"].replace(".nii.gz", ".json")).read_text()
    )
    assert side["RicianCorrection"] == "koay"
    assert side["NoiseSigma"] == pytest.approx(20.0, rel=0.03)
    with pytest.raises(ValueError, match="rician_sigma"):
        preprocess_dwi(
            str(src),
            "x.bval",
            "x.bvec",
            str(tmp_path / "bad"),
            run_denoise=True,
            rician_sigma="median",
            **off,
        )


# --- PDFF: noise floor corrected on the echoes --------------------------------


def _fat_echoes(pdff, sigma, n=300, seed=25):
    from mri_suite.mapping.body import pdff_mapping as P

    te = np.array([2.30, 3.45, 4.60, 5.75, 6.90, 8.05])
    psi = P._fat_phasor(te / 1000, P.FAT_PEAKS_7, 3.0)
    s = (100 * (1 - pdff) + 100 * pdff * psi) * np.exp(-50 * te / 1000)
    return te, _rician(s, sigma, (n, 1, 1, 6), seed)


def test_pdff_noise_sigma_reduces_magnitude_fit_bias():
    from mri_suite.mapping.body.pdff_mapping import fit_pdff_magnitude_multipeak

    te, mag = _fat_echoes(0.5, sigma=12.5)  # SNR 8
    raw = fit_pdff_magnitude_multipeak(mag, te, n_jobs=1)
    fixed = fit_pdff_magnitude_multipeak(mag, te, n_jobs=1, noise_sigma=12.5)
    bias_raw = np.nanmean(raw.pdff_map) - 0.5
    bias_fixed = np.nanmean(fixed.pdff_map) - 0.5
    assert bias_raw < -0.03
    assert abs(bias_fixed) < abs(bias_raw) / 3
    assert fixed.noise_corrected and not raw.noise_corrected
    assert fixed.meta["noise_sigma"] == 12.5


@pytest.mark.parametrize("fit_name", ["fit_pdff_3point", "fit_pdff_multiecho"])
def test_pdff_noise_sigma_on_closed_form_fits(fit_name):
    from mri_suite.mapping.body import pdff_mapping as P

    te, mag = _fat_echoes(0.3, sigma=12.5)
    fit = getattr(P, fit_name)
    raw, fixed = fit(mag, te), fit(mag, te, noise_sigma=12.5)
    assert abs(np.nanmean(fixed.pdff_map) - 0.3) <= abs(np.nanmean(raw.pdff_map) - 0.3)
    assert fixed.noise_corrected


def test_correct_noise_bias_is_deprecated():
    from mri_suite.mapping.body.pdff_mapping import correct_noise_bias, fit_pdff_multiecho

    te, mag = _fat_echoes(0.1, sigma=5.0, n=20)
    with pytest.warns(DeprecationWarning, match="noise_sigma="):
        out = correct_noise_bias(fit_pdff_multiecho(mag, te), sigma=5.0)
    assert out.noise_corrected
