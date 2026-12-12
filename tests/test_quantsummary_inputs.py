"""
QuantSummary.add_*() must accept the real outputs of the modules they
summarise (dicts and result dataclasses), keep accepting the legacy
hand-built dicts keyed by column name, and never record nothing silently.

Each test calls the real producing function(s) on small synthetic inputs,
passes the output straight in, and compares the recorded ROI statistics
with an independent numpy computation.
"""

import json
import warnings

import numpy as np
import pytest

from mri_suite.clinical.study_summary import UNITS, QuantSummary

SHAPE = (4, 4, 2)


def _roi_mean(arr, mask=None):
    """Reference ROI mean: finite, non-zero voxels inside the mask."""
    a = np.asarray(arr, dtype=float)
    vals = a[np.asarray(mask, bool)] if mask is not None else a.ravel()
    vals = vals[np.isfinite(vals) & (vals != 0)]
    return float(vals.mean())


def _half_mask(shape=SHAPE):
    m = np.zeros(shape, dtype=bool)
    m[: shape[0] // 2] = True
    return m


def _row(qs):
    assert len(qs) == 1
    return qs.rows[0]


def _nifti(arr, tmp_path, name):
    import ants

    path = str(tmp_path / name)
    ants.from_numpy(np.asarray(arr, np.float32)).to_file(path)
    (tmp_path / f"{name.split('.')[0]}.json").write_text(
        json.dumps(
            {"SeriesInstanceUID": "1.2.3", "SOPInstanceUID": "1.2.4", "SeriesDescription": "TEST"}
        )
    )
    return path


# ============================================================================
# Liver / PDFF
# ============================================================================


class TestAddLiver:
    @staticmethod
    def _mge(rng):
        te = np.array([1.2, 2.4, 3.6, 4.8, 6.0, 7.2])
        r2 = rng.uniform(40, 200, SHAPE)
        vol = 1000.0 * np.exp(-np.outer(r2.ravel(), te / 1000.0)).reshape(*SHAPE, te.size)
        return vol.astype(np.float32), te

    def test_real_fit_r2star_estimate_lic(self):
        from mri_suite.mapping.body.liver_mapping import estimate_lic, fit_r2star

        vol, te = self._mge(np.random.default_rng(0))
        r2 = fit_r2star(vol, te, outdir="")
        lic = estimate_lic(r2["r2star_map"], field_T=1.5)
        roi = _half_mask()

        qs = QuantSummary()
        qs.add_liver({**r2, **lic}, roi_mask=roi, subject_id="s")
        row = _row(qs)
        assert row["r2star_mean"] == pytest.approx(_roi_mean(r2["r2star_map"], roi))
        assert row["lic_mean"] == pytest.approx(_roi_mean(lic["lic_map"], roi))
        assert row["r2star_units"] == "1/s"
        assert "pdff_mean" not in row

    def test_real_compute_pdff_dixon(self):
        from mri_suite.mapping.body.liver_mapping import compute_pdff_dixon

        rng = np.random.default_rng(1)
        ip = rng.uniform(800, 1200, SHAPE)
        op = ip * rng.uniform(0.5, 0.9, SHAPE)
        vol = np.stack([ip, op, ip], axis=-1).astype(np.float32)
        out = compute_pdff_dixon(vol, [2.30, 3.45, 4.60], b0_T=3.0, outdir="")

        qs = QuantSummary()
        with warnings.catch_warnings():
            # 3-point Dixon leaves r2star_map at 0, which is reported as NaN
            warnings.simplefilter("ignore", UserWarning)
            qs.add_liver(out, subject_id="s")
        row = _row(qs)
        assert row["pdff_mean"] == pytest.approx(_roi_mean(out["pdff_map"]))
        assert row["pdff_units"] == "fraction"
        assert "r2star_mean" in row  # compute_pdff_dixon returns r2star_map

    def test_liver_result_dataclass_and_grades(self):
        from mri_suite.mapping.body.liver_mapping import LiverResult

        rng = np.random.default_rng(2)
        res = LiverResult(
            r2star_map=rng.uniform(30, 90, SHAPE),
            t2star_map=rng.uniform(10, 30, SHAPE),
            lic_map=rng.uniform(0.5, 3, SHAPE),
            pdff_map=rng.uniform(0.01, 0.3, SHAPE),
            steatosis_grade=1,
            iron_grade=2,
        )
        qs = QuantSummary()
        qs.add_liver(res, subject_id="s", extra_cols={"iron_grade": 9})
        row = _row(qs)
        for col, arr in [("r2star", res.r2star_map), ("lic", res.lic_map), ("pdff", res.pdff_map)]:
            assert row[f"{col}_mean"] == pytest.approx(_roi_mean(arr))
        assert row["steatosis_grade"] == 1
        assert row["iron_grade"] == 9  # caller-supplied value wins

    def test_pdff_result_dataclass(self):
        from mri_suite.mapping.body.pdff_mapping import fit_pdff_multiecho

        vol, te = self._mge(np.random.default_rng(3))
        res = fit_pdff_multiecho(vol, te)
        qs = QuantSummary()
        qs.add_liver(res, subject_id="s")
        row = _row(qs)
        assert row["pdff_mean"] == pytest.approx(_roi_mean(res.pdff_map))
        assert row["r2star_mean"] == pytest.approx(_roi_mean(res.r2star_map))

    def test_legacy_keys(self):
        r2 = np.full(SHAPE, 50.0)
        qs = QuantSummary()
        qs.add_liver({"r2star": r2, "lic": r2 / 10, "pdff": r2 / 500}, subject_id="s")
        row = _row(qs)
        assert row["r2star_mean"] == pytest.approx(50.0)
        assert row["lic_mean"] == pytest.approx(5.0)
        assert row["pdff_mean"] == pytest.approx(0.1)

    def test_nothing_found_raises(self):
        qs = QuantSummary()
        with pytest.raises(ValueError, match=r"r2star_map.*|keys present"):
            qs.add_liver({"R2star": np.ones(SHAPE)}, subject_id="s")
        assert len(qs) == 0

    def test_error_lists_present_and_expected_keys(self):
        qs = QuantSummary()
        with pytest.raises(ValueError) as exc:
            qs.add_liver({"R2star": np.ones(SHAPE)}, subject_id="s")
        msg = str(exc.value)
        assert "'R2star'" in msg and "r2star_map" in msg and "lic_map" in msg

    def test_non_array_value_warns(self):
        qs = QuantSummary()
        with pytest.warns(UserWarning, match="lic_map"):
            qs.add_liver({"r2star_map": np.ones(SHAPE), "lic_map": [1, 2]}, subject_id="s")
        assert "lic_mean" not in _row(qs)

    def test_shape_mismatch_raises(self):
        qs = QuantSummary()
        with pytest.raises(ValueError, match="shape"):
            qs.add_liver(
                {"r2star_map": np.ones(SHAPE)}, roi_mask=np.ones((4, 4, 3), bool), subject_id="s"
            )


class TestAddPdff:
    def test_real_fit_with_ci_and_crlb(self):
        from mri_suite.mapping.body.pdff_mapping import (
            compute_crlb_maps,
            fit_pdff_multiecho,
        )

        rng = np.random.default_rng(4)
        te = np.array([1.2, 2.4, 3.6, 4.8, 6.0, 7.2])
        vol = (
            (1000 * np.exp(-np.outer(rng.uniform(40, 80, 32), te / 1000)))
            .reshape(*SHAPE, te.size)
            .astype(np.float32)
        )
        res = fit_pdff_multiecho(vol, te)
        crlb = compute_crlb_maps(res.r2star_map, te)
        qs = QuantSummary()
        qs.add_pdff(res, subject_id="s")
        qs.add_pdff(
            {
                **res.as_dict(),
                **crlb,
                "pdff_ci_lower": res.pdff_map * 0.9,
                "pdff_ci_upper": res.pdff_map * 1.1,
            },
            subject_id="s",
        )
        r0, r1 = qs.rows
        assert r0["pdff_map_mean"] == pytest.approx(_roi_mean(res.pdff_map))
        assert "pdff_method" in r0
        assert r1["r2star_crlb_mean"] == pytest.approx(_roi_mean(crlb["r2star_crlb"]))
        assert r1["pdff_ci_width_mean"] == pytest.approx(
            _roi_mean(res.pdff_map * 1.1 - res.pdff_map * 0.9)
        )

    def test_nothing_found_raises(self):
        with pytest.raises(ValueError):
            QuantSummary().add_pdff({"pdff": np.ones(SHAPE)}, subject_id="s")


# ============================================================================
# Cardiac
# ============================================================================


class TestAddCardiac:
    def test_real_molli_t2star_ecv(self):
        from mri_suite.mapping.body.cardiac_mapping import (
            compute_ecv,
            fit_molli_t1,
            fit_t2star,
        )

        rng = np.random.default_rng(5)
        ti = np.array([100.0, 180.0, 300.0, 500.0, 800.0, 1200.0, 2000.0])
        t1s = rng.uniform(1000, 1200, SHAPE) / 0.9  # T1* for T1 = 1000-1200 ms
        molli = (1000 - 1900 * np.exp(-ti / t1s[..., None])).astype(np.float32)
        te = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
        mge = (1000 * np.exp(-te / rng.uniform(25, 40, SHAPE)[..., None])).astype(np.float32)

        t1 = fit_molli_t1(molli, ti, outdir="", n_jobs=1)
        t2s = fit_t2star(mge, te, outdir="")
        ecv = compute_ecv(
            np.full(SHAPE, 1200.0),
            np.full(SHAPE, 450.0),
            np.full(SHAPE, 1800.0),
            np.full(SHAPE, 300.0),
        )
        roi = _half_mask()

        qs = QuantSummary()
        qs.add_cardiac({**t1, **t2s, **ecv}, roi_mask=roi, subject_id="s")
        row = _row(qs)
        assert row["t1_native_mean"] == pytest.approx(_roi_mean(t1["t1_map"], roi))
        assert row["t2star_cardiac_mean"] == pytest.approx(_roi_mean(t2s["t2star_map"], roi))
        assert row["r2star_cardiac_mean"] == pytest.approx(_roi_mean(t2s["r2star_map"], roi))
        assert row["ecv_mean"] == pytest.approx(_roi_mean(ecv["ecv_map"], roi))
        assert row["ecv_units"] == "fraction"
        assert row["t1_method"] == "MOLLI"
        assert "t1_post_mean" not in row

        qs.add_cardiac(t1, subject_id="s", t1_contrast="post")
        assert qs.rows[1]["t1_post_mean"] == pytest.approx(_roi_mean(t1["t1_map"]))
        assert "t1_native_mean" not in qs.rows[1]

    def test_cardiac_result_dataclass(self):
        from mri_suite.mapping.body.cardiac_mapping import CardiacResult

        rng = np.random.default_rng(6)
        res = CardiacResult(
            t1_map=rng.uniform(900, 1100, SHAPE),
            t2star_map=rng.uniform(20, 40, SHAPE),
            ecv_map=rng.uniform(0.2, 0.3, SHAPE),
            method="ShMOLLI",
        )
        qs = QuantSummary()
        qs.add_cardiac(res, subject_id="s")
        row = _row(qs)
        assert row["t1_native_mean"] == pytest.approx(_roi_mean(res.t1_map))
        assert row["t2star_cardiac_mean"] == pytest.approx(_roi_mean(res.t2star_map))
        assert row["ecv_mean"] == pytest.approx(_roi_mean(res.ecv_map))
        assert row["t1_method"] == "ShMOLLI"

    def test_legacy_keys(self):
        qs = QuantSummary()
        qs.add_cardiac(
            {
                "t1_native": np.full(SHAPE, 1000.0),
                "t1_post": np.full(SHAPE, 450.0),
                "t2star": np.full(SHAPE, 30.0),
                "ecv": np.full(SHAPE, 0.25),
            },
            subject_id="s",
        )
        row = _row(qs)
        assert row["t1_native_mean"] == pytest.approx(1000.0)
        assert row["t1_post_mean"] == pytest.approx(450.0)
        assert row["t2star_cardiac_mean"] == pytest.approx(30.0)
        assert row["ecv_mean"] == pytest.approx(0.25)

    def test_bad_t1_contrast_and_nothing_found(self):
        qs = QuantSummary()
        with pytest.raises(ValueError, match="t1_contrast"):
            qs.add_cardiac({"t1_map": np.ones(SHAPE)}, subject_id="s", t1_contrast="pre")
        with pytest.raises(ValueError, match="keys present"):
            qs.add_cardiac({"A_map": np.ones(SHAPE)}, subject_id="s")


# ============================================================================
# CEST
# ============================================================================


class TestAddCest:
    OFFS = np.linspace(-6, 6, 25)

    def _series(self, rng):
        # Water Lorentzian plus an amide dip at +3.5 ppm, slightly B0-shifted
        shift = rng.uniform(-0.2, 0.2, SHAPE)[..., None]
        w = self.OFFS - shift
        z = 1 - 0.8 * 0.75**2 / (w**2 + 0.75**2) - 0.05 * 0.5**2 / ((w - 3.5) ** 2 + 0.5**2)
        s0 = np.full(SHAPE, 1000.0, np.float32)
        return (z * s0[..., None]).astype(np.float32), s0

    def test_real_pipeline_scaled_to_percent(self, tmp_path):
        from mri_suite.mapping.exchange.cest_mapping import (
            compute_apt_weighted,
            compute_mtr_asym,
            compute_zspectrum,
            correct_b0_wassr,
        )

        series, s0 = self._series(np.random.default_rng(7))
        z = compute_zspectrum(series, s0, self.OFFS, outdir=str(tmp_path))
        b0 = correct_b0_wassr(z["z_spectrum"], self.OFFS)
        mtr = compute_mtr_asym(b0["z_corrected"], self.OFFS)
        aptw = compute_apt_weighted(b0["z_corrected"], self.OFFS)
        roi = _half_mask()

        qs = QuantSummary()
        qs.add_cest({**b0, **mtr}, roi_mask=roi, subject_id="s")
        qs.add_cest(aptw, roi_mask=roi, subject_id="s")
        r0, r1 = qs.rows
        assert r0["mtr_asym_mean"] == pytest.approx(
            100 * _roi_mean(mtr["mtr_asym_map"], roi), rel=1e-5
        )
        assert r0["apt_weighted_mean"] == pytest.approx(
            100 * _roi_mean(mtr["apt_map"], roi), rel=1e-5
        )
        assert r0["wassr_b0_mean"] == pytest.approx(_roi_mean(b0["b0_shift_ppm"], roi))
        assert r0["mtr_asym_units"] == "%"
        assert r1["apt_weighted_mean"] == pytest.approx(
            100 * _roi_mean(aptw["aptw_map"], roi), rel=1e-5
        )

    def test_cest_result_with_lorentzian_noe(self):
        from mri_suite.mapping.exchange.cest_mapping import CESTResult

        rng = np.random.default_rng(8)
        mtr = rng.uniform(0.01, 0.05, SHAPE).astype(np.float32)
        noe = rng.uniform(0.02, 0.08, SHAPE).astype(np.float32)
        res = CESTResult(
            z_spectrum=np.ones((*SHAPE, 5)),
            z_corrected=np.ones((*SHAPE, 5)),
            b0_shift_ppm=rng.uniform(-0.1, 0.1, SHAPE),
            mtr_asym_map=mtr,
            apt_map=mtr.copy(),
            lorentzian_fits={"amplitude_noe": noe},
        )
        qs = QuantSummary()
        qs.add_cest(res, subject_id="s")
        row = _row(qs)
        assert row["mtr_asym_mean"] == pytest.approx(100 * _roi_mean(mtr), rel=1e-5)
        assert row["noe_map_mean"] == pytest.approx(100 * _roi_mean(noe), rel=1e-5)
        assert row["wassr_b0_mean"] == pytest.approx(_roi_mean(res.b0_shift_ppm))

    def test_legacy_percent_keys_not_rescaled(self):
        qs = QuantSummary()
        qs.add_cest(
            {
                "mtr_asym": np.full(SHAPE, 3.0),
                "apt_weighted": np.full(SHAPE, 2.5),
                "noe_map": np.full(SHAPE, 4.0),
                "wassr_b0": np.full(SHAPE, 0.1),
            },
            subject_id="s",
        )
        row = _row(qs)
        assert row["mtr_asym_mean"] == pytest.approx(3.0)
        assert row["apt_weighted_mean"] == pytest.approx(2.5)
        assert row["noe_map_mean"] == pytest.approx(4.0)
        assert row["wassr_b0_mean"] == pytest.approx(0.1)

    def test_nothing_found_raises(self):
        with pytest.raises(ValueError, match="mtr_asym_map"):
            QuantSummary().add_cest({"z_spectrum": np.ones((*SHAPE, 3))}, subject_id="s")


# ============================================================================
# Longitudinal
# ============================================================================


class TestAddLongitudinal:
    def _pair(self):
        rng = np.random.default_rng(9)
        bl = rng.uniform(800, 1200, SHAPE)
        return bl, bl * rng.uniform(0.9, 1.1, SHAPE)

    def test_real_change_maps(self):
        from mri_suite.analysis.longitudinal import (
            compute_annualised_rate,
            compute_jacobian_determinant,
            compute_percent_change,
            compute_zscore_change,
        )

        bl, fu = self._pair()
        pct = compute_percent_change(bl, fu)
        ann = compute_annualised_rate(bl, fu, interval_days=200)
        z = compute_zscore_change(pct["pct_change"], np.zeros(SHAPE), np.full(SHAPE, 3.0))
        warp = np.random.default_rng(10).normal(0, 0.05, (*SHAPE, 3))
        jac = compute_jacobian_determinant(warp)
        roi = _half_mask()

        qs = QuantSummary()
        qs.add_longitudinal({**pct, **ann, **z, **jac}, roi_mask=roi, subject_id="s")
        row = _row(qs)
        assert row["percent_change_mean"] == pytest.approx(
            _roi_mean(pct["pct_change"], roi), rel=1e-5
        )
        assert row["abs_change_mean"] == pytest.approx(_roi_mean(pct["abs_change"], roi), rel=1e-5)
        assert row["annualised_rate_mean"] == pytest.approx(
            _roi_mean(ann["annual_rate"], roi), rel=1e-5
        )
        assert row["annualised_rate_pct_mean"] == pytest.approx(
            _roi_mean(ann["annual_rate_pct"], roi), rel=1e-5
        )
        assert row["zscore_mean"] == pytest.approx(_roi_mean(z["z_map"], roi), rel=1e-5)
        assert row["jacobian_det_mean"] == pytest.approx(_roi_mean(jac["jacobian"], roi), rel=1e-5)
        assert row["percent_change_units"] == "%"

    def test_longitudinal_result_dataclass(self):
        from mri_suite.analysis.longitudinal import LongitudinalResult

        pct = np.random.default_rng(11).normal(0, 5, SHAPE)
        res = LongitudinalResult(pct_change_map=pct, interval_days=180.0)
        qs = QuantSummary()
        qs.add_longitudinal(res, subject_id="s")
        row = _row(qs)
        assert row["percent_change_mean"] == pytest.approx(_roi_mean(pct))
        assert row["interval_days"] == 180.0
        assert "zscore_mean" not in row

    def test_roi_summary_list_one_row_per_roi(self):
        from mri_suite.analysis.longitudinal import longitudinal_roi_summary

        bl, fu = self._pair()
        rois = {"left": _half_mask(), "right": ~_half_mask()}
        summ = longitudinal_roi_summary(bl, fu, rois, interval_days=365.25)
        qs = QuantSummary()
        qs.add_longitudinal(summ, subject_id="s", session_id="FU")
        assert [r["roi"] for r in qs.rows] == ["left", "right"]
        for row, mask in zip(qs.rows, rois.values(), strict=True):
            b, f = bl[mask].mean(), fu[mask].mean()
            assert row["baseline_mean_mean"] == pytest.approx(b)
            assert row["percent_change_mean"] == pytest.approx((f - b) / abs(b) * 100, rel=1e-6)
            assert row["annualised_rate_mean"] == pytest.approx(f - b, rel=1e-6)
            assert row["percent_change_n_voxels"] == 1

    def test_legacy_keys(self):
        qs = QuantSummary()
        qs.add_longitudinal(
            {
                "percent_change": np.full(SHAPE, 2.0),
                "zscore": np.full(SHAPE, 1.5),
                "annualised_rate": np.full(SHAPE, -3.0),
                "jacobian_det": np.full(SHAPE, 1.1),
            },
            subject_id="s",
        )
        row = _row(qs)
        assert (
            row["percent_change_mean"],
            row["zscore_mean"],
            row["annualised_rate_mean"],
            row["jacobian_det_mean"],
        ) == pytest.approx((2.0, 1.5, -3.0, 1.1))

    def test_nothing_found_raises(self):
        with pytest.raises(ValueError, match="pct_change"):
            QuantSummary().add_longitudinal({"baseline_mean": 1.0}, subject_id="s")


# ============================================================================
# Uncertainty
# ============================================================================


class TestAddUncertainty:
    @staticmethod
    def _fit(x, y):
        return float(np.polyfit(x, y, 1)[0])

    def test_real_voxelwise_bootstrap(self):
        from mri_suite.analysis.uncertainty import voxelwise_bootstrap_ci

        rng = np.random.default_rng(12)
        x = np.arange(6, dtype=float)
        shape = (3, 3, 1)
        series = rng.uniform(1, 2, shape)[..., None] * x + rng.normal(0, 0.1, (*shape, 6))
        mask = np.ones(shape, bool)
        out = voxelwise_bootstrap_ci(self._fit, series, x, mask, n_bootstrap=30)

        qs = QuantSummary()
        qs.add_uncertainty(out, subject_id="s", extra_cols={"parameter": "slope"})
        row = _row(qs)
        for col, key in [
            ("ci_lower", "ci_lower_map"),
            ("ci_upper", "ci_upper_map"),
            ("ci_width", "ci_width_map"),
            ("estimate", "estimate_map"),
        ]:
            assert row[f"{col}_mean"] == pytest.approx(_roi_mean(out[key]), rel=1e-6)
        assert row["parameter"] == "slope"

    def test_real_scalar_bootstrap(self):
        from mri_suite.analysis.uncertainty import bootstrap_parameter_ci

        x = np.arange(8, dtype=float)
        y = 2 * x + np.random.default_rng(13).normal(0, 0.2, 8)
        out = bootstrap_parameter_ci(self._fit, y, x, n_bootstrap=50)
        qs = QuantSummary()
        qs.add_uncertainty(out, subject_id="s")
        row = _row(qs)
        assert row["estimate_mean"] == pytest.approx(out["estimate"])
        assert row["ci_width_mean"] == pytest.approx(out["ci_upper"] - out["ci_lower"])
        assert row["ci_lower_n_voxels"] == 1
        assert row["ci_level"] == out["ci_level"]

    def test_uncertainty_result_dataclass(self):
        from mri_suite.analysis.uncertainty import UncertaintyResult

        rng = np.random.default_rng(14)
        est = rng.uniform(900, 1100, SHAPE)
        res = UncertaintyResult(
            estimate_map=est, ci_lower_map=est - 50, ci_upper_map=est + 70, method="bootstrap"
        )
        qs = QuantSummary()
        qs.add_uncertainty(res, subject_id="s")
        row = _row(qs)
        assert row["ci_width_mean"] == pytest.approx(120.0)
        assert row["ci_lower_mean"] == pytest.approx(_roi_mean(est - 50))
        assert row["uq_method"] == "bootstrap"

    def test_legacy_keys(self):
        qs = QuantSummary()
        qs.add_uncertainty(
            {"ci_lower": np.full(SHAPE, 1.0), "ci_upper": np.full(SHAPE, 3.0)}, subject_id="s"
        )
        assert _row(qs)["ci_width_mean"] == pytest.approx(2.0)

    def test_nothing_found_raises(self):
        with pytest.raises(ValueError, match="ci_lower_map"):
            QuantSummary().add_uncertainty({"lo": np.ones(SHAPE)}, subject_id="s")


# ============================================================================
# Tractography
# ============================================================================


class TestAddTractography:
    def test_real_bundle_statistics(self):
        from mri_suite.analysis.tractography import bundle_statistics

        fa = np.random.default_rng(15).uniform(0.3, 0.7, (10, 10, 10))
        sls = [
            np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 2.0]]),
            np.array([[5.0, 5.0, 5.0], [5.0, 6.0, 5.0]]),
        ]
        stats = bundle_statistics(sls, fa)
        qs = QuantSummary()
        qs.add_tractography(stats, subject_id="s", roi_label="CST")
        row = _row(qs)
        assert row["fa_bundle_mean"] == pytest.approx(stats["mean_fa"])
        assert row["fa_bundle_std"] == pytest.approx(stats["std_fa"])
        assert row["length_mm_mean"] == pytest.approx(stats["mean_length_mm"])
        assert row["length_mm_std"] == pytest.approx(stats["std_length_mm"])
        assert row["n_streamlines_mean"] == 2
        assert row["total_length_mm_mean"] == pytest.approx(stats["total_length_mm"])

    def test_map_path_and_legacy_scalars(self):
        fa = np.random.default_rng(16).uniform(0.2, 0.8, SHAPE)
        roi = _half_mask()
        qs = QuantSummary()
        qs.add_tractography({"FA": fa}, roi_mask=roi, subject_id="s")
        qs.add_tractography(
            {"fa_mean": 0.5, "fa_std": 0.1, "length_mean": 80.0, "n_streamlines": 12},
            subject_id="s",
        )
        assert qs.rows[0]["FA_mean"] == pytest.approx(_roi_mean(fa, roi))
        assert qs.rows[1]["fa_bundle_mean"] == pytest.approx(0.5)
        assert qs.rows[1]["fa_bundle_std"] == pytest.approx(0.1)
        assert qs.rows[1]["length_mm_mean"] == pytest.approx(80.0)

    def test_nothing_found_raises(self):
        with pytest.raises(ValueError, match="mean_fa"):
            QuantSummary().add_tractography({"fa": 0.4}, subject_id="s")


# ============================================================================
# Thermometry
# ============================================================================


class TestAddThermometry:
    def test_real_prf_series_and_dose(self):
        from mri_suite.mapping.thermometry.mri_thermometry import (
            compute_prf_temperature,
            compute_thermal_dose,
        )

        rng = np.random.default_rng(17)
        ref = rng.uniform(-0.5, 0.5, SHAPE)
        phase = ref[..., None] - np.linspace(0, 1.0, 5) * rng.uniform(0.5, 1, SHAPE)[..., None]
        prf = compute_prf_temperature(phase, ref, te_s=0.01, b0_T=3.0)
        dose = compute_thermal_dose(37.0 + prf["delta_temperature"], dt_s=2.0)
        roi = _half_mask()

        qs = QuantSummary()
        qs.add_thermometry({**prf, **dose}, roi_mask=roi, subject_id="s")
        qs.add_thermometry(prf, roi_mask=roi, subject_id="s", frame=1)
        r0, r1 = qs.rows
        dT = prf["delta_temperature"]
        assert r0["delta_t_mean"] == pytest.approx(_roi_mean(dT[..., -1], roi), rel=1e-5)
        assert r0["delta_t_frame"] == 4
        assert r0["cem43_mean"] == pytest.approx(_roi_mean(dose["cem43"], roi), rel=1e-5)
        assert r0["delta_t_units"] == "degrees_C"
        assert r1["delta_t_mean"] == pytest.approx(_roi_mean(dT[..., 1], roi), rel=1e-5)
        assert r1["delta_t_frame"] == 1
        with pytest.raises(IndexError):
            qs.add_thermometry(prf, subject_id="s", frame=5)

    def test_thermometry_result_dataclass(self):
        from mri_suite.mapping.thermometry.mri_thermometry import ThermometryResult

        dT = np.random.default_rng(18).uniform(1, 10, SHAPE)
        res = ThermometryResult(delta_temperature=dT, method="t1", b0_T=1.5)
        qs = QuantSummary()
        qs.add_thermometry(res, subject_id="s")
        row = _row(qs)
        assert row["delta_t_mean"] == pytest.approx(_roi_mean(dT))
        assert row["thermometry_method"] == "t1"
        assert row["b0_T"] == 1.5
        assert "cem43_mean" not in row

    def test_legacy_keys_and_nothing_found(self):
        qs = QuantSummary()
        qs.add_thermometry(
            {"delta_t": np.full(SHAPE, 5.0), "t43_s": np.full(SHAPE, 30.0)}, subject_id="s"
        )
        assert _row(qs)["delta_t_mean"] == pytest.approx(5.0)
        assert _row(qs)["t43_s_mean"] == pytest.approx(30.0)
        with pytest.raises(ValueError, match="delta_temperature"):
            qs.add_thermometry({"temperature": np.ones(SHAPE)}, subject_id="s")


# ============================================================================
# Hyperpolarized MRI
# ============================================================================


class TestAddHpMri:
    def test_real_fit_kpl_and_aer(self):
        from mri_suite.mapping.hyperpolarized.hyperpolarized_mri import (
            compute_apparent_exchange_rate,
            fit_kPL,
            simulate_hp_exchange,
        )

        sim = simulate_hp_exchange(kPL=0.05, n_timepoints=20, tr_s=3.0)
        shape = (2, 2, 1)
        pyr = np.tile(sim["pyruvate_signal"], (*shape, 1))
        lac = np.tile(sim["lactate_signal"], (*shape, 1))
        fit = fit_kPL(pyr, lac, tr_s=3.0, outdir="")
        aer = compute_apparent_exchange_rate(sim["pyruvate_signal"], sim["lactate_signal"], 3.0)

        qs = QuantSummary()
        qs.add_hp_mri({**fit, "aer": aer}, subject_id="s", roi_label="tumour")
        row = _row(qs)
        assert row["kPL_mean"] == pytest.approx(_roi_mean(fit["kPL_map"]))
        assert row["kPL_mean"] == pytest.approx(0.05, rel=0.05)
        assert row["kPL_r2_mean"] == pytest.approx(_roi_mean(fit["r2_map"]))
        assert row["aer_mean"] == pytest.approx(aer)
        assert row["aer_n_voxels"] == 1
        assert row["kPL_units"] == "1/s" and row["aer_units"] == "1/s"

    def test_hp_result_dataclass(self):
        from mri_suite.mapping.hyperpolarized.hyperpolarized_mri import HPResult

        k = np.random.default_rng(19).uniform(0.01, 0.1, SHAPE)
        res = HPResult(kPL_map=k, kPL_std_map=k / 10)
        qs = QuantSummary()
        qs.add_hp_mri(res, subject_id="s")
        row = _row(qs)
        assert row["kPL_mean"] == pytest.approx(_roi_mean(k))
        assert row["kPL_std_mean"] == pytest.approx(_roi_mean(k / 10))
        assert row["hp_method"] == "bloch_mcconnell"
        assert "aer_mean" not in row  # aer_map is None: skipped quietly

    def test_nothing_found_raises(self):
        with pytest.raises(ValueError, match="kPL_map"):
            QuantSummary().add_hp_mri({"pyruvate_signal": np.ones(5)}, subject_id="s")


# ============================================================================
# MRSI
# ============================================================================


class TestAddMrsi:
    @staticmethod
    def _spectra():
        ppm = np.linspace(0.5, 5.0, 400)
        rng = np.random.default_rng(20)

        def lor(c, a, w=0.05):
            return a[..., None] * (w / 2) ** 2 / ((ppm - c) ** 2 + (w / 2) ** 2)

        shape = (3, 3, 1)
        spec = (
            lor(2.01, rng.uniform(1.5, 2.5, shape))
            + lor(3.02, rng.uniform(1, 2, shape))
            + lor(3.22, rng.uniform(0.5, 1.5, shape))
        )
        return spec, ppm, shape

    def test_real_compute_metabolite_maps(self):
        from mri_suite.mapping.spectroscopy.mrsi_mapping import compute_metabolite_maps

        spec, ppm, shape = self._spectra()
        out = compute_metabolite_maps(spec, ppm, outdir="")
        roi = np.zeros(shape, bool)
        roi[:2] = True
        qs = QuantSummary()
        qs.add_mrsi(out, roi_mask=roi, subject_id="s")
        row = _row(qs)
        for m in ("NAA", "Cr", "Cho"):
            assert row[f"{m}_mean"] == pytest.approx(_roi_mean(out[f"{m}_map"], roi), rel=1e-5)
        assert row["NAA_over_Cr_mean"] == pytest.approx(
            _roi_mean(out["NAA_Cr_ratio"], roi), rel=1e-5
        )
        assert row["Cho_over_Cr_mean"] == pytest.approx(
            _roi_mean(out["Cho_Cr_ratio"], roi), rel=1e-5
        )
        assert row["NAA_over_Cr_units"] == "dimensionless"
        assert "ppm_axis_mean" not in row

    def test_mrsi_result_dataclass(self):
        from mri_suite.mapping.spectroscopy.mrsi_mapping import (
            MRSIResult,
            compute_metabolite_maps,
        )

        spec, ppm, _ = self._spectra()
        out = compute_metabolite_maps(spec, ppm, outdir="")
        res = MRSIResult(
            naa_cr_ratio=out["NAA_Cr_ratio"],
            cho_cr_ratio=out["Cho_Cr_ratio"],
            metabolite_maps=out,
            ppm_axis=ppm,
        )
        qs = QuantSummary()
        qs.add_mrsi(res, subject_id="s")  # used to raise TypeError
        row = _row(qs)
        assert row["NAA_mean"] == pytest.approx(_roi_mean(out["NAA_map"]), rel=1e-5)
        assert row["NAA_over_Cr_mean"] == pytest.approx(_roi_mean(out["NAA_Cr_ratio"]), rel=1e-5)

    def test_legacy_keys_and_nothing_found(self):
        qs = QuantSummary()
        qs.add_mrsi(
            {"NAA": np.full(SHAPE, 10.0), "NAA_over_Cr": np.full(SHAPE, 1.4)}, subject_id="s"
        )
        assert _row(qs)["NAA_mean"] == pytest.approx(10.0)
        assert _row(qs)["NAA_over_Cr_mean"] == pytest.approx(1.4)
        with pytest.raises(ValueError, match="NAA_map"):
            qs.add_mrsi({"naa": np.ones(SHAPE)}, subject_id="s")


# ============================================================================
# Phantom QC
# ============================================================================


class TestAddPhantomQc:
    @staticmethod
    def _phantom():
        n = 128
        y, x = np.ogrid[-n // 2 : n // 2, -n // 2 : n // 2]
        img = np.where(x**2 + y**2 <= (n // 3) ** 2, 1000.0, 0.0)
        return np.abs(img + np.random.default_rng(21).normal(0, 5, (n, n)))

    def test_real_acr_report_and_dataclass(self):
        from mri_suite.qc.phantom_qc import PhantomQCResult, acr_phantom_report

        rep = acr_phantom_report(self._phantom(), voxel_size_mm=2.0)
        qs = QuantSummary()
        qs.add_phantom_qc(rep, subject_id="scanner", session_id="d1")
        qs.add_phantom_qc(PhantomQCResult.from_report(rep), subject_id="scanner")
        r0, r1 = qs.rows
        for row in (r0, r1):
            assert row["snr_mean"] == pytest.approx(rep["snr"]["snr"])
            assert row["piu_percent_mean"] == pytest.approx(rep["image_uniformity"]["piu_percent"])
            assert row["ghost_percent_mean"] == pytest.approx(rep["ghosting"]["ghost_percent"])
            assert row["geometric_accuracy_ratio_mean"] == pytest.approx(
                rep["geometric_accuracy"]["geometric_accuracy_ratio"]
            )
            assert row["overall_passed"] == rep["overall_passed"]
            assert row["snr_n_voxels"] == 1
        assert r0["measured_diameter_mm_mean"] == pytest.approx(
            rep["geometric_accuracy"]["measured_diameter_mm"]
        )
        assert "slice_thickness_mm_mean" in r0
        if "max_abs_error_mm" in rep["geometric_accuracy"]:
            assert r0["geometric_max_error_mm_mean"] == pytest.approx(
                rep["geometric_accuracy"]["max_abs_error_mm"]
            )
        assert r0["piu_percent_units"] == "%"

    def test_real_nist_compare(self):
        from mri_suite.qc.phantom_qc import compare_nist_spheres

        nist = compare_nist_spheres({1: 1800.0, 2: 1200.0, 3: 800.0})
        qs = QuantSummary()
        qs.add_phantom_qc(nist, subject_id="scanner")
        assert _row(qs)["nist_mean_abs_error_mean"] == pytest.approx(nist["mean_abs_error"])

    def test_legacy_keys_and_nothing_found(self):
        qs = QuantSummary()
        qs.add_phantom_qc({"snr": 120.0, "piu_percent": 91.0}, subject_id="scanner")
        assert _row(qs)["snr_mean"] == pytest.approx(120.0)
        with pytest.raises(ValueError, match="piu_percent"):
            qs.add_phantom_qc({"SNR": 1.0}, subject_id="scanner")
        with pytest.warns(UserWarning, match="snr"):
            qs.add_phantom_qc({"snr": "high", "ghost_percent": 0.5}, subject_id="scanner")


# ============================================================================
# Radiomics
# ============================================================================


class TestAddRadiomics:
    def test_real_roi_radiomics(self):
        from mri_suite.analysis.radiomics import RoiRadiomics

        rng = np.random.default_rng(22)
        arr = rng.uniform(500, 1500, (8, 8, 4))
        mask = np.zeros(arr.shape, bool)
        mask[2:6, 2:6, 1:3] = True
        rr = RoiRadiomics(arr, mask)
        feats = rr.compute(["first_order", "shape"])
        qs = QuantSummary()
        qs.add_radiomics(feats, subject_id="s", roi_label="lesion")
        qs.add_radiomics(rr, subject_id="s", roi_label="lesion")  # instance accepted
        for row in qs.rows:
            assert row["first_order_mean_mean"] == pytest.approx(arr[mask].mean())
            assert row["shape_volume_mm3_mean"] == pytest.approx(feats["shape_volume_mm3"])

    def test_nothing_found_raises(self):
        with pytest.raises(ValueError, match="no numeric features"):
            QuantSummary().add_radiomics({"label": "x", "img": np.ones(3)}, subject_id="s")


# ============================================================================
# Modules whose keys already matched: real output + nothing-found path
# ============================================================================


class TestMatchedModules:
    def test_add_t1_t2_real(self, tmp_path):
        from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t2

        te = np.array([10.0, 20.0, 40.0, 60.0, 80.0])
        t2 = np.random.default_rng(23).uniform(60, 100, (3, 3, 1))
        path = _nifti(1000 * np.exp(-te / t2[..., None]), tmp_path, "t2.nii.gz")
        out = calculate_t2(path, "t2se", {"te": te}, outdir=str(tmp_path / "o"))
        qs = QuantSummary()
        qs.add_t1_t2(out, subject_id="s")
        # t2msk flags failed fits (1 = bad); those voxels are excluded
        good = out["t2msk"] == 0
        assert good.any()
        assert _row(qs)["t2_mean"] == pytest.approx(_roi_mean(out["t2"], good))
        roi = np.zeros(good.shape, bool)
        roi[0] = True
        qs.add_t1_t2(out, roi_mask=roi, subject_id="s")
        assert qs.rows[1]["t2_mean"] == pytest.approx(_roi_mean(out["t2"], good & roi))

    def test_add_dwi_real(self, tmp_path):
        from mri_suite.mapping.diffusion.dwi_mapping import calculate_adc

        b = np.array([0.0, 500.0, 1000.0])
        path = _nifti(np.tile(1000 * np.exp(-b * 0.8e-3), (3, 3, 1, 1)), tmp_path, "adc.nii.gz")
        out = calculate_adc(path, b, outdir=str(tmp_path / "o"))
        qs = QuantSummary()
        qs.add_dwi(out, subject_id="s")
        good = out["adc_msk"] == 0
        assert good.any()
        assert _row(qs)["adc_mean"] == pytest.approx(_roi_mean(out["adc"], good))

    def test_add_mt_real(self, tmp_path):
        from mri_suite.mapping.exchange.mt_mapping import calculate_mtr

        on = _nifti(np.full((3, 3, 1), 800.0), tmp_path, "on.nii.gz")
        off = _nifti(np.full((3, 3, 1), 1000.0), tmp_path, "off.nii.gz")
        out = calculate_mtr(on, off, outdir=str(tmp_path / "o"))
        qs = QuantSummary()
        qs.add_mt(out, subject_id="s")
        assert _row(qs)["mtr_mean"] == pytest.approx(_roi_mean(out["mtr"]))

    def test_add_fmri_real(self):
        from mri_suite.analysis.fmri_analysis import compute_alff, compute_reho

        bold = np.random.default_rng(24).normal(100, 5, (4, 4, 3, 40))
        out = {**compute_alff(bold, tr_s=2.0), **compute_reho(bold)}
        qs = QuantSummary()
        qs.add_fmri(out, subject_id="s")
        row = _row(qs)
        assert row["alff_mean"] == pytest.approx(_roi_mean(out["alff"]))
        assert row["reho_mean"] == pytest.approx(_roi_mean(out["reho"]))

    def test_add_mrs_real(self):
        from mri_suite.mapping.spectroscopy.mrs_mapping import fit_mrs_spectrum

        sw, n, sf = 2000.0, 512, 127.74e6
        t = np.arange(n) / sw
        fid = sum(
            a * np.exp(2j * np.pi * (p - 4.7) * sf / 1e6 * t) * np.exp(-np.pi * 5 * t)
            for a, p in ((2.0, 2.01), (1.0, 3.03), (0.5, 3.20))
        )
        out = fit_mrs_spectrum(fid, header={"sw_hz": sw, "B0_T": 3.0})
        qs = QuantSummary()
        qs.add_mrs(out, subject_id="s")
        row = _row(qs)
        assert row["conc_NAA_mean"] == pytest.approx(out["concentrations"]["NAA"])
        with pytest.raises(ValueError, match="concentrations"):
            qs.add_mrs({"spectrum": np.ones(4)}, subject_id="s")

    @pytest.mark.parametrize(
        "method, key",
        [
            ("add_t1_t2", "t1"),
            ("add_dwi", "FA"),
            ("add_asl", "cbf"),
            ("add_mt", "mtr"),
            ("add_qsm", "chi_ppm"),
            ("add_dsc", "cbv"),
            ("add_b0", "b0_hz"),
            ("add_b1", "b1_ratio"),
            ("add_fmri", "tsnr"),
            ("add_dce", "Kt"),
        ],
    )
    def test_legacy_and_nothing_found(self, method, key):
        qs = QuantSummary()
        getattr(qs, method)({key: np.full(SHAPE, 2.0)}, subject_id="s")
        assert _row(qs)[f"{key}_mean"] == pytest.approx(2.0)
        with pytest.raises(ValueError, match="keys present"):
            getattr(qs, method)({"unrelated": 1.0}, subject_id="s")
        assert len(qs) == 1

    def test_add_aria_real_change_dict(self):
        from mri_suite.clinical.aria_analysis import ARIAResult, compute_aria_change

        bl = {
            "aria_e": {"grade": "None", "total_volume_mm3": 0.0},
            "aria_h": {"grade": 0, "n_microhemorrhages": 1},
        }
        fu = {
            "aria_e": {
                "grade": "Mild",
                "n_lesions": 1,
                "total_volume_mm3": 900.0,
                "max_diameter_mm": 20.0,
            },
            "aria_h": {"grade": 1, "n_microhemorrhages": 3, "siderosis_detected": False},
        }
        change = compute_aria_change(bl, fu)
        res = ARIAResult(
            subject_id="s",
            session_id="FU",
            scan_date="2024-01-01",
            aria_e=fu["aria_e"],
            aria_h=fu["aria_h"],
            change=change,
        )
        qs = QuantSummary()
        qs.add_aria(res, subject_id="s", session_id="FU")
        row = _row(qs)
        assert row["aria_e_grade"] == "Mild"
        assert row["action"] == change["action_required"]
        assert row["aria_h_change_n_mh"] == 2
        assert row["aria_e_volume_change_mm3"] == pytest.approx(900.0)
        with pytest.raises(ValueError):
            qs.add_aria({}, subject_id="s")


class TestQualityMasks:
    def test_flag_masks_exclude_failed_voxels(self):
        """Module *_msk arrays flag failures with 1; flagged voxels are dropped."""
        cbf = np.random.default_rng(25).uniform(30, 70, SHAPE)
        bad = np.zeros(SHAPE, np.float32)
        bad[0] = 1.0
        roi = _half_mask()
        qs = QuantSummary()
        qs.add_asl({"cbf": cbf, "cbf_msk": bad}, roi_mask=roi, subject_id="s")
        qs.add_t1_t2({"t1": cbf, "t1msk": bad}, subject_id="s")
        qs.add_dwi({"MD": cbf, "dti_msk": bad}, subject_id="s")
        assert qs.rows[0]["cbf_mean"] == pytest.approx(_roi_mean(cbf, roi & (bad == 0)))
        assert qs.rows[1]["t1_mean"] == pytest.approx(_roi_mean(cbf, bad == 0))
        assert qs.rows[2]["MD_mean"] == pytest.approx(_roi_mean(cbf, bad == 0))

    def test_empty_roi_warns(self):
        with pytest.warns(UserWarning, match="no finite, non-zero voxels"):
            QuantSummary().add_qsm(
                {"chi_ppm": np.ones(SHAPE)}, roi_mask=np.zeros(SHAPE, bool), subject_id="s"
            )


class TestAddMapsShapeCheck:
    def test_4d_map_with_3d_mask_raises(self):
        qs = QuantSummary()
        with pytest.raises(ValueError, match="shape"):
            qs.add_maps({"t1": np.ones((*SHAPE, 3))}, roi_mask=np.ones(SHAPE, bool), subject_id="s")

    def test_empty_maps_warns(self):
        with pytest.warns(UserWarning):
            QuantSummary().add_maps({}, roi_mask=None, subject_id="s")


def test_units_table_covers_new_columns():
    for col in (
        "kPL_std",
        "kPL_r2",
        "r2star_cardiac",
        "annualised_rate_pct",
        "slice_thickness_mm",
        "estimate",
        "lactate_over_Cr",
    ):
        assert col in UNITS
    assert UNITS["aer"] == "1/s"


def test_no_warning_for_clean_real_output():
    """A real module output with unrelated extra keys must not warn."""
    from mri_suite.mapping.body.liver_mapping import fit_r2star

    te = np.array([1.2, 2.4, 3.6, 4.8])
    vol = (1000 * np.exp(-60 * te / 1000) * np.ones((*SHAPE, 1))).astype(np.float32)
    out = fit_r2star(vol, te, outdir="")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        QuantSummary().add_liver(out, subject_id="s")
