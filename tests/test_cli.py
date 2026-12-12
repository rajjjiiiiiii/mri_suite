"""
tests/test_cli.py — CLI argument-parsing tests for mri_suite __main__.py

Tests cover:
  - All 11 subcommands accept correct arguments
  - --outdir defaults to "output"
  - Missing required args raise SystemExit
  - Help output contains expected subcommand names
  - JSON argument loading helper
"""

from __future__ import annotations

import argparse
import json
import logging

import pytest

from mri_suite.__main__ import _load_json_arg, _log_level, build_parser

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def parser():
    return build_parser()


# ---------------------------------------------------------------------------
# 1. --outdir defaults
# ---------------------------------------------------------------------------


class TestOutdirDefault:
    """--outdir should default to 'output' for every subcommand."""

    def test_t1_outdir_default(self, parser):
        ns = parser.parse_args(
            [
                "t1",
                "scan.nii.gz",
                "--model",
                "ir4",
                "--acq-params",
                '{"ti":[100,500,1000]}',
            ]
        )
        assert ns.outdir == "output"

    def test_dti_outdir_default(self, parser):
        ns = parser.parse_args(
            [
                "dti",
                "scan.nii.gz",
                "--bvals",
                "sub.bval",
                "--bvecs",
                "sub.bvec",
            ]
        )
        assert ns.outdir == "output"

    def test_qc_outdir_default(self, parser):
        ns = parser.parse_args(["qc", "phantom.nii.gz"])
        assert ns.outdir == "output"

    def test_outdir_override(self, parser):
        ns = parser.parse_args(
            [
                "t1",
                "scan.nii.gz",
                "--model",
                "sr",
                "--acq-params",
                '{"ts":[500]}',
                "--outdir",
                "/tmp/maps",
            ]
        )
        assert ns.outdir == "/tmp/maps"


# ---------------------------------------------------------------------------
# 2. t1 subcommand
# ---------------------------------------------------------------------------


class TestT1Subcommand:
    def test_basic_parse(self, parser):
        ns = parser.parse_args(
            [
                "t1",
                "scan.nii.gz",
                "--model",
                "ir4",
                "--acq-params",
                '{"ti":[100,500]}',
            ]
        )
        assert ns.subcommand == "t1"
        assert ns.input == "scan.nii.gz"
        assert ns.model == "ir4"

    def test_all_models_accepted(self, parser):
        for model in ["ir4", "ir2", "sr", "vfa", "ll"]:
            ns = parser.parse_args(
                [
                    "t1",
                    "scan.nii.gz",
                    "--model",
                    model,
                    "--acq-params",
                    '{"ti":[100]}',
                ]
            )
            assert ns.model == model

    def test_missing_model_raises(self, parser):
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "t1",
                    "scan.nii.gz",
                    "--acq-params",
                    '{"ti":[100]}',
                ]
            )

    def test_missing_acq_params_raises(self, parser):
        with pytest.raises(SystemExit):
            parser.parse_args(["t1", "scan.nii.gz", "--model", "ir4"])


# ---------------------------------------------------------------------------
# 3. t2 subcommand
# ---------------------------------------------------------------------------


class TestT2Subcommand:
    def test_basic_parse(self, parser):
        ns = parser.parse_args(
            [
                "t2",
                "scan.nii.gz",
                "--model",
                "t2se",
                "--acq-params",
                '{"te":[10,30,60]}',
            ]
        )
        assert ns.subcommand == "t2"
        assert ns.model == "t2se"

    def test_all_models_accepted(self, parser):
        for model in ["t2se", "t2me", "t2s", "t2p"]:
            ns = parser.parse_args(
                [
                    "t2",
                    "scan.nii.gz",
                    "--model",
                    model,
                    "--acq-params",
                    '{"te":[10]}',
                ]
            )
            assert ns.model == model

    def test_missing_model_raises(self, parser):
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "t2",
                    "scan.nii.gz",
                    "--acq-params",
                    '{"te":[10]}',
                ]
            )


# ---------------------------------------------------------------------------
# 4. dti subcommand
# ---------------------------------------------------------------------------


class TestDtiSubcommand:
    def test_basic_parse(self, parser):
        ns = parser.parse_args(
            [
                "dti",
                "dwi.nii.gz",
                "--bvals",
                "sub.bval",
                "--bvecs",
                "sub.bvec",
            ]
        )
        assert ns.subcommand == "dti"
        assert ns.bvals == "sub.bval"
        assert ns.bvecs == "sub.bvec"

    def test_missing_bvals_raises(self, parser):
        with pytest.raises(SystemExit):
            parser.parse_args(["dti", "dwi.nii.gz", "--bvecs", "sub.bvec"])

    def test_missing_bvecs_raises(self, parser):
        with pytest.raises(SystemExit):
            parser.parse_args(["dti", "dwi.nii.gz", "--bvals", "sub.bval"])


# ---------------------------------------------------------------------------
# 5. dce subcommand
# ---------------------------------------------------------------------------


class TestDceSubcommand:
    def test_basic_parse(self, parser):
        ns = parser.parse_args(
            [
                "dce",
                "dce.nii.gz",
                "--aif-json",
                '{"aif_t":[0,10], "aif_cp":[0,1]}',
            ]
        )
        assert ns.subcommand == "dce"
        assert ns.model == "Standard"  # default
        assert ns.relaxivity == 4.5  # default
        assert ns.pre_contrast_index == 4  # default

    def test_extended_model(self, parser):
        ns = parser.parse_args(
            [
                "dce",
                "dce.nii.gz",
                "--aif-json",
                "{}",
                "--model",
                "Extended",
                "--relaxivity",
                "3.7",
                "--pre-contrast-index",
                "6",
            ]
        )
        assert ns.model == "Extended"
        assert ns.relaxivity == pytest.approx(3.7)
        assert ns.pre_contrast_index == 6

    def test_missing_aif_json_raises(self, parser):
        with pytest.raises(SystemExit):
            parser.parse_args(["dce", "dce.nii.gz"])


# ---------------------------------------------------------------------------
# 6. asl subcommand
# ---------------------------------------------------------------------------


class TestAslSubcommand:
    def test_basic_parse(self, parser):
        ns = parser.parse_args(
            [
                "asl",
                "asl.nii.gz",
                "--acq-params",
                '{"pld_s":1.8,"tau_s":1.8,"m0_image":"m0.nii.gz"}',
            ]
        )
        assert ns.subcommand == "asl"
        assert ns.model == "pcasl"  # default

    def test_pasl_model(self, parser):
        ns = parser.parse_args(
            [
                "asl",
                "asl.nii.gz",
                "--model",
                "pasl",
                "--acq-params",
                "{}",
            ]
        )
        assert ns.model == "pasl"

    def test_missing_acq_params_raises(self, parser):
        with pytest.raises(SystemExit):
            parser.parse_args(["asl", "asl.nii.gz"])


# ---------------------------------------------------------------------------
# 7. cest subcommand
# ---------------------------------------------------------------------------


class TestCestSubcommand:
    def test_basic_parse(self, parser):
        ns = parser.parse_args(
            [
                "cest",
                "cest.nii.gz",
                "--offsets-json",
                "[-5,-3,-1,0,1,3,5]",
            ]
        )
        assert ns.subcommand == "cest"
        assert ns.s0 is None  # default

    def test_with_s0(self, parser):
        ns = parser.parse_args(
            [
                "cest",
                "cest.nii.gz",
                "--offsets-json",
                "[-5,5]",
                "--s0",
                "s0.nii.gz",
            ]
        )
        assert ns.s0 == "s0.nii.gz"

    def test_missing_offsets_raises(self, parser):
        with pytest.raises(SystemExit):
            parser.parse_args(["cest", "cest.nii.gz"])


# ---------------------------------------------------------------------------
# 8. liver subcommand
# ---------------------------------------------------------------------------


class TestLiverSubcommand:
    def test_basic_parse(self, parser):
        ns = parser.parse_args(
            [
                "liver",
                "me.nii.gz",
                "--te-ms-json",
                "[2.5,5,10,20,40]",
            ]
        )
        assert ns.subcommand == "liver"
        assert ns.lic_model == "wood2005"  # default
        assert ns.field_T == pytest.approx(1.5)  # default

    def test_rydahl_model(self, parser):
        ns = parser.parse_args(
            [
                "liver",
                "me.nii.gz",
                "--te-ms-json",
                "[2.5,5]",
                "--lic-model",
                "rydahl2018",
                "--field-T",
                "3.0",
            ]
        )
        assert ns.lic_model == "rydahl2018"
        assert ns.field_T == pytest.approx(3.0)

    def test_missing_te_ms_json_raises(self, parser):
        with pytest.raises(SystemExit):
            parser.parse_args(["liver", "me.nii.gz"])


# ---------------------------------------------------------------------------
# 9. cardiac subcommand
# ---------------------------------------------------------------------------


class TestCardiacSubcommand:
    def test_basic_parse(self, parser):
        ns = parser.parse_args(
            [
                "cardiac",
                "molli.nii.gz",
                "--ti-ms-json",
                "[100,200,400,800]",
            ]
        )
        assert ns.subcommand == "cardiac"
        assert ns.method == "MOLLI"  # default

    def test_shmolli(self, parser):
        ns = parser.parse_args(
            [
                "cardiac",
                "molli.nii.gz",
                "--ti-ms-json",
                "[100,200]",
                "--method",
                "ShMOLLI",
            ]
        )
        assert ns.method == "ShMOLLI"

    def test_missing_ti_ms_raises(self, parser):
        with pytest.raises(SystemExit):
            parser.parse_args(["cardiac", "molli.nii.gz"])


# ---------------------------------------------------------------------------
# 10. qc subcommand
# ---------------------------------------------------------------------------


class TestQcSubcommand:
    def test_basic_parse(self, parser):
        ns = parser.parse_args(["qc", "phantom.nii.gz"])
        assert ns.subcommand == "qc"
        assert ns.voxel_size_mm == pytest.approx(1.0)  # default

    def test_custom_voxel_size(self, parser):
        ns = parser.parse_args(
            [
                "qc",
                "phantom.nii.gz",
                "--voxel-size-mm",
                "0.9375",
            ]
        )
        assert ns.voxel_size_mm == pytest.approx(0.9375)

    def test_missing_input_raises(self, parser):
        with pytest.raises(SystemExit):
            parser.parse_args(["qc"])


# ---------------------------------------------------------------------------
# 11. thermometry subcommand
# ---------------------------------------------------------------------------


class TestThermometrySubcommand:
    def test_basic_parse(self, parser):
        ns = parser.parse_args(
            [
                "thermometry",
                "phase.nii.gz",
                "--reference",
                "baseline.nii.gz",
                "--te-s",
                "0.02",
                "--b0-T",
                "3.0",
            ]
        )
        assert ns.subcommand == "thermometry"
        assert ns.te_s == pytest.approx(0.02)
        assert ns.b0_T == pytest.approx(3.0)

    def test_missing_reference_raises(self, parser):
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "thermometry",
                    "phase.nii.gz",
                    "--te-s",
                    "0.02",
                    "--b0-T",
                    "3.0",
                ]
            )

    def test_missing_te_s_raises(self, parser):
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "thermometry",
                    "phase.nii.gz",
                    "--reference",
                    "baseline.nii.gz",
                    "--b0-T",
                    "3.0",
                ]
            )


# ---------------------------------------------------------------------------
# 12. tractography subcommand
# ---------------------------------------------------------------------------


class TestTractographySubcommand:
    def test_basic_parse(self, parser):
        ns = parser.parse_args(
            [
                "tractography",
                "pev.nii.gz",
                "--fa",
                "fa.nii.gz",
                "--mask",
                "wm_mask.nii.gz",
            ]
        )
        assert ns.subcommand == "tractography"
        assert ns.method == "fact"  # default
        assert ns.fa_threshold == pytest.approx(0.2)  # default
        assert ns.step_mm == pytest.approx(1.0)  # default

    def test_rk4_method(self, parser):
        ns = parser.parse_args(
            [
                "tractography",
                "pev.nii.gz",
                "--fa",
                "fa.nii.gz",
                "--mask",
                "wm_mask.nii.gz",
                "--method",
                "rk4",
                "--fa-threshold",
                "0.15",
                "--step-mm",
                "0.5",
            ]
        )
        assert ns.method == "rk4"
        assert ns.fa_threshold == pytest.approx(0.15)
        assert ns.step_mm == pytest.approx(0.5)

    def test_missing_fa_raises(self, parser):
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "tractography",
                    "pev.nii.gz",
                    "--mask",
                    "wm_mask.nii.gz",
                ]
            )

    def test_missing_mask_raises(self, parser):
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "tractography",
                    "pev.nii.gz",
                    "--fa",
                    "fa.nii.gz",
                ]
            )


# ---------------------------------------------------------------------------
# 13. Help strings contain all subcommand names
# ---------------------------------------------------------------------------


class TestHelpContent:
    def test_help_contains_all_subcommands(self, parser, capsys):
        with pytest.raises(SystemExit):
            parser.parse_args(["--help"])
        captured = capsys.readouterr()
        output = captured.out + captured.err
        for name in [
            "t1",
            "t2",
            "dti",
            "dce",
            "asl",
            "cest",
            "liver",
            "cardiac",
            "qc",
            "thermometry",
            "tractography",
        ]:
            assert name in output, f"Subcommand '{name}' not found in help output"

    def test_subcommand_help(self, parser, capsys):
        with pytest.raises(SystemExit):
            parser.parse_args(["t1", "--help"])
        captured = capsys.readouterr()
        output = captured.out + captured.err
        assert "--model" in output
        assert "--acq-params" in output


# ---------------------------------------------------------------------------
# 14. verbose flag
# ---------------------------------------------------------------------------


class TestVerboseFlag:
    def test_verbose_default_zero(self, parser):
        ns = parser.parse_args(["qc", "phantom.nii.gz"])
        assert ns.verbose == 0
        assert ns.quiet == 0

    def test_verbose_flag_counts_one(self, parser):
        ns = parser.parse_args(["qc", "phantom.nii.gz", "--verbose"])
        assert ns.verbose == 1

    def test_short_verbose_flag(self, parser):
        ns = parser.parse_args(["qc", "phantom.nii.gz", "-v"])
        assert ns.verbose == 1

    def test_verbose_is_repeatable(self, parser):
        ns = parser.parse_args(["qc", "phantom.nii.gz", "-vv"])
        assert ns.verbose == 2

    def test_quiet_flag_is_repeatable(self, parser):
        assert parser.parse_args(["qc", "phantom.nii.gz", "-q"]).quiet == 1
        assert parser.parse_args(["qc", "phantom.nii.gz", "-qq"]).quiet == 2


class TestLogLevels:
    @pytest.mark.parametrize(
        ("verbose", "quiet", "level"),
        [
            (0, 0, logging.WARNING),
            (1, 0, logging.INFO),
            (2, 0, logging.DEBUG),
            (3, 0, logging.DEBUG),
            (0, 1, logging.ERROR),
            (0, 2, logging.CRITICAL),
            (1, 1, logging.WARNING),
        ],
    )
    def test_level_mapping(self, verbose, quiet, level):
        assert _log_level(verbose, quiet) == level

    @pytest.mark.parametrize(
        ("flags", "level"),
        [
            ([], logging.WARNING),
            (["-v"], logging.INFO),
            (["-vv"], logging.DEBUG),
            (["-q"], logging.ERROR),
        ],
    )
    def test_main_sets_root_level(self, parser, flags, level, monkeypatch):
        import mri_suite.__main__ as cli

        monkeypatch.setitem(cli._HANDLERS, "qc", lambda args: None)
        monkeypatch.setattr(cli, "_write_run_provenance", lambda args: None)
        root = logging.getLogger()
        saved_level, saved_handlers = root.level, root.handlers[:]
        try:
            cli.main(["qc", "phantom.nii.gz", *flags])
            assert root.level == level
        finally:
            root.handlers[:] = saved_handlers
            root.setLevel(saved_level)

    @pytest.mark.parametrize(
        ("flags", "level"),
        [
            ([], logging.INFO),
            (["-v"], logging.DEBUG),
            (["-q"], logging.WARNING),
            (["-qq"], logging.ERROR),
        ],
    )
    def test_run_has_the_same_log_options_one_level_up(self, parser, flags, level, monkeypatch):
        """Regression: `run` had its own -v (a flag) and no -q at all."""
        import mri_suite.__main__ as cli
        import mri_suite.pipeline as pl

        class _Stop(Exception):
            pass

        def stop(_path):
            raise _Stop

        monkeypatch.setattr(pl.Pipeline, "from_yaml", staticmethod(stop))
        args = parser.parse_args(["run", "pipeline.yaml", *flags])
        root = logging.getLogger()
        saved_level, saved_handlers = root.level, root.handlers[:]
        try:
            with pytest.raises(_Stop):
                cli._run_pipeline(args)
            assert root.level == level
        finally:
            root.handlers[:] = saved_handlers
            root.setLevel(saved_level)

    def test_log_goes_to_stderr_not_stdout(self, monkeypatch, capsys):
        import mri_suite.__main__ as cli

        def handler(args):
            logging.getLogger("mri_suite.demo").info("progress note")
            print("RESULT 42")

        monkeypatch.setitem(cli._HANDLERS, "qc", handler)
        monkeypatch.setattr(cli, "_write_run_provenance", lambda args: None)
        root = logging.getLogger()
        saved_level, saved_handlers = root.level, root.handlers[:]
        try:
            cli.main(["qc", "phantom.nii.gz", "-v"])
        finally:
            root.handlers[:] = saved_handlers
            root.setLevel(saved_level)
        out = capsys.readouterr()
        assert "RESULT 42" in out.out
        assert "progress note" not in out.out
        assert "progress note" in out.err


# ---------------------------------------------------------------------------
# 15. _load_json_arg helper
# ---------------------------------------------------------------------------


class TestLoadJsonArg:
    def test_inline_json_dict(self):
        result = _load_json_arg('{"te": [10, 20, 30]}')
        assert result == {"te": [10, 20, 30]}

    def test_inline_json_list(self):
        result = _load_json_arg("[1.0, 2.0, 3.0]")
        assert result == [1.0, 2.0, 3.0]

    def test_json_file(self, tmp_path):
        data = {"ti": [100, 500, 1000]}
        f = tmp_path / "params.json"
        f.write_text(json.dumps(data))
        result = _load_json_arg(str(f))
        assert result == data

    def test_invalid_json_exits(self):
        with pytest.raises(SystemExit):
            _load_json_arg("{not valid json}")


# ---------------------------------------------------------------------------
# 16. No subcommand raises SystemExit
# ---------------------------------------------------------------------------


def test_no_subcommand_raises(parser):
    with pytest.raises(SystemExit):
        parser.parse_args([])


# ---------------------------------------------------------------------------
# 17. Unknown subcommand raises SystemExit
# ---------------------------------------------------------------------------


def test_unknown_subcommand_raises(parser):
    with pytest.raises(SystemExit):
        parser.parse_args(["noddi", "scan.nii.gz"])


# ---------------------------------------------------------------------------
# qc subcommand prints every report section
# ---------------------------------------------------------------------------


def test_qc_prints_report_values(tmp_path, capsys):
    """The qc handler reads the report's real keys (PIU was silently skipped)."""
    import numpy as np

    from mri_suite.__main__ import main
    from mri_suite.core.io import ImageGeometry, save_nifti

    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:256, :256]
    disc = ((yy - 128) ** 2 + (xx - 128) ** 2 <= 95**2).astype(float) * 1000
    noisy = np.abs(disc + rng.normal(0, 5, disc.shape) + 1j * rng.normal(0, 5, disc.shape))
    path = save_nifti(
        noisy[..., None],
        tmp_path / "phantom.nii.gz",
        geometry=ImageGeometry((1.0, 1.0, 5.0)),
        provenance=False,
    )
    main(["qc", str(path), "--outdir", str(tmp_path / "qc")])
    out = capsys.readouterr().out
    for label in ("SNR:", "PIU (%):"):
        assert label in out, f"{label!r} missing from qc output:\n{out}"


# ── liver CLI ────────────────────────────────────────────────────────────────


def test_liver_cli_rejects_st_pierre_for_r2star():
    from mri_suite.__main__ import _run_liver

    ns = argparse.Namespace(
        verbose=False,
        te_ms_json="[1, 2, 3]",
        input="unused.nii.gz",
        outdir="",
        lic_model="st_pierre2005",
        field_T=1.5,
    )
    with pytest.raises(SystemExit, match="R2"):
        _run_liver(ns)
