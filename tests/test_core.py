"""
Tests for package infrastructure: versioning, lazy top-level exports,
provenance records, core I/O, and the CLI's module wiring.
"""

from __future__ import annotations

import ast
import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import mri_suite
from mri_suite.core import io as core_io
from mri_suite.core import provenance as prov

MAIN_PY = Path(mri_suite.__file__).with_name("__main__.py")


# ── Versioning ──────────────────────────────────────────────────────────────


class TestVersion:
    def test_version_comes_from_metadata(self):
        from importlib.metadata import version

        assert mri_suite.__version__ == version("mri-suite")

    def test_version_is_not_placeholder(self):
        assert mri_suite.__version__ != "0.0.0+unknown"

    def test_cli_version_matches_package(self, capsys):
        from mri_suite.__main__ import build_parser

        with pytest.raises(SystemExit):
            build_parser().parse_args(["--version"])
        assert mri_suite.__version__ in capsys.readouterr().out

    def test_no_hardcoded_versions_left(self):
        src = Path(mri_suite.__file__).parent
        offenders = [
            str(p)
            for p in src.rglob("*.py")
            if '"Version": "1.0.0"' in p.read_text() or 'version="mri_suite 2.0.0"' in p.read_text()
        ]
        assert offenders == []


# ── Lazy top-level API ──────────────────────────────────────────────────────


class TestLazyExports:
    def test_import_does_not_load_submodules(self):
        code = (
            "import sys, mri_suite\n"
            "heavy = [m for m in sys.modules if m.startswith('mri_suite.mapping') "
            "or m == 'ants' or m.startswith('ants.')]\n"
            "print(heavy)"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert out.stdout.strip() == "[]"

    @pytest.mark.parametrize("name", sorted(set(mri_suite.__all__)))
    def test_every_public_name_resolves(self, name):
        assert getattr(mri_suite, name) is not None

    def test_renamed_export(self):
        from mri_suite.mapping.fieldmaps.b0_mapping import hz_to_ppm

        assert mri_suite.b0_hz_to_ppm is hz_to_ppm

    def test_same_object_as_submodule(self):
        from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t1

        assert mri_suite.calculate_t1 is calculate_t1

    def test_pydce_alias(self):
        assert mri_suite.pydce is importlib.import_module("mri_suite.dce")

    def test_subpackage_attribute(self):
        assert mri_suite.mapping.__name__ == "mri_suite.mapping"

    def test_unknown_attribute(self):
        with pytest.raises(AttributeError):
            mri_suite.does_not_exist  # noqa: B018


# ── CLI wiring ──────────────────────────────────────────────────────────────


def _cli_import_targets() -> list[str]:
    tree = ast.parse(MAIN_PY.read_text())
    return sorted(
        {
            node.args[0].value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and getattr(node.func, "attr", None) == "import_module"
            and node.args
            and isinstance(node.args[0], ast.Constant)
        }
    )


@pytest.mark.parametrize("module", _cli_import_targets())
def test_cli_handler_modules_importable(module):
    """Every module the CLI loads at run time must exist under its real name."""
    assert module.startswith("mri_suite.")
    importlib.import_module(module)


def test_cli_writes_provenance(tmp_path, monkeypatch):
    import mri_suite.__main__ as cli

    called = {}
    monkeypatch.setitem(cli._HANDLERS, "t1", lambda args: called.setdefault("ok", True))
    infile = tmp_path / "in.nii.gz"
    infile.write_bytes(b"not really nifti")
    cli.main(
        [
            "t1",
            str(infile),
            "--model",
            "ir4",
            "--acq-params",
            "{}",
            "--outdir",
            str(tmp_path / "out"),
        ]
    )

    assert called["ok"]
    rec = json.loads((tmp_path / "out" / "provenance_t1.json").read_text())
    assert rec["Version"] == mri_suite.__version__
    assert rec["Step"] == "cli.t1"
    assert rec["Parameters"]["input"] == str(infile)
    assert rec["Inputs"][0]["SHA256"] == prov.sha256_file(infile)


# ── Provenance ──────────────────────────────────────────────────────────────


class TestProvenance:
    def test_basic_fields(self):
        rec = prov.build_provenance(step="unit.test", parameters={"a": 1})
        for key in (
            "Software",
            "Version",
            "GitCommit",
            "Python",
            "Dependencies",
            "CreatedAt",
            "Step",
            "Parameters",
        ):
            assert key in rec
        assert rec["Version"] == mri_suite.__version__
        assert "numpy" in rec["Dependencies"]
        json.dumps(rec)  # serialisable

    def test_json_safe_numpy_and_paths(self):
        rec = prov.build_provenance(
            parameters={
                "scalar": np.float32(1.5),
                "small": np.arange(3),
                "image": np.zeros((10, 10, 10)),
                "path": Path("/tmp/x"),
            }
        )
        p = rec["Parameters"]
        assert p["scalar"] == 1.5
        assert p["small"] == [0, 1, 2]
        assert p["image"] == {"ndarray": {"shape": [10, 10, 10], "dtype": "float64"}}
        assert p["path"] == "/tmp/x"
        json.dumps(rec)

    def test_input_hashing(self, tmp_path):
        f = tmp_path / "a.bin"
        f.write_bytes(b"abc")
        rec = prov.build_provenance(inputs=[f, tmp_path / "missing"])
        assert rec["Inputs"][0]["SHA256"] == (
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        )
        assert rec["Inputs"][1]["Missing"] is True

    def test_bids_generated_by(self):
        entry = prov.bids_generated_by("my-pipe")
        assert entry["Name"] == "my-pipe"
        assert entry["Version"] == mri_suite.__version__


# ── Core I/O ────────────────────────────────────────────────────────────────


class TestCoreIO:
    def test_sidecar_path(self):
        assert core_io.sidecar_path("d/sub-01_T1map.nii.gz") == Path("d/sub-01_T1map.json")
        assert core_io.sidecar_path("d/x.nii") == Path("d/x.json")

    def test_roundtrip_with_geometry_and_provenance(self, tmp_path):
        arr = np.random.default_rng(0).random((6, 5, 4)).astype(np.float32)
        geom = core_io.ImageGeometry(spacing=(2.0, 2.0, 3.0), origin=(1.0, -2.0, 5.0))
        out = core_io.save_nifti(
            arr,
            tmp_path / "sub" / "map.nii.gz",
            geometry=geom,
            sidecar={"Units": "ms"},
            provenance=prov.build_provenance(step="unit.roundtrip"),
        )
        back, g = core_io.load_image(out, with_geometry=True)
        np.testing.assert_allclose(back, arr, rtol=1e-6)
        assert g.spacing == pytest.approx(geom.spacing)
        assert g.origin == pytest.approx(geom.origin)

        meta = core_io.load_sidecar(out)
        assert meta["Units"] == "ms"
        assert meta["Provenance"]["Step"] == "unit.roundtrip"

    def test_reference_geometry_copied(self, tmp_path):
        ref = core_io.save_nifti(
            np.zeros((4, 4, 4)),
            tmp_path / "ref.nii.gz",
            geometry=core_io.ImageGeometry(spacing=(0.5, 0.5, 1.5)),
            provenance=False,
        )
        out = core_io.save_nifti(np.ones((4, 4, 4)), tmp_path / "o.nii.gz", reference=ref)
        _, g = core_io.load_image(out, with_geometry=True)
        assert g.spacing == pytest.approx((0.5, 0.5, 1.5))

    def test_no_sidecar_when_disabled(self, tmp_path):
        out = core_io.save_nifti(np.zeros((3, 3, 3)), tmp_path / "x.nii.gz", provenance=False)
        assert not core_io.sidecar_path(out).exists()

    def test_4d_roundtrip(self, tmp_path):
        arr = np.random.default_rng(1).random((4, 4, 3, 5)).astype(np.float32)
        out = core_io.save_nifti(
            arr, tmp_path / "dyn.nii.gz", geometry=core_io.ImageGeometry(spacing=(1, 1, 2))
        )
        np.testing.assert_allclose(core_io.load_image(out), arr, rtol=1e-6)

    def test_array_passthrough(self):
        a = np.arange(8, dtype=np.int16).reshape(2, 2, 2)
        out = core_io.load_image(a)
        assert out.dtype == np.float32
