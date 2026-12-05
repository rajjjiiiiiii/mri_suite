# Changelog

All notable changes to mri-suite are recorded here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
the project uses [Semantic Versioning](https://semver.org/):

- **MAJOR** — a public function/class is removed or renamed, or its outputs change meaning.
- **MINOR** — new modules, functions or options; numerical results of existing
  methods unchanged.
- **PATCH** — bug fixes.  If a fix changes numerical outputs, say so explicitly here.

Version numbers come from git tags (`vX.Y.Z`); see "Releasing" in the README.

## [Unreleased]

### Added
- Single-source versioning: the version is derived from git tags by `hatch-vcs`
  and exposed as `mri_suite.__version__`; the CLI `--version` and BIDS outputs
  read it instead of hard-coded strings.
- `mri_suite.core` package:
  - `core.provenance` — `build_provenance()` records suite version, git commit
    (and whether the checkout had uncommitted changes), step name, parameters,
    input file SHA-256s, Python/platform and key dependency versions.
  - `core.io` — `load_image()`, `save_nifti()` (geometry-preserving, writes a JSON
    sidecar with provenance), `load_sidecar()`, `ImageGeometry`.
- `mri-suite` console command (same as `python -m mri_suite`).
- The CLI writes `<outdir>/provenance_<subcommand>.json` after each successful run.
- GitHub Actions CI (lint, tests on Linux/macOS × Python 3.12/3.13, build with
  tag/version check), pre-commit hooks (ruff, nbstripout, imaging-data guard).
- `tests/test_core.py` — versioning, lazy exports, provenance, core I/O and a
  check that every module the CLI loads exists under its real name.

### Changed
- `import mri_suite` is lazy (PEP 562): top-level names still work
  (`from mri_suite import calculate_t1`) but submodules load on first use.
  Import time fell from ~760 ms to ~20 ms.
- BIDS `dataset_description.json` and map sidecars record the real suite version
  and git commit in `GeneratedBy` (was a fixed `"1.0.0"`); map sidecars also
  carry a `Provenance` block.
- Tests import the installed package by its real module paths; the
  flat-name aliasing in `tests/conftest.py` and `sys.path` edits were removed.
- `setup.sh` installs from the lockfile (`uv sync`) instead of `uv pip install`.
- Module-level loggers moved below imports; repository is ruff-clean.

### Fixed
- **Python 3.13 could not be installed from the lockfile.** `antspyx<0.6` caps
  numpy at 2.0.1, which has no Python 3.13 build, so `uv sync` fell back to
  compiling numpy from source and failed.  Python 3.13 now uses
  `antspyx>=0.6.1` and `numpy>=2.1`.  Python 3.12 installs are unchanged
  (antspyx 0.5.4, numpy 2.0.1, scipy 1.17.1), except that the optional `dl`
  extra now uses TensorFlow 2.21.0 instead of 2.18.1.
- **CLI subcommands `t1`, `t2`, `dti`, `asl`, `cest`, `liver`, `cardiac`, `qc`,
  `thermometry`, `tractography` failed with `No module named '…'`** outside the
  test suite: they imported pre-2.0 flat module names that only resolved via a
  test-only alias shim.

## [2.0.0]

Baseline release (tagged retroactively on the commit before the Phase 1
restructure).  See README "What's new in v2.0.0".
