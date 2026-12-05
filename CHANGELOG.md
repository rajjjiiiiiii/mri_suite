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
- **Reference phantoms and regression data** (`tests/regression/`): 20 synthetic
  phantoms with known parameter maps (T1 IR/VFA, T2, T2\*, ADC, IVIM, DKI, DTI,
  MOLLI, cardiac T2\*, liver R2\*, seven PDFF paths (magnitude and complex), pCASL
  CBF, MTR).  Each main mapping
  function is checked for accuracy against the ground truth and for stability
  against stored reference outputs (about 100 KB, with a manifest of the suite
  version, git commit, library versions and SHA-256 that produced them).
  Regenerate on purpose with `tests/regression/generate_reference.py`.
- **Documentation site** (MkDocs Material, `uv sync --extra docs`,
  `uv run mkdocs serve`): guides pulled from the README (one source for both),
  an API reference for every module from the docstrings, an upgrade guide for
  2.0 users, and the changelog.  CI builds it in strict mode on every PR and
  publishes it to GitHub Pages for each `v*` tag.
- `tests/test_docs.py`: every module is in the API reference, every README
  section the docs include exists, and the upgrade guide lists every moved module.
- `pdff_mapping.fit_pdff_magnitude_multipeak`: voxel-wise fit of
  |W + F·Ψ(TE)|·e^(−R2*·TE) with a multi-peak fat spectrum, for magnitude
  multi-echo data (runs in parallel; `n_jobs=`).  On a simulated liver with a
  six-peak fat spectrum: median PDFF error 0.001 and R2* within 1%, where the
  single-peak closed-form methods are about 0.06 low.
- `core.fitting.dixon_magnitude`: shared closed-form magnitude Dixon kernel.

### Changed
- `fit_pdff_complex_multipeak` and `fit_pdff_ideal` given magnitude (real)
  data now use `fit_pdff_magnitude_multipeak` with the same `b0_T` and
  `fat_peaks`, instead of the single-peak `fit_pdff_multiecho`.
  **Their magnitude-input PDFF, water, fat and R2\* maps change.**
- `fit_pdff_complex_multipeak` and `fit_pdff_ideal` take `smooth_window=`
  (field-map median filter); `fit_pdff_complex_multipeak` also takes `n_jobs=`
  and now honours `max_iter` (per-voxel evaluations).  IDEAL's `method` tag is
  `"ideal_t2star"`.

### Fixed
- **Multi-echo magnitude PDFF ignored the fat signal (since 2.0.0).**
  `fit_pdff_multiecho` and `liver_mapping.compute_pdff_dixon` (more than 3
  magnitude echoes) read both the in-phase and opposed-phase amplitudes from a
  single exponential fitted to all echoes, so PDFF was a function of R2\* alone
  (median error 0.18 on the reference phantom).  They now fit R2\* to the
  in-phase echoes and use the measured opposed-phase echo, corrected for decay:
  median error 0.0005 on a single-peak phantom.  **PDFF, water, fat and R2\*
  maps from these functions change**; R2\* is now unbiased by fat.  Both still
  assume a single fat peak (see Known issues).
- **Complex PDFF fits converged to the wrong solution on real data (since
  2.0.0).**  `fit_pdff_complex_multipeak` had no receive-phase term and started
  every voxel at a 0 Hz field offset; on a phantom with a realistic receive phase
  and smooth field map it swapped fat and water in 64% of voxels (8.9% even with
  no receive phase).  `fit_pdff_ideal` also left R2\* out of its model and
  swapped 61%.  Both now start from a shared field-map estimate: a grid search
  over field offset and R2\* with water and fat solved exactly at each point,
  then a spatial-smoothness step that picks, per voxel, the cost minimum nearest
  a median-filtered field map.  `fit_pdff_complex_multipeak` then refines with a
  phase-constrained fit (receive phase included); `fit_pdff_ideal` is now
  IDEAL-T2\* (complex field, Gauss–Newton).  On the same phantoms: no swaps,
  median PDFF error 0.002 (0.009 at SNR 50), field within 1 Hz, PDFF up to 0.95
  recovered.  **All complex-input maps from these two functions change.**
- **`liver_mapping.compute_pdff_dixon` ignored complex input (since 2.0.0).**
  The liver loader cast every array to `float32`, keeping only the real part, so
  complex data went down the magnitude path and the complex branch never ran
  (93% of voxels swapped on a test phantom).  Complex arrays are now kept and
  fitted with the field-map method above using the module's single-peak fat
  model (no swaps, median PDFF error 0.001).  Other liver functions given complex
  input now use its magnitude instead of its real part.
- Docstrings that rendered incorrectly or documented parameters that do not
  exist (`dce.calculate_iaugcbn`, `core.fitting`, `core.parallel`, NODDI,
  `corrections_mri`, field-map modules).
- README: after tagging a release, `uv sync --reinstall-package mri-suite` is
  needed to update the installed version.

### Known issues
- The closed-form magnitude PDFF methods (`fit_pdff_3point`,
  `fit_pdff_multiecho`, `compute_pdff_dixon`) assume a single fat peak and read
  about 0.06 low in real (multi-peak) fat at 3 T; use
  `fit_pdff_magnitude_multipeak` for quantitative magnitude work.
- `cardiac_mapping` still casts complex input to its real part (relevant for
  `fit_t2star`; `fit_molli_t1` expects signed real data anyway).
- The complex fits assume a smooth field map within `smooth_window`; a region
  with a sharp field discontinuity larger than the window can still swap.
- `fit_molli_t1` requires signed (phase-sensitive) input; this is now documented.

## [2.1.0] - 2026-12-04

Versioned, reproducible outputs; geometry-correct maps; parallel fitting and
cohort pipelines.  **Upgrade note:** written maps now keep the input's
orientation, spacing and origin (see *Fixed*).  Voxel values are unchanged,
but 2.0.0 maps of oblique or non-axial scans sit in a different place in world
space, so compare old and new maps by voxel index, not after resampling.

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
- `mri_suite.core.fitting.loglinear_r2star` — one vectorised log-linear
  R2* fit shared by cardiac T2*, liver R2*, liver Dixon and PDFF multi-echo
  (previously four copies of a per-voxel Python loop).  Same results, bit for
  bit; ~70–100× faster (5.1 s → 0.05 s for a 128×128×32×6 volume).
- `core.io`: `load_ants`, `to_ants`, `image_geometry`, `PlacedOrigin` — every
  module's image I/O now goes through `core.io`.
- `geometry=` keyword on array-only writers: `compute_prf_temperature`,
  `compute_t1_temperature`, `fit_kPL`, `compute_metabolite_maps`,
  `GroupAnalysis.write_results` (reference NIfTI path or `ImageGeometry`).
- Every map written by the suite now has a JSON sidecar with a `Provenance`
  block (cardiac, liver, PDFF, thermometry, hyperpolarized and MRSI maps had none).
- `tests/test_geometry.py` (oblique-input checks for every writer family) and
  `tests/test_compat.py` (old import paths).
- **Cohort pipelines** (`mri_suite.pipeline`, `mri-suite run PIPELINE.yaml`):
  YAML-defined steps run for every subject/session of a BIDS dataset, with an
  up-front check of functions, arguments and input files (`--dry-run`),
  subject-level parallelism (`--jobs`), per-step `provenance.json`, resume
  (unchanged steps are skipped; `--force` reruns), BIDS derivative
  `dataset_description.json` and a `pipeline_summary.tsv`.  Example in
  `examples/pipeline.yaml`.
- `mri_suite.core.parallel.map_voxels`: runs a per-voxel fit on all cores
  (joblib/loky), in voxel order, with results identical to a serial run.
  Worker count: `n_jobs=` argument > `MRI_SUITE_N_JOBS` > all cores.
- `n_jobs=` keyword on `calculate_t1`, `calculate_t2` (and their wrappers),
  `calculate_adc`, `calculate_ivim` and `fit_molli_t1`.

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
- **Mapping modules grouped by technique** (`mapping.relaxometry`,
  `.diffusion`, `.perfusion`, `.exchange`, `.spectroscopy`, `.body`,
  `.susceptibility`).  See README "Module overview".
- `matplotlib.pyplot` is imported only inside plotting functions, and the mapping
  modules no longer import ANTs at load time (ANTs itself loads pyplot):
  importing `t1_t2_mapping` or `dwi_mapping` takes ~160 ms instead of ~670 ms.

- **Voxel-wise fits run in parallel by default**: MOLLI T1 12×, IVIM 11×,
  ADC 11×, T1/T2 curve fits 5× faster on 18 cores.  Outputs are bit-identical to
  the serial code (checked on all maps).
- `joblib` and `pyyaml` are now core dependencies (`joblib` was in `accel`).

### Deprecated
- The flat paths `mri_suite.mapping.<module>` (e.g. `mri_suite.mapping.t1_t2_mapping`)
  still import, but warn (`DeprecationWarning`) and will be removed in 3.0.
  Top-level imports (`from mri_suite import calculate_t1`) are not affected.

### Fixed
- **Output maps were not in the input's physical space.**  Voxel values are
  unchanged, but image geometry in the written NIfTI files changes:
  - All writers dropped the orientation (direction cosines): maps from oblique
    or non-axial acquisitions were rotated relative to their inputs.
  - Cardiac (MOLLI, T2*), liver (R2*, Dixon), PDFF, thermometry, hyperpolarized
    and longitudinal maps also dropped spacing and origin (written as 1 mm
    voxels at the origin).
  - ANTsPyNet lung/inpainting masks in `segmentation_ml` were built without
    orientation, so on oblique data mask and image were in different spaces.
  - `fit_pdff_ideal` / `fit_pdff_complex_multipeak` lost geometry when falling
    back to `fit_pdff_multiecho` for real-valued input.
  Verified on an oblique synthetic input: 33/33 maps from 12 functions now match
  the input's spacing, origin and orientation, with bit-identical voxel data.
- Example 30 imported a non-existent `run_acr_qc`; it now uses `acr_phantom_report`.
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

[Unreleased]: https://github.com/rajjjiiiiiii/mri_suite/compare/v2.1.0...HEAD
[2.1.0]: https://github.com/rajjjiiiiiii/mri_suite/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/rajjjiiiiiii/mri_suite/releases/tag/v2.0.0
