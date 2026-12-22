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

## [4.5.1] - 2026-12-21

A fix release for wrong values that came without a warning. **Update if you use
`calculate_qsm`: its maps were in radians, not ppm.** Four more fixes change numerical
output, shown in bold: `SyntheticMRI.from_acquisition` T1 and PD, voxels whose fit failed
in `fit_lorentzian` and in `from_acquisition`, and the voxel size `read_dicom_series`
returns for a folder with several series. The regression suite passes against the stored
references, which were not regenerated.

### Fixed

- **`calculate_qsm` wrote `chi_ppm` in radians, not ppm.** `echo_time_ms` and `field_T`
  were accepted and saved in the sidecar but never used, so the map grew with the echo
  time and field strength. The phase is now divided by 2π · Larmor frequency · TE · 1e-6.
  **This changes every `calculate_qsm` map.** Old maps can be converted by dividing by
  that factor (8.03 at 3 T and 10 ms; 16.05 at 3 T and 20 ms), using the `EchoTime_ms` and
  `FieldStrength_T` in their sidecar if those were entered correctly.
  - `dipole_inversion` takes a new `echo_time_ms` and then converts a phase in radians.
    Without it the input is taken as a field in ppm, the numbers are as before, and a
    `UserWarning` says so.
  - An echo time or field strength that is not a positive number raises a `ValueError`.
  - The background removal is unchanged and still lowers χ in larger structures; this is
    now listed under "Known limitations" in the README.
  - The tutorial notebook passes the echo time. No regression reference covers QSM.
- **`fit_lorentzian` returned its start values (amplitude 0.5, width 1 ppm for every pool)
  for a voxel whose fit failed, with no warning.** They looked like fitted amplitudes and
  went into ROI means. **Such voxels are now NaN** in the amplitude, width, `z_fit` and
  `fit_residual` maps. Voxels that fitted are unchanged.
- **`SyntheticMRI.from_acquisition` gave a voxel whose fit failed T1 = 1000 ms or
  T2 = 80 ms.** **Such voxels are now 0** in T1, T2 and PD, like background. When the images
  cannot determine T1 or T2 at all, the same values are still assumed everywhere, and a
  warning now says so.
- Voxel-wise fits log one warning with the number of voxels without a valid fit:
  `calculate_t1`, `calculate_t2`, `calculate_adc`, `calculate_ivim`, `fit_molli_t1`,
  `calculate_qmt`, `calculate_cbf` (multi-TI), `fit_kPL`, the magnitude and complex
  multi-peak PDFF fits and `fit_scipy`, for either solver. Their maps are unchanged (0, or
  -1 for `fit_scipy`). `fit_aif` warns when it returns its start values.
- `read_dicom_series` assumed 1 mm without a word when PixelSpacing or SliceThickness was
  missing or unreadable. It still does, and now logs a warning that names the series.
- **`SyntheticMRI.from_acquisition` could give a badly wrong T1.** The magnitude signal hides
  its sign before the null, and the fit started only at T1 = 1000 ms, so it could stop at a
  wrong sign pattern: with inversion times of 300, 900 and 2500 ms, noise-free tissue with
  T1 from 1400 to 3000 ms read about 1280 ms. A second start from a T1 grid now finds the
  right one. **This changes T1 and PD in the affected voxels**: in a simulation with those
  inversion times, T1 of 250 to 4500 ms and SNR 100, voxels more than 10 % off fell from
  48 % to 0.7 %. With only two inversion times, the spin-echo images now choose between the
  T1 values that fit equally well (69 % to 1.7 % for 400 and 1200 ms); without them a
  warning says that T1 is ambiguous. At SNR 20, T1 remains uncertain.
- **`read_dicom_series` on a folder with several series returned the voxel size of the last
  series with the images of the first**, and the number of series as `n_slices` when it
  stacked them. **Both now come from the first series.** A warning is logged when stacked
  series have different spacings. Folders with one series are unchanged.

## [4.5.0] - 2026-12-12

A fix release: every example and the tutorial notebook run end to end in CI, and the
bugs that running them found are fixed. Three fixes change default numerical output,
shown in bold under "Fixed": `correct_bias_field` (and the N4 step of `preprocess_dwi`),
every NODDI map, and the session order of longitudinal ARIA results. The regression
suite passes against the stored references, which were not regenerated. New options
(`voxel_mask` for DCE fits, `-q` for `mri-suite run`, `NODDIModel.predict` and `atoms`)
leave existing results unchanged.

### Added

- Every example script runs end to end on small synthetic data. `python
  examples/run_example.py --all` (or one number, such as `01`) makes the inputs with the
  generator in `examples/demo/` that has the example's name and runs the example in a
  temporary folder. Example 11 is skipped when ANTsPyNet is not installed. A CI job
  `examples` runs them all, and the `build` job waits for it.
- `-v` and `-q` are documented in example 30 (command-line usage).
- `notebooks/run_notebook.py` runs the tutorial notebook top to bottom in a temporary folder
  and lists every cell that fails (about 20 seconds). The `examples` CI job runs it, and
  `nbclient` is in the `dev` extra. A test checks that the committed notebook has no outputs
  or execution counts.
- `run_example.py --jobs N` runs N examples at a time, each with an equal share of the CPUs,
  slowest first. All 36 take about 70 s with `--jobs 4` on an 18-core Mac, against about
  4 minutes one at a time. CI uses `--jobs 4` and runs the notebook as its own job.

### Changed

- The examples were brought up to date with the library. They set up `logging` so the
  library's progress messages show, take voxel coordinates from the data and not fixed
  positions, and use the current result keys and arguments (examples 02, 04, 06, 08, 10,
  12, 13, 14, 15). Examples 15, 16 and 17 seed their simulated data with a stable hash,
  so their output is the same on every run.
- README brought up to date with the 4.4 review: the split packages, how to run the
  examples and the notebook, the CI checks, the test suite, the pinned ruff and
  `.git-blame-ignore-revs`, and corrected rows for examples 09, 11, 23 and 30. "Known
  limitations" gains a list of known issues found by running the examples, each with a
  workaround; the most serious is that NODDI `fiso` and `ficvf` are unreliable.
- The tutorial notebook runs again: the Rician section called the removed `method="vst"`
  and `"auto"` noise needs an air background, so it passes the known noise SD. It sets up
  `logging`, no longer edits `sys.path`, and uses `np.trapezoid`. Its first cell says how to
  run it.

### Fixed

- **`correct_bias_field` with the default `return_field=True` wrote the estimated bias
  field, not the corrected image, to `corrected_image` (`<stem>_N4corrected.nii.gz`), and
  returned no `bias_field`.** The file held values near 1 in place of the corrected
  signal. ANTs returns either the corrected image or the field, never both, and the code
  expected both. The corrected image is now the one ANTs returns, the same as with
  `return_field=False`, and the field is written to `bias_field` (`<stem>_BiasField.nii.gz`)
  from a second N4 run. **This changes the default output of `correct_bias_field` and of
  the N4 step of `preprocess_dwi` (`intermediate_files["n4_t1w"]`)**: every default call
  since the first release got the field; `return_field=False` was correct and is unchanged.
  The regression suite does not cover N4, and no reference was regenerated.
- The tutorial notebook's N4 section measured flatness along a line that crosses three
  tissues, and before this fix reported the flat bias field as a 2.2 % CoV. It now passes
  a mask and compares image / proton density: CoV 7.6 % before N4 and 2.9 % after.
- `DCE(..., vfa="vfa.nii.gz")` and `VFAImage.from_file` raised `KeyError: 0` for a
  single 4-D NIfTI VFA file: its header is one dict (the JSON sidecar), not a list. The
  flip angles now come from a sidecar `FlipAngle` list with one value per volume, or from
  the `FlipAngle` argument; without either, a `ValueError` says what is missing. DICOM
  series and lists of files are read as before. Example 04 passes the VFA file again.
- **`calculate_noddi` gave `fiso` = 0.95 and `ficvf` ≈ 0.95 in ordinary tissue, so its
  maps were not usable.** Two faults: free water was estimated first, as all signal at
  b ≥ 1500 s/mm² divided by the ball signal (which is near zero there), so it hit the
  0.95 clip; and the dictionary atoms were averaged over six fixed fibre orientations, so
  they did not match a voxel's anisotropic signal. The fit now takes each voxel's fibre
  axis from a diffusion tensor fit, evaluates the atoms for that axis, adds a free-water
  column, and solves for all three fractions at once (as in AMICO, Daducci et al. 2015).
  The Watson-dispersed signals are computed by quadrature and tabulated per shell against
  the gradient-to-fibre angle.
  **This changes every `ficvf`, `ODI` and `fiso` map.** On simulated voxels with known
  values the fit now recovers all three to within 0.015 without noise (before: 0.95, 0.97
  and 0.95 whatever the truth). With noise, `fiso` of dispersed tissue is the least
  certain of the three: in example 03's synthetic grey matter (true fiso 0.10, ODI 0.62,
  SNR about 125) it reads 0.00, while white matter reads 0.62 / 0.18 / 0.03 for a truth of
  0.62 / 0.18 / 0.05. No regression reference covers NODDI.
  - `calculate_noddi` also returns `fibre_dir`, the axis used per voxel.
  - `NODDIModel.predict(ficvf, odi, fiso, fibre_dir)` gives the model signal, and
    `NODDIModel.atoms(fibre_dir)` the voxel's dictionary. `model.dictionary` keeps its
    shape (orientation-averaged atoms) but is no longer used by the fit.
  - Building the kernels takes about 2 s; a fit takes about 0.9 ms per voxel (about
    90 s for 100,000 voxels on one core).
  - `plot_noddi_signal` draws the reconstruction for the voxel's own fibre axis.
- DCE with `SpatialInit` and a tissue ROI smaller than the volume failed with "cannot
  reshape array": the Ktrans seed has one value per ROI voxel and was reshaped to the
  whole volume. `DCE.run` now passes the ROI to `fit` (new `voxel_mask` argument of `fit`
  and `estimate_kt_spatial`), and the seed is smoothed within the ROI, so voxels outside
  it no longer pull it towards zero at the edge. Without a mask and with fewer rows than
  voxels, the seed is used unsmoothed and a warning is logged. Fits of the whole volume
  are unchanged. Examples 04 and 08 turn `SpatialInit` back on.
- **`run_aria_study` ran sessions in text order of their names, so `W16` came before
  `W8` and each was compared with the wrong earlier scan.** Numbers in session names
  are now compared by value (`BL, W4, W8, W16`; `ses-2` before `ses-10`), and text
  case-insensitively. This changes the longitudinal ARIA results (new lesions and
  microbleeds against the previous session) of any cohort whose session names have
  numbers of different lengths; other cohorts are unchanged.
- `segment_rodent_brain(species="rat")` required ANTsPyNet before it reached its Otsu
  fallback, so the rat path, which uses no deep-learning model, failed without it. Only
  the mouse path now needs ANTsPyNet. Two of its warning messages had `stacklevel=2`
  pasted into their text; they read correctly again.
- `mri-suite run` had its own `-v` flag and no `-q`, unlike the other subcommands. It now
  takes the same repeatable `-v` and `-q`. Because `run` shows its progress (INFO) by
  default, each moves one level from there: `-v` gives DEBUG as before, `-q` warnings
  only, `-qq` errors only.
- `fit_aif` on a curve with NaN or infinite values failed inside SciPy with "bounds should
  be a sequence containing finite real valued (min, max) pairs". It now checks `t` and `cp`
  first and raises a `ValueError` that names the non-finite frames, and one for `t` and
  `cp` of different shapes. Results for finite curves are unchanged.

## [4.4.0] - 2026-12-11

A quality release: type checking, linting and a coverage floor in CI, large modules
split into packages, failed fits reported, and a new log-level option on the command
line. Numerical outputs of existing functions are unchanged, with two exceptions, shown in
bold: `calculate_fwe_dti` for voxels whose b=0 signal is not finite (under "Fixed"), and
four `shape_features` values for masks of one voxel or collinear voxels (under
"Changed"). The regression suite passes against the stored references, which were not
regenerated.

### Added

- `-q/--quiet` on every `mri-suite` subcommand, and `-v/--verbose` can now be
  repeated. The default log level is WARNING, `-v` gives INFO, `-vv` gives DEBUG and
  `-q` gives errors only. Log messages go to stderr; results stay on stdout.
- Failed per-voxel fits are now reported. `dce.fitting.fit`, the VFA T1 fit and
  `calculate_fwe_dti` log one warning per call with the number of voxels that
  failed. The maps are unchanged: failed voxels stay NaN (DCE, VFA T1) or 0 (FWE-DTI).
- `mri_suite.core.fitting.FIT_ERRORS`, the exception types a voxel fit may raise.
- `Pipeline.output_dir`, `ModelSpec.require_func()` and `ModelSpec.require_p0_fn()`,
  which raise `ValueError` with a message instead of failing on `None`.
- CI checks, all failing the build:
  - `mypy` on all of `src/mri_suite`. It started at 218 errors and is at 0.
    `core.io.load_image` has typed overloads, so `with_geometry=True` returns
    `(array, geometry)` to the type checker.
  - Ruff rules `T201` (no `print` in library code; command-line entry points, tests and
    examples are exempt) and `BLE001` (no bare `except Exception`; the three handlers
    that must stay broad say why and log the traceback).
  - `ruff format --check` on all of `src` and `tests`. Formatting depends on the ruff
    version, so CI pins ruff to 0.17.7 for lint and format, and `.pre-commit-config.yaml`
    runs `ruff-format` at the same version. `.git-blame-ignore-revs` lists the
    formatting commit, so `git blame` skips it.
  - A coverage floor: `[tool.coverage.report] fail_under = 74` in `pyproject.toml`
    (measured line coverage of `src/mri_suite` was 74.1%).
  - pytest turns a `RuntimeWarning` raised from `mri_suite` code into an error, so an
    unhandled divide-by-zero or invalid value fails the test run. The spurious matmul
    warnings that numpy on Apple Accelerate raises for finite data are ignored.

### Changed

- **`shape_features`: `elongation`, `flatness`, `minor_axis_mm` and `least_axis_mm` are NaN
  for a mask of one voxel or of voxels on one line, and a warning is logged.** Before, a
  single voxel gave 0.0 for the two axis lengths (and NaN for the other two), and collinear
  voxels gave 0.0 for all four. A mask that spans two or three dimensions, including a
  one-slice ROI, is unchanged. Volume, surface area, sphericity and `max_diameter_mm`
  are unchanged for every mask.
- **`-v` now means INFO and `-vv` means DEBUG.** Before, `-v` meant DEBUG. For
  `mri-suite run` the default level stays INFO.
- **Progress messages no longer appear on stdout.** In `clinical/aria_analysis.py`,
  `dce/classes`, `mapping/diffusion/dwi_mapping.py` (DKI, FWE-DTI),
  `mapping/exchange/mt_mapping.py` and `simulation/synthetic_mri.py`, `print` became
  `logging`. Library users see the messages by enabling INFO logging.
- Five large modules are now packages, split by task: `segmentation_ml` (into `tissue`,
  `lesions`, `anatomy`, `image_tools`, `rodent`, `lung`), `study_summary` (`tables`,
  `stats` and four class files), `corrections_mri` (`intensity`, `artifacts`,
  `geometric`, `motion_physio`, `dixon`, `dwi`), `intracranial_tumor` (`constants`,
  `measures`, `masks`, `response`) and `dce.classes` (`images`, `result`, `analysis`).
  Every name still imports from the old path, and results are unchanged. No source file
  is longer than 1,500 lines, and a test keeps it that way.
- `QuantSummary` is built from mixin classes, so its `add_*` methods are inherited. The
  API page lists them. `QuantSummary.filter()` returns an instance of the same class as
  the object it is called on (a `QuantSummary` for a plain `QuantSummary`).
- Log records from the split modules come from child loggers, for example
  `mri_suite.segmentation.segmentation_ml.lesions`. A handler set on the old name still
  receives them. Code that patches a private helper such as `_load` must now patch it
  in the submodule that uses it.
- Exception handlers narrowed to the errors they are meant to catch, in `dce/fitting.py`,
  `dce/t1.py`, `dwi_mapping.py`, `dicom_bridge.py`, `segmentation_ml.py`, the three
  body-mapping save helpers, `intracranial_tumor.py`, `corrections_mri.py` and the
  bvals/bvecs loading in the `dti` command. An unexpected error type now surfaces
  instead of being swallowed. Results are unchanged for every case the tests cover,
  including the regression suite.
- The NODDI model arrays (`odi_grid`, `ficvf_grid`, `dictionary`, `b_vals`, `b_vecs`)
  default to empty arrays, not `None`, until `build()` is called.

### Fixed

- **`calculate_fwe_dti` output changes for voxels with a non-finite b=0 signal.** They
  are now skipped. Before, such a voxel reused the tensor of the previous voxel (or
  raised on the first voxel), so its maps held a neighbour's values. They are now 0.
  Voxels with finite data are unchanged.
- `shape_features` no longer raises `IndexError` for a two-voxel mask. Two voxels lie on
  one line, so its four axis-based values are NaN (see "Changed").
- `shape_features` with a non-finite voxel spacing (NaN or inf) returns NaN for every
  feature and logs a warning. Before, it raised `LinAlgError` or a `RuntimeWarning`.
  Results for finite spacings are unchanged.
- `write_nifti_from_dicom(..., "")` no longer writes a stray file named `..nii` into the
  working directory. The empty path is meant to skip writing.
- Clearer errors instead of failures on `None`: a pipeline without a `results` section,
  a `ModelSpec` with no function (NNLS), MRS fitting with a custom basis but no
  `basis_names`, and an empty `images_te` list in `correct_dixon` now raise `ValueError`
  with a message. `estimate_brain_age` raises `ValueError`, not `TypeError`, when the
  model result holds no age.

## [4.3.0] - 2026-12-08

The batched solver from 4.2 now covers ADC fits too.  The default is
unchanged, so existing calls give the same results as 4.2.

### Added

- `solver="batched"` for `calculate_adc`, about 60× faster than `curve_fit` on
  one core.  It keeps the same log-linear start, bounds and failure rules, and
  agrees with the default solver to within the fit tolerance.  It is opt-in:
  the default stays `"scipy"`, so results do not change.

## [4.2.0] - 2026-12-08

A faster solver for the voxel-wise T1, T2, MOLLI and IVIM fits, opt-in with
`solver="batched"`.  The default is unchanged, so existing calls give the
same results as 4.1.

### Added

- `solver="batched"` for `calculate_t1` and `calculate_t2` (all curve-fit
  models), `fit_molli_t1` and `calculate_ivim`.  It is a vectorised
  Levenberg–Marquardt solver that fits every voxel at once:
  - 11–70× faster than `curve_fit` on one core;
  - agrees with the default solver to within the fit tolerance;
  - opt-in: the default stays `"scipy"`, so results do not change.
- `mri_suite.core.batch_fit`, the solver behind it:
  - `batch_least_squares` fits bounded nonlinear least squares for many
    independent rows of one model, with per-row bounds and constants;
  - `check_solver`.

## [4.1.0] - 2026-12-08

New features: a liver multi-peak fat model; cohort pipelines that read each
subject's acquisition settings from its own files and collect ROI statistics
into one table; an HTML QC report; and faster DCE, qMT, CEST and ASL fits.
Existing calls keep working.  **Upgrade notes:**

- **PDFF changes when the default fat spectrum is used.**
  `fit_pdff_complex_multipeak`, `fit_pdff_magnitude_multipeak` and
  `fit_pdff_ideal` now default to the corrected Hamilton 2011 liver spectrum
  (up to ~0.8 PDFF points).  Recompute results made with the default.
- DCE fits agree with 4.0 to within the optimiser's tolerance; qMT, CEST and
  ASL maps are bit-identical.
- `FAT_PEAKS_7` is deprecated (removed in 5.0); use `FAT_PEAKS_LIVER`.

### Added
- **Liver multi-peak fat model:** `liver_mapping.compute_pdff_dixon` accepts
  `fat_model="multi_peak"` (the Hamilton 2011 liver fat spectrum) or a custom
  list of `(relative_amplitude, hz_offset_at_3T)` peaks; it previously raised
  `NotImplementedError` for anything but `"single_peak"`.  Complex input uses
  the complex multi-peak fit (PDFF 0–1, field map); magnitude input uses the
  magnitude multi-peak fit (≥ 3 echoes at any spacing, PDFF ≤ 0.5).  On
  simulated 3 T liver the single-peak default reads true 0.20 / 0.40 as
  0.15 / 0.32; `"multi_peak"` recovers both.  The default stays
  `"single_peak"`, so existing calls are unchanged.
- `pdff_mapping.FAT_PEAKS_LIVER` (also top-level): the six-peak liver fat
  spectrum from Hamilton et al., NMR Biomed 2011;24:784, Table 3.
- **Pipelines: acquisition settings from the data.**  A step parameter can
  be `{from_sidecar: KEY}` (BIDS JSON sidecar of an input, or a `file:`),
  `{from_bval: INPUT}` or `{from_bvec: INPUT}`, with optional `scale` and
  `default`, so per-subject echo times, TIs, flip angles, TR and b-values
  come from each subject's own files.  A subject without the value is marked
  `missing` for that step.  The values are shown by `--dry-run`, are part of
  the rerun check and are recorded in `provenance.json` (`FromMetadata`).
- **Pipelines: cohort results table.**  A `results` section (`rois`: masks or
  label images with `labels`; optional `maps` per step; `file`) writes
  `cohort_results.csv` after every run: n, mean, SD, median, quartiles and
  range of each output map in each ROI for each subject.
  `Pipeline.collect_results()` and `mri-suite run --results-only` rebuild it
  from the outputs on disk.  The `map` column drops the `sub-XX[_ses-YY]_`
  prefix, so a map has the same name for every subject.
- **QC report:** `mri_suite.qc.report.cohort_report` (`Pipeline.report()`,
  `mri-suite run --report` / `--report-only`) writes `qc_report.html`, a
  self-contained page, and `qc_flags.csv`.  It shows:
  - flags for failed and missing steps, cohort outliers (robust z-score of
    subject ROI medians), ROIs with many non-finite values, missing or
    mismatched ROI files, and outputs made by different versions or from
    uncommitted code;
  - a subject × step status grid;
  - cohort strip plots;
  - a gallery of every map on a shared colour scale with the ROI outlined;
  - each step's provenance, including the values read per subject.

### Changed
- **Faster fits.**
  - Run on all CPU cores (`n_jobs=` or `MRI_SUITE_N_JOBS`, as for the other
    voxel-wise fits): DCE kinetic fits (`dce.fitting.fit`), qMT
    (`calculate_qmt`), the CEST Lorentzian fit (`fit_lorentzian`) and ASL
    multi-TI (`calculate_cbf(model="multi")`).  On 18 cores and 4,096 voxels
    they run 10–17× faster.
  - Also faster on one core:
    - The Tofts convolution is O(N) instead of building an (N−1)² decay
      matrix.  It is equal to the old one within 1e-15 relative, so fitted
      parameters agree with 4.0 to within the optimiser's tolerance: Kt, ve
      and vp within 1e-7 on simulated data, and within 1e-5 with
      `fit_delay=True`.
    - lmfit parameters are built once per fit instead of once per voxel.
    - The qMT lineshape is computed for all offsets in one array operation,
      giving bit-identical values.
  - qMT, CEST and ASL maps are bit-identical to 4.0.  Every one of these maps
    is the same whatever `n_jobs` is.

### Fixed
- `fit_lorentzian` stopped the whole map when one voxel's fit raised a
  `ValueError` (e.g. NaN in its Z-spectrum).  That voxel now keeps the start
  values, as a voxel whose fit does not converge already did.
- `fit_pdff_complex_multipeak` now passes `n_jobs` on when real-valued input
  sends it to the magnitude fit.

### Fixed (changes numerical outputs)
- **Default fat spectrum:** `fit_pdff_complex_multipeak`,
  `fit_pdff_magnitude_multipeak` and `fit_pdff_ideal` defaulted to
  `FAT_PEAKS_7`, labelled Hamilton 2011, which did not match the paper: it
  had a spurious 3.9 % peak at −4.2 ppm and a 1 % (not 4.7 %) peak at
  +0.6 ppm.  They now default to `FAT_PEAKS_LIVER`.  PDFF from calls that used
  the default changes by up to ~0.8 points (simulated liver, true 0.40:
  magnitude 0.392 → 0.400, complex 0.403 → 0.400).  Calls that pass
  `fat_peaks=` are unchanged.

### Deprecated (removed in 5.0)
- `FAT_PEAKS_7`: use `FAT_PEAKS_LIVER`.  It now returns the corrected
  spectrum, with a `DeprecationWarning`.

### Known issues
- `FAT_PEAKS_6`, labelled Bydder 2008, has not been checked against its
  source; treat it as unverified.

## [4.0.0] - 2026-12-07

Correctness fixes from a review of B1 mapping, magnetisation transfer, the
intracranial-tumour module and DCE, and removal of the APIs deprecated for 4.0.
**These fixes change numerical outputs** of the functions listed below; results
from earlier versions should be recomputed.  **Upgrade notes:**

- The 3.0 import paths of modules moved in 3.1 no longer import; use the new
  paths ("Upgrading" in the docs).  Top-level imports are unaffected.
- `calculate_ihmtr` now takes the dual-frequency image(s):
  `calculate_ihmtr(mt_pos, mt_neg, mt_dual, mt_off, ...)`.
- `correct_rician_bias(method="vst")` and `correct_noise_bias` are gone.
- DCE: TR may be given in ms or s, FixedT1 in ms or s; `fit()` returns an
  `AtBound` map; the DCE command line runs motion correction by default.
- Recompute DCE, DREAM B1, qMT, ihMTR and RANO results made with 3.x.

### Removed (deprecated since 3.1 / 3.2)
- **3.0 import paths of the modules moved in 3.1** (`mri_suite.fieldmaps.*`,
  `mri_suite.methods.*`, `mri_suite.processing.*`,
  `mri_suite.io.registration`, `mri_suite.io.atlas_registration`) and the
  import hook that redirected them (`mri_suite._moved`).  Importing one now
  raises `ModuleNotFoundError`, and pickles saved under an old path no longer
  load.  New paths: "Upgrading" in the docs.
- **`correct_rician_bias(method="vst")`:** use `"gudbjartsson"` (identical
  output).  Unknown methods are now rejected before the image is read.
- **`pdff_mapping.correct_noise_bias`** (also removed from the top-level
  `mri_suite` namespace): it moved PDFF the wrong way.  Pass `noise_sigma=` to
  the magnitude PDFF fit instead.

### Changed (breaking)
- **`calculate_ihmtr` takes the dual-frequency image(s):**
  `calculate_ihmtr(mt_pos, mt_neg, mt_dual, mt_off, ...)`.  It previously
  computed `(S+ − S−)/M0`, which is MT asymmetry and is 0 for real ihMT data.
  It now uses the Varma 2015 definition `(S+ + S− − S+− − S−+)/M0`; `mt_dual`
  is one dual-frequency image or the pair `(S+−, S−+)`.  Negative values
  (noise) are no longer clipped to 0.

### Fixed
- **`b1_mapping.dream`:** the flip angle used `arctan(√2·FID/STE)`; the DREAM
  signal model (Nehrke & Börner 2012) gives `arctan(√(2·STE/FID))`.  B1 maps
  from DREAM were wrong everywhere (e.g. true 0.8/1.0/1.2 came out as
  1.11/0.72/0.30).
- **B1 maps (`double_angle`, `afi`, `dream`):** background voxels are 0 again
  in `double_angle` (they were set to the lower clip, 0.3, which polluted
  `b1_stats`), and smoothing is normalised by the mask, removing a bias of up
  to −22 % at the brain edge with 5 mm smoothing.
- **`mt_mapping.calculate_qmt`:** the two-pool model used an inverted exchange
  rate (`kb = kf·F/(1−F)` instead of `kf·(1−F)/F`) and a wrong steady-state
  numerator; fits ran into the parameter bounds.  The model now matches the
  Bloch–McConnell steady state and recovers simulated F, kf and T2b.
- **`TumorMasks.from_brats_seg`:** label handling without label 4 assumed a
  scheme (1 = ET, 2 = TC, 3 = WT) that no BraTS release uses.  It now supports
  BraTS 2021 (4 = ET) and BraTS 2023 (3 = ET) via `convention=` (auto-detected
  by default), and always builds TC = NCR ∪ ET and WT = NCR ∪ ED ∪ ET.
- **`TumorMasks.bidim_product_mm2`:** now measures RANO's longest in-plane
  diameter and the longest perpendicular chord on the axial slice with the
  largest product.  It previously multiplied the two largest bounding-box
  extents, which could include the slice direction and overestimated oblique
  lesions.  New `bidim_diameters_mm()` and `longest_diameter_mm()`; the
  summary adds `longest_diam_mm_ET` and `perp_diam_mm_ET`.
- **`RANOAssessor`:**
  - RANO-BM thresholds (−30 % / +20 %) now apply to the sum of longest
    diameters (new `sum_longest_diam_mm` input), as in Lin 2015, not to the
    bi-dimensional product.
  - When RANO 2010 falls back to ET volume it now uses the volumetric
    thresholds (−65 % / +40 %) and warns, instead of the bi-dimensional ones.
  - Baselines below the 10 mm measurable-disease size (new
    `min_perp_diam_mm` input) are reported as `NonMeasurable` instead of PR/PD.
  - CR now requires `off_steroids=True` and a clinically stable patient, and
    complete disappearance (0) rather than any value ≤ 1.
  - Changes of exactly −50 % / +25 % (etc.) now meet the thresholds; a 1e-9
    denominator offset made them miss.
  - Results include `metric` and `measurable_baseline`.

### Fixed — DCE (changes numerical outputs)
- **Units:** TR is now held in seconds everywhere. `VFAImage` kept the DICOM
  value in ms, giving R10 in ms⁻¹ and concentrations ~1000× too low;
  `DCEImage.from_file` divided by 1000 even for BIDS sidecars already in
  seconds. TR > 1 is read as ms, FixedT1 values > 20 as ms. An explicit
  `FlipAngle` passed to `DCEImage.from_file` is now converted from degrees.
- **2CXM** used wrong eigenvalues and amplitudes; now follows Sourbron &
  Buckley (2011) and matches an ODE solve to ~1e-8.
- **Tofts / 2CXM convolution** is now exact for a piecewise-linear AIF on any
  time grid (previously approximate weights; small change on uniform grids).
- **Bolus delay** fitting never ran (its code sat inside the "no voxels
  converged" branch) and shifted the AIF the wrong way. It now fits per voxel;
  `tau` is reported in seconds. Goodness-of-fit maps use the delayed AIF.
- **Fit bounds:** every parameter was bounded to [0, 1], so Ktrans > 1 min⁻¹
  was clipped. Bounds are now model-specific (e.g. Kt ≤ 5, F ≤ 20) and a new
  `AtBound` map flags voxels that ended on a bound.
- **Parker AIF** ignored the contrast arrival and started at frame 0; it is now
  anchored at the last baseline frame and is zero up to it. The bi-exponential
  AIF is zero before t0.
- **Baseline frames:** `PreContrastIndex` is the last baseline frame, but S0
  excluded it; frames 0…index are now used (pipeline, `convert_dce_to_conc`,
  `beaumont`, semi-quantitative metrics). Automatic detection no longer walks
  back to frame 0 on a noisy baseline and never returns −1.
- **Saturated signal** (SPGR ratio ≥ 1) now gives NaN instead of a NaN R1
  being set to 0 (which produced Conc = −R10/r).
- **ChiSq** is normalised by noise estimated from the baseline concentration,
  not the raw signal.
- **iAUGC** dropped the last frame of its window.
- **Exchange-regime labels** were swapped: E = Kt/F < 0.3 is
  permeability-limited, > 0.7 flow-limited.
- **Patlak:** `contrast_index` was a free fitted parameter; it is now an input
  (default 0) and the pipeline passes the baseline index.
- **VFA T1:** a NaN anywhere crashed the fit, and skipped or failed voxels got
  a made-up R10; they are now NaN.
- **Study summary** dropped zero-valued estimates. `add_result()` takes a
  `mask`, keeps zeros inside it, and adds an `n_failed` column per parameter.

### Fixed — DCE crashes
- `DCE.run()` raised IndexError on every 3-D volume (Kt/ve conditioning mask)
  and KeyError for Patlak and 2CXM (kep).
- `DCEImage.from_file` failed when AcquisitionTime was a string or DICOM
  element.
- Semi-quantitative metrics crashed on any zero-baseline voxel.
- ROI erosion on a single-slice ROI removed the whole ROI; it now erodes
  in-plane and raises if nothing is left.
- Writing 4-D maps (binned IAUGCBN) failed on spacing/origin/direction.
- `QIBAParameters('9')` set `model` instead of `Model`.
- `aif_from_idif()` now takes `t=` (seconds); without it, it warns that t0, m1
  and m2 are in frames. `fit_aif()` tries several t0 starts.

### Changed — DCE
- CLI: motion correction now defaults to on, as in the library
  (`--no-motion-correction` to skip); `--motion-correction-options` accepts
  `key=value` and converts values to bools and numbers.
- The RF-spoiling T1 correction is marked experimental and warns when used: its
  form and coefficients are not verified against Preibisch & Deichmann (2009).
- The Beaumont AIF's citation (an unrelated magnetization-transfer paper) is
  removed; its source is marked unverified.

## [3.5.1] - 2026-12-07

Documentation, package metadata and a license.  No code changes: numerical
results are identical to 3.5.0.

### Added
- **License:** BSD 3-Clause (`LICENSE`), declared in the package metadata
  (`license = "BSD-3-Clause"`).  Earlier releases had no license.
- **Research-use-only note** in the README and on the documentation home page:
  mri-suite is not a medical device and is not for clinical decisions; outputs
  named in clinical terms (ARIA grades, steatosis and iron grades, RANO
  response, pseudoprogression) are research measurements.
- `tests/test_examples.py` now also checks the README's code samples against
  the installed package (imported names exist, calls match real signatures),
  as it already did for the examples and the notebook.

### Changed
- **README brought up to date** (it still described 2.0): module overview with
  the 16 missing modules, a Preprocessing section with samples for every
  preprocessing module, "What's new" for 3.0–3.5, and current testing,
  releasing, dependency, limitation and reference sections.  The docs home page
  intro is updated to match.
- **Package metadata:** current description, keywords, classifiers and project
  links (homepage, documentation, changelog, issues).

### Fixed
- README code samples imported from the pre-2.1 flat paths
  (`from corrections_mri import ...`), which were removed in 3.0; they now use
  the `mri_suite.` paths.
- The README quick start ran `pytest` after a plain `uv sync`, which does not
  install it; it now installs the `dev` extra.
- The README said every external tool (FSL, MRtrix3, gradunwarp) had a
  pure-Python fallback; it now says what each enables and the built-in
  alternative, if any (topup has none: use `method="fieldmap"` or `"syn"`).

## [3.5.0] - 2026-12-07

EPI distortion correction without a reverse phase-encode scan (fieldmap-less
SyN-SDC) and defacing; with these, the preprocessing plan is complete.  No API
breaks.  Three fixes alter results: maps and atlases warped with the
transforms saved by `register_to_template` / `register_longitudinal`
(previously misaligned), `register_to_template` with `moving_mask` (the mask
was ignored), and `correct_b0_distortion(method="fieldmap")` (previously
returned its input unchanged); see Fixed.

### Added
- **EPI distortion correction** (`mri_suite.preprocessing.distortion`):
  - `correct_distortion_syn`: fieldmap-less correction ("SyN-SDC", Wang et
    al. 2017; the approach fMRIPrep uses) for EPI with neither a field map nor
    a reverse phase-encode scan.  The EPI is registered to the subject's T1w
    with SyN restricted to the phase-encode axis; the warp, its Jacobian and
    an estimated field map (Hz) are returned.  On a synthetic head with a
    3-voxel frontal distortion the shift is recovered to 0.2 voxel on average
    and an undistorted EPI gets < 0.4 voxel.  It underestimates distortion in
    uniform tissue, where the registration has no edges to follow.
    Also `correct_b0_distortion(method="syn", t1w=...)`.
  - `correct_distortion_fieldmap` and `fieldmap_to_displacement`: field-map
    correction with the phase-encode polarity, image orientation and a
    Jacobian intensity correction; a field map on another grid is resampled.
- **Defacing** (`mri_suite.preprocessing.defacing`): `deface_image` removes
  the face with a plane tangent to the convex hull of the brain, moved out by
  a buffer (Quickshear, Schimke & Hale 2011).  Computed in world coordinates,
  so any voxel orientation works; 4-D images and masks on another grid are
  handled; the cut is recorded in the sidecar.  The brain mask comes from the
  caller or, with the optional antspynet, from `segment_brain_mask`.  A single
  plane keeps the forehead and may keep parts of the orbits.
- `examples/36_distortion_defacing_registration.py`.

### Fixed
- **Template and longitudinal registration saved unusable transforms.**
  `register_to_template` copied only the first file ANTs returned and named it
  `.h5`.  For SyN that is the warp without the affine, as a NIfTI that ANTs
  then cannot read under that name; the inverse was only the affine.
  `register_longitudinal` did the same with its transform (a renamed `.mat`,
  also unreadable).  Warping maps with `composite_transform`, `warp_maps`,
  `AtlasRegistration.warp_param_maps` and `warp_atlas_to_subject` therefore
  gave misaligned results: reapplying the saved transform to the subject
  image gave output correlating only 0.72 with the registration's own.  Both
  functions now save real composite transforms (forward and inverse);
  reapplying them reproduces the registration exactly.
- **`register_to_template` ignored `moving_mask`.**  It was passed to ANTs as
  `moving_image_mask`, which ANTs accepts and does not use; it is now passed
  as `moving_mask`.
- **`correct_b0_distortion(method="fieldmap")` never corrected anything.**
  The shift was divided by the voxel size in metres and multiplied by it in
  millimetres (500× too large for 2 mm voxels), and the displacement was saved
  as a plain 4-D image that ANTs did not apply, so the output equalled the
  input.  It now uses `correct_distortion_fieldmap`; on a synthetic 3-voxel
  distortion the error falls 7×.  The Jacobian intensity correction is new,
  and the output now changes wherever the field map is non-zero.

### Changed
- `correct_b0_distortion`: `method="synb0"`, listed in the docstring but never
  implemented, is gone from the documentation; use `method="syn"`.  The
  `brain_mask` argument is only used by `method="topup"`.

## [3.4.0] - 2026-12-06

Phantom and intensity calibration, and 4-D motion tools (motion correction,
framewise displacement, b-vector rotation, slice-dropout repair).  No API
breaks.  Two fixes alter results: fMRI motion parameters (previously matrix
entries, now rotations in radians and translations in mm) and DWI processed
with `correct_eddy_motion(method="ants")`, whose b-vectors are now rotated
and whose orientation is now kept; see Fixed.

### Added
- **Calibration** (`mri_suite.preprocessing.calibration`):
  - `fit_phantom_calibration` / `apply_calibration`: fit a scanner's bias in a
    quantitative map from phantom spheres of known value (built-in NIST /
    CaliberMRI 3 T T1 and T2 tables, or the phantom certificate's values), as
    a power law (default) or linear model, and correct subject maps with it.
    The calibration is a JSON-serialisable record (coefficients, spheres,
    errors before/after, label, date) and is written to the output sidecar.
    On a synthetic 1.08·T1^0.97 bias: sphere error 11.2 % → 0.8 %.
  - `calibrate_intensity`: match a follow-up scan's intensities to baseline by
    a robust linear fit or a quantile mapping of the masked distributions; no
    registration needed.
- **Motion and outliers for 4-D series** (`mri_suite.preprocessing.motion`):
  - `correct_motion`: rigid registration of every volume (Mattes mutual
    information, so multi-TI, multi-echo, ASL and DCE series with changing
    contrast align) with six parameters per volume, framewise displacement
    and a TSV of both.  A synthetic multi-TI series is recovered to within
    0.05 mm and 0.1°.
  - `rigid_register` (every voxel, fixed seed: repeatable, no spurious
    rotation from ANTs' default 20 % random sampling), `rigid_parameters`,
    `framewise_displacement` (Power 2012),
    `rotate_bvecs` (FSL convention, image orientation handled).
  - `detect_outliers` / `replace_outliers`: slice-wise signal dropouts and
    outlier volumes by robust z-scores against volumes of the same group
    (e.g. b-shell), and replacement from the group median.

### Fixed
- **fMRI motion parameters were matrix entries.**
  `fmri_analysis.estimate_motion` read ANTs' rigid transform as Euler
  parameters, but ANTs stores a 3×3 matrix and a translation (12 values), so
  the reported translations and rotations were rotation-matrix entries.  A
  subject lying still got FD ≈ 51 mm from volume 1, so `n_outliers`, the
  motion TSV and FD-based scrubbing were wrong.  It now uses
  `motion.rigid_parameters`, and registers with `motion.rigid_register`
  (repeatable, more accurate, somewhat slower).
- **DWI b-vectors were never rotated.**  The ANTs fallback of
  `correct_eddy_motion` (`method="ants"`) rotated b-vectors only if the
  optional `itk` package was importable — it is not a dependency — and
  silently skipped the rotation otherwise (with `itk`, it applied the forward
  matrix in world axes).  Tensor orientations and tractography were therefore
  biased wherever the subject moved.  It now uses `motion.rotate_bvecs`,
  and `motion.rigid_register` for the registration.
- **`correct_eddy_motion` (`method="ants"`) dropped the image orientation.**
  It rebuilt the geometry from a plain origin tuple, so oblique DWI came out
  with an identity direction matrix.  The output now keeps the input's
  orientation.

## [3.3.0] - 2026-12-06

Intensity normalization and spatial tools, and a fix to phase unwrapping.  No
API breaks.  Two changes alter numerical results: QSM and B0 maps where the
phase wrapped (unwrapping previously did nothing), and the fallback masks
built when no mask is passed; see Fixed and Changed.

### Added
- **Intensity normalization** (`mri_suite.preprocessing.normalization`), for
  weighted images (T1w, T2w, FLAIR) before radiomics, machine learning or
  group comparison:
  - `normalize_zscore` (optionally robust: median and MAD),
    `normalize_percentile`, `normalize_reference` (ratio to a reference
    tissue such as NAWM or muscle).
  - `normalize_whitestripe` (Shinohara 2014): z-score against normal-appearing
    white matter found from the histogram; no segmentation needed.
  - `fit_nyul_landmarks` / `apply_nyul` (Nyúl–Udupa 2000): learn histogram
    landmarks on a cohort, map new images onto them.  It corrects nonlinear
    scanner differences: on synthetic brains from three scanners with
    different nonlinear responses, tissue medians agree to within 0.15 on a
    0–100 scale, including a scanner not in the training set.
- **Spatial tools** (`mri_suite.preprocessing.spatial`), all keeping each
  voxel's position in the scanner:
  - `resample_image` to a voxel size or onto a reference grid (linear,
    nearest, label, B-spline, sinc, Gaussian; 4-D series volume by volume).
  - `reorient_image` to RAS, LPS or any axis code, in the NIfTI/nibabel
    convention.
  - `crop_to_mask` and `pad_image`, which restores the original grid exactly.
  - `foreground_mask`: head/body/phantom mask from an Otsu threshold, hole
    filling and the largest component, with no deep-learning dependency.
    `otsu_threshold` is public too.
  - `unwrap_phase`: least-squares (Laplacian) phase unwrapping with a
    cosine-transform solver (Ghiglia & Romero 1994).  It recovers a smooth
    phase exactly when neighbouring voxels differ by less than π.

### Changed
- **Fallback masks use `preprocessing.spatial.foreground_mask`** (Otsu
  threshold, closing, hole filling, largest component).  The masks built when
  no mask is passed thresholded at a fixed percentile of the nonzero voxels
  (10th–25th) although their comments said Otsu; with Rician noise in air
  filling most of the field of view that cut falls inside the noise, and the
  mask spills into the background.  On a synthetic head with ~75 % air the
  Dice against the true head rises from ~0.4 to 1.0 (B0, N4) and against the
  true brain from 0.38 to 0.94 (ARIA).  Results of these functions change
  when they build their own mask:
  - `mapping.fieldmaps.b0_mapping.dual_echo_gre` (`te1_mag` without `mask`):
    head mask, no erosion.
  - `preprocessing.corrections_mri.correct_bias_field` (N4 without `mask`):
    head mask, no erosion.
  - `segmentation.segmentation_ml` rodent brain extraction, Otsu fallback
    (rat, or mouse without the ANTsPyNet model): head mask eroded by 2 voxels.
  - `clinical.aria_analysis.ARIAAnalysis` without a brain mask: head mask
    eroded by 3 voxels.

  `qc.phantom_qc` geometric accuracy is unchanged: its threshold (half the
  mean phantom signal) is the ACR half-maximum edge definition, not an
  arbitrary percentile.

### Fixed
- **Phase unwrapping did nothing.**  `qsm_mapping.unwrap_phase` and the
  unwrapping in `b0_mapping` (`dual_echo_gre(unwrap=True)`, the default, and
  `triple_echo`) took the Laplacian of the *wrapped* phase directly, which
  returns the wrapped phase unchanged.  QSM inputs and B0 maps with more than
  one wrap (|ΔB0| > 1/(2·ΔTE), e.g. ±203 Hz at ΔTE = 2.46 ms) were wrong.  Both
  now use `spatial.unwrap_phase`; a synthetic ±480 Hz field is recovered to
  within 10⁻⁴ Hz.  **This changes QSM and B0 outputs** wherever the phase
  wrapped.  `qsm_mapping.unwrap_phase` keeps its signature (`voxel_size` is
  now unused).

## [3.2.0] - 2026-12-06

Denoising, and noise-floor corrections that match the noise model.  No
breaking changes: renamed and deprecated names still work, with a
`DeprecationWarning`, until 4.0.  Noise σ estimates change (they were low);
see Fixed.

### Added
- **Denoising** (`mri_suite.preprocessing.denoising`):
  - `denoise_mppca`: Marchenko–Pastur PCA denoising (Veraart 2016) of any 4-D
    series (DWI, multi-echo, multi-TI, fMRI, ASL, DCE), with a voxel-wise
    noise σ map.  On a synthetic DWI phantom it cuts the error ~4× and
    recovers σ to within ~3 %.
  - `denoise_nlmeans`: adaptive non-local means (ANTs, Rician-aware) for 3-D
    structural images.
  - `estimate_noise_sigma`: Gaussian σ from background air (Rayleigh maximum
    likelihood, automatic background detection) or from two repeated scans
    (NEMA difference method).
- `rician_bias_correct` and `correct_rician_bias(method="koay")`: inverts the
  exact Rician mean (Koay & Basser 2006), for data that already estimate the
  mean magnitude (denoised or averaged).  On 16-sample averages it removes the
  floor down to SNR ≈ 0.5 (residual ≤ 0.06σ), where √(M² − σ²) leaves 0.35σ.
- `correct_rician_bias(sigma=...)` accepts a voxel-wise σ map (array or NIfTI),
  e.g. the MP-PCA σ map, which handles parallel-imaging noise.
- `preprocess_dwi(run_denoise=True)` runs MP-PCA first, then the Koay Rician
  correction with the MP-PCA σ map (`rician_sigma="mppca"`, default) or one σ
  from the raw input's background air (`rician_sigma="auto"`).  Off by
  default, so existing pipelines are unchanged.
- `noise_sigma=` on `fit_pdff_3point`, `fit_pdff_multiecho` and
  `fit_pdff_magnitude_multipeak`: removes the Rician floor from each echo
  (√(M² − σ²)) before fitting, where the floor arises.  Magnitude multi-peak
  fit, SNR 8, PDFF 50 %: bias −4.9 → +0.1 points.  The result records
  `noise_corrected` and `meta["noise_sigma"]`.  Complex fits need none.

### Changed
- `correct_rician_bias` method `"vst"` is renamed `"gudbjartsson"`, the formula
  it always computed (√(M² − σ²), Gudbjartsson & Patz 1995); it was never
  Foi's variance-stabilising transform.  Results are unchanged.  The docstring
  now gives the correct noise model and when each method applies.

### Deprecated (removed in 4.0)
- `correct_rician_bias(method="vst")`: use `"gudbjartsson"` (identical output).
- `pdff_mapping.correct_noise_bias`: it subtracted per-echo σ² from fitted water
  and fat amplitudes, but the floor acts on the echoes, so it moved PDFF the
  wrong way (magnitude multi-peak, SNR 8, PDFF 10 %: −0.5 → −5.1 points).  Pass
  `noise_sigma=` to the fit instead.  It still runs, with a warning.

### Fixed
- **Noise σ estimates were low.**  Both change numerical outputs:
  - `pdff_mapping.estimate_noise_sigma` returned the SD of the lowest 15 % of
    voxels, without Rayleigh correction (≈ 0.66σ or less).  It now uses the
    Rayleigh estimator on automatically found background, so its σ is about
    1.5× larger.  `bootstrap_pdff_ci` intervals widen accordingly (they were
    too narrow).
  - `correct_rician_bias(sigma="auto")` divided the *median* of the image
    corners by the Rayleigh *mean* factor (≈ 6 % low) and could include
    tissue in tightly framed images; it now uses the same estimator.

### Known issues
- The MP-PCA σ map reads low where the signal is near zero in most volumes of
  a magnitude series (CSF at high b: ≈ 15 % low in simulation), so the Rician
  step leaves some floor there.  With uniform noise, `rician_sigma="auto"` is
  more accurate (CSF at b = 2000, truth 2.5: 15.5 with the σ map, 4.3 with
  background σ; `examples/33_denoising.py`).

## [3.1.0] - 2026-12-05

Modules regrouped so every package says what it holds.  No breaking changes:
the 3.0 paths of moved modules still import, with a `DeprecationWarning`,
until 4.0.  Numerical results are unchanged.

### Changed
- **Modules regrouped so every package says what it holds.**  The catch-all
  packages `fieldmaps/`, `methods/` and `processing/` are gone:
  - `mapping/` gains `fieldmaps/` (B0, B1), `hyperpolarized/` and `thermometry/`;
  - `analysis/` gains `radiomics`, `tractography` and `uncertainty`;
  - new packages `preprocessing/` (corrections), `segmentation/`,
    `simulation/` (synthetic MRI), `qc/` (phantom QC) and `registration/`
    (registration and atlas registration, moved out of `io/`);
  - `species_params` moved to `core/`.

  File names and functions are unchanged; numerical results are unchanged.
  The API reference pages follow the new packages.

### Deprecated
- The 3.0 paths of the moved modules (e.g. `mri_suite.processing.radiomics`)
  still import, with a `DeprecationWarning` naming the new path, until 4.0.
  There are no files at the old paths: one import hook (`mri_suite._moved`)
  redirects them, so old pickles and `mock.patch` targets keep working.
  Table in "Upgrading" in the docs.  Top-level imports are unaffected.

## [3.0.0] - 2026-12-05

Removes the deprecated pre-2.1 import paths, adds reference phantoms with
regression data and a documentation site, and fixes PDFF and clinical-module
results.  **Upgrade notes:**

- `mri_suite.mapping.<module>` flat paths no longer import; use the grouped
  paths (table in "Upgrading from 2.0").  Top-level imports are unaffected.
- Several fixes change numerical outputs (PDFF, liver LIC, CEM43, kPL,
  permutation-test p-values, phantom QC, radiomics shape features); see *Fixed*.

### Removed
- **Breaking:** the deprecated flat paths `mri_suite.mapping.<module>` (e.g.
  `mri_suite.mapping.t1_t2_mapping`) and the `mri_suite._compat` alias layer.
  Import from the grouped paths instead (`mri_suite.mapping.relaxometry.t1_t2_mapping`;
  table in "Upgrading from 2.0").  Top-level imports are unaffected.  Objects
  pickled under the old paths no longer load without remapping.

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
- `examples/32_cohort_pipeline.py`: a YAML cohort pipeline over a synthetic
  BIDS dataset (dry run, run, resume, outputs) and parallel voxel fitting.
- `tests/test_examples.py`: checks every `mri_suite` import and call in
  `examples/` and the notebook against the current API, and runs the
  self-contained examples (30, 32).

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
- **Clinical-module correctness fixes.**  Running the examples exercised
  modules whose tests had only re-checked the code's own formulas.  Each fix
  below was confirmed against an independent result (published equation, ODE
  solve or analytic phantom), and the new tests check against that, not the
  code.  **Outputs of every function listed change.**
  - `liver_mapping.estimate_lic` (`wood2005`, the default and the CLI
    default) applied Wood 2005 inverted, so every real liver read 40 mg/g
    ("massive").  Now LIC = 0.0254·R2\* + 0.202 (normal liver ≈ 1–1.5 mg/g).
    `st_pierre2005` is an R2 (spin-echo) calibration: it now inverts St
    Pierre's R2 curve, warns, and the `liver` CLI (which fits R2\*) rejects
    it.  `rydahl2018`'s citation pointed to an unrelated paper: its source is
    now marked unverified.  A log warning flags a `field_T` that does not
    match the calibration field.
  - `QuantSummary.add_t1_t2`, `add_dwi`, `add_asl` used the fit-quality
    masks (1 = failed voxel) as *inclusion* masks, so their statistics came
    from the failed voxels only.  They now exclude them.
  - `QuantSummary.add_*` for liver, cardiac, CEST, longitudinal,
    uncertainty, tractography, thermometry, phantom QC, MRSI, radiomics and
    ARIA looked for keys their modules never return and silently recorded
    nothing.  They now accept the modules' outputs and result classes (old
    dicts still work), and raise `ValueError` when nothing is recognised;
    shape mismatches with `roi_mask` raise.  CEST is stored in percent.  New
    `add_hp_mri`.
  - `mri_thermometry.compute_thermal_dose` had the Sapareto–Dewey R values
    swapped (R = 0.5 at ≥ 43 °C, 0.25 below): CEM43 was up to ~10⁵× too high.
  - `hyperpolarized_mri.simulate_hp_exchange` / `fit_kPL` used an inexact
    lactate update (18–28 % too high), so kPL fitted on real data was
    12–43 % low; now the exact two-site propagator (matches an ODE solve to
    1e-11).
  - `mrsi_mapping.correct_frequency_reference` shifted the ppm axis together
    with the spectrum, so it corrected nothing and returned a non-monotonic
    axis; it now shifts the spectrum on the fixed axis (`reference_ppm=`).
    `compute_metabolite_maps` integrated only the real part of complex input;
    it now uses the magnitude, like `integrate_peak`.
  - `physiological_noise`: cardiac and respiratory phases were FFT-resampled
    as wrapped sawtooths, collapsing towards π (RETROICOR cardiac regressors
    nearly constant).  Phases are now evaluated at the volume times (Glover
    2000); **respiratory phase now defaults to Glover's histogram method**
    (`method="hilbert"` keeps the old one).  RVT/HRV are interpolated instead
    of FFT-resampled (edge ringing up to +149 %).
  - `group_analysis.permutation_test` promised max-T FWER control but
    returned per-voxel, one-sided p-values that could be 0.  Now max-|t|
    FWER (Nichols & Holmes 2002), two-sided by default (`alternative=`,
    `alpha=`); `p_perm`/new `p_fwer` are FWER-corrected, new `p_uncorrected`.
  - `phantom_qc`: geometric accuracy read ≈0.86× the diameter (always
    failed) and now measures four diameters through the centroid;
    `measure_snr` applied the 0.655 Rayleigh factor to the wrong method
    (now NEMA MS 1); ghost ROIs defaulted outside the image and reported
    background as ghosting (now placed from the phantom); the ACR report no
    longer reports the phantom diameter as slice thickness.
  - `radiomics.shape_features` elongation/flatness were inverted (inertia
    tensor instead of IBSI covariance); `wavelet_features` ignored `level`
    (keys are now `wavelet_L<k>_<subband>_<stat>`).
  - `tractography.Tractogram.to_trk` crashed; it now saves (and
    `Tractogram.from_trk` loads) with documented coordinate spaces.
  - T1 inversion-recovery and T2\* fits returned 0 where noise made the
    starting offset negative (e.g. a TI at the signal null), and IR fits
    could stop in wrong local minima; starts are now kept within bounds with
    a polarity-restoring restart (Barral 2010).
  - Closed-form magnitude Dixon returned PDFF ≈ 0 without a warning when the
    first echo was opposed-phase: `compute_pdff_dixon` now checks the echo
    timing against `b0_T` and raises; `fit_pdff_multiecho`/`fit_pdff_3point`
    warn when the data look opposed-phase first.
  - `mri-suite qc` never printed the PIU (wrong key).
- **Examples 16–30 and the second half of the notebook did not run (since
  the first release).**  They called functions with argument names and
  functions that do not exist.  They now use the real API; example 30 is
  rewritten around the real CLI and runs on synthetic data.  Example 31
  describes the current PDFF methods, adds the magnitude multi-peak fit, uses
  echo times that start in phase, and no longer crashes saving maps.

### Known issues
- The closed-form magnitude PDFF methods (`fit_pdff_3point`,
  `fit_pdff_multiecho`, `compute_pdff_dixon`) assume a single fat peak and read
  about 0.06 low in real (multi-peak) fat at 3 T; use
  `fit_pdff_magnitude_multipeak` for quantitative magnitude work.
- `cardiac_mapping` still casts complex input to its real part (relevant for
  `fit_t2star`; `fit_molli_t1` expects signed real data anyway).
- The complex fits assume a smooth field map within `smooth_window`; a region
  with a sharp field discontinuity larger than the window can still swap.
- Awaiting a clinical decision (unchanged):
  - steatosis grading (`grade_hepatic_steatosis`, `grade_pdff`) applies the
    histology cut-offs 5/33/66 % directly to MRI-PDFF;
  - `aha_bullseye` draws the 16 segments in a non-standard orientation;
  - `pdff_mapping.estimate_noise_sigma` returns the raw background SD of a
    magnitude image (no Rayleigh correction, ≈0.66σ);
  - `compute_apparent_exchange_rate` divides the AUC ratio by TR, so AER
    depends on TR for the same physiology (as documented);
  - no verified 3 T LIC calibration (`rydahl2018` source unverified).
- `radiomics` `minor_axis_mm`/`least_axis_mm` use 2√λ (IBSI: 4√λ).
- `QuantSummary` ROI statistics skip exact-zero voxels, which can bias change
  maps (percent change, MTR asymmetry).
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

[Unreleased]: https://github.com/rajjjiiiiiii/mri_suite/compare/v4.5.1...HEAD
[4.5.1]: https://github.com/rajjjiiiiiii/mri_suite/compare/v4.5.0...v4.5.1
[4.5.0]: https://github.com/rajjjiiiiiii/mri_suite/compare/v4.4.0...v4.5.0
[4.4.0]: https://github.com/rajjjiiiiiii/mri_suite/compare/v4.3.0...v4.4.0
[4.3.0]: https://github.com/rajjjiiiiiii/mri_suite/compare/v4.2.0...v4.3.0
[4.2.0]: https://github.com/rajjjiiiiiii/mri_suite/compare/v4.1.0...v4.2.0
[4.1.0]: https://github.com/rajjjiiiiiii/mri_suite/compare/v4.0.0...v4.1.0
[4.0.0]: https://github.com/rajjjiiiiiii/mri_suite/compare/v3.5.1...v4.0.0
[3.5.1]: https://github.com/rajjjiiiiiii/mri_suite/compare/v3.5.0...v3.5.1
[3.5.0]: https://github.com/rajjjiiiiiii/mri_suite/compare/v3.4.0...v3.5.0
[3.4.0]: https://github.com/rajjjiiiiiii/mri_suite/compare/v3.3.0...v3.4.0
[3.3.0]: https://github.com/rajjjiiiiiii/mri_suite/compare/v3.2.0...v3.3.0
[3.2.0]: https://github.com/rajjjiiiiiii/mri_suite/compare/v3.1.0...v3.2.0
[3.1.0]: https://github.com/rajjjiiiiiii/mri_suite/compare/v3.0.0...v3.1.0
[3.0.0]: https://github.com/rajjjiiiiiii/mri_suite/compare/v2.1.0...v3.0.0
[2.1.0]: https://github.com/rajjjiiiiiii/mri_suite/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/rajjjiiiiiii/mri_suite/releases/tag/v2.0.0
