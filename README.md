# mri-suite

> Version: see `mri-suite --version` or `mri_suite.__version__` (derived from git tags). Changes: [CHANGELOG.md](CHANGELOG.md).

A unified quantitative MRI analysis suite: relaxometry, diffusion, perfusion
(DCE, DSC, ASL), magnetisation transfer and CEST, spectroscopy, susceptibility
and field mapping, body and cardiac mapping, fMRI, and clinical tools (ARIA,
tumours), with a full preprocessing toolkit (artifact corrections, denoising,
normalization, calibration, motion, distortion correction, defacing),
registration, deep-learning segmentation, synthetic MRI and YAML cohort
pipelines.  Every map keeps its input's geometry and records its provenance.
Managed with [uv](https://docs.astral.sh/uv/) for reproducible environments.

Documentation: [rajjjiiiiiii.github.io/mri_suite](https://rajjjiiiiiii.github.io/mri_suite/).

<!-- --8<-- [start:research-use] -->
> **Research use only.** mri-suite is research software.  It is not a medical
> device, has not been cleared or approved by any regulator (such as the FDA, or
> under the EU MDR), and must not be used for diagnosis, treatment or other
> clinical decisions.  Outputs named in clinical terms (ARIA grades, steatosis
> and iron grades, RANO response, pseudoprogression classification) are
> research measurements, not clinical findings.
<!-- --8<-- [end:research-use] -->

---

## Contents

- [Quick start](#quick-start)
- [Module overview](#module-overview)
- [Cohort pipelines and parallel fitting](#cohort-pipelines-and-parallel-fitting)
- [Installation](#installation)
- [Modules in detail](#modules-in-detail)
  - [T1 / T2 / T1ρ / T2ρ relaxometry](#t1--t2--t1ρ--t2ρ-relaxometry)
  - [Diffusion — ADC, IVIM, DTI, DKI, NODDI, FWE-DTI](#diffusion)
  - [DCE-MRI pharmacokinetics](#dce-mri-pharmacokinetics)
  - [ASL perfusion](#asl-perfusion)
  - [Magnetisation transfer](#magnetisation-transfer)
  - [MR spectroscopy](#mr-spectroscopy)
  - [Synthetic MRI](#synthetic-mri)
  - [ARIA safety monitoring](#aria-safety-monitoring)
  - [Preprocessing](#preprocessing)
  - [Registration and atlas ROI extraction](#registration-and-atlas-roi-extraction)
  - [Deep-learning segmentation (ANTsPyNet)](#deep-learning-segmentation-antspynet)
  - [Species adaptation](#species-adaptation)
  - [BIDS output](#bids-output)
  - [fMRI analysis](#fmri-analysis)
- [What's new](#whats-new)
- [Example scripts](#example-scripts)
- [Versioning, provenance and releases](#versioning-provenance-and-releases)
- [Testing](#testing)
- [Dependencies](#dependencies)
- [Known limitations](#known-limitations)
- [References](#references)
- [License](#license)

---

## Quick start
<!-- --8<-- [start:quickstart] -->

```bash
# 1. Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Clone the suite
git clone https://github.com/rajjjiiiiiii/mri_suite.git
cd mri_suite

# 3. Create the virtual environment (core dependencies + test tools)
uv sync --extra dev

# 4. Activate the environment
source .venv/bin/activate

# 5. Run a quick sanity check
uv run pytest tests/ -q

# 6. Command-line use
uv run mri-suite --help
```

Results go to stdout. Log messages go to stderr and show warnings by default.
Add `-v` for progress messages, `-vv` for debug detail, or `-q` for errors only
(for example `uv run mri-suite t1 scan.nii.gz ... -v`).

Optional extras:

```bash
uv sync --extra dl      # ANTsPyNet deep-learning segmentation (TensorFlow)
uv sync --extra accel   # Numba JIT (NODDI speedup)
uv sync --extra notebook  # JupyterLab
uv sync --extra docs    # documentation site: uv run mkdocs serve
```

Extras are not cumulative across `uv sync` calls: list every extra you want in
one command (`uv sync --extra dev --extra docs`), or a later plain `uv sync`
removes them.
<!-- --8<-- [end:quickstart] -->

---

## Module overview
<!-- --8<-- [start:overview] -->

**Package layout** (import paths):

```
mri_suite/
  core/            io (load/save with geometry + provenance), provenance, fitting,
                   parallel, species_params
  pipeline         YAML cohort pipelines (`mri-suite run`)
  io/              dicom_bridge, bids_output
  registration/    registration, atlas_registration
  preprocessing/   corrections_mri, denoising, normalization, spatial, calibration,
                   motion, distortion, defacing
  mapping/
    relaxometry/     t1_t2_mapping
    diffusion/       dwi_mapping, noddi_mapping
    perfusion/       asl_mapping, dsc_mapping        (DCE-MRI: mri_suite.dce)
    exchange/        mt_mapping, cest_mapping
    spectroscopy/    mrs_mapping, mrsi_mapping
    body/            liver_mapping, pdff_mapping, cardiac_mapping
    susceptibility/  qsm_mapping
    fieldmaps/       b0_mapping, b1_mapping
    hyperpolarized/  hyperpolarized_mri
    thermometry/     mri_thermometry
  dce/             DCE-MRI pharmacokinetics
  segmentation/    segmentation_ml
  simulation/      synthetic_mri
  analysis/        fmri_analysis, group_analysis, longitudinal, physiological_noise,
                   radiomics, tractography, uncertainty
  qc/              phantom_qc
  clinical/        aria_analysis, intracranial_tumor, study_summary
```

e.g. `from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t1`.
Top-level names (`from mri_suite import calculate_t1`) also work.  Five large
modules are packages split by task (`segmentation_ml`, `corrections_mri`,
`study_summary`, `intracranial_tumor`, `dce.classes`); import from the module
path as before, for example
`from mri_suite.preprocessing.corrections_mri import correct_bias_field`.  The pre-2.1
flat paths (`mri_suite.mapping.t1_t2_mapping`) and the 3.0 paths of modules
that moved in 3.1 (`fieldmaps/`, `methods/` and `processing/` were split up;
registration left `io/`) have been removed.  See "Upgrading" in the docs for
every move.

**Image geometry.** Every map is written in the physical space of its input:
spacing, origin *and* orientation.  Functions that take only NumPy arrays
(thermometry, hyperpolarized ¹³C, MRSI metabolite maps, group statistics) accept
`geometry=` — a reference NIfTI path or `mri_suite.core.ImageGeometry`.

| Module | What it does | Key outputs |
|--------|-------------|-------------|
| `t1_t2_mapping.py` | T1, T2, T1ρ, T2ρ relaxometry (10 models) | T1/T2 maps (ms), MWF, IEWF |
| `dwi_mapping.py` | ADC, IVIM, DTI, DKI, FWE-DTI | MD, FA, AD, RD, ficvf, ODI, K |
| `noddi_mapping.py` | NODDI, AMICO-style: ficvf, ODI and free water fitted together per voxel, fibre axis from a tensor fit | ficvf, ODI, fiso, fibre axis |
| `dce/` | Full DCE-MRI pharmacokinetic pipeline | Ktrans, ve, kep, vp, IAUGCBN |
| `asl_mapping.py` | pCASL, PASL, multi-TI CBF mapping | CBF map (mL/100g/min), ATT |
| `dsc_mapping.py` | DSC perfusion: ΔR2\*, automatic AIF, SVD deconvolution | CBF, CBV, MTT maps |
| `qsm_mapping.py` | QSM from multi-echo GRE phase: unwrapping, background removal, dipole inversion | χ map (ppm) |
| `b0_mapping.py` / `b1_mapping.py` | B0 field maps (dual/triple-echo GRE, EPI) and B1+ maps (double angle, AFI, DREAM) | B0 (Hz, rad/s), B1+ ratio map |
| `mt_mapping.py` | MTR, ihMTR, qMT two-pool fitting | MTR (%), F, kf, T2f |
| `mrs_mapping.py` | LCModel-style MRS basis fitting | NAA, Cr, Cho concentrations and ratios |
| `synthetic_mri.py` | Analytical contrast synthesis from T1/T2/PD | SE, IR, FLAIR, STIR, GRE, bSSFP, DWI |
| `aria_analysis.py` | ARIA-E and ARIA-H detection and grading | Lesion masks, grade, clinical action |
| `corrections_mri/` | 12 MRI corrections (N4, Gibbs, Rician bias, distortion, eddy, Dixon…) and the `preprocess_dwi` chain | Corrected NIfTI series |
| `denoising.py` | MP-PCA (4-D) and non-local means (3-D) denoising, noise σ from background or two scans | Denoised series, σ map |
| `normalization.py` | Z-score, percentile, reference-tissue, WhiteStripe and Nyúl–Udupa intensity normalization | Normalized weighted images, landmark models |
| `spatial.py` | Resample, reorient, crop/pad, Otsu foreground mask, Laplacian phase unwrapping | Regridded images, masks, unwrapped phase |
| `calibration.py` | Phantom-based calibration of quantitative maps (NIST spheres), cross-session intensity calibration | Calibrated maps, JSON calibration record |
| `motion.py` | Rigid motion correction of 4-D series, framewise displacement, b-vector rotation, slice-dropout detection and repair | Corrected series, motion TSV, FD, outlier masks |
| `distortion.py` | EPI distortion correction from a field map, or without one (SyN-SDC) | Undistorted EPI, shift / field map |
| `defacing.py` | Quickshear-style face removal before data sharing | Defaced image, removed-voxel mask |
| `registration.py` | ANTs normalisation, longitudinal registration, atlas ROI extraction | Warped maps, composite transforms, ROI CSVs |
| `atlas_registration.py` | `AtlasRegistration` workflow: register, warp maps, ROI table, bilateral merge, atlas to subject | ROI tables (CSV), warped maps and atlases |
| `segmentation_ml/` | 31 wrappers around ANTsPyNet pre-trained models (brain, tissue, lesion, structure, rodent and lung) | Brain mask, tissue labels, parcellations |
| `species_params.py` | Physical constants for human / NHP / rodent | ASL, DCE, NODDI, N4 parameters |
| `bids_output.py` | BIDS-compliant derivative output | BIDS NIfTIs + JSON sidecars |
| `fmri_analysis.py` | Task GLM, resting-state (ALFF/fALFF, ReHo, seed FC), motion QC | Beta/t/Z maps, ALFF, ReHo, FD, DVARS |
| `radiomics.py` | First-order, GLCM (Haralick), shape (IBSI), wavelet texture features | Feature dicts, `RoiRadiomics` class, CSV export |
| `group_analysis.py` | Voxelwise t-test, permutation FWER, FDR (BH/Bonferroni), TFCE, paired change | p-maps, corrected maps, Cohen's d, effect-size labels |
| `cest_mapping.py` | CEST/APT Z-spectrum, WASSR B0 correction, MTR_asym, Lorentzian fitting | Z-spectrum, APT* map, B0 shift, pool amplitudes |
| `pdff_mapping.py` | PDFF from multi-echo GRE: 3-point and multi-echo Dixon, multi-peak fat, complex fits (IDEAL-T2\*), T1 and noise bias, CRLB, bootstrap CIs | PDFF, R2\*, field map, uncertainty maps |
| `liver_mapping.py` | Hepatic PDFF (Dixon), R2\* fitting, LIC (Wood 2005; Rydahl unverified), clinical grading | PDFF map, R2\* map, LIC map, steatosis/iron grade |
| `cardiac_mapping.py` | MOLLI/ShMOLLI T1, T2\* log-linear, ECV, AHA 16-segment bullseye | T1 map (ms), T2\* map, ECV map, polar bullseye figure |
| `physiological_noise.py` | RETROICOR cardiac/respiratory phase, HRV, RVT, nuisance regression | Cleaned BOLD, regressor matrix, R² map |
| `tractography.py` | FACT and RK4 deterministic DTI tractography, tract profile, bundle stats | Streamline list, FA/metric profiles, bundle summary dict |
| `phantom_qc.py` | ACR phantom QC (SNR, PIU, geometric accuracy, ghosting) + NIST sphere T1/T2 | Pass/fail flags, ratio maps, per-sphere % error |
| `mri_thermometry.py` | PRF-shift and T1-based thermometry, CEM43 thermal dose, drift correction | ΔT maps (°C), CEM43 map, lethal-dose mask |
| `hyperpolarized_mri.py` | HP 13C Bloch-McConnell kPL fitting, AER, T1-relaxation correction | kPL map, kPL std map, AUC-ratio map, HPResult |
| `mrsi_mapping.py` | MRSI FID processing: apodisation, FFT, B0 referencing, metabolite integration | NAA/Cr/Cho maps, ratio maps, MRSIResult |
| `uncertainty.py` | Bootstrap and Monte Carlo CIs for parameter maps, Gaussian error propagation | CI maps, bootstrap distributions, UncertaintyResult |
| `longitudinal.py` | % change, Z-score, annualised rate, Jacobian determinant, ROI summary | Change maps, Z maps, fold/expansion masks, ROI table |
| `intracranial_tumor/` | Tumour sub-regions, rCBV, pseudoprogression, RANO, growth kinetics | Volumes, diameters, response category |
| `study_summary/` | `QuantSummary`: per-subject, per-ROI statistics from any module in one tidy CSV | Study CSV, CoV, ICC |
| `dicom_bridge.py` | DICOM series reading, tag extraction, rescale, echo-time grouping, NIfTI write | Pixel stacks, acq-param dicts, TE-sorted volumes, NIfTI files |
| `pipeline.py` | YAML cohort pipelines over a BIDS dataset, with resume and provenance | Per-step outputs, `pipeline_summary.tsv` |
| `__main__.py` | `mri-suite` / `python -m mri_suite` command line (12 subcommands, including `run`; `-v`/`-q` set the log level) | Runs any module from the command line with NIfTI I/O |
<!-- --8<-- [end:overview] -->

---

## Cohort pipelines and parallel fitting
<!-- --8<-- [start:pipelines] -->

### Running a study: `mri-suite run`

Describe the steps once in a YAML file and run them for every subject and
session of a BIDS dataset ([`examples/pipeline.yaml`](https://github.com/rajjjiiiiiii/mri_suite/blob/master/examples/pipeline.yaml)):

```yaml
name: relaxometry
root: /data/study                     # BIDS dataset: sub-*/[ses-*/]...
steps:
  - name: t1
    function: mapping.relaxometry.t1_t2_mapping.calculate_t1
    inputs:  {input_image: "{subject_dir}/anat/{prefix}_*IRT1.nii.gz"}
    params:  {model: ir4, acq_params: {ti: [100, 300, 600, 1000, 2000, 3000]}}
  - name: adc
    function: mapping.diffusion.dwi_mapping.calculate_adc
    inputs:  {input_image: "{subject_dir}/dwi/{prefix}_dwi.nii.gz"}
    params:  {b_vals: [0, 500, 1000]}
```

```bash
mri-suite run pipeline.yaml --dry-run            # check functions, arguments and input files
mri-suite run pipeline.yaml --jobs 4             # 4 subjects at a time
mri-suite run pipeline.yaml --participant 01 07  # just these subjects
mri-suite run pipeline.yaml --force              # rerun finished steps too
mri-suite run pipeline.yaml --results-only       # rebuild the cohort results table
mri-suite run pipeline.yaml --report             # also write the HTML QC report
mri-suite run pipeline.yaml --report-only        # QC report from the outputs on disk
mri-suite run pipeline.yaml -q                   # warnings only (-qq: errors only; -v: debug)
```

`run` logs its progress (INFO) by default; `-v` and `-q` move one level from there.

- **Checked before anything runs:** unknown functions, misspelled or missing
  arguments, and unknown `{placeholders}` stop the run with a list of problems.
- **Outputs** go to `<root>/derivatives/mri-suite/<subject>[/<session>]/<step>/`,
  with a BIDS `dataset_description.json`, a copy of the pipeline file, and a
  per-subject `pipeline.log`.
- **Provenance and resume:** each finished step writes `provenance.json`
  (version, git commit, parameters, input SHA-256s).  A rerun skips steps whose
  function, settings and input files are unchanged, so an interrupted cohort
  run picks up where it stopped.
- **Missing scans** mark that step `missing` for that subject; other steps and
  subjects carry on.  A failing fit is recorded as `failed` with its error.
- **Summary:** `pipeline_summary.tsv` lists every subject × step with its status,
  run time and output folder.
- **Acquisition settings from the data:** any parameter can be read per subject
  from the input's BIDS JSON sidecar or FSL `.bval`/`.bvec` instead of being
  written into the pipeline, so subjects scanned with different echo times,
  TIs or b-values run from one file:

  ```yaml
  params:
    acq_params: {ti: {from_sidecar: InversionTime, scale: 1000}}   # s -> ms
    b_vals: {from_bval: input_image}
    tr: {from_sidecar: RepetitionTime, file: "{subject_dir}/anat/{prefix}_T1w.json"}
  ```

  A list input gives one value per file; `default:` covers a missing key.
  Otherwise a subject without the value is marked `missing` for that step.
  The values read are shown by `--dry-run`, are part of the rerun check and
  are recorded in `provenance.json`.
- **Cohort results table:** a `results` section gives the ROI statistics
  (n, mean, SD, median, quartiles, range) of every step's output maps for
  every subject in one tidy `cohort_results.csv`, one row per subject × map × ROI:

  ```yaml
  results:
    rois:
      tumour: "{subject_dir}/anat/{prefix}_label-tumour_mask.nii.gz"
      organs: {path: "{root}/derivatives/seg/{subject}/{prefix}_dseg.nii.gz",
               labels: {1: liver, 2: spleen}}
    maps: {t1: "*-t1.nii.gz", adc: "*-adc.nii.gz"}   # default: every NIfTI output
  ```

  It is rebuilt after every run, and on demand with `--results-only`.  Missing
  ROI files or mismatched grids give a row with a `note`, not an error.
- **QC report:** `--report` / `--report-only` (or `Pipeline.report()`) write
  `qc_report.html`, one self-contained page to review or archive:
  - **Flags**, also saved as `qc_flags.csv`:
    - failed and missing steps;
    - cohort outliers (robust z-score of each subject's ROI median, from 5 subjects up);
    - ROIs with many NaN/inf values, or whose mask is missing or on another grid;
    - outputs made by different versions or from uncommitted code.
  - **Run status:** a subject × step grid.
  - **Cohort plots:** one strip plot per map and ROI.
  - **Map gallery:** every subject's maps on one colour scale per map, with the ROI outlined.
  - **Provenance:** each step's settings, the values read per subject, and the software versions.

The same from Python: `Pipeline.from_yaml("pipeline.yaml").run(jobs=4)` returns
the summary as a DataFrame (`from mri_suite.pipeline import Pipeline`).

### Parallel voxel-wise fits

The per-voxel curve fits run on all CPU cores through
`mri_suite.core.parallel.map_voxels`:
- T1, T2, T1ρ and T2ρ;
- MOLLI;
- ADC and IVIM;
- PDFF;
- DCE (Tofts, extended Tofts, Patlak, 2CXM);
- qMT;
- CEST Lorentzian;
- ASL multi-TI.

Results are identical to a serial run.  On an 18-core machine:

| Fit | Voxels | Before | After |
|---|---|---|---|
| MOLLI T1 | 8,192 | 27.9 s | 2.3 s |
| T1 (IR, 4-parameter) | 8,192 | 8.9 s | 1.6 s |
| IVIM | 8,192 | 5.0 s | 0.46 s |
| ADC | 8,192 | 3.8 s | 0.36 s |
| qMT | 4,096 | 23.6 s | 2.0 s |
| CEST Lorentzian (3 pools) | 4,096 | 7.2 s | 0.66 s |
| DCE extended Tofts | 4,096 | 6.5 s | 0.37 s |
| DCE Tofts | 4,096 | 5.1 s | 0.40 s |
| ASL multi-TI | 4,096 | 2.4 s | 0.23 s |

DCE and qMT are also faster on one core (1.7× and 2.5×): the Tofts
convolution is now O(N), and the qMT lineshape is computed for all
offsets at once.

Control the number of worker processes with the `n_jobs=` argument of those
functions or the `MRI_SUITE_N_JOBS` environment variable (`1` = serial).
Volumes under 2,000 voxels always run serially.  During `mri-suite run --jobs N`
each subject's fits share the remaining cores.

### Batched solver (opt-in)

`calculate_t1`, `calculate_t2`, `fit_molli_t1`, `calculate_adc` and
`calculate_ivim` take `solver="batched"`.  Instead of calling `curve_fit` voxel by voxel, it fits
every voxel at once with a vectorised Levenberg–Marquardt solver
(`mri_suite.core.batch_fit.batch_least_squares`).  It uses the same model,
bounds, starting values and restarts.  For IVIM it also keeps the same two
stages.

```python
calculate_t1("sub01_IR.nii.gz", "ir4", {"ti": ti}, solver="batched")
fit_molli_t1("sub01_MOLLI.nii.gz", ti_ms, solver="batched")
```

On one core:

| Fit | Voxels | `scipy` | `batched` |
|---|---|---|---|
| T1 IR 4-parameter | 4,096 | 3.5 s | 0.25 s |
| T1 IR 2-parameter | 4,096 | 2.1 s | 0.16 s |
| T1 Look-Locker | 4,096 | 2.7 s | 0.24 s |
| T1 saturation recovery | 4,096 | 1.9 s | 0.04 s |
| T1 VFA | 4,096 | 3.2 s | 0.05 s |
| T2 spin echo | 4,096 | 1.8 s | 0.04 s |
| T2* with offset | 4,096 | 3.4 s | 0.06 s |
| MOLLI T1 | 8,192 | 4.2 s | 0.06 s |
| ADC | 8,192 | 2.5 s | 0.04 s |
| IVIM | 8,192 | 5.8 s | 0.11 s |

On these synthetic tests the maps agree with the default solver to within
the fit tolerance:
- The median per-voxel difference is below 1e-5.
- Fewer than 0.5 % of voxels differ by more than 0.1 %, and standard errors
  agree as well.
- Accuracy against the true values is the same.

Where a fit is poorly determined the two solvers can stop at different
points, and neither is consistently better.  Examples are magnitude
inversion recovery near a signal null, IVIM D* at low SNR, and voxels with
no signal.  The default stays `"scipy"` in 4.x so existing results do not
change.  `n_jobs` has no effect on the batched solver.  The
multi-exponential NNLS model (`t2me`) always uses its own solver.
<!-- --8<-- [end:pipelines] -->

---

## Installation
<!-- --8<-- [start:install] -->

**Requirements:** Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/)

```bash
uv sync                         # core: every mapping, preprocessing and analysis module
uv sync --extra dl              # + ANTsPyNet segmentation
uv sync --extra accel           # + numba (NODDI 3–5× faster)
uv sync --extra dl accel        # both
uv sync --all-extras            # everything including dev tools and notebook
uv sync --extra docs            # + documentation site: uv run mkdocs serve
```

**Optional system tools** (wrapped by mri-suite when available in PATH):

| Tool | Used by | Without it | Install |
|------|---------|------------|---------|
| FSL `topup` | `correct_b0_distortion(method="topup")` | `method="fieldmap"` (measured field map) or `method="syn"` (no extra scan) | [fsl.fmrib.ox.ac.uk](https://fsl.fmrib.ox.ac.uk) |
| FSL `eddy_openmp` | `correct_eddy_motion` | `method="ants"`: rigid motion correction with b-vector rotation | [fsl.fmrib.ox.ac.uk](https://fsl.fmrib.ox.ac.uk) |
| MRtrix3 `mrdegibbs` | `correct_gibbs_ringing(use_mrtrix=True)` | Built-in local subvoxel-shift method (the default) | [mrtrix.org](https://www.mrtrix.org) |
| HCP `gradient_unwarp.py` | `correct_gradient_nonlinearity(method="coefficients")` | `method="warp"` with a precomputed displacement field | [github.com/Washington-University/gradunwarp](https://github.com/Washington-University/gradunwarp) |

None is required; FSL is recommended for DWI.
<!-- --8<-- [end:install] -->

---

## Modules in detail
<!-- --8<-- [start:methods] -->

### T1 / T2 / T1ρ / T2ρ relaxometry

```python
from mri_suite.mapping.relaxometry.t1_t2_mapping import calculate_t1, calculate_t2, calculate_t1rho, calculate_t2rho
import numpy as np

# T1 — 4-parameter inversion recovery (most common clinical method)
out = calculate_t1("sub01_IR.nii.gz", model="ir4",
                   acq_params={"ti": [100, 300, 600, 1000, 2000, 3000]})
# out["t1"]    — T1 map (ms)
# out["t1std"] — uncertainty (ms)
# out["t1msk"] — quality mask

# T1 — Variable Flip Angle (fast, requires B1 map at 3T)
out = calculate_t1("sub01_VFA.nii.gz", model="vfa",
                   acq_params={"fa_deg": [2, 5, 10, 15, 20], "tr_ms": 4.2})

# T1 — Look-Locker / MOLLI (cardiac)
out = calculate_t1("sub01_MOLLI.nii.gz", model="ll",
                   acq_params={"ti": [100, 200, 400, 800, 1200, 1800]})

# T2 — multi-echo NNLS with myelin water fraction
out = calculate_t2("sub01_MSE.nii.gz", model="t2me", acq_params={
    "te":             list(range(10, 330, 10)),   # 32 echoes at 10ms spacing
    "t2_grid":        np.logspace(np.log10(1), np.log10(2000), 60),
    "mwf_cutoff_ms":  40.0,    # myelin water: T2 < 40ms
    "iewf_cutoff_ms": 200.0,   # IE water: 40–200ms
})
# Additional out keys: "mwf" (myelin water fraction), "iewf"

# T1ρ and T2ρ spin-lock relaxometry
out = calculate_t1rho("sub01_SL.nii.gz", tsl=[5, 15, 30, 60, 100])
out = calculate_t2rho("sub01_SL.nii.gz", tsl=[5, 15, 30, 60, 100])
```

**Available T1 models:** `ir4`, `ir2`, `sr`, `vfa`, `ll`, `t1rho`
**Available T2 models:** `t2se`, `t2s` (T2\*), `t2p` (T2-prep), `t2me`, `t2rho`

---

### Diffusion

```python
import numpy as np
from mri_suite.mapping.diffusion.dwi_mapping import (
    calculate_adc, calculate_ivim, calculate_dti,
    calculate_dki, calculate_fwe_dti,
)
from mri_suite.mapping.diffusion.noddi_mapping import NODDIModel, calculate_noddi

b_vals = np.loadtxt("sub01.bval")
b_vecs = np.loadtxt("sub01.bvec").T   # FSL: (3,N) → transpose → (N,3)

# Mono-exponential ADC
out = calculate_adc("sub01_DWI.nii.gz", b_vals=[0, 500, 1000])

# IVIM (two-stage: D from high-b, then f and D* jointly)
out = calculate_ivim("sub01_DWI.nii.gz",
                     b_vals=[0, 10, 20, 50, 100, 200, 400, 800, 1000],
                     ivim_split_b=200)
# out keys: D, D_star, f, D_msk

# DTI — requires ≥6 non-collinear directions + b=0
out = calculate_dti("sub01_DTI.nii.gz", b_vals=b_vals, b_vecs=b_vecs)
# out keys: MD, FA, AD, RD, tensor (6 elements)

# DKI — requires b ≥ 2000 s/mm² for kurtosis sensitivity
out = calculate_dki("sub01_DWI.nii.gz",
                    b_vals=[0, 500, 1000, 2000, 3000])
# out keys: adc, K (kurtosis), mk (mean kurtosis)

# FWE-DTI — free water elimination via IRLS
out = calculate_fwe_dti("sub01_DTI.nii.gz",
                         b_vals=b_vals, b_vecs=b_vecs, d_free=3.0e-3)
# out keys: f_free, MD, FA, AD, RD (all free-water corrected)

# NODDI — build the kernels once per protocol, reuse across subjects
model = NODDIModel(n_odi=20, n_ficvf=20,
                   d_par=1.7e-3)   # 1.5e-3 NHP, 1.2e-3 rodent
model.build(b_vals, b_vecs)
out = calculate_noddi("sub01_NODDI.nii.gz",
                      b_vals=b_vals, b_vecs=b_vecs, model=model)
# out keys: ficvf, ODI, fiso, fibre_dir (fibre axis per voxel, from a tensor fit)
# model.predict(ficvf, odi, fiso, fibre_dir) gives the model signal, e.g. to simulate data
```

---

### DCE-MRI pharmacokinetics

```python
from mri_suite.dce import DCE, init_params, get_relaxivity, StudySummary
from mri_suite.dce.aif_fitting import fit_aif
from mri_suite.dce.qc import recirculation_index, annotate_exchange_regime

params = init_params()

# Contrast agent
params["Relaxivity"] = get_relaxivity("Gd-DTPA", field_T=3.0)  # 4.5 mM⁻¹s⁻¹

# Kinetic model
params["Model"] = "Standard"   # "Standard" (Tofts) or "Extended" (+ vp)
params["AIF"]   = "Parker"     # or "Checkley", "Yankeelov", "BiExp", "IDIF"

# Corrections
params["B1Correction"]["enabled"]            = True
params["B1Correction"]["file"]               = "b1_map.nii.gz"
params["RFSpoilingCorrection"]["enabled"]    = True
params["RFSpoilingCorrection"]["phi0_deg"]   = 117.0
params["MotionCorrection"]["enabled"]        = True
params["BolusDelay"]["enabled"]              = True
params["SpatialInit"]["enabled"]             = True
params["FitRetry"]["enabled"]                = True
params["ModelSelection"]["enabled"]          = True   # AIC-based Std vs Ext Tofts
params["ExchangeAnnotation"]["enabled"]      = True

# Tissue ROI
params["ROI"]["enabled"] = True
params["ROI"]["file"]    = "roi_tumor.nii.gz"

dce    = DCE("sub01_DCE.nii.gz", vfa="sub01_VFA.nii.gz", params=params)
result = dce.run(contrast_tp=4, iaugcbn_bins=[(0, 30), (30, 60), (60, 90)])

# Write parameter maps
result.write_maps(outdir="./out/", prefix="sub01_")
result.write_iaugcbn_bins(outdir="./out/")

# Semi-quantitative metrics (no T1 or AIF required)
result.compute_semiquant(signal_4d=dce.DCE.array,
                         contrast_index=4, outfile="./out/semiquant.csv")

# Bi-exponential IDIF fitting
import numpy as np
t  = result.inputs.t
cp = result.inputs.Cp
cp_fit, aif_params, fig = fit_aif(t, cp, smooth_window=3, plot=True)

# Study-level summary with CoV and ICC
summary = StudySummary()
summary.add_result(result, subject_id="sub01", roi_label="Tumor",
                   timepoint_id="BL")
summary.write("study_summary.csv")
icc = summary.compute_icc("Kt")   # ICC(2,1) across subjects
```

**Kinetic models:** Standard Tofts, Extended Tofts, Patlak, Two-Compartment Exchange (2CXM)
**AIF options:** Parker (human), Checkley / Yankeelov / Beaumont (preclinical), bi-exponential IDIF

---

### ASL perfusion

```python
from mri_suite.mapping.perfusion.asl_mapping import calculate_cbf
from mri_suite.core.species_params import get_asl_constants

# Single-PLD pCASL (human, 3T — Alsop et al. 2015 defaults)
out = calculate_cbf(
    "sub01_ASL.nii.gz",
    model      = "pcasl",
    acq_params = {
        "pld_s":    1.8,
        "tau_s":    1.8,
        "m0_image": "sub01_M0.nii.gz",
    },
    cbf_max = 200.0,   # mL/100g/min — use 250 (NHP) or 500 (rodent)
)

# Species-appropriate constants
c = get_asl_constants("nhp", field_T=3.0)
out = calculate_cbf("macaque01_ASL.nii.gz", model="pcasl",
                    acq_params={"pld_s": 1.2, "tau_s": 1.5,
                                "m0_image": "macaque01_M0.nii.gz",
                                "t1b_s": c["t1b_s"],   # 1.40 s
                                "alpha": c["alpha"]},   # 0.85
                    cbf_max=c["cbf_max"])                # 250

# Multi-TI (simultaneous CBF + arterial transit time)
out = calculate_cbf("sub01_ASL_multiTI.nii.gz", model="multi",
                    acq_params={
                        "ti_s":     [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
                        "tau_s":    1.8,
                        "m0_image": "sub01_M0.nii.gz",
                    })
# out keys: cbf, att (arterial transit time), cbf_msk
```

> **Species note:** always supply `t1b_s`, `alpha`, and `cbf_max` from
> `species_params.get_asl_constants()` for NHP and rodent data.
> The module defaults are human 3T values.

---

### Magnetisation transfer

```python
from mri_suite.mapping.exchange.mt_mapping import calculate_mtr, calculate_ihmtr, calculate_qmt

# Simple MTR — (M0 - Msat) / M0 × 100%
out = calculate_mtr("sub01_MT_on.nii.gz", "sub01_MT_off.nii.gz")

# ihMTR — single- minus dual-frequency saturation, myelin-specific
out = calculate_ihmtr("sub01_MT_pos.nii.gz",
                       "sub01_MT_neg.nii.gz",
                       "sub01_MT_dual.nii.gz",
                       "sub01_MT_off.nii.gz")

# Quantitative MT — two-pool Ramani/Sled model from Z-spectrum
out = calculate_qmt(
    "sub01_Zspec.nii.gz",
    offsets_ppm = [1, 2, 5, 10, 20, 50, 1000],
    b0_hz       = 3.0 * 42.577e6,   # 3T ¹H Larmor frequency
)
# out keys: F (bound pool fraction), kf (exchange rate s⁻¹), T2f (s)
```

---

### MR spectroscopy

```python
from mri_suite.mapping.spectroscopy.mrs_mapping import load_mrs_fid, fit_mrs_spectrum

# Load FID (.rda, NIfTI-MRS, or .npy)
fid, header = load_mrs_fid("sub01_voxel.rda")

# Fit LCModel-style basis (NAA, Cr, Cho, mI, Glx, Lac)
result = fit_mrs_spectrum(fid, header=header, ppm_range=(0.5, 4.2))
# result["concentrations"]  — relative amplitudes
# result["ratios"]          — NAA/Cr, Cho/Cr, NAA/Cho, mI/Cr, Glx/Cr
# result["snr"]             — signal-to-noise estimate
# result["lw_hz_fitted"]    — NAA linewidth (Hz)
```

---

### Synthetic MRI

```python
from mri_suite.simulation.synthetic_mri import SyntheticMRI

# Build from quantitative maps
syn = SyntheticMRI.from_maps(
    t1_map  = "sub01_T1map.nii.gz",   # ms
    t2_map  = "sub01_T2map.nii.gz",   # ms
    pd_map  = "sub01_PDmap.nii.gz",   # optional
    t2s_map = "sub01_T2starmap.nii.gz",  # for GRE
    adc_map = "sub01_ADCmap.nii.gz",     # for DWI
)

# Species / field-specific auto-TI (FLAIR/STIR)
syn_nhp = SyntheticMRI(T1=t1_arr, T2=t2_arr, PD=pd_arr,
                        species="nhp", field_T=3.0)

# Synthesise any contrast
flair   = syn.synthesise("FLAIR", TR=9000, TE=90)    # TI auto-computed
t2w     = syn.synthesise("SE",    TR=5000, TE=80)
gre     = syn.synthesise("GRE",   TR=50,   TE=5, FA=70)

# What TI nulls CSF for this species?
ti = syn.null_ti("CSF", TR=9000)   # uses species_params automatically

# Write all 8 standard clinical contrasts at once
out = syn.write_standard_contrasts("./synthetic/", subject_id="sub01")
# T1w_SE, T2w_SE, PDw_SE, FLAIR, STIR, T2w_GRE, T1w_GRE, DWI_b1000
```

---

### ARIA safety monitoring

```python
from mri_suite.clinical.aria_analysis import ARIAAnalysis, run_aria_study
from mri_suite.segmentation.segmentation_ml import enhance_aria_analysis

# Single subject — longitudinal (preferred)
aria = ARIAAnalysis(
    flair_fu   = "sub01_ses-W8_FLAIR.nii.gz",
    swi_fu     = "sub01_ses-W8_SWI.nii.gz",
    t1w        = "sub01_ses-W8_T1w.nii.gz",
    flair_bl   = "sub01_ses-BL_FLAIR.nii.gz",  # baseline subtraction
    swi_bl     = "sub01_ses-BL_SWI.nii.gz",
    outdir     = "./aria/sub01/",
    subject_id = "sub01",
    session_id = "W8",
)

# Optionally upgrade brain mask + NAWM with DL models (requires --extra dl)
enhance_aria_analysis(aria, t1_image="sub01_T1w.nii.gz",
                      flair_image="sub01_FLAIR.nii.gz",
                      outdir="./aria/dl/", run_wmh=True)
# After enhance_aria_analysis(), aria.dl_masks is automatically used by run()

result = aria.run()
# result.aria_e["grade"]   → "None" / "Mild" / "Moderate" / "Severe"
# result.aria_h["grade"]   → 0 – 4
report = aria.write_report(result)  # JSON + CSV

# Cohort study (multi-subject, multi-session)
cohort_results = run_aria_study(subjects=[...], outdir="./aria_study/")
```

**ARIA-E grading** (Sperling 2011 / FDA 2023): `None` / `Mild` / `Moderate` / `Severe`
**ARIA-H grading**: `Grade 0–4` by microhemorrhage count; siderosis → Grade 4
**Clinical actions**: `CONTINUE` / `CAUTION` / `WITHHOLD` / `DISCONTINUE`

---

### Preprocessing

`mri_suite.preprocessing` holds artifact corrections, denoising, intensity
normalization, spatial tools, calibration, motion and outlier handling for 4-D
series, distortion correction and defacing.  Each function takes a NIfTI path
(or an array), keeps the input's geometry, and with `outdir=` writes its output
with a JSON sidecar recording what was done.

#### Artifact corrections

```python
from mri_suite.preprocessing.corrections_mri import (
    correct_bias_field, correct_gibbs_ringing, correct_rician_bias,
    correct_b0_distortion, correct_eddy_motion, correct_dixon,
    correct_physiological_noise, preprocess_dwi,
)
from mri_suite.core.species_params import get_species_params

# N4ITK bias field correction
params = get_species_params("rodent", field_T=9.4)
out = correct_bias_field("rat01_T2w.nii.gz",
                          shrink_factor=params["corrections"]["shrink_factor"],  # 2
                          n_iterations=[50, 50, 50, 50])
# out["corrected_image"], out["bias_field"] (a flat field, ≈ 1 everywhere, means success)

# Recommended DWI pipeline — runs in the correct order:
# [MP-PCA] → Gibbs → Rician → N4(b=0) → B0 distortion (topup) → Eddy
out = preprocess_dwi(
    dwi_image  = "sub01_DTI.nii.gz",
    bval_file  = "sub01_DTI.bval",
    bvec_file  = "sub01_DTI.bvec",
    outdir     = "./corrected/",
    blip_up    = "sub01_blipup_b0.nii.gz",
    blip_down  = "sub01_blipdown_b0.nii.gz",
    run_gibbs  = True,
    run_rician = True,
    run_n4     = True,
    run_b0     = True,
    run_eddy   = True,   # FSL eddy if in PATH, else ANTs rigid motion correction
    run_denoise = True,  # MP-PCA first; its σ map then drives the Rician step
)
# out["final_dwi"], out["final_bvecs"], out["intermediate_files"]

# 2-point Dixon fat/water separation
out = correct_dixon([("sub01_TE1.nii.gz", 2.46),   # in-phase (ms)
                     ("sub01_TE2.nii.gz", 1.23)],  # opposed-phase (ms)
                    method="2point")
# out["water_image"], out["fat_image"], out["fat_fraction"]
```

**All 12 corrections:**

| # | Function | When to apply |
|---|----------|--------------|
| 1 | `correct_gibbs_ringing` | DWI, quantitative T2, NNLS — **first in DWI chain** |
| 2 | `correct_rician_bias` | DWI (high b), T2 NNLS — **before any model fitting** |
| 3 | `correct_bias_field` | Every anatomical acquisition — use `shrink_factor=2` for rodent |
| 4 | `correct_gradient_nonlinearity` | Multi-site studies, radiosurgery |
| 5 | `correct_b0_distortion` | All EPI (DWI, fMRI, DSC): `method="topup"`, `"fieldmap"` or `"syn"` (no extra scan) |
| 6 | `correct_eddy_motion` | All DTI / NODDI / DKI — **last geometric correction** |
| 7 | `correct_nyquist_ghost` | EPI when N/2 ghost visible |
| 8 | `correct_bssfp_banding` | Balanced SSFP (cardiac, musculoskeletal) |
| 9 | `correct_slice_timing` | 2-D multi-slice fMRI |
| 10 | `correct_b0_drift` | Acquisitions > 15 min |
| 11 | `correct_dixon` | Body MRI fat quantification |
| 12 | `correct_physiological_noise` | BOLD fMRI (RETROICOR) |

#### Denoising, normalization and spatial tools

```python
from mri_suite.preprocessing.denoising import denoise_mppca, estimate_noise_sigma
from mri_suite.preprocessing.normalization import (
    apply_nyul, fit_nyul_landmarks, normalize_whitestripe,
)
from mri_suite.preprocessing.spatial import (
    foreground_mask, reorient_image, resample_image,
)

# Noise σ from background air (Rayleigh-corrected) and MP-PCA denoising of a 4-D series
sigma = estimate_noise_sigma("sub01_dwi.nii.gz")
den = denoise_mppca("sub01_dwi.nii.gz", outdir="./prep/")
# den["denoised"], den["sigma_map"] (voxel-wise σ), den["n_components"]

# WhiteStripe: normal-appearing white matter to mean 0, SD 1
ws = normalize_whitestripe("sub01_T1w.nii.gz", mask="sub01_brainmask.nii.gz", contrast="T1")

# Nyúl–Udupa: learn histogram landmarks on a cohort, then apply to each scan
landmarks = fit_nyul_landmarks(["sub01_T2w.nii.gz", "sub02_T2w.nii.gz", "sub03_T2w.nii.gz"])
std = apply_nyul("sub04_T2w.nii.gz", landmarks)          # std["normalized"]

# Regrid, reorient and mask without deep learning
iso = resample_image("sub01_T2w.nii.gz", voxel_size=1.0, outdir="./prep/")
ras = reorient_image("sub01_T2w.nii.gz", "RAS", outdir="./prep/")
head = foreground_mask("sub01_T2w.nii.gz")["mask"]     # Otsu + morphology
```

#### Calibration, motion and outliers

```python
from mri_suite.preprocessing.calibration import (
    apply_calibration, calibrate_intensity, fit_phantom_calibration,
)
from mri_suite.preprocessing.motion import correct_motion, detect_outliers

# Calibrate T1 maps against the NIST system phantom (built-in reference values)
cal = fit_phantom_calibration("phantom_T1map.nii.gz", sphere_masks=sphere_masks,
                              quantity="T1", field_T=3.0, label="scanner A")
fixed = apply_calibration("sub01_T1map.nii.gz", cal, outdir="./cal/")
# cal is plain JSON: save it and re-measure after hardware or software changes

# Match a follow-up scan's intensities to baseline (no registration needed)
fu = calibrate_intensity("sub01_ses-2_T2w.nii.gz", "sub01_ses-1_T2w.nii.gz")

# Rigid motion correction of any 4-D series (ASL, DCE, multi-TI, multi-echo)
mc = correct_motion("sub01_asl.nii.gz", outdir="./mc/")
# mc["motion_params"] (mm, rad), mc["fd"] (Power 2012), <stem>_motion.tsv

# Slice dropouts and outlier volumes, compared within b-shells
out = detect_outliers("sub01_dwi.nii.gz", groups=bvals)
```

#### Distortion correction and defacing

```python
from mri_suite.preprocessing.defacing import deface_image
from mri_suite.preprocessing.distortion import (
    correct_distortion_fieldmap, correct_distortion_syn,
)

# With a measured field map (rad/s): shift along PE + Jacobian intensity correction
fm = correct_distortion_fieldmap("sub01_dwi.nii.gz", "sub01_fieldmap.nii.gz",
                                 phase_encoding_dir="j", total_readout_time=0.05)

# With no field map and no reverse phase-encode scan: SyN restricted to the PE axis
sdc = correct_distortion_syn("sub01_dwi.nii.gz", "sub01_T1w.nii.gz",
                             phase_encoding_dir="j", total_readout_time=0.05,
                             outdir="./sdc/")
# sdc["corrected"], sdc["fieldmap_hz"] (check it for plausibility)

# Remove the face before sharing data (keeps the brain plus a 10 mm buffer)
dfc = deface_image("sub01_T1w.nii.gz", brain_mask="sub01_brainmask.nii.gz",
                   outdir="./share/")
```

Prefer FSL topup when a reverse phase-encode b=0 exists, then a measured field
map; the fieldmap-less correction is the fallback for data with neither.

---

### Registration and atlas ROI extraction

```python
from mri_suite.registration.registration import (
    register_to_species_template, extract_atlas_rois_species,
    register_longitudinal, apply_transform,
)

# Normalise to species-appropriate template
reg = register_to_species_template(
    moving_image = "macaque01_T1w.nii.gz",
    template     = "NMT_v2.0_sym.nii.gz",   # download from afni.nimh.nih.gov/NMT
    outdir       = "./reg/",
    species      = "nhp",         # sets BIDS space-label to NMT2 automatically
    subject_id   = "macaque01",
)

# Apply warp to parameter maps
apply_transform("macaque01_Ktmap.nii.gz",
                transform=reg["composite_transform"],
                reference="NMT_v2.0_sym.nii.gz",
                outdir="./reg/", subject_id="macaque01")

# Extract ROI statistics using species-matched atlas labels
roi_values = extract_atlas_rois_species(
    param_map = "macaque01_Ktmap_NMT2.nii.gz",
    atlas     = "D99_atlas_v2.nii.gz",
    species   = "nhp",     # uses built-in D99 partial label set
    stat      = "mean",    # or "median", "std", "p05", "p95"
)

# Longitudinal registration (follow-up → baseline)
long = register_longitudinal(
    baseline_image = "sub01_ses-BL_T1w.nii.gz",
    followup_image = "sub01_ses-FU_T1w.nii.gz",
    outdir         = "./longitudinal/",
)
# long["difference_map"] — (follow-up − baseline) NIfTI
```

**Species templates and atlases:**

| Species | Template | Atlas | Download |
|---------|----------|-------|---------|
| Human | MNI152 NLin2009cAsym | DKT (84 cortical) / HOA (48 subcortical) | FSL / fMRIPrep |
| NHP macaque | NMT v2.0 symmetric | D99 v2.0 / CHARM v1 | [afni.nimh.nih.gov/NMT](https://afni.nimh.nih.gov/NMT) |
| Rat | Waxholm Space v4 | 76 brain regions | [nitrc.org](https://www.nitrc.org/projects/whs-sd-atlas) |
| Mouse | DSURQE 40 µm | Allen CCFv3 (582 regions) | [wiki.mouseimaging.ca](https://wiki.mouseimaging.ca) |

---

### Deep-learning segmentation (ANTsPyNet)

Requires `uv sync --extra dl` (antspynet + TensorFlow). Model weights
download automatically on first call and are cached in `~/.keras/`.

```python
from mri_suite.segmentation.segmentation_ml import (
    segment_brain, segment_tissues, segment_nawm,
    segment_wmh, segment_hippocampus, compute_cortical_thickness,
    parcellate_dkt, parcellate_subcortical, segment_pvs,
    estimate_brain_age, segment_tumor, super_resolve,
    augment_image, segment_vessels, segment_cerebellum,
    segment_rodent_brain, segment_mouse_parcellation,
)

# Brain extraction — modalities: t1, t2, flair, bold, fa
result = segment_brain("sub01_T1w.nii.gz", modality="t1")
# result["brain_mask"], result["masked_image"], result["probability_map"]

# Six-tissue Deep Atropos (CSF, cortical GM, WM, deep GM, brainstem, cerebellum)
result = segment_tissues("sub01_T1w.nii.gz")
# result["wm_mask"], result["gm_mask"], result["csf_mask"], result["segmentation"]

# WMH — four models: "antsxnet" (default), "sysu", "hypermapp3r", "shiva"
result = segment_wmh("sub01_FLAIR.nii.gz", t1_image="sub01_T1w.nii.gz")
# result["wmh_mask"], result["wmh_volume_ml"], result["wmh_count"]

# Hippocampal subfields (DeepFLASH, 11 MTL regions)
result = segment_hippocampus("sub01_T1w.nii.gz", t2_image="sub01_T2w.nii.gz")

# Cortical thickness (DiReCT via DL tissue segmentation)
result = compute_cortical_thickness("sub01_T1w.nii.gz")

# DKT 84-region cortical parcellation (no atlas file needed)
result = parcellate_dkt("sub01_T1w.nii.gz")

# Brain tumour segmentation (BraTS: ET / TC / WT)
result = segment_tumor(flair_image="sub01_FLAIR.nii.gz",
                        t1ce_image="sub01_T1ce.nii.gz")

# MRI super-resolution (2× upscaling before segmentation)
result = super_resolve("sub01_T1w.nii.gz", scale=2)

# Mouse-specific models
brain  = segment_rodent_brain("mouse01_T2w.nii.gz", species="mouse", modality="t2")
parc   = segment_mouse_parcellation("mouse01_T2w.nii.gz")   # Allen CCFv3

# Data augmentation for model training
aug = augment_image("train_T1w.nii.gz", segmentation="train_labels.nii.gz",
                    n_augmentations=8, outdir="./augmented/")
```

---

### Species adaptation

```python
from mri_suite.core.species_params import get_species_params, get_tissue_relaxation

# Full parameter set for a species and field strength
p = get_species_params("nhp", field_T=3.0)
print(p["asl"]["t1b_s"])              # 1.40 s (vs human 1.65)
print(p["asl"]["cbf_max"])            # 250 mL/100g/min (vs human 200)
print(p["dce"]["relaxivity"])         # 4.5 mM⁻¹s⁻¹
print(p["noddi"]["d_par"])            # 1.5e-3 mm²/s (vs human 1.7e-3)
print(p["corrections"]["shrink_factor"])  # 3 (vs human 4; rodent must be 2)
print(p["dce"]["aif_recommendation"]) # "IDIF" (Parker only for human)

# Key species differences
# ─────────────────────────────────────────────────────────
# Parameter          Human/3T  NHP/3T   Rodent/9.4T
# Blood T1 (s)       1.65      1.40     1.45
# CBF max (mL/100g)  200       250      500
# pCASL alpha        0.85      0.85     0.65
# NODDI d_par (e-3)  1.7       1.5      1.2
# N4 shrink_factor   4         3        2  ← CRITICAL for rodent
# Gd-DTPA r1 (3T)   4.5       4.5      3.5 (at 9.4T)
# AIF recommendation Parker    IDIF     IDIF

# Tissue T1/T2 at any field (for synthetic MRI, FLAIR TI, etc.)
wm = get_tissue_relaxation("nhp", field_T=3.0, tissue="WM")
# {"T1_ms": 850, "T2_ms": 75, "T2s_ms": 40}
```

---

### BIDS output

```python
from mri_suite.io.bids_output import BIDSWriter

writer = BIDSWriter("./derivatives/qMRI/", pipeline_name="mri-suite")
writer.write_dataset_description(name="qMRI Study", authors=["Smith, J."])

# Write a single map
writer.write_map(arr=kt_array, spacing=(1.5, 1.5, 4.0), origin=(0, 0, 0),
                 subject_id="01", session_id="BL",
                 suffix="Ktmap", space="individual", desc="StandardTofts",
                 meta={"Units": "min-1", "ContrastAgent": "Gd-DTPA"})

# Write all maps from a DCEResult at once
writer.write_maps_from_dict(
    maps       = result.maps,
    spacing    = result.header["Spacing"][:3],
    origin     = result.header["Origin"][:3],
    subject_id = "01",
    session_id = "BL",
)
```

Output structure:
```
derivatives/qMRI/
  dataset_description.json
  sub-01/ses-BL/anat/
    sub-01_ses-BL_space-individual_desc-StandardTofts_Ktmap.nii.gz
    sub-01_ses-BL_space-individual_desc-StandardTofts_Ktmap.json
    sub-01_ses-BL_space-individual_desc-StandardTofts_vemap.nii.gz
    ...
```

---

### fMRI analysis

```python
from mri_suite.analysis.fmri_analysis import BOLDPreprocessor, glm_first_level, compute_alff, compute_reho, seed_correlation

# ── Resting-state preprocessing pipeline ────────────────────────────────────
prep = BOLDPreprocessor(
    bold_image   = "sub01_task-rest_bold.nii.gz",
    tr_s         = 2.0,
    outdir       = "./fmri/sub01/",
    wm_mask      = "sub01_wm_mask.nii.gz",   # from segment_tissues()
    csf_mask     = "sub01_csf_mask.nii.gz",
    do_motion    = True,    # ANTs rigid registration, saves motion params
    do_scrub     = True,    # FD > 0.5 mm or DVARS > 1.5% censored
    do_regress   = True,    # WM + CSF + motion parameter regression
    do_filter    = True,    # 0.01–0.10 Hz Butterworth bandpass
)
result = prep.run()
# result["clean_bold"]  — (x,y,z,T_keep) preprocessed BOLD
# result["fd"]          — framewise displacement per volume (mm)
# result["scrub_mask"]  — boolean keep-mask
# result["tsnr"]        — temporal SNR map of cleaned data

# ── ALFF / fALFF ────────────────────────────────────────────────────────────
alff = compute_alff(
    result["clean_bold"], tr_s=2.0,
    mask    = result["brain_mask"],
    low_hz  = 0.01,
    high_hz = 0.10,
)
# alff["alff"]   — amplitude of low-frequency fluctuations
# alff["falff"]  — fractional ALFF (ratio to total power)

# ── Regional Homogeneity (ReHo) ─────────────────────────────────────────────
reho = compute_reho(
    result["clean_bold"],
    mask = result["brain_mask"],
    nn   = 27,   # 26-connectivity (full 3×3×3 cube)
)
# reho["reho"]  — Kendall's W map in [0, 1]

# ── Seed-based functional connectivity ──────────────────────────────────────
pcc_mask = ...   # (x, y, z) boolean mask for posterior cingulate cortex
fc = seed_correlation(result["clean_bold"], seed_mask=pcc_mask,
                      mask=result["brain_mask"])
# fc["r_map"]   — Pearson r map
# fc["z_map"]   — Fisher-z map

# ── First-level task GLM ─────────────────────────────────────────────────────
events = [
    {"onset_s": 10.0, "duration_s": 20.0, "condition": "visual"},
    {"onset_s": 60.0, "duration_s": 20.0, "condition": "visual"},
    {"onset_s": 35.0, "duration_s": 20.0, "condition": "motor"},
]
glm_out = glm_first_level(
    bold_image  = "sub01_task-localiser_bold.nii.gz",
    events      = events,
    tr_s        = 2.0,
    confounds   = result["motion_params"],   # (T, 6) optional
    ar1_whiten  = True,    # Worsley & Friston 1995 AR(1) pre-whitening
    outdir      = "./glm/sub01/",
)
# glm_out["z_maps"]["visual"]   — Z-statistic map for the visual condition
# glm_out["beta_maps"]["motor"] — beta estimate map
# glm_out["design_matrix"]      — (T, C) design matrix
```

**Pipeline steps and thresholds:**

| Step | Default | Override parameter |
|------|---------|--------------------|
| Motion correction | ANTs rigid (6-DOF) | `do_motion=False` to skip |
| FD scrubbing threshold | 0.5 mm | `fd_thresh` |
| DVARS scrubbing threshold | 1.5 % signal | `dvars_thresh` |
| Minimum contiguous run | 4 volumes | `min_contiguous` in `scrub_volumes()` |
| Bandpass | 0.01–0.10 Hz | `low_hz`, `high_hz` |
| Global signal regression | Off | `include_global_signal=True` |
<!-- --8<-- [end:methods] -->

---

## What's new

Full details, including every fix that changes numerical results, are in
[CHANGELOG.md](CHANGELOG.md).

| Release | Highlights |
|---------|-----------|
| **4.5.1** | Fix release for wrong values that came without a warning. **Changes numerical results:** `calculate_qsm` now gives χ in ppm (it was in radians, about 8× too large at 3 T and TE 10 ms); `SyntheticMRI.from_acquisition` no longer reads long T1 as about 1280 ms; voxels whose fit failed are NaN in `fit_lorentzian` and 0 in `from_acquisition`, not start values; and `read_dicom_series` gives the first series' voxel size for a folder with several series. Voxel-wise fits log how many voxels failed, and missing DICOM spacing is warned about. |
| **4.5** | Fix release. Every example and the tutorial notebook run end to end in CI on synthetic data, and the bugs this found are fixed: single-file NIfTI VFA input, DCE `SpatialInit` with a tissue ROI, the rat brain mask without ANTsPyNet, `fit_aif` on non-finite input, and `-q` for `mri-suite run`. **Three fixes change numerical results:** `correct_bias_field` now returns the corrected image, not the bias field; NODDI is fitted per voxel fibre axis with free water in the same fit (the old maps read about 0.95 everywhere); and `run_aria_study` orders sessions by number (`W8` before `W16`). |
| **4.4** | Quality release. Failed per-voxel fits are reported, `-q` and repeatable `-v` set the command-line log level, and library `print` calls became logging (**`-v` now means INFO, not DEBUG**). Large modules are packages with unchanged import paths. CI runs mypy, ruff format and a coverage floor. **Two edge cases change numerically:** `calculate_fwe_dti` skips voxels with a non-finite b=0 signal, and `shape_features` gives NaN axis features for one-voxel and collinear masks. |
| **4.3** | Opt-in batched solver (`solver="batched"`) for ADC fits, about 60× faster than `curve_fit` on one core with the same maps to within the fit tolerance.  The default solver is unchanged. |
| **4.2** | Opt-in batched solver (`solver="batched"`) for T1, T2, MOLLI and IVIM fits: every voxel is fitted at once, 11–70× faster than `curve_fit` on one core, with the same maps to within the fit tolerance.  The default solver is unchanged. |
| **4.1** | Liver multi-peak fat model (`fat_model="multi_peak"`) and a corrected default fat spectrum (**changes PDFF from the default spectrum by up to ~0.8 points**).  Cohort pipelines read per-subject settings from BIDS sidecars and `.bval`/`.bvec`, write a cohort ROI results table, and build a self-contained HTML QC report.  DCE, qMT, CEST and ASL multi-TI fits run on all cores (10–17× faster on 18 cores). |
| **4.0** | Correctness release: DCE (TR/T1 units, 2CXM, bolus delay, fit bounds, AIF arrival, pipeline crashes), DREAM B1, qMT, ihMTR and RANO measurement fixes, all with ground-truth tests.  **Changes numerical results.**  Removes the 3.0 module paths, `method="vst"` and `correct_noise_bias`; `calculate_ihmtr` takes the dual-frequency image. |
| **3.5** | EPI distortion correction without a field map or reverse phase-encode scan (SyN-SDC) and with a field map; defacing.  Fixes: template and longitudinal registration now save usable composite transforms; `moving_mask` is used; fieldmap distortion correction works (it returned its input before). |
| **3.4** | Phantom-based map calibration, cross-session intensity calibration; motion correction, framewise displacement, b-vector rotation and slice-dropout repair for 4-D series.  Fixes: fMRI motion parameters, DWI b-vector rotation in the ANTs eddy path. |
| **3.3** | Intensity normalization (z-score, WhiteStripe, Nyúl–Udupa, reference tissue); resample, reorient, crop/pad, foreground mask, phase unwrapping.  Fix: QSM and B0 phase unwrapping (it did nothing). |
| **3.2** | MP-PCA and non-local-means denoising, one shared noise estimator; Rician corrections that match the noise model. |
| **3.1** | Modules regrouped by what they hold; 3.0 paths of moved modules kept importing, with a `DeprecationWarning`, until 4.0. |
| **3.0** | Pre-2.1 flat import paths removed; reference phantoms with regression data; documentation site; PDFF and clinical-module fixes. |

---

## Example scripts

Example scripts in `examples/`.  Most read your own scans from `data/…`: set the
paths and acquisition parameters at the top of each script.  Every example also
runs on small synthetic data, with no scans needed:

```bash
uv run python examples/run_example.py 01            # one example (or several numbers)
uv run python examples/run_example.py --all -j 4    # all of them, four at a time
uv run python examples/run_example.py --list        # which examples need generated data
```

The runner works in a temporary folder.  For an example that reads `data/…`, the
generator with the same name in `examples/demo/` (`demo/t1_t2_mapping.py` for
`01_t1_t2_mapping.py`) first writes synthetic inputs with the file names and
parameters the example expects.  Examples 30 and 32–36 build their own data.
Example 11 needs ANTsPyNet and is skipped without it.  The examples set up
`logging`, so the library's progress messages are shown.

`notebooks/mri_suite_examples.ipynb` is a tutorial on synthetic data.  Open it
with `uv sync --extra notebook` and `uv run jupyter lab`, or run it top to bottom
with `uv run python notebooks/run_notebook.py`, which lists every cell that fails.

CI runs every example and the notebook end to end, and `tests/test_examples.py`
checks every call they make against the current API, so they cannot silently
fall behind.

| Script | Covers |
|--------|--------|
| `01_t1_t2_mapping.py` | All 10 relaxometry models with parameter rationale |
| `02_dwi_dti_dki.py` | ADC, IVIM, DTI, DKI, FWE-DTI |
| `03_noddi.py` | Dictionary build, multi-subject loop, CST tract stats |
| `04_dce_pipeline.py` | Full DCE: AIC model selection, IDIF, exchange regime, BIDS |
| `05_asl_mt_mrs.py` | pCASL / PASL / multi-TI, MTR / ihMTR / qMT, LCModel MRS |
| `06_synthetic_mri.py` | All 8 contrasts, CNR optimisation, from_acquisition fitting |
| `07_registration_bids.py` | SyN normalisation, atlas ROI CSV, longitudinal, BIDS |
| `08_full_study_pipeline.py` | Multi-modal oncology study (DCE + DWI + NODDI + ASL) |
| `09_aria_pipeline.py` | Cross-sectional, longitudinal and cohort ARIA (DL enhancement: example 11) |
| `10_corrections.py` | All 12 corrections with when/why guidance |
| `11_segmentation_ml.py` | 17 ANTsPyNet wrappers (brain, tissue, WMH, hippocampus, parcellation, tumour, vessels, brain age, super-resolution, augmentation) + ARIA enhancement; needs ANTsPyNet |
| `12_species_adaptation.py` | Human / NHP / rat / mouse parameter comparison |
| `13_atlas_registration.py` | Atlas-based ROI extraction, bilateral merge, QuantSummary bridge |
| `14_intracranial_tumor.py` | Tumour sub-regions, rCBV, pseudoprogression, RANO, growth kinetics |
| `15_fmri_pipeline.py` | Resting-state preprocessing, ALFF, ReHo, seed FC, task GLM |
| `16_radiomics.py` | IBSI first-order, GLCM texture, shape, wavelet features, RoiRadiomics class |
| `17_group_analysis.py` | Voxelwise t-test, BH FDR, max-T permutation FWER, TFCE, paired change, ROI group comparison |
| `18_cest_mapping.py` | Z-spectrum, WASSR B0 correction, MTR_asym / APT*, 3-pool Lorentzian fit |
| `19_liver_mapping.py` | R2* log-linear fit, LIC (Wood 2005), Dixon PDFF, steatosis / iron grading |
| `20_cardiac_mapping.py` | MOLLI / ShMOLLI T1, T2* fitting, ECV, AHA 16-segment bullseye |
| `21_physiological_noise.py` | RETROICOR cardiac & respiratory phases, HRV, RVT, BOLD cleaning |
| `22_tractography.py` | FACT & RK4 DTI tractography, tract FA profile, bundle statistics |
| `23_phantom_qc.py` | ACR SNR / PIU / geometric accuracy / ghosting, NIST sphere T1 (T2 works the same way), QC trend |
| `24_mri_thermometry.py` | PRF-shift & T1-based ΔT maps, drift correction, CEM43 thermal dose |
| `25_hyperpolarized_mri.py` | HP 13C Bloch-McConnell kPL fitting, AER, T1-relaxation correction |
| `26_mrsi_mapping.py` | MRSI FID apodisation / FFT / B0-ref, metabolite integration, NAA/Cr/Cho maps |
| `27_uncertainty.py` | Bootstrap & Monte Carlo CIs for T1/ECV maps, Gaussian error propagation |
| `28_longitudinal.py` | % change, Z-score, annualised atrophy rate, Jacobian, ROI summary |
| `29_dicom_bridge.py` | DICOM series reading, tag extraction, echo-time grouping, NIfTI conversion |
| `30_cli_usage.py` | The `mri-suite` command line: subcommands, T1 and liver runs, log levels (`-v`, `-vv`, `-q`), parallel fits, provenance (runs on synthetic data) |
| `31_pdff_mapping.py` | PDFF: 3-point and multi-echo Dixon, magnitude multi-peak, complex multi-peak, IDEAL-T2*, bias corrections, CRLB, bootstrap CIs |
| `32_cohort_pipeline.py` | YAML cohort pipeline over a BIDS dataset (dry run, run, resume, outputs) and parallel voxel fitting (runs on synthetic data) |
| `33_denoising.py` | Noise σ (Rayleigh background, two-scan difference), MP-PCA denoising and σ map, Rician correction, `preprocess_dwi(run_denoise=True)`, non-local means (runs on synthetic data) |
| `34_normalization_spatial.py` | Foreground mask, crop/pad, resample, reorient to RAS; z-score, reference-tissue, WhiteStripe and Nyúl–Udupa normalization across scanners; B0 map beyond the phase-wrap limit (runs on synthetic data) |
| `35_calibration_motion.py` | NIST phantom calibration of a T1 map, cross-session intensity calibration, motion correction of a multi-TI series (FD, parameters), slice-dropout detection and replacement, b-vector rotation (runs on synthetic data) |
| `36_distortion_defacing_registration.py` | EPI distortion correction with a field map and without one (SyN-SDC), Quickshear-style defacing, template registration and reusing its saved transform on a parameter map (runs on synthetic data) |

---

## Versioning, provenance and releases
<!-- --8<-- [start:versioning] -->

**Version numbers** are never edited by hand. They come from git tags via
`hatch-vcs`:

| Checkout state | `mri_suite.__version__` |
|---|---|
| exactly on tag `v3.5.0` | `3.5.0` |
| 3 commits after `v3.5.0` | `3.5.1.dev3+g<hash>` |
| uncommitted changes | `…+g<hash>.d<date>` |

**Provenance.** Every CLI run writes `<outdir>/provenance_<subcommand>.json`
(suite version, git commit, dirty flag, all arguments, SHA-256 of input files,
Python and dependency versions). Maps written with `mri_suite.core.save_nifti`
or `BIDSWriter` carry the same block in their JSON sidecar.

```python
from mri_suite.core import build_provenance, save_nifti
prov = build_provenance(step="my_study.t1", inputs=["sub-01_IR.nii.gz"],
                        parameters={"model": "ir4"})
save_nifti(t1_map, "out/sub-01_T1map.nii.gz", reference="sub-01_IR.nii.gz",
           sidecar={"Units": "ms"}, provenance=prov)
```

**Releasing**

1. In a release-notes pull request, move the `[Unreleased]` notes in
   `CHANGELOG.md` under a new `[X.Y.Z] - date` heading and add its compare link.
2. Merge it, then tag the merge commit: `git tag -a vX.Y.Z -m "mri-suite X.Y.Z"`,
   and push the tag.
3. CI builds the wheel, checks its version matches the tag, and publishes the
   documentation site to GitHub Pages.
4. Locally, run `uv sync --extra dev --extra docs --reinstall-package mri-suite`
   so the installed metadata picks up the new version (plain `uv sync` keeps
   the old one, and drops extras not listed).

**Development hooks:** `uv run pre-commit install` runs ruff lint and ruff
format, strips notebook outputs, and blocks committing NIfTI/DICOM files.
Formatting depends on the ruff version, so CI and the hooks pin the same one
(0.17.7); run `uvx ruff@0.17.7 format src tests` before pushing.  The commit
that formatted the whole code base is listed in `.git-blame-ignore-revs`; run
`git config blame.ignoreRevsFile .git-blame-ignore-revs` once so `git blame`
skips it.
<!-- --8<-- [end:versioning] -->

---

## Testing
<!-- --8<-- [start:testing] -->

```bash
uv sync --extra dev
uv run pytest -q                      # full suite (~1,540 tests, about a minute and a half)
uv run pytest -q -m "not slow"        # skip the 17 slow tests (full example runs)
uv run pytest tests/test_denoising.py -v --tb=short   # one file, verbose
```

Most tests check a known answer: data simulated with a known parameter map,
noise level, field or motion, and the function must recover it.  Each
module has its own test file, named after it (`tests/test_dce_fitting.py`,
`tests/test_relaxometry.py`, ...).  The examples and the notebook are checked
against the current API on every run (`tests/test_examples.py`).

A `RuntimeWarning` raised from `mri_suite` code (divide by zero, invalid value)
fails the test that triggers it, so a degenerate input that is not handled
shows up.  `tests/test_module_layout.py` keeps every source file under 1,500
lines and every public name importable from its documented path.

**CI** runs on every pull request; each check fails the build:

| Job | What it checks |
|---|---|
| `lint` | `ruff check` and `ruff format --check` on `src` and `tests` (ruff 0.17.7), and `mypy` on all of `src/mri_suite` (no errors) |
| `test` | The full suite on Ubuntu and macOS, Python 3.12 and 3.13, with a line-coverage floor of 74 % |
| `examples` | Every example script on synthetic data, four at a time |
| `notebook` | The tutorial notebook, top to bottom |
| `docs` | `mkdocs build --strict`: broken links, missing README sections or bad docstrings fail |
| `build` | The wheel, and on a tag, that its version matches the tag |

### Reference phantoms and regression data

`tests/regression/` checks each main mapping function two ways on small
synthetic phantoms with known parameter maps (T1 IR/VFA, T2, T2\*, ADC, IVIM,
DKI, DTI, MOLLI, cardiac T2\*, liver R2\*, seven PDFF paths including a
multi-peak fat phantom and complex data with receive phase and a smooth field
map, pCASL CBF, MTR):

- **Accuracy:** the fit recovers the true maps within a stated tolerance
  (for example median T1 error under 2%).  The phantoms are simulated from
  textbook signal equations written separately from the fitting code.
- **Stability:** outputs match stored reference outputs
  (`tests/regression/reference/*.npz`, about 100 KB in all) to a relative 1e-5, on
  Linux and macOS and on every supported numpy/scipy.  Any change that moves a
  number fails here.

Inputs are regenerated from a fixed seed; only expected outputs are stored, with
a `manifest.json` recording the suite version, git commit, library versions
and SHA-256 of each file.  When a change is *meant* to alter results:

```bash
uv run python tests/regression/generate_reference.py pdff   # or no names: all cases
```

then commit the new reference files and describe the change (which maps, by how
much) in `CHANGELOG.md`.  A fit with a known accuracy problem is marked as an
expected failure with the reason, and the test reports when it starts passing.

### Test categories

- **Physics formula verification** — SE signal, IR null, FLAIR TI, Buxton CBF,
  Patlak linearisation, MTR formula, Dixon water/fat, Rician bias corrections
- **Failure handling** — failed voxel fits stay NaN (or 0) and are counted in one
  logged warning; degenerate radiomics masks give NaN, not an exception
- **Model parameter recovery** — Tofts Ktrans/ve within 1–2% on noiseless data,
  DKI kurtosis, Patlak Ki/Vp, bSSFP SOS formula
- **ARIA grading invariants** — all grade transitions, action thresholds,
  synthetic lesion detection, subtraction mode suppression
- **fMRI analysis** — HRF shape, tSNR, scrubbing logic, bandpass attenuation,
  ALFF band selectivity, ReHo Kendall's W invariants, seed correlation,
  GLM activation detection on synthetic BOLD
- **Species parameter ordering** — CBF_MAX (rodent > NHP > human),
  NODDI d_par (human > NHP > rodent), N4 shrink_factor, relaxivity vs field,
  FLAIR null TI shorter for NHP than human
- **pydce submodules** — util (Otsu bin-centre regression, dictmerge, pad_to_size),
  semiquant (enhancement formula, CSV round-trip, wash-in NaN invariant),
  aif_fitting (parameter recovery, IDIF extraction), NIfTIMask, QIBA grid
- **Atlas / tumour / summary** — `extract_roi_table` stat correctness, bilateral merge,
  `AtlasManager` metadata, `TumorMasks` sub-region geometry, `classify_pseudoprogression`
  majority-vote logic, `QuantSummary` row accumulation, ICC, filter, CSV write
- **Radiomics** — IBSI first-order features, GLCM Haralick contrast/homogeneity/energy,
  shape sphericity/elongation/flatness (IBSI, covariance eigenvalues), multi-level wavelet subband statistics
- **Group analysis** — voxelwise pooled-variance/paired t-test vs scipy ground truth,
  max-|T| permutation FWER (null false-positive rate, brute-force check), BH rank
  formula, TFCE cluster scoring, ROI group comparison (Welch t on subject means)
- **CEST/APT** — Z-spectrum normalisation, WASSR B0 shift recovery within 0.5 ppm,
  MTR_asym symmetry invariant, 3-pool Lorentzian amplitude/width recovery
- **Liver qMRI** — log-linear R2\* recovery within 5%, PDFF 3-point Dixon formula,
  Wood 2005 LIC (1.5 T; Rydahl2018 kept, source unverified), steatosis/iron grading 0–3/0–4
- **Cardiac mapping** — MOLLI T1 recovery within 1%, T2\*/R2\* consistency, ECV analytic
  formula, AHA 16-segment mean values, headless bullseye rendering
- **Physiological noise** — RETROICOR phase range [0, 2π], cos/sin orthogonality,
  HRV non-negativity, RVT amplitude scaling, apply_retroicor R² finite in mask
- **Tractography** — FACT/RK4 direction follows PEV, length ≤ max_length + 2 steps,
  tract profile uniform-FA constant, bundle n_streamlines count, empty-bundle grace
- **Phantom QC** — SNR scales with signal, PIU = 100% for flat phantom, geometric ratio
  self-consistency, NIST sphere % error, pass/fail thresholds (ACR 82%/1mm/2.5%)
- **MRI thermometry** — PRF-shift formula (Δφ/α·γ·B0·TE·2π), T1 slope ΔT, B0-scaling
  invariant, CEM43 Sapareto-Dewey exact check, lethal mask ≥ 240 min
- **Hyperpolarized 13C** — Bloch-McConnell simulation (zero kPL → no lactate, mass
  conservation), kPL recovery within 10%, AER increases with kPL, T1-correction flat
- **MRSI** — FID apodisation shape, FFT peak bin, zero-fill doubling, water-peak
  alignment, metabolite integration, NAA/Cr ratio non-zero for realistic spectrum
- **Uncertainty** — bootstrap/MC CI contains true value, width narrows with more
  samples, higher noise → wider CI, Gaussian error propagation zero-std invariant
- **Longitudinal** — % change exact formula, Z-score two-std invariant, identity
  warp J = 1, Jacobian fold mask empty for zero-displacement, ROI summary per-region
- **DICOM bridge** — tag extraction (TE/TR/flip-angle/B0), missing tag → None,
  rescale slope/intercept, TE-sorted grouping, nibabel NIfTI round-trip
- **Preprocessing** — MP-PCA recovers a known σ; WhiteStripe brings white matter
  to mean 0, SD 1; phase unwrapping beyond the wrap limit; phantom calibration
  removes a known power-law bias; motion correction recovers known shifts and
  rotations to 0.05 mm / 0.1°; field-map and SyN distortion correction recover a
  known field; defacing removes the face and never touches the brain, in any
  voxel orientation; saved registration transforms reproduce the registration
- **CLI** — all 12 subcommand parsers accept correct args, `--outdir` defaults to `"output"`,
  missing required args raise SystemExit, help lists all subcommands, `-v`/`-q` set the
  log level, logs go to stderr and results to stdout
<!-- --8<-- [end:testing] -->

---

## Dependencies
<!-- --8<-- [start:dependencies] -->

### Core

| Package | Purpose |
|---------|---------|
| `numpy >= 2.0` | Array operations |
| `scipy >= 1.13` | Curve fitting, NNLS, signal processing |
| `antspyx` (0.4.2–0.5 on Python 3.12, ≥ 0.6.1 on 3.13) | NIfTI I/O, N4 bias correction, image registration |
| `lmfit >= 1.2` | Tofts / Patlak model fitting with confidence intervals |
| `matplotlib >= 3.8` | QC plots and diagnostic figures |
| `tqdm >= 4.66` | Progress bars for per-voxel loops |
| `joblib >= 1.4` | Parallel voxel-wise fits and cohort runs |
| `pyyaml >= 6.0` | Pipeline files |
| `nibabel`, `pydicom`, `pandas` | Header/DICOM I/O, cohort summaries |

### Optional extras

| Extra | Packages | Enables |
|-------|---------|---------|
| `dl` | `tensorflow >= 2.12` (+ antspynet manually) | The 31 ANTsPyNet wrappers in `segmentation_ml` |
| `accel` | `numba >= 0.60` | NODDI 3–5× speedup |
| `notebook` | `jupyterlab >= 4.2`, `ipykernel`, `ipywidgets` | Jupyter notebook environment |
| `dev` | `pytest >= 8.2`, `pytest-cov`, `ruff`, `mypy`, `pre-commit`, `nbstripout`, `nbclient` | Testing, type checking, linting, commit hooks, running the notebook |
| `docs` | `mkdocs`, `mkdocs-material`, `mkdocstrings[python]` | Documentation site (`uv run mkdocs serve`) |

### Optional system tools

FSL (`topup`, `eddy_openmp`), MRtrix3 (`mrdegibbs`) and HCP
`gradient_unwarp.py` are used when found in `PATH`; see
[Installation](#installation) for what each enables and the built-in
alternative when it is missing.
<!-- --8<-- [end:dependencies] -->

---

## Known limitations
<!-- --8<-- [start:limitations] -->

- **NHP segmentation:** ANTsPyNet models are trained on human data.
  For macaque, use template registration (NMT v2.0 + D99) rather than DL segmentation.
  No pre-trained NHP DL models are currently available in ANTsPyNet.
- **Rodent segmentation:** Mouse models (`segment_rodent_brain`, `segment_mouse_parcellation`)
  use ANTsPyNet DevCCF-based weights; rat models are not available — the Otsu + morphological
  cleanup fallback is used for rat, with a `UserWarning` advising template-based segmentation.
  The fallback does not need ANTsPyNet.
- **pydce DICOM I/O:** Direct DICOM loading requires pydicom.
  The workflow is NIfTI-first; DICOM conversion with dcm2niix is recommended upstream.
- **DCE Parker AIF:** validated for human brain at 3T only.
  For NHP or rodent studies always measure an IDIF; `species_params.DCE_AIF_RECOMMENDATION`
  returns `"IDIF"` for both NHP and rodent.
- **ASL species defaults:** module-level constants in `asl_mapping.py` are human 3T values.
  A `UserWarning` is raised when `t1b_s` is not explicitly supplied. Always pass
  `t1b_s`, `alpha`, and `cbf_max` from `species_params.get_asl_constants()` for
  non-human data.
- **NODDI `d_par` defaults:** `NODDIModel` defaults to `d_par=1.7e-3 mm²/s` (human WM,
  Zhang 2012). For NHP use `1.5e-3` (Jbabdi 2015); for rodent use `1.2e-3`
  (Jelescu 2016). No warning is raised — the correct value must be supplied explicitly.
- **B0 drift Hz estimation:** `correct_b0_drift()` with `method="registration"` returns
  `nan` for `drift_hz` values when `PixelBandwidth` is absent from the JSON sidecar or
  when the `itk` Python package is not installed. The corrected image is still produced
  correctly; only the Hz-unit drift estimate is unavailable.
- **`dl` extra — antspynet must be installed manually:** `antspynet 0.3.2`
  (the latest on PyPI) declares `antspyx>=0.6.1` as a dependency, which conflicts
  with the `antspyx<0.6` wheel cap for macOS 12 x86_64.  It is therefore excluded
  from the `dl` optional-dependencies list and must be installed separately:
  ```bash
  pip install antspynet   # needs Xcode CLT on macOS 12 x86_64 for the antspyx source build
  ```
  On macOS 13+, modern Linux, or Windows with a compiler, this installs without issue.
- **Magnitude PDFF and the fat spectrum:** the closed-form methods
  (`fit_pdff_3point`, `fit_pdff_multiecho`, `liver_mapping.compute_pdff_dixon`)
  assume a single fat peak and echoes alternating in-phase / opposed-phase from
  the first echo.  In real fat they read about 0.06 low at 3 T.  For
  quantitative magnitude work use `fit_pdff_magnitude_multipeak` (median error
  0.001 on a simulated liver).  Magnitude data cannot separate fat from water,
  so PDFF above 0.5 needs complex data.  (Before 2.2, `fit_pdff_multiecho` and
  `compute_pdff_dixon` ignored the fat signal entirely; see CHANGELOG.)
- **Complex PDFF and field-map smoothness:** `fit_pdff_complex_multipeak` and
  `fit_pdff_ideal` resolve fat-water ambiguity by assuming the field map is
  smooth over `smooth_window` (default 5×5×3 voxels).  An isolated region with a
  sharp field jump larger than the window (for example near metal or air-tissue
  interfaces) can still swap: check `field_map_hz`, or enlarge the window.
- **Fieldmap-less distortion correction** (`correct_distortion_syn`) can only
  see a shift where the anatomy has edges along the phase-encode axis, so it
  underestimates distortion in uniform tissue.  Prefer topup or a measured field
  map, and check the estimated `fieldmap_hz`.
- **MP-PCA σ map near zero signal:** the σ map reads low where the signal is
  near zero in most volumes of a magnitude series (CSF at high b: about 15 %
  low), so the Rician step leaves some noise floor there.  With uniform noise,
  `rician_sigma="auto"` (background σ) is more accurate.
- **Defacing is a single plane:** `deface_image` removes the nose, mouth and
  chin but keeps the forehead and may keep parts of the orbits.  It needs a
  brain mask (passed in, or from the optional antspynet).
- **`fit_molli_t1` needs signed input:** it fits `A − B·exp(−TI/T1*)` without a
  magnitude, so the images must be phase-sensitive or polarity-restored.  On plain
  magnitude images it returns T1 = 0.  For magnitude Look-Locker data use
  `calculate_t1(..., model="ll")`.
- **DCE motion correction and image-derived AIFs:** motion correction (on by
  default) registers every frame to the first.  Across the bolus a small vessel's
  contrast changes sharply, and the registration can move an IDIF mask off the
  vessel and distort Cp(t).  Check the IDIF curve, or turn
  `MotionCorrection` off for the run that reads it (example 04 does).
- **QSM reads low in larger structures:** `calculate_qsm` removes the background
  with a simplified high-pass filter that also removes tissue signal.  A simulated
  0.100 ppm sphere reads about 0.10 ppm at 3 mm radius, 0.06 at 5 mm and 0.02 at
  8 mm, so do not compare deep grey matter values with the literature.  For absolute
  values, remove the background with a dedicated tool (PDF, LBV or V-SHARP) and
  call `dipole_inversion` on the result.  (Before the fix in the CHANGELOG, the map
  was in radians and not ppm.)
<!-- --8<-- [end:limitations] -->

---

## References
<!-- --8<-- [start:references] -->

| Model / method | Reference |
|----------------|-----------|
| Tofts / Extended Tofts | Tofts PS et al. (1999). *J Magn Reson Imaging* 10:223–232 |
| Parker AIF | Parker GJ et al. (2006). *Magn Reson Med* 56:993–1000 |
| Patlak | Patlak CS et al. (1983). *J Cereb Blood Flow Metab* 3:1–7 |
| 2CXM | Sourbron SP & Buckley DL (2012). *Magn Reson Med* 66:735–745 |
| NODDI | Zhang H et al. (2012). *NeuroImage* 61:1000–1016 |
| DKI | Jensen JH et al. (2005). *Magn Reson Med* 53:1432–1440 |
| IVIM | Le Bihan D et al. (1988). *Radiology* 168:497–505 |
| Buxton ASL | Buxton RB et al. (1998). *Magn Reson Med* 40:383–396 |
| Alsop pCASL | Alsop DC et al. (2015). *Magn Reson Med* 73:102–116 |
| N4ITK | Tustison NJ et al. (2010). *IEEE TMI* 29:1310–1320 |
| Kellner Gibbs | Kellner E et al. (2016). *Magn Reson Med* 76:1574–1581 |
| RETROICOR | Glover GH et al. (2000). *Magn Reson Med* 44:162–167 |
| Sperling ARIA | Sperling RA et al. (2011). *Alzheimers Dement* 7:367–385 |
| ANTsX | Tustison NJ et al. (2021). *arXiv* 2104.13159 |
| SyMRI | Warntjes M et al. (2008). *Magn Reson Med* 60:320–329 |
| NMT template | Seidlitz J et al. (2018). *Neuron* 100:1400–1414 |
| Waxholm rat | Papp EA et al. (2014). *NeuroImage* 97:374–386 |
| MP-PCA denoising | Veraart J et al. (2016). *NeuroImage* 142:394–406 |
| Rician bias (Koay) | Koay CG & Basser PJ (2006). *J Magn Reson* 179:317–322 |
| Rician bias (Gudbjartsson) | Gudbjartsson H & Patz S (1995). *Magn Reson Med* 34:910–914 |
| WhiteStripe | Shinohara RT et al. (2014). *NeuroImage Clin* 6:9–19 |
| Nyúl–Udupa | Nyúl LG et al. (2000). *IEEE TMI* 19:143–150 |
| Phase unwrapping | Ghiglia DC & Romero LA (1994). *J Opt Soc Am A* 11:107–117 |
| Framewise displacement | Power JD et al. (2012). *NeuroImage* 59:2142–2154 |
| Field-map distortion correction | Jezzard P & Balaban RS (1995). *Magn Reson Med* 34:65–73 |
| SyN-SDC | Wang S et al. (2017). *Front Neuroinform* 11:17 |
| DWI preprocessing order | Tournier JD et al. (2019). *NeuroImage* 202:116137 |
| Quickshear defacing | Schimke N & Hale J (2011). *USENIX HealthSec* |
<!-- --8<-- [end:references] -->

---

## License

BSD 3-Clause; see [LICENSE](LICENSE).  The software is provided "as is",
without warranty, and is for research use only (see the note at the top).
