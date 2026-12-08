# Upgrading

## From 3.0: modules regrouped (3.1)

3.1 regroups the modules that sat in catch-all packages, so every package
says what it holds: `fieldmaps/`, `methods/` and `processing/` are gone, and
registration moved out of `io/`.  3.1–3.5 kept the old paths importing, with
a `DeprecationWarning`; 4.0 removed them, so importing one now raises
`ModuleNotFoundError`, and pickles saved under an old path no longer load.
Change the import to the new path below.  Top-level imports (`from mri_suite
import calculate_t1`) are unchanged.

| 3.0 path | 3.1 path |
|---|---|
| `mri_suite.fieldmaps.b0_mapping` | `mri_suite.mapping.fieldmaps.b0_mapping` |
| `mri_suite.fieldmaps.b1_mapping` | `mri_suite.mapping.fieldmaps.b1_mapping` |
| `mri_suite.io.atlas_registration` | `mri_suite.registration.atlas_registration` |
| `mri_suite.io.registration` | `mri_suite.registration.registration` |
| `mri_suite.methods.hyperpolarized_mri` | `mri_suite.mapping.hyperpolarized.hyperpolarized_mri` |
| `mri_suite.methods.mri_thermometry` | `mri_suite.mapping.thermometry.mri_thermometry` |
| `mri_suite.methods.tractography` | `mri_suite.analysis.tractography` |
| `mri_suite.methods.uncertainty` | `mri_suite.analysis.uncertainty` |
| `mri_suite.processing.corrections_mri` | `mri_suite.preprocessing.corrections_mri` |
| `mri_suite.processing.phantom_qc` | `mri_suite.qc.phantom_qc` |
| `mri_suite.processing.radiomics` | `mri_suite.analysis.radiomics` |
| `mri_suite.processing.segmentation_ml` | `mri_suite.segmentation.segmentation_ml` |
| `mri_suite.processing.species_params` | `mri_suite.core.species_params` |
| `mri_suite.processing.synthetic_mri` | `mri_suite.simulation.synthetic_mri` |

## From 2.0: import paths

In 2.1 the mapping modules are grouped by technique.  2.1 kept the old flat
paths as deprecated aliases; they have since been removed, so importing one
now raises `ModuleNotFoundError`.  Change the import to the new path below.
Top-level imports (`from mri_suite import calculate_t1`) are unchanged.

| 2.0 path | 2.1 path |
|---|---|
| `mri_suite.mapping.asl_mapping` | `mri_suite.mapping.perfusion.asl_mapping` |
| `mri_suite.mapping.cardiac_mapping` | `mri_suite.mapping.body.cardiac_mapping` |
| `mri_suite.mapping.cest_mapping` | `mri_suite.mapping.exchange.cest_mapping` |
| `mri_suite.mapping.dsc_mapping` | `mri_suite.mapping.perfusion.dsc_mapping` |
| `mri_suite.mapping.dwi_mapping` | `mri_suite.mapping.diffusion.dwi_mapping` |
| `mri_suite.mapping.liver_mapping` | `mri_suite.mapping.body.liver_mapping` |
| `mri_suite.mapping.mrs_mapping` | `mri_suite.mapping.spectroscopy.mrs_mapping` |
| `mri_suite.mapping.mrsi_mapping` | `mri_suite.mapping.spectroscopy.mrsi_mapping` |
| `mri_suite.mapping.mt_mapping` | `mri_suite.mapping.exchange.mt_mapping` |
| `mri_suite.mapping.noddi_mapping` | `mri_suite.mapping.diffusion.noddi_mapping` |
| `mri_suite.mapping.pdff_mapping` | `mri_suite.mapping.body.pdff_mapping` |
| `mri_suite.mapping.qsm_mapping` | `mri_suite.mapping.susceptibility.qsm_mapping` |
| `mri_suite.mapping.t1_t2_mapping` | `mri_suite.mapping.relaxometry.t1_t2_mapping` |

Objects pickled under an old path no longer load as they are; unpickle them
with 2.1, or map the module name when loading (`pickle.Unpickler.find_class`).
Update `mock.patch` targets to the new paths too.

## From 2.0: output geometry

2.1 writes every map in its input's physical space: spacing, origin and
orientation.  2.0 dropped the orientation of oblique or non-axial inputs (and,
for cardiac, liver, PDFF, thermometry, hyperpolarized and longitudinal maps,
spacing and origin too).  Voxel values are unchanged, so compare 2.0 and 2.1
maps by voxel index, not after resampling to world space.

## From 2.0: parallel fitting

T1/T2, MOLLI, ADC and IVIM fits use all cores by default.  Set
`MRI_SUITE_N_JOBS=1` (or pass `n_jobs=1`) to keep them serial, for example
inside your own multiprocessing code.
