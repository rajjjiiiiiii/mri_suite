# Upgrading from 2.0

## Import paths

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

## Output geometry

2.1 writes every map in its input's physical space: spacing, origin and
orientation.  2.0 dropped the orientation of oblique or non-axial inputs (and,
for cardiac, liver, PDFF, thermometry, hyperpolarized and longitudinal maps,
spacing and origin too).  Voxel values are unchanged, so compare 2.0 and 2.1
maps by voxel index, not after resampling to world space.

## Parallel fitting

T1/T2, MOLLI, ADC and IVIM fits use all cores by default.  Set
`MRI_SUITE_N_JOBS=1` (or pass `n_jobs=1`) to keep them serial, for example
inside your own multiprocessing code.
