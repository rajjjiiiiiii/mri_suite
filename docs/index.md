# mri-suite

A quantitative MRI analysis suite: relaxometry, diffusion, perfusion (DCE, DSC,
ASL), magnetisation transfer and CEST, spectroscopy, susceptibility and field
mapping, body and cardiac mapping, fMRI, clinical tools (ARIA, tumours),
preprocessing (corrections, denoising, normalization, calibration, motion,
distortion correction, defacing), registration, segmentation and synthetic MRI,
with versioned outputs you can trace back to the code that made them.

--8<-- "README.md:research-use"

- **Every output is traceable.** Maps carry a JSON sidecar with the suite
  version, git commit, parameters and input checksums.
  [Versioning and provenance](guide/versioning.md)
- **Maps stay in the input's physical space**, including orientation.
- **Cohort runs from one file.** `mri-suite run pipeline.yaml` processes a whole
  BIDS dataset, in parallel, resumably. [Pipelines](guide/pipelines.md)
- **Checked against ground truth.** Reference phantoms pin both accuracy and
  numerical stability of the main fits. [Testing](guide/testing.md)

--8<-- "README.md:quickstart"

## Where next

| | |
|---|---|
| [Installation](install.md) | uv environment, extras, system tools |
| [Package overview](guide/overview.md) | module layout and what each module does |
| [Methods](guide/methods.md) | models and usage, technique by technique |
| [API reference](api/core.md) | every public function, from the docstrings |
| [Changelog](changelog.md) | what changed in each version |
