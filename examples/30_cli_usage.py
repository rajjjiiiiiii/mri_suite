"""
Example 30 — CLI Dispatcher Tutorial (python -m mri_suite)
===========================================================
Narrative walkthrough of the ``python -m mri_suite`` command-line interface,
showing each subcommand alongside its equivalent Python API call.  Run this
script to verify that the CLI parser initialises correctly and to list all
available subcommands without actually processing real data.

Pipeline stages (CLI commands shown in comments; Python API in code)
--------------------------------------------------------------------
  1.  T1 mapping — inversion-recovery model, writing T1/M0/R1 maps
  2.  DTI mapping — diffusion tensors, FA/MD/RD maps from DWI series
  3.  Liver analysis — PDFF and R2* from multi-echo GRE
  4.  QC phantom — ACR phantom geometry and SNR measurements
  5.  Thermometry — PRF-shift temperature mapping from phase series
  6.  List available subcommands via build_parser()
  7.  Enable verbose / debug logging with --verbose

Physics background
------------------
  This file is a CLI tutorial — no new physics models are introduced here.
  Each CLI subcommand wraps a Python API call that implements a specific
  physics-based signal model.  Quick reference:

  t1_map  (IR model): Mz(TI) = M0 · [1 − (1 + cos α) · exp(−TI / T1)]
  dti     (Stejskal-Tanner): ln S = ln S0 − b · gᵀ D g
  liver   (PDFF + R2*): S(TE) = (W + F · exp(iΔf · TE)) · exp(−TE · R2*)
          where W / (W+F) = water fraction and F / (W+F) = fat (PDFF).
  qc      (ACR phantom): SNR = mean_signal / std_noise (Kaufman 1989);
          geometric accuracy from edge-to-edge diameter measurements.
  thermo  (PRF shift): ΔT = −Δφ / (α · γ · B0 · TE)
          where α = −0.01 ppm/°C (proton resonance frequency coefficient).

  For full derivations and acquisition guidance see:
    T1 / T2 mapping:   Example 01
    DWI / DTI:         Example 02
    Liver PDFF / R2*:  Example 33
    Phantom QC:        Example 29
    Thermometry:       Example 28

Analysis notes
--------------
  - The CLI parser (build_parser()) is the authoritative source of available
    subcommands; run ``python -m mri_suite --help`` to list them without
    loading any data.
  - Use ``--verbose`` to enable DEBUG-level logging; this prints parameter
    values, intermediate fit results, and file paths to stderr, which is
    useful for diagnosing unexpected output or failed fits.
  - All CLI subcommands accept ``--outdir`` and ``--subject-id`` arguments;
    outputs follow BIDS derivative naming automatically when ``--bids`` is
    set.
  - The Python API and CLI are interchangeable; the CLI adds argument parsing
    and logging boilerplate but calls the same underlying functions.  Use the
    Python API when you need programmatic access to intermediate results
    (e.g., the fit object, residual maps, or quality masks).
  - When running CLI commands in a batch script, set ``--log-level WARNING``
    to suppress INFO messages and reduce log file size.

Data requirements
-----------------
  The CLI commands reference these illustrative file paths; the Python API
  calls use the same files.  Replace paths with real files to execute.

  T1 MAPPING
    sub01_IR.nii.gz                 — 4-D inversion-recovery series  (x,y,z,TI)
    acq_params_t1.json              — {"ti": [100,300,600,1000,2000]}

  DTI MAPPING
    sub01_DTI.nii.gz                — 4-D DWI series  (x,y,z,N_volumes)
    sub01.bval                      — FSL b-values (text, one per volume)
    sub01.bvec                      — FSL b-vectors (3×N_volumes text)

  LIVER
    sub01_mGRE.nii.gz               — 4-D multi-echo GRE  (x,y,z,echo)
    te_ms = [2.38, 4.76, 7.14, 9.52]
    field_T = 3.0

  QC PHANTOM
    phantom_acr.nii.gz              — ACR phantom 3-D image

  THERMOMETRY
    phase_series.nii.gz             — 4-D phase series  (x,y,z,time)
    phase_ref.nii.gz                — baseline phase (single 3-D volume)
    te_s = 0.010                    — echo time in seconds
    b0_T = 3.0                      — field strength in Tesla

Expected outputs
----------------
  maps/
    sub01_T1_map.nii.gz
    sub01_M0_map.nii.gz
    sub01_R1_map.nii.gz
    sub01_FA_map.nii.gz
    sub01_MD_map.nii.gz
    sub01_PDFF_map.nii.gz
    sub01_R2star_map.nii.gz
    sub01_temperature_map.nii.gz
  qc/
    phantom_acr_qc_report.json
    phantom_acr_qc_figure.png
"""

from __future__ import annotations

import os
import sys
import json
import textwrap
import subprocess
import numpy as np

from mri_suite.__main__ import build_parser

# ─────────────────────────────────────────────────────────────────────────────
# Illustrative file paths (replace with real data to run end-to-end)
# ─────────────────────────────────────────────────────────────────────────────

IR_NIFTI    = "sub01_IR.nii.gz"
DTI_NIFTI   = "sub01_DTI.nii.gz"
BVAL_FILE   = "sub01.bval"
BVEC_FILE   = "sub01.bvec"
LIVER_NIFTI = "sub01_mGRE.nii.gz"
PHANTOM_IMG = "phantom_acr.nii.gz"
PHASE_SERIES= "phase_series.nii.gz"
PHASE_REF   = "phase_ref.nii.gz"

MAP_OUTDIR  = "./maps/"
QC_OUTDIR   = "./qc/"

os.makedirs(MAP_OUTDIR, exist_ok=True)
os.makedirs(QC_OUTDIR,  exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  T1 mapping
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("1. T1 mapping")
print("=" * 60)

# ── CLI equivalent ────────────────────────────────────────────────────────────
#
#   python -m mri_suite t1 sub01_IR.nii.gz \
#       --model ir4 \
#       --acq-params '{"ti": [100, 300, 600, 1000, 2000]}' \
#       --outdir maps/
#
# The CLI writes three NIfTI files to maps/:
#   sub01_IR_T1_map.nii.gz   (ms)
#   sub01_IR_M0_map.nii.gz   (arbitrary units)
#   sub01_IR_R1_map.nii.gz   (1/ms = kHz)
#
# Optional flags:
#   --mask sub01_brain_mask.nii.gz   restrict fitting to masked voxels
#   --n-jobs 8                       parallelise over 8 CPU cores
#   --verbose                        print per-slice progress

# ── Python API equivalent ─────────────────────────────────────────────────────
from t1_mapping import fit_t1_map, T1Model

acq_params_t1 = {"ti": [100, 300, 600, 1000, 2000]}

print(f"\n  CLI command:")
cmd_t1 = (
    f"python -m mri_suite t1 {IR_NIFTI} "
    f"--model ir4 "
    f"--acq-params '{json.dumps(acq_params_t1)}' "
    f"--outdir {MAP_OUTDIR}"
)
print(f"  {cmd_t1}")

print(f"\n  Python API equivalent:")
print(f"    from t1_mapping import fit_t1_map, T1Model")
print(f"    result = fit_t1_map(")
print(f"        image_path = '{IR_NIFTI}',")
print(f"        model      = T1Model.IR4,")
print(f"        acq_params = {acq_params_t1},")
print(f"        outdir     = '{MAP_OUTDIR}',")
print(f"    )")
print(f"    # result.t1_map  → (x,y,z) T1 in ms")
print(f"    # result.m0_map  → (x,y,z) equilibrium magnetisation")
print(f"    # result.r1_map  → (x,y,z) R1 = 1/T1 in s⁻¹")

# Build the argument list as the CLI dispatcher would receive it
parser = build_parser()
args_t1 = parser.parse_args([
    "t1", IR_NIFTI,
    "--model",      "ir4",
    "--acq-params", json.dumps(acq_params_t1),
    "--outdir",     MAP_OUTDIR,
])
print(f"\n  Parsed args: subcommand={args_t1.subcommand}  "
      f"model={args_t1.model}  outdir={args_t1.outdir}")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  DTI mapping
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("2. DTI mapping")
print("=" * 60)

# ── CLI equivalent ────────────────────────────────────────────────────────────
#
#   python -m mri_suite dti sub01_DTI.nii.gz \
#       --bvals sub01.bval \
#       --bvecs sub01.bvec \
#       --outdir maps/
#
# Outputs written to maps/:
#   sub01_DTI_FA_map.nii.gz     — fractional anisotropy (0–1)
#   sub01_DTI_MD_map.nii.gz     — mean diffusivity (mm²/s)
#   sub01_DTI_RD_map.nii.gz     — radial diffusivity (mm²/s)
#   sub01_DTI_AD_map.nii.gz     — axial diffusivity (mm²/s)
#   sub01_DTI_tensor.nii.gz     — full 6-component tensor (Dxx,Dxy,Dxz,Dyy,Dyz,Dzz)
#   sub01_DTI_colorFA.nii.gz    — RGB FA map (principal eigenvector direction)
#
# Optional flags:
#   --mask sub01_brain_mask.nii.gz
#   --fit-method wls             weighted least squares (default: ols)
#   --b0-threshold 50            volumes with b < 50 treated as b=0 reference
#   --verbose

# ── Python API equivalent ─────────────────────────────────────────────────────
from diffusion import fit_dti, DTIFitMethod

print(f"\n  CLI command:")
cmd_dti = (
    f"python -m mri_suite dti {DTI_NIFTI} "
    f"--bvals {BVAL_FILE} "
    f"--bvecs {BVEC_FILE} "
    f"--outdir {MAP_OUTDIR}"
)
print(f"  {cmd_dti}")

print(f"\n  Python API equivalent:")
print(f"    from diffusion import fit_dti, DTIFitMethod")
print(f"    result = fit_dti(")
print(f"        image_path   = '{DTI_NIFTI}',")
print(f"        bvals_path   = '{BVAL_FILE}',")
print(f"        bvecs_path   = '{BVEC_FILE}',")
print(f"        fit_method   = DTIFitMethod.WLS,")
print(f"        outdir       = '{MAP_OUTDIR}',")
print(f"    )")
print(f"    # result.fa_map  → (x,y,z) fractional anisotropy")
print(f"    # result.md_map  → (x,y,z) mean diffusivity (mm²/s)")
print(f"    # result.tensor  → (x,y,z,6) symmetric tensor components")

args_dti = parser.parse_args([
    "dti", DTI_NIFTI,
    "--bvals",  BVAL_FILE,
    "--bvecs",  BVEC_FILE,
    "--outdir", MAP_OUTDIR,
])
print(f"\n  Parsed args: subcommand={args_dti.subcommand}  "
      f"bvals={args_dti.bvals}  outdir={args_dti.outdir}")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Liver analysis — PDFF and R2*
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. Liver analysis — PDFF and R2*")
print("=" * 60)

# ── CLI equivalent ────────────────────────────────────────────────────────────
#
#   python -m mri_suite liver sub01_mGRE.nii.gz \
#       --te-ms '[2.38, 4.76, 7.14, 9.52]' \
#       --field-T 3.0 \
#       --outdir maps/
#
# Outputs:
#   sub01_mGRE_PDFF_map.nii.gz   — proton-density fat fraction (0–100 %)
#   sub01_mGRE_R2star_map.nii.gz — R2* in s⁻¹ (iron-sensitive)
#   sub01_mGRE_water_map.nii.gz  — water signal fraction
#   sub01_mGRE_fat_map.nii.gz    — fat signal fraction
#
# Optional flags:
#   --liver-mask sub01_liver_mask.nii.gz
#   --fat-model multi-peak          (default: single-peak 1.3 ppm)
#   --verbose

# ── Python API equivalent ─────────────────────────────────────────────────────
from liver_analysis import fit_liver_pdff

TE_LIVER_MS  = [2.38, 4.76, 7.14, 9.52]
FIELD_T      = 3.0

print(f"\n  CLI command:")
cmd_liver = (
    f"python -m mri_suite liver {LIVER_NIFTI} "
    f"--te-ms '{json.dumps(TE_LIVER_MS)}' "
    f"--field-T {FIELD_T} "
    f"--outdir {MAP_OUTDIR}"
)
print(f"  {cmd_liver}")

print(f"\n  Python API equivalent:")
print(f"    from liver_analysis import fit_liver_pdff")
print(f"    result = fit_liver_pdff(")
print(f"        image_path   = '{LIVER_NIFTI}',")
print(f"        te_ms        = {TE_LIVER_MS},")
print(f"        field_T      = {FIELD_T},")
print(f"        fat_model    = 'multi_peak',  # Hamilton 2011 fat spectrum")
print(f"        outdir       = '{MAP_OUTDIR}',")
print(f"    )")
print(f"    # result.pdff_map    → (x,y,z)  PDFF %  (0=pure water, 100=pure fat)")
print(f"    # result.r2star_map  → (x,y,z)  R2* s⁻¹ (>100 s⁻¹ = moderate iron)")
print(f"\n  Clinical thresholds (Dixon multi-echo, 3 T):")
print(f"    PDFF > 5.2 %   → steatosis (grade S1+)")
print(f"    PDFF > 16.4 %  → moderate steatosis (S2+)")
print(f"    R2* > 70 s⁻¹   → mild hepatic iron overload")

args_liver = parser.parse_args([
    "liver", LIVER_NIFTI,
    "--te-ms",  json.dumps(TE_LIVER_MS),
    "--field-T", str(FIELD_T),
    "--outdir", MAP_OUTDIR,
])
print(f"\n  Parsed args: subcommand={args_liver.subcommand}  "
      f"field_T={args_liver.field_T}  outdir={args_liver.outdir}")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  QC phantom
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. QC phantom (ACR geometric accuracy + SNR)")
print("=" * 60)

# ── CLI equivalent ────────────────────────────────────────────────────────────
#
#   python -m mri_suite qc phantom_acr.nii.gz \
#       --outdir qc/
#
# Outputs:
#   qc/phantom_acr_qc_report.json     — structured QC metrics
#   qc/phantom_acr_qc_figure.png      — slice montage with overlaid measurements
#
# Optional flags:
#   --phantom-type acr                (default; also: nist, brainstem, custom)
#   --expected-diameter-mm 190        nominal phantom diameter for geometry test
#   --verbose

# ── Python API equivalent ─────────────────────────────────────────────────────
from mri_suite.processing.phantom_qc import run_acr_qc

print(f"\n  CLI command:")
cmd_qc = (
    f"python -m mri_suite qc {PHANTOM_IMG} "
    f"--outdir {QC_OUTDIR}"
)
print(f"  {cmd_qc}")

print(f"\n  Python API equivalent:")
print(f"    from mri_suite.processing.phantom_qc import run_acr_qc")
print(f"    qc_report = run_acr_qc(")
print(f"        image_path        = '{PHANTOM_IMG}',")
print(f"        phantom_type      = 'acr',")
print(f"        expected_diam_mm  = 190.0,")
print(f"        outdir            = '{QC_OUTDIR}',")
print(f"    )")
print(f"    # qc_report.snr_db           → signal-to-noise ratio (dB)")
print(f"    # qc_report.geometric_error  → max diameter deviation (mm)")
print(f"    # qc_report.uniformity_pct   → % integral uniformity")
print(f"    # qc_report.pass_fail        → dict of per-metric PASS/FAIL")
print(f"\n  ACR pass/fail criteria (1.5 T and 3 T):")
print(f"    Geometric accuracy:  measured diameter within ±2 mm of nominal")
print(f"    % Integral uniformity (PIU): PIU > 87.5 %")
print(f"    Ghosting ratio:      < 2.5 %")
print(f"    Low-contrast SNR:    ≥ 9.0 dB at standard clinical settings")

args_qc = parser.parse_args([
    "qc", PHANTOM_IMG,
    "--outdir", QC_OUTDIR,
])
print(f"\n  Parsed args: subcommand={args_qc.subcommand}  "
      f"outdir={args_qc.outdir}")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Thermometry — PRF-shift temperature mapping
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. Thermometry (PRF-shift)")
print("=" * 60)

# ── CLI equivalent ────────────────────────────────────────────────────────────
#
#   python -m mri_suite thermometry phase_series.nii.gz \
#       --reference phase_ref.nii.gz \
#       --te-s 0.01 \
#       --b0-T 3.0 \
#       --outdir maps/
#
# Outputs:
#   maps/temperature_map.nii.gz        — temperature change ΔT (°C) per volume
#   maps/temperature_abs_map.nii.gz    — absolute temperature (°C) per volume
#                                        (requires baseline T calibration)
#
# Optional flags:
#   --alpha-ppm-per-C -0.01           PRF shift coefficient (default: −0.01 ppm/°C)
#   --mask sub01_brain_mask.nii.gz
#   --reref-roi coords                 reference ROI for drift correction
#   --verbose
#
# PRF-shift thermometry physics:
#   ΔT(x) = Δφ(x) / (α · γ · B0 · TE)
# where:
#   Δφ  = phase difference (radians) relative to baseline
#   α   = −0.01 ppm/°C  (PRF shift coefficient for aqueous tissue)
#   γ   = 2π × 42.577 × 10⁶ rad/(s·T)  (¹H gyromagnetic ratio)
#   B0  = field strength (T)
#   TE  = echo time (s)
# Sensitivity at 3 T, TE=10 ms: ~1 °C ≡ ~0.094 rad phase change.
# Fat is NOT temperature-sensitive via PRF; fat regions must be masked.

# ── Python API equivalent ─────────────────────────────────────────────────────
from thermometry import compute_prf_thermometry

TE_THERMO_S = 0.010
B0_T        = 3.0
ALPHA_PPM   = -0.01   # ppm/°C

print(f"\n  CLI command:")
cmd_thermo = (
    f"python -m mri_suite thermometry {PHASE_SERIES} "
    f"--reference {PHASE_REF} "
    f"--te-s {TE_THERMO_S} "
    f"--b0-T {B0_T} "
    f"--outdir {MAP_OUTDIR}"
)
print(f"  {cmd_thermo}")

print(f"\n  Python API equivalent:")
print(f"    from thermometry import compute_prf_thermometry")
print(f"    result = compute_prf_thermometry(")
print(f"        phase_series_path = '{PHASE_SERIES}',")
print(f"        reference_path    = '{PHASE_REF}',")
print(f"        te_s              = {TE_THERMO_S},")
print(f"        b0_T              = {B0_T},")
print(f"        alpha_ppm_per_C   = {ALPHA_PPM},")
print(f"        outdir            = '{MAP_OUTDIR}',")
print(f"    )")
print(f"    # result.delta_temp_map   → (x,y,z,T) ΔT in °C per time-point")
print(f"    # result.phase_diff_map   → (x,y,z,T) unwrapped Δφ in radians")
print(f"\n  Physics — sensitivity at {B0_T} T, TE={TE_THERMO_S*1000:.0f} ms:")
gamma_rad = 2 * np.pi * 42.577e6   # rad/(s·T)
sens = 1.0 / (abs(ALPHA_PPM) * 1e-6 * gamma_rad * B0_T * TE_THERMO_S)
print(f"    Phase per °C = α·γ·B0·TE = {1.0/sens:.4f} rad/°C")
print(f"    Temperature resolution (1-sigma @ 0.05 rad noise): "
      f"{0.05 * sens:.2f} °C")

args_thermo = parser.parse_args([
    "thermometry", PHASE_SERIES,
    "--reference", PHASE_REF,
    "--te-s",      str(TE_THERMO_S),
    "--b0-T",      str(B0_T),
    "--outdir",    MAP_OUTDIR,
])
print(f"\n  Parsed args: subcommand={args_thermo.subcommand}  "
      f"te_s={args_thermo.te_s}  b0_T={args_thermo.b0_T}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  List available subcommands via build_parser()
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. List all available CLI subcommands")
print("=" * 60)

# build_parser() returns the top-level argparse.ArgumentParser.
# Inspecting ._subparsers gives access to the registered subcommands.
# This is useful for generating help text or validating subcommand names
# programmatically.

parser = build_parser()

# Collect subcommand names from the first subparser action group
subcommand_names = []
for action in parser._subparsers._actions:
    if hasattr(action, "choices") and action.choices:
        subcommand_names = sorted(action.choices.keys())
        break

print(f"\n  Available subcommands ({len(subcommand_names)}):")
for name in subcommand_names:
    subparser = None
    for action in parser._subparsers._actions:
        if hasattr(action, "choices") and action.choices:
            subparser = action.choices.get(name)
            break
    desc = ""
    if subparser is not None:
        desc = (subparser.description or subparser.prog or "").strip()
        # Trim to first sentence for display
        desc = desc.split("\n")[0][:60]
    print(f"    {name:<18} {desc}")

print(f"\n  CLI help (top-level):")
print(f"    python -m mri_suite --help")
print(f"\n  CLI help (subcommand):")
print(f"    python -m mri_suite t1 --help")
print(f"    python -m mri_suite dti --help")
print(f"    python -m mri_suite liver --help")
print(f"    python -m mri_suite qc --help")
print(f"    python -m mri_suite thermometry --help")

# Demonstrate subcommand help output for 't1'
print(f"\n  Subcommand 't1' help text (first 10 lines):")
help_lines = []
for action in parser._subparsers._actions:
    if hasattr(action, "choices") and action.choices and "t1" in action.choices:
        import io
        buf = io.StringIO()
        action.choices["t1"].print_help(buf)
        help_lines = buf.getvalue().splitlines()[:10]
        break
for line in help_lines:
    print(f"    {line}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Verbose / debug logging via --verbose
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. Verbose / debug logging (--verbose flag)")
print("=" * 60)

# Adding --verbose activates DEBUG-level logging throughout mri_suite.
# The equivalent Python API call is to configure the standard library logger:

print(f"\n  CLI usage (adds --verbose to any subcommand):")
print(f"    python -m mri_suite t1 sub01_IR.nii.gz \\")
print(f"        --model ir4 \\")
print(f"        --acq-params '{{\"ti\": [100,300,600,1000,2000]}}' \\")
print(f"        --outdir maps/ \\")
print(f"        --verbose")

print(f"\n  Python API equivalent (set before any mri_suite imports):")
print(f"    import logging")
print(f"    logging.basicConfig(")
print(f"        level   = logging.DEBUG,")
print(f"        format  = '%(asctime)s  %(name)s  %(levelname)s  %(message)s',")
print(f"        datefmt = '%H:%M:%S',")
print(f"    )")
print(f"    # All mri_suite modules will now emit DEBUG messages.")

print(f"\n  Selective module logging (recommended for large pipelines):")
print(f"    logging.getLogger('mri_suite.t1_mapping').setLevel(logging.DEBUG)")
print(f"    logging.getLogger('mri_suite.dicom_bridge').setLevel(logging.WARNING)")

# Demonstrate parsing --verbose
args_v = parser.parse_args([
    "t1", IR_NIFTI,
    "--model",      "ir4",
    "--acq-params", json.dumps({"ti": [100, 300, 600, 1000, 2000]}),
    "--outdir",     MAP_OUTDIR,
    "--verbose",
])
print(f"\n  With --verbose parsed:")
print(f"    args.verbose = {args_v.verbose}  "
      f"→ logging.DEBUG will be activated by the CLI dispatcher")

print(f"\n  Logging output format when --verbose is active:")
verbose_example_lines = [
    "09:14:32  mri_suite.t1_mapping  DEBUG  Loading NIfTI: sub01_IR.nii.gz",
    "09:14:33  mri_suite.t1_mapping  DEBUG  Array shape: (128, 128, 40, 5)",
    "09:14:33  mri_suite.t1_mapping  DEBUG  Fitting IR4 model, 204800 voxels",
    "09:14:35  mri_suite.t1_mapping  INFO   T1 map complete.  "
    "Mean T1 (brain)=952 ms",
]
for line in verbose_example_lines:
    print(f"    {line}")

print(f"\nCLI tutorial complete.  All maps would be written to:")
print(f"  T1 / DTI / Liver / Thermometry: {MAP_OUTDIR}")
print(f"  QC phantom:                     {QC_OUTDIR}")
