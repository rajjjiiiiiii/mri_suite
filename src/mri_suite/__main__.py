"""
mri_suite — batch-runner dispatcher
=====================================
Makes the package runnable as::

    python -m mri_suite <subcommand> [options]
    uv run python -m mri_suite <subcommand> [options]

Each subcommand maps to one quantitative-MRI processing function and accepts
a positional ``input`` NIfTI path plus module-specific ``--flag`` arguments.

Subcommands
-----------
  t1           T1 relaxometry (IR / SR / VFA / Look-Locker)
  t2           T2 / T2* relaxometry (SE / multi-echo / T2-prep)
  dti          Diffusion tensor imaging (DTI)
  dce          DCE pharmacokinetic analysis (Tofts / Extended Tofts)
  asl          Arterial spin labelling — CBF mapping
  cest         CEST Z-spectrum computation
  liver        R2* + liver iron concentration (LIC)
  cardiac      MOLLI T1 mapping
  qc           ACR phantom quality control
  thermometry  PRF-shift MRI thermometry
  tractography White-matter tractography (FACT / RK4)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import cast

from mri_suite._version import __version__

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_json_arg(value: str) -> dict | list:
    """
    Parse *value* as either:
      - a JSON string  → decoded inline
      - a path to a .json file → read and decoded
    """
    path = Path(value)
    if path.exists() and path.suffix.lower() == ".json":
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            print(f"[mri_suite] ERROR: could not parse JSON file {value!r}: {exc}", file=sys.stderr)
            sys.exit(1)
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        print(f"[mri_suite] ERROR: could not parse JSON argument {value!r}: {exc}", file=sys.stderr)
        sys.exit(1)


def _print_stats(label: str, arr) -> None:
    """Print min/max/mean for the primary output map."""
    import numpy as np

    a = np.asarray(arr, dtype=float)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        print(f"  {label}: (no finite voxels)")
    else:
        print(
            f"  {label}: min={finite.min():.4g}  "
            f"max={finite.max():.4g}  "
            f"mean={finite.mean():.4g}  "
            f"({finite.size} finite voxels)"
        )


# ---------------------------------------------------------------------------
# Parent parser (common flags)
# ---------------------------------------------------------------------------


def _make_parent_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument(
        "--outdir",
        default="output",
        metavar="DIR",
        help="Output directory (default: %(default)s).",
    )
    p.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="More log output on stderr: -v for INFO, -vv for DEBUG.",
    )
    p.add_argument(
        "-q",
        "--quiet",
        action="count",
        default=0,
        help="Less log output on stderr: -q for errors only, -qq for critical only.",
    )
    return p


def _log_level(verbose: int, quiet: int) -> int:
    """Map ``-v``/``-q`` counts to a logging level (WARNING when neither is given)."""
    steps = verbose - quiet
    if steps >= 2:
        return logging.DEBUG
    if steps == 1:
        return logging.INFO
    if steps == 0:
        return logging.WARNING
    if steps == -1:
        return logging.ERROR
    return logging.CRITICAL


def _configure_logging(args: argparse.Namespace) -> None:
    """Send log records to stderr so results on stdout stay clean."""
    logging.basicConfig(
        level=_log_level(getattr(args, "verbose", 0), getattr(args, "quiet", 0)),
        format="%(levelname)s %(name)s: %(message)s",
        force=True,
    )


# ---------------------------------------------------------------------------
# Sub-parser builders
# ---------------------------------------------------------------------------


def _add_t1(sub, parent):
    p = sub.add_parser(
        "t1",
        parents=[parent],
        help="T1 relaxometry — fit pixel-wise T1 maps.",
        description=(
            "Fit a pixel-wise T1 map from a 4-D NIfTI using one of the supported "
            "models: ir4 (4-param IR), ir2 (ideal IR), sr (saturation recovery), "
            "vfa (Ernst equation), ll (Look-Locker / MOLLI)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m mri_suite t1 sub01_IR.nii.gz --model ir4 "
            "--acq-params '{\"ti\":[100,500,1000,2000,3000]}'\n"
            "  python -m mri_suite t1 sub01_VFA.nii.gz --model vfa "
            "--acq-params params.json"
        ),
    )
    p.add_argument("input", help="Path to 4-D input NIfTI file.")
    p.add_argument(
        "--model",
        required=True,
        choices=["ir4", "ir2", "sr", "vfa", "ll"],
        help="T1 acquisition model to fit.",
    )
    p.add_argument(
        "--acq-params",
        required=True,
        metavar="JSON",
        help=(
            "Acquisition parameters as a JSON string or path to a .json file. "
            'ir4/ir2/ll → {"ti": [ms, ...]}, '
            'sr → {"ts": [ms, ...]}, '
            'vfa → {"fa_deg": [...], "tr_ms": <float>}.'
        ),
    )
    return p


def _add_t2(sub, parent):
    p = sub.add_parser(
        "t2",
        parents=[parent],
        help="T2/T2* relaxometry — fit pixel-wise T2 maps.",
        description=(
            "Fit a pixel-wise T2 or T2* map from a 4-D NIfTI. "
            "Models: t2se (single-exp SE), t2me (multi-exp NNLS), "
            "t2s (GRE T2*), t2p (T2-prep)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m mri_suite t2 sub01_MSE.nii.gz --model t2se "
            "--acq-params '{\"te\":[10,30,60,90,120]}'\n"
            "  python -m mri_suite t2 sub01_GRE.nii.gz --model t2s "
            "--acq-params '{\"te\":[2.5,5,10,20,40]}'"
        ),
    )
    p.add_argument("input", help="Path to 4-D input NIfTI file.")
    p.add_argument(
        "--model",
        required=True,
        choices=["t2se", "t2me", "t2s", "t2p"],
        help="T2 acquisition model to fit.",
    )
    p.add_argument(
        "--acq-params",
        required=True,
        metavar="JSON",
        help=(
            "Acquisition parameters as a JSON string or path to a .json file. "
            't2se/t2me/t2s/t2p → {"te": [ms, ...]}; '
            't2me additionally accepts {"t2_grid": [ms, ...]}.'
        ),
    )
    return p


def _add_dti(sub, parent):
    p = sub.add_parser(
        "dti",
        parents=[parent],
        help="DTI — diffusion tensor imaging (MD, FA, AD, RD).",
        description=(
            "Fit the diffusion tensor from a 4-D DWI NIfTI using weighted "
            "log-linear least squares. Outputs MD, FA, AD, RD, and full tensor maps."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m mri_suite dti sub01_DWI.nii.gz "
            "--bvals sub01.bval --bvecs sub01.bvec"
        ),
    )
    p.add_argument("input", help="Path to 4-D DWI NIfTI file.")
    p.add_argument(
        "--bvals",
        required=True,
        metavar="FILE",
        help="FSL-style .bval file (one b-value per volume, space-separated).",
    )
    p.add_argument(
        "--bvecs",
        required=True,
        metavar="FILE",
        help="FSL-style .bvec file (3 rows × N columns, unit gradient directions).",
    )
    return p


def _add_dce(sub, parent):
    p = sub.add_parser(
        "dce",
        parents=[parent],
        help="DCE pharmacokinetic analysis (Tofts / Extended Tofts).",
        description=(
            "Run DCE-MRI pharmacokinetic fitting using the pydce pipeline. "
            "Outputs Ktrans, ve (and vp for Extended Tofts) maps."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m mri_suite dce sub01_DCE.nii.gz "
            '--aif-json \'{"aif_t":[0,10,20], "aif_cp":[0,1,0.5]}\' '
            "--model Standard --relaxivity 4.5 --pre-contrast-index 4"
        ),
    )
    p.add_argument("input", help="Path to 4-D DCE NIfTI file.")
    p.add_argument(
        "--aif-json",
        required=True,
        metavar="JSON",
        help=(
            "AIF (arterial input function) as a JSON string or path to a .json file "
            "with keys 'aif_t' (s) and 'aif_cp' (mM). "
            'Example: \'{"aif_t":[0,10,20], "aif_cp":[0,1,0.5]}\'.'
        ),
    )
    p.add_argument(
        "--model",
        default="Standard",
        choices=["Standard", "Extended"],
        help=(
            "Kinetic model: 'Standard' (Ktrans, ve) or 'Extended' (Ktrans, ve, vp). "
            "Default: %(default)s."
        ),
    )
    p.add_argument(
        "--relaxivity",
        type=float,
        default=4.5,
        metavar="R1",
        help="Contrast agent relaxivity in mmol⁻¹s⁻¹ (default: %(default)s at 3T).",
    )
    p.add_argument(
        "--pre-contrast-index",
        type=int,
        default=4,
        metavar="N",
        help="0-based index of last pre-contrast frame (default: %(default)s).",
    )
    return p


def _add_asl(sub, parent):
    p = sub.add_parser(
        "asl",
        parents=[parent],
        help="ASL perfusion — cerebral blood flow (CBF) mapping.",
        description=(
            "Quantify CBF from pulsed (PASL) or pseudo-continuous (pCASL) ASL data "
            "using the Buxton general kinetic model."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m mri_suite asl sub01_ASL.nii.gz --model pcasl "
            '--acq-params \'{"pld_s":1.8,"tau_s":1.8,"m0_image":"M0.nii.gz"}\''
        ),
    )
    p.add_argument("input", help="Path to 4-D ASL NIfTI file (ΔM volumes).")
    p.add_argument(
        "--model",
        default="pcasl",
        choices=["pcasl", "pasl", "multi"],
        help=("ASL acquisition model: 'pcasl' (default), 'pasl', or 'multi' (multi-TI)."),
    )
    p.add_argument(
        "--acq-params",
        required=True,
        metavar="JSON",
        help=(
            "Acquisition parameters as a JSON string or path to a .json file. "
            'pcasl/pasl: {"pld_s": <float>, "tau_s": <float>, '
            '"m0_image": "<path>"}. '
            'multi: {"ti_s": [...], "tau_s": <float>, "m0_image": "<path>"}.'
        ),
    )
    return p


def _add_cest(sub, parent):
    p = sub.add_parser(
        "cest",
        parents=[parent],
        help="CEST — compute Z-spectrum from a 4-D CEST series.",
        description=(
            "Compute the normalised Z-spectrum Z(ω) = S(ω)/S0 from a "
            "4-D CEST NIfTI. Optionally supply a separate S0 reference image."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m mri_suite cest sub01_CEST.nii.gz "
            "--offsets-json '[-5,-4,-3,-2,-1,0,1,2,3,4,5]'\n"
            "  python -m mri_suite cest sub01_CEST.nii.gz "
            "--s0 sub01_S0.nii.gz --offsets-json offsets.json"
        ),
    )
    p.add_argument("input", help="Path to 4-D CEST NIfTI file.")
    p.add_argument(
        "--s0",
        default=None,
        metavar="FILE_OR_NONE",
        help=(
            "Path to unsaturated S0 reference NIfTI (optional). "
            "If omitted, S0 is estimated as the per-voxel maximum along the offset axis."
        ),
    )
    p.add_argument(
        "--offsets-json",
        required=True,
        metavar="JSON",
        help=(
            "RF offset frequencies in ppm as a JSON array or path to a .json file. "
            "Example: '[-5,-4,-3,...,4,5]'. "
            "Length must match the 4th dimension of the input NIfTI."
        ),
    )
    return p


def _add_liver(sub, parent):
    p = sub.add_parser(
        "liver",
        parents=[parent],
        help="Liver iron — R2* mapping + liver iron concentration (LIC).",
        description=(
            "Fit R2* from multi-echo GRE data, then convert to liver iron "
            "concentration (LIC) using published calibration models."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m mri_suite liver sub01_ME.nii.gz "
            "--te-ms-json '[2.5,5,10,20,40]'\n"
            "  python -m mri_suite liver sub01_ME.nii.gz "
            "--te-ms-json te_times.json --lic-model wood2005 --field-T 1.5"
        ),
    )
    p.add_argument("input", help="Path to 4-D multi-echo magnitude GRE NIfTI.")
    p.add_argument(
        "--te-ms-json",
        required=True,
        metavar="JSON",
        help=(
            "Echo times in milliseconds as a JSON array or path to a .json file. "
            "Example: '[2.5, 5.0, 10.0, 20.0, 40.0]'."
        ),
    )
    p.add_argument(
        "--lic-model",
        default="wood2005",
        choices=["wood2005", "rydahl2018", "st_pierre2005"],
        help=(
            "LIC calibration model (default: %(default)s = Wood 2005, 1.5 T R2*). "
            "st_pierre2005 is an R2 calibration and is rejected for R2* input."
        ),
    )
    p.add_argument(
        "--field-T",
        type=float,
        default=1.5,
        metavar="TESLA",
        help="Main field strength in Tesla (default: %(default)s).",
    )
    return p


def _add_cardiac(sub, parent):
    p = sub.add_parser(
        "cardiac",
        parents=[parent],
        help="Cardiac T1 mapping — fit MOLLI / ShMOLLI inversion-recovery data.",
        description=(
            "Fit pixel-wise T1 maps from cardiac MOLLI or ShMOLLI data using a "
            "3-parameter model |A − B·exp(−TI/T1*)| with T1 = T1*(B/A − 1) correction."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m mri_suite cardiac sub01_MOLLI.nii.gz "
            "--ti-ms-json '[100,200,400,800,1200,2400,4800]'"
        ),
    )
    p.add_argument("input", help="Path to 4-D MOLLI NIfTI file.")
    p.add_argument(
        "--ti-ms-json",
        required=True,
        metavar="JSON",
        help=(
            "Inversion times in milliseconds as a JSON array or path to a .json file. "
            "Example: '[100, 180, 260, 1100, 1180, 1260, 1900]'."
        ),
    )
    p.add_argument(
        "--method",
        default="MOLLI",
        choices=["MOLLI", "ShMOLLI"],
        help="Fitting method (default: %(default)s).",
    )
    return p


def _add_qc(sub, parent):
    p = sub.add_parser(
        "qc",
        parents=[parent],
        help="ACR phantom quality control — SNR, geometry, uniformity, ghosting.",
        description=(
            "Run the full ACR phantom QC suite (SNR, geometric accuracy, "
            "image uniformity, ghosting, slice thickness) on a 2-D phantom image."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m mri_suite qc phantom_slice.nii.gz\n"
            "  python -m mri_suite qc phantom_slice.nii.gz "
            "--voxel-size-mm 1.0 --outdir ./qc_results/"
        ),
    )
    p.add_argument("input", help="Path to a single-slice (2-D) phantom NIfTI file.")
    p.add_argument(
        "--voxel-size-mm",
        type=float,
        default=1.0,
        metavar="MM",
        help="In-plane voxel size in mm (default: %(default)s).",
    )
    return p


def _add_thermometry(sub, parent):
    p = sub.add_parser(
        "thermometry",
        parents=[parent],
        help="MRI thermometry — temperature maps via PRF-shift method.",
        description=(
            "Compute temperature change maps from the proton resonance frequency "
            "(PRF) shift between a phase series and a baseline reference. "
            "ΔT = Δφ / (α · γ · B0 · TE · 2π)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m mri_suite thermometry phase_series.nii.gz "
            "--reference baseline_phase.nii.gz --te-s 0.02 --b0-T 3.0"
        ),
    )
    p.add_argument("input", help="Path to 4-D phase series NIfTI file (radians).")
    p.add_argument(
        "--reference",
        required=True,
        metavar="FILE",
        help="Path to baseline (pre-heating) phase NIfTI file (radians).",
    )
    p.add_argument(
        "--te-s",
        type=float,
        required=True,
        metavar="SECONDS",
        help="Echo time in seconds. Example: 0.02 (20 ms).",
    )
    p.add_argument(
        "--b0-T",
        type=float,
        required=True,
        metavar="TESLA",
        help="Main magnetic field strength in Tesla. Example: 3.0.",
    )
    return p


def _add_tractography(sub, parent):
    p = sub.add_parser(
        "tractography",
        parents=[parent],
        help="White-matter tractography — FACT or RK4 streamline tracking.",
        description=(
            "Generate deterministic streamlines from a primary eigenvector (PEV) "
            "field and FA map using FACT or 4th-order Runge-Kutta (RK4) propagation."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m mri_suite tractography pev.nii.gz "
            "--fa fa.nii.gz --mask wm_mask.nii.gz --method fact\n"
            "  python -m mri_suite tractography pev.nii.gz "
            "--fa fa.nii.gz --mask wm_mask.nii.gz --method rk4 "
            "--fa-threshold 0.15 --step-mm 0.5"
        ),
    )
    p.add_argument(
        "input",
        help="Path to 4-D primary eigenvector (PEV) NIfTI, shape (x, y, z, 3).",
    )
    p.add_argument(
        "--fa",
        required=True,
        metavar="FILE",
        help="Path to FA map NIfTI, shape (x, y, z), values in [0, 1].",
    )
    p.add_argument(
        "--mask",
        required=True,
        metavar="FILE",
        help="Path to white-matter seed/tracking mask NIfTI (binary).",
    )
    p.add_argument(
        "--method",
        default="fact",
        choices=["fact", "rk4"],
        help="Propagation algorithm: 'fact' (default) or 'rk4'.",
    )
    p.add_argument(
        "--fa-threshold",
        type=float,
        default=0.2,
        metavar="FA",
        help="Stop tracking when FA drops below this value (default: %(default)s).",
    )
    p.add_argument(
        "--step-mm",
        type=float,
        default=1.0,
        metavar="MM",
        help="Step size in mm (default: %(default)s).",
    )
    p.add_argument(
        "--max-length-mm",
        type=float,
        default=300.0,
        metavar="MM",
        help="Maximum streamline length in mm (default: %(default)s mm).",
    )
    return p


# ---------------------------------------------------------------------------
# Public parser builder (exposed for tests)
# ---------------------------------------------------------------------------


def _add_run(sub):
    p = sub.add_parser(
        "run",
        help="Run a YAML pipeline over a cohort (BIDS dataset or subject list).",
        description=(
            "Run every step of a pipeline file for every subject/session.\n"
            "Finished steps are skipped on rerun unless their inputs or settings\n"
            "changed.  See `mri_suite.pipeline` for the file format."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("config", metavar="PIPELINE.yaml", help="Pipeline file.")
    p.add_argument(
        "--participant",
        nargs="+",
        metavar="LABEL",
        help="Only these subjects (with or without the 'sub-' prefix).",
    )
    p.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=1,
        help="Subjects to process at a time (-1: one per core; default %(default)s).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Check the pipeline and list what would run, without running it.",
    )
    p.add_argument("--force", action="store_true", help="Rerun finished steps.")
    p.add_argument(
        "--results-only",
        action="store_true",
        help="Only rebuild the cohort results table from the outputs on disk.",
    )
    p.add_argument(
        "--report",
        action="store_true",
        help="Also write the HTML QC report (qc_report.html) after the run.",
    )
    p.add_argument(
        "--report-only",
        action="store_true",
        help="Only write the HTML QC report from the outputs on disk.",
    )
    # `run` shows progress (INFO) by default; -v and -q move one level from there.
    p.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="More log output on stderr (default INFO): -v for DEBUG.",
    )
    p.add_argument(
        "-q",
        "--quiet",
        action="count",
        default=0,
        help="Less log output on stderr: -q for warnings only, -qq for errors only.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build and return the top-level argument parser."""
    parent = _make_parent_parser()

    parser = argparse.ArgumentParser(
        prog="mri-suite",
        description=(
            "mri_suite — batch-runner for quantitative MRI processing.\n\n"
            "Run a subcommand with -h / --help for full usage, e.g.:\n"
            "  mri-suite t1 --help      (or: python -m mri_suite t1 --help)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"mri_suite {__version__}",
    )

    sub = parser.add_subparsers(dest="subcommand", metavar="SUBCOMMAND")
    sub.required = True

    _add_t1(sub, parent)
    _add_t2(sub, parent)
    _add_dti(sub, parent)
    _add_dce(sub, parent)
    _add_asl(sub, parent)
    _add_cest(sub, parent)
    _add_liver(sub, parent)
    _add_cardiac(sub, parent)
    _add_qc(sub, parent)
    _add_thermometry(sub, parent)
    _add_tractography(sub, parent)
    _add_run(sub)

    return parser


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def _run_t1(args: argparse.Namespace) -> None:
    acq_params = _load_json_arg(args.acq_params)

    import importlib

    mod = importlib.import_module("mri_suite.mapping.relaxometry.t1_t2_mapping")
    result = mod.calculate_t1(
        input_image=args.input,
        model=args.model,
        acq_params=acq_params,
        outdir=args.outdir,
    )
    print("T1 mapping complete.")
    _print_stats("t1 (ms)", result["t1"])


def _run_t2(args: argparse.Namespace) -> None:
    acq_params = _load_json_arg(args.acq_params)

    import importlib

    mod = importlib.import_module("mri_suite.mapping.relaxometry.t1_t2_mapping")
    result = mod.calculate_t2(
        input_image=args.input,
        model=args.model,
        acq_params=acq_params,
        outdir=args.outdir,
    )
    print("T2 mapping complete.")
    # The primary output key differs by model
    key = "t2" if "t2" in result else next(iter(result))
    _print_stats(f"{key} (ms)", result[key])


def _run_dti(args: argparse.Namespace) -> None:
    import nibabel as nib
    import numpy as np

    try:
        img = cast(nib.spatialimages.SpatialImage, nib.load(args.bvals))
        b_vals = img.get_fdata().ravel()
    except (OSError, ValueError, nib.filebasedimages.ImageFileError):
        try:
            b_vals = np.loadtxt(args.bvals)
        except (OSError, ValueError) as exc:
            print(
                f"[mri_suite] ERROR: could not load bvals from {args.bvals!r}: {exc}",
                file=sys.stderr,
            )
            sys.exit(1)

    try:
        b_vecs = np.loadtxt(args.bvecs)
        # FSL convention: 3 rows × N cols → transpose to (N, 3)
        if b_vecs.ndim == 2 and b_vecs.shape[0] == 3 and b_vecs.shape[1] != 3:
            b_vecs = b_vecs.T
    except (OSError, ValueError) as exc:
        print(
            f"[mri_suite] ERROR: could not load bvecs from {args.bvecs!r}: {exc}", file=sys.stderr
        )
        sys.exit(1)

    import importlib

    mod = importlib.import_module("mri_suite.mapping.diffusion.dwi_mapping")
    result = mod.calculate_dti(
        input_image=args.input,
        b_vals=b_vals,
        b_vecs=b_vecs,
        outdir=args.outdir,
    )
    print("DTI fitting complete.")
    _print_stats("FA", result["FA"])
    _print_stats("MD (mm²/s)", result["MD"])


def _run_dce(args: argparse.Namespace) -> None:
    aif_data = _load_json_arg(args.aif_json)

    from mri_suite.dce.cli import run_tool
    from mri_suite.dce.params import init_params

    params = init_params()
    params["Model"] = args.model
    params["Relaxivity"] = args.relaxivity
    params["PreContrastIndex"] = args.pre_contrast_index

    # Inject AIF if provided as explicit keys
    if isinstance(aif_data, dict):
        for k, v in aif_data.items():
            params[k] = v

    result = run_tool(
        dce_image=args.input,
        params=params,
        outdir=args.outdir,
    )
    print("DCE analysis complete.")
    if hasattr(result, "ktrans") and result.ktrans is not None:
        _print_stats("Ktrans (min⁻¹)", result.ktrans)
    else:
        print("  (output maps written to", args.outdir, ")")


def _run_asl(args: argparse.Namespace) -> None:
    acq_params = _load_json_arg(args.acq_params)

    import importlib

    mod = importlib.import_module("mri_suite.mapping.perfusion.asl_mapping")
    result = mod.calculate_cbf(
        asl_image=args.input,
        model=args.model,
        acq_params=acq_params,
        outdir=args.outdir,
    )
    print("ASL CBF mapping complete.")
    _print_stats("CBF (mL/100g/min)", result["cbf"])


def _run_cest(args: argparse.Namespace) -> None:
    import numpy as np

    offsets = _load_json_arg(args.offsets_json)
    offsets_ppm = np.asarray(offsets, dtype=np.float64)

    import importlib

    mod = importlib.import_module("mri_suite.mapping.exchange.cest_mapping")
    result = mod.compute_zspectrum(
        cest_series=args.input,
        s0_image=args.s0,
        offsets_ppm=offsets_ppm,
        outdir=args.outdir,
    )
    print("CEST Z-spectrum computation complete.")
    _print_stats("Z-spectrum mean across offsets", result["z_spectrum"].mean(axis=-1))


def _run_liver(args: argparse.Namespace) -> None:
    if args.lic_model == "st_pierre2005":
        # This command fits GRE R2*; St Pierre 2005 is a spin-echo R2 calibration.
        raise SystemExit(
            "--lic-model st_pierre2005 is a spin-echo R2 (FerriScan) calibration "
            "and does not apply to the GRE R2* this command fits; use wood2005 "
            "(1.5 T R2*), or call estimate_lic(model='st_pierre2005') on an R2 map."
        )

    import numpy as np

    te_ms = _load_json_arg(args.te_ms_json)

    import importlib

    mod = importlib.import_module("mri_suite.mapping.body.liver_mapping")

    r2star_result = mod.fit_r2star(
        multi_echo_image=args.input,
        te_ms=np.asarray(te_ms, dtype=np.float64),
        outdir=args.outdir,
    )
    print("R2* fitting complete.")
    _print_stats("R2* (s⁻¹)", r2star_result["r2star_map"])

    lic_result = mod.estimate_lic(
        r2star_map=r2star_result["r2star_map"],
        field_T=args.field_T,
        model=args.lic_model,
    )
    print("LIC estimation complete.")
    _print_stats("LIC (mg Fe/g dry wt)", lic_result["lic_map"])


def _run_cardiac(args: argparse.Namespace) -> None:
    import numpy as np

    ti_ms = _load_json_arg(args.ti_ms_json)

    import importlib

    mod = importlib.import_module("mri_suite.mapping.body.cardiac_mapping")
    result = mod.fit_molli_t1(
        ir_image=args.input,
        ti_ms=np.asarray(ti_ms, dtype=np.float64),
        outdir=args.outdir,
        method=args.method,
    )
    print("Cardiac T1 mapping complete.")
    _print_stats("T1 (ms)", result["t1_map"])


def _run_qc(args: argparse.Namespace) -> None:
    import importlib

    import ants

    img = ants.image_read(args.input)
    arr = img.numpy()

    # acr_phantom_report expects a 2-D array
    if arr.ndim == 3:
        arr = arr[:, :, 0]

    mod = importlib.import_module("mri_suite.qc.phantom_qc")
    report = mod.acr_phantom_report(
        image=arr,
        voxel_size_mm=args.voxel_size_mm,
        outdir=args.outdir,
    )
    print("ACR QC complete.")
    snr = report.get("snr", {})
    if "snr" in snr:
        print(f"  SNR:              {snr['snr']:.2f}")
    piu = report.get("image_uniformity", {})
    if "piu_percent" in piu:
        print(f"  PIU (%):          {piu['piu_percent']:.2f}  (passed={piu.get('passed')})")
    geom = report.get("geometric_accuracy", {})
    if "measured_diameter_mm" in geom:
        print(
            f"  Geom diameter mm: {geom['measured_diameter_mm']:.2f} (passed={geom.get('passed')})"
        )


def _run_thermometry(args: argparse.Namespace) -> None:
    import importlib

    import ants

    phase_img = ants.image_read(args.input)
    phase_arr = phase_img.numpy()

    ref_img = ants.image_read(args.reference)
    ref_arr = ref_img.numpy()

    mod = importlib.import_module("mri_suite.mapping.thermometry.mri_thermometry")
    result = mod.compute_prf_temperature(
        phase_series=phase_arr,
        phase_reference=ref_arr,
        te_s=args.te_s,
        b0_T=args.b0_T,
        outdir=args.outdir,
    )
    print("PRF thermometry complete.")
    _print_stats("ΔT (°C)", result["delta_temperature"])


def _run_tractography(args: argparse.Namespace) -> None:
    import importlib

    import ants
    import numpy as np

    pev_img = ants.image_read(args.input)
    pev_arr = pev_img.numpy()

    fa_img = ants.image_read(args.fa)
    fa_arr = fa_img.numpy()

    mask_img = ants.image_read(args.mask)
    mask_arr = mask_img.numpy().astype(bool)

    # Build seed list from all foreground voxels in the mask
    voxel_size = tuple(float(v) for v in pev_img.spacing[:3])
    seed_vox = np.argwhere(mask_arr)
    # Convert to mm
    seeds_mm = seed_vox * np.array(voxel_size)

    mod = importlib.import_module("mri_suite.analysis.tractography")
    streamlines = mod.generate_streamlines(
        pev_field=pev_arr,
        fa_map=fa_arr,
        seeds_mm=seeds_mm,
        method=args.method,
        voxel_size=voxel_size,
        fa_threshold=args.fa_threshold,
        step_mm=args.step_mm,
        max_length_mm=args.max_length_mm,
        brain_mask=mask_arr,
    )
    print(f"Tractography complete: {len(streamlines)} streamlines generated.")
    if streamlines:
        lengths = [len(sl) * args.step_mm for sl in streamlines]
        import numpy as _np

        lengths_arr = _np.asarray(lengths)
        print(
            f"  Length (mm): min={lengths_arr.min():.1f}  "
            f"max={lengths_arr.max():.1f}  "
            f"mean={lengths_arr.mean():.1f}"
        )


# ---------------------------------------------------------------------------
# Dispatch table
# ---------------------------------------------------------------------------


def _run_pipeline(args: argparse.Namespace) -> None:
    from mri_suite.pipeline import Pipeline, PipelineError, format_plan

    # Pipelines have always logged progress at INFO; -q still lowers it.
    logging.basicConfig(
        level=_log_level(getattr(args, "verbose", 0) + 1, getattr(args, "quiet", 0)),
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    pipe = Pipeline.from_yaml(args.config)
    if args.results_only:
        table = pipe.collect_results(args.participant)
        print(f"{pipe.name}: {len(table)} result rows -> {pipe.results_path()}")
        return
    if args.report_only:
        print(f"{pipe.name}: QC report -> {pipe.report(args.participant)}")
        return
    if args.dry_run:
        plans = pipe.plan(args.participant)
        print(format_plan(plans))
        n_missing = sum(p.status == "missing" for p in plans)
        print(
            f"\n{len(plans)} step runs planned, {n_missing} with missing inputs "
            f"-> output: {pipe.output}"
        )
        return
    summary = pipe.run(args.participant, jobs=args.jobs, force=args.force, report=args.report)
    counts = summary["status"].value_counts().to_dict()
    print(f"\n{pipe.name}: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())))
    print(f"  summary: {pipe.output_dir / 'pipeline_summary.tsv'}")
    if pipe.results:
        print(f"  results: {pipe.results_path()}")
    if args.report:
        print(f"  report:  {pipe.output_dir / 'qc_report.html'}")
    if counts.get("failed"):
        raise PipelineError(f"{counts['failed']} step run(s) failed; see the summary")


_HANDLERS = {
    "t1": _run_t1,
    "t2": _run_t2,
    "dti": _run_dti,
    "dce": _run_dce,
    "asl": _run_asl,
    "cest": _run_cest,
    "liver": _run_liver,
    "cardiac": _run_cardiac,
    "qc": _run_qc,
    "thermometry": _run_thermometry,
    "tractography": _run_tractography,
    "run": _run_pipeline,
}


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------


def _write_run_provenance(args: argparse.Namespace) -> None:
    """
    Record how this run was produced: ``<outdir>/provenance_<subcommand>.json``.

    Captures the suite version and git commit, every CLI argument, and a
    SHA-256 of each argument that points at an existing file.
    """
    from mri_suite.core.provenance import build_provenance, write_provenance_json

    params = {k: v for k, v in vars(args).items() if k != "verbose"}
    inputs = [v for v in params.values() if isinstance(v, str) and v and Path(v).is_file()]
    record = build_provenance(
        step=f"cli.{args.subcommand}",
        inputs=inputs,
        parameters=params,
    )
    outdir = Path(getattr(args, "outdir", None) or ".")
    path = write_provenance_json(outdir / f"provenance_{args.subcommand}.json", record)
    print(f"  provenance: {path}")


def main(argv: list[str] | None = None) -> None:
    """
    Entry point for ``python -m mri_suite``.

    Parameters
    ----------
    argv:
        Argument list (defaults to ``sys.argv[1:]``).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args)

    handler = _HANDLERS.get(args.subcommand)
    if handler is None:
        print(f"[mri_suite] ERROR: unknown subcommand {args.subcommand!r}", file=sys.stderr)
        sys.exit(1)

    try:
        handler(args)
        if args.subcommand != "run":  # pipelines write provenance per step
            _write_run_provenance(args)
    except KeyboardInterrupt:
        print("\n[mri_suite] Interrupted.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:  # noqa: BLE001
        print(f"[mri_suite] ERROR in '{args.subcommand}': {exc}", file=sys.stderr)
        if args.verbose:
            import traceback

            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
