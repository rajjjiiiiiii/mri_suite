"""
pydce command-line interface.

Usage
-----
    pydce --dce-image <path> --vfa-image <path> --model Standard \
          --relaxivity 4.5 --pre-contrast-index 4 -o ./output/
"""

from __future__ import annotations

__all__ = [
    "parse_arguments",
    "validate",
    "run_tool",
    "run",
]


import os
from argparse import ArgumentParser, BooleanOptionalAction
from pprint import pformat

from mri_suite.dce.params import init_params


def parse_arguments():
    p = ArgumentParser(
        description="DCE-MRI pharmacokinetic analysis (Tofts / Extended Tofts)",
    )

    # ── Required inputs ───────────────────────────────────────────────────────
    p.add_argument(
        "--dce-image",
        required=True,
        help="Path to a DCE series: a DICOM directory, a single NIfTI file "
        "(.nii/.nii.gz), or a list of NIfTI files.",
    )
    p.add_argument(
        "--relaxivity",
        type=float,
        required=True,
        help="Gadolinium relaxivity (mmol⁻¹ s⁻¹). "
        "Typical values: Gd-DTPA ≈ 4.5 at 3T, ≈ 4.9 at 1.5T.",
    )
    p.add_argument(
        "--model",
        required=True,
        choices=["Standard", "Extended"],
        help="Kinetic model: 'Standard' (Ktrans, ve) or 'Extended' (Ktrans, ve, vp).",
    )
    p.add_argument(
        "--pre-contrast-index",
        type=int,
        required=True,
        help="Index of the last pre-contrast frame (0-based). Frames 0 … N "
        "will be averaged to form the pre-contrast baseline signal.",
    )
    p.add_argument(
        "-o",
        "--output-directory",
        dest="outdir",
        required=True,
        help="Output directory. Created if it does not exist.",
    )

    # ── T1 mapping (mutually exclusive) ───────────────────────────────────────
    t1_group = p.add_mutually_exclusive_group()
    t1_group.add_argument(
        "--vfa-image",
        required=False,
        default=None,
        help="Path to a VFA series (DICOM directory or NIfTI) for T1 mapping. "
        "Requires ≥2 flip angles.",
    )
    t1_group.add_argument(
        "--t1-tissue",
        type=float,
        required=False,
        default=None,
        help="Fixed pre-contrast T1 in tissue (s, or ms if > 20). "
        "Used when no VFA series is available.",
    )

    p.add_argument(
        "--t1-idif",
        type=float,
        required=False,
        default=None,
        help="Fixed pre-contrast T1 in blood / IDIF voxels (s, or ms if > 20). "
        "Only relevant when --t1-tissue is set and an IDIF is used.",
    )

    # ── AIF ───────────────────────────────────────────────────────────────────
    p.add_argument(
        "--aif",
        required=False,
        default="Parker",
        choices=["Parker", "Checkley", "Yankeelov"],
        help="Population AIF model to use when no IDIF is provided. "
        "Default: Parker (human). Use Checkley or Yankeelov for preclinical.",
    )
    p.add_argument(
        "--hematocrit",
        type=float,
        required=False,
        default=0.45,
        help="Hematocrit [0, 1]. Used to convert blood to plasma concentration "
        "for the Parker AIF. Default 0.45.",
    )

    # ── IDIF ──────────────────────────────────────────────────────────────────
    p.add_argument(
        "--idif-file",
        required=False,
        default=None,
        help="NIfTI mask (.nii/.nii.gz) defining the IDIF voxels (e.g. aorta ROI). "
        "Non-zero voxels are included in the mean IDIF signal.",
    )
    p.add_argument(
        "--idif-label",
        type=int,
        required=False,
        default=None,
        help="Integer label to select from a multi-label IDIF mask. "
        "If omitted, all non-zero voxels are used.",
    )

    # ── Tissue ROI ────────────────────────────────────────────────────────────
    p.add_argument(
        "--roi-file",
        required=False,
        default=None,
        help="NIfTI mask (.nii/.nii.gz) defining the tissue ROI for analysis. "
        "Non-zero voxels are fitted; all others are skipped.",
    )
    p.add_argument(
        "--roi-label",
        type=int,
        required=False,
        default=None,
        help="Integer label to select from a multi-label ROI mask. "
        "If omitted, all non-zero voxels are used.",
    )

    # ── Acquisition ───────────────────────────────────────────────────────────
    p.add_argument(
        "--frame-duration",
        type=float,
        required=False,
        default=None,
        help="Frame duration in seconds. Overrides the value derived from "
        "DICOM/NIfTI headers when provided.",
    )

    # ── Motion correction ─────────────────────────────────────────────────────
    p.add_argument(
        "--motion-correction",
        action=BooleanOptionalAction,
        default=None,
        help="Frame-by-frame rigid motion correction (ANTs QuickRigid), "
        "first frame as reference. On by default, as in the library; "
        "use --no-motion-correction to skip it.",
    )
    p.add_argument(
        "--motion-correction-options",
        nargs="*",
        required=False,
        default=[],
        help="Additional options passed to ants.registration, as key=value "
        "or key value pairs, e.g. verbose=false aff_sampling=32.",
    )

    # ── Corrections ───────────────────────────────────────────────────────────
    p.add_argument(
        "--b1-map",
        required=False,
        default=None,
        help="Path to a B1 ratio map NIfTI (actual/nominal FA, values ~0–2). "
        "Applied before VFA T1 fitting to correct flip angle inhomogeneity.",
    )
    p.add_argument(
        "--rf-spoiling-phi0",
        type=float,
        required=False,
        default=None,
        help="RF spoiling increment in degrees (e.g. 117). When provided, the "
        "Preibisch & Deichmann (2009) T1 bias correction is applied.",
    )

    # ── Output options ────────────────────────────────────────────────────────
    p.add_argument(
        "--save-inputs-pkl",
        action="store_true",
        help="Save an Inputs.pkl debug file alongside the parameter maps.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved parameters without running the analysis.",
    )

    return p.parse_args()


def _parse_option_value(text: str):
    """Turn a CLI option string into a bool, int, float or (else) str."""
    low = text.strip().lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("none", "null"):
        return None
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def _parse_options(opts) -> dict:
    """Parse ['k=v', ...] or ['k', 'v', ...] into a typed dict."""
    out = {}
    opts = list(opts or [])
    if opts and all("=" in o for o in opts):
        for o in opts:
            k, v = o.split("=", 1)
            out[k] = _parse_option_value(v)
        return out
    if len(opts) % 2:
        raise ValueError(f"Options must be key=value or key value pairs, got {opts}")
    for k, v in zip(opts[0::2], opts[1::2]):
        out[k] = _parse_option_value(v)
    return out


def _file_provided(f) -> bool:
    """Return True if f is a non-empty string or non-None value."""
    if isinstance(f, str):
        return f != ""
    return f is not None


def validate(args) -> dict:
    """
    Map parsed CLI arguments to a pydce params dict.

    Returns
    -------
    dict compatible with DCE(params=...).
    """
    params = init_params()

    params["Model"] = args.model
    params["Relaxivity"] = args.relaxivity
    params["Hematocrit"] = args.hematocrit
    params["FrameDuration"] = args.frame_duration
    params["AIF"] = args.aif
    params["PreContrastIndex"] = args.pre_contrast_index

    # Fixed T1
    if not _file_provided(args.vfa_image):
        if args.t1_tissue is None:
            raise ValueError("--t1-tissue must be set when --vfa-image is not provided.")
        params["FixedT1"]["enabled"] = True
        params["FixedT1"]["Tissue"] = args.t1_tissue
        if _file_provided(args.idif_file):
            if args.t1_idif is None:
                raise ValueError(
                    "--t1-idif must be set when --vfa-image is not provided and an IDIF is used."
                )
            params["FixedT1"]["IDIF"] = args.t1_idif

    # IDIF
    if _file_provided(args.idif_file):
        params["IDIF"]["enabled"] = True
        params["IDIF"]["file"] = args.idif_file
        params["IDIF"]["label"] = args.idif_label

    # Tissue ROI
    if _file_provided(args.roi_file):
        params["ROI"]["enabled"] = True
        params["ROI"]["file"] = args.roi_file
        params["ROI"]["label"] = args.roi_label

    # Motion correction
    if args.motion_correction is not None:
        params["MotionCorrection"]["enabled"] = args.motion_correction
    if params["MotionCorrection"]["enabled"] and args.motion_correction_options:
        params["MotionCorrection"]["kwargs"].update(_parse_options(args.motion_correction_options))

    # B1 correction
    if _file_provided(args.b1_map):
        params["B1Correction"]["enabled"] = True
        params["B1Correction"]["file"] = args.b1_map

    # RF spoiling
    if args.rf_spoiling_phi0 is not None:
        params["RFSpoilingCorrection"]["enabled"] = True
        params["RFSpoilingCorrection"]["phi0_deg"] = args.rf_spoiling_phi0

    return params


def run_tool(dce_image, vfa_image=None, params=None, outdir="./", save_inputs_pkl=False):
    """
    Instantiate DCE, run analysis, and write outputs.

    Parameters
    ----------
    dce_image : str
        Path to DCE image.
    vfa_image : str or None
        Path to VFA image.
    params : dict or None
        pydce params dict (from init_params() / validate()).
    outdir : str
        Output directory.
    save_inputs_pkl : bool
        Whether to write Inputs.pkl alongside maps.

    Returns
    -------
    DCEResult
    """
    from mri_suite.dce.classes import DCE

    os.makedirs(outdir, exist_ok=True)
    tool = DCE(dce_image, vfa=vfa_image, params=params or {})
    result = tool.run(contrast_tp=params.get("PreContrastIndex") if params else None)
    result.write_maps(outdir=outdir, save_inputs_pkl=save_inputs_pkl)
    result.write_plots(outdir=outdir)
    return result


def run():
    """Entry point for the `pydce` console script."""
    args = parse_arguments()
    params = validate(args)

    if args.dry_run:
        print("DCE analysis — dry run")
        print("  DCE image :", args.dce_image)
        if args.vfa_image:
            print("  VFA image :", args.vfa_image)
        print("  Output dir:", args.outdir)
        print("  Parameters:")
        print("    " + pformat(params).replace("\n", "\n    "))
        return

    run_tool(
        args.dce_image,
        vfa_image=args.vfa_image,
        params=params,
        outdir=args.outdir,
        save_inputs_pkl=args.save_inputs_pkl,
    )
