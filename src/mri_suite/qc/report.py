"""
HTML quality-control report for a cohort pipeline run.

:func:`cohort_report` reads what :mod:`mri_suite.pipeline` left on disk (each
step's maps, ``provenance.json``, ``pipeline_summary.tsv`` and, with a
``results`` section, ``cohort_results.csv``) and writes one self-contained
``qc_report.html`` (images inline, no external files) plus ``qc_flags.csv``:

- **Flags** — failed and missing steps; cohort outliers (robust z-score of a
  subject's ROI median against the cohort, ``|z| > z_threshold``, with at
  least ``min_cohort`` subjects); ROIs with many non-finite values; ROI files
  that are missing or on another grid; outputs made by different mri-suite
  versions or from a modified working copy.
- **Run status** — subject x step grid (done / missing / failed / not run).
- **Cohort plots** — one strip plot of subject medians per map and ROI.
- **Map gallery** — three slices of every map for every subject, on one
  colour scale per map for the whole cohort, with the first ROI outlined.
- **Provenance** — software versions, each step's function and settings, and
  the values read per subject from sidecars or ``.bval`` files.

From the shell::

    mri-suite run pipeline.yaml --report        # run, then write the report
    mri-suite run pipeline.yaml --report-only   # report on the outputs on disk
"""

from __future__ import annotations

import base64
import html
import io
import json
import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

REPORT_FILE = "qc_report.html"
FLAGS_FILE = "qc_flags.csv"
FLAG_COLUMNS = ["severity", "kind", "subject", "session", "step", "map", "roi", "value", "message"]
_SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}
_STATUS_ORDER = ["done", "skipped", "missing", "failed", "not run"]


@dataclass
class _MapView:
    """One map of one unit, reduced to what the report shows."""

    unit: Any
    step: str
    name: str
    file: str
    slices: list[np.ndarray]  # 2-D float slices
    outlines: list[np.ndarray] | None  # matching boolean ROI outlines
    p2: float
    p98: float
    median: float
    units: str = ""
    note: str = ""


@dataclass
class _Group:
    step: str
    name: str
    views: list[_MapView] = field(default_factory=list)
    vmin: float = 0.0
    vmax: float = 1.0
    units: str = ""


def cohort_report(
    pipe: Any,
    participants: Iterable[str] | None = None,
    *,
    path: str | Path | None = None,
    z_threshold: float = 3.5,
    min_cohort: int = 5,
    nonfinite_threshold: float = 0.1,
    n_slices: int = 3,
    cmap: str = "viridis",
) -> Path:
    """
    Write the HTML QC report for a pipeline's outputs and return its path.

    Parameters
    ----------
    pipe
        A :class:`mri_suite.pipeline.Pipeline`, or the path of its YAML file.
    participants
        Only these subjects (default: every subject of the pipeline).
    path
        Output file (default ``<output>/qc_report.html``); the flags go to
        ``qc_flags.csv`` next to it.
    z_threshold
        Flag a subject whose ROI median has a robust z-score
        ``(x - median) / (1.4826 * MAD)`` beyond this, per map and ROI.
    min_cohort
        Fewest subjects with a value before outliers are flagged.
    nonfinite_threshold
        Flag an ROI when more than this fraction of its voxels is NaN/inf.
    n_slices
        Axial slices shown per map (evenly spaced through the volume).
    cmap
        Matplotlib colour map for the gallery.
    """
    import pandas as pd

    from mri_suite.pipeline import Pipeline

    if not isinstance(pipe, Pipeline):
        pipe = Pipeline.from_yaml(pipe)
    units = pipe.units(participants)
    out = Path(path) if path else pipe.output / REPORT_FILE
    out.parent.mkdir(parents=True, exist_ok=True)

    status = _status_table(pipe, units)
    prov = _provenance(pipe, units)
    results = _results_table(pipe, units)
    groups = _gallery(pipe, units, n_slices)

    flags = _status_flags(status)
    flags += _version_flags(prov)
    if results is not None:
        outliers, outlier_flags = _outliers(results, z_threshold, min_cohort)
        flags += outlier_flags
        flags += _roi_flags(results, nonfinite_threshold)
    else:
        outliers = set()
    flags.sort(key=lambda f: (_SEVERITY_ORDER[f["severity"]], f["kind"], f["subject"]))
    flag_table = pd.DataFrame(flags, columns=FLAG_COLUMNS)
    flag_table.to_csv(out.with_name(FLAGS_FILE), index=False)

    body = [
        _header(pipe, units, prov),
        _flags_section(flag_table),
        _status_section(pipe, units, status),
        _cohort_section(results, outliers, z_threshold, min_cohort),
        _gallery_section(groups, outliers, cmap, pipe),
        _provenance_section(pipe, units, prov),
    ]
    out.write_text(_page(pipe.name, body))
    logger.info("[qc report] %d units, %d flags -> %s", len(units), len(flag_table), out)
    return out


# ---------------------------------------------------------------------------
# Gathering
# ---------------------------------------------------------------------------


def _status_table(pipe: Any, units: list) -> dict[tuple[str, str, str], dict[str, Any]]:
    """(subject, session, step) -> {status, message, seconds}."""
    import pandas as pd

    from mri_suite.pipeline import PROVENANCE_FILE, SUMMARY_FILE

    summary: dict[tuple[str, str, str], dict[str, Any]] = {}
    path = pipe.output / SUMMARY_FILE
    if path.is_file():
        table = pd.read_csv(path, sep="\t", dtype={"session": str}, keep_default_na=False)
        for row in table.to_dict("records"):
            summary[(row["subject"], row["session"], row["step"])] = row
    status = {}
    for unit in units:
        for step in pipe.steps:
            key = (unit.subject, unit.session, step.name)
            row = summary.get(key, {})
            prov_path = pipe.step_dir(unit, step) / PROVENANCE_FILE
            if row.get("status") in ("failed", "missing"):
                entry = {"status": row["status"], "message": str(row.get("message", ""))}
            elif prov_path.is_file():
                seconds = _read_json(prov_path).get("Pipeline", {}).get("Seconds")
                entry = {"status": "done", "message": "", "seconds": seconds}
            elif row:
                entry = {"status": row["status"], "message": str(row.get("message", ""))}
            else:
                entry = {"status": "not run", "message": "no output for this step"}
            status[key] = entry
    return status


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _provenance(pipe: Any, units: list) -> dict[tuple[str, str, str], dict[str, Any]]:
    from mri_suite.pipeline import PROVENANCE_FILE

    found = {}
    for unit in units:
        for step in pipe.steps:
            record = _read_json(pipe.step_dir(unit, step) / PROVENANCE_FILE)
            if record:
                found[(unit.subject, unit.session, step.name)] = record
    return found


def _results_table(pipe: Any, units: list):
    """The cohort results for these units (rebuilt if the file is missing), or None."""
    import pandas as pd

    if not pipe.results:
        return None
    path = pipe.results_path()
    if path.is_file():
        table = pd.read_csv(path, dtype={"session": str, "note": str})
        table[["session", "note"]] = table[["session", "note"]].fillna("")
    else:
        table = pipe.collect_results([u.subject for u in units])
    wanted = {(u.subject, u.session) for u in units}
    keep = [(s, ses) in wanted for s, ses in zip(table["subject"], table["session"])]
    return table[keep].reset_index(drop=True)


def _load(path: Path) -> np.ndarray:
    from typing import cast

    import nibabel as nib

    data = np.asanyarray(cast(nib.Nifti1Image, nib.load(str(path))).dataobj).astype(float)
    while data.ndim > 3 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim == 2:
        data = data[..., None]
    return data


def _outline(mask: np.ndarray) -> np.ndarray:
    """Boundary voxels of a 2-D mask (inside voxels with an outside 4-neighbour)."""
    m = np.pad(mask, 1)
    inner = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    return mask & ~inner


def _gallery(pipe: Any, units: list, n_slices: int) -> list[_Group]:
    import os

    from mri_suite.pipeline import _fill, _find_file, _map_name, _unit_maps

    groups: dict[tuple[str, str], _Group] = {}
    for unit in units:
        roi_mask = None
        roi_paths: set[Path] = set()
        if pipe.results:
            ctx = pipe.context(unit)
            for i, roi in enumerate(pipe.results.rois):
                found = _find_file(_fill(roi.path, ctx))
                if found:
                    roi_paths.add(Path(found).resolve())
                    if i == 0:
                        roi_mask = _load(Path(found)) != 0
        maps = _unit_maps(pipe, unit, roi_paths) if pipe.results else _all_maps(pipe, unit)
        for step_name, map_path in maps:
            data = _load(map_path)
            note = ""
            if data.ndim == 4:
                note = f"4-D map: volume 1 of {data.shape[-1]} shown"
                data = data[..., 0]
            nz = data.shape[2]
            idx = sorted({int(round(z)) for z in np.linspace(0, nz - 1, n_slices + 2)[1:-1]})
            idx = idx or [nz // 2]
            outline = None
            if roi_mask is not None and roi_mask.shape[:3] == data.shape:
                outline = [_outline(roi_mask[:, :, z]) for z in idx]
            finite = data[np.isfinite(data) & (data != 0)]
            p2, p50, p98 = np.percentile(finite, [2, 50, 98]) if finite.size else (0, 0, 0)
            sidecar = _read_json(_sidecar(map_path))
            view = _MapView(
                unit=unit,
                step=step_name,
                name=_map_name(map_path, unit),
                file=os.path.relpath(map_path, pipe.output),
                slices=[data[:, :, z] for z in idx],
                outlines=outline,
                p2=float(p2),
                p98=float(p98),
                median=float(p50),
                units=str(sidecar.get("Units", "")),
                note=note,
            )
            group = groups.setdefault((step_name, view.name), _Group(step_name, view.name))
            group.views.append(view)
    order = {s.name: i for i, s in enumerate(pipe.steps)}
    result = sorted(groups.values(), key=lambda g: (order.get(g.step, 0), g.name))
    for g in result:
        # one colour scale per map: the cohort's typical 2nd-98th percentile,
        # so a subject with unusual values stands out instead of rescaling everyone
        g.vmin = float(np.median([v.p2 for v in g.views]))
        g.vmax = float(np.median([v.p98 for v in g.views]))
        if g.vmax <= g.vmin:
            g.vmax = g.vmin + (abs(g.vmin) or 1.0)
        g.units = next((v.units for v in g.views if v.units), "")
    return result


def _all_maps(pipe: Any, unit: Any) -> list[tuple[str, Path]]:
    found = []
    for step in pipe.steps:
        d = pipe.step_dir(unit, step)
        if d.is_dir():
            paths = sorted({*d.glob("*.nii.gz"), *d.glob("*.nii")})
            found += [(step.name, p.resolve()) for p in paths]
    return found


def _sidecar(path: Path) -> Path:
    from mri_suite.core.io import sidecar_path

    return sidecar_path(path)


# ---------------------------------------------------------------------------
# Flags
# ---------------------------------------------------------------------------


def _flag(severity, kind, message, subject="", session="", step="", map="", roi="", value=None):
    return {
        "severity": severity,
        "kind": kind,
        "subject": subject,
        "session": session,
        "step": step,
        "map": map,
        "roi": roi,
        "value": value,
        "message": message,
    }


def _status_flags(status: Mapping) -> list[dict]:
    flags = []
    for (sub, ses, step), entry in status.items():
        if entry["status"] == "failed":
            flags.append(_flag("error", "failed", entry["message"], sub, ses, step))
        elif entry["status"] == "missing":
            flags.append(
                _flag("warning", "missing", _missing_text(entry["message"]), sub, ses, step)
            )
    return flags


def _missing_text(message: str) -> str:
    """``pipeline_summary.tsv`` lists missing inputs as paths; say what they are."""
    parts = [m.strip() for m in str(message).split("; ") if m.strip()]
    return "; ".join(p if ": " in p else f"no file matches {p}" for p in parts)


def _version_flags(prov: Mapping) -> list[dict]:
    flags = []
    versions = {(r.get("Version"), r.get("GitCommit")) for r in prov.values()}
    if len(versions) > 1:
        shown = ", ".join(sorted(_version_label(v, c) for v, c in versions))
        flags.append(
            _flag("info", "versions", f"outputs were made by {len(versions)} versions: {shown}")
        )
    dirty = sorted({(k[0], k[1], k[2]) for k, r in prov.items() if r.get("GitDirty")})
    if dirty:
        flags.append(
            _flag(
                "info",
                "modified-code",
                f"{len(dirty)} step run(s) came from a working copy with uncommitted changes",
            )
        )
    return flags


def _version_label(version: Any, commit: Any) -> str:
    return f"{version}" + (f" ({str(commit)[:7]})" if commit else "")


def _robust_z(values: np.ndarray) -> np.ndarray:
    med = np.median(values)
    mad = 1.4826 * np.median(np.abs(values - med))
    if mad == 0:
        # half or more of the cohort is identical; scale by the mean deviation instead
        mad = 1.2533 * np.mean(np.abs(values - med))
    if mad == 0:
        return np.zeros_like(values)
    return (values - med) / mad


def _outliers(results, z_threshold: float, min_cohort: int):
    """Outlier flags per (step, map, roi) from the subjects' ROI medians."""
    flagged: set[tuple] = set()
    flags = []
    table = results[results["n"] > 0]
    for (step, name, roi), grp in table.groupby(["step", "map", "roi"], sort=False):
        grp = grp[np.isfinite(grp["median"].astype(float))]
        if len(grp) < min_cohort:
            continue
        z = _robust_z(grp["median"].to_numpy(float))
        for row, zi in zip(grp.itertuples(), z):
            if abs(zi) > z_threshold:
                flagged.add((row.subject, row.session, step, name, roi))
                flags.append(
                    _flag(
                        "warning",
                        "outlier",
                        f"median {row.median:.4g} is {zi:+.1f} robust SD from the cohort "
                        f"median {np.median(grp['median']):.4g}",
                        row.subject,
                        row.session,
                        step,
                        name,
                        roi,
                        round(float(zi), 2),
                    )
                )
    return flagged, flags


def _roi_flags(results, nonfinite_threshold: float) -> list[dict]:
    flags = []
    for row in results.itertuples():
        if row.note:
            flags.append(
                _flag(
                    "warning", "roi", row.note, row.subject, row.session, row.step, row.map, row.roi
                )
            )
            continue
        total = row.n + row.n_nonfinite
        if total and row.n_nonfinite / total > nonfinite_threshold:
            frac = row.n_nonfinite / total
            flags.append(
                _flag(
                    "warning",
                    "nonfinite",
                    f"{frac:.0%} of the ROI's {total} voxels are NaN/inf (failed fits?)",
                    row.subject,
                    row.session,
                    row.step,
                    row.map,
                    row.roi,
                    round(frac, 3),
                )
            )
    return flags


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

_CSS = """
body{font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;margin:0;color:#1d2433;background:#f6f7f9}
header{background:#1d2433;color:#fff;padding:18px 28px}header h1{margin:0 0 4px;font-size:22px}
header .meta{opacity:.8;font-size:13px}nav{padding:8px 28px;background:#e8ebf0;position:sticky;top:0;z-index:2}
nav a{margin-right:16px;color:#1d2433;text-decoration:none;font-weight:600}
main{padding:8px 28px 40px}section{background:#fff;border-radius:8px;padding:14px 18px;margin:16px 0;
box-shadow:0 1px 2px rgba(0,0,0,.06);overflow-x:auto}h2{font-size:18px;margin:4px 0 12px}h3{font-size:15px;margin:18px 0 8px}
table{border-collapse:collapse;font-size:13px}th,td{border:1px solid #dde1e7;padding:3px 8px;text-align:left;vertical-align:top}
th{background:#f0f2f5}td.num{text-align:right;font-variant-numeric:tabular-nums}
.s-done,.s-skipped{background:#e3f4e8}.s-missing{background:#fff4d6}.s-failed{background:#fde2e1}.s-not-run{background:#eef0f3;color:#777}
.sev-error{color:#b42318;font-weight:700}.sev-warning{color:#9a6700;font-weight:600}.sev-info{color:#475467}
.pill{display:inline-block;border-radius:10px;padding:1px 9px;margin-right:6px;font-size:12px;font-weight:600}
.ok{color:#067647}.cards{display:flex;flex-wrap:wrap;gap:10px}.card{border:2px solid #dde1e7;border-radius:6px;padding:4px 6px;background:#fff}
.card.outlier{border-color:#d92d20}.card .lbl{font-size:12px;font-weight:600}.card .sub{font-size:11px;color:#667085}
.card img{height:110px;image-rendering:pixelated;display:block;margin:3px 0}.cbar{height:12px;width:180px;image-rendering:auto;vertical-align:middle}
.scale{font-size:12px;color:#475467;margin-bottom:6px}.plots{display:flex;flex-wrap:wrap;gap:12px}.plots img{height:190px}
details{margin:6px 0}summary{cursor:pointer;font-weight:600}code{font-size:12px;background:#f0f2f5;padding:0 3px;border-radius:3px}
.muted{color:#667085}
"""


def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.4g}"
    return _e(value)


def _png(rgb: np.ndarray) -> str:
    import matplotlib.image

    buf = io.BytesIO()
    matplotlib.image.imsave(buf, np.clip(rgb, 0, 1), format="png")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _fig_png(fig) -> str:
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    FigureCanvasAgg(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _thumbnail(view: _MapView, vmin: float, vmax: float, cmap: str) -> str:
    import matplotlib

    colormap = matplotlib.colormaps[cmap]
    panels = []
    for i, sl in enumerate(view.slices):
        norm = (sl - vmin) / (vmax - vmin)
        rgb = colormap(np.nan_to_num(norm, nan=0.0))[..., :3]
        rgb[~np.isfinite(sl)] = (0.25, 0.25, 0.25)
        if view.outlines is not None:
            rgb[view.outlines[i]] = (1.0, 0.15, 0.15)
        panels.append(np.rot90(rgb))  # x left-right, y up
        panels.append(np.ones((panels[-1].shape[0], 1, 3)))  # white gap
    return _png(np.concatenate(panels[:-1], axis=1))


def _colorbar(cmap: str) -> str:
    import matplotlib

    ramp = matplotlib.colormaps[cmap](np.linspace(0, 1, 256))[None, :, :3]
    return _png(np.repeat(ramp, 8, axis=0))


def _header(pipe: Any, units: list, prov: Mapping) -> str:
    from mri_suite import __version__

    made = sorted({_version_label(r.get("Version"), r.get("GitCommit")) for r in prov.values()})
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    return (
        f"<header><h1>QC report: {_e(pipe.name)}</h1><div class='meta'>"
        f"{len(units)} subject/session(s) &middot; {len(pipe.steps)} step(s) &middot; "
        f"dataset {_e(pipe.root or '-')} &middot; outputs {_e(pipe.output)}<br>"
        f"outputs made by mri-suite {_e(', '.join(made) or '-')} &middot; "
        f"report by mri-suite {_e(__version__)} on {now}</div></header>"
        "<nav><a href='#flags'>Flags</a><a href='#status'>Run status</a>"
        "<a href='#cohort'>Cohort</a><a href='#maps'>Maps</a><a href='#provenance'>Provenance</a></nav>"
    )


def _flags_section(flags) -> str:
    if flags.empty:
        return "<section id='flags'><h2>Flags</h2><p class='ok'>&#10003; Nothing flagged.</p></section>"
    counts = flags["severity"].value_counts()
    pills = "".join(
        f"<span class='pill sev-{s}'>{counts[s]} {s}{'s' if counts[s] > 1 else ''}</span>"
        for s in ("error", "warning", "info")
        if s in counts
    )
    rows = "".join(
        f"<tr><td class='sev-{_e(f.severity)}'>{_e(f.severity)}</td><td>{_e(f.kind)}</td>"
        f"<td>{_e(_label(f.subject, f.session))}</td><td>{_e(f.step)}</td><td>{_e(f.map)}</td>"
        f"<td>{_e(f.roi)}</td><td>{_e(f.message)}</td></tr>"
        for f in flags.itertuples()
    )
    return (
        f"<section id='flags'><h2>Flags</h2><p>{pills}<span class='muted'>also in "
        f"<code>{FLAGS_FILE}</code></span></p><table><tr><th>severity</th><th>kind</th>"
        f"<th>subject</th><th>step</th><th>map</th><th>ROI</th><th>message</th></tr>{rows}"
        "</table></section>"
    )


def _label(subject: str, session: str) -> str:
    return f"{subject}/{session}" if session else subject


def _status_section(pipe: Any, units: list, status: Mapping) -> str:
    counts: dict[str, int] = {}
    for entry in status.values():
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    pills = "".join(
        f"<span class='pill s-{s.replace(' ', '-')}'>{counts[s]} {s}</span>"
        for s in _STATUS_ORDER
        if s in counts
    )
    head = "".join(f"<th>{_e(s.name)}</th>" for s in pipe.steps)
    rows = []
    for unit in units:
        cells = []
        for step in pipe.steps:
            entry = status[(unit.subject, unit.session, step.name)]
            text = entry["status"]
            if entry.get("seconds") is not None:
                text += f" <span class='muted'>{entry['seconds']:.1f}s</span>"
            cls = "s-" + entry["status"].replace(" ", "-")
            cells.append(f"<td class='{cls}' title='{_e(entry['message'])}'>{text}</td>")
        rows.append(f"<tr><th>{_e(unit.label)}</th>{''.join(cells)}</tr>")
    return (
        f"<section id='status'><h2>Run status</h2><p>{pills}</p>"
        f"<table><tr><th>subject</th>{head}</tr>{''.join(rows)}</table>"
        "<p class='muted'>Hover a cell for its message.</p></section>"
    )


def _strip_plot(grp, outliers: set, title: str) -> str:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(3.2, 2.6))
    ax = fig.add_subplot()
    rng = np.random.default_rng(0)
    y = grp["median"].to_numpy(float)
    x = rng.uniform(-0.18, 0.18, y.size)
    bad = np.array(
        [(r.subject, r.session, r.step, r.map, r.roi) in outliers for r in grp.itertuples()], bool
    )
    ax.scatter(x[~bad], y[~bad], s=18, color="#2e6fdf", alpha=0.8)
    ax.scatter(x[bad], y[bad], s=30, color="#d92d20")
    for xi, yi, r in zip(x[bad], y[bad], grp[bad].itertuples()):
        ax.annotate(
            _label(r.subject, r.session),
            (xi, yi),
            fontsize=7,
            xytext=(4, 2),
            textcoords="offset points",
        )
    if y.size:
        ax.axhline(np.median(y), color="#667085", lw=0.8, ls="--")
    ax.set_xlim(-0.6, 0.6)
    ax.set_xticks([])
    ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_ylabel("ROI median", fontsize=8)
    return _fig_png(fig)


def _cohort_section(results, outliers: set, z_threshold: float, min_cohort: int) -> str:
    if results is None:
        return (
            "<section id='cohort'><h2>Cohort</h2><p class='muted'>Add a <code>results</code> "
            "section (ROIs) to the pipeline for cohort statistics and outlier checks.</p></section>"
        )
    table = results[results["n"] > 0]
    if table.empty:
        return "<section id='cohort'><h2>Cohort</h2><p class='muted'>No ROI values.</p></section>"
    plots = []
    for (step, name, roi), grp in table.groupby(["step", "map", "roi"], sort=False):
        plots.append(
            f"<img src='{_strip_plot(grp, outliers, f'{step} / {name} / {roi}')}' "
            f"alt='{_e(step)} {_e(name)} {_e(roi)}'>"
        )
    summary = (
        table.groupby(["step", "map", "roi"], sort=False)["median"]
        .agg(["count", "median", "min", "max"])
        .reset_index()
    )
    rows = "".join(
        f"<tr><td>{_e(r.step)}</td><td>{_e(r.map)}</td><td>{_e(r.roi)}</td>"
        f"<td class='num'>{r.count}</td><td class='num'>{_fmt(r.median)}</td>"
        f"<td class='num'>{_fmt(r.min)}</td><td class='num'>{_fmt(r.max)}</td></tr>"
        for r in summary.itertuples()
    )
    return (
        "<section id='cohort'><h2>Cohort</h2>"
        f"<p class='muted'>Each point is one subject's ROI median; red: robust z-score beyond "
        f"&plusmn;{z_threshold:g} (checked when at least {min_cohort} subjects have a value).</p>"
        f"<div class='plots'>{''.join(plots)}</div><h3>Subject medians</h3>"
        "<table><tr><th>step</th><th>map</th><th>ROI</th><th>subjects</th><th>median</th>"
        f"<th>min</th><th>max</th></tr>{rows}</table></section>"
    )


def _gallery_section(groups: list[_Group], outliers: set, cmap: str, pipe: Any) -> str:
    if not groups:
        return (
            "<section id='maps'><h2>Maps</h2><p class='muted'>No output maps found.</p></section>"
        )
    flagged = {(s, ses, step, name) for s, ses, step, name, _ in outliers}
    cbar = _colorbar(cmap)
    roi_note = (
        f" Red outline: ROI <code>{_e(pipe.results.rois[0].name)}</code>." if pipe.results else ""
    )
    parts = [
        "<section id='maps'><h2>Maps</h2><p class='muted'>Evenly spaced axial slices; one "
        "colour scale per map for the whole cohort (median of the subjects' 2nd&ndash;98th "
        f"percentiles); grey: NaN/inf.{roi_note}</p>"
    ]
    for g in groups:
        units = f" {_e(g.units)}" if g.units else ""
        parts.append(
            f"<details open><summary>{_e(g.step)} / {_e(g.name)} "
            f"<span class='muted'>({len(g.views)} subject(s))</span></summary>"
            f"<div class='scale'>{_fmt(g.vmin)} <img class='cbar' src='{cbar}' alt=''> "
            f"{_fmt(g.vmax)}{units}</div><div class='cards'>"
        )
        for v in g.views:
            cls = (
                "card outlier"
                if (v.unit.subject, v.unit.session, g.step, g.name) in flagged
                else "card"
            )
            note = f"<div class='sub'>{_e(v.note)}</div>" if v.note else ""
            parts.append(
                f"<div class='{cls}' title='{_e(v.file)}'><div class='lbl'>{_e(v.unit.label)}</div>"
                f"<img src='{_thumbnail(v, g.vmin, g.vmax, cmap)}' alt='{_e(v.file)}'>"
                f"<div class='sub'>median {_fmt(v.median)}{units}</div>{note}</div>"
            )
        parts.append("</div></details>")
    parts.append("</section>")
    return "".join(parts)


def _provenance_section(pipe: Any, units: list, prov: Mapping) -> str:
    parts = ["<section id='provenance'><h2>Provenance</h2>"]
    for step in pipe.steps:
        records = [
            (u, prov[(u.subject, u.session, step.name)])
            for u in units
            if (u.subject, u.session, step.name) in prov
        ]
        parts.append(f"<h3>{_e(step.name)} <code>{_e(step.function)}</code></h3>")
        if not records:
            parts.append("<p class='muted'>No finished runs.</p>")
            continue
        params = {
            k: v for k, v in records[0][1].get("Parameters", {}).items() if k not in step.inputs
        }
        meta_paths = sorted(
            {p for _, r in records for p in (r.get("Pipeline", {}).get("FromMetadata") or {})}
        )
        shown = {
            k: (
                "(per subject, below)"
                if any(m.split(".")[0].split("[")[0] == k for m in meta_paths)
                else v
            )
            for k, v in params.items()
        }
        parts.append(
            "<table><tr><th>parameter</th><th>value</th></tr>"
            + "".join(
                f"<tr><td>{_e(k)}</td><td><code>{_e(json.dumps(v, default=str))}</code></td></tr>"
                for k, v in shown.items()
            )
            + "</table>"
        )
        if meta_paths:
            head = "".join(f"<th>{_e(p)}</th>" for p in meta_paths)
            rows = "".join(
                f"<tr><td>{_e(u.label)}</td>"
                + "".join(
                    f"<td><code>{_e(json.dumps((r.get('Pipeline', {}).get('FromMetadata') or {}).get(p)))}"
                    "</code></td>"
                    for p in meta_paths
                )
                + "</tr>"
                for u, r in records
            )
            parts.append(
                "<p class='muted'>Read from each subject's sidecar / .bval files:</p>"
                f"<table><tr><th>subject</th>{head}</tr>{rows}</table>"
            )
    versions: dict[str, int] = {}
    for r in prov.values():
        key = _version_label(r.get("Version"), r.get("GitCommit"))
        key += " (modified)" if r.get("GitDirty") else ""
        versions[key] = versions.get(key, 0) + 1
    parts.append(
        "<h3>Software</h3><table><tr><th>mri-suite</th><th>step runs</th></tr>"
        + "".join(
            f"<tr><td>{_e(k)}</td><td class='num'>{n}</td></tr>"
            for k, n in sorted(versions.items())
        )
        + "</table></section>"
    )
    return "".join(parts)


def _page(title: str, body: list[str]) -> str:
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>QC report: {_e(title)}</title><style>{_CSS}</style></head><body>"
        + body[0]
        + "<main>"
        + "".join(body[1:])
        + "</main></body></html>"
    )
