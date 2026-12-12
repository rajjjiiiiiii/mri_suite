"""Helpers that turn arrays and result mappings into per-ROI and scalar statistics."""

from __future__ import annotations

import dataclasses
import numbers
import warnings
from collections.abc import Mapping
from datetime import datetime
from typing import Any

import numpy as np

from .tables import _STATS, _AliasTable

# ── Internal helpers ─────────────────────────────────────────────────────────

def _roi_stats(arr: np.ndarray) -> dict[str, float]:
    """
    Compute robust summary statistics over finite, non-zero voxels.

    Returns mean, median, std, 5th percentile, 95th percentile, and n_voxels.
    All values are NaN when the masked array is empty.
    """
    vals = arr[np.isfinite(arr) & (arr != 0)]
    if vals.size == 0:
        return {s: np.nan for s in _STATS}
    return {
        "mean":     float(np.mean(vals)),
        "median":   float(np.median(vals)),
        "std":      float(np.std(vals)),
        "p05":      float(np.percentile(vals, 5)),
        "p95":      float(np.percentile(vals, 95)),
        "n_voxels": float(vals.size),
    }

def _scalar_stats(value: float) -> dict[str, float]:
    """Format a scalar measurement as a summary stats row (n_voxels=1)."""
    v = float(value)
    return {
        "mean":     v,
        "median":   v,
        "std":      np.nan,
        "p05":      np.nan,
        "p95":      np.nan,
        "n_voxels": 1.0,
    }

def _meta_row(subject_id: str, session_id: str, roi_label: str,
               extra_cols: dict | None) -> dict:
    """Build the metadata columns that begin every row."""
    row: dict[str, Any] = {
        "subject_id":    subject_id,
        "session_id":    session_id,
        "roi":           roi_label,
        "analysis_date": datetime.now().strftime("%Y-%m-%d"),
    }
    if extra_cols:
        row.update(extra_cols)
    return row

def _as_mapping(result: Any, method: str) -> dict[str, Any]:
    """Return a plain ``{name: value}`` view of a result dict or dataclass."""
    if isinstance(result, Mapping):
        return dict(result)
    if dataclasses.is_dataclass(result) and not isinstance(result, type):
        return {f.name: getattr(result, f.name)
                for f in dataclasses.fields(result)}
    raise TypeError(
        f"QuantSummary.{method}(): expected a dict or a result dataclass, "
        f"got {type(result).__name__}."
    )

def _merge_nested(source: dict[str, Any], *nested_keys: str) -> dict[str, Any]:
    """Lift the entries of nested result dicts (e.g. ``lorentzian_fits``)
    to the top level.  Top-level keys win on collision."""
    out = dict(source)
    for nk in nested_keys:
        sub = source.get(nk)
        if isinstance(sub, Mapping):
            for k, v in sub.items():
                out.setdefault(k, v)
    return out

def _is_real_scalar(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, numbers.Real):
        return True
    return (isinstance(value, np.ndarray) and value.ndim == 0
            and np.issubdtype(value.dtype, np.number)
            and not np.issubdtype(value.dtype, np.bool_))

def _describe(value: Any) -> str:
    if isinstance(value, np.ndarray):
        return f"ndarray shape={value.shape} dtype={value.dtype}"
    return type(value).__name__

def _resolve(
    source:  Mapping[str, Any],
    table:   _AliasTable,
    method:  str,
    *,
    maps:    bool = True,
    scalars: bool = False,
) -> tuple[dict[str, Any], dict[str, str]]:
    """
    Pick one value per column from *source* using an alias table.

    Returns ``(values, used)`` where ``values`` maps column name to a
    (scaled) ndarray or float and ``used`` maps column name to the input key
    it came from.  ``None`` values are skipped quietly (optional dataclass
    fields); values of an unsupported type are skipped with a warning.
    """
    values: dict[str, Any] = {}
    used: dict[str, str] = {}
    for column, aliases in table.items():
        for key, scale in aliases:
            if key not in source or source[key] is None:
                continue
            v = source[key]
            if maps and isinstance(v, np.ndarray) and v.ndim >= 1:
                values[column] = v * scale if scale != 1.0 else v
            elif scalars and _is_real_scalar(v):
                values[column] = float(v) * scale
            else:
                want = " or ".join(
                    w for w, ok in (("an array", maps), ("a real number", scalars))
                    if ok
                )
                warnings.warn(
                    f"QuantSummary.{method}(): ignoring {key!r} "
                    f"({_describe(v)}); expected {want}.",
                    UserWarning, stacklevel=3,
                )
                continue
            used[column] = key
            break
    return values, used

def _raise_nothing_found(source: Mapping[str, Any], table: _AliasTable,
                         method: str, hint: str = "") -> None:
    present = sorted(str(k) for k in source)
    accepted = "; ".join(
        f"{col} <- {' | '.join(k for k, _ in aliases)}"
        for col, aliases in table.items()
    )
    raise ValueError(
        f"QuantSummary.{method}(): none of the recognised parameters were "
        f"found, so nothing was recorded.\n"
        f"  keys present: {present}\n"
        f"  accepted (column <- input keys): {accepted}"
        + (f"\n  {hint}" if hint else "")
    )

def _masked_values(arr: Any, roi_mask: np.ndarray | None, param: str,
                   method: str) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    if roi_mask is None:
        return arr.ravel()
    mask = np.asarray(roi_mask, dtype=bool)
    if mask.shape != arr.shape:
        raise ValueError(
            f"QuantSummary.{method}(): map {param!r} has shape {arr.shape} "
            f"but roi_mask has shape {mask.shape}."
        )
    return arr[mask]

def _with_auto_extra(extra_cols: dict | None, auto: dict[str, Any]) -> dict | None:
    """Add metadata taken from the result; caller-supplied keys win."""
    auto = {k: v for k, v in auto.items()
            if v is not None and k not in (extra_cols or {})}
    if not auto:
        return extra_cols
    return {**(extra_cols or {}), **auto}

def _quality_roi(source: Mapping[str, Any], flag_keys: tuple[str, ...],
                 roi_mask: np.ndarray | None) -> np.ndarray | None:
    """
    Combine ``roi_mask`` with a module's fit-quality mask.

    The mapping modules return ``{param}msk`` / ``*_msk`` arrays that flag
    **failed or implausible** voxels with 1 (e.g. ``t1msk = (t1 == 0) |
    (t1 == t1_max) | ~isfinite(t1std)``).  Those voxels are excluded; the
    first flag key present is used.
    """
    good = None
    for key in flag_keys:
        flags = source.get(key)
        if flags is not None:
            good = ~(np.asarray(flags) != 0)
            break
    if roi_mask is not None:
        roi = np.asarray(roi_mask, dtype=bool)
        return roi if good is None else (good & roi)
    return good
