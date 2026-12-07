"""Temporal, date-range, realization/ensemble, spatial, and extra dimension resolution."""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import xarray as xr

_TIME_CANDIDATES = (
    "valid_time",
    "time",
    "t",
    "lead_time",
    "step",
    "forecast_period",
    "init_time",
    "forecast_reference_time",
)

_REALIZATION_CANDIDATES = (
    "realization",
    "realisation",
    "ensemble_member",
    "member",
    "number",
    "ens",
)

_Y_CANDIDATES = ("latitude", "lat", "y", "rlat", "grid_latitude", "projection_y_coordinate")
_X_CANDIDATES = ("longitude", "lon", "x", "rlon", "grid_longitude", "projection_x_coordinate")

_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DURATION_RE = re.compile(
    r"^[+-]?\s*\d+(?:\.\d+)?\s*(?:ns|us|ms|s|sec|m|min|h|hr|hrs|hour|hours|d|day|days|w|wk|weeks?)\s*$",
    re.IGNORECASE,
)

ReduceOp = Literal["mean", "std", "min", "max", "median"]
PlotMode = Literal["ensemble_grid", "multi_param"]


class CoordinateResolutionError(ValueError):
    """Raised when temporal, ensemble, spatial, or extra dimensions cannot be resolved."""


@dataclass(frozen=True)
class SelectionSpec:
    """User-specified dimension slicing, date-range, realization, and spatial bounds."""

    time_dim: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    step: int = 1
    max_frames: int | None = None
    realization_dim: str | None = None
    realization: str | int | None = None
    realizations: list[str | int] | None = None
    max_realizations: int | None = None
    reduce: ReduceOp | None = None
    sel: dict[str, Any] | None = None
    isel: dict[str, int] | None = None
    bbox: tuple[float, float, float, float] | None = None


def parse_sel_items(items: list[str] | None) -> dict[str, Any]:
    """Parse CLI key=value pairs into typed selector values."""
    parsed: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise CoordinateResolutionError(
                f"Invalid --sel expression '{item}'. Expected format: dim=value"
            )
        key, raw_val = item.split("=", 1)
        key = key.strip()
        raw_val = raw_val.strip()
        parsed[key] = _coerce_scalar(raw_val)
    return parsed


def parse_isel_items(items: list[str] | None) -> dict[str, int]:
    """Parse CLI key=index pairs into integer positional selectors."""
    parsed: dict[str, int] = {}
    for item in items or []:
        if "=" not in item:
            raise CoordinateResolutionError(
                f"Invalid --isel expression '{item}'. Expected format: dim=index"
            )
        key, raw_idx = item.split("=", 1)
        try:
            parsed[key.strip()] = int(raw_idx.strip())
        except ValueError as exc:
            raise CoordinateResolutionError(f"Invalid integer index in --isel '{item}'.") from exc
    return parsed


def _coerce_scalar(raw: str) -> Any:
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _apply_initial_selectors(
    ds: xr.Dataset,
    sel: dict[str, Any] | None,
    isel: dict[str, int] | None,
) -> xr.Dataset:
    out = ds
    if isel:
        valid_isel = {k: v for k, v in isel.items() if k in out.dims}
        missing = sorted(set(isel) - set(valid_isel))
        if missing:
            raise CoordinateResolutionError(
                f"--isel dimension(s) {missing} not found in dataset dims {list(out.dims)}."
            )
        for dim, idx in valid_isel.items():
            size = out.sizes[dim]
            if not -size <= idx < size:
                raise CoordinateResolutionError(
                    f"--isel {dim}={idx} is out of range: '{dim}' has size {size} "
                    f"(valid indices {-size}..{size - 1})."
                )
        out = out.isel(valid_isel)
    if sel:
        valid_sel = {k: v for k, v in sel.items() if k in out.dims or k in out.coords}
        missing = sorted(set(sel) - set(valid_sel))
        if missing:
            raise CoordinateResolutionError(
                f"--sel dimension(s) {missing} not found in dataset coords/dims {list(out.dims)}."
            )
        try:
            out = out.sel(valid_sel)
        except Exception as exc:
            raise CoordinateResolutionError(f"Failed applying --sel {valid_sel}: {exc}") from exc
    return out


def detect_time_dims(ds: xr.Dataset) -> list[str]:
    """Return candidate temporal dimensions ordered by meteorological priority."""
    candidates: list[str] = []
    for name in _TIME_CANDIDATES:
        if name in ds.dims and name not in candidates:
            candidates.append(name)
    for dim in ds.dims:
        dim_str = str(dim)
        if dim_str in candidates:
            continue
        if dim_str in ds.coords:
            coord = ds.coords[dim_str]
            if (
                np.issubdtype(coord.dtype, np.datetime64)
                or np.issubdtype(coord.dtype, np.timedelta64)
                or str(coord.attrs.get("axis", "")).upper() == "T"
                or str(coord.attrs.get("standard_name", "")) == "time"
            ):
                candidates.append(dim_str)
    return candidates


def resolve_time_dim(
    ds: xr.Dataset,
    arrays: list[xr.DataArray],
    explicit_time_dim: str | None,
) -> str:
    """Resolve and validate the temporal dimension shared across selected arrays."""
    if explicit_time_dim:
        missing = [a.name for a in arrays if explicit_time_dim not in a.dims]
        if missing:
            raise CoordinateResolutionError(
                f"Specified temporal dimension '{explicit_time_dim}' is missing from "
                f"variable(s) {missing}."
            )
        return explicit_time_dim

    common_dims = [d for d in detect_time_dims(ds) if all(d in a.dims for a in arrays)]
    if len(common_dims) == 1:
        return common_dims[0]
    if len(common_dims) > 1:
        raise CoordinateResolutionError(
            f"Multiple temporal dimensions found: {common_dims}. "
            "Specify which one to animate with -t / --time-dim."
        )
    raise CoordinateResolutionError(
        f"Could not auto-detect a temporal dimension across {[a.name for a in arrays]}. "
        f"Dataset dims: {dict(ds.sizes)}. Specify -t / --time-dim."
    )


def detect_realization_dim(ds: xr.Dataset, arrays: list[xr.DataArray]) -> str | None:
    """Detect an ensemble/realization dimension common to selected arrays if present."""
    for name in _REALIZATION_CANDIDATES:
        if all(name in a.dims for a in arrays):
            return name
    for dim in ds.dims:
        dim_str = str(dim)
        if not all(dim_str in a.dims for a in arrays):
            continue
        if dim_str in ds.coords:
            std_name = str(ds.coords[dim_str].attrs.get("standard_name", "")).lower()
            if std_name == "realization":
                return dim_str
    return None


_TIMEDELTA_UNITS = {
    "d": "D",
    "day": "D",
    "days": "D",
    "h": "h",
    "hr": "h",
    "hrs": "h",
    "hour": "h",
    "hours": "h",
    "min": "min",
    "minute": "min",
    "minutes": "min",
    "s": "s",
    "sec": "s",
    "second": "s",
    "seconds": "s",
}


def _as_timedelta_coord(coord: xr.DataArray) -> xr.DataArray | None:
    """Return a numeric lead-time coordinate (e.g. int hours) as timedelta64, else None.

    Recent xarray versions leave `forecast_period` stored as integers with `units: hours`
    undecoded, so it would otherwise be treated as a plain number.
    """
    if np.issubdtype(coord.dtype, np.timedelta64):
        return coord
    if not np.issubdtype(coord.dtype, np.number):
        return None
    unit = _TIMEDELTA_UNITS.get(str(coord.attrs.get("units", "")).strip().lower())
    if unit is None:
        return None
    return coord.copy(data=pd.to_timedelta(np.asarray(coord.values), unit=unit).values)


def _resolve_valid_time_coord(ds: xr.Dataset, time_dim: str) -> xr.DataArray | None:
    if "valid_time" in ds.coords and ds.coords["valid_time"].dims == (time_dim,):
        return ds.coords["valid_time"]
    if time_dim not in ds.coords:
        return None
    lead_coord = _as_timedelta_coord(ds.coords[time_dim])
    if lead_coord is None:
        return None
    for init_name in ("init_time", "forecast_reference_time", "time"):
        if init_name in ds.coords and init_name != time_dim:
            init_coord = ds.coords[init_name]
            if init_coord.ndim == 0 or init_coord.size == 1:
                init_val = init_coord.squeeze(drop=True) if init_coord.ndim > 0 else init_coord
                if np.issubdtype(init_val.dtype, np.datetime64):
                    return init_val + lead_coord
    return None


def _to_timestamp(text: str, *, end_of_day: bool = False) -> pd.Timestamp:
    ts = pd.Timestamp(text)
    if end_of_day and _DATE_ONLY_RE.match(text.strip()):
        ts = ts + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def _to_cftime_like(ts: pd.Timestamp, sample_val: Any) -> Any:
    cls = type(sample_val)
    return cls(
        ts.year,
        ts.month,
        ts.day,
        ts.hour,
        ts.minute,
        ts.second,
        ts.microsecond,
    )


def _format_bounds(values: np.ndarray) -> str:
    if len(values) == 0:
        return "<empty>"
    return f"{values[0]} .. {values[-1]}"


def _filter_datetime_values(
    values: np.ndarray,
    start_date: str | None,
    end_date: str | None,
    time_dim: str,
) -> np.ndarray:
    sample = values[0]
    is_cftime = not np.issubdtype(values.dtype, np.datetime64) and hasattr(sample, "year")

    if is_cftime:
        start_bound = _to_cftime_like(_to_timestamp(start_date), sample) if start_date else None
        end_bound = (
            _to_cftime_like(_to_timestamp(end_date, end_of_day=True), sample) if end_date else None
        )
        mask = np.ones(len(values), dtype=bool)
        if start_bound is not None:
            mask &= np.array([v >= start_bound for v in values], dtype=bool)
        if end_bound is not None:
            mask &= np.array([v <= end_bound for v in values], dtype=bool)
        return np.flatnonzero(mask)

    dt_index = pd.to_datetime(values)
    if dt_index.tz is not None:
        dt_index = dt_index.tz_convert("UTC").tz_localize(None)
    mask = np.ones(len(dt_index), dtype=bool)
    if start_date:
        mask &= dt_index >= _to_timestamp(start_date)
    if end_date:
        mask &= dt_index <= _to_timestamp(end_date, end_of_day=True)
    return np.flatnonzero(mask)


def _is_duration_expr(text: str | None) -> bool:
    return bool(text and _DURATION_RE.match(text.strip()))


# Unit spellings accepted by _DURATION_RE that pandas does not understand.
_PANDAS_DURATION_UNITS = {
    "hrs": "h",
    "hr": "h",
    "d": "D",
    "w": "W",
    "wk": "W",
    "wks": "W",
    "week": "W",
    "weeks": "W",
}


def _parse_duration(text: str) -> pd.Timedelta:
    match = re.match(r"^\s*\+?\s*(-?\d+(?:\.\d+)?)\s*([a-zA-Z]+)\s*$", text)
    if match:
        number, unit = match.groups()
        unit = _PANDAS_DURATION_UNITS.get(unit.lower(), unit)
        return pd.Timedelta(float(number), unit=unit)
    return pd.Timedelta(text.strip().lstrip("+"))


def _is_plain_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def filter_time_range(
    ds: xr.Dataset,
    time_dim: str,
    start_date: str | None,
    end_date: str | None,
    step: int = 1,
    max_frames: int | None = None,
) -> np.ndarray:
    """Return integer indices along time_dim matching the requested date/duration range."""
    if step < 1:
        raise CoordinateResolutionError("--step must be >= 1.")
    if max_frames is not None and max_frames < 1:
        raise CoordinateResolutionError("--max-frames must be >= 1.")

    total = ds.sizes[time_dim]
    if total == 0:
        raise CoordinateResolutionError(f"Temporal dimension '{time_dim}' is empty.")

    if start_date is None and end_date is None:
        indices = np.arange(total)
    elif time_dim not in ds.coords:
        raise CoordinateResolutionError(
            f"Temporal dimension '{time_dim}' has no coordinate values for date-range filtering."
        )
    else:
        coord = ds.coords[time_dim]
        values = coord.values
        td_coord = _as_timedelta_coord(coord)

        bounds = [b for b in (start_date, end_date) if b]
        n_durations = sum(_is_duration_expr(b) for b in bounds)
        if 0 < n_durations < len(bounds):
            raise CoordinateResolutionError(
                f"Date range bounds ({start_date} to {end_date}) mix a duration and a date; "
                "use both durations or both dates."
            )

        if np.issubdtype(coord.dtype, np.number) and all(_is_plain_number(b) for b in bounds):
            # Bare numbers on a numeric axis are read in the axis' own units (e.g. hours).
            mask = np.ones(len(values), dtype=bool)
            if start_date:
                mask &= values >= float(start_date)
            if end_date:
                mask &= values <= float(end_date)
            indices = np.flatnonzero(mask)
        elif td_coord is not None:
            if n_durations:
                td_vals = pd.to_timedelta(td_coord.values)
                mask = np.ones(len(td_vals), dtype=bool)
                if start_date:
                    mask &= td_vals >= _parse_duration(start_date)
                if end_date:
                    mask &= td_vals <= _parse_duration(end_date)
                indices = np.flatnonzero(mask)
            else:
                valid_coord = _resolve_valid_time_coord(ds, time_dim)
                if valid_coord is None:
                    raise CoordinateResolutionError(
                        f"'{time_dim}' is a timedelta axis and no scalar init_time or 1D "
                        "'valid_time' coordinate is available to map ISO dates. "
                        "Use duration bounds (e.g. --start-date 0h --end-date 48h) or "
                        "select an init_time with --sel / --isel."
                    )
                indices = _filter_datetime_values(
                    valid_coord.values, start_date, end_date, time_dim
                )
        elif n_durations:
            raise CoordinateResolutionError(
                f"'{bounds[0]}' is a duration, but '{time_dim}' is a date axis. Use dates, "
                "or animate a lead-time axis (e.g. -t lead_time) to use durations."
            )
        else:
            indices = _filter_datetime_values(values, start_date, end_date, time_dim)

        if len(indices) == 0:
            bounds_src = _resolve_valid_time_coord(ds, time_dim)
            bounds_vals = bounds_src.values if bounds_src is not None else values
            raise CoordinateResolutionError(
                f"No frames matched date range ({start_date or '..'} to {end_date or '..'}) "
                f"along '{time_dim}'. Available bounds: {_format_bounds(bounds_vals)}."
            )

    indices = indices[::step]
    if max_frames is not None:
        indices = indices[:max_frames]
    return indices


def format_time_labels(ds_subset: xr.Dataset, time_dim: str) -> list[str]:
    """Build clean human-readable frame timestamp labels for the selected time slice."""
    n = ds_subset.sizes[time_dim]
    if time_dim not in ds_subset.coords:
        return [f"{time_dim}={i}" for i in range(n)]

    coord = ds_subset.coords[time_dim]
    values = coord.values
    td_coord = _as_timedelta_coord(coord)

    if td_coord is not None:
        valid_coord = _resolve_valid_time_coord(ds_subset, time_dim)
        td_strs = [_format_timedelta(v) for v in pd.to_timedelta(td_coord.values)]
        if valid_coord is not None:
            dt_strs = [_format_datetime_val(v) for v in valid_coord.values]
            return [f"{dt} ({td})" for dt, td in zip(dt_strs, td_strs, strict=True)]
        return td_strs

    if np.issubdtype(coord.dtype, np.datetime64) or (
        len(values) > 0 and hasattr(values[0], "year")
    ):
        return [_format_datetime_val(v) for v in values]

    return [str(v) for v in values]


_RUN_TIME_NAMES = ("forecast_reference_time", "init_time", "reference_time")


def describe_fixed_coords(
    da: xr.DataArray,
    time_dim: str,
    pinned_dims: Collection[str] | None = None,
) -> str:
    """Describe the scalar (pinned) coordinates of a frame, e.g. run time, level, member.

    Pass the source dataset's dimension names as ``pinned_dims`` to list only dimensions
    that were selected down to one value, skipping auxiliary scalar coordinates.
    Returns e.g. "Run 2023-01-31 18:00Z · pressure 85000 Pa · member 0", or "" if none.
    """
    parts: list[str] = []
    for name, coord in da.coords.items():
        name = str(name)
        if pinned_dims is not None and name not in pinned_dims:
            continue
        # valid_time is already in the frame label.
        if coord.ndim != 0 or name in (time_dim, "valid_time"):
            continue
        value = coord.values[()]
        if name in _RUN_TIME_NAMES:
            parts.insert(0, f"Run {_format_datetime_val(value)}")
            continue
        if np.issubdtype(coord.dtype, np.datetime64):
            text = _format_datetime_val(value)
        elif np.issubdtype(coord.dtype, np.number):
            text = f"{float(value):g}" if np.issubdtype(coord.dtype, np.floating) else str(value)
        else:
            text = str(value)
        is_member = name in _REALIZATION_CANDIDATES or (
            str(coord.attrs.get("standard_name", "")).lower() == "realization"
        )
        units = str(coord.attrs.get("units", "")).strip()
        label = "member" if is_member else name
        if units and units != "1" and not is_member:
            text = f"{text} {units}"
        parts.append(f"{label} {text}")
    return " · ".join(parts)


def _format_timedelta(td: pd.Timedelta) -> str:
    total_sec = int(td.total_seconds())
    sign = "+" if total_sec >= 0 else "-"
    total_sec = abs(total_sec)
    hours, rem = divmod(total_sec, 3600)
    minutes = rem // 60
    if minutes == 0:
        return f"{sign}{hours}h"
    return f"{sign}{hours}h{minutes:02d}m"


def _format_datetime_val(val: Any) -> str:
    if isinstance(val, np.datetime64 | pd.Timestamp):
        ts = pd.Timestamp(val)
        return ts.strftime("%Y-%m-%d %H:%MZ")
    if hasattr(val, "strftime"):
        return val.strftime("%Y-%m-%d %H:%MZ")
    return str(val)


def detect_spatial_dims(da: xr.DataArray) -> tuple[str, str]:
    """Detect (y_dim, x_dim) for a DataArray using CF axes or meteorological conventions."""
    y_dim: str | None = None
    x_dim: str | None = None

    for dim in da.dims:
        dim_str = str(dim)
        if dim_str in da.coords:
            axis = str(da.coords[dim_str].attrs.get("axis", "")).upper()
            if axis == "Y" and y_dim is None:
                y_dim = dim_str
            elif axis == "X" and x_dim is None:
                x_dim = dim_str

    if y_dim is None:
        y_dim = next((c for c in _Y_CANDIDATES if c in da.dims), None)
    if x_dim is None:
        x_dim = next((c for c in _X_CANDIDATES if c in da.dims), None)

    if y_dim is None or x_dim is None:
        if da.ndim >= 2:
            # Fallback to last two dimensions when spatial names are non-standard
            y_dim = y_dim or str(da.dims[-2])
            x_dim = x_dim or str(da.dims[-1])
        else:
            raise CoordinateResolutionError(
                f"Variable '{da.name}' has dims {da.dims} and cannot be mapped to a 2D grid."
            )
    return y_dim, x_dim


def _realization_index(da: xr.DataArray, realization_dim: str, member: str | int) -> int:
    """Position of a realization given by label (or by position if there is no coordinate)."""
    if realization_dim in da.coords:
        labels = da.coords[realization_dim].values.tolist()
        coerced = _coerce_scalar(str(member)) if isinstance(member, str) else member
        if coerced in labels:
            return labels.index(coerced)
        as_text = [str(v) for v in labels]
        if str(member) in as_text:
            return as_text.index(str(member))
        # Never fall back to a position here: with members numbered 1..N, "0" would
        # silently select member 1.
        raise CoordinateResolutionError(
            f"Realization '{member}' not found in '{realization_dim}'. Available: {labels}"
        )
    try:
        idx = int(member)
    except (ValueError, TypeError) as exc:
        raise CoordinateResolutionError(
            f"Realization '{member}' is not a valid position in '{realization_dim}'."
        ) from exc
    if not -da.sizes[realization_dim] <= idx < da.sizes[realization_dim]:
        raise CoordinateResolutionError(
            f"Realization position {idx} is out of range for '{realization_dim}' "
            f"(size {da.sizes[realization_dim]})."
        )
    return idx


def _select_realization_member(
    da: xr.DataArray,
    realization_dim: str,
    member: str | int,
) -> xr.DataArray:
    return da.isel({realization_dim: _realization_index(da, realization_dim, member)})


def _reduce_realizations(da: xr.DataArray, realization_dim: str, op: ReduceOp) -> xr.DataArray:
    attrs = dict(da.attrs)
    reduced = getattr(da, op)(dim=realization_dim)
    reduced.attrs = attrs
    return reduced


def _subset_bbox(
    da: xr.DataArray,
    y_dim: str,
    x_dim: str,
    bbox: tuple[float, float, float, float],
) -> xr.DataArray:
    lon_min, lat_min, lon_max, lat_max = bbox
    out = da

    if y_dim in out.coords:
        y_vals = out.coords[y_dim].values
        if y_vals.ndim == 1 and len(y_vals) > 1:
            if y_vals[0] > y_vals[-1]:
                out = out.sel({y_dim: slice(lat_max, lat_min)})
            else:
                out = out.sel({y_dim: slice(lat_min, lat_max)})

    if x_dim in out.coords:
        x_vals = out.coords[x_dim].values
        if x_vals.ndim == 1 and len(x_vals) > 1:
            x_min_ds, x_max_ds = float(np.nanmin(x_vals)), float(np.nanmax(x_vals))
            # Handle 0..360 longitude grids with -180..180 bbox inputs
            if x_min_ds >= 0 and x_max_ds > 180 and (lon_min < 0 or lon_max < 0):
                lon_vals_wrapped = ((x_vals + 180.0) % 360.0) - 180.0
                out = out.assign_coords({x_dim: lon_vals_wrapped}).sortby(x_dim)
            if out.coords[x_dim].values[0] > out.coords[x_dim].values[-1]:
                out = out.sel({x_dim: slice(lon_max, lon_min)})
            else:
                out = out.sel({x_dim: slice(lon_min, lon_max)})

    if out.sizes[y_dim] == 0 or out.sizes[x_dim] == 0:
        raise CoordinateResolutionError(
            f"Bounding box {bbox} produced an empty spatial slice for '{da.name}'."
        )
    return out


def prepare_selection(
    ds: xr.Dataset,
    var_names: list[str],
    spec: SelectionSpec,
) -> tuple[list[xr.DataArray], str, str | None, PlotMode, list[str], tuple[str, str]]:
    """Resolve time, date range, realization mode, extra dims, and spatial bounds."""
    ds_sel = _apply_initial_selectors(ds, spec.sel, spec.isel)

    # Resolve temporal dim & date range on dataset before narrowing variables
    raw_arrays = [ds_sel[v] for v in var_names]
    time_dim = resolve_time_dim(ds_sel, raw_arrays, spec.time_dim)
    time_indices = filter_time_range(
        ds_sel,
        time_dim=time_dim,
        start_date=spec.start_date,
        end_date=spec.end_date,
        step=spec.step,
        max_frames=spec.max_frames,
    )
    ds_timed = ds_sel.isel({time_dim: time_indices})
    time_labels = format_time_labels(ds_timed, time_dim)

    arrays = [ds_timed[v] for v in var_names]

    # Resolve realization/ensemble dimension
    realization_dim = (
        spec.realization_dim if spec.realization_dim else detect_realization_dim(ds_timed, arrays)
    )
    if spec.realization_dim and any(spec.realization_dim not in a.dims for a in arrays):
        raise CoordinateResolutionError(
            f"Specified realization dimension '{spec.realization_dim}' not found on all variables."
        )

    ensemble_options = {
        "--realization": spec.realization,
        "--reduce": spec.reduce,
        "--realizations": spec.realizations,
        "--max-realizations": spec.max_realizations,
    }
    used = [name for name, value in ensemble_options.items() if value is not None]
    if realization_dim is None and used:
        raise CoordinateResolutionError(
            f"{', '.join(used)} given, but the selected data has no ensemble/realization "
            "dimension. Use --realization-dim to name it if it was not detected."
        )

    mode: PlotMode = "multi_param"
    if realization_dim is not None:
        if spec.realization is not None and spec.reduce is not None:
            raise CoordinateResolutionError("Specify either --realization or --reduce, not both.")
        if spec.realization is not None:
            arrays = [
                _select_realization_member(a, realization_dim, spec.realization) for a in arrays
            ]
            realization_dim = None
        elif spec.reduce is not None:
            arrays = [_reduce_realizations(a, realization_dim, spec.reduce) for a in arrays]
            realization_dim = None
        elif len(arrays) > 1:
            raise CoordinateResolutionError(
                f"Dataset has ensemble/realization dimension '{realization_dim}' "
                f"(size={arrays[0].sizes[realization_dim]}), and {len(arrays)} parameters were "
                "requested. Either plot a single parameter to view all realizations, or pass "
                "--realization <member> or --reduce <mean|std|min|max|median>."
            )
        else:
            mode = "ensemble_grid"
            if spec.realizations:
                idxs = [
                    _realization_index(arrays[0], realization_dim, r) for r in spec.realizations
                ]
                arrays = [arrays[0].isel({realization_dim: idxs})]
            elif spec.max_realizations is not None:
                arrays = [arrays[0].isel({realization_dim: slice(0, spec.max_realizations)})]

    # Validate spatial dims and squeeze/reject extra leftover dims
    spatial_dims: tuple[str, str] | None = None
    cleaned_arrays: list[xr.DataArray] = []
    for a in arrays:
        y_dim, x_dim = detect_spatial_dims(a)
        if spatial_dims is None:
            spatial_dims = (y_dim, x_dim)

        keep_dims = {time_dim, y_dim, x_dim}
        if realization_dim and mode == "ensemble_grid":
            keep_dims.add(realization_dim)

        extra_dims = [str(d) for d in a.dims if str(d) not in keep_dims]
        for edim in list(extra_dims):
            if a.sizes[edim] == 1:
                a = a.isel({edim: 0}, drop=False)
                extra_dims.remove(edim)

        if extra_dims:
            details = []
            for edim in extra_dims:
                sample = a.coords[edim].values[:5].tolist() if edim in a.coords else []
                details.append(f"{edim} (size={a.sizes[edim]}, sample={sample})")
            raise CoordinateResolutionError(
                f"Variable '{a.name}' has unpinned extra dimension(s): {', '.join(details)}. "
                "Pin them with --sel dim=value or --isel dim=index."
            )

        if spec.bbox is not None:
            a = _subset_bbox(a, y_dim, x_dim, spec.bbox)

        cleaned_arrays.append(a)

    assert spatial_dims is not None
    return cleaned_arrays, time_dim, realization_dim, mode, time_labels, spatial_dims
