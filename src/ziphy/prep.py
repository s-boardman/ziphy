"""Data preparation: spatial coarsening, color scaling, layout sizing, and inspection."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import xarray as xr

from ziphy.coords import (
    detect_realization_dim,
    detect_spatial_dims,
    detect_time_dims,
    format_time_labels,
)
from ziphy.params import describe_var_metadata


@dataclass(frozen=True)
class VariableSummary:
    """Metadata summary for one variable in a datastore."""

    name: str
    dims: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: str
    standard_name: str | None
    wmo_id: str | None
    units: str | None
    grid_mapping: str | None


@dataclass(frozen=True)
class TimeDimSummary:
    """Temporal axis bounds summary for dataset inspection."""

    name: str
    size: int
    start_label: str
    end_label: str


@dataclass(frozen=True)
class DatasetInspection:
    """Complete structural summary returned by inspect_datastore."""

    source: str
    backend: str
    dims: dict[str, int]
    time_dims: list[TimeDimSummary]
    realization_dim: str | None
    realization_count: int | None
    variables: list[VariableSummary]


def inspect_dataset(ds: xr.Dataset, source_label: str, backend: str) -> DatasetInspection:
    """Extract temporal bounds, realization dims, and CF/WMO variable summaries."""
    time_summaries: list[TimeDimSummary] = []
    # Labels only need coordinates; indexing the data variables would rebuild every dask
    # graph (minutes on stores with millions of chunks).
    coords_only = ds.coords.to_dataset()
    for tdim in detect_time_dims(ds):
        size = ds.sizes[tdim]
        if size > 0:
            edges = [0, size - 1] if size > 1 else [0]
            if tdim in coords_only.dims:
                labels = format_time_labels(coords_only.isel({tdim: edges}), tdim)
            else:
                labels = [f"{tdim}={i}" for i in edges]
            start_lbl = labels[0]
            end_lbl = labels[-1]
        else:
            start_lbl = end_lbl = "<empty>"
        time_summaries.append(
            TimeDimSummary(name=tdim, size=size, start_label=start_lbl, end_label=end_lbl)
        )

    # The dataset has an ensemble dimension if any variable has one. Checking all variables
    # together would let bookkeeping variables (grid mapping, model version) or static
    # fields (orography) hide it.
    real_dim = next(
        (dim for da in ds.data_vars.values() if (dim := detect_realization_dim(ds, [da]))),
        None,
    )
    real_count = ds.sizes[real_dim] if real_dim else None

    var_summaries: list[VariableSummary] = []
    for name, da in ds.data_vars.items():
        name_str = str(name)
        meta = describe_var_metadata(ds, name_str)
        gm = da.attrs.get("grid_mapping")
        var_summaries.append(
            VariableSummary(
                name=name_str,
                dims=tuple(str(d) for d in da.dims),
                shape=tuple(int(s) for s in da.shape),
                dtype=str(da.dtype),
                standard_name=meta["standard_name"],
                wmo_id=meta["wmo_id"],
                units=meta["units"],
                grid_mapping=str(gm) if gm is not None else None,
            )
        )

    return DatasetInspection(
        source=source_label,
        backend=backend,
        dims={str(k): int(v) for k, v in ds.sizes.items()},
        time_dims=time_summaries,
        realization_dim=real_dim,
        realization_count=real_count,
        variables=var_summaries,
    )


def downsample_spatial(
    da: xr.DataArray,
    y_dim: str | None = None,
    x_dim: str | None = None,
    coarsen: int | None = None,
    max_pixels: int = 900,
) -> xr.DataArray:
    """Lazily stride spatial axes so grids stay fast and memory-safe."""
    if y_dim is None or x_dim is None:
        y_dim, x_dim = detect_spatial_dims(da)

    ny = da.sizes[y_dim]
    nx = da.sizes[x_dim]
    if coarsen is not None and coarsen >= 1:
        # An explicit stride (including 1 = full resolution) overrides auto-downsampling.
        step_y = coarsen
        step_x = coarsen
    else:
        step_y = max(1, math.ceil(ny / max_pixels))
        step_x = max(1, math.ceil(nx / max_pixels))

    if step_y == 1 and step_x == 1:
        return da
    return da.isel({y_dim: slice(None, None, step_y), x_dim: slice(None, None, step_x)})


def compute_color_bounds_and_first_frame(
    da: xr.DataArray,
    time_dim: str,
    vmin: float | None = None,
    vmax: float | None = None,
    robust: bool = False,
    sample_frames: int = 8,
    center_zero: bool = False,
) -> tuple[float, float, xr.DataArray | None]:
    """Compute global (vmin, vmax) across sampled frames and return frame 0 if computed.

    Returning the already-computed first frame lets callers avoid fetching ``time_dim=0``
    a second time when building the initial figure.
    """
    if vmin is not None and vmax is not None:
        if vmin >= vmax:
            raise ValueError(f"--vmin ({vmin}) must be less than --vmax ({vmax}).")
        return float(vmin), float(vmax), None

    n_time = da.sizes[time_dim]
    if n_time <= sample_frames:
        sample = da
    else:
        idx = np.linspace(0, n_time - 1, sample_frames, dtype=int)
        sample = da.isel({time_dim: np.unique(idx)})

    computed_sample = sample.compute()
    first_frame = computed_sample.isel({time_dim: 0}) if n_time > 0 else None

    arr = np.asarray(computed_sample.values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        # No data to range over: honour the one bound given and use a unit-width scale.
        if vmin is not None:
            return float(vmin), float(vmin) + 1.0, first_frame
        if vmax is not None:
            return float(vmax) - 1.0, float(vmax), first_frame
        return 0.0, 1.0, first_frame

    if robust:
        lo, hi = np.percentile(finite, [2.0, 98.0])
    else:
        lo, hi = float(np.min(finite)), float(np.max(finite))

    final_lo = float(vmin) if vmin is not None else float(lo)
    final_hi = float(vmax) if vmax is not None else float(hi)
    if vmin is not None and final_lo > final_hi:
        raise ValueError(
            f"--vmin {vmin} is not below the data maximum ({final_hi:g}); set --vmax as well."
        )
    if vmax is not None and final_lo > final_hi:
        raise ValueError(
            f"--vmax {vmax} is not above the data minimum ({final_lo:g}); set --vmin as well."
        )
    if final_lo == final_hi:
        final_hi = final_lo + 1.0
    if center_zero and vmin is None and vmax is None and final_lo < 0.0 < final_hi:
        # Diverging colourmap on signed data: put the neutral colour at zero.
        half_range = max(-final_lo, final_hi)
        return -half_range, half_range, first_frame
    return final_lo, final_hi, first_frame


def compute_color_bounds(
    da: xr.DataArray,
    time_dim: str,
    vmin: float | None = None,
    vmax: float | None = None,
    robust: bool = False,
    sample_frames: int = 8,
    center_zero: bool = False,
) -> tuple[float, float]:
    """Compute global (vmin, vmax) across sampled frames to avoid GIF color flickering."""
    lo, hi, _ = compute_color_bounds_and_first_frame(
        da,
        time_dim=time_dim,
        vmin=vmin,
        vmax=vmax,
        robust=robust,
        sample_frames=sample_frames,
        center_zero=center_zero,
    )
    return lo, hi


def compute_grid_layout(
    n_panels: int,
    explicit_layout: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Compute a balanced (nrows, ncols) subplot layout for N panels."""
    if n_panels < 1:
        raise ValueError("n_panels must be >= 1.")
    if explicit_layout is not None:
        rows, cols = explicit_layout
        if rows * cols < n_panels:
            raise ValueError(
                f"Specified layout {rows}x{cols} only fits {rows * cols} panels, "
                f"but {n_panels} are required."
            )
        return rows, cols

    if n_panels == 1:
        return 1, 1
    if n_panels <= 3:
        return 1, n_panels
    ncols = math.ceil(math.sqrt(n_panels * 1.25))
    nrows = math.ceil(n_panels / ncols)
    return nrows, ncols
