"""Matplotlib/Cartopy frame rendering pipeline for ensemble and multi-parameter GIFs."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cartopy.feature as cfeature
import dask
import numpy as np
import xarray as xr
import zarr
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ziphy.coords import (
    PlotMode,
    ReduceOp,
    SelectionSpec,
    describe_fixed_coords,
    detect_realization_dim,
    detect_spatial_dims,
    prepare_selection,
)
from ziphy.gif import figure_to_quantized_frame, save_gif
from ziphy.params import ResolvedParam, resolve_params
from ziphy.prep import (
    compute_color_bounds_and_first_frame,
    compute_grid_layout,
    downsample_spatial,
)
from ziphy.projection import ProjectionChoice, ProjectionSpec, resolve_projection
from ziphy.store import OpenedDatastore, StoreOptions, open_datastore


@dataclass(frozen=True)
class RenderConfig:
    """Complete rendering specification for generating an animated meteorological GIF."""

    params: list[str]
    output: str | Path = "output.gif"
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
    projection: ProjectionChoice = "auto"
    cmap: str | None = None
    cmaps: list[str] | None = None
    vmin: float | None = None
    vmax: float | None = None
    robust: bool = False
    coarsen: int | None = None
    max_pixels: int = 900
    layout: tuple[int, int] | None = None
    dpi: int = 100
    figsize: tuple[float, float] | None = None
    fps: float = 4.0
    duration_ms: int | None = None
    loop: int = 0
    optimize: bool = True
    coastlines: bool = True
    borders: bool = False
    gridlines: bool = False
    title: str | None = None


@dataclass(frozen=True)
class RenderResult:
    """Metadata returned after successfully writing an animated GIF."""

    output_path: Path
    n_frames: int
    mode: PlotMode
    resolved_params: list[ResolvedParam]
    time_dim: str
    realization_dim: str | None
    n_panels: int
    file_size_bytes: int
    clipped_frames: int = 0
    chunking_warnings: tuple[str, ...] = ()


@dataclass
class _PanelArtist:
    ax: Any
    mesh: Any
    can_update_in_place: bool
    proj_spec: ProjectionSpec
    y_dim: str
    x_dim: str
    x_vals: np.ndarray
    y_vals: np.ndarray
    cmap: str
    vmin: float
    vmax: float
    zorder: int = 1


_DIVERGING_CMAPS = {
    "RdBu",
    "coolwarm",
    "bwr",
    "seismic",
    "BrBG",
    "PuOr",
    "PRGn",
    "PiYG",
    "RdGy",
    "RdYlBu",
    "RdYlGn",
    "Spectral",
}


def _is_diverging(cmap: str) -> bool:
    return cmap.removesuffix("_r") in _DIVERGING_CMAPS


def _extract_2d_values(da_frame: xr.DataArray, y_dim: str, x_dim: str) -> np.ndarray:
    ordered = da_frame.transpose(y_dim, x_dim)
    return np.asarray(ordered.compute().values, dtype=np.float32)


def _extract_xy_coords(
    da: xr.DataArray,
    y_dim: str,
    x_dim: str,
    scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    if x_dim in da.coords:
        x_vals = np.asarray(da.coords[x_dim].values, dtype=np.float64) * scale
    else:
        x_vals = np.arange(da.sizes[x_dim], dtype=np.float64) * scale
    if y_dim in da.coords:
        y_vals = np.asarray(da.coords[y_dim].values, dtype=np.float64) * scale
    else:
        y_vals = np.arange(da.sizes[y_dim], dtype=np.float64) * scale
    return x_vals, y_vals


def _decorate_axes(
    ax: Any,
    proj_spec: ProjectionSpec,
    coastlines: bool,
    borders: bool,
    gridlines: bool,
    compact: bool,
) -> None:
    if not proj_spec.use_cartopy:
        if compact:
            ax.set_xticks([])
            ax.set_yticks([])
        return
    if coastlines:
        ax.coastlines(resolution="110m", linewidth=0.6 if compact else 0.8, color="#222222")
    if borders:
        ax.add_feature(cfeature.BORDERS, linewidth=0.4 if compact else 0.6, edgecolor="#444444")
    if gridlines and not compact:
        ax.gridlines(draw_labels=False, linewidth=0.35, alpha=0.5, linestyle="--")


def _draw_mesh(
    ax: Any,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    data: np.ndarray,
    proj_spec: ProjectionSpec,
    cmap: str,
    vmin: float,
    vmax: float,
) -> Any:
    kwargs: dict[str, Any] = {
        "cmap": cmap,
        "vmin": vmin,
        "vmax": vmax,
        "shading": "auto",
        "rasterized": True,
    }
    if proj_spec.use_cartopy and proj_spec.data_crs is not None:
        kwargs["transform"] = proj_spec.data_crs
    return ax.pcolormesh(x_vals, y_vals, data, **kwargs)


def _update_panel(panel: _PanelArtist, data: np.ndarray) -> None:
    if panel.can_update_in_place:
        panel.mesh.set_array(data)
        return
    # Cross-projection Cartopy pcolormesh can spawn wrapped collections; redraw cleanly.
    before = set(panel.ax.collections)
    new_mesh = _draw_mesh(
        panel.ax,
        panel.x_vals,
        panel.y_vals,
        data,
        panel.proj_spec,
        panel.cmap,
        panel.vmin,
        panel.vmax,
    )
    panel.mesh.remove()
    for coll in list(before):
        if coll is not panel.mesh and hasattr(coll, "_wrapped_collection_fix"):
            coll.remove()
    panel.mesh = new_mesh


def _panel_exceeds_bounds(panel: _PanelArtist, check_low: bool, check_high: bool) -> bool:
    """True if the panel's current data falls outside its colour range on a checked side."""
    values = np.ma.masked_invalid(np.ma.asarray(panel.mesh.get_array(), dtype=np.float64))
    if values.count() == 0:
        return False
    # Frames are drawn as float32 while bounds come from the source dtype (often float64):
    # compare at float32 precision so rounding at the extremes is not reported as clipping.
    vmin, vmax = np.float32(panel.vmin), np.float32(panel.vmax)
    values = values.astype(np.float32)
    return bool((check_low and values.min() < vmin) or (check_high and values.max() > vmax))


def _param_label(rp: ResolvedParam) -> str:
    parts = [rp.display_name]
    if rp.wmo_id:
        parts.append(f"[WMO {rp.wmo_id}]")
    title = " ".join(parts)
    if rp.units:
        title = f"{title} ({rp.units})"
    return title


def _default_figsize(nrows: int, ncols: int, mode: PlotMode) -> tuple[float, float]:
    if mode == "ensemble_grid":
        w = min(20.0, max(6.5, ncols * 2.6 + 1.2))
        h = min(16.0, max(4.5, nrows * 2.2 + 1.4))
        return (w, h)
    w = min(20.0, max(6.5, ncols * 5.2))
    h = min(14.0, max(4.2, nrows * 4.0 + 0.9))
    return (w, h)


def _build_ensemble_figure(
    da: xr.DataArray,
    resolved_param: ResolvedParam,
    ds: xr.Dataset,
    time_dim: str,
    realization_dim: str,
    y_dim: str,
    x_dim: str,
    config: RenderConfig,
) -> tuple[Figure, list[_PanelArtist], list[Any]]:
    n_members = da.sizes[realization_dim]
    nrows, ncols = compute_grid_layout(n_members, config.layout)
    figsize = config.figsize or _default_figsize(nrows, ncols, "ensemble_grid")

    proj_spec = resolve_projection(ds, da, y_dim, x_dim, config.projection)
    cmap = config.cmap or resolved_param.default_cmap
    vmin, vmax, first_time_slice = compute_color_bounds_and_first_frame(
        da,
        time_dim=time_dim,
        vmin=config.vmin,
        vmax=config.vmax,
        robust=config.robust,
        center_zero=config.cmap is None and _is_diverging(cmap),
    )
    x_vals, y_vals = _extract_xy_coords(da, y_dim, x_dim, proj_spec.coord_scale)

    fig = Figure(figsize=figsize, dpi=config.dpi, layout="constrained")
    FigureCanvasAgg(fig)

    subplot_kw = {"projection": proj_spec.map_crs} if proj_spec.use_cartopy else {}
    axes_arr = fig.subplots(nrows, ncols, subplot_kw=subplot_kw, squeeze=False)
    flat_axes = axes_arr.ravel()

    member_labels = (
        [str(v) for v in da.coords[realization_dim].values]
        if realization_dim in da.coords
        else [str(i) for i in range(n_members)]
    )

    can_in_place = (not proj_spec.use_cartopy) or (proj_spec.data_crs == proj_spec.map_crs)
    panels: list[_PanelArtist] = []
    compact = n_members > 4

    if first_time_slice is None:
        first_time_slice = da.isel({time_dim: 0}).compute()  # load all members in one read
    for idx in range(n_members):
        ax = flat_axes[idx]
        frame_2d = _extract_2d_values(first_time_slice.isel({realization_dim: idx}), y_dim, x_dim)
        mesh = _draw_mesh(ax, x_vals, y_vals, frame_2d, proj_spec, cmap, vmin, vmax)
        _decorate_axes(ax, proj_spec, config.coastlines, config.borders, config.gridlines, compact)
        ax.set_title(f"Member {member_labels[idx]}", fontsize=8.5 if compact else 10)
        panels.append(
            _PanelArtist(
                ax=ax,
                mesh=mesh,
                can_update_in_place=can_in_place,
                proj_spec=proj_spec,
                y_dim=y_dim,
                x_dim=x_dim,
                x_vals=x_vals,
                y_vals=y_vals,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
            )
        )

    for idx in range(n_members, len(flat_axes)):
        flat_axes[idx].set_visible(False)

    cbar = fig.colorbar(
        panels[0].mesh,
        ax=list(flat_axes[:n_members]),
        orientation="horizontal" if n_members > 2 else "vertical",
        shrink=0.75,
        pad=0.03,
    )
    cbar.set_label(resolved_param.units or resolved_param.var_name, fontsize=9)
    return fig, panels, [da.isel({realization_dim: i}) for i in range(n_members)]


def _build_multi_param_figure(
    arrays: list[xr.DataArray],
    resolved_params: list[ResolvedParam],
    ds: xr.Dataset,
    time_dim: str,
    config: RenderConfig,
) -> tuple[Figure, list[_PanelArtist], list[xr.DataArray]]:
    n_panels = len(arrays)
    nrows, ncols = compute_grid_layout(n_panels, config.layout)
    figsize = config.figsize or _default_figsize(nrows, ncols, "multi_param")

    fig = Figure(figsize=figsize, dpi=config.dpi, layout="constrained")
    FigureCanvasAgg(fig)

    panels: list[_PanelArtist] = []
    for idx, (da, rp) in enumerate(zip(arrays, resolved_params, strict=True)):
        y_dim, x_dim = detect_spatial_dims(da)
        proj_spec = resolve_projection(ds, da, y_dim, x_dim, config.projection)
        ax_kwargs = {"projection": proj_spec.map_crs} if proj_spec.use_cartopy else {}
        ax = fig.add_subplot(nrows, ncols, idx + 1, **ax_kwargs)

        explicit_cmap = (
            config.cmaps[idx] if config.cmaps and idx < len(config.cmaps) else config.cmap
        )
        cmap = explicit_cmap or rp.default_cmap
        vmin, vmax, first_frame = compute_color_bounds_and_first_frame(
            da,
            time_dim=time_dim,
            vmin=config.vmin,
            vmax=config.vmax,
            robust=config.robust,
            # Centring belongs to the default colourmap; an explicit choice keeps the data range.
            center_zero=explicit_cmap is None and _is_diverging(cmap),
        )
        x_vals, y_vals = _extract_xy_coords(da, y_dim, x_dim, proj_spec.coord_scale)
        frame_2d = _extract_2d_values(
            first_frame if first_frame is not None else da.isel({time_dim: 0}),
            y_dim,
            x_dim,
        )
        mesh = _draw_mesh(ax, x_vals, y_vals, frame_2d, proj_spec, cmap, vmin, vmax)
        _decorate_axes(
            ax,
            proj_spec,
            config.coastlines,
            config.borders,
            config.gridlines,
            compact=n_panels > 4,
        )
        ax.set_title(_param_label(rp), fontsize=10)
        cbar = fig.colorbar(mesh, ax=ax, shrink=0.82, pad=0.03)
        if rp.units:
            cbar.set_label(rp.units, fontsize=8.5)

        can_in_place = (not proj_spec.use_cartopy) or (proj_spec.data_crs == proj_spec.map_crs)
        panels.append(
            _PanelArtist(
                ax=ax,
                mesh=mesh,
                can_update_in_place=can_in_place,
                proj_spec=proj_spec,
                y_dim=y_dim,
                x_dim=x_dim,
                x_vals=x_vals,
                y_vals=y_vals,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
            )
        )

    return fig, panels, arrays


_BATCH_TARGET_BYTES = 128 * 1024 * 1024
_MAX_BATCH_FRAMES = 32
_MIN_ASYNC_CONCURRENCY = 64


def _warn_unfavourable_chunking(
    ds: xr.Dataset,
    var_names: list[str],
    pre_downsample_arrays: list[xr.DataArray],
    time_dim: str,
    realization_dim: str | None,
    mode: PlotMode,
    n_frames: int,
    reduced_dims: set[str] | None = None,
) -> tuple[str, ...]:
    """Warn when a chunked/sharded store's layout causes heavy read amplification for 2D GIFs.

    ``pre_downsample_arrays`` must be passed before spatial striding so spatial chunk and shard
    counts reflect the original-grid cells touched by the selection (after any ``--bbox`` crop).
    """
    excluded_from_pinned = {time_dim} | (reduced_dims or set())
    if mode == "ensemble_grid" and realization_dim is not None:
        excluded_from_pinned.add(realization_dim)

    messages: list[str] = []
    for var_name, sel_da in zip(var_names, pre_downsample_arrays, strict=False):
        raw_da = ds[var_name]
        if raw_da.chunks is None or sel_da.chunks is None:
            continue

        v_y_dim, v_x_dim = detect_spatial_dims(sel_da)
        keep_dims = excluded_from_pinned | {v_y_dim, v_x_dim}
        issues: list[str] = []

        # 1. Pinned dimensions (e.g. init_time, pressure_level) with chunk size > 1.
        for axis, dim in enumerate(raw_da.dims):
            dim_str = str(dim)
            if dim_str not in keep_dims and raw_da.sizes[dim] > 1 and raw_da.chunks[axis]:
                c_size = int(raw_da.chunks[axis][0])
                if c_size > 1:
                    issues.append(
                        f"pinned dimension '{dim_str}' has chunk size {c_size} "
                        f"(reads {c_size}x extra slices per chunk)"
                    )

        # 2. Very large chunks along the animated time dimension (check raw_da for stored size).
        if time_dim in raw_da.dims:
            t_axis = raw_da.dims.index(time_dim)
            if raw_da.chunks[t_axis]:
                t_chunk = int(raw_da.chunks[t_axis][0])
                if t_chunk > _MAX_BATCH_FRAMES:
                    issues.append(
                        f"'{time_dim}' has {t_chunk} steps per chunk "
                        f"(decoding more timesteps per batch than the {n_frames} rendered frame(s) "
                        "may need)"
                        if n_frames < t_chunk
                        else f"'{time_dim}' has {t_chunk} steps per chunk (exceeds batch size "
                        f"{_MAX_BATCH_FRAMES})"
                    )

        # 3. Many small spatial chunks/shards per 2D frame (measured on pre-strided selection).
        shards = raw_da.encoding.get("shards")
        if v_y_dim in sel_da.dims and v_x_dim in sel_da.dims:
            y_axis = sel_da.dims.index(v_y_dim)
            x_axis = sel_da.dims.index(v_x_dim)
            if shards is not None and v_y_dim in raw_da.dims and v_x_dim in raw_da.dims:
                raw_y = raw_da.dims.index(v_y_dim)
                raw_x = raw_da.dims.index(v_x_dim)
                n_spatial = math.ceil(sel_da.sizes[v_y_dim] / int(shards[raw_y])) * math.ceil(
                    sel_da.sizes[v_x_dim] / int(shards[raw_x])
                )
                unit = "shards"
            else:
                n_spatial = len(sel_da.chunks[y_axis]) * len(sel_da.chunks[x_axis])
                unit = "chunks"
            if n_spatial > 64:
                issues.append(
                    f"{n_spatial} spatial {unit} per frame (pass --bbox to crop a region)"
                )

        if issues:
            msg = (
                f"Variable '{var_name}' is chunked unfavourably for 2D time-slice rendering: "
                + "; ".join(issues)
                + "."
            )
            messages.append(msg)
            warnings.warn(msg, UserWarning, stacklevel=3)
    return tuple(messages)


def _frame_batch_size(arrays: list[xr.DataArray], time_dim: str) -> int:
    """Choose a memory-bounded batch size along ``time_dim``, aligned to time chunks."""
    bytes_per_frame = 0
    time_chunks: list[int] = []
    for da in arrays:
        other_elems = 1
        for dim, size in da.sizes.items():
            if str(dim) != time_dim:
                other_elems *= int(size)
        bytes_per_frame += other_elems * max(1, da.dtype.itemsize)
        if da.chunks is not None and time_dim in da.dims:
            t_axis = da.dims.index(time_dim)
            if da.chunks[t_axis]:
                c = int(da.chunks[t_axis][0])
                if c > 1:
                    time_chunks.append(c)

    max_by_mem = max(1, _BATCH_TARGET_BYTES // max(1, bytes_per_frame))
    max_frames = min(_MAX_BATCH_FRAMES, max_by_mem)
    if not time_chunks:
        return max(1, max_frames)

    combined_lcm = math.lcm(*time_chunks)
    if combined_lcm <= max_frames:
        # Align to the LCM so multi-parameter variables with different time chunks all align.
        return max(1, (max_frames // combined_lcm) * combined_lcm)

    fitting = [c for c in time_chunks if c <= max_frames]
    if fitting:
        best = max(fitting)
        return max(1, (max_frames // best) * best)
    return max(1, max_frames)


def _fetch_frame_batch(
    arrays: list[xr.DataArray],
    time_dim: str,
    realization_dim: str | None,
    mode: PlotMode,
    start: int,
    end: int,
) -> list[list[xr.DataArray]]:
    """Fetch ``[start, end)`` along ``time_dim`` in one compute call and split per frame."""
    n_steps = end - start
    if mode == "ensemble_grid":
        assert realization_dim is not None
        batch_all = arrays[0].isel({time_dim: slice(start, end)}).compute()
        n_members = batch_all.sizes[realization_dim]
        return [
            [batch_all.isel({time_dim: offset, realization_dim: m}) for m in range(n_members)]
            for offset in range(n_steps)
        ]

    computed = dask.compute(*[da.isel({time_dim: slice(start, end)}) for da in arrays])
    return [[da.isel({time_dim: offset}) for da in computed] for offset in range(n_steps)]


def _iter_frame_slices(
    arrays: list[xr.DataArray],
    time_dim: str,
    realization_dim: str | None,
    mode: PlotMode,
    n_frames: int,
) -> Iterator[list[xr.DataArray]]:
    """Yield per-frame panel slices for ``t_idx = 1..n_frames-1`` with batch prefetching."""
    if n_frames <= 1:
        return

    batch_size = _frame_batch_size(arrays, time_dim)
    # Anchor batch boundaries at index 0 (while skipping already-drawn frame 0) so
    # chunk-aligned batches never straddle chunk boundaries.
    batches: list[tuple[int, int]] = []
    first_end = min(batch_size, n_frames)
    if first_end > 1:
        batches.append((1, first_end))
    for start in range(batch_size, n_frames, batch_size):
        batches.append((start, min(start + batch_size, n_frames)))
    is_chunked = any(da.chunks is not None for da in arrays)

    if len(batches) > 1 and is_chunked:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                _fetch_frame_batch, arrays, time_dim, realization_dim, mode, *batches[0]
            )
            for idx, _batch in enumerate(batches):
                batch_frames = future.result()
                if idx + 1 < len(batches):
                    future = executor.submit(
                        _fetch_frame_batch,
                        arrays,
                        time_dim,
                        realization_dim,
                        mode,
                        *batches[idx + 1],
                    )
                yield from batch_frames
        return

    for start, end in batches:
        yield from _fetch_frame_batch(arrays, time_dim, realization_dim, mode, start, end)


def create_gif(
    source: str | Path | xr.Dataset | OpenedDatastore,
    config: RenderConfig,
    store_options: StoreOptions | None = None,
    on_frame: Callable[[int, int], None] | None = None,
) -> RenderResult:
    """Load a datastore, resolve parameters/coords, render frames, and write an animated GIF."""
    current_concurrency = int(zarr.config.get("async.concurrency", 10))
    zarr_ctx = (
        zarr.config.set({"async.concurrency": _MIN_ASYNC_CONCURRENCY})
        if current_concurrency < _MIN_ASYNC_CONCURRENCY
        else nullcontext()
    )
    with zarr_ctx:
        return _create_gif_impl(source, config, store_options=store_options, on_frame=on_frame)


def _create_gif_impl(
    source: str | Path | xr.Dataset | OpenedDatastore,
    config: RenderConfig,
    store_options: StoreOptions | None = None,
    on_frame: Callable[[int, int], None] | None = None,
) -> RenderResult:
    """Internal implementation of ``create_gif``."""
    opened = (
        source
        if isinstance(source, OpenedDatastore)
        else open_datastore(source, options=store_options)
    )
    ds = opened.dataset

    resolved_params = resolve_params(ds, config.params)
    var_names = [rp.var_name for rp in resolved_params]

    spec = SelectionSpec(
        time_dim=config.time_dim,
        start_date=config.start_date,
        end_date=config.end_date,
        step=config.step,
        max_frames=config.max_frames,
        realization_dim=config.realization_dim,
        realization=config.realization,
        realizations=config.realizations,
        max_realizations=config.max_realizations,
        reduce=config.reduce,
        sel=config.sel,
        isel=config.isel,
        bbox=config.bbox,
    )
    arrays, time_dim, realization_dim, mode, time_labels, (y_dim, x_dim) = prepare_selection(
        ds, var_names, spec
    )

    reduced_dims: set[str] = set()
    if config.reduce is not None:
        rdim = config.realization_dim or detect_realization_dim(ds, [ds[v] for v in var_names])
        if rdim is not None:
            reduced_dims.add(rdim)
    chunking_warnings = _warn_unfavourable_chunking(
        ds,
        var_names,
        arrays,
        time_dim=time_dim,
        realization_dim=realization_dim,
        mode=mode,
        n_frames=len(time_labels),
        reduced_dims=reduced_dims,
    )
    arrays = [
        downsample_spatial(a, coarsen=config.coarsen, max_pixels=config.max_pixels) for a in arrays
    ]

    if mode == "ensemble_grid":
        assert realization_dim is not None
        fig, panels, panel_arrays = _build_ensemble_figure(
            arrays[0],
            resolved_params[0],
            ds,
            time_dim,
            realization_dim,
            y_dim,
            x_dim,
            config,
        )
        header_prefix = config.title or _param_label(resolved_params[0])
    else:
        fig, panels, panel_arrays = _build_multi_param_figure(
            arrays,
            resolved_params,
            ds,
            time_dim,
            config,
        )
        single = _param_label(resolved_params[0]) if len(resolved_params) == 1 else ""
        header_prefix = config.title or single

    # Second title line: what every frame was pinned to (run, level, member, reduction).
    fixed = [describe_fixed_coords(arrays[0], time_dim, pinned_dims={str(d) for d in ds.dims})]
    if config.reduce is not None:
        fixed.append(f"ensemble {config.reduce}")
    fixed_line = " · ".join(part for part in fixed if part)

    fetch_arrays = [arrays[0]] if mode == "ensemble_grid" else panel_arrays
    n_frames = len(time_labels)
    # Auto colour bounds come from a sample of frames, so unsampled frames can exceed them.
    # --robust clips by design and explicit bounds are the user's choice, so only check
    # the automatically chosen side(s).
    check_low = config.vmin is None and not config.robust
    check_high = config.vmax is None and not config.robust
    clipped_frames = 0
    frames = []
    with closing(
        _iter_frame_slices(fetch_arrays, time_dim, realization_dim, mode, n_frames)
    ) as frame_iter:
        for t_idx, t_label in enumerate(time_labels):
            if t_idx > 0:
                frame_slices = next(frame_iter)
                for panel, frame_da in zip(panels, frame_slices, strict=True):
                    _update_panel(panel, _extract_2d_values(frame_da, panel.y_dim, panel.x_dim))
            if (check_low or check_high) and any(
                _panel_exceeds_bounds(panel, check_low, check_high) for panel in panels
            ):
                clipped_frames += 1

            suptitle = f"{header_prefix} — {t_label}" if header_prefix else t_label
            if fixed_line:
                suptitle = f"{suptitle}\n{fixed_line}"
            fig.suptitle(suptitle, fontsize=11.5, fontweight="bold", wrap=True)
            frames.append(figure_to_quantized_frame(fig, palette=frames[0] if frames else None))
            if t_idx == 0 and n_frames > 1:
                # Layout was computed on frame 0; freezing it avoids re-running
                # constrained_layout on every subsequent frame when only suptitle changes.
                fig.set_layout_engine("none")
            if on_frame is not None:
                on_frame(t_idx + 1, n_frames)

    out_path = save_gif(
        frames,
        output=config.output,
        fps=config.fps,
        duration_ms=config.duration_ms,
        loop=config.loop,
        optimize=config.optimize,
    )
    return RenderResult(
        output_path=out_path,
        n_frames=n_frames,
        mode=mode,
        resolved_params=resolved_params,
        time_dim=time_dim,
        realization_dim=realization_dim,
        n_panels=len(panels),
        file_size_bytes=out_path.stat().st_size,
        clipped_frames=clipped_frames,
        chunking_warnings=chunking_warnings,
    )
