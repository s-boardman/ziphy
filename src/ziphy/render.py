"""Matplotlib/Cartopy frame rendering pipeline for ensemble and multi-parameter GIFs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cartopy.feature as cfeature
import dask
import numpy as np
import xarray as xr
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ziphy.coords import (
    PlotMode,
    ReduceOp,
    SelectionSpec,
    describe_fixed_coords,
    detect_spatial_dims,
    prepare_selection,
)
from ziphy.gif import figure_to_quantized_frame, save_gif
from ziphy.params import ResolvedParam, resolve_params
from ziphy.prep import (
    compute_color_bounds,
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
    vmin, vmax = compute_color_bounds(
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
        vmin, vmax = compute_color_bounds(
            da,
            time_dim=time_dim,
            vmin=config.vmin,
            vmax=config.vmax,
            robust=config.robust,
            # Centring belongs to the default colourmap; an explicit choice keeps the data range.
            center_zero=explicit_cmap is None and _is_diverging(cmap),
        )
        x_vals, y_vals = _extract_xy_coords(da, y_dim, x_dim, proj_spec.coord_scale)
        frame_2d = _extract_2d_values(da.isel({time_dim: 0}), y_dim, x_dim)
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


def create_gif(
    source: str | Path | xr.Dataset | OpenedDatastore,
    config: RenderConfig,
    store_options: StoreOptions | None = None,
    on_frame: Callable[[int, int], None] | None = None,
) -> RenderResult:
    """Load a datastore, resolve parameters/coords, render frames, and write an animated GIF."""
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

    n_frames = len(time_labels)
    # Auto colour bounds come from a sample of frames, so unsampled frames can exceed them.
    # --robust clips by design and explicit bounds are the user's choice, so only check
    # the automatically chosen side(s).
    check_low = config.vmin is None and not config.robust
    check_high = config.vmax is None and not config.robust
    clipped_frames = 0
    frames = []
    for t_idx, t_label in enumerate(time_labels):
        if t_idx > 0:
            if mode == "ensemble_grid":
                # Load every member of the frame in one read, then split in memory: members
                # usually share chunks, which per-member reads would decode once per member.
                frame_all = arrays[0].isel({time_dim: t_idx}).compute()
                frame_slices = [
                    frame_all.isel({realization_dim: i}) for i in range(len(panel_arrays))
                ]
            else:
                # Different variables: one compute so dask can read them concurrently.
                frame_slices = dask.compute(
                    *[p_da.isel({time_dim: t_idx}) for p_da in panel_arrays]
                )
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
    )
