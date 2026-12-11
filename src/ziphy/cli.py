"""Typer CLI for inspecting and animating meteorological Zarr/Icechunk datastores."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeRemainingColumn
from rich.table import Table

from ziphy.coords import (
    CoordinateResolutionError,
    ReduceOp,
    parse_isel_items,
    parse_sel_items,
)
from ziphy.params import ParameterResolutionError
from ziphy.prep import inspect_dataset
from ziphy.projection import ProjectionChoice
from ziphy.render import RenderConfig, create_gif
from ziphy.store import (
    DatastoreOpenError,
    StoreFormat,
    StoreOptions,
    find_array_groups,
    open_datastore,
)

app = typer.Typer(
    name="ziphy",
    help="Animate meteorological Zarr, Icechunk, and virtual Zarr datastores into GIFs.",
    no_args_is_help=True,
)
console = Console()
err_console = Console(stderr=True)


def _parse_bbox(raw: str | None) -> tuple[float, float, float, float] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise typer.BadParameter(
            "--bbox must have 4 comma-separated numbers: lon_min,lat_min,lon_max,lat_max"
        )
    try:
        vals = tuple(float(p) for p in parts)
        return (vals[0], vals[1], vals[2], vals[3])
    except ValueError as exc:
        raise typer.BadParameter("--bbox values must be numeric.") from exc


def _parse_pair(raw: str | None, name: str, cast: type[int] | type[float]) -> tuple | None:
    if raw is None:
        return None
    sep = "x" if "x" in raw.lower() and "," not in raw else ","
    parts = [p.strip() for p in raw.lower().split(sep)]
    if len(parts) != 2:
        raise typer.BadParameter(f"{name} must be formatted as A,B or AxB.")
    try:
        return (cast(parts[0]), cast(parts[1]))
    except ValueError as exc:
        raise typer.BadParameter(f"Invalid numeric values in {name}: {raw}") from exc


def _group_hint(source: str, opts: StoreOptions) -> str:
    """Suggest --group values when the opened group has no variables (empty if none found)."""
    groups = [g for g in find_array_groups(source, opts) if g != (opts.group or "").strip("/")]
    if not groups:
        return ""
    listed = ", ".join(g or "/" for g in groups)
    first = groups[0] or "/"
    return (
        f"No variables in this group. Groups containing arrays: {listed}. "
        f"Re-run with --group {first}"
    )


def _parse_csv_list(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    return [item.strip() for item in raw.split(",") if item.strip()]


@app.command("inspect")
def inspect_cmd(
    source: Annotated[
        str, typer.Argument(help="Path or URL to Zarr, Icechunk, or Kerchunk store.")
    ],
    store_format: Annotated[
        StoreFormat,
        typer.Option("--format", "-f", help="Datastore format (auto, zarr, icechunk, kerchunk)."),
    ] = "auto",
    group: Annotated[str | None, typer.Option("--group", "-g", help="Zarr group path.")] = None,
    branch: Annotated[str, typer.Option("--branch", help="Icechunk branch name.")] = "main",
    tag: Annotated[str | None, typer.Option("--tag", help="Icechunk tag name.")] = None,
    snapshot_id: Annotated[
        str | None, typer.Option("--snapshot-id", help="Icechunk snapshot ID.")
    ] = None,
    anon: Annotated[bool, typer.Option("--anon", help="Use anonymous cloud access.")] = False,
    region: Annotated[
        str | None, typer.Option("--region", help="Cloud region (e.g. us-east-1).")
    ] = None,
    remote_protocol: Annotated[
        str | None, typer.Option("--remote-protocol", help="Remote protocol for Kerchunk refs.")
    ] = None,
) -> None:
    """Inspect datastore variables, WMO IDs, CF names, temporal bounds, and realizations."""
    opts = StoreOptions(
        format=store_format,
        group=group,
        branch=branch,
        tag=tag,
        snapshot_id=snapshot_id,
        anon=anon,
        region=region,
        remote_protocol=remote_protocol,
    )
    try:
        opened = open_datastore(source, opts)
    except DatastoreOpenError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    info = inspect_dataset(opened.dataset, opened.source_label, opened.backend)

    real_line = (
        f"[bold]Realization dim:[/bold] {info.realization_dim} ({info.realization_count} members)"
        if info.realization_dim
        else "[bold]Realization dim:[/bold] none"
    )
    header_lines = [
        f"[bold]Source:[/bold] {info.source}",
        f"[bold]Backend:[/bold] {info.backend}",
        *([f"[bold]Group:[/bold] {group}"] if group else []),
        "[bold]Dims:[/bold] " + ", ".join(f"{k}={v}" for k, v in info.dims.items()),
        real_line,
    ]
    console.print(Panel("\n".join(header_lines), title="ziphy inspect", expand=False))

    if not info.variables:
        hint = _group_hint(source, opts)
        if hint:
            console.print(f"[yellow]{hint}[/yellow]", soft_wrap=True)

    if info.time_dims:
        t_table = Table(title="Temporal Dimensions")
        t_table.add_column("Dimension", style="cyan")
        t_table.add_column("Length", justify="right")
        t_table.add_column("Start")
        t_table.add_column("End")
        for td in info.time_dims:
            t_table.add_row(td.name, str(td.size), td.start_label, td.end_label)
        console.print(t_table)

    v_table = Table(title="Variables")
    v_table.add_column("Variable", style="green")
    v_table.add_column("CF standard_name")
    v_table.add_column("WMO ID", style="yellow")
    v_table.add_column("Units")
    v_table.add_column("Dimensions")
    v_table.add_column("Grid Mapping")
    for vs in info.variables:
        dims_fmt = ", ".join(f"{d}({s})" for d, s in zip(vs.dims, vs.shape, strict=True))
        v_table.add_row(
            vs.name,
            vs.standard_name or "-",
            vs.wmo_id or "-",
            vs.units or "-",
            dims_fmt,
            vs.grid_mapping or "-",
        )
    console.print(v_table)


@app.command("render")
def render_cmd(
    source: Annotated[
        str, typer.Argument(help="Path or URL to Zarr, Icechunk, or Kerchunk store.")
    ],
    param: Annotated[
        list[str],
        typer.Option(
            "--param",
            "-p",
            help=(
                "Parameter by variable name, CF standard_name, WMO paramId (e.g. 167), "
                "or GRIB2 triplet (0-0-0). Repeat for multiplot."
            ),
        ),
    ],
    output: Annotated[Path, typer.Option("--output", "-o", help="Output GIF path.")] = Path(
        "output.gif"
    ),
    time_dim: Annotated[
        str | None, typer.Option("--time-dim", "-t", help="Temporal dimension to animate over.")
    ] = None,
    start_date: Annotated[
        str | None,
        typer.Option(
            "--start-date",
            "--start",
            help="Start date/timestamp (ISO) or duration (e.g. 0h).",
        ),
    ] = None,
    end_date: Annotated[
        str | None,
        typer.Option(
            "--end-date",
            "--end",
            help="End date/timestamp (ISO) or duration (e.g. 48h).",
        ),
    ] = None,
    step: Annotated[int, typer.Option("--step", help="Frame stride along temporal dimension.")] = 1,
    max_frames: Annotated[
        int | None, typer.Option("--max-frames", help="Maximum number of frames to render.")
    ] = None,
    realization_dim: Annotated[
        str | None,
        typer.Option("--realization-dim", help="Explicit realization/ensemble dimension name."),
    ] = None,
    realization: Annotated[
        str | None, typer.Option("--realization", "-r", help="Select a single realization member.")
    ] = None,
    realizations: Annotated[
        str | None,
        typer.Option("--realizations", help="Comma-separated realization subset for single-param."),
    ] = None,
    max_realizations: Annotated[
        int | None,
        typer.Option("--max-realizations", help="Cap realizations shown in ensemble grid."),
    ] = None,
    reduce: Annotated[
        ReduceOp | None,
        typer.Option("--reduce", help="Reduce realization dim (mean, std, min, max, median)."),
    ] = None,
    sel: Annotated[
        list[str] | None,
        typer.Option("--sel", help="Pin extra dimension by label (dim=value). Repeatable."),
    ] = None,
    isel: Annotated[
        list[str] | None,
        typer.Option("--isel", help="Pin extra dimension by index (dim=index). Repeatable."),
    ] = None,
    bbox: Annotated[
        str | None, typer.Option("--bbox", help="Spatial crop: lon_min,lat_min,lon_max,lat_max.")
    ] = None,
    proj: Annotated[
        ProjectionChoice,
        typer.Option(
            "--proj",
            help="Map projection (auto, platecarree, robinson, orthographic, geostationary, none).",
        ),
    ] = "auto",
    cmap: Annotated[
        str | None, typer.Option("--cmap", help="Matplotlib colormap override.")
    ] = None,
    cmaps: Annotated[
        str | None, typer.Option("--cmaps", help="Comma-separated colormaps for multiplot panels.")
    ] = None,
    vmin: Annotated[float | None, typer.Option("--vmin", help="Color scale minimum.")] = None,
    vmax: Annotated[float | None, typer.Option("--vmax", help="Color scale maximum.")] = None,
    robust: Annotated[
        bool, typer.Option("--robust", help="Use 2nd-98th percentile color bounds.")
    ] = False,
    coarsen: Annotated[
        int | None,
        typer.Option(
            "--coarsen",
            help="Explicit spatial stride factor (1 = full resolution; overrides --max-pixels).",
        ),
    ] = None,
    max_pixels: Annotated[
        int,
        typer.Option("--max-pixels", help="Auto-downsample axes larger than this pixel count."),
    ] = 900,
    layout: Annotated[
        str | None, typer.Option("--layout", help="Subplot grid layout (e.g. 2x2 or 3,6).")
    ] = None,
    dpi: Annotated[int, typer.Option("--dpi", help="Figure DPI.")] = 100,
    figsize: Annotated[
        str | None, typer.Option("--figsize", help="Figure size in inches (e.g. 12,8).")
    ] = None,
    fps: Annotated[float, typer.Option("--fps", help="Animation frames per second.")] = 4.0,
    duration_ms: Annotated[
        int | None, typer.Option("--duration-ms", help="Explicit frame duration in milliseconds.")
    ] = None,
    loop: Annotated[int, typer.Option("--loop", help="GIF loop count (0 = infinite).")] = 0,
    coastlines: Annotated[
        bool, typer.Option("--coastlines/--no-coastlines", help="Draw coastlines.")
    ] = True,
    borders: Annotated[bool, typer.Option("--borders", help="Draw country borders.")] = False,
    gridlines: Annotated[bool, typer.Option("--gridlines", help="Draw lat/lon gridlines.")] = False,
    title: Annotated[
        str | None, typer.Option("--title", help="Custom figure title prefix.")
    ] = None,
    store_format: Annotated[
        StoreFormat,
        typer.Option("--format", "-f", help="Datastore format (auto, zarr, icechunk, kerchunk)."),
    ] = "auto",
    group: Annotated[str | None, typer.Option("--group", "-g", help="Zarr group path.")] = None,
    branch: Annotated[str, typer.Option("--branch", help="Icechunk branch name.")] = "main",
    tag: Annotated[str | None, typer.Option("--tag", help="Icechunk tag name.")] = None,
    snapshot_id: Annotated[
        str | None, typer.Option("--snapshot-id", help="Icechunk snapshot ID.")
    ] = None,
    anon: Annotated[bool, typer.Option("--anon", help="Use anonymous cloud access.")] = False,
    region: Annotated[
        str | None, typer.Option("--region", help="Cloud region (e.g. us-east-1).")
    ] = None,
    remote_protocol: Annotated[
        str | None, typer.Option("--remote-protocol", help="Remote protocol for Kerchunk refs.")
    ] = None,
) -> None:
    """Render an animated GIF iterating over a temporal dimension (and optional date range)."""
    try:
        sel_dict = parse_sel_items(sel)
        isel_dict = parse_isel_items(isel)
        bbox_tuple = _parse_bbox(bbox)
        layout_tuple = _parse_pair(layout, "--layout", int)
        figsize_tuple = _parse_pair(figsize, "--figsize", float)
        real_subset = _parse_csv_list(realizations)
        cmaps_list = _parse_csv_list(cmaps)

        store_opts = StoreOptions(
            format=store_format,
            group=group,
            branch=branch,
            tag=tag,
            snapshot_id=snapshot_id,
            anon=anon,
            region=region,
            remote_protocol=remote_protocol,
        )
        cfg = RenderConfig(
            params=param,
            output=output,
            time_dim=time_dim,
            start_date=start_date,
            end_date=end_date,
            step=step,
            max_frames=max_frames,
            realization_dim=realization_dim,
            realization=realization,
            realizations=real_subset,
            max_realizations=max_realizations,
            reduce=reduce,
            sel=sel_dict or None,
            isel=isel_dict or None,
            bbox=bbox_tuple,
            projection=proj,
            cmap=cmap,
            cmaps=cmaps_list,
            vmin=vmin,
            vmax=vmax,
            robust=robust,
            coarsen=coarsen,
            max_pixels=max_pixels,
            layout=layout_tuple,
            dpi=dpi,
            figsize=figsize_tuple,
            fps=fps,
            duration_ms=duration_ms,
            loop=loop,
            coastlines=coastlines,
            borders=borders,
            gridlines=gridlines,
            title=title,
        )

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total} frames"),
            TimeRemainingColumn(),
            console=console,
            transient=True,
        ) as progress:
            task_id = progress.add_task("Rendering GIF frames...", total=None)

            def _on_frame(done: int, total: int) -> None:
                progress.update(task_id, total=total, completed=done)

            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=".*chunked unfavourably.*",
                    category=UserWarning,
                )
                result = create_gif(source, cfg, store_options=store_opts, on_frame=_on_frame)

        size_kb = result.file_size_bytes / 1024.0
        console.print(
            f"[green]Created[/green] {result.output_path} "
            f"({result.n_frames} frames, {result.n_panels} panel(s), "
            f"mode={result.mode}, {size_kb:.1f} KiB)"
        )
        for rp in result.resolved_params:
            if "level not verified" in rp.match_reason:
                console.print(
                    f"[yellow]Warning:[/yellow] '{rp.query}' matched '{rp.var_name}' by CF "
                    "standard_name only; the dataset does not say which level it is. "
                    f"Use -p {rp.var_name} if that is the variable you want.",
                    soft_wrap=True,
                )
        if result.clipped_frames:
            console.print(
                f"[yellow]Warning:[/yellow] {result.clipped_frames} frame(s) exceed the colour "
                "range sampled from 8 frames; values are clipped. "
                "Set --vmin/--vmax to fix the scale.",
                soft_wrap=True,
            )
        for msg in result.chunking_warnings:
            console.print(f"[yellow]Warning:[/yellow] {msg}", soft_wrap=True)
    except (
        DatastoreOpenError,
        ParameterResolutionError,
        CoordinateResolutionError,
        ValueError,
    ) as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        if isinstance(exc, ParameterResolutionError) and "no data variables" in str(exc):
            hint = _group_hint(source, store_opts)
            if hint:
                err_console.print(f"[yellow]{hint}[/yellow]", soft_wrap=True)
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
