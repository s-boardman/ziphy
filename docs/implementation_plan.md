# Implementation Plan: `ziphy` Meteorological Zarr Animator

## Goal Description
Build **`ziphy`**, a `uv`-managed Python CLI tool and importable library at `/home/simon-boardman/projects/ziphy` that reads meteorological datasets from standard Zarr (v2/v3), Icechunk repositories, and virtual Zarr stores (Kerchunk JSON/Parquet references and VirtualiZarr `ManifestStore`), and renders animated GIFs iterating over a specified temporal dimension and optional date range.

Core capabilities:
- **WMO ID & CF Parameter Resolution**: Specify parameters using raw variable names (`t2m`), CF `standard_name`s (`air_temperature`, `air_pressure_at_mean_sea_level`), WMO / ecCodes numeric IDs (`167`, `151`, `228`), or WMO GRIB2 triplets (`0-0-0`, `0-3-1`).
- **Date-Range Temporal Selection**: Filter frames over an explicit `--start-date` / `--end-date` range (ISO 8601 dates/timestamps, `cftime` calendars, `valid_time` mapping when iterating over `lead_time`/`step`, or duration strings like `0h`–`72h`) plus `--step` / `--max-frames`.
- **Multi-parameter multiplots**: Passing multiple parameters (`-p 167 -p air_pressure_at_mean_sea_level`) renders a synchronized multi-panel animation with per-parameter colormaps, units, and non-flickering global color scales.
- **Ensemble / realization grids**: When a single parameter is requested and a realization/ensemble coordinate is present (e.g., MOGREPS-G `realization`, ECMWF AIFS `ensemble_member`), all realizations are automatically arranged in a subplot grid with a shared colorbar.
- **Cartopy map rendering + fast fallback**: Automatic CF `grid_mapping` projection detection (e.g., GOES-R `goes_imager_projection`, `PlateCarree`, rotated pole) with coastlines/borders and an optional `--proj none` fast raw-grid fallback.

---

## Architecture Overview

```mermaid
flowchart LR
    Input["Zarr / Icechunk / Kerchunk / VirtualiZarr"] --> Loader["store.py<br/>Unified Datastore Loader"]
    Loader --> Dataset["xarray.Dataset"]
    Dataset --> Params["params.py<br/>WMO ID, GRIB2 Triplet & CF Name Resolver"]
    Params --> Coords["coords.py<br/>Time & Date-Range, Realization, Extra Dim & BBox Resolver"]
    Coords --> Prep["prep.py<br/>Coarsening, Reduction & Global Color Bounds"]
    Prep --> Render["render.py + projection.py<br/>Cartopy / Matplotlib Panel Renderer"]
    Render --> Gif["gif.py<br/>Streaming Palette Quantization & Pillow GIF Encoder"]
```

---

## User Review Required

> [!IMPORTANT]
> **Python Runtime Pin (`3.12`)**: System `python3` resolves to `3.14.0` via `mise`, while `/usr/bin/python3.12` is also installed. Several binary geospatial/storage dependencies (`cartopy`, `shapely`, `pyproj`, `numcodecs`, `icechunk`) target Python `>=3.12` with `cp312` wheels. The project will set `requires-python = ">=3.12"` and `.python-version` to `3.12` so `uv sync` installs prebuilt wheels reliably without compiling C/Rust extensions from source.

> [!IMPORTANT]
> **Multi-parameter + Ensemble Behavior**: When a dataset has a realization/ensemble dimension and multiple parameters are requested, `ziphy` will raise a clear validation error by default rather than silently dropping members—requiring either `--realization <id>` (select one member) or `--reduce <mean|std|min|max|median>` (aggregate across members). Single-parameter requests automatically render all realizations in a grid.

---

## Proposed Changes

### Project Scaffolding & Configuration
Location: `/home/simon-boardman/projects/ziphy`

#### [NEW] pyproject.toml
Defines the `ziphy` package, CLI entrypoint (`ziphy = "ziphy.cli:app"`), Python `>=3.12`, and dependencies:
- Core data & stores: `xarray`, `zarr>=3.0`, `icechunk>=2.0`, `virtualizarr>=2.0`, `kerchunk`, `fsspec`, `s3fs`, `gcsfs`, `aiohttp`, `h5netcdf`, `netcdf4`, `dask`, `pandas`
- Geospatial & rendering: `matplotlib`, `cartopy`, `pyproj`, `shapely`, `pillow`, `numpy`, `cf-xarray`
- CLI & UX: `typer`, `rich`
- Dev/test: `pytest`, `ruff`, `scipy`

#### [NEW] .python-version
Pinned to `3.12` for consistent `uv` resolution across geospatial binary wheels.

#### [NEW] README.md
Usage examples for `ziphy inspect` and `ziphy render` across local/remote Zarr, Icechunk (branch/tag/snapshot + virtual chunks), Kerchunk JSON/Parquet, date-range filtering, WMO ID & CF parameter lookup, and AIFS/MOGREPS-G/GOES examples.

---

### Unified Datastore Loader

#### [NEW] src/ziphy/store.py
Handles opening datasets uniformly across all supported store types and returning an `xr.Dataset` (plus metadata about the resolved backend):

1. **Direct `xr.Dataset` / Zarr Store / VirtualiZarr `ManifestStore`**:
   - If the Python API receives an already-open `xr.Dataset`, `ManifestStore`, or `zarr.abc.store.Store`, open/wrap directly.
2. **Icechunk Repositories** (`--format icechunk` or auto-detected via `icechunk://` scheme, `.icechunk` hint, or Icechunk repo directory markers such as `refs/` + `snapshots/` + `manifests/`):
   - Local path → `icechunk.local_filesystem_storage(path=...)`
   - `s3://bucket/prefix` → `icechunk.s3_storage(bucket=..., prefix=..., region=..., anonymous=..., from_env=...)`
   - `gs://bucket/prefix` → `icechunk.gcs_storage(bucket=..., prefix=..., from_env=...)`
   - `http(s)://...` → `icechunk.http_storage(url=...)`
   - Supports `--branch` (default `"main"`), `--tag`, `--snapshot`, and optional virtual chunk credentials (`--anon` / `--region`) via `icechunk.Repository.open(...)` + `repo.readonly_session(...).store`.
3. **Virtual Zarr / Kerchunk References** (`--format kerchunk` or `.json`, `.json.zst`, `.parq`, `.parquet` paths/URLs):
   - Opens via `fsspec.implementations.reference.ReferenceFileSystem` (supporting `lazy=True` for Parquet/large refs, `--remote-protocol`, and anonymous remote access `remote_options={"anon": True}` when `--anon` is set) wrapped with `zarr.storage.FsspecStore` (or `engine="kerchunk"` fallback) and `xr.open_dataset(..., engine="zarr", consolidated=False)`.
4. **Standard Zarr (v2 & v3)** (local directories, `.zarr`, `.zip`, `http(s)://`, `s3://`, `gs://`):
   - Passes `storage_options` (e.g., `{"anon": True}` when `--anon` is set) and opens with `xr.open_zarr(..., group=..., consolidated=None)` with clean fallback to `consolidated=False` for Zarr v3 / unconsolidated stores.

---

### WMO ID & CF Parameter Resolution

#### [NEW] src/ziphy/params.py
Resolves user-supplied parameter identifiers (`-p / --param`) to concrete `xr.Dataset` data variables through a deterministic priority chain:

1. **Exact variable name**: Direct match in `ds.data_vars` (e.g., `t2m`, `CMI_C13`, `air_temperature`).
2. **Dataset attribute match (WMO / GRIB IDs)**:
   - Numeric WMO / ecCodes `paramId` (e.g., `167`, `151`, `130`, `228`, `228228`) matched against variable attributes: `GRIB_paramId`, `paramId`, `wmo_id`, `wmo_code`, `grib_param_id`.
   - WMO GRIB2 parameter triplet (Table 4.2 `discipline-category-number`, accepting `-`, `.`, or `:` separators such as `0-0-0`, `0-3-1`, `0-1-8`) matched against `(GRIB_discipline, GRIB_parameterCategory, GRIB_parameterNumber)` or `wmo_triplet` attributes.
3. **Dataset attribute match (CF naming)**:
   - Matches `standard_name` (and `GRIB_cfName`), `GRIB_cfVarName`, `GRIB_shortName`, and `long_name` (case-insensitive), plus `cf_xarray` lookup when unique.
4. **Built-in WMO ↔ CF Meteorological Crosswalk (`METEO_PARAM_REGISTRY`)**:
   - Handles datasets that lack full metadata attributes (e.g., a Zarr store with only `t2m`, `msl`, `u10`, `v10`, `tp`, `z` and no `GRIB_paramId` or `standard_name`, or vice versa).
   - Maps common meteorological parameters across:
     - WMO / ecCodes `paramId` (e.g., `167` ↔ `2t`/`t2m` ↔ `air_temperature` at 2m, `151` ↔ `msl` ↔ `air_pressure_at_mean_sea_level`, `165` ↔ `10u`/`u10` ↔ `eastward_wind`, `166` ↔ `10v`/`v10` ↔ `northward_wind`, `228` / `228228` ↔ `tp` ↔ `precipitation_amount` / `lwe_thickness_of_precipitation_amount`, `129` ↔ `z` ↔ `geopotential`, `156` ↔ `gh` ↔ `geopotential_height`, `130` ↔ `t` ↔ `air_temperature`, `133` ↔ `q` ↔ `specific_humidity`, `157` ↔ `r` ↔ `relative_humidity`, `134` ↔ `sp` ↔ `surface_air_pressure`, `164` ↔ `tcc` ↔ `cloud_area_fraction`, `59` ↔ `cape` ↔ `atmosphere_convective_available_potential_energy`, `34` ↔ `sst` ↔ `sea_surface_temperature`, etc.)
     - WMO GRIB2 triplets (`0-0-0`, `0-3-0`, `0-3-1`, `0-2-2`, `0-2-3`, `0-1-8`, `0-3-5`, `0-1-0`, `0-1-1`, etc.)
   - **Ambiguity & Error Handling**: If multiple dataset variables match (e.g., both `t` on pressure levels and `t2m` at 2m share `standard_name="air_temperature"`), raises an explicit, helpful `ParameterResolutionError` listing the matching variable names, dimensions, and attributes so the user can disambiguate cleanly.
   - **Label Formatting**: Returns a `ResolvedParam(var_name, display_name, standard_name, wmo_id, units)` used for panel titles, colorbars, and `ziphy inspect`.

---

### Coordinate, Date-Range, Dimension & Ensemble Resolution

#### [NEW] src/ziphy/coords.py
Normalizes meteorological conventions across AIFS, MOGREPS-G, GOES, and generic CF datasets:

- **Temporal Dimension & Date-Range Resolution (`resolve_time_dim`, `filter_time_range`)**:
  - Validates user-supplied `--time-dim` or auto-detects when unambiguous from `["valid_time", "time", "t", "lead_time", "step", "forecast_period"]` / `cf_xarray` `T` axis.
  - **Date-Range Filtering (`--start-date` / `--end-date`, plus `--start` / `--end` aliases)**:
    - Accepts ISO 8601 date/time strings (`"2026-12-01"`, `"2026-12-01T06:00"`, `"2026-12-01T12:00:00Z"`) as well as relative duration strings (`"0h"`, `"24h"`, `"3D"`) when iterating over forecast lead-time dimensions.
    - When `--end-date` is a date-only string (e.g., `"2026-12-03"`), handles inclusive end-of-day matching cleanly (or standard xarray/pandas partial-string/timestamp comparison) and normalizes UTC/timezone-naive timestamps to match the dataset's coordinate dtype.
    - Supports `datetime64`, `cftime` calendars, and `timedelta64` (`lead_time`/`step`): if the user specifies ISO dates (`--start-date`/`--end-date`) while iterating over `lead_time`/`step`, resolves `valid_time` (from an existing `valid_time` coordinate or `init_time + lead_time`) and filters the matching `lead_time` indices!
    - Also supports `--step N` (every Nth frame) and `--max-frames N` after date-range filtering.
    - If the resulting range is empty (0 frames), raises a clear error reporting the dataset's actual min/max temporal bounds.
  - Formats readable frame titles: handles `datetime64`, `cftime`, and `timedelta64` (combining with `init_time`/`forecast_reference_time` when available, e.g., `2026-12-05 00:00Z (+12h)`).
- **Realization / Ensemble Dimension Resolution (`resolve_realization_dim`)**:
  - Checks `--realization-dim` or auto-detects from `["realization", "realisation", "ensemble_member", "member", "number", "ens"]` and CF `standard_name == "realization"`.
  - Enforces the multi-parameter vs single-parameter rules:
    - Single parameter + realization dim + no `--realization`/`--reduce` → **`mode="ensemble_grid"`** (plots all realizations, optionally sliced/capped by `--realizations` or `--max-realizations`).
    - Multiple parameters + realization dim + no `--realization`/`--reduce` → raises a clear `ValueError` / `typer.BadParameter` explaining `--realization` or `--reduce`.
    - Multiple parameters (no realization dim, or reduced/selected to one) → **`mode="multi_param"`**.
- **Spatial Dimension & Extra Dimension Resolution**:
  - Identifies spatial axes (`latitude`/`lat`/`y`, `longitude`/`lon`/`x`, plus `cf_xarray` `X`/`Y`).
  - Applies `--sel key=val` and `--isel key=idx` (e.g., `--sel isobaricInhPa=500 --isel init_time=-1`).
  - Squeezes size-1 leftover dimensions automatically; raises an informative error listing available values if any extra non-spatial, non-temporal, non-realization dimension has size > 1.
  - Supports spatial `--bbox lon_min,lat_min,lon_max,lat_max` slicing (handling both `0..360` and `-180..180` longitude conventions and descending latitude grids like ERA5/AIFS).

---

### Spatial Projections, Downsampling & Color Scaling

#### [NEW] src/ziphy/projection.py
- Inspects CF `grid_mapping` variables/attributes on each `DataArray`:
  - `geostationary` (`goes_imager_projection`) → `cartopy.crs.Geostationary(central_longitude=..., satellite_height=..., sweep_axis=...)` (scaling GOES `x`/`y` radian scan angles by `perspective_point_height` automatically when `units == "rad"`).
  - `rotated_latitude_longitude` → `cartopy.crs.RotatedPole(...)`
  - `lambert_conformal_conic` → `cartopy.crs.LambertConformal(...)`
  - Default geographic lat/lon → `cartopy.crs.PlateCarree()`
- Supports explicit `--proj` (`auto`, `platecarree`, `robinson`, `orthographic`, `geostationary`, `none`) and falls back gracefully if Cartopy fails on an exotic CRS.

#### [NEW] src/ziphy/prep.py
- **Lazy Coarsening / Downsampling**: Automatically computes a stride/coarsening factor (`--coarsen` or `--max-pixels`, default e.g. `1000` per axis) before loading chunks so high-res grids (e.g., GOES 5424×5424 or 51-member AIFS) stay fast and memory-safe.
- **Global Color Bounds (`vmin`, `vmax`)**: Computes consistent color limits across sampled frames within the chosen date range (using 2nd–98th percentiles with `--robust`, min/max otherwise, or explicit `--vmin`/`--vmax`) to prevent frame-to-frame color flickering.
- **Meteorological Colormap Defaults**: Sensible defaults keyed by CF `standard_name`, WMO ID, or variable name/units (e.g., `RdBu_r`/`coolwarm` for temperature, `Blues`/`PuBu` for precipitation, `Greys_r` for satellite brightness temp/CMI, `viridis` general).

---

### Rendering & GIF Assembly

#### [NEW] src/ziphy/render.py
- Uses Matplotlib's non-interactive `Agg` backend.
- Auto-computes balanced `(nrows, ncols)` grid layouts (e.g., 18 members → `3×6` or `4×5`, 51 members → `7×8`, 3 params → `1×3`, 4 params → `2×2`), overrideable via `--layout ROWS,COLS`.
- **Ensemble Grid Mode**: One shared colorbar across all member panels, concise per-panel titles (`Member 0`, `Member 1`, ...), figure suptitle showing resolved parameter name (with CF/WMO context & units) and current timestamp.
- **Multi-Parameter Mode**: Independent colorbar and title (resolved name + units) per parameter panel, figure suptitle showing current timestamp.
- Optional coastlines, country borders, lat/lon gridlines, and custom `--dpi` / `--figsize`.

#### [NEW] src/ziphy/gif.py
- Captures each rendered figure buffer into `PIL.Image`, converts/quantizes to `P` mode (`Image.Quantize.MEDIANCUT` / adaptive 256-color palette) immediately per frame so peak RAM remains low even for long animations.
- Writes animated GIF with configurable `--fps` / `--duration-ms`, `--loop`, and `--optimize`.

---

### CLI & Public API

#### [NEW] src/ziphy/cli.py
Provides two `typer` commands:
1. `ziphy inspect <source> [--format ...] [--branch ...] [--group ...] [--anon]`
   Displays a Rich summary table of variables (including **Variable**, **CF `standard_name`**, **WMO / GRIB ID**, **Units**, and **Dimensions**), temporal dimensions with min/max date bounds, realization coordinates, CF grid mappings, and unpinned extra dimensions.
2. `ziphy render <source> -p <param> [-p <param2> ...] -t <time_dim> [--start-date ...] [--end-date ...] -o <output.gif> [options]`
   Accepts raw variable names, CF standard names, WMO/ecCodes IDs, or GRIB2 triplets in `-p / --param`, supports date-range slicing via `--start-date` / `--end-date` (plus `--start` / `--end`, `--step`, `--max-frames`), and shows a progress bar and final file size/frame count summary.

#### [NEW] src/ziphy/__init__.py
Exports clean Python entrypoints: `open_datastore`, `inspect_datastore`, `resolve_params`, `create_gif`, `RenderConfig`.

---

### Verification Plan

#### [NEW] tests/conftest.py, tests/test_store.py, tests/test_params.py, tests/test_coords.py, tests/test_render_gif.py
Automated test suite using `pytest` with synthetic meteorological stores matching real-world schemas:
1. **WMO ID & CF Parameter Resolution (`test_params.py`)**:
   - Resolve by raw variable name (`t2m`), CF `standard_name` (`air_temperature`, `air_pressure_at_mean_sea_level`), WMO/ecCodes numeric ID (`167`, `151`, `228`), and WMO GRIB2 triplet (`0-0-0`, `0-3-1`).
   - Verify attribute-driven lookup (dataset with arbitrary var names `var_a` having `GRIB_paramId=167` or `standard_name="air_pressure_at_mean_sea_level"`).
   - Verify registry crosswalk fallback (dataset with `t2m`/`msl` and no metadata attributes, addressed via `167` or `air_pressure_at_mean_sea_level`).
   - Verify clear ambiguity error when multiple vars share a CF `standard_name` (e.g., `t` and `t2m`).
2. **Date-Range Filtering (`test_coords.py` & `test_render_gif.py`)**:
   - Filter `datetime64` axis with `--start-date` and `--end-date` (open-ended start-only, end-only, bounded date/timestamp range) and verify exact `n_frames` in output GIF.
   - Filter `lead_time` (`timedelta64`) axis using both duration bounds (`0h` to `24h`) and ISO `valid_time` date bounds (`--start-date` / `--end-date` resolved via `init_time + lead_time`).
   - Verify empty date-range raises a clear error showing the dataset's available temporal bounds.
3. **Standard Zarr v2 & v3**: Multi-parameter dataset (`t2m`, `msl`, `tp`) specified via mixed WMO ID + CF name + var name across `time` → verify multiplot GIF output (`is_animated == True`, exact `n_frames`, non-empty dimensions).
4. **AIFS-like Ensemble Forecast (Zarr v3)**: Dimensions `(init_time, lead_time, ensemble_member[10], latitude, longitude)` →
   - Verify single param auto-plots all 10 realizations in grid.
   - Verify multi-param without `--realization`/`--reduce` raises clear error.
   - Verify multi-param with `--realization 0` and `--reduce mean` both produce valid GIFs.
5. **MOGREPS-G-like Ensemble Forecast**: Dimensions `(time, realization[18], latitude, longitude)` → verify 18-panel realization GIF.
6. **GOES-like Geostationary Grid**: Dimensions `(t, y, x)` with `goes_imager_projection` CF attributes (`units="rad"`, `perspective_point_height`) → verify Cartopy `Geostationary` projection renders and `--proj none` fallback works.
7. **Icechunk Repository**: Create a real local `icechunk.Repository`, commit Zarr data on `main` and a secondary branch/tag, and render GIFs via `ziphy` from both branch and tag.
8. **Virtual Zarr / Kerchunk Reference JSON**: Generate a real NetCDF4/HDF5 file, index it with `kerchunk.hdf.SingleHdf5ToZarr` into a `.json` reference file, and render a GIF directly from the Kerchunk reference file.
9. **CLI Smoke Tests**: Run `ziphy inspect` and `ziphy render` (with `--start-date`, `--end-date`, WMO IDs, CF names) via `typer.testing.CliRunner` and subprocess entrypoint.

### Automated Test Commands
After implementation:
```bash
cd /home/simon-boardman/projects/ziphy
uv sync
uv run pytest -v
uv run ruff check src tests
```

### Manual Verification
- Inspect a generated GIF (or optionally test against a small slice of a public meteorological Zarr/Icechunk dataset) to verify visual clarity, map coastlines alignment, colorbar legibility, and smooth frame timing.
