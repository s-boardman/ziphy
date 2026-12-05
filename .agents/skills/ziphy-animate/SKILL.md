---
name: ziphy-animate
description: >-
  Animate meteorological Zarr, Icechunk, and virtual Zarr (Kerchunk/VirtualiZarr)
  datastores (e.g., AIFS, MOGREPS-G, GOES) into GIFs using the ziphy CLI. Use
  whenever the user asks to inspect a weather datastore or generate an animated
  forecast/satellite GIF over a date range, across multiple parameters, or across
  ensemble realizations.
---

# `ziphy` Meteorological GIF Workflow

Use `ziphy` (via `uv run ziphy` from the repository root) to inspect meteorological datastores and render animated GIFs over temporal dimensions, date ranges, multi-parameter subplots, and ensemble realizations.

## Step 1: Inspect the Datastore First

Always inspect an unfamiliar store before rendering to verify variable names, WMO/CF identifiers, temporal dimension names and bounds, realization dimensions, and unpinned extra dimensions (such as `init_time` or `pressure_level`):

```bash
uv run ziphy inspect <source> [--format auto|zarr|icechunk|kerchunk] [--branch main] [--anon]
```

## Step 2: Choose Parameters, Time Range, and Ensemble Mode

1. **Parameters (`-p / --param`)**:
   - Pass variable names (`t2m`), CF `standard_name`s (`air_temperature`), WMO/ecCodes `paramId`s (`167`, `151`), or WMO GRIB2 triplets (`0-0-0`, `0-3-1`).
   - See [WMO & CF Parameter Reference](./references/wmo-cf-parameters.md) for the built-in crosswalk.
2. **Temporal Dimension & Date Range (`-t`, `--start-date`, `--end-date`)**:
   - Specify `-t <time_dim>` when multiple temporal axes exist (e.g., `-t lead_time` vs `init_time`).
   - Filter with `--start-date` and `--end-date` using ISO 8601 dates/timestamps (`2026-12-01`, `2026-12-01T12:00`) or lead-time durations (`0h`, `48h`). Date-only `--end-date` values are inclusive of the full day.
   - When `-t lead_time` is paired with ISO dates, pin `init_time` (e.g., `--isel init_time=-1`) so `ziphy` maps `init_time + lead_time` to `valid_time`.
3. **Ensemble / Realization Handling**:
   - **Single parameter** with a realization/ensemble coordinate (`realization`, `ensemble_member`, `number`) automatically plots **all realizations** in a grid with a shared colorbar. Use `--max-realizations` or `--realizations 0,1,2,3` to subset large ensembles (e.g., 51-member AIFS).
   - **Multiple parameters** (`-p var1 -p var2`) on an ensemble dataset require either `--realization <id>` or `--reduce <mean|std|min|max|median>`.
4. **Pin Extra Dimensions & Large Grids**:
   - Pin any extra dimension of size > 1 with `--sel dim=value` or `--isel dim=index` (e.g., `--sel pressure_level=500`).
   - Crop large domains with `--bbox lon_min,lat_min,lon_max,lat_max`, adjust `--max-pixels` / `--coarsen` for high-resolution satellite grids (e.g., GOES ABI), or use `--proj none` for fast raw-grid rendering without Cartopy coastlines.

## Common Recipes

### Single parameter across all ensemble realizations (MOGREPS-G / AIFS)
```bash
uv run ziphy render /path/to/aifs.icechunk \
  -p 167 -t lead_time --isel init_time=-1 \
  --start-date 2026-12-05T00:00 --end-date 2026-12-07T00:00 \
  -o aifs_t2m_ens.gif
```

### Multi-parameter multiplot with WMO IDs and CF names
```bash
uv run ziphy render /path/to/surface.zarr \
  -p air_temperature -p 151 -p 0-1-8 \
  -t time --start-date 2026-12-01 --end-date 2026-12-03 \
  --robust -o surface_multi.gif
```

### GOES geostationary imagery (virtual Kerchunk or Zarr)
```bash
uv run ziphy render /path/to/goes_refs.json \
  -p toa_brightness_temperature -t t --max-pixels 800 \
  --proj geostationary -o goes_ir.gif
```

## Step 3: Verify Output

After rendering, verify the output GIF exists and check its frame count and dimensions:

```bash
uv run python -c "
from PIL import Image
with Image.open('out.gif') as im:
    print(im.format, im.size, 'animated=', getattr(im, 'is_animated', False), 'frames=', im.n_frames)
"
```
