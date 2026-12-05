# CLI Reference

`ziphy` provides two primary subcommands: `inspect` and `render`.

## `ziphy inspect`

Inspect variables, CF `standard_name`s, WMO IDs, temporal dimension bounds, and realization coordinates before rendering:

```bash
ziphy inspect <source> [OPTIONS]
```

Common options:

- `-f, --format [auto|zarr|icechunk|kerchunk]`
- `-g, --group <group>` — Zarr group path
- `--branch <name>` / `--tag <tag>` / `--snapshot-id <id>` — Icechunk version selectors
- `--anon` — anonymous cloud storage access (S3/GCS)
- `--region <region>` — cloud region
- `--remote-protocol <proto>` — remote protocol for Kerchunk reference stores

## `ziphy render`

Render an animated GIF iterating over a temporal dimension:

```bash
ziphy render <source> -p <param> [-p <param2> ...] [OPTIONS] -o output.gif
```

Key options:

- `-p, --param TEXT` (repeatable): Variable name, CF `standard_name`, WMO `paramId` (`167`), or GRIB2 triplet (`0-0-0`).
- `-t, --time-dim TEXT`: Temporal dimension to animate over (auto-detected if unambiguous).
- `--start-date, --start TEXT` / `--end-date, --end TEXT`: Date/time range (ISO 8601 or duration bounds like `0h`–`48h`).
- `--step INT` / `--max-frames INT`: Frame stride and cap.
- `-r, --realization TEXT` / `--realizations TEXT` / `--max-realizations INT` / `--reduce [mean|std|min|max|median]`: Realization controls.
- `--sel dim=val` / `--isel dim=idx`: Pin extra dimensions (e.g., `--sel pressure_level=500 --isel init_time=-1`).
- `--bbox lon_min,lat_min,lon_max,lat_max`: Spatial bounding box crop.
- `--proj [auto|platecarree|robinson|orthographic|geostationary|none]`: Cartopy projection or raw-grid fallback.
- `--cmap` / `--cmaps` / `--vmin` / `--vmax` / `--robust`: Colormap and scaling options.
- `--fps` / `--duration-ms` / `--dpi` / `--figsize` / `--layout`: Animation timing and figure styling.
