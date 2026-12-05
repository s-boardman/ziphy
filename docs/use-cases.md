# Use Cases

Example `ziphy` workflows for common public cloud datasets.

## ARCO ERA5 on Google Cloud (`gs://gcp-public-data-arco-era5`)

### 1) Inspect the store first

Use this to confirm which variables, temporal dimensions, and auxiliary dimensions are present before you try to render. It helps you pick valid `-p` values and decide whether you need selectors like `--sel level=...`.

```bash
uv run ziphy inspect gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3 --anon
```

### 2) Render 2m temperature over a date range

This creates a near-surface temperature animation (`paramId 167`) over Europe for a two-day window. The bounding box focuses the map on a regional domain, and `--robust` stabilizes color scaling when outliers are present.

```bash
uv run ziphy render gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3 \
  --anon \
  -p 167 \
  -t time \
  --start-date 2026-01-01 \
  --end-date 2026-01-02 \
  --bbox -12,35,6,61 \
  --robust \
  -o era5_europe_t2m.gif
```

### 3) Render a multi-parameter panel (temperature + U/V wind)

This builds a synchronized multiplot combining temperature with zonal/meridional wind (`131`/`132`) at 850 hPa. Use this pattern when you want to compare related fields at the same timestamps in one GIF.

```bash
uv run ziphy render gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3 \
  --anon \
  -p air_temperature \
  -p 131 \
  -p 132 \
  -t time \
  --start-date 2026-01-01T00:00 \
  --end-date 2026-01-01T12:00 \
  --sel level=850 \
  --layout 2x2 \
  -o era5_850hpa_temp_wind.gif
```

## Dynamical datasets via STAC + Icechunk

### 1) Inspect a Dynamical dataset

Run this first to discover the actual ensemble coordinate name (for example `realization`, `number`, or `ensemble_member`), temporal axes (`lead_time`, `init_time`), and the parameter identifiers available in that specific dataset.

```bash
uv run ziphy inspect https://dynamical-noaa-gefs.s3.us-west-2.amazonaws.com/noaa-gefs-forecast-35-day/v0.2.0.icechunk --format icechunk
```

### 2) Render one realization from an ensemble forecast

This targets a single member (`--realization 0`) to produce a quick, lightweight forecast animation. Pinning `init_time` to the latest cycle with `--isel init_time=-1` makes the lead-time range (`0h` to `48h`) unambiguous.

```bash
uv run ziphy render https://dynamical-noaa-gefs.s3.us-west-2.amazonaws.com/noaa-gefs-forecast-35-day/v0.2.0.icechunk \
  --format icechunk \
  -p 167 \
  -t lead_time \
  --isel init_time=-1 \
  --start-date 0h \
  --end-date 48h \
  --realization 0 \
  -o gefs_member0_t2m.gif
```

### 3) Render all realizations (limited) for one parameter

This generates an ensemble grid animation for one parameter while capping the number of members (`--max-realizations 12`) to keep runtime and output size manageable. It’s useful for quickly assessing spread and member-to-member variability.

```bash
uv run ziphy render https://dynamical-noaa-gefs.s3.us-west-2.amazonaws.com/noaa-gefs-forecast-35-day/v0.2.0.icechunk \
  --format icechunk \
  -p 167 \
  -t lead_time \
  --isel init_time=-1 \
  --start-date 0h \
  --end-date 72h \
  --max-realizations 12 \
  -o gefs_t2m_12_members.gif
```
