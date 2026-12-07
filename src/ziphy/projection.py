"""CF grid_mapping detection and Cartopy CRS builder with raw-grid fallback."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Literal

import cartopy.crs as ccrs
import numpy as np
import pyproj
import xarray as xr

ProjectionChoice = Literal[
    "auto",
    "platecarree",
    "robinson",
    "orthographic",
    "geostationary",
    "none",
]


@dataclass(frozen=True)
class ProjectionSpec:
    """Resolved data/map Cartopy projections and optional coordinate unit scaling."""

    use_cartopy: bool
    data_crs: Any | None
    map_crs: Any | None
    coord_scale: float = 1.0
    label: str = "PlateCarree"


def _find_grid_mapping_attrs(ds: xr.Dataset, da: xr.DataArray) -> dict[str, Any] | None:
    gm_name = da.attrs.get("grid_mapping") or da.encoding.get("grid_mapping")
    if isinstance(gm_name, str):
        gm_name = gm_name.split(":")[0].strip()
        if gm_name in ds.variables:
            return dict(ds.variables[gm_name].attrs)
    # `spatial_ref` is the rioxarray/GDAL convention (used by e.g. dynamical.org stores),
    # which does not set `grid_mapping` on the data variables.
    for candidate in (
        "goes_imager_projection",
        "crs",
        "grid_mapping",
        "rotated_pole",
        "spatial_ref",
    ):
        if candidate in ds.variables:
            attrs = dict(ds.variables[candidate].attrs)
            if "grid_mapping_name" in attrs:
                return attrs
    for var in ds.variables.values():
        if "grid_mapping_name" in var.attrs:
            return dict(var.attrs)
    return None


_KM_UNITS = {"km", "kilometre", "kilometres", "kilometer", "kilometers"}


def _plain_attrs(attrs: dict[str, Any]) -> dict[str, Any]:
    """Convert numpy scalars/arrays (e.g. float32 standard_parallel) to plain Python values."""
    out: dict[str, Any] = {}
    for key, val in attrs.items():
        if isinstance(val, np.ndarray):
            val = val.tolist()
        elif isinstance(val, np.generic):
            val = val.item()
        out[key] = val
    return out


def _coords_look_like_degrees(da: xr.DataArray, y_dim: str, x_dim: str) -> bool:
    """True unless the x/y coordinates are clearly projected (metres/km) rather than degrees."""
    for dim, limit in ((x_dim, 360.0), (y_dim, 90.0)):
        if dim not in da.coords:
            continue
        units = str(da.coords[dim].attrs.get("units", "")).lower()
        if "degree" in units:
            continue
        if units in {"m", "metre", "metres", "meter", "meters"} | _KM_UNITS:
            return False
        values = np.asarray(da.coords[dim].values, dtype=np.float64)
        if values.size and float(np.nanmax(np.abs(values))) > limit:
            return False
    return True


def _build_geostationary_crs(attrs: dict[str, Any]) -> tuple[ccrs.CRS, float]:
    lon_0 = float(attrs.get("longitude_of_projection_origin", -75.0))
    height = float(attrs.get("perspective_point_height", 35786023.0))
    sweep = str(attrs.get("sweep_angle_axis", "x"))
    globe = ccrs.Globe(
        semimajor_axis=float(attrs.get("semi_major_axis", 6378137.0)),
        semiminor_axis=float(attrs.get("semi_minor_axis", 6356752.31414)),
    )
    crs = ccrs.Geostationary(
        central_longitude=lon_0,
        satellite_height=height,
        sweep_axis=sweep,
        globe=globe,
    )
    return crs, height


def _build_data_crs(
    ds: xr.Dataset,
    da: xr.DataArray,
    y_dim: str,
    x_dim: str,
) -> tuple[ccrs.CRS, float, str]:
    attrs = _find_grid_mapping_attrs(ds, da)
    if not attrs:
        if _coords_look_like_degrees(da, y_dim, x_dim):
            return ccrs.PlateCarree(), 1.0, "PlateCarree"
        raise ValueError("x/y coordinates are projected but no CF grid mapping was found")

    gm_name = str(attrs.get("grid_mapping_name", "")).lower()
    if gm_name == "geostationary":
        crs, sat_height = _build_geostationary_crs(attrs)
        # GOES-R ABI x/y scan coordinates are often in radians (values ~ -0.15..0.15)
        scale = 1.0
        if x_dim in da.coords:
            x_units = str(da.coords[x_dim].attrs.get("units", "")).lower()
            x_max = float(np.nanmax(np.abs(da.coords[x_dim].values)))
            if x_units in {"rad", "radian", "radians"} or x_max < 1.0:
                scale = sat_height
        return crs, scale, "Geostationary"

    if gm_name == "rotated_latitude_longitude":
        crs = ccrs.RotatedPole(
            pole_longitude=float(attrs.get("grid_north_pole_longitude", 0.0)),
            pole_latitude=float(attrs.get("grid_north_pole_latitude", 90.0)),
            central_rotated_longitude=float(attrs.get("north_pole_grid_longitude", 0.0)),
        )
        return crs, 1.0, "RotatedPole"

    if gm_name == "latitude_longitude":
        return ccrs.PlateCarree(), 1.0, "PlateCarree"

    # Any other CF grid mapping (Lambert conformal, Lambert azimuthal equal-area, transverse
    # Mercator, polar stereographic, ...): let pyproj interpret the full CF attributes,
    # including false easting/northing and the earth shape.
    crs = ccrs.Projection(pyproj.CRS.from_cf(_plain_attrs(attrs)))
    x_units = str(da.coords[x_dim].attrs.get("units", "")).lower() if x_dim in da.coords else ""
    scale = 1000.0 if x_units in _KM_UNITS else 1.0
    if crs.bounds is None:
        # A custom CF projection has no published area of use; Cartopy needs a domain to
        # draw on, and the data's own extent is the natural one.
        crs.bounds = _grid_extent(da, y_dim, x_dim, scale)
    return crs, scale, gm_name or "CF projection"


def _grid_extent(
    da: xr.DataArray, y_dim: str, x_dim: str, scale: float
) -> tuple[float, float, float, float]:
    """(x0, x1, y0, y1) of the grid cell edges, in projection units."""
    edges = []
    for dim in (x_dim, y_dim):
        vals = np.asarray(da.coords[dim].values, dtype=np.float64) * scale
        half = abs(vals[1] - vals[0]) / 2.0 if vals.size > 1 else 0.5
        edges.extend([float(np.nanmin(vals)) - half, float(np.nanmax(vals)) + half])
    return edges[0], edges[1], edges[2], edges[3]


def resolve_projection(
    ds: xr.Dataset,
    da: xr.DataArray,
    y_dim: str,
    x_dim: str,
    choice: ProjectionChoice = "auto",
) -> ProjectionSpec:
    """Resolve Cartopy data/map projections for a variable, or raw-grid fallback."""
    if choice == "none":
        return ProjectionSpec(
            use_cartopy=False,
            data_crs=None,
            map_crs=None,
            coord_scale=1.0,
            label="RawGrid",
        )

    try:
        data_crs, coord_scale, detected_label = _build_data_crs(ds, da, y_dim, x_dim)
        if choice == "auto":
            return ProjectionSpec(
                use_cartopy=True,
                data_crs=data_crs,
                map_crs=data_crs,
                coord_scale=coord_scale,
                label=detected_label,
            )
        if choice == "platecarree":
            return ProjectionSpec(
                use_cartopy=True,
                data_crs=data_crs,
                map_crs=ccrs.PlateCarree(),
                coord_scale=coord_scale,
                label="PlateCarree",
            )
        if choice == "robinson":
            return ProjectionSpec(
                use_cartopy=True,
                data_crs=data_crs,
                map_crs=ccrs.Robinson(),
                coord_scale=coord_scale,
                label="Robinson",
            )
        if choice == "orthographic":
            return ProjectionSpec(
                use_cartopy=True,
                data_crs=data_crs,
                map_crs=ccrs.Orthographic(),
                coord_scale=coord_scale,
                label="Orthographic",
            )
        if choice == "geostationary":
            map_crs = data_crs if detected_label == "Geostationary" else ccrs.Geostationary()
            return ProjectionSpec(
                use_cartopy=True,
                data_crs=data_crs,
                map_crs=map_crs,
                coord_scale=coord_scale,
                label="Geostationary",
            )
    except Exception as exc:
        warnings.warn(
            f"Could not build a map projection for '{da.name}' ({exc}); "
            "drawing the raw grid instead.",
            UserWarning,
            stacklevel=2,
        )
        return ProjectionSpec(
            use_cartopy=False,
            data_crs=None,
            map_crs=None,
            coord_scale=1.0,
            label="RawGrid (fallback)",
        )

    return ProjectionSpec(
        use_cartopy=False,
        data_crs=None,
        map_crs=None,
        coord_scale=1.0,
        label="RawGrid",
    )
