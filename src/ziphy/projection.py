"""CF grid_mapping detection and Cartopy CRS builder with raw-grid fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import cartopy.crs as ccrs
import numpy as np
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
    gm_name = da.attrs.get("grid_mapping")
    if isinstance(gm_name, str):
        gm_name = gm_name.split(":")[0].strip()
        if gm_name in ds.variables:
            return dict(ds.variables[gm_name].attrs)
    for candidate in ("goes_imager_projection", "crs", "grid_mapping", "rotated_pole"):
        if candidate in ds.variables:
            attrs = dict(ds.variables[candidate].attrs)
            if "grid_mapping_name" in attrs:
                return attrs
    return None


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
        return ccrs.PlateCarree(), 1.0, "PlateCarree"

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

    if gm_name == "lambert_conformal_conic":
        std_parallels = attrs.get("standard_parallel", (33.0, 45.0))
        if isinstance(std_parallels, (int, float)):
            std_parallels = (float(std_parallels),)
        else:
            std_parallels = tuple(float(p) for p in std_parallels)
        crs = ccrs.LambertConformal(
            central_longitude=float(attrs.get("longitude_of_central_meridian", 0.0)),
            central_latitude=float(attrs.get("latitude_of_projection_origin", 0.0)),
            standard_parallels=std_parallels,
        )
        return crs, 1.0, "LambertConformal"

    return ccrs.PlateCarree(), 1.0, "PlateCarree"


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
    except Exception:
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
