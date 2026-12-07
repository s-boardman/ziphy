"""Tests for CF grid-mapping detection and Cartopy CRS construction."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from ziphy.projection import resolve_projection


def _projected_dataset(
    gm_attrs: dict | None,
    *,
    gm_name: str = "crs",
    link: bool = True,
    as_coord: bool = False,
) -> xr.Dataset:
    """A 2D field on metre x/y coordinates with an optional CF grid-mapping variable."""
    x = np.linspace(-2.0e5, 2.0e5, 8)
    y = np.linspace(-1.5e5, 1.5e5, 6)
    attrs = {"units": "K"}
    if gm_attrs is not None and link:
        attrs["grid_mapping"] = gm_name
    ds = xr.Dataset(
        {"t": (("y", "x"), np.zeros((6, 8), "float32"), attrs)},
        coords={
            "x": ("x", x, {"units": "m", "standard_name": "projection_x_coordinate"}),
            "y": ("y", y, {"units": "m", "standard_name": "projection_y_coordinate"}),
        },
    )
    if gm_attrs is not None:
        gm = xr.DataArray(np.int32(0), attrs=gm_attrs)
        ds = ds.assign_coords({gm_name: gm}) if as_coord else ds.assign({gm_name: gm})
    return ds


def _proj_params(spec) -> dict:
    return spec.data_crs.to_dict()


UKV_LAEA = {
    "grid_mapping_name": "lambert_azimuthal_equal_area",
    "longitude_of_projection_origin": -2.5,
    "latitude_of_projection_origin": 54.9,
    "false_easting": 0.0,
    "false_northing": 0.0,
    "semi_major_axis": 6378137.0,
    "inverse_flattening": 298.257222101,
}

OSGB = {
    "grid_mapping_name": "transverse_mercator",
    "longitude_of_central_meridian": -2.0,
    "latitude_of_projection_origin": 49.0,
    "scale_factor_at_central_meridian": 0.9996012717,
    "false_easting": 400000.0,
    "false_northing": -100000.0,
    "semi_major_axis": 6377563.396,
    "semi_minor_axis": 6356256.909,
}

HRRR_LCC = {
    "grid_mapping_name": "lambert_conformal_conic",
    "latitude_of_projection_origin": 38.5,
    "longitude_of_central_meridian": -97.5,
    "standard_parallel": [38.5, 38.5],
    "false_easting": 0.0,
    "false_northing": 0.0,
    "semi_major_axis": 6371229.0,
    "semi_minor_axis": 6371229.0,
}


def test_lambert_azimuthal_equal_area_uses_cf_projection() -> None:
    ds = _projected_dataset(UKV_LAEA)
    spec = resolve_projection(ds, ds.t, "y", "x")
    assert spec.use_cartopy
    assert _proj_params(spec)["proj"] == "laea"
    assert _proj_params(spec)["lat_0"] == pytest.approx(54.9)


def test_transverse_mercator_keeps_false_easting() -> None:
    ds = _projected_dataset(OSGB)
    spec = resolve_projection(ds, ds.t, "y", "x")
    params = _proj_params(spec)
    assert params["proj"] == "tmerc"
    assert params["x_0"] == pytest.approx(400000.0)
    assert params["y_0"] == pytest.approx(-100000.0)


def test_lambert_conformal_keeps_false_easting() -> None:
    ds = _projected_dataset({**HRRR_LCC, "false_easting": 250000.0})
    spec = resolve_projection(ds, ds.t, "y", "x")
    params = _proj_params(spec)
    assert params["proj"] == "lcc"
    assert params["x_0"] == pytest.approx(250000.0)


def test_spatial_ref_coordinate_without_grid_mapping_attr_is_found() -> None:
    """dynamical.org / rioxarray stores put the CRS in a `spatial_ref` coordinate and do not
    set `grid_mapping` on variables (e.g. the HRRR virtual Icechunk store)."""
    ds = _projected_dataset(HRRR_LCC, gm_name="spatial_ref", link=False, as_coord=True)
    spec = resolve_projection(ds, ds.t, "y", "x")
    assert spec.use_cartopy
    assert _proj_params(spec)["proj"] == "lcc"
    assert _proj_params(spec)["lon_0"] == pytest.approx(-97.5)


def test_projected_coordinates_without_crs_fall_back_to_raw_grid() -> None:
    """Metre coordinates must never be drawn as if they were degrees."""
    ds = _projected_dataset(None)
    with pytest.warns(UserWarning, match="raw grid"):
        spec = resolve_projection(ds, ds.t, "y", "x")
    assert not spec.use_cartopy


def test_unbuildable_grid_mapping_falls_back_with_warning() -> None:
    ds = _projected_dataset({"grid_mapping_name": "not_a_real_projection"})
    with pytest.warns(UserWarning, match="raw grid"):
        spec = resolve_projection(ds, ds.t, "y", "x")
    assert not spec.use_cartopy


def test_kilometre_coordinates_are_scaled_to_metres() -> None:
    ds = _projected_dataset(UKV_LAEA)
    ds = ds.assign_coords(
        x=("x", ds.x.values / 1000.0, {"units": "km"}),
        y=("y", ds.y.values / 1000.0, {"units": "km"}),
    )
    spec = resolve_projection(ds, ds.t, "y", "x")
    assert spec.coord_scale == pytest.approx(1000.0)


def test_lat_lon_grid_without_mapping_is_still_platecarree(surface_dataset: xr.Dataset) -> None:
    da = surface_dataset["t2m"]
    spec = resolve_projection(surface_dataset, da, "latitude", "longitude")
    assert spec.use_cartopy
    assert spec.label == "PlateCarree"


def test_render_laea_gif(tmp_path) -> None:
    """End-to-end: a projected grid renders with Cartopy without error."""
    import pandas as pd
    from ziphy.render import RenderConfig, create_gif

    base = _projected_dataset(UKV_LAEA)
    ds = xr.concat([base, base], dim="time").assign_coords(
        time=pd.date_range("2026-01-01", periods=2, freq="h")
    )
    res = create_gif(
        ds, RenderConfig(params=["t"], output=tmp_path / "laea.gif", time_dim="time", dpi=40)
    )
    assert res.n_frames == 2
