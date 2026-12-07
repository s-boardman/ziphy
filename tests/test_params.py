"""Tests for WMO ID, GRIB2 triplet, and CF standard_name parameter resolution."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from ziphy.params import ParameterResolutionError, resolve_param, resolve_params


def test_resolve_by_raw_wmo_id_triplet_and_cf_name(surface_dataset: xr.Dataset) -> None:
    assert resolve_param(surface_dataset, "t2m").var_name == "t2m"
    assert resolve_param(surface_dataset, "167").var_name == "t2m"
    assert resolve_param(surface_dataset, "air_temperature").var_name == "t2m"
    assert resolve_param(surface_dataset, "151").var_name == "msl"
    assert resolve_param(surface_dataset, "air_pressure_at_mean_sea_level").var_name == "msl"
    assert resolve_param(surface_dataset, "0-1-8").var_name == "tp"
    assert resolve_param(surface_dataset, "0.1.8").var_name == "tp"
    assert resolve_param(surface_dataset, "precipitation_amount").var_name == "tp"


def test_resolve_via_registry_crosswalk_without_attrs(aifs_ensemble_dataset: xr.Dataset) -> None:
    # t2m in aifs_ensemble_dataset intentionally has no standard_name or GRIB_paramId attrs
    resolved_by_wmo = resolve_param(aifs_ensemble_dataset, "167")
    assert resolved_by_wmo.var_name == "t2m"
    assert resolved_by_wmo.wmo_id == "167"

    resolved_by_cf = resolve_param(aifs_ensemble_dataset, "air_temperature")
    assert resolved_by_cf.var_name == "t2m"

    resolved_z = resolve_param(aifs_ensemble_dataset, "129")
    assert resolved_z.var_name == "z"


def test_resolve_ambiguous_cf_name_raises() -> None:
    attrs = {"standard_name": "air_temperature"}
    ds = xr.Dataset(
        {
            "t": (("time", "lat", "lon"), np.zeros((2, 3, 3)), attrs),
            "t2m": (("time", "lat", "lon"), np.zeros((2, 3, 3)), attrs),
        }
    )
    with pytest.raises(ParameterResolutionError, match="multiple variables"):
        resolve_param(ds, "air_temperature")


def test_resolve_wmo_id_disambiguates_via_short_name_attr() -> None:
    ds = xr.Dataset(
        {
            "temperature_2m": (
                ("time", "lat", "lon"),
                np.zeros((2, 3, 3)),
                {"standard_name": "air_temperature", "short_name": "2t"},
            ),
            "temperature_850hpa": (
                ("time", "lat", "lon"),
                np.zeros((2, 3, 3)),
                {"standard_name": "air_temperature", "short_name": "t"},
            ),
        }
    )
    assert resolve_param(ds, "167").var_name == "temperature_2m"
    assert resolve_param(ds, "130").var_name == "temperature_850hpa"
    assert resolve_param(ds, "2t").var_name == "temperature_2m"


def test_resolve_params_rejects_duplicate_resolved_var(surface_dataset: xr.Dataset) -> None:
    with pytest.raises(ParameterResolutionError, match="already selected"):
        resolve_params(surface_dataset, ["t2m", "167"])


def test_resolve_unknown_param_raises_helpful_error(surface_dataset: xr.Dataset) -> None:
    with pytest.raises(ParameterResolutionError, match="Available variables"):
        resolve_param(surface_dataset, "nonexistent_999")


def _pressure_level_dataset() -> xr.Dataset:
    """Pressure-level fields with CF names only (as in a Firecube MOGREPS-G store)."""
    import numpy as np

    dims = ("pressure", "latitude", "longitude")
    data = np.zeros((2, 2, 2), "float32")
    return xr.Dataset(
        {
            "temperature": (dims, data, {"standard_name": "air_temperature", "units": "K"}),
            "wind_speed": (dims, data, {"standard_name": "wind_speed", "units": "m s-1"}),
        },
        coords={"pressure": [85000.0, 50000.0], "latitude": [0.0, 1.0], "longitude": [0.0, 1.0]},
    )


def test_cf_name_alone_does_not_invent_level_specific_label_or_id() -> None:
    """`wind_speed` on pressure levels is not "10m Wind Speed [WMO 207]"."""
    from ziphy.params import describe_var_metadata

    meta = describe_var_metadata(_pressure_level_dataset(), "wind_speed")
    assert meta["wmo_id"] is None
    assert "10m" not in meta["display_name"]


def test_registry_label_kept_when_matched_by_id_attribute() -> None:
    from ziphy.params import describe_var_metadata

    ds = _pressure_level_dataset()
    ds["wind_speed"].attrs["GRIB_paramId"] = 207
    meta = describe_var_metadata(ds, "wind_speed")
    assert meta["wmo_id"] == "207"
    assert meta["display_name"] == "10m Wind Speed"


def test_wmo_id_matched_only_by_cf_name_is_flagged() -> None:
    """`-p 167` (2 m temperature) resolving to pressure-level temperature must say so."""
    resolved = resolve_param(_pressure_level_dataset(), "167")
    assert resolved.var_name == "temperature"
    assert "level not verified" in resolved.match_reason


def test_float_wmo_id_attribute_matches_integer_query() -> None:
    """IDs written as floats (e.g. GRIB_paramId=167.0 after a NetCDF round trip) must match."""
    import numpy as np
    from ziphy.params import describe_var_metadata

    ds = xr.Dataset(
        {
            "a": (("y", "x"), np.zeros((2, 2)), {"GRIB_paramId": np.float64(167.0)}),
            "b": (("y", "x"), np.zeros((2, 2)), {"GRIB_paramId": np.float64(151.0)}),
        }
    )
    assert resolve_param(ds, "167").var_name == "a"
    assert describe_var_metadata(ds, "a")["wmo_id"] == "167"


_UNIFORM_SEQUENTIAL = {"viridis", "plasma", "inferno", "magma", "cividis"}


@pytest.mark.parametrize("param_id", ["167", "130", "168", "34", "129", "156"])
def test_unsigned_quantities_default_to_perceptually_uniform_colourmaps(param_id: str) -> None:
    """Temperature and height have no meaningful midpoint: no diverging/rainbow default."""
    from ziphy.params import METEO_PARAM_REGISTRY

    (entry,) = (e for e in METEO_PARAM_REGISTRY if param_id in e.param_ids)
    assert entry.default_cmap in _UNIFORM_SEQUENTIAL
