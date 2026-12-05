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
