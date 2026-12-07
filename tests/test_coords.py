"""Tests for temporal date-range filtering, realization rules, extra dims, and bbox."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ziphy.coords import (
    CoordinateResolutionError,
    SelectionSpec,
    filter_time_range,
    prepare_selection,
)


def test_date_range_filtering_datetime_inclusive_end_day(surface_dataset: xr.Dataset) -> None:
    # surface_dataset spans 2026-12-01 00:00 .. 2026-12-03 12:00 (12h steps -> 6 frames)
    idx = filter_time_range(
        surface_dataset,
        time_dim="time",
        start_date="2026-12-02",
        end_date="2026-12-02",
    )
    # Inclusive end-of-day for 2026-12-02 includes 00:00 and 12:00
    assert idx.tolist() == [2, 3]


def test_date_range_filtering_lead_time_duration_and_iso_valid_time(
    aifs_ensemble_dataset: xr.Dataset,
) -> None:
    # Duration bounds on lead_time (0h, 6h, 12h, 18h, 24h)
    idx_dur = filter_time_range(
        aifs_ensemble_dataset,
        time_dim="lead_time",
        start_date="6h",
        end_date="18h",
    )
    assert idx_dur.tolist() == [1, 2, 3]

    # ISO calendar dates mapped via pinned init_time (2026-12-04T00:00) + lead_time
    pinned = aifs_ensemble_dataset.isel(init_time=0)
    idx_iso = filter_time_range(
        pinned,
        time_dim="lead_time",
        start_date="2026-12-04T12:00",
        end_date="2026-12-05T00:00",
    )
    assert idx_iso.tolist() == [2, 3, 4]


def test_empty_date_range_raises_with_bounds(surface_dataset: xr.Dataset) -> None:
    with pytest.raises(CoordinateResolutionError, match="Available bounds"):
        filter_time_range(
            surface_dataset,
            time_dim="time",
            start_date="2030-01-01",
            end_date="2030-01-02",
        )


def test_ensemble_single_vs_multi_param_rules(aifs_ensemble_dataset: xr.Dataset) -> None:
    # Single param -> ensemble_grid with all 6 members
    arrays, tdim, rdim, mode, labels, _ = prepare_selection(
        aifs_ensemble_dataset,
        ["t2m"],
        SelectionSpec(time_dim="lead_time", isel={"init_time": 0}),
    )
    assert mode == "ensemble_grid"
    assert tdim == "lead_time"
    assert rdim == "ensemble_member"
    assert arrays[0].sizes["ensemble_member"] == 6
    assert len(labels) == 5

    # Multi-param without --realization or --reduce -> clean error
    with pytest.raises(CoordinateResolutionError, match="realization"):
        prepare_selection(
            aifs_ensemble_dataset,
            ["t2m", "z"],
            SelectionSpec(
                time_dim="lead_time",
                sel={"pressure_level": 500},
                isel={"init_time": 0},
            ),
        )

    # Multi-param with --reduce mean -> multi_param
    arrays_mean, _, rdim_mean, mode_mean, _, _ = prepare_selection(
        aifs_ensemble_dataset,
        ["t2m", "z"],
        SelectionSpec(
            time_dim="lead_time",
            reduce="mean",
            sel={"pressure_level": 500},
            isel={"init_time": 0},
        ),
    )
    assert mode_mean == "multi_param"
    assert rdim_mean is None
    assert len(arrays_mean) == 2


def test_unpinned_extra_dim_raises(aifs_ensemble_dataset: xr.Dataset) -> None:
    with pytest.raises(CoordinateResolutionError, match="unpinned extra dimension"):
        prepare_selection(
            aifs_ensemble_dataset,
            ["z"],
            SelectionSpec(time_dim="lead_time"),
        )


def test_bbox_handles_0_to_360_longitudes() -> None:
    times = pd.date_range("2026-12-01", periods=2, freq="6h")
    lats = np.linspace(90, -90, 19)  # descending latitude
    lons = np.linspace(0, 350, 36)  # 0..360 longitude
    ds = xr.Dataset(
        {"t2m": (("time", "latitude", "longitude"), np.zeros((2, 19, 36)))},
        coords={"time": times, "latitude": lats, "longitude": lons},
    )
    arrays, *_ = prepare_selection(
        ds,
        ["t2m"],
        SelectionSpec(time_dim="time", bbox=(-20.0, 30.0, 30.0, 60.0)),
    )
    lon_out = arrays[0].coords["longitude"].values
    lat_out = arrays[0].coords["latitude"].values
    assert lon_out.min() >= -20.0 and lon_out.max() <= 30.0
    assert lat_out.min() >= 30.0 and lat_out.max() <= 60.0


def test_inspect_detects_realization_with_static_2d_field(
    aifs_ensemble_dataset: xr.Dataset,
) -> None:
    """A static 2-D field such as orography has no member dimension; it must not hide one."""
    from ziphy.prep import inspect_dataset

    ds = aifs_ensemble_dataset.assign(
        orography=(("latitude", "longitude"), np.zeros((12, 24), "float32"))
    )
    assert inspect_dataset(ds, "x", "zarr").realization_dim == "ensemble_member"


def test_inspect_detects_realization_with_aux_vars(aifs_ensemble_dataset: xr.Dataset) -> None:
    """Scalar/1-D bookkeeping variables (grid mapping, model version) must not hide the
    ensemble dimension, as in UM/Firecube output with `um_version` and `latitude_longitude`."""
    from ziphy.prep import inspect_dataset

    ds = aifs_ensemble_dataset.assign(
        um_version=("init_time", np.array(["13.0", "13.0"])),
        latitude_longitude=((), np.int32(0), {"grid_mapping_name": "latitude_longitude"}),
    )
    info = inspect_dataset(ds, "x", "zarr")
    assert info.realization_dim == "ensemble_member"
    assert info.realization_count == 6


def _numeric_lead_time_dataset() -> xr.Dataset:
    """Lead time stored as int32 hours (as Firecube/UM writes it), not timedelta64."""
    return xr.Dataset(
        {"t": (("forecast_period", "latitude", "longitude"), np.zeros((3, 2, 2), "float32"))},
        coords={
            "forecast_reference_time": np.datetime64("2023-01-31T18:00", "ns"),
            "forecast_period": (
                "forecast_period",
                np.array([0, 6, 12], dtype="int32"),
                {"standard_name": "forecast_period", "units": "hours"},
            ),
            "latitude": [0.0, 1.0],
            "longitude": [0.0, 1.0],
        },
    )


def test_numeric_forecast_period_labels_show_valid_time() -> None:
    from ziphy.coords import format_time_labels

    ds = _numeric_lead_time_dataset().isel(forecast_period=[0, 1])
    assert format_time_labels(ds, "forecast_period") == [
        "2023-01-31 18:00Z (+0h)",
        "2023-02-01 00:00Z (+6h)",
    ]


def test_numeric_forecast_period_accepts_duration_bounds() -> None:
    idx = filter_time_range(_numeric_lead_time_dataset(), "forecast_period", "6h", "12h")
    assert idx.tolist() == [1, 2]


def test_plain_number_bounds_on_integer_hours_lead_axis_still_work() -> None:
    """Before lead times in hours were decoded, `--start 6 --end 12` filtered them as plain
    numbers; keep that working (read in the axis' own units)."""
    ds = _numeric_lead_time_dataset()  # forecast_period = [0, 6, 12] hours, with init time
    assert filter_time_range(ds, "forecast_period", "6", "12").tolist() == [1, 2]
    no_init = ds.drop_vars("forecast_reference_time")
    assert filter_time_range(no_init, "forecast_period", "6", None).tolist() == [1, 2]


def test_describe_fixed_coords_lists_pinned_selections() -> None:
    from ziphy.coords import describe_fixed_coords

    da = xr.DataArray(
        np.zeros((2, 2, 2)),
        dims=("forecast_period", "latitude", "longitude"),
        coords={
            "forecast_reference_time": np.datetime64("2023-01-31T18:00", "ns"),
            "pressure": ((), np.float32(85000.0), {"units": "Pa"}),
            "realization": ((), np.int32(0), {"standard_name": "realization"}),
            "latitude": [0.0, 1.0],
            "longitude": [0.0, 1.0],
        },
    )
    text = describe_fixed_coords(da, "forecast_period")
    assert "Run 2023-01-31 18:00Z" in text
    assert "pressure 85000 Pa" in text
    assert "member 0" in text


def test_inspect_time_bounds_do_not_index_data_variables(
    aifs_ensemble_dataset: xr.Dataset, monkeypatch
) -> None:
    """Reading start/end labels must only touch coordinates. Indexing every data variable
    with a list rebuilds each dask graph: ~6 minutes on a store with millions of chunks
    (dynamical.org AIFS ENS virtual store)."""
    from ziphy.prep import inspect_dataset

    indexed_vars: list[str] = []
    original_isel = xr.Dataset.isel

    def recording_isel(self, *args, **kwargs):
        indexed_vars.extend(str(v) for v in self.data_vars)
        return original_isel(self, *args, **kwargs)

    monkeypatch.setattr(xr.Dataset, "isel", recording_isel)
    info = inspect_dataset(aifs_ensemble_dataset, "x", "zarr")
    assert indexed_vars == []
    assert {t.name for t in info.time_dims} == {"init_time", "lead_time"}


def test_inspect_time_dim_without_coordinate() -> None:
    from ziphy.prep import inspect_dataset

    ds = xr.Dataset({"v": (("time", "latitude", "longitude"), np.zeros((3, 2, 2)))})
    (summary,) = inspect_dataset(ds, "x", "zarr").time_dims
    assert (summary.start_label, summary.end_label) == ("time=0", "time=2")


def _members_numbered_from_one() -> xr.Dataset:
    return xr.Dataset(
        {
            "t": (
                ("time", "member", "lat", "lon"),
                np.arange(2 * 4 * 2 * 2, dtype="f4").reshape(2, 4, 2, 2),
            )
        },
        coords={
            "time": pd.date_range("2026-01-01", periods=2, freq="h"),
            "member": [1, 2, 3, 4],
            "lat": [0.0, 1.0],
            "lon": [0.0, 1.0],
        },
    )


def test_realization_selected_by_label_not_position() -> None:
    arrays, *_ = prepare_selection(
        _members_numbered_from_one(), ["t"], SelectionSpec(realization=2)
    )
    assert int(arrays[0].coords["member"]) == 2


def test_unknown_realization_label_is_an_error_not_a_position() -> None:
    """Members are numbered 1..4: `-r 0` must not silently plot member 1."""
    with pytest.raises(CoordinateResolutionError, match=r"Available: \[1, 2, 3, 4\]"):
        prepare_selection(_members_numbered_from_one(), ["t"], SelectionSpec(realization=0))


def test_unknown_realizations_subset_label_is_an_error() -> None:
    with pytest.raises(CoordinateResolutionError, match="Available"):
        prepare_selection(
            _members_numbered_from_one(), ["t"], SelectionSpec(realizations=["1", "5"])
        )


def test_realizations_subset_by_label() -> None:
    arrays, *_ = prepare_selection(
        _members_numbered_from_one(), ["t"], SelectionSpec(realizations=["2", "4"])
    )
    assert arrays[0].coords["member"].values.tolist() == [2, 4]


def test_isel_out_of_range_is_a_clear_error(aifs_ensemble_dataset: xr.Dataset) -> None:
    with pytest.raises(CoordinateResolutionError, match=r"init_time.*size 2"):
        prepare_selection(
            aifs_ensemble_dataset,
            ["t2m"],
            SelectionSpec(time_dim="lead_time", isel={"init_time": 5}),
        )


@pytest.mark.parametrize(
    "spec_kwargs",
    [{"realization": 0}, {"reduce": "mean"}, {"realizations": ["0"]}, {"max_realizations": 2}],
)
def test_ensemble_options_without_ensemble_dimension_are_an_error(
    surface_dataset: xr.Dataset, spec_kwargs: dict
) -> None:
    """Asking for an ensemble mean of deterministic data must not silently plot the raw field."""
    with pytest.raises(CoordinateResolutionError, match="no ensemble/realization dimension"):
        prepare_selection(surface_dataset, ["t2m"], SelectionSpec(time_dim="time", **spec_kwargs))


def _lead_time_ds() -> xr.Dataset:
    return xr.Dataset(
        {"v": ("lead_time", np.zeros(4))},
        coords={"lead_time": pd.to_timedelta([0, 6, 12, 18], unit="h")},
    )


def test_duration_unit_spellings_accepted_by_the_pattern_are_parsed() -> None:
    assert filter_time_range(_lead_time_ds(), "lead_time", "0hrs", "12hrs").tolist() == [0, 1, 2]
    assert filter_time_range(_lead_time_ds(), "lead_time", "0h", "1wk").tolist() == [0, 1, 2, 3]


def test_mixed_duration_and_date_bounds_are_a_clear_error() -> None:
    with pytest.raises(CoordinateResolutionError, match="both durations or both dates"):
        filter_time_range(_lead_time_ds(), "lead_time", "0h", "2026-01-01")


def test_duration_bounds_on_a_date_axis_are_a_clear_error() -> None:
    ds = xr.Dataset(
        {"v": ("time", np.zeros(4))},
        coords={"time": pd.date_range("2026-01-01", periods=4, freq="6h")},
    )
    with pytest.raises(CoordinateResolutionError, match="is a duration"):
        filter_time_range(ds, "time", "0h", "6h")
