"""Shared pytest fixtures generating synthetic AIFS, MOGREPS-G, GOES, Icechunk, and Kerchunk."""

from __future__ import annotations

from pathlib import Path

import icechunk
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from kerchunk.hdf import SingleHdf5ToZarr
from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import LocalStore
from ujson import dumps as json_dumps
from virtualizarr import open_virtual_dataset
from virtualizarr.parsers import HDFParser


def _make_lat_lon_grid(n_lat: int = 18, n_lon: int = 36) -> tuple[np.ndarray, np.ndarray]:
    lats = np.linspace(-80.0, 80.0, n_lat)
    lons = np.linspace(-180.0, 170.0, n_lon)
    return lats, lons


@pytest.fixture
def surface_dataset() -> xr.Dataset:
    times = pd.date_range("2026-12-01T00:00:00", periods=6, freq="12h")
    lats, lons = _make_lat_lon_grid()
    rng = np.random.default_rng(42)

    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
    base_temp = 285.0 - 25.0 * np.abs(lat2d) / 90.0
    t2m = np.stack(
        [
            base_temp + 3.0 * np.sin(i * 0.6 + lon2d / 60.0) + rng.normal(0, 0.3, lat2d.shape)
            for i in range(6)
        ]
    )
    msl = np.stack([101325.0 + 1200.0 * np.cos(i * 0.5 + lat2d / 30.0) for i in range(6)])
    tp = np.stack(
        [np.maximum(0.0, 0.005 * np.sin(i + lon2d / 45.0) * np.cos(lat2d / 40.0)) for i in range(6)]
    )

    return xr.Dataset(
        data_vars={
            "t2m": (
                ("time", "latitude", "longitude"),
                t2m.astype(np.float32),
                {"standard_name": "air_temperature", "GRIB_paramId": 167, "units": "K"},
            ),
            "msl": (
                ("time", "latitude", "longitude"),
                msl.astype(np.float32),
                {
                    "standard_name": "air_pressure_at_mean_sea_level",
                    "GRIB_paramId": 151,
                    "units": "Pa",
                },
            ),
            "tp": (
                ("time", "latitude", "longitude"),
                tp.astype(np.float32),
                {
                    "standard_name": "precipitation_amount",
                    "GRIB_discipline": 0,
                    "GRIB_parameterCategory": 1,
                    "GRIB_parameterNumber": 8,
                    "units": "m",
                },
            ),
        },
        coords={"time": times, "latitude": lats, "longitude": lons},
    )


@pytest.fixture
def surface_zarr_v3_path(tmp_path: Path, surface_dataset: xr.Dataset) -> Path:
    path = tmp_path / "surface_v3.zarr"
    surface_dataset.to_zarr(path, zarr_format=3)
    return path


@pytest.fixture
def mogreps_zarr_v2_path(tmp_path: Path) -> Path:
    times = pd.date_range("2026-12-02T00:00:00", periods=4, freq="6h")
    realizations = np.arange(18)
    lats, lons = _make_lat_lon_grid(12, 24)
    rng = np.random.default_rng(7)
    data = 280.0 + rng.normal(0, 4.0, size=(4, 18, 12, 24)).astype(np.float32)

    ds = xr.Dataset(
        data_vars={
            "air_temperature": (
                ("time", "realization", "latitude", "longitude"),
                data,
                {"wmo_id": "167", "standard_name": "air_temperature", "units": "K"},
            )
        },
        coords={
            "time": times,
            "realization": ("realization", realizations, {"standard_name": "realization"}),
            "latitude": lats,
            "longitude": lons,
        },
    )
    path = tmp_path / "mogreps_g.zarr"
    ds.to_zarr(path, zarr_format=2)
    return path


@pytest.fixture
def aifs_ensemble_dataset() -> xr.Dataset:
    init_times = pd.date_range("2026-12-04T00:00:00", periods=2, freq="12h")
    lead_times = pd.to_timedelta([0, 6, 12, 18, 24], unit="h")
    members = np.arange(6)
    levels = np.array([500, 850])
    lats, lons = _make_lat_lon_grid(12, 24)
    rng = np.random.default_rng(11)

    t2m = (282.0 + rng.normal(0, 3.0, size=(2, 5, 6, 12, 24))).astype(np.float32)
    z = (55000.0 + rng.normal(0, 800.0, size=(2, 5, 6, 2, 12, 24))).astype(np.float32)

    return xr.Dataset(
        data_vars={
            "t2m": (
                ("init_time", "lead_time", "ensemble_member", "latitude", "longitude"),
                t2m,
                {"units": "K"},
            ),
            "z": (
                (
                    "init_time",
                    "lead_time",
                    "ensemble_member",
                    "pressure_level",
                    "latitude",
                    "longitude",
                ),
                z,
                {"standard_name": "geopotential", "GRIB_paramId": 129, "units": "m**2 s**-2"},
            ),
        },
        coords={
            "init_time": init_times,
            "lead_time": lead_times,
            "ensemble_member": members,
            "pressure_level": levels,
            "latitude": lats,
            "longitude": lons,
        },
    )


@pytest.fixture
def goes_geostationary_dataset() -> xr.Dataset:
    times = pd.date_range("2026-12-05T12:00:00", periods=4, freq="15min")
    y_rad = np.linspace(0.12, -0.12, 24)
    x_rad = np.linspace(-0.12, 0.12, 24)
    yy, xx = np.meshgrid(y_rad, x_rad, indexing="ij")
    data = np.stack(
        [240.0 + 35.0 * np.cos(8.0 * (xx + i * 0.02)) * np.sin(8.0 * yy) for i in range(4)]
    ).astype(np.float32)

    proj_var = xr.DataArray(
        np.int32(0),
        attrs={
            "grid_mapping_name": "geostationary",
            "perspective_point_height": 35786023.0,
            "semi_major_axis": 6378137.0,
            "semi_minor_axis": 6356752.31414,
            "longitude_of_projection_origin": -75.0,
            "sweep_angle_axis": "x",
        },
    )

    return xr.Dataset(
        data_vars={
            "CMI_C13": (
                ("t", "y", "x"),
                data,
                {
                    "standard_name": "toa_brightness_temperature",
                    "units": "K",
                    "grid_mapping": "goes_imager_projection",
                },
            ),
            "goes_imager_projection": proj_var,
        },
        coords={
            "t": times,
            "y": ("y", y_rad, {"units": "rad", "axis": "Y"}),
            "x": ("x", x_rad, {"units": "rad", "axis": "X"}),
        },
    )


@pytest.fixture
def icechunk_repo_path(tmp_path: Path, surface_dataset: xr.Dataset) -> Path:
    repo_dir = tmp_path / "forecast.icechunk"
    storage = icechunk.local_filesystem_storage(str(repo_dir))
    repo = icechunk.Repository.create(storage)

    session = repo.writable_session("main")
    surface_dataset.to_zarr(session.store, mode="w")
    snap_id = session.commit("initial forecast")
    repo.create_tag("v1.0", snap_id)

    repo.create_branch("dev", snap_id)
    dev_session = repo.writable_session("dev")
    modified = surface_dataset.copy()
    modified["t2m"] = modified["t2m"] + 10.0
    modified.to_zarr(dev_session.store, mode="w")
    dev_session.commit("warmer dev run")
    return repo_dir


@pytest.fixture
def virtual_icechunk_repo_path(tmp_path: Path, surface_dataset: xr.Dataset) -> Path:
    nc_dir = tmp_path / "nc_src"
    nc_dir.mkdir()
    nc_path = nc_dir / "source.nc"
    surface_dataset.to_netcdf(nc_path, engine="h5netcdf")

    reg = ObjectStoreRegistry({f"file://{nc_dir}": LocalStore(str(nc_dir))})
    vds = open_virtual_dataset(f"file://{nc_path}", parser=HDFParser(), registry=reg)

    repo_dir = tmp_path / "virtual_forecast.icechunk"
    cfg = icechunk.RepositoryConfig.default()
    cfg.set_virtual_chunk_container(
        icechunk.VirtualChunkContainer(
            f"file://{nc_dir}/",
            icechunk.local_filesystem_store(str(nc_dir)),
        )
    )
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(repo_dir)), config=cfg)
    session = repo.writable_session("main")
    vds.vz.to_icechunk(session.store)
    session.commit("virtual netcdf chunks")
    return repo_dir


@pytest.fixture
def kerchunk_json_path(tmp_path: Path, surface_dataset: xr.Dataset) -> Path:
    nc_path = tmp_path / "source.nc"
    surface_dataset.to_netcdf(nc_path, engine="h5netcdf")

    with nc_path.open("rb") as f:
        refs = SingleHdf5ToZarr(f, str(nc_path), inline_threshold=0).translate()

    ref_path = tmp_path / "virtual_refs.json"
    ref_path.write_text(json_dumps(refs))
    return ref_path


@pytest.fixture
def sharded_zarr_path(tmp_path: Path) -> Path:
    """Zarr v3 store laid out like a Firecube MOGREPS-G output: nested group, sharded arrays."""
    dims = (
        "forecast_reference_time",
        "realization",
        "forecast_period",
        "pressure",
        "latitude",
        "longitude",
    )
    shape = (2, 3, 4, 3, 12, 16)
    rng = np.random.default_rng(0)
    ds = xr.Dataset(
        {
            "air_temperature": (
                dims,
                (250.0 + 30.0 * rng.random(shape)).astype("float32"),
                {"standard_name": "air_temperature", "units": "K"},
            )
        },
        coords={
            "forecast_reference_time": pd.date_range("2023-01-31T12:00", periods=2, freq="6h"),
            "realization": (
                "realization",
                np.arange(3, dtype="int32"),
                {"standard_name": "realization"},
            ),
            "forecast_period": (
                "forecast_period",
                np.array([0, 6, 12, 18], dtype="int32"),
                {"standard_name": "forecast_period", "units": "hours"},
            ),
            "pressure": (
                "pressure",
                np.array([100000, 85000, 50000], dtype="float32"),
                {"units": "Pa"},
            ),
            "latitude": np.linspace(-80.0, 80.0, 12),
            "longitude": np.linspace(0.0, 337.5, 16),
        },
    )
    path = tmp_path / "firecube_like.zarr"
    ds.to_zarr(
        path,
        group="multi_level/pressure",
        zarr_format=3,
        consolidated=False,
        encoding={
            "air_temperature": {"shards": (1, 1, 4, 3, 12, 16), "chunks": (1, 1, 1, 1, 12, 16)}
        },
    )
    return path
