"""Tests for opening Zarr v2/v3, Icechunk, Kerchunk, and Store objects."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import zarr.storage

from ziphy.store import DatastoreOpenError, StoreOptions, open_datastore


def test_open_zarr_v3_and_v2(surface_zarr_v3_path: Path, mogreps_zarr_v2_path: Path) -> None:
    opened_v3 = open_datastore(surface_zarr_v3_path)
    assert opened_v3.backend == "zarr"
    assert set(["t2m", "msl", "tp"]).issubset(opened_v3.dataset.data_vars)

    opened_v2 = open_datastore(mogreps_zarr_v2_path)
    assert opened_v2.backend == "zarr"
    assert "air_temperature" in opened_v2.dataset.data_vars
    assert opened_v2.dataset.sizes["realization"] == 18


def test_open_icechunk_branches_and_tags(icechunk_repo_path: Path) -> None:
    main_ds = open_datastore(icechunk_repo_path, StoreOptions(branch="main"))
    assert "icechunk" in main_ds.backend

    tag_ds = open_datastore(icechunk_repo_path, StoreOptions(tag="v1.0"))
    assert "tag=v1.0" in tag_ds.backend

    dev_ds = open_datastore(icechunk_repo_path, StoreOptions(branch="dev"))
    assert "branch=dev" in dev_ds.backend

    diff = float((dev_ds.dataset["t2m"] - main_ds.dataset["t2m"]).mean().values)
    assert np.isclose(diff, 10.0, atol=1e-4)


def test_open_kerchunk_virtual_json(kerchunk_json_path: Path) -> None:
    opened = open_datastore(kerchunk_json_path)
    assert "kerchunk" in opened.backend
    assert "t2m" in opened.dataset.data_vars
    assert opened.dataset.sizes["time"] == 6


def test_open_virtual_icechunk_repo(virtual_icechunk_repo_path: Path) -> None:
    opened = open_datastore(virtual_icechunk_repo_path)
    assert "icechunk" in opened.backend
    assert "t2m" in opened.dataset.data_vars
    assert float(opened.dataset["t2m"].isel(time=0).mean().values) > 200.0


def test_open_zarr_store_instance(surface_zarr_v3_path: Path) -> None:
    store = zarr.storage.LocalStore(surface_zarr_v3_path, read_only=True)
    opened = open_datastore(store)
    assert opened.backend == "LocalStore"
    assert "t2m" in opened.dataset.data_vars


def test_open_missing_store_raises(tmp_path: Path) -> None:
    with pytest.raises(DatastoreOpenError):
        open_datastore(tmp_path / "does_not_exist.zarr")
