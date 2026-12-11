"""Tests for opening Zarr v2/v3, Icechunk, Kerchunk, and Store objects."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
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


def test_open_gcs_zarr_anon_uses_token(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}

    class _DummyFS:
        def get_mapper(self, source: str) -> dict[str, str]:
            return {"source": source}

    def fake_filesystem(protocol: str, **kwargs: Any) -> _DummyFS:
        calls["protocol"] = protocol
        calls["kwargs"] = kwargs
        return _DummyFS()

    def fake_open_zarr(*args: Any, **kwargs: Any) -> xr.Dataset:
        return xr.Dataset({"x": (("t",), np.array([1.0]))}, coords={"t": [0]})

    monkeypatch.setattr("ziphy.store.fsspec.filesystem", fake_filesystem)
    monkeypatch.setattr("ziphy.store.xr.open_zarr", fake_open_zarr)

    opened = open_datastore("gs://example-bucket/example.zarr", StoreOptions(anon=True))
    assert opened.backend == "zarr"
    assert calls["protocol"] == "gs"
    assert calls["kwargs"]["token"] == "anon"
    assert "anon" not in calls["kwargs"]


def test_open_gcs_kerchunk_anon_uses_token(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}

    def fake_open_dataset(
        source: str,
        *,
        engine: str,
        storage_options: dict[str, Any] | None = None,
        open_dataset_options: dict[str, Any] | None = None,
    ) -> xr.Dataset:
        calls["source"] = source
        calls["engine"] = engine
        calls["storage_options"] = storage_options
        calls["open_dataset_options"] = open_dataset_options
        return xr.Dataset({"x": (("t",), np.array([1.0]))}, coords={"t": [0]})

    monkeypatch.setattr("ziphy.store.xr.open_dataset", fake_open_dataset)

    opened = open_datastore("gs://example-bucket/refs.json", StoreOptions(anon=True))
    assert opened.backend == "kerchunk"
    assert calls["engine"] == "kerchunk"
    assert calls["storage_options"] is not None
    remote_options = calls["storage_options"]["remote_options"]
    assert remote_options["token"] == "anon"
    assert "anon" not in remote_options


def test_open_http_zarr_missing_root_reports_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class _DummyFS:
        def exists(self, path: str) -> bool:
            return False

        def get_mapper(self, source: str) -> dict[str, str]:
            return {"source": source}

    def fake_filesystem(protocol: str, **kwargs: Any) -> _DummyFS:
        assert protocol == "https"
        return _DummyFS()

    def fake_open_zarr(*args: Any, **kwargs: Any) -> xr.Dataset:
        raise ValueError("No group found in store <fsspec.mapping.FSMap object>")

    monkeypatch.setattr("ziphy.store.fsspec.filesystem", fake_filesystem)
    monkeypatch.setattr("ziphy.store.xr.open_zarr", fake_open_zarr)

    with pytest.raises(DatastoreOpenError, match="no Zarr metadata found at URL"):
        open_datastore("https://data.dynamical.org/noaa/gefs/0p25deg.zarr")


def test_sharded_store_uses_inner_chunks(sharded_zarr_path: Path) -> None:
    ds = open_datastore(sharded_zarr_path, StoreOptions(group="multi_level/pressure")).dataset
    # One dask chunk per inner Zarr chunk, so reading one 2D field decodes one chunk, not the shard.
    assert ds.air_temperature.data.chunksize == (1, 1, 1, 1, 12, 16)


def test_unsharded_store_chunks_unchanged(surface_zarr_v3_path: Path) -> None:
    ds = open_datastore(surface_zarr_v3_path).dataset
    reference = xr.open_zarr(surface_zarr_v3_path, consolidated=False)
    assert ds.t2m.data.chunksize == reference.t2m.data.chunksize


def test_unsharded_variable_in_sharded_group_keeps_its_chunks(tmp_path: Path) -> None:
    """Only sharded arrays get inner chunks; a plain array alongside them is left alone."""
    shape = (4, 12, 16)
    dims = ("time", "y", "x")
    ds = xr.Dataset(
        {
            "sharded": (dims, np.zeros(shape, "float32")),
            "plain": (dims, np.zeros(shape, "float32")),
        }
    )
    path = tmp_path / "mixed.zarr"
    ds.to_zarr(
        path,
        zarr_format=3,
        consolidated=False,
        encoding={
            "sharded": {"shards": (4, 12, 16), "chunks": (1, 6, 8)},
            "plain": {"chunks": (2, 12, 16)},
        },
    )
    opened = open_datastore(path).dataset
    assert opened.sharded.data.chunksize == (1, 6, 8)
    assert opened.plain.data.chunksize == (2, 12, 16)


def test_sharded_store_open_does_not_warn_about_chunks(sharded_zarr_path: Path) -> None:
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        open_datastore(sharded_zarr_path, StoreOptions(group="multi_level/pressure"))
    assert not [w for w in caught if "separate the stored chunks" in str(w.message)]


def test_find_array_groups_nested(sharded_zarr_path: Path) -> None:
    from ziphy.store import find_array_groups

    assert find_array_groups(str(sharded_zarr_path), StoreOptions()) == ["multi_level/pressure"]


def test_find_array_groups_flat(surface_zarr_v3_path: Path) -> None:
    from ziphy.store import find_array_groups

    assert find_array_groups(str(surface_zarr_v3_path), StoreOptions()) == [""]


def test_anonymous_credentials_for_gcs_virtual_chunks() -> None:
    """Virtual Icechunk stores whose chunks live on GCS (e.g. ECMWF open data) must open
    anonymously with --anon."""
    from types import SimpleNamespace

    from ziphy.store import _default_virtual_credentials

    repo = SimpleNamespace(
        config=SimpleNamespace(virtual_chunk_containers={"gs://ecmwf-open-data/": None})
    )
    assert _default_virtual_credentials(repo, StoreOptions(anon=True)) is not None
