"""Tests for opening Zarr v2/v3, Icechunk, Kerchunk, and Store objects."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import fsspec
import numpy as np
import pytest
import xarray as xr
import zarr.storage
from fsspec.implementations.reference import ReferenceFileSystem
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


def test_open_kerchunk_anon_infers_gcs_filesystem(
    kerchunk_json_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refs = json.loads(kerchunk_json_path.read_text())
    coordinate_names = {"latitude", "longitude", "time"}
    for key, ref in refs["refs"].items():
        if isinstance(ref, list):
            if key.split("/", 1)[0] in coordinate_names:
                path, offset, length = ref
                chunk = Path(path).read_bytes()[offset : offset + length]
                refs["refs"][key] = f"base64:{base64.b64encode(chunk).decode('ascii')}"
            else:
                ref[0] = "gs://example-bucket/source.nc"
    source = tmp_path / "gcs_refs.json"
    source.write_text(json.dumps(refs))

    gcs_filesystem = fsspec.get_filesystem_class("gs")
    original_init = gcs_filesystem.__init__
    calls: list[dict[str, Any]] = []
    reference_inputs: list[Any] = []
    original_reference_init = ReferenceFileSystem.__init__

    def recording_init(self: Any, *args: Any, **kwargs: Any) -> None:
        calls.append(kwargs)
        original_init(self, *args, **kwargs)

    def recording_reference_init(self: Any, *args: Any, **kwargs: Any) -> None:
        reference_inputs.append(kwargs["fo"])
        original_reference_init(self, *args, **kwargs)

    monkeypatch.setattr(gcs_filesystem, "__init__", recording_init)
    monkeypatch.setattr(ReferenceFileSystem, "__init__", recording_reference_init)

    opened = open_datastore(source, StoreOptions(anon=True))

    assert opened.backend == "kerchunk"
    assert any(options.get("token") == "anon" and "anon" not in options for options in calls)
    assert isinstance(reference_inputs[0], str)
    assert isinstance(reference_inputs[1], dict)


def test_open_kerchunk_anon_uses_source_protocol_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, Any] = {}

    class _ReferenceFS:
        def __init__(
            self,
            *,
            fo: str,
            fs: dict[str, Any],
            asynchronous: bool,
            target_options: dict[str, Any] | None,
        ) -> None:
            calls["preload_target_options"] = target_options
            self.templates: dict[str, str] = {}
            self.references = {"data/0": ["gs://example-bucket/data", 0, 4]}

    def fake_open_dataset(
        source: Any,
        *,
        engine: str,
        storage_options: dict[str, Any] | None = None,
        open_dataset_options: dict[str, Any] | None = None,
    ) -> xr.Dataset:
        calls["storage_options"] = storage_options
        return xr.Dataset({"x": (("t",), np.array([1.0]))}, coords={"t": [0]})

    monkeypatch.setattr("ziphy.store.ReferenceFileSystem", _ReferenceFS)
    monkeypatch.setattr("ziphy.store.xr.open_dataset", fake_open_dataset)

    opened = open_datastore(
        "s3://public-bucket/refs.json",
        StoreOptions(anon=True),
    )

    assert opened.backend == "kerchunk"
    assert calls["preload_target_options"] == {"anon": True}
    assert calls["storage_options"]["target_options"] == {"anon": True}
    assert calls["storage_options"]["remote_options"] == {"token": "anon"}


def test_open_kerchunk_anon_preserves_s3_templates(
    kerchunk_json_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refs = json.loads(kerchunk_json_path.read_text())
    refs["templates"] = {
        "chunk": "s3://example-bucket/source.nc",
        "jinja_chunk": "s3://{{bucket}}/source.nc",
    }
    coordinate_names = {"latitude", "longitude", "time"}
    for key, ref in refs["refs"].items():
        if isinstance(ref, list):
            if key.split("/", 1)[0] in coordinate_names:
                ref[0] = Path(ref[0]).as_uri()
            else:
                ref[0] = "{{chunk}}"
    source = tmp_path / "s3_template_refs.json"
    source.write_text(json.dumps(refs))

    s3_filesystem = fsspec.get_filesystem_class("s3")
    original_init = s3_filesystem.__init__
    calls: list[dict[str, Any]] = []

    def recording_init(self: Any, *args: Any, **kwargs: Any) -> None:
        calls.append(kwargs)
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(s3_filesystem, "__init__", recording_init)

    opened = open_datastore(source, StoreOptions(anon=True))

    assert opened.backend == "kerchunk"
    assert any(options.get("anon") is True for options in calls)


def test_open_kerchunk_gcs_remote_protocol_anon_uses_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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

    opened = open_datastore(
        "https://example.com/refs.json",
        StoreOptions(anon=True, remote_protocol="gcs"),
    )
    assert opened.backend == "kerchunk"
    assert calls["engine"] == "kerchunk"
    assert calls["storage_options"] is not None
    remote_options = calls["storage_options"]["remote_options"]
    assert remote_options["token"] == "anon"
    assert "anon" not in remote_options


def test_open_http_zarr_missing_root_reports_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class _DummyFS:
        def exists(self, path: str) -> bool:
            return False

        def get_mapper(self, source: str) -> dict[str, str]:
            return {"source": source}

    def fake_filesystem(protocol: str, **kwargs: Any) -> _DummyFS:
        calls.append((protocol, kwargs))
        return _DummyFS()

    def fake_open_zarr(*args: Any, **kwargs: Any) -> xr.Dataset:
        raise ValueError("No group found in store <fsspec.mapping.FSMap object>")

    monkeypatch.setattr("ziphy.store.fsspec.filesystem", fake_filesystem)
    monkeypatch.setattr("ziphy.store.xr.open_zarr", fake_open_zarr)

    with pytest.raises(DatastoreOpenError, match="no Zarr metadata found at URL"):
        open_datastore(
            "https://data.dynamical.org/noaa/gefs/0p25deg.zarr",
            StoreOptions(storage_options={"headers": {"Authorization": "Bearer token"}}),
        )

    assert calls == [("https", {"headers": {"Authorization": "Bearer token"}})]
