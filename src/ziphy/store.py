"""Unified datastore loader for Zarr (v2/v3), Icechunk, Kerchunk, and VirtualiZarr."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import fsspec
import icechunk
import xarray as xr
import zarr
import zarr.abc.store
import zarr.storage
from fsspec.implementations.reference import ReferenceFileSystem

StoreFormat = Literal["auto", "zarr", "icechunk", "kerchunk"]


class DatastoreOpenError(RuntimeError):
    """Raised when a meteorological datastore cannot be opened."""


@dataclass(frozen=True)
class StoreOptions:
    """Configuration for opening Zarr, Icechunk, and virtual Zarr datastores."""

    format: StoreFormat = "auto"
    group: str | None = None
    branch: str = "main"
    tag: str | None = None
    snapshot_id: str | None = None
    anon: bool = False
    region: str | None = None
    remote_protocol: str | None = None
    storage_options: dict[str, Any] | None = None
    virtual_chunk_auth: dict[str, Any] | None = None


@dataclass
class OpenedDatastore:
    """Container holding an opened xarray Dataset and backend provenance."""

    dataset: xr.Dataset
    backend: str
    source_label: str


def _inner_chunks_for_sharded(ds: xr.Dataset) -> dict[str, int]:
    """Per-dimension inner chunk sizes for sharded Zarr v3 variables (empty if none are sharded).

    xarray's preferred dask chunk for a sharded array is the whole shard, so reading one 2D
    field would decode every inner chunk in that shard. Chunking by the inner chunk shape
    reads only what is needed.
    """
    sizes: dict[str, int] = {}
    for var in ds.variables.values():
        if var.encoding.get("shards") is None or var.encoding.get("chunks") is None:
            continue
        for dim, size in zip(var.dims, var.encoding["chunks"], strict=True):
            sizes[str(dim)] = min(int(size), sizes.get(str(dim), int(size)))
    return sizes


def _open_zarr_dataset(store: Any, *, group: str | None, consolidated: bool | None) -> xr.Dataset:
    """Open a Zarr store with xarray, using inner chunks for sharded arrays."""
    ds = xr.open_zarr(store, group=group, consolidated=consolidated)
    inner = _inner_chunks_for_sharded(ds)
    if not inner:
        return ds
    with warnings.catch_warnings():
        # xarray treats the shard as the stored chunk; splitting it on inner-chunk
        # boundaries is exactly what we want here.
        warnings.filterwarnings("ignore", message=".*separate the stored chunks.*")
        rechunked = xr.open_zarr(store, group=group, consolidated=consolidated, chunks=inner)
    # Keep unsharded arrays on their stored chunks; only sharded ones need inner chunks.
    sharded = [name for name, var in ds.variables.items() if var.encoding.get("shards")]
    return ds.assign({name: rechunked[name] for name in sharded if name in ds.data_vars})


def _is_remote_url(source: str) -> bool:
    parsed = urlparse(source)
    return parsed.scheme in {"s3", "gs", "gcs", "http", "https", "az", "abfs"}


def _looks_like_icechunk_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    return (path / "refs").is_dir() and (
        (path / "snapshots").is_dir() or (path / "manifests").is_dir()
    )


def _looks_like_kerchunk(source: str) -> bool:
    lower = source.lower().rstrip("/")
    if lower.endswith((".json", ".json.zst", ".parq", ".parquet")):
        return True
    p = Path(source)
    return bool(p.is_dir() and any(p.glob("*.parq")) and not (p / ".zmetadata").exists())


def detect_store_format(
    source: str, options: StoreOptions
) -> Literal["zarr", "icechunk", "kerchunk"]:
    """Infer datastore backend format from CLI options, URI scheme, or directory markers."""
    if options.format != "auto":
        return options.format

    if source.startswith("icechunk://") or source.rstrip("/").endswith(".icechunk"):
        return "icechunk"
    if options.tag is not None or options.snapshot_id is not None:
        return "icechunk"
    if not _is_remote_url(source) and _looks_like_icechunk_dir(Path(source)):
        return "icechunk"
    if _looks_like_kerchunk(source):
        return "kerchunk"
    return "zarr"


def _split_bucket_prefix(url: str) -> tuple[str, str]:
    parsed = urlparse(url)
    bucket = parsed.netloc
    prefix = parsed.path.lstrip("/")
    return bucket, prefix


def _build_icechunk_storage(source: str, options: StoreOptions) -> icechunk.Storage:
    clean = source.removeprefix("icechunk://")
    parsed = urlparse(clean)
    scheme = parsed.scheme.lower()

    if scheme == "s3":
        bucket, prefix = _split_bucket_prefix(clean)
        return icechunk.s3_storage(
            bucket=bucket,
            prefix=prefix or None,
            region=options.region,
            anonymous=True if options.anon else None,
            from_env=None if options.anon else True,
        )
    if scheme in {"gs", "gcs"}:
        bucket, prefix = _split_bucket_prefix(clean)
        return icechunk.gcs_storage(
            bucket=bucket,
            prefix=prefix or None,
            anonymous=True if options.anon else None,
            from_env=None if options.anon else True,
        )
    if scheme in {"http", "https"}:
        return icechunk.http_storage(base_url=clean)
    return icechunk.local_filesystem_storage(str(Path(clean).expanduser()))


def _default_virtual_credentials(
    repo: icechunk.Repository, options: StoreOptions
) -> dict[str, Any] | None:
    if options.virtual_chunk_auth:
        return icechunk.containers_credentials(options.virtual_chunk_auth)

    containers = getattr(repo.config, "virtual_chunk_containers", None) or {}
    if not containers:
        return None

    creds: dict[str, Any] = {}
    for prefix in containers:
        scheme = urlparse(prefix).scheme.lower()
        if scheme == "s3":
            creds[prefix] = (
                icechunk.s3_anonymous_credentials()
                if options.anon
                else icechunk.s3_from_env_credentials()
            )
        elif scheme in {"gs", "gcs"}:
            creds[prefix] = (
                icechunk.gcs_credentials(anonymous=True)
                if options.anon
                else icechunk.gcs_from_env_credentials()
            )
        elif scheme in {"http", "https"}:
            creds[prefix] = icechunk.credentials.HttpAccess
        else:
            creds[prefix] = icechunk.credentials.LocalFileSystemAccess
    return icechunk.containers_credentials(creds)


def _open_icechunk(source: str, options: StoreOptions) -> OpenedDatastore:
    storage = _build_icechunk_storage(source, options)
    repo = icechunk.Repository.open(storage=storage)

    auth = _default_virtual_credentials(repo, options)
    if auth is not None:
        repo = icechunk.Repository.open(
            storage=storage,
            authorize_virtual_chunk_access=auth,
        )

    if options.snapshot_id:
        session = repo.readonly_session(snapshot_id=options.snapshot_id)
        ref_label = f"snapshot={options.snapshot_id}"
    elif options.tag:
        session = repo.readonly_session(tag=options.tag)
        ref_label = f"tag={options.tag}"
    else:
        session = repo.readonly_session(branch=options.branch)
        ref_label = f"branch={options.branch}"

    ds = _open_zarr_dataset(session.store, group=options.group, consolidated=False)
    return OpenedDatastore(
        dataset=ds,
        backend=f"icechunk ({ref_label})",
        source_label=source,
    )


def _build_remote_options(options: StoreOptions, *, default_scheme: str = "") -> dict[str, Any]:
    remote_opts = dict(options.storage_options or {})
    if not options.anon:
        return remote_opts

    scheme = (options.remote_protocol or default_scheme).lower()
    if scheme in {"gs", "gcs"}:
        remote_opts.setdefault("token", "anon")
        remote_opts.pop("anon", None)
    elif "anon" not in remote_opts:
        remote_opts["anon"] = True
    return remote_opts


def _open_kerchunk(source: str, options: StoreOptions) -> OpenedDatastore:
    remote_opts = _build_remote_options(options, default_scheme=urlparse(source).scheme)
    ref_kwargs: dict[str, Any] = {}
    if options.remote_protocol:
        ref_kwargs["remote_protocol"] = options.remote_protocol
    if remote_opts:
        ref_kwargs["remote_options"] = remote_opts
    if source.lower().rstrip("/").endswith((".parq", ".parquet")) or (
        not _is_remote_url(source) and Path(source).is_dir()
    ):
        ref_kwargs["lazy"] = True

    try:
        ds = xr.open_dataset(
            source,
            engine="kerchunk",
            storage_options=ref_kwargs or None,
            open_dataset_options={"group": options.group} if options.group else None,
        )
        return OpenedDatastore(dataset=ds, backend="kerchunk", source_label=source)
    except Exception:
        # Fallback for Zarr v3 FsspecStore with ReferenceFileSystem
        target_proto = urlparse(source).scheme or "file"
        fs = ReferenceFileSystem(
            fo=source,
            target_protocol=target_proto,
            asynchronous=True,
            **ref_kwargs,
        )
        store = zarr.storage.FsspecStore(fs, read_only=True, path="")
        ds = _open_zarr_dataset(store, group=options.group, consolidated=False)
        return OpenedDatastore(
            dataset=ds,
            backend="kerchunk (FsspecStore)",
            source_label=source,
        )


def _open_zarr(source: str, options: StoreOptions) -> OpenedDatastore:
    storage_opts = dict(options.storage_options or {})
    scheme = urlparse(source).scheme.lower()
    if options.anon and scheme == "s3" and "anon" not in storage_opts:
        storage_opts["anon"] = True
    if options.anon and scheme in {"gs", "gcs"}:
        storage_opts.setdefault("token", "anon")
        storage_opts.pop("anon", None)

    open_target: Any = source
    if scheme in {"s3", "gs", "gcs", "http", "https"} or storage_opts:
        mapper_fs = fsspec.filesystem(scheme or "file", **storage_opts)
        if not scheme and source.endswith(".zip"):
            open_target = source
        elif scheme:
            open_target = mapper_fs.get_mapper(source)

    # Avoid Zarr v3 consolidated metadata warning when local store has no .zmetadata.
    is_local_unconsolidated = (
        not scheme
        and not source.endswith(".zip")
        and Path(source).is_dir()
        and not (Path(source) / ".zmetadata").exists()
    )
    consolidated_candidates = (False,) if is_local_unconsolidated else (None, False)

    for consolidated in consolidated_candidates:
        try:
            ds = _open_zarr_dataset(
                open_target,
                group=options.group,
                consolidated=consolidated,
            )
            return OpenedDatastore(dataset=ds, backend="zarr", source_label=source)
        except Exception as exc:
            last_exc = exc
    no_group_found = "No group found" in str(last_exc)
    if scheme in {"http", "https"} and no_group_found:
        http_fs = fsspec.filesystem(scheme)
        has_zarr_root = any(
            http_fs.exists(f"{source.rstrip('/')}/{marker}")
            for marker in ("zarr.json", ".zgroup", ".zmetadata")
        )
        if not has_zarr_root:
            raise DatastoreOpenError(
                f"Failed to open Zarr store '{source}': no Zarr metadata found at URL. "
                "Check the dataset URL (for example `.../latest.zarr`) or provide `--group`."
            ) from last_exc
    raise DatastoreOpenError(f"Failed to open Zarr store '{source}': {last_exc}") from last_exc


def find_array_groups(source: str, options: StoreOptions) -> list[str]:
    """List groups (relative paths, "" for the root) that directly contain arrays.

    Used to point users at nested groups when the opened group has no variables.
    Only plain Zarr stores are searched; returns [] for other formats or on any error.
    """
    if detect_store_format(source, options) != "zarr":
        return []
    storage_opts = dict(options.storage_options or {})
    scheme = urlparse(source).scheme.lower()
    if options.anon and scheme == "s3":
        storage_opts.setdefault("anon", True)
    if options.anon and scheme in {"gs", "gcs"}:
        storage_opts.setdefault("token", "anon")
    try:
        root = zarr.open_group(source, mode="r", storage_options=storage_opts if scheme else None)
        groups: set[str] = set()
        for path, obj in root.members(max_depth=None):
            if isinstance(obj, zarr.Array):
                groups.add(path.rsplit("/", 1)[0] if "/" in path else "")
        return sorted(groups)
    except Exception:
        return []


def open_datastore(
    source: str | Path | xr.Dataset | zarr.abc.store.Store | icechunk.Session,
    options: StoreOptions | None = None,
) -> OpenedDatastore:
    """Open a Zarr, Icechunk, Kerchunk, VirtualiZarr, or in-memory Dataset uniformly."""
    opts = options or StoreOptions()

    if isinstance(source, xr.Dataset):
        return OpenedDatastore(dataset=source, backend="xarray.Dataset", source_label="<memory>")

    if isinstance(source, icechunk.Session):
        ds = _open_zarr_dataset(source.store, group=opts.group, consolidated=False)
        return OpenedDatastore(dataset=ds, backend="icechunk.Session", source_label="<session>")

    if isinstance(source, zarr.abc.store.Store):
        ds = _open_zarr_dataset(source, group=opts.group, consolidated=False)
        return OpenedDatastore(
            dataset=ds,
            backend=type(source).__name__,
            source_label=f"<{type(source).__name__}>",
        )

    source_str = str(source)
    fmt = detect_store_format(source_str, opts)

    try:
        if fmt == "icechunk":
            return _open_icechunk(source_str, opts)
        if fmt == "kerchunk":
            return _open_kerchunk(source_str, opts)
        return _open_zarr(source_str, opts)
    except DatastoreOpenError:
        raise
    except Exception as exc:
        raise DatastoreOpenError(f"Could not open '{source_str}' as {fmt}: {exc}") from exc
