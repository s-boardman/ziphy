"""ziphy: Animate meteorological Zarr, Icechunk, and virtual Zarr datastores."""

from importlib.metadata import version

from ziphy.coords import CoordinateResolutionError, SelectionSpec
from ziphy.params import ParameterResolutionError, ResolvedParam, resolve_param, resolve_params
from ziphy.prep import DatasetInspection, inspect_dataset
from ziphy.render import RenderConfig, RenderResult, create_gif
from ziphy.store import DatastoreOpenError, OpenedDatastore, StoreOptions, open_datastore

__version__ = version("ziphy")

__all__ = [
    "CoordinateResolutionError",
    "DatasetInspection",
    "DatastoreOpenError",
    "OpenedDatastore",
    "ParameterResolutionError",
    "RenderConfig",
    "RenderResult",
    "ResolvedParam",
    "SelectionSpec",
    "StoreOptions",
    "__version__",
    "create_gif",
    "inspect_dataset",
    "open_datastore",
    "resolve_param",
    "resolve_params",
]
