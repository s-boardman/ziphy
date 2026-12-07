"""Parameter resolution supporting raw names, CF standard names, and WMO/GRIB IDs."""

from __future__ import annotations

import re
from dataclasses import dataclass

import cf_xarray  # noqa: F401 - registers .cf accessor on xarray objects
import numpy as np
import xarray as xr

_TRIPLET_RE = re.compile(r"^\s*(\d+)\s*[-.:]\s*(\d+)\s*[-.:]\s*(\d+)\s*$")
_INT_RE = re.compile(r"^\s*(\d+)\s*$")

_WMO_ID_ATTRS = (
    "GRIB_paramId",
    "paramId",
    "wmo_id",
    "wmo_code",
    "grib_param_id",
)

_CF_NAME_ATTRS = (
    "standard_name",
    "GRIB_cfName",
    "GRIB_cfVarName",
    "GRIB_shortName",
    "short_name",
    "long_name",
)


class ParameterResolutionError(ValueError):
    """Raised when a parameter identifier cannot be uniquely resolved."""


@dataclass(frozen=True)
class MeteoParamEntry:
    """Crosswalk entry linking WMO/ecCodes IDs, GRIB2 triplets, CF names, and short names."""

    param_ids: tuple[str, ...]
    triplets: tuple[str, ...]
    standard_names: tuple[str, ...]
    short_names: tuple[str, ...]
    display_name: str
    default_cmap: str = "viridis"


@dataclass(frozen=True)
class ResolvedParam:
    """Resolved dataset variable with meteorological metadata for labeling and styling."""

    var_name: str
    query: str
    display_name: str
    standard_name: str | None
    wmo_id: str | None
    units: str | None
    match_reason: str
    default_cmap: str = "viridis"


# Curated WMO / ecCodes / CF / NWP crosswalk covering AIFS, MOGREPS-G, ERA5, GFS, and GOES.
METEO_PARAM_REGISTRY: tuple[MeteoParamEntry, ...] = (
    MeteoParamEntry(
        param_ids=("167",),
        triplets=("0-0-0",),
        standard_names=("air_temperature",),
        short_names=("t2m", "2t", "tas", "temp_2m", "t_2m", "tmp2m", "temperature_2m"),
        display_name="2m Air Temperature",
        default_cmap="RdYlBu_r",
    ),
    MeteoParamEntry(
        param_ids=("130",),
        triplets=("0-0-0",),
        standard_names=("air_temperature",),
        short_names=("t", "ta", "temp", "air_temperature"),
        display_name="Air Temperature",
        default_cmap="RdYlBu_r",
    ),
    MeteoParamEntry(
        param_ids=("168",),
        triplets=("0-0-6",),
        standard_names=("dew_point_temperature",),
        short_names=("d2m", "2d", "tdps", "dpt2m"),
        display_name="2m Dew Point Temperature",
        default_cmap="RdYlBu_r",
    ),
    MeteoParamEntry(
        param_ids=("151",),
        triplets=("0-3-1",),
        standard_names=("air_pressure_at_mean_sea_level",),
        short_names=("msl", "mslp", "prmsl", "psl", "pmsl"),
        display_name="Mean Sea Level Pressure",
        default_cmap="viridis",
    ),
    MeteoParamEntry(
        param_ids=("134",),
        triplets=("0-3-0",),
        standard_names=("surface_air_pressure",),
        short_names=("sp", "ps", "pres_sfc"),
        display_name="Surface Air Pressure",
        default_cmap="viridis",
    ),
    MeteoParamEntry(
        param_ids=("165",),
        triplets=("0-2-2",),
        standard_names=("eastward_wind",),
        short_names=("u10", "10u", "uas", "u_10m", "ugrd10m", "wind_u_10m"),
        display_name="10m Eastward Wind",
        default_cmap="RdBu_r",
    ),
    MeteoParamEntry(
        param_ids=("166",),
        triplets=("0-2-3",),
        standard_names=("northward_wind",),
        short_names=("v10", "10v", "vas", "v_10m", "vgrd10m", "wind_v_10m"),
        display_name="10m Northward Wind",
        default_cmap="RdBu_r",
    ),
    MeteoParamEntry(
        param_ids=("228246",),
        triplets=("0-2-2",),
        standard_names=("eastward_wind",),
        short_names=("100u", "u100", "wind_u_100m"),
        display_name="100m Eastward Wind",
        default_cmap="RdBu_r",
    ),
    MeteoParamEntry(
        param_ids=("228247",),
        triplets=("0-2-3",),
        standard_names=("northward_wind",),
        short_names=("100v", "v100", "wind_v_100m"),
        display_name="100m Northward Wind",
        default_cmap="RdBu_r",
    ),
    MeteoParamEntry(
        param_ids=("131",),
        triplets=("0-2-2",),
        standard_names=("eastward_wind",),
        short_names=("u", "ua", "ugrd"),
        display_name="Eastward Wind",
        default_cmap="RdBu_r",
    ),
    MeteoParamEntry(
        param_ids=("132",),
        triplets=("0-2-3",),
        standard_names=("northward_wind",),
        short_names=("v", "va", "vgrd"),
        display_name="Northward Wind",
        default_cmap="RdBu_r",
    ),
    MeteoParamEntry(
        param_ids=("207", "10"),
        triplets=("0-2-1",),
        standard_names=("wind_speed",),
        short_names=("si10", "ws10", "wspd10", "sfcWind"),
        display_name="10m Wind Speed",
        default_cmap="plasma",
    ),
    MeteoParamEntry(
        param_ids=("228", "228228"),
        triplets=("0-1-8",),
        standard_names=(
            "precipitation_amount",
            "lwe_thickness_of_precipitation_amount",
            "precipitation_flux",
        ),
        short_names=("tp", "pr", "apcp", "precip", "total_precipitation"),
        display_name="Total Precipitation",
        default_cmap="Blues",
    ),
    MeteoParamEntry(
        param_ids=("260018",),
        triplets=("0-1-52",),
        standard_names=("rainfall_rate", "lwe_precipitation_rate"),
        short_names=("tprate", "prate", "precip_rate"),
        display_name="Precipitation Rate",
        default_cmap="Blues",
    ),
    MeteoParamEntry(
        param_ids=("129",),
        triplets=("0-3-4",),
        standard_names=("geopotential",),
        short_names=("z", "geopotential"),
        display_name="Geopotential",
        default_cmap="coolwarm",
    ),
    MeteoParamEntry(
        param_ids=("156",),
        triplets=("0-3-5",),
        standard_names=("geopotential_height",),
        short_names=("gh", "zg", "hgt"),
        display_name="Geopotential Height",
        default_cmap="coolwarm",
    ),
    MeteoParamEntry(
        param_ids=("133",),
        triplets=("0-1-0",),
        standard_names=("specific_humidity",),
        short_names=("q", "hus", "spfh"),
        display_name="Specific Humidity",
        default_cmap="YlGnBu",
    ),
    MeteoParamEntry(
        param_ids=("157",),
        triplets=("0-1-1",),
        standard_names=("relative_humidity",),
        short_names=("r", "rh", "hur"),
        display_name="Relative Humidity",
        default_cmap="YlGnBu",
    ),
    MeteoParamEntry(
        param_ids=("164",),
        triplets=("0-6-1",),
        standard_names=("cloud_area_fraction",),
        short_names=("tcc", "clt", "cloud_cover"),
        display_name="Total Cloud Cover",
        default_cmap="Greys_r",
    ),
    MeteoParamEntry(
        param_ids=("59",),
        triplets=("0-7-6",),
        standard_names=("atmosphere_convective_available_potential_energy",),
        short_names=("cape",),
        display_name="CAPE",
        default_cmap="inferno",
    ),
    MeteoParamEntry(
        param_ids=("34",),
        triplets=("10-3-0",),
        standard_names=("sea_surface_temperature",),
        short_names=("sst", "tos"),
        display_name="Sea Surface Temperature",
        default_cmap="turbo",
    ),
    MeteoParamEntry(
        param_ids=("31",),
        triplets=("10-2-0",),
        standard_names=("sea_ice_area_fraction",),
        short_names=("siconc", "ci", "sic"),
        display_name="Sea Ice Fraction",
        default_cmap="Blues_r",
    ),
    MeteoParamEntry(
        param_ids=("141",),
        triplets=("0-1-11",),
        standard_names=("lwe_thickness_of_surface_snow_amount", "surface_snow_thickness"),
        short_names=("sd", "snw"),
        display_name="Snow Depth",
        default_cmap="Blues",
    ),
    MeteoParamEntry(
        param_ids=("169",),
        triplets=("0-4-7",),
        standard_names=("surface_downwelling_shortwave_flux_in_air",),
        short_names=("ssrd", "rsds"),
        display_name="Surface Solar Radiation Downwards",
        default_cmap="magma",
    ),
    MeteoParamEntry(
        param_ids=("179",),
        triplets=("0-5-4",),
        standard_names=("toa_outgoing_longwave_flux",),
        short_names=("ttr", "olr", "rlut"),
        display_name="TOA Outgoing Longwave Radiation",
        default_cmap="Greys",
    ),
    MeteoParamEntry(
        param_ids=(),
        triplets=("3-1-14",),
        standard_names=("toa_brightness_temperature",),
        short_names=("CMI", "CMI_C13", "Rad", "brightness_temperature"),
        display_name="TOA Brightness Temperature",
        default_cmap="Greys_r",
    ),
    MeteoParamEntry(
        param_ids=(),
        triplets=("3-1-1",),
        standard_names=("toa_bidirectional_reflectance",),
        short_names=("CMI_C02", "reflectance"),
        display_name="TOA Reflectance",
        default_cmap="Greys_r",
    ),
)


def _normalize_triplet(value: str) -> str | None:
    match = _TRIPLET_RE.match(value)
    if not match:
        return None
    return f"{int(match.group(1))}-{int(match.group(2))}-{int(match.group(3))}"


def _extract_var_triplet(da: xr.DataArray) -> str | None:
    attrs = da.attrs
    for key in ("wmo_triplet", "grib2_triplet", "GRIB_triplet"):
        if key in attrs and attrs[key] is not None:
            normalized = _normalize_triplet(str(attrs[key]))
            if normalized:
                return normalized
    disc = attrs.get("GRIB_discipline", attrs.get("discipline"))
    cat = attrs.get("GRIB_parameterCategory", attrs.get("parameterCategory"))
    num = attrs.get("GRIB_parameterNumber", attrs.get("parameterNumber"))
    if disc is not None and cat is not None and num is not None:
        try:
            return f"{int(disc)}-{int(cat)}-{int(num)}"
        except (TypeError, ValueError):
            return None
    return None


def _id_text(val: object) -> str:
    """Text form of an ID attribute; whole-number floats (167.0) become "167"."""
    if isinstance(val, float | np.floating) and float(val).is_integer():
        return str(int(val))
    return str(val).strip()


def _extract_var_wmo_id(da: xr.DataArray) -> str | None:
    for key in _WMO_ID_ATTRS:
        val = da.attrs.get(key)
        if val is not None and _id_text(val):
            return _id_text(val)
    return _extract_var_triplet(da)


def _infer_registry_entry(da: xr.DataArray, var_name: str) -> tuple[MeteoParamEntry | None, bool]:
    """Registry entry for a variable, and whether it matched by ID/short name (True) or by
    CF standard_name alone (False). A standard_name does not identify the level, so a
    standard_name-only match must not supply level-specific labels or IDs."""
    wmo_id = _extract_var_wmo_id(da)
    std_name = str(da.attrs.get("standard_name", "")).strip().lower()
    short_attr = str(da.attrs.get("short_name", da.attrs.get("GRIB_shortName", ""))).strip().lower()
    var_lower = var_name.lower()

    for entry in METEO_PARAM_REGISTRY:
        if wmo_id and wmo_id in entry.param_ids:
            return entry, True
    for entry in METEO_PARAM_REGISTRY:
        short_set = {s.lower() for s in entry.short_names}
        if var_lower in short_set or (short_attr and short_attr in short_set):
            return entry, True
    if std_name:
        for entry in METEO_PARAM_REGISTRY:
            if std_name in {s.lower() for s in entry.standard_names}:
                return entry, False
    return None, False


def describe_var_metadata(ds: xr.Dataset, var_name: str) -> dict[str, str | None]:
    """Return CF standard_name, WMO/GRIB ID, units, and display_name for a variable."""
    da = ds[var_name]
    entry, specific = _infer_registry_entry(da, var_name)
    # Labels and IDs only from a specific match; the colourmap only depends on the quantity.
    labelling_entry = entry if specific else None
    standard_name = da.attrs.get("standard_name") or da.attrs.get("GRIB_cfName")
    if standard_name is None and labelling_entry and labelling_entry.standard_names:
        standard_name = labelling_entry.standard_names[0]
    wmo_id = _extract_var_wmo_id(da)
    if wmo_id is None and labelling_entry:
        wmo_id = (
            labelling_entry.param_ids[0]
            if labelling_entry.param_ids
            else (labelling_entry.triplets[0] if labelling_entry.triplets else None)
        )
    units = da.attrs.get("units") or da.attrs.get("GRIB_units")
    display_name = (
        da.attrs.get("long_name")
        or (labelling_entry.display_name if labelling_entry else None)
        or (str(standard_name).replace("_", " ").title() if standard_name else var_name)
    )
    return {
        "standard_name": str(standard_name) if standard_name is not None else None,
        "wmo_id": str(wmo_id) if wmo_id is not None else None,
        "units": str(units) if units is not None else None,
        "display_name": str(display_name),
        "default_cmap": entry.default_cmap if entry else "viridis",
    }


def _build_resolved(ds: xr.Dataset, var_name: str, query: str, reason: str) -> ResolvedParam:
    meta = describe_var_metadata(ds, var_name)
    return ResolvedParam(
        var_name=var_name,
        query=query,
        display_name=meta["display_name"] or var_name,
        standard_name=meta["standard_name"],
        wmo_id=meta["wmo_id"],
        units=meta["units"],
        match_reason=reason,
        default_cmap=meta["default_cmap"] or "viridis",
    )


def _format_candidate_details(ds: xr.Dataset, candidates: list[str]) -> str:
    lines = []
    for name in candidates:
        da = ds[name]
        meta = describe_var_metadata(ds, name)
        dims = ", ".join(f"{d}:{da.sizes[d]}" for d in da.dims)
        lines.append(
            f"  - {name} (dims=[{dims}], standard_name={meta['standard_name']}, "
            f"wmo_id={meta['wmo_id']}, units={meta['units']})"
        )
    return "\n".join(lines)


def _match_by_dataset_attrs(ds: xr.Dataset, query: str) -> tuple[list[str], str]:
    q_stripped = query.strip()
    q_lower = q_stripped.lower()
    triplet = _normalize_triplet(q_stripped)
    is_int = bool(_INT_RE.match(q_stripped))

    if is_int:
        matches = [
            name
            for name, da in ds.data_vars.items()
            if any(_id_text(da.attrs.get(k, "")) == q_stripped for k in _WMO_ID_ATTRS)
        ]
        if matches:
            return [str(m) for m in matches], "wmo_id attribute"

    if triplet is not None:
        matches = [name for name, da in ds.data_vars.items() if _extract_var_triplet(da) == triplet]
        if matches:
            return [str(m) for m in matches], "wmo_triplet attribute"

    for attr_key in _CF_NAME_ATTRS:
        matches = [
            name
            for name, da in ds.data_vars.items()
            if str(da.attrs.get(attr_key, "")).strip().lower() == q_lower
        ]
        if matches:
            return [str(m) for m in matches], f"CF/GRIB {attr_key}"

    return [], ""


def _match_by_cf_xarray(ds: xr.Dataset, query: str) -> list[str]:
    try:
        matched = ds.cf[query]
    except (KeyError, ValueError, AttributeError):
        return []
    if isinstance(matched, xr.DataArray) and matched.name in ds.data_vars:
        return [str(matched.name)]
    return []


def _match_by_registry(ds: xr.Dataset, query: str) -> tuple[list[str], bool]:
    """Variables matching a query via the registry, and whether the match is specific
    (variable name, short name, ID or triplet) rather than via CF standard_name only."""
    q_stripped = query.strip()
    q_lower = q_stripped.lower()
    triplet = _normalize_triplet(q_stripped)

    matching_entries: list[MeteoParamEntry] = []
    for entry in METEO_PARAM_REGISTRY:
        std_set = {s.lower() for s in entry.standard_names}
        short_set = {s.lower() for s in entry.short_names}
        if (
            q_stripped in entry.param_ids
            or (triplet is not None and triplet in entry.triplets)
            or q_lower in std_set
            or q_lower in short_set
        ):
            matching_entries.append(entry)

    if not matching_entries:
        return [], False

    specific_matches: list[str] = []
    std_matches: list[str] = []
    for var_name, da in ds.data_vars.items():
        var_str = str(var_name)
        var_lower = var_str.lower()
        var_wmo = _extract_var_wmo_id(da)
        var_triplet = _extract_var_triplet(da)
        var_short = (
            str(da.attrs.get("short_name", da.attrs.get("GRIB_shortName", ""))).strip().lower()
        )
        var_std = str(da.attrs.get("standard_name", "")).strip().lower()

        for entry in matching_entries:
            short_set = {s.lower() for s in entry.short_names}
            std_set = {s.lower() for s in entry.standard_names}
            if (
                var_lower in short_set
                or (var_short and var_short in short_set)
                or (var_wmo is not None and var_wmo in entry.param_ids)
                or (var_triplet is not None and var_triplet in entry.triplets)
            ):
                if var_str not in specific_matches:
                    specific_matches.append(var_str)
                break
            if var_std in std_set and var_str not in std_matches:
                std_matches.append(var_str)
    if specific_matches:
        return specific_matches, True
    return std_matches, False


def resolve_param(ds: xr.Dataset, query: str) -> ResolvedParam:
    """Resolve a single parameter name, CF standard_name, or WMO/GRIB ID to a variable."""
    data_vars = [str(k) for k in ds.data_vars]
    if not data_vars:
        raise ParameterResolutionError("Dataset contains no data variables.")

    # 1. Exact variable name
    if query in ds.data_vars:
        return _build_resolved(ds, query, query, "exact variable name")

    # 2. Case-insensitive variable name
    ci_matches = [v for v in data_vars if v.lower() == query.strip().lower()]
    if len(ci_matches) == 1:
        return _build_resolved(ds, ci_matches[0], query, "variable name (case-insensitive)")

    # 3. Direct dataset attributes (WMO ID, GRIB2 triplet, CF standard_name / long_name)
    attr_matches, reason = _match_by_dataset_attrs(ds, query)
    if len(attr_matches) == 1:
        return _build_resolved(ds, attr_matches[0], query, reason)
    if len(attr_matches) > 1:
        raise ParameterResolutionError(
            f"Parameter '{query}' matched multiple variables via {reason}:\n"
            f"{_format_candidate_details(ds, attr_matches)}\n"
            "Specify one of the exact variable names above."
        )

    # 4. cf_xarray lookup
    cf_matches = _match_by_cf_xarray(ds, query)
    if len(cf_matches) == 1:
        return _build_resolved(ds, cf_matches[0], query, "cf_xarray")

    # 5. Built-in WMO <-> CF registry crosswalk
    reg_matches, specific = _match_by_registry(ds, query)
    if len(reg_matches) == 1:
        reason = "WMO/CF registry crosswalk"
        if not specific and (_INT_RE.match(query) or _normalize_triplet(query)):
            # e.g. `-p 167` (2 m temperature) matching any `air_temperature` variable.
            reason += " via standard_name only (level not verified)"
        return _build_resolved(ds, reg_matches[0], query, reason)
    if len(reg_matches) > 1:
        raise ParameterResolutionError(
            f"Parameter '{query}' is ambiguous across dataset variables:\n"
            f"{_format_candidate_details(ds, reg_matches)}\n"
            "Specify an exact variable name or a level-specific WMO paramId."
        )

    available = _format_candidate_details(ds, data_vars[:20])
    extra = f"\n  ... ({len(data_vars) - 20} more)" if len(data_vars) > 20 else ""
    raise ParameterResolutionError(
        f"Could not resolve parameter '{query}' as a variable name, CF name, or WMO ID.\n"
        f"Available variables:\n{available}{extra}"
    )


def resolve_params(ds: xr.Dataset, queries: list[str]) -> list[ResolvedParam]:
    """Resolve a list of parameter queries, preserving order and rejecting duplicates."""
    if not queries:
        raise ParameterResolutionError("At least one parameter (-p / --param) must be specified.")
    resolved: list[ResolvedParam] = []
    seen: set[str] = set()
    for q in queries:
        item = resolve_param(ds, q)
        if item.var_name in seen:
            raise ParameterResolutionError(
                f"Parameter '{q}' resolved to '{item.var_name}', which was already selected."
            )
        seen.add(item.var_name)
        resolved.append(item)
    return resolved
