"""End-to-end GIF rendering tests across Zarr, Icechunk, Kerchunk, GOES, AIFS, and MOGREPS-G."""

from __future__ import annotations

from pathlib import Path

import xarray as xr
from PIL import Image

from ziphy.render import RenderConfig, create_gif
from ziphy.store import StoreOptions


def _assert_valid_gif(path: Path, expected_frames: int) -> None:
    assert path.exists()
    assert path.stat().st_size > 0
    with Image.open(path) as img:
        assert img.format == "GIF"
        assert getattr(img, "is_animated", False) is (expected_frames > 1)
        assert img.n_frames == expected_frames


def test_render_multiplot_zarr_v3_with_wmo_cf_and_date_range(
    tmp_path: Path,
    surface_zarr_v3_path: Path,
) -> None:
    out = tmp_path / "multi_surface.gif"
    res = create_gif(
        surface_zarr_v3_path,
        RenderConfig(
            params=["167", "air_pressure_at_mean_sea_level", "0-1-8"],
            output=out,
            time_dim="time",
            start_date="2026-12-01T12:00",
            end_date="2026-12-03T00:00",
            dpi=72,
        ),
    )
    # Times: Dec 01 12:00, Dec 02 00:00, Dec 02 12:00, Dec 03 00:00 -> 4 frames
    assert res.mode == "multi_param"
    assert res.n_panels == 3
    assert res.n_frames == 4
    _assert_valid_gif(out, expected_frames=4)


def test_render_mogreps_18_realizations_zarr_v2(
    tmp_path: Path,
    mogreps_zarr_v2_path: Path,
) -> None:
    out = tmp_path / "mogreps_18.gif"
    res = create_gif(
        mogreps_zarr_v2_path,
        RenderConfig(
            params=["167"],
            output=out,
            time_dim="time",
            dpi=72,
            coastlines=False,
        ),
    )
    assert res.mode == "ensemble_grid"
    assert res.realization_dim == "realization"
    assert res.n_panels == 18
    assert res.n_frames == 4
    _assert_valid_gif(out, expected_frames=4)


def test_render_aifs_ensemble_and_reduced_multiparam(
    tmp_path: Path,
    aifs_ensemble_dataset: xr.Dataset,
) -> None:
    out_ens = tmp_path / "aifs_ens.gif"
    res_ens = create_gif(
        aifs_ensemble_dataset,
        RenderConfig(
            params=["air_temperature"],
            output=out_ens,
            time_dim="lead_time",
            start_date="2026-12-04T06:00",
            end_date="2026-12-04T18:00",
            isel={"init_time": 0},
            dpi=72,
            coastlines=False,
        ),
    )
    assert res_ens.mode == "ensemble_grid"
    assert res_ens.n_panels == 6
    assert res_ens.n_frames == 3
    _assert_valid_gif(out_ens, expected_frames=3)

    out_multi = tmp_path / "aifs_multi_mean.gif"
    res_multi = create_gif(
        aifs_ensemble_dataset,
        RenderConfig(
            params=["167", "129"],
            output=out_multi,
            time_dim="lead_time",
            reduce="mean",
            sel={"pressure_level": 500},
            isel={"init_time": 1},
            dpi=72,
            coastlines=False,
        ),
    )
    assert res_multi.mode == "multi_param"
    assert res_multi.n_panels == 2
    assert res_multi.n_frames == 5
    _assert_valid_gif(out_multi, expected_frames=5)


def test_render_goes_geostationary_and_raw_fallback(
    tmp_path: Path,
    goes_geostationary_dataset: xr.Dataset,
) -> None:
    out_geo = tmp_path / "goes_geo.gif"
    res_geo = create_gif(
        goes_geostationary_dataset,
        RenderConfig(
            params=["toa_brightness_temperature"],
            output=out_geo,
            time_dim="t",
            projection="auto",
            dpi=72,
            coastlines=False,
        ),
    )
    assert res_geo.n_frames == 4
    _assert_valid_gif(out_geo, expected_frames=4)

    out_raw = tmp_path / "goes_raw.gif"
    res_raw = create_gif(
        goes_geostationary_dataset,
        RenderConfig(
            params=["CMI_C13"],
            output=out_raw,
            time_dim="t",
            projection="none",
            dpi=72,
        ),
    )
    assert res_raw.n_frames == 4
    _assert_valid_gif(out_raw, expected_frames=4)


def test_render_from_icechunk_and_kerchunk(
    tmp_path: Path,
    icechunk_repo_path: Path,
    virtual_icechunk_repo_path: Path,
    kerchunk_json_path: Path,
) -> None:
    out_ic = tmp_path / "icechunk_dev.gif"
    res_ic = create_gif(
        icechunk_repo_path,
        RenderConfig(
            params=["167"],
            output=out_ic,
            time_dim="time",
            start_date="2026-12-02",
            end_date="2026-12-03",
            dpi=72,
            coastlines=False,
        ),
        store_options=StoreOptions(branch="dev"),
    )
    assert res_ic.n_frames == 4
    _assert_valid_gif(out_ic, expected_frames=4)

    out_vic = tmp_path / "virtual_icechunk.gif"
    res_vic = create_gif(
        virtual_icechunk_repo_path,
        RenderConfig(
            params=["air_temperature"],
            output=out_vic,
            time_dim="time",
            max_frames=3,
            dpi=72,
            coastlines=False,
        ),
    )
    assert res_vic.n_frames == 3
    _assert_valid_gif(out_vic, expected_frames=3)

    out_kc = tmp_path / "kerchunk.gif"
    res_kc = create_gif(
        kerchunk_json_path,
        RenderConfig(
            params=["air_temperature", "msl"],
            output=out_kc,
            time_dim="time",
            max_frames=3,
            dpi=72,
            coastlines=False,
        ),
    )
    assert res_kc.n_frames == 3
    _assert_valid_gif(out_kc, expected_frames=3)
