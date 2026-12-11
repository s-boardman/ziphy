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


def test_static_region_has_identical_colours_across_frames(tmp_path: Path) -> None:
    """Data that does not change between frames must render to identical pixels in every frame.

    Quantising each frame to its own palette shifts colours frame to frame (visible shimmer
    under a fixed colourbar).
    """
    import numpy as np
    import pandas as pd

    # Two panels with different colourmaps give > 256 colours, so quantisation is lossy
    # (as in real frames with coastlines, text and a colourbar).
    n_t, n_lat, n_lon = 4, 60, 120
    rng = np.random.default_rng(1)
    gradient = np.tile(np.linspace(0.0, 1.0, n_lon // 2), (n_lat, 1))
    data = np.empty((n_t, n_lat, n_lon), dtype="float32")
    for t in range(n_t):
        data[t, :, : n_lon // 2] = gradient  # static left half
        data[t, :, n_lon // 2 :] = rng.random((n_lat, n_lon // 2))  # changing right half
    ds = xr.Dataset(
        {
            "field_a": (("time", "lat", "lon"), data, {"units": "1"}),
            "field_b": (("time", "lat", "lon"), data[:, ::-1, :], {"units": "1"}),
        },
        coords={
            "time": pd.date_range("2026-01-01", periods=n_t, freq="h"),
            "lat": np.linspace(-10.0, 10.0, n_lat),
            "lon": np.linspace(0.0, 39.0, n_lon),
        },
    )
    out = tmp_path / "static.gif"
    create_gif(
        ds,
        RenderConfig(
            params=["field_a", "field_b"],
            output=out,
            time_dim="time",
            projection="none",
            cmaps=["viridis", "magma"],
            vmin=0.0,
            vmax=1.0,
            dpi=72,
            figsize=(10.0, 4.0),
        ),
    )

    frames = []
    with Image.open(out) as img:
        for i in range(img.n_frames):
            img.seek(i)
            frames.append(np.asarray(img.convert("RGB")))
    h, w, _ = frames[0].shape
    # Central band of the static (left) half of each panel.
    rows = slice(int(0.35 * h), int(0.65 * h))
    crops = [(rows, slice(int(0.08 * w), int(0.2 * w))), (rows, slice(int(0.58 * w), int(0.7 * w)))]
    for frame in frames[1:]:
        for crop in crops:
            np.testing.assert_array_equal(frame[crop], frames[0][crop])


def _spiky_dataset(n_t: int, spike_frame: int):
    import numpy as np
    import pandas as pd

    data = np.random.default_rng(2).random((n_t, 6, 8)).astype("float32")
    data[:, 0, 0], data[:, 0, 1] = 0.0, 1.0  # every frame spans exactly [0, 1] ...
    data[spike_frame, 2, 3] = 10.0  # ... except one spike
    return xr.Dataset(
        {"field": (("time", "lat", "lon"), data)},
        coords={
            "time": pd.date_range("2026-01-01", periods=n_t, freq="h"),
            "lat": np.linspace(-10.0, 10.0, 6),
            "lon": np.linspace(0.0, 14.0, 8),
        },
    )


def test_clipping_reported_when_unsampled_frame_exceeds_bounds(tmp_path: Path) -> None:
    # Colour bounds sample frames [0, 2, 5, 8, 10, 13, 16, 19]; frame 1 is not sampled.
    res = create_gif(
        _spiky_dataset(20, spike_frame=1),
        RenderConfig(params=["field"], output=tmp_path / "c.gif", projection="none", dpi=50),
    )
    assert res.clipped_frames == 1


def test_no_clipping_when_all_frames_sampled(tmp_path: Path) -> None:
    res = create_gif(
        _spiky_dataset(6, spike_frame=1),
        RenderConfig(params=["field"], output=tmp_path / "c.gif", projection="none", dpi=50),
    )
    assert res.clipped_frames == 0


def test_no_false_clipping_for_float64_data(tmp_path: Path) -> None:
    """Bounds come from float64 data but frames are drawn as float32; rounding the maximum
    up must not be reported as clipping."""
    import numpy as np
    import pandas as pd

    for seed in range(10):
        data = np.random.default_rng(seed).random((4, 6, 8)) * 300.0  # float64
        ds = xr.Dataset(
            {"field": (("time", "lat", "lon"), data)},
            coords={
                "time": pd.date_range("2026-01-01", periods=4, freq="h"),
                "lat": np.linspace(-10.0, 10.0, 6),
                "lon": np.linspace(0.0, 14.0, 8),
            },
        )
        res = create_gif(
            ds, RenderConfig(params=["field"], output=tmp_path / "f.gif", projection="none", dpi=30)
        )
        assert res.clipped_frames == 0, seed


def test_no_clipping_reported_for_explicit_bounds_or_robust(tmp_path: Path) -> None:
    ds = _spiky_dataset(20, spike_frame=1)
    explicit = create_gif(
        ds,
        RenderConfig(
            params=["field"], output=tmp_path / "e.gif", projection="none", vmin=0, vmax=1, dpi=50
        ),
    )
    robust = create_gif(
        ds,
        RenderConfig(
            params=["field"], output=tmp_path / "r.gif", projection="none", robust=True, dpi=50
        ),
    )
    assert explicit.clipped_frames == 0
    assert robust.clipped_frames == 0


def test_render_title_includes_valid_time_and_fixed_coords(
    tmp_path: Path, sharded_zarr_path: Path, monkeypatch
) -> None:
    import ziphy.render as render_mod

    titles: list[str] = []
    original = render_mod.figure_to_quantized_frame

    def capture(fig, **kwargs):
        titles.append(fig.get_suptitle())
        return original(fig, **kwargs)

    monkeypatch.setattr(render_mod, "figure_to_quantized_frame", capture)
    create_gif(
        sharded_zarr_path,
        RenderConfig(
            params=["air_temperature"],
            output=tmp_path / "t.gif",
            time_dim="forecast_period",
            isel={"forecast_reference_time": -1},
            sel={"pressure": 85000},
            realization=0,
            projection="none",
            dpi=50,
        ),
        store_options=StoreOptions(group="multi_level/pressure"),
    )
    assert titles[1].splitlines()[0].endswith("2023-02-01 00:00Z (+6h)")
    assert "Air Temperature" in titles[1]
    assert "Run 2023-01-31 18:00Z" in titles[1]
    assert "pressure 85000 Pa" in titles[1]
    assert "member 0" in titles[1]


def test_render_title_names_ensemble_reduction(
    tmp_path: Path, sharded_zarr_path: Path, monkeypatch
) -> None:
    import ziphy.render as render_mod

    titles: list[str] = []
    original = render_mod.figure_to_quantized_frame

    def capture(fig, **kwargs):
        titles.append(fig.get_suptitle())
        return original(fig, **kwargs)

    monkeypatch.setattr(render_mod, "figure_to_quantized_frame", capture)
    create_gif(
        sharded_zarr_path,
        RenderConfig(
            params=["air_temperature"],
            output=tmp_path / "m.gif",
            time_dim="forecast_period",
            isel={"forecast_reference_time": -1},
            sel={"pressure": 85000},
            reduce="mean",
            projection="none",
            dpi=50,
        ),
        store_options=StoreOptions(group="multi_level/pressure"),
    )
    assert "ensemble mean" in titles[0]


def test_render_title_lists_only_pinned_dimensions(tmp_path: Path, monkeypatch) -> None:
    """Auxiliary coordinates along a pinned dimension (dynamical.org's
    `expected_forecast_length` along init_time) are not selections and must not appear."""
    import numpy as np
    import pandas as pd
    import ziphy.render as render_mod

    ds = xr.Dataset(
        {"t2m": (("init_time", "lead_time", "lat", "lon"), np.zeros((2, 2, 3, 4), "float32"))},
        coords={
            "init_time": pd.date_range("2026-12-05", periods=2, freq="6h"),
            "lead_time": pd.to_timedelta([0, 6], unit="h"),
            "expected_forecast_length": ("init_time", pd.to_timedelta([360, 360], unit="h")),
            "lat": np.linspace(50.0, 52.0, 3),
            "lon": np.linspace(0.0, 3.0, 4),
        },
    )
    titles: list[str] = []
    original = render_mod.figure_to_quantized_frame

    def capture(fig, **kwargs):
        titles.append(fig.get_suptitle())
        return original(fig, **kwargs)

    monkeypatch.setattr(render_mod, "figure_to_quantized_frame", capture)
    create_gif(
        ds,
        RenderConfig(
            params=["t2m"],
            output=tmp_path / "p.gif",
            time_dim="lead_time",
            isel={"init_time": 0},
            projection="none",
            dpi=50,
        ),
    )
    assert "Run 2026-12-05 00:00Z" in titles[0]
    assert "expected_forecast_length" not in titles[0]


def test_one_sided_bound_on_all_nan_data_is_not_reversed() -> None:
    import numpy as np
    from ziphy.prep import compute_color_bounds

    empty = xr.DataArray(np.full((2, 3), np.nan), dims=("time", "x"))
    lo, hi = compute_color_bounds(empty, "time", vmin=5.0)
    assert lo == 5.0 and hi > lo
    lo, hi = compute_color_bounds(empty, "time", vmax=-5.0)
    assert hi == -5.0 and lo < hi


def test_vmin_above_data_maximum_is_a_clear_error() -> None:
    """A one-sided --vmin above the data must not silently produce a reversed colour scale."""
    import numpy as np
    import pytest
    from ziphy.prep import compute_color_bounds

    da = xr.DataArray(np.linspace(0.0, 1.0, 8).reshape(2, 2, 2), dims=("time", "y", "x"))
    with pytest.raises(ValueError, match="--vmin 5"):
        compute_color_bounds(da, "time", vmin=5.0)
    with pytest.raises(ValueError, match="must be less than"):
        compute_color_bounds(da, "time", vmin=2.0, vmax=1.0)


def test_coarsen_zero_still_means_auto() -> None:
    """Only a stride of 1 or more is an explicit request; 0 keeps the auto-downsampling."""
    import numpy as np
    from ziphy.prep import downsample_spatial

    da = xr.DataArray(np.zeros((1000, 1200), "float32"), dims=("lat", "lon"))
    assert downsample_spatial(da, "lat", "lon", coarsen=0, max_pixels=900).shape == (500, 600)


def test_coarsen_one_keeps_full_resolution() -> None:
    """`--coarsen 1` asks for no striding; it must override the --max-pixels auto-downsampling."""
    import numpy as np
    from ziphy.prep import downsample_spatial

    da = xr.DataArray(np.zeros((1000, 1200)), dims=("lat", "lon"))
    assert downsample_spatial(da, "lat", "lon", coarsen=1, max_pixels=900).shape == (1000, 1200)
    assert downsample_spatial(da, "lat", "lon", max_pixels=900).shape == (500, 600)


def test_ensemble_grid_reads_each_chunk_once_per_frame(tmp_path: Path, monkeypatch) -> None:
    """When one stored chunk holds all members, a frame must read it once, not once per member."""
    import numpy as np
    import pandas as pd
    import zarr.codecs

    n_t, n_m = 4, 6
    ds = xr.Dataset(
        {"t2m": (("time", "member", "lat", "lon"), np.random.rand(n_t, n_m, 5, 6).astype("f4"))},
        coords={
            "time": pd.date_range("2026-01-01", periods=n_t, freq="h"),
            "member": np.arange(n_m),
            "lat": np.linspace(0.0, 4.0, 5),
            "lon": np.linspace(0.0, 5.0, 6),
        },
    )
    path = tmp_path / "ens.zarr"
    ds.to_zarr(
        path, zarr_format=3, consolidated=False, encoding={"t2m": {"chunks": (1, n_m, 5, 6)}}
    )

    # Count chunk decompressions at the codec: zarr reads local chunks through a fast path
    # that bypasses store wrappers, but every chunk read is decoded once (the async decode
    # path delegates to `_decode_sync`).
    decodes: list[int] = []
    original_sync = zarr.codecs.ZstdCodec._decode_sync
    data_chunk_bytes = n_m * 5 * 6 * 4  # only count t2m chunks, not coordinate arrays

    def counting_sync(self, *args, **kwargs):
        out = original_sync(self, *args, **kwargs)
        if len(out) == data_chunk_bytes:
            decodes.append(1)
        return out

    monkeypatch.setattr(zarr.codecs.ZstdCodec, "_decode_sync", counting_sync)
    store = path
    create_gif(
        store,
        RenderConfig(
            params=["t2m"], output=tmp_path / "e.gif", time_dim="time", projection="none", dpi=40
        ),
    )
    # 4 chunks for the colour range + 4 frames x 1 chunk. Per-member reads would be ~4 + 4 x 6.
    assert decodes, "no chunk decodes recorded: the test is not observing reads"
    # Each of the 4 time chunks holds all 6 members. Colour range: 4 decodes; frames 1..3: 3
    # (frame 0 is reused from the colour-range read).
    # Reading members one by one decodes each chunk 6 times per frame (4 + 6 + 3 x 6 = 28).
    assert len(decodes) == 2 * n_t - 1


def test_color_bounds_centred_on_zero_for_signed_data() -> None:
    import numpy as np
    from ziphy.prep import compute_color_bounds

    signed = xr.DataArray(np.array([[-2.0, 5.0]]), dims=("time", "x"))
    positive = xr.DataArray(np.array([[1.0, 5.0]]), dims=("time", "x"))
    assert compute_color_bounds(signed, "time", center_zero=True) == (-5.0, 5.0)
    assert compute_color_bounds(positive, "time", center_zero=True) == (1.0, 5.0)
    assert compute_color_bounds(signed, "time") == (-2.0, 5.0)


def test_explicit_colourmap_keeps_data_range(tmp_path: Path, monkeypatch) -> None:
    """Centring is part of the default; an explicit --cmap keeps the plain data range."""
    import numpy as np
    import pandas as pd
    import ziphy.render as render_mod

    ds = xr.Dataset(
        {"u10": (("time", "lat", "lon"), np.linspace(-2.0, 5.0, 2 * 3 * 4).reshape(2, 3, 4))},
        coords={
            "time": pd.date_range("2026-01-01", periods=2, freq="h"),
            "lat": [0.0, 1.0, 2.0],
            "lon": [0.0, 1.0, 2.0, 3.0],
        },
    )
    clims = []
    original = render_mod.figure_to_quantized_frame

    def capture(fig, **kwargs):
        clims.append(fig.axes[0].collections[0].get_clim())
        return original(fig, **kwargs)

    monkeypatch.setattr(render_mod, "figure_to_quantized_frame", capture)
    create_gif(
        ds,
        RenderConfig(
            params=["u10"], output=tmp_path / "u.gif", projection="none", dpi=40, cmap="RdBu_r"
        ),
    )
    assert clims[0] == (-2.0, 5.0)


def test_diverging_default_colourmap_is_centred_on_zero(tmp_path: Path, monkeypatch) -> None:
    """u-wind defaults to RdBu_r; white must mean calm, so the auto range is symmetric."""
    import numpy as np
    import pandas as pd
    import ziphy.render as render_mod

    ds = xr.Dataset(
        {"u10": (("time", "lat", "lon"), np.linspace(-2.0, 5.0, 2 * 3 * 4).reshape(2, 3, 4))},
        coords={
            "time": pd.date_range("2026-01-01", periods=2, freq="h"),
            "lat": [0.0, 1.0, 2.0],
            "lon": [0.0, 1.0, 2.0, 3.0],
        },
    )
    clims = []
    original = render_mod.figure_to_quantized_frame

    def capture(fig, **kwargs):
        clims.append(fig.axes[0].collections[0].get_clim())
        return original(fig, **kwargs)

    monkeypatch.setattr(render_mod, "figure_to_quantized_frame", capture)
    create_gif(
        ds, RenderConfig(params=["u10"], output=tmp_path / "u.gif", projection="none", dpi=40)
    )
    assert clims[0] == (-5.0, 5.0)


def test_compute_color_bounds_reuses_first_frame() -> None:
    import numpy as np
    import pandas as pd
    from ziphy.prep import compute_color_bounds_and_first_frame

    da = xr.DataArray(
        np.arange(24, dtype=np.float32).reshape(4, 2, 3),
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2026-01-01", periods=4, freq="h")},
    )
    lo, hi, first = compute_color_bounds_and_first_frame(da, "time")
    assert (lo, hi) == (0.0, 23.0)
    assert first is not None
    assert np.array_equal(first.values, da.isel(time=0).values)

    lo2, hi2, first2 = compute_color_bounds_and_first_frame(da, "time", vmin=1.0, vmax=20.0)
    assert (lo2, hi2) == (1.0, 20.0)
    assert first2 is None


def test_chunked_multibatch_prefetch_renders_all_frames(tmp_path: Path) -> None:
    import numpy as np
    import pandas as pd
    from ziphy.render import _frame_batch_size

    # 36 frames > _MAX_BATCH_FRAMES (32) with time chunk 6 exercises multi-batch prefetching.
    da = xr.DataArray(
        np.linspace(270.0, 300.0, 36 * 4 * 5, dtype=np.float32).reshape(36, 4, 5),
        dims=("time", "lat", "lon"),
        coords={
            "time": pd.date_range("2026-01-01", periods=36, freq="h"),
            "lat": [0.0, 1.0, 2.0, 3.0],
            "lon": [0.0, 1.0, 2.0, 3.0, 4.0],
        },
    ).chunk({"time": 6, "lat": 4, "lon": 5})

    assert _frame_batch_size([da], "time") == 30

    ds = xr.Dataset({"t2m": da})
    out = tmp_path / "multibatch.gif"
    res = create_gif(
        ds,
        RenderConfig(params=["t2m"], output=out, projection="none", dpi=40, coastlines=False),
    )
    assert res.n_frames == 36
    _assert_valid_gif(out, expected_frames=36)


def test_warns_on_unfavourable_chunking(tmp_path: Path) -> None:
    import warnings

    import numpy as np
    import pandas as pd

    # 1. Pinned dim chunk > 1 and large time chunk (> 32)
    da_bad = xr.DataArray(
        np.zeros((4, 40, 4, 5), dtype=np.float32),
        dims=("init_time", "lead_time", "lat", "lon"),
        coords={
            "init_time": pd.date_range("2026-01-01", periods=4, freq="D"),
            "lead_time": pd.timedelta_range("0h", periods=40, freq="h"),
            "lat": [0.0, 1.0, 2.0, 3.0],
            "lon": [0.0, 1.0, 2.0, 3.0, 4.0],
        },
    ).chunk({"init_time": 4, "lead_time": 40, "lat": 4, "lon": 5})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        create_gif(
            xr.Dataset({"t2m": da_bad}),
            RenderConfig(
                params=["t2m"],
                output=tmp_path / "bad_chunks.gif",
                time_dim="lead_time",
                isel={"init_time": 0},
                max_frames=4,
                projection="none",
                dpi=40,
                coastlines=False,
            ),
        )
    chunk_msgs = [str(w.message) for w in caught if "chunked unfavourably" in str(w.message)]
    assert len(chunk_msgs) == 1
    assert "pinned dimension 'init_time' has chunk size 4" in chunk_msgs[0]
    assert "'lead_time' has 40 steps per chunk" in chunk_msgs[0]

    # 2. Well-chunked store (init_time=1, time=4, single spatial chunk) emits no chunking warning
    da_good = da_bad.chunk({"init_time": 1, "lead_time": 4, "lat": 4, "lon": 5})
    with warnings.catch_warnings(record=True) as caught_good:
        warnings.simplefilter("always")
        create_gif(
            xr.Dataset({"t2m": da_good}),
            RenderConfig(
                params=["t2m"],
                output=tmp_path / "good_chunks.gif",
                time_dim="lead_time",
                isel={"init_time": 0},
                max_frames=4,
                projection="none",
                dpi=40,
                coastlines=False,
            ),
        )
    assert not [w for w in caught_good if "chunked unfavourably" in str(w.message)]


def test_chunk_warning_handles_reduced_dims_mixed_spatial_and_sharded_downsampling(
    tmp_path: Path,
) -> None:
    import warnings

    import numpy as np
    import pandas as pd

    times = pd.date_range("2026-01-01", periods=2, freq="h")

    # Mixed spatial dims + reduced realization dim: neither should trigger pinned-dim warnings.
    da_latlon = xr.DataArray(
        np.zeros((2, 6, 4, 5), dtype=np.float32),
        dims=("time", "member", "lat", "lon"),
        coords={
            "time": times,
            "member": np.arange(6),
            "lat": np.arange(4.0),
            "lon": np.arange(5.0),
        },
    ).chunk({"time": 1, "member": 6, "lat": 4, "lon": 5})
    da_yx = xr.DataArray(
        np.zeros((2, 6, 4, 5), dtype=np.float32),
        dims=("time", "member", "y", "x"),
        coords={"time": times, "member": np.arange(6), "y": np.arange(4.0), "x": np.arange(5.0)},
    ).chunk({"time": 1, "member": 6, "y": 4, "x": 5})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        create_gif(
            xr.Dataset({"a": da_latlon, "b": da_yx}),
            RenderConfig(
                params=["a", "b"],
                output=tmp_path / "mixed_reduced.gif",
                time_dim="time",
                reduce="mean",
                projection="none",
                dpi=40,
                coastlines=False,
            ),
        )
    assert not [w for w in caught if "chunked unfavourably" in str(w.message)]

    # Sharded variable with 10x10 shards on 100x100 grid (100 shards > 64), even with coarsen=5.
    da_sharded = xr.DataArray(
        np.zeros((2, 100, 100), dtype=np.float32),
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": np.arange(100.0), "lon": np.arange(100.0)},
    ).chunk({"time": 1, "lat": 5, "lon": 5})
    da_sharded.encoding["shards"] = (1, 10, 10)

    with warnings.catch_warnings(record=True) as caught_shard:
        warnings.simplefilter("always")
        create_gif(
            xr.Dataset({"s": da_sharded}),
            RenderConfig(
                params=["s"],
                output=tmp_path / "sharded_warn.gif",
                time_dim="time",
                coarsen=5,
                projection="none",
                dpi=40,
                coastlines=False,
            ),
        )
    shard_msgs = [str(w.message) for w in caught_shard if "chunked unfavourably" in str(w.message)]
    assert len(shard_msgs) == 1
    assert "100 spatial shards per frame" in shard_msgs[0]


def test_batch_cap_and_zero_boundary_rereads(tmp_path: Path, monkeypatch) -> None:
    import numpy as np
    import pandas as pd
    import zarr.codecs
    from ziphy.render import _MAX_BATCH_FRAMES, _frame_batch_size

    # 64-step time chunk must not exceed _MAX_BATCH_FRAMES (32).
    da_big_chunk = xr.DataArray(
        np.zeros((80, 4, 5), dtype=np.float32),
        dims=("time", "lat", "lon"),
    ).chunk({"time": 64, "lat": 4, "lon": 5})
    assert _frame_batch_size([da_big_chunk], "time") == _MAX_BATCH_FRAMES

    # Multi-parameter variables with 6-step and 8-step time chunks align to LCM (24).
    da_6 = xr.DataArray(
        np.zeros((80, 4, 5), dtype=np.float32),
        dims=("time", "lat", "lon"),
    ).chunk({"time": 6, "lat": 4, "lon": 5})
    da_8 = xr.DataArray(
        np.zeros((80, 4, 5), dtype=np.float32),
        dims=("time", "lat", "lon"),
    ).chunk({"time": 8, "lat": 4, "lon": 5})
    da_7 = xr.DataArray(
        np.zeros((80, 4, 5), dtype=np.float32),
        dims=("time", "lat", "lon"),
    ).chunk({"time": 7, "lat": 4, "lon": 5})
    assert _frame_batch_size([da_6, da_8], "time") == 24
    # When LCM (56) exceeds _MAX_BATCH_FRAMES (32), fall back to best fitting chunk (8 -> 32).
    assert _frame_batch_size([da_7, da_8], "time") == 32

    # 40 frames with time chunk 16 -> batches [1, 32) and [32, 40) align to chunks [0..16),
    # [16..32), [32..40) with zero boundary rereads (3 decodes total with explicit vmin/vmax).
    n_t = 40
    ds = xr.Dataset(
        {"t2m": (("time", "lat", "lon"), np.random.rand(n_t, 5, 6).astype("f4"))},
        coords={
            "time": pd.date_range("2026-01-01", periods=n_t, freq="h"),
            "lat": np.linspace(0.0, 4.0, 5),
            "lon": np.linspace(0.0, 5.0, 6),
        },
    )
    path = tmp_path / "boundary.zarr"
    ds.to_zarr(path, zarr_format=3, consolidated=False, encoding={"t2m": {"chunks": (16, 5, 6)}})

    decodes: list[int] = []
    original_sync = zarr.codecs.ZstdCodec._decode_sync

    def counting_sync(self, *args, **kwargs):
        out = original_sync(self, *args, **kwargs)
        if len(out) >= 8 * 5 * 6 * 4:  # count 8- or 16-step t2m chunks, not coords
            decodes.append(len(out))
        return out

    monkeypatch.setattr(zarr.codecs.ZstdCodec, "_decode_sync", counting_sync)
    create_gif(
        path,
        RenderConfig(
            params=["t2m"],
            output=tmp_path / "boundary.gif",
            time_dim="time",
            vmin=0.0,
            vmax=1.0,
            projection="none",
            dpi=40,
            coastlines=False,
        ),
    )
    # 3 chunks: [0..16), [16..32), [32..40). With anchor at 0, batch [1..32) + [32..40)
    # decodes each chunk at most once (chunk 0 is decoded for frame 0 + batch [1..32) = 4 max,
    # never re-reading [16..32) across the batch boundary).
    assert len(decodes) <= 4
