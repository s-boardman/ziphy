"""CLI tests for ziphy inspect and ziphy render."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from typer.testing import CliRunner
from ziphy.cli import app

runner = CliRunner()


def test_cli_inspect_icechunk_and_zarr(
    surface_zarr_v3_path: Path,
    icechunk_repo_path: Path,
) -> None:
    res = runner.invoke(app, ["inspect", str(surface_zarr_v3_path)])
    assert res.exit_code == 0, res.output
    assert "air_temperature" in res.output
    assert "167" in res.output

    res_ic = runner.invoke(app, ["inspect", str(icechunk_repo_path), "--tag", "v1.0"])
    assert res_ic.exit_code == 0, res_ic.output
    assert "tag=v1.0" in res_ic.output


def test_cli_render_with_date_range_wmo_and_cf(
    tmp_path: Path,
    surface_zarr_v3_path: Path,
    mogreps_zarr_v2_path: Path,
) -> None:
    out_gif = tmp_path / "cli_multi.gif"
    res = runner.invoke(
        app,
        [
            "render",
            str(surface_zarr_v3_path),
            "-p",
            "167",
            "-p",
            "air_pressure_at_mean_sea_level",
            "-t",
            "time",
            "--start-date",
            "2026-12-01",
            "--end-date",
            "2026-12-02",
            "--no-coastlines",
            "--dpi",
            "72",
            "-o",
            str(out_gif),
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_gif.exists()
    with Image.open(out_gif) as img:
        assert img.n_frames == 4

    out_ens = tmp_path / "cli_ens.gif"
    res_ens = runner.invoke(
        app,
        [
            "render",
            str(mogreps_zarr_v2_path),
            "-p",
            "167",
            "-t",
            "time",
            "--max-realizations",
            "4",
            "--no-coastlines",
            "--dpi",
            "72",
            "-o",
            str(out_ens),
        ],
    )
    assert res_ens.exit_code == 0, res_ens.output
    assert out_ens.exists()
    with Image.open(out_ens) as img:
        assert img.n_frames == 4


def test_cli_render_reports_errors_cleanly(
    tmp_path: Path,
    mogreps_zarr_v2_path: Path,
) -> None:
    res = runner.invoke(
        app,
        [
            "render",
            str(mogreps_zarr_v2_path),
            "-p",
            "nonexistent",
            "-o",
            str(tmp_path / "bad.gif"),
        ],
    )
    assert res.exit_code == 1


def test_inspect_empty_root_suggests_groups(sharded_zarr_path: Path) -> None:
    res = runner.invoke(app, ["inspect", str(sharded_zarr_path)])
    assert res.exit_code == 0, res.output
    assert "--group multi_level/pressure" in res.output


def test_inspect_header_shows_group(sharded_zarr_path: Path) -> None:
    res = runner.invoke(app, ["inspect", str(sharded_zarr_path), "--group", "multi_level/pressure"])
    assert res.exit_code == 0, res.output
    assert "Group: multi_level/pressure" in res.output


def test_render_empty_root_suggests_groups(tmp_path: Path, sharded_zarr_path: Path) -> None:
    res = runner.invoke(
        app,
        ["render", str(sharded_zarr_path), "-p", "air_temperature", "-o", str(tmp_path / "x.gif")],
    )
    assert res.exit_code == 1
    assert "--group multi_level/pressure" in res.output


def test_render_warns_when_frames_are_clipped(tmp_path: Path) -> None:
    import numpy as np
    import pandas as pd
    import xarray as xr

    data = np.random.default_rng(2).random((20, 6, 8)).astype("float32")
    data[:, 0, 0], data[:, 0, 1] = 0.0, 1.0
    data[1, 2, 3] = 10.0  # frame 1 is not among the 8 sampled frames
    ds = xr.Dataset(
        {"field": (("time", "lat", "lon"), data)},
        coords={
            "time": pd.date_range("2026-01-01", periods=20, freq="h"),
            "lat": np.linspace(-10.0, 10.0, 6),
            "lon": np.linspace(0.0, 14.0, 8),
        },
    )
    store = tmp_path / "spike.zarr"
    ds.to_zarr(store, zarr_format=3, consolidated=False)
    res = runner.invoke(
        app,
        ["render", str(store), "-p", "field", "--proj", "none", "-o", str(tmp_path / "s.gif")],
    )
    assert res.exit_code == 0, res.output
    assert "1 frame(s) exceed the colour range" in res.output


def test_render_warns_when_wmo_id_matched_only_by_cf_name(tmp_path: Path) -> None:
    import numpy as np
    import pandas as pd
    import xarray as xr

    ds = xr.Dataset(
        {
            "temperature": (
                ("time", "lat", "lon"),
                np.random.default_rng(0).random((2, 3, 4)).astype("float32"),
                {"standard_name": "air_temperature", "units": "K"},
            )
        },
        coords={
            "time": pd.date_range("2026-01-01", periods=2, freq="h"),
            "lat": [0.0, 1.0, 2.0],
            "lon": [0.0, 1.0, 2.0, 3.0],
        },
    )
    store = tmp_path / "pl.zarr"
    ds.to_zarr(store, zarr_format=3, consolidated=False)
    res = runner.invoke(
        app, ["render", str(store), "-p", "167", "--proj", "none", "-o", str(tmp_path / "x.gif")]
    )
    assert res.exit_code == 0, res.output
    assert "matched 'temperature' by CF standard_name only" in res.output
