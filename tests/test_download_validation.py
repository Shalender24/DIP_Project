"""Unit tests for Phase 1 download utilities and validation routines."""

import pytest
import numpy as np
import xarray as xr
from pathlib import Path
from src.common.config import load_config
from scripts.check_data import validate_era5


def test_config_remote_paths():
    """Verify configs/base.yaml includes valid WeatherBench 2 GCS paths."""
    cfg = load_config("configs/base.yaml")
    assert "remote" in cfg["data"], "data.remote section missing in configs/base.yaml"
    remote = cfg["data"]["remote"]
    assert "era5_path" in remote
    assert "climatology_path" in remote
    assert "ifs_hres_path" in remote
    assert remote["era5_path"].startswith("gs://weatherbench2/")
    assert remote["climatology_path"].startswith("gs://weatherbench2/")
    assert remote["ifs_hres_path"].startswith("gs://weatherbench2/")


def test_validator_with_synthetic_dataset(tmp_path):
    """Test validate_era5 on a synthetic xarray dataset matching Phase 1 specs."""
    # Create synthetic dataset with 64 lat x 128 lon, 13 levels, 8 timesteps
    times = np.arange(
        "2010-01-01T00:00:00",
        "2010-01-02T18:00:00",
        np.timedelta64(6, "h"),
        dtype="datetime64[ns]"
    )
    lats = np.linspace(-88.59375, 88.59375, 64)
    lons = np.linspace(0.0, 357.1875, 128)
    levels = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]

    shape_4d = (len(times), len(levels), len(lats), len(lons))

    ds = xr.Dataset(
        data_vars={
            "temperature": (
                ("time", "level", "latitude", "longitude"),
                np.full(shape_4d, 273.15, dtype=np.float32),
            ),
            "geopotential": (
                ("time", "level", "latitude", "longitude"),
                np.full(shape_4d, 50000.0, dtype=np.float32),
            ),
            "specific_humidity": (
                ("time", "level", "latitude", "longitude"),
                np.full(shape_4d, 0.005, dtype=np.float32),
            ),
            "u_component_of_wind": (
                ("time", "level", "latitude", "longitude"),
                np.full(shape_4d, 10.0, dtype=np.float32),
            ),
            "v_component_of_wind": (
                ("time", "level", "latitude", "longitude"),
                np.full(shape_4d, 5.0, dtype=np.float32),
            ),
            "vertical_velocity": (
                ("time", "level", "latitude", "longitude"),
                np.full(shape_4d, 0.01, dtype=np.float32),
            ),
        },
        coords={
            "time": times,
            "level": levels,
            "latitude": lats,
            "longitude": lons,
        },
    )

    zarr_path = tmp_path / "synthetic_era5.zarr"
    fig_path = tmp_path / "test_fig.png"
    ds.to_zarr(zarr_path, mode="w", zarr_format=2)

    passed = validate_era5(zarr_path, figure_path=fig_path)
    assert passed is True
    assert fig_path.exists()
