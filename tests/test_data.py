"""Unit tests for dataset loading, normalization stats, and security guards."""

import os
from pathlib import Path
import pytest
import numpy as np
import torch

from src.data.dataset import WeatherDataset, WeatherBenchDataset
from src.data.stats import (
    CHANNEL_NAMES,
    compute_latitude_weights,
    save_stats,
    load_stats,
)
from src.data.inputs import generate_c2b_matrix


def test_test_split_guard():
    """Ensure accessing test split without ALLOW_TEST=1 raises PermissionError."""
    old_val = os.environ.get("ALLOW_TEST")
    try:
        if "ALLOW_TEST" in os.environ:
            del os.environ["ALLOW_TEST"]

        with pytest.raises(PermissionError) as exc_info:
            WeatherDataset(split="test")
        assert "prevent data leakage" in str(exc_info.value)

        # Setting ALLOW_TEST=1 allows instantiation without PermissionError
        os.environ["ALLOW_TEST"] = "1"
        ds = WeatherDataset(split="test")
        assert ds.split == "test"
    finally:
        if old_val is not None:
            os.environ["ALLOW_TEST"] = old_val
        elif "ALLOW_TEST" in os.environ:
            del os.environ["ALLOW_TEST"]


def test_train_val_split_allowed():
    """Ensure train and validation splits can be created freely."""
    ds_train = WeatherDataset(split="train")
    assert ds_train.split == "train"

    ds_val = WeatherDataset(split="val")
    assert ds_val.split == "val"


def test_latitude_weights_properties():
    """Verify latitude cosine weights are strictly positive and have mean 1.0."""
    lats = np.linspace(-88.59, 88.59, 64)
    weights = compute_latitude_weights(lats)
    assert len(weights) == 64
    assert np.all(weights > 0.0)
    assert np.isclose(np.mean(weights), 1.0, atol=1e-5)


def test_stats_archive_roundtrip(tmp_path):
    """Verify statistics saving and loading preserving all fields and shapes."""
    stats_file = tmp_path / "test_stats.npz"
    n_ch = len(CHANNEL_NAMES)
    mean = np.random.randn(n_ch).astype(np.float32)
    std = np.abs(np.random.randn(n_ch)).astype(np.float32) + 0.1
    res_std = np.abs(np.random.randn(n_ch)).astype(np.float32) + 0.05
    high_std = np.abs(np.random.randn(n_ch)).astype(np.float32) + 0.01
    lats = np.linspace(-88.59, 88.59, 64).astype(np.float32)
    lons = np.linspace(0.0, 357.1875, 128).astype(np.float32)
    lat_w = compute_latitude_weights(lats)

    save_stats(
        stats_path=stats_file,
        mean=mean,
        std=std,
        residual_std=res_std,
        high_std=high_std,
        lat_weights=lat_w,
        latitudes=lats,
        longitudes=lons,
        channel_names=CHANNEL_NAMES,
        variables=["temperature", "geopotential", "specific_humidity", "u_component_of_wind", "v_component_of_wind", "vertical_velocity"],
        pressure_levels=[50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000],
        k_c=8,
    )

    loaded = load_stats(stats_file)
    assert np.allclose(loaded["mean"], mean)
    assert np.allclose(loaded["std"], std)
    assert np.allclose(loaded["residual_std"], res_std)
    assert np.allclose(loaded["high_std"], high_std)
    assert len(loaded["channel_names"]) == 78
    assert loaded["k_c"] == 8


def test_weather_dataset_synthetic(tmp_path):
    """Test WeatherDataset item loading, residual computation, and rollout lengths with synthetic data."""
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    stats_dir = tmp_path / "stats"
    stats_dir.mkdir()

    # Generate synthetic state array of 10 timesteps, shape (10, 78, 64, 128)
    T, C, H, W = 10, 78, 64, 128
    synthetic_state = np.random.randn(T, C, H, W).astype(np.float16)
    np.save(processed_dir / "train_state.npy", synthetic_state)
    np.save(processed_dir / "train_times.npy", np.arange(T))

    # Save mock stats
    stats_file = stats_dir / "state_stats.npz"
    res_std = np.ones(C, dtype=np.float32) * 2.0
    high_std = np.ones(C, dtype=np.float32) * 0.5
    save_stats(
        stats_path=stats_file,
        mean=np.zeros(C, dtype=np.float32),
        std=np.ones(C, dtype=np.float32),
        residual_std=res_std,
        high_std=high_std,
        lat_weights=np.ones(H, dtype=np.float32),
        latitudes=np.zeros(H, dtype=np.float32),
        longitudes=np.zeros(W, dtype=np.float32),
        channel_names=CHANNEL_NAMES,
        variables=["T", "Z", "Q", "U", "V", "W"],
        pressure_levels=[50] * 13,
        k_c=8,
    )

    c2_file = stats_dir / "c2_mix.pt"
    generate_c2b_matrix(156, 312, seed=42, save_path=c2_file)

    # Instantiate dataset with n_steps=2
    ds = WeatherDataset(
        split="train",
        condition="C0",
        n_steps=2,
        processed_dir=processed_dir,
        stats_path=stats_file,
        c2_path=c2_file,
    )

    # Valid indices: 10 - 1 - 2 = 7 items
    assert len(ds) == 7

    sample = ds[0]
    assert sample["input"].shape == (156, 64, 128)
    assert sample["target_residual"].shape == (78, 64, 128)
    assert sample["targets"].shape == (2, 78, 64, 128)
    assert sample["x_prev"].shape == (78, 64, 128)
    assert sample["x_curr"].shape == (78, 64, 128)

    # Test C1 shape
    ds_c1 = WeatherDataset(
        split="train",
        condition="C1",
        n_steps=1,
        processed_dir=processed_dir,
        stats_path=stats_file,
        c2_path=c2_file,
    )
    sample_c1 = ds_c1[0]
    assert sample_c1["input"].shape == (468, 64, 128)

    # Test C2 shape
    ds_c2 = WeatherDataset(
        split="train",
        condition="C2",
        n_steps=1,
        processed_dir=processed_dir,
        stats_path=stats_file,
        c2_path=c2_file,
    )
    sample_c2 = ds_c2[0]
    assert sample_c2["input"].shape == (468, 64, 128)
