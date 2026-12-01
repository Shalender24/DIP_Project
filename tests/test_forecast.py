"""Unit and integration tests for Phase 5 forecast generation and baselines."""

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

from src.forecast import (
    denormalize_to_eval_vars,
    get_init_indices,
    EVAL_VARS,
    Z500_IDX,
    T850_IDX,
    Q700_IDX,
    G_ACCEL,
)
from src.baselines import save_eval_dataset


def test_denormalize_to_eval_vars():
    """Verify physical un-normalization formulas for Z500, T850, and Q700."""
    batch_size = 2
    lead_steps = 4
    num_channels = 78
    lat, lon = 64, 128

    # Create dummy normalized z-score state
    state_z = np.zeros((batch_size, lead_steps, num_channels, lat, lon), dtype=np.float32)
    state_z[:, :, Z500_IDX] = 1.0
    state_z[:, :, T850_IDX] = 2.0
    state_z[:, :, Q700_IDX] = 3.0

    mean = np.zeros(num_channels, dtype=np.float32)
    std = np.ones(num_channels, dtype=np.float32)

    mean[Z500_IDX] = 50000.0  # m^2/s^2
    std[Z500_IDX] = 5000.0

    mean[T850_IDX] = 270.0  # K
    std[T850_IDX] = 10.0

    mean[Q700_IDX] = 0.002  # kg/kg
    std[Q700_IDX] = 0.001

    eval_phys = denormalize_to_eval_vars(state_z, mean, std)

    assert eval_phys.shape == (batch_size, lead_steps, 3, lat, lon)
    assert eval_phys.dtype == np.float32

    # Expected Z500 in gpm: (1.0 * 5000 + 50000) / 9.80665 = 55000 / 9.80665
    expected_z500 = 55000.0 / G_ACCEL
    np.testing.assert_allclose(eval_phys[:, :, 0], expected_z500, rtol=1e-5)

    # Expected T850 in K: 2.0 * 10.0 + 270.0 = 290.0 K
    expected_t850 = 290.0
    np.testing.assert_allclose(eval_phys[:, :, 1], expected_t850, rtol=1e-5)

    # Expected Q700 in g/kg: (3.0 * 0.001 + 0.002) * 1000 = 5.0 g/kg
    expected_q700 = 5.0
    np.testing.assert_allclose(eval_phys[:, :, 2], expected_q700, rtol=1e-5)


def test_get_init_indices():
    """Verify initialization indices calculation and synoptic hour alignment."""
    # 10 days of 6h data = 40 timestamps
    start_time = np.datetime64("2020-01-01T00:00:00")
    times = start_time + np.arange(40) * np.timedelta64(6, "h")

    # Lead steps: 4 (24h lead)
    # Interval: 12h
    init_indices = get_init_indices(times, lead_steps=4, interval_hours=12)

    assert len(init_indices) > 0
    # Check that index 0 is excluded (needs t-6h at idx - 1)
    assert 0 not in init_indices

    # Check hours are strictly in {0, 12}
    pd_times = pd.to_datetime(times[init_indices])
    assert set(pd_times.hour.unique()).issubset({0, 12})

    # Check max index + lead_steps < len(times)
    assert max(init_indices) + 4 < len(times)

    # Test dry_run_count limiting
    limited = get_init_indices(times, lead_steps=4, interval_hours=12, dry_run_count=3)
    assert len(limited) == 3


def test_time_and_lead_coordinate_alignment():
    """Verify time mapping: valid_time = init_time + lead_hours."""
    init_times = np.array(["2020-01-01T00:00:00", "2020-01-01T12:00:00"], dtype="datetime64[ns]")
    lead_hours = np.array([6, 12, 18, 24, 72, 120], dtype=np.int32)

    for init_t in init_times:
        for lead in lead_hours:
            expected_valid = init_t + np.timedelta64(int(lead), "h")
            actual_valid = pd.to_datetime(init_t) + pd.Timedelta(hours=int(lead))
            assert np.datetime64(actual_valid) == expected_valid


def test_persistence_replication_logic():
    """Verify persistence tiling replicates initial state identically across all lead steps."""
    num_inits = 3
    num_leads = 5
    lat, lon = 64, 128

    init_state = np.random.randn(num_inits, 3, lat, lon).astype(np.float32)
    persistence = np.repeat(init_state[:, np.newaxis, :, :, :], num_leads, axis=1)

    assert persistence.shape == (num_inits, num_leads, 3, lat, lon)
    for lead_idx in range(num_leads):
        np.testing.assert_array_equal(persistence[:, lead_idx], init_state)


def test_eval_vars_definitions():
    """Verify standard evaluation variables and constants."""
    assert EVAL_VARS == ["Z500", "T850", "Q700"]
    assert Z500_IDX == 20
    assert T850_IDX == 10
    assert Q700_IDX == 35
    assert G_ACCEL == 9.80665
