"""Unit tests for weather verification metrics, spectra, and bootstrap statistics (Phase 7)."""

import numpy as np
import pytest

from src.evaluate import (
    compute_lat_weighted_rmse,
    compute_lat_weighted_rmse_per_init,
    compute_acc,
    compute_bias,
    compute_ssim_2d,
    compute_gradient_correlation,
    compute_ringing_indicator,
)
from src.spectra import (
    compute_zonal_power_spectrum,
    compute_spectral_ratio,
    compute_high_k_retention,
)
from src.bootstrap import (
    bootstrap_metric_ci,
    paired_block_bootstrap_ci,
)
from src.common.geometry import lat_weights


def test_lat_weighted_rmse_perfect_prediction():
    """Verify RMSE is 0.0 for identical predictions."""
    target = np.random.randn(64, 128)
    pred = target.copy()
    lats = np.linspace(-88.59, 88.59, 64)
    rmse = compute_lat_weighted_rmse(pred, target, lats)
    assert np.isclose(rmse, 0.0, atol=1e-7)


def test_lat_weighted_rmse_constant_offset():
    """Verify RMSE for constant delta offset equals absolute delta."""
    target = np.zeros((64, 128))
    delta = 5.0
    pred = np.full((64, 128), delta)
    lats = np.linspace(-88.59, 88.59, 64)
    rmse = compute_lat_weighted_rmse(pred, target, lats)
    assert np.isclose(rmse, delta, atol=1e-5)


def test_latitude_weights_properties():
    """Verify latitude cosine weights are non-negative and normalized to mean 1."""
    lats = np.linspace(-88.59, 88.59, 64)
    w = lat_weights(lats)
    assert len(w) == 64
    assert np.all(w >= 0.0)
    # Mean weight is 1.0 by construction in geometry.py
    assert np.isclose(np.mean(w), 1.0, atol=1e-5)
    # Cosine at equator (near 0) is greater than cosine near poles
    equator_idx = 32
    pole_idx = 0
    assert w[equator_idx] > w[pole_idx]


def test_acc_perfect_prediction():
    """Verify ACC is 1.0 for perfect prediction."""
    target = np.random.randn(64, 128)
    clim = np.zeros((64, 128))
    pred = target.copy()
    lats = np.linspace(-88.59, 88.59, 64)
    acc = compute_acc(pred, target, clim, lats)
    assert np.isclose(acc, 1.0, atol=1e-6)


def test_acc_climatology_prediction():
    """Verify ACC of climatology forecast (pred = clim) evaluates to 0.0."""
    target = np.random.randn(64, 128)
    clim = np.ones((64, 128)) * 2.0
    pred = clim.copy()
    lats = np.linspace(-88.59, 88.59, 64)
    acc = compute_acc(pred, target, clim, lats)
    assert np.isclose(acc, 0.0, atol=1e-6)


def test_bias_calculation():
    """Verify systematic bias computation."""
    target = np.zeros((64, 128))
    pred = np.full((64, 128), -3.5)
    lats = np.linspace(-88.59, 88.59, 64)
    bias = compute_bias(pred, target, lats)
    assert np.isclose(bias, -3.5, atol=1e-5)


def test_zonal_power_spectrum_sinusoid():
    """Verify zonal power spectrum identifies exact synthetic wavenumber."""
    n_lat = 64
    n_lon = 128
    lats = np.linspace(-88.59, 88.59, n_lat)
    target_k = 10

    lon = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    # Sinusoid along longitude with wavenumber target_k
    field = np.tile(np.cos(target_k * lon), (n_lat, 1))

    wavenumbers, power = compute_zonal_power_spectrum(field, latitudes=lats)
    assert len(wavenumbers) == n_lon // 2 + 1
    # Peak power should occur at wavenumber target_k
    peak_k = wavenumbers[np.argmax(power)]
    assert peak_k == target_k


def test_spectral_ratio_and_high_k_retention():
    """Verify spectral ratio and high-wavenumber retention calculation."""
    # Synthetic flat spectra
    spec_true = np.ones(65)
    spec_pred = np.ones(65) * 0.8
    # High-k attenuation above k_c=8
    k_c = 8
    spec_pred[k_c + 1 :] = 0.5

    ratio = compute_spectral_ratio(spec_pred, spec_true)
    assert np.isclose(ratio[0], 0.8)
    assert np.isclose(ratio[k_c + 2], 0.5)

    retention = compute_high_k_retention(ratio, k_c=k_c)
    assert np.isclose(retention, 0.5, atol=1e-5)


def test_ringing_indicator_detection():
    """Verify ringing indicator flags high-frequency artificial overshoots."""
    base_field = np.ones((64, 128)) * 10.0
    # Add small background noise to have positive std
    base_field += np.random.randn(64, 128) * 0.1

    # Raw has local range approx [9.7, 10.3]
    raw = base_field.copy()

    # Processed has severe localized spikes (ringing overshoot)
    processed = raw.copy()
    processed[20, 20] = 50.0  # extreme positive overshoot
    processed[40, 40] = -30.0  # extreme negative undershoot

    ring_frac, ring_amp = compute_ringing_indicator(processed, raw, window_size=3, threshold_factor=0.5)
    assert ring_frac > 0.0
    assert ring_amp > 10.0


def test_bootstrap_confidence_interval_normal_data():
    """Verify block bootstrap CI matches analytical CI on i.i.d normal distribution."""
    np.random.seed(42)
    n = 500
    mu = 10.0
    sigma = 2.0
    data = np.random.normal(loc=mu, scale=sigma, size=n)

    mean_val, ci_low, ci_high = bootstrap_metric_ci(
        data,
        n_boot=1000,
        block_length=5,
        ci_level=0.95,
        seed=42,
    )

    # Analytical 95% CI: mu +/- 1.96 * sigma / sqrt(n)
    se = sigma / np.sqrt(n)
    expected_low = mu - 1.96 * se
    expected_high = mu + 1.96 * se

    assert np.isclose(mean_val, mu, atol=0.2)
    assert np.isclose(ci_low, expected_low, atol=0.25)
    assert np.isclose(ci_high, expected_high, atol=0.25)


def test_paired_bootstrap_excludes_zero():
    """Verify paired bootstrap detects significant difference between models."""
    n = 100
    sample_a = np.random.normal(loc=5.0, scale=0.5, size=n)
    sample_b = np.random.normal(loc=2.0, scale=0.5, size=n)

    diff, ci_low, ci_high, excludes_zero = paired_block_bootstrap_ci(
        sample_a,
        sample_b,
        n_boot=500,
        block_length=5,
        seed=42,
    )

    assert excludes_zero is True
    assert ci_low > 2.0
    assert ci_high < 4.0
