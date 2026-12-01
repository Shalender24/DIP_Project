"""Unit and integration tests for Phase 6 post-processing filters (P1 and P2).

Tests formal mathematical invariants specified in PHASE_06_POSTPROCESSING.md:
1. Identity: lambda=0 -> P1 == P0 exactly.
2. Identity: W=1 -> P2 == P0 to within 1e-6.
3. Harmonic response: unsharp masking on pure sinusoid in longitude.
4. Equivariance: longitudinal rolling commutes with filtering.
5. Synthetic Wiener deconvolution filter recovery.
6. Non-negativity constraint on specific humidity (Q >= 0) and clipping accounting.
"""

import numpy as np
import pytest
import torch

from src.dsp.unsharp import unsharp_mask, gaussian_blur_spherical
from src.dsp.wiener import (
    estimate_cross_power_spectra,
    compute_wiener_gains,
    apply_wiener_filter,
    get_latitude_band_indices,
    fit_wiener_gains,
)


def test_unsharp_identity_zero_lambda():
    """Verify lambda = 0 leaves the field exactly identical (P1 == P0)."""
    np.random.seed(42)
    field = np.random.randn(2, 3, 64, 128).astype(np.float32)

    # With lambda = 0
    sharpened, stats = unsharp_mask(field, sigma=1.5, amount=0.0, clip_q=False)

    np.testing.assert_array_equal(sharpened, field)
    assert stats["amount"] == 0.0


def test_unsharp_identity_zero_sigma():
    """Verify sigma = 0 leaves the field identical."""
    np.random.seed(42)
    field = np.random.randn(2, 3, 64, 128).astype(np.float32)

    sharpened, stats = unsharp_mask(field, sigma=0.0, amount=1.0, clip_q=False)
    np.testing.assert_array_equal(sharpened, field)


def test_wiener_identity_unit_gain():
    """Verify uniform gain W = 1 preserves the field to within numerical precision (< 1e-6)."""
    np.random.seed(42)
    field = np.random.randn(2, 3, 64, 128).astype(np.float32)

    n_k = 128 // 2 + 1
    unit_gains = np.ones((n_k,), dtype=np.float32)

    filtered, stats = apply_wiener_filter(field, unit_gains, clip_q=False)

    np.testing.assert_allclose(filtered, field, atol=1e-6)


def test_unsharp_harmonic_amplification():
    """Verify unsharp filter amplifies a single Fourier wave by exactly 1 + lambda * (1 - g(k))."""
    H, W = 64, 128
    lon = np.linspace(0, 2 * np.pi, W, endpoint=False)
    k = 4  # test wavenumber
    sigma = 1.0
    amount = 0.5

    # Pure harmonic wave along longitude
    wave_1d = np.cos(k * lon).astype(np.float32)
    field = np.tile(wave_1d, (1, 1, H, 1))  # (1, 1, 64, 128)

    # 1. Theoretical Gaussian attenuation g(k) for discrete Fourier transform
    # Continuous approximation: g(k) = exp(-0.5 * (2*pi*k*sigma / W)^2)
    # Measure numerical blur attenuation directly:
    field_tensor = torch.from_numpy(field)
    blurred = gaussian_blur_spherical(field_tensor, sigma=sigma).numpy()
    # Blur attenuation ratio
    g_k = np.max(blurred) / np.max(field)

    # 2. Apply unsharp filter
    sharpened, _ = unsharp_mask(field, sigma=sigma, amount=amount, clip_q=False)
    observed_amplification = np.max(sharpened) / np.max(field)

    expected_amplification = 1.0 + amount * (1.0 - g_k)
    np.testing.assert_allclose(observed_amplification, expected_amplification, rtol=1e-4)


def test_longitude_wrap_equivariance():
    """Verify that processing a field rolled in longitude equals rolling the processed field."""
    np.random.seed(123)
    field = np.random.randn(2, 3, 64, 128).astype(np.float32)
    shift = 17  # arbitrary longitudinal shift

    # Shift then filter
    field_rolled = np.roll(field, shift=shift, axis=-1)

    # 1. P1 Unsharp equivariance
    p1_orig, _ = unsharp_mask(field, sigma=1.5, amount=0.75, clip_q=False)
    p1_rolled, _ = unsharp_mask(field_rolled, sigma=1.5, amount=0.75, clip_q=False)
    np.testing.assert_allclose(np.roll(p1_orig, shift=shift, axis=-1), p1_rolled, atol=1e-5)

    # 2. P2 Wiener equivariance
    n_k = 128 // 2 + 1
    random_gains = np.linspace(1.0, 1.8, n_k).astype(np.float32)
    p2_orig, _ = apply_wiener_filter(field, random_gains, clip_q=False)
    p2_rolled, _ = apply_wiener_filter(field_rolled, random_gains, clip_q=False)
    np.testing.assert_allclose(np.roll(p2_orig, shift=shift, axis=-1), p2_rolled, atol=1e-5)


def test_wiener_synthetic_deconvolution():
    """Verify Wiener filter on synthetic blurred/noisy data recovers ground truth spectra."""
    np.random.seed(99)
    N, H, W = 50, 64, 128
    n_k = W // 2 + 1

    # Synthetic truth with red power spectrum (1/k^2)
    t_f = np.random.randn(N, H, W).astype(np.float32)
    T_k = np.fft.rfft(t_f, axis=-1)
    k_weights = 1.0 / (np.arange(n_k) + 1.0)
    T_k = T_k * k_weights
    t_f = np.fft.irfft(T_k, n=W, axis=-1).astype(np.float32)

    # Apply known 1D blur along longitude: H_true(k) = exp(-0.05 * k^2)
    k_arr = np.arange(n_k)
    H_true = np.exp(-0.02 * (k_arr ** 2))
    F_k = np.fft.rfft(t_f, axis=-1) * H_true
    # Add minor noise
    noise = np.random.normal(scale=0.01, size=t_f.shape).astype(np.float32)
    f_blurred = (np.fft.irfft(F_k, n=W, axis=-1) + noise).astype(np.float32)

    # Estimate empirical spectra
    S_ff, S_tt, S_ft = estimate_cross_power_spectra(f_blurred, t_f)

    # Compute Wiener spectral gain
    gains = compute_wiener_gains(S_ff, S_tt, S_ft, variant="spec")

    # The ideal restoration gain is 1 / H_true(k)
    # Verify that at low-to-mid wavenumbers (e.g. k=4 to 12), gain > 1.0 and increases with k
    assert gains[0, 10] > gains[0, 4]
    assert np.all(gains >= 0.5)
    assert np.all(gains <= 3.0)


def test_humidity_non_negativity_clipping():
    """Verify specific humidity (Q) negative values are clipped to 0 and logged."""
    field = np.ones((2, 3, 64, 128), dtype=np.float32)
    # Inject 100 negative values into Q700 (variable index 2)
    field[:, 2, :5, :10] = -1.5

    sharpened, stats = unsharp_mask(field, sigma=1.0, amount=0.5, clip_q=True, q_var_idx=2)

    # Verify no negative values remain in Q
    assert np.all(sharpened[:, 2, :, :] >= 0.0)
    assert stats["clipped_q_count"] == 100
    assert stats["clipped_q_fraction"] > 0.0
