"""Unit tests for frequency band splitting, masks, and input representations."""

import pytest
import numpy as np
import torch

from src.dsp.fft_bands import get_zonal_mask, split_bands_zonal
from src.data.inputs import build_input, generate_c2b_matrix


def test_rfft_irfft_roundtrip():
    """Verify 1D real FFT along longitude round-trips accurately."""
    torch.manual_seed(42)
    x = torch.randn(4, 78, 64, 128, dtype=torch.float32)
    F = torch.fft.rfft(x, dim=-1)
    rec = torch.fft.irfft(F, n=128, dim=-1)
    diff = torch.max(torch.abs(x - rec)).item()
    assert diff < 1e-5, f"RFFT roundtrip error too large: {diff}"


def test_zonal_bands_conservation_torch():
    """Verify exact energy/value conservation: low + high == x for PyTorch."""
    torch.manual_seed(42)
    x = torch.randn(2, 78, 64, 128, dtype=torch.float32)
    for k_c in [4, 8, 16]:
        for mask_type in ["sharp", "smooth"]:
            low, high = split_bands_zonal(x, k_c=k_c, mask_type=mask_type)
            recon = low + high
            max_err = torch.max(torch.abs(x - recon)).item()
            assert max_err < 1e-5, f"Conservation failed for k_c={k_c}, mask={mask_type}: {max_err}"


def test_zonal_bands_conservation_numpy():
    """Verify conservation for NumPy inputs."""
    np.random.seed(42)
    x = np.random.randn(2, 78, 64, 128).astype(np.float32)
    low, high = split_bands_zonal(x, k_c=8, mask_type="sharp")
    recon = low + high
    max_err = np.max(np.abs(x - recon))
    assert max_err < 1e-5, f"NumPy conservation failed: {max_err}"


def test_band_energy_sharp_cutoff():
    """Verify sharp cutoff contains zero energy at wavenumbers k > k_c in the low band."""
    torch.manual_seed(42)
    x = torch.randn(2, 10, 64, 128, dtype=torch.float32)
    k_c = 8
    low, high = split_bands_zonal(x, k_c=k_c, mask_type="sharp")

    F_low = torch.fft.rfft(low, dim=-1)
    # Energy beyond k_c should be zero
    beyond_kc_power = torch.sum(torch.abs(F_low[..., k_c + 1 :]) ** 2).item()
    assert beyond_kc_power < 1e-7, f"Sharp cutoff leaked power beyond k_c: {beyond_kc_power}"


def test_smooth_mask_properties():
    """Verify Butterworth smooth mask is bounded in [0, 1] and monotonically non-increasing."""
    mask = get_zonal_mask(num_freqs=65, k_c=8, mask_type="smooth", order=4)
    assert mask[0] == 1.0
    assert torch.all(mask >= 0.0)
    assert torch.all(mask <= 1.0)
    # Monotonically non-increasing
    diffs = mask[1:] - mask[:-1]
    assert torch.all(diffs <= 1e-6)


def test_channel_counts_c0_c1_c2():
    """Verify channel counts: C0 = 156, C1 = 468, C2a = 468, C2b = 468."""
    x_prev = torch.randn(2, 78, 64, 128, dtype=torch.float32)
    x_curr = torch.randn(2, 78, 64, 128, dtype=torch.float32)
    high_std = torch.ones(78, dtype=torch.float32)
    c2_mat = generate_c2b_matrix(156, 312, seed=42)

    # C0
    out_c0 = build_input(x_prev, x_curr, condition="C0")
    assert out_c0.shape == (2, 156, 64, 128)

    # C1
    out_c1 = build_input(x_prev, x_curr, condition="C1", k_c=8, high_std=high_std)
    assert out_c1.shape == (2, 468, 64, 128)

    # C2a
    out_c2a = build_input(x_prev, x_curr, condition="C2", c2_variant="C2a")
    assert out_c2a.shape == (2, 468, 64, 128)

    # C2b
    out_c2b = build_input(x_prev, x_curr, condition="C2", c2_variant="C2b", c2_matrix=c2_mat)
    assert out_c2b.shape == (2, 468, 64, 128)


def test_build_input_determinism():
    """Verify build_input is strictly deterministic given the same inputs."""
    torch.manual_seed(123)
    x_prev = torch.randn(1, 78, 64, 128)
    x_curr = torch.randn(1, 78, 64, 128)
    high_std = torch.ones(78)

    out1 = build_input(x_prev, x_curr, condition="C1", k_c=8, high_std=high_std)
    out2 = build_input(x_prev, x_curr, condition="C1", k_c=8, high_std=high_std)
    assert torch.equal(out1, out2)
