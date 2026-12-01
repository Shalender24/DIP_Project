"""Frequency-band decomposition via Fourier transform for C1 input representations."""

from typing import Tuple, Union, Optional
import numpy as np
import torch


def get_zonal_mask(
    num_freqs: int,
    k_c: int = 8,
    mask_type: str = "sharp",
    order: int = 4,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate a 1D frequency-response mask along the zonal (longitude) wavenumber axis.

    Args:
        num_freqs: Number of positive Fourier frequencies (W // 2 + 1).
        k_c: Cutoff wavenumber.
        mask_type: 'sharp' (boxcar cutoff) or 'smooth' (Butterworth roll-off).
        order: Filter order for Butterworth roll-off if mask_type='smooth'.
        device: Torch device.
        dtype: Torch dtype.

    Returns:
        1D tensor of shape (num_freqs,) with values in [0.0, 1.0].
    """
    k = torch.arange(num_freqs, dtype=dtype, device=device)
    if mask_type == "sharp":
        mask = torch.zeros(num_freqs, dtype=dtype, device=device)
        mask[: min(k_c + 1, num_freqs)] = 1.0
    elif mask_type == "smooth":
        # Butterworth low-pass characteristic: 1 / (1 + (k / k_c)^(2 * order))
        # k=0 has response 1.0
        k_ratio = (k / max(1.0, float(k_c))) ** (2 * order)
        mask = 1.0 / (1.0 + k_ratio)
    else:
        raise ValueError(f"Unknown mask_type: '{mask_type}'. Choose 'sharp' or 'smooth'.")
    return mask


def split_bands_zonal(
    x: Union[torch.Tensor, np.ndarray],
    k_c: int = 8,
    mask_type: str = "sharp",
    order: int = 4,
) -> Tuple[Union[torch.Tensor, np.ndarray], Union[torch.Tensor, np.ndarray]]:
    """Split atmospheric fields into zonal low-frequency and high-frequency components.

    Decomposition is performed along the last dimension (longitude / periodic boundary)
    using real FFT. By construction, low + high == x exactly.

    Args:
        x: Input array or tensor of shape (..., H, W).
        k_c: Cutoff wavenumber along longitude (default: 8).
        mask_type: 'sharp' for hard step cutoff or 'smooth' for Butterworth taper.
        order: Butterworth filter order if mask_type='smooth'.

    Returns:
        (low, high) tuple with identical shapes and types to x.
    """
    is_numpy = isinstance(x, np.ndarray)
    if is_numpy:
        tensor_x = torch.from_numpy(x)
    else:
        tensor_x = x

    orig_dtype = tensor_x.dtype
    # Perform FFT in float32 if input is float16 or int for stability
    calc_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    work_x = tensor_x.to(calc_dtype)

    W = work_x.shape[-1]
    F = torch.fft.rfft(work_x, dim=-1)
    num_freqs = F.shape[-1]

    mask = get_zonal_mask(
        num_freqs=num_freqs,
        k_c=k_c,
        mask_type=mask_type,
        order=order,
        device=work_x.device,
        dtype=calc_dtype,
    )

    # Broadcast mask along leading dimensions: (..., num_freqs)
    low_fft = F * mask
    low = torch.fft.irfft(low_fft, n=W, dim=-1)

    # Cast low back to orig_dtype
    low = low.to(orig_dtype)
    # Guarantee exact conservation: low + high == x
    high = tensor_x - low

    if is_numpy:
        return low.cpu().numpy(), high.cpu().numpy()
    return low, high


def split_frequency_bands(
    fields: Union[torch.Tensor, np.ndarray],
    cutoff_fraction: float = 0.125,
    k_c: Optional[int] = None,
) -> Tuple[Union[torch.Tensor, np.ndarray], Union[torch.Tensor, np.ndarray]]:
    """Backward compatibility wrapper around split_bands_zonal."""
    if k_c is None:
        W = fields.shape[-1]
        num_freqs = W // 2 + 1
        k_c = max(1, int(num_freqs * cutoff_fraction))
    return split_bands_zonal(fields, k_c=k_c, mask_type="sharp")
