"""P1 Postprocessing: Unsharp masking filter with periodic spherical boundaries.

Formula:
    y = f + lambda * (f - G_sigma * f)

Operates on anomalies (f - climatology) by default to preserve the mean state.
Handles spherical periodic wrapping along the longitude dimension (128 grid points)
and nearest/replicate padding along the latitude dimension (64 grid points).
"""

from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn.functional as F


def _gaussian_kernel_1d(sigma: float, radius: Optional[int] = None, device: Optional[torch.device] = None) -> torch.Tensor:
    """Generate a normalized 1D Gaussian kernel tensor.

    Args:
        sigma: Standard deviation in grid cell units.
        radius: Kernel radius. If None, max(1, int(ceil(3 * sigma))).
        device: PyTorch device.

    Returns:
        1D tensor of shape (2 * radius + 1,) normalized to sum to 1.
    """
    if radius is None:
        radius = max(1, int(np.ceil(3.0 * sigma)))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel = kernel / kernel.sum()
    return kernel


def gaussian_blur_spherical(
    x: torch.Tensor,
    sigma: float,
    radius: Optional[int] = None,
) -> torch.Tensor:
    """Apply 2D Gaussian blur with periodic longitude padding and replicate latitude padding.

    Args:
        x: Input tensor of shape (..., H=64, W=128).
        sigma: Gaussian standard deviation in grid cells.
        radius: Kernel radius (default ceil(3 * sigma)).

    Returns:
        Blurred tensor of identical shape and dtype.
    """
    if sigma <= 0.0:
        return x

    if radius is None:
        radius = max(1, int(np.ceil(3.0 * sigma)))

    orig_shape = x.shape
    H, W = orig_shape[-2], orig_shape[-1]

    # Flatten leading dimensions into a single batch dimension (B, 1, H, W)
    x_2d = x.reshape(-1, 1, H, W)
    kernel = _gaussian_kernel_1d(sigma, radius=radius, device=x.device).to(x.dtype)
    k_size = kernel.shape[0]

    # Separable 1D convolution:
    # 1. Longitude (horizontal, dim=-1): Periodic / circular padding
    # F.pad format: (left, right, top, bottom)
    x_padded_lon = F.pad(x_2d, (radius, radius, 0, 0), mode="circular")
    kernel_lon = kernel.view(1, 1, 1, k_size)
    x_blur_lon = F.conv2d(x_padded_lon, kernel_lon)

    # 2. Latitude (vertical, dim=-2): Replicate / nearest padding
    x_padded_lat = F.pad(x_blur_lon, (0, 0, radius, radius), mode="replicate")
    kernel_lat = kernel.view(1, 1, k_size, 1)
    blurred = F.conv2d(x_padded_lat, kernel_lat)

    return blurred.reshape(orig_shape)


def unsharp_mask(
    field: Union[torch.Tensor, np.ndarray],
    sigma: float = 1.0,
    amount: float = 0.5,
    climatology: Optional[Union[torch.Tensor, np.ndarray]] = None,
    clip_q: bool = True,
    q_var_idx: Optional[int] = 2,
) -> Tuple[Union[torch.Tensor, np.ndarray], Dict[str, Any]]:
    """Apply spatial unsharp masking to enhance high-frequency spatial gradients.

    Formula:
        f_anom = field - climatology (if provided)
        sharpened_anom = f_anom + amount * (f_anom - blur(f_anom))
        result = climatology + sharpened_anom

    Args:
        field: Input forecast array or tensor of shape (..., H=64, W=128)
               or (..., V=3, H=64, W=128).
        sigma: Gaussian standard deviation in grid cells (e.g. 0.5, 1.0, 1.5, 2.0).
        amount: Sharpening boost factor lambda (e.g. 0.0 to 2.0).
        climatology: Optional climatology field of matching trailing dimensions.
        clip_q: Whether to enforce physical non-negativity (Q >= 0) on humidity.
        q_var_idx: Index of specific humidity along variable dimension (typically index 2).

    Returns:
        (sharpened_field, stats_dict)
    """
    is_numpy = isinstance(field, np.ndarray)
    if is_numpy:
        x = torch.from_numpy(field.copy())
    else:
        x = field.clone()

    stats: Dict[str, Any] = {
        "sigma": float(sigma),
        "amount": float(amount),
        "clipped_q_count": 0,
        "total_q_count": 0,
        "clipped_q_fraction": 0.0,
    }

    # Identity short-circuit when lambda == 0 or sigma <= 0
    if amount == 0.0 or sigma <= 0.0:
        if clip_q and q_var_idx is not None and x.ndim >= 3 and x.shape[-3] > q_var_idx:
            q_slice = x[..., q_var_idx, :, :]
            clipped = q_slice < 0.0
            stats["clipped_q_count"] = int(clipped.sum().item())
            stats["total_q_count"] = int(q_slice.numel())
            stats["clipped_q_fraction"] = float(stats["clipped_q_count"] / max(1, stats["total_q_count"]))
            q_slice.clamp_(min=0.0)

        res = x.numpy() if is_numpy else x
        return res, stats

    # Process on anomalies if climatology is supplied
    clim_tensor = None
    if climatology is not None:
        if isinstance(climatology, np.ndarray):
            clim_tensor = torch.from_numpy(climatology).to(x.device, dtype=x.dtype)
        else:
            clim_tensor = climatology.to(x.device, dtype=x.dtype)
        x_target = x - clim_tensor
    else:
        x_target = x

    # Gaussian blur with periodic spherical boundaries
    blurred = gaussian_blur_spherical(x_target, sigma=sigma)

    # Unsharp high-pass boost
    high_pass = x_target - blurred
    sharpened = x_target + amount * high_pass

    # Restore mean state
    if clim_tensor is not None:
        result = clim_tensor + sharpened
    else:
        result = sharpened

    # Physical non-negativity constraint for Q (specific humidity)
    if clip_q and q_var_idx is not None and result.ndim >= 3 and result.shape[-3] > q_var_idx:
        q_slice = result[..., q_var_idx, :, :]
        clipped = q_slice < 0.0
        stats["clipped_q_count"] = int(clipped.sum().item())
        stats["total_q_count"] = int(q_slice.numel())
        stats["clipped_q_fraction"] = float(stats["clipped_q_count"] / max(1, stats["total_q_count"]))
        q_slice.clamp_(min=0.0)

    res = result.numpy() if is_numpy else result
    return res, stats
