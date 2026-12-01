"""P2 Postprocessing: Wiener-style zonal spectral restoration.

Model:
    Forecast F_k = H_k * T_k + N_k (where truth T is blurred and corrupted by error).

Two gain variants:
    1. P2_mse: W(k) = S_ft^*(k) / S_ff(k) (minimum-MSE optimal linear filter).
    2. P2_spec: Regularized spectral restoration gain:
       H(k) = S_ft(k) / S_tt(k)
       S_nn(k) = E|F_k - H_k T_k|^2
       W_spec(k) = Re(H^*(k) / (|H(k)|^2 + S_nn(k) / S_tt(k)))

Regularization safeguards:
    - W(k) = 1.0 for planetary scales k <= 2.
    - 3-point moving average smoothing across k > 2.
    - Gain clipping to [gain_min, gain_max] (typically [0.5, 3.0]).
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch


DEFAULT_LAT_EDGES = [-90.0, -60.0, -20.0, 20.0, 60.0, 90.0]


def get_latitude_band_indices(
    latitudes: np.ndarray,
    lat_edges: Optional[List[float]] = None,
) -> List[np.ndarray]:
    """Group latitude indices into climatic bands.

    Args:
        latitudes: 1D array of latitude coordinates (length 64).
        lat_edges: Bin edges for climatic zones (default: 5 bands).

    Returns:
        List of 1D integer index arrays, one per band.
    """
    if lat_edges is None:
        lat_edges = DEFAULT_LAT_EDGES

    band_indices = []
    for i in range(len(lat_edges) - 1):
        low, high = lat_edges[i], lat_edges[i + 1]
        # Include upper boundary on the last band
        if i == len(lat_edges) - 2:
            idx = np.where((latitudes >= low) & (latitudes <= high))[0]
        else:
            idx = np.where((latitudes >= low) & (latitudes < high))[0]
        if len(idx) == 0:
            # Fallback if coordinate grid is strictly inside edges
            idx = np.where((latitudes >= min(low, high)) & (latitudes <= max(low, high)))[0]
        band_indices.append(idx)
    return band_indices


def estimate_cross_power_spectra(
    forecast: np.ndarray,
    truth: np.ndarray,
    climatology: Optional[np.ndarray] = None,
    band_indices: Optional[List[np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate empirical cross- and auto-power spectra along longitude (dim -1).

    Args:
        forecast: Forecast array with shape (N, ..., H=64, W=128).
        truth: Ground truth array with matching shape.
        climatology: Optional climatology array for anomaly computation.
        band_indices: Optional list of latitude index arrays for band-wise estimation.

    Returns:
        (S_ff, S_tt, S_ft) arrays with shape (n_bands, ..., n_k) where n_k = W // 2 + 1.
    """
    f = forecast.astype(np.float64)
    t = truth.astype(np.float64)

    if climatology is not None:
        clim = climatology.astype(np.float64)
        f = f - clim
        t = t - clim

    W = f.shape[-1]
    H = f.shape[-2]
    n_k = W // 2 + 1

    if band_indices is None:
        # Default: treat all latitudes as a single band
        band_indices = [np.arange(H)]

    n_bands = len(band_indices)
    extra_dims = f.shape[1:-2]  # any intermediate dims like var

    # rfft along longitude (last axis)
    F_k = np.fft.rfft(f, axis=-1)  # (N, ..., H, n_k) complex
    T_k = np.fft.rfft(t, axis=-1)  # (N, ..., H, n_k) complex

    s_ff_list = []
    s_tt_list = []
    s_ft_list = []

    for b_idx in band_indices:
        # Slice latitudes in this band
        f_b = F_k[..., b_idx, :]  # (N, ..., len(b_idx), n_k)
        t_b = T_k[..., b_idx, :]

        # Average across initializations (axis 0) and latitudes within the band (axis -2)
        # Auto-power S_ff = E|F_k|^2
        s_ff = np.mean(np.abs(f_b) ** 2, axis=(0, -2))
        # Auto-power S_tt = E|T_k|^2
        s_tt = np.mean(np.abs(t_b) ** 2, axis=(0, -2))
        # Cross-power S_ft = E[conj(F_k) * T_k]
        s_ft = np.mean(np.conj(f_b) * t_b, axis=(0, -2))

        s_ff_list.append(s_ff)
        s_tt_list.append(s_tt)
        s_ft_list.append(s_ft)

    S_ff = np.stack(s_ff_list, axis=0)  # (n_bands, ..., n_k)
    S_tt = np.stack(s_tt_list, axis=0)
    S_ft = np.stack(s_ft_list, axis=0)

    return S_ff, S_tt, S_ft


def compute_wiener_gains(
    S_ff: np.ndarray,
    S_tt: np.ndarray,
    S_ft: np.ndarray,
    variant: str = "spec",
    gain_min: float = 0.5,
    gain_max: float = 3.0,
    smooth_window: int = 3,
) -> np.ndarray:
    """Compute regularized Wiener restoration gains W(k).

    Args:
        S_ff: Forecast auto-power spectrum (..., n_k).
        S_tt: Ground truth auto-power spectrum (..., n_k).
        S_ft: Complex cross-power spectrum (..., n_k).
        variant: 'mse' (minimum MSE) or 'spec' (spectrum-restoring).
        gain_min: Minimum clipping bound (default 0.5).
        gain_max: Maximum clipping bound (default 3.0).
        smooth_window: Window size for moving average smoothing across k.

    Returns:
        Regularized real transfer gains W of matching shape (..., n_k).
    """
    eps = 1e-10

    if variant.lower() == "mse":
        # W_mse = Re(S_ft* / S_ff)
        raw_gain = np.real(np.conj(S_ft) / (S_ff + eps))
    elif variant.lower() == "spec":
        # Classical PSF Wiener restoration form:
        # H = S_ft / S_tt
        # S_nn = S_ff - 2 * Re(conj(H) * S_ft) + |H|^2 * S_tt
        # W = Re(conj(H) / (|H|^2 + S_nn / S_tt))
        H = S_ft / (S_tt + eps)
        H_abs2 = np.abs(H) ** 2
        S_nn = np.maximum(0.0, S_ff - 2.0 * np.real(np.conj(H) * S_ft) + H_abs2 * S_tt)
        noise_to_signal = S_nn / (S_tt + eps)
        raw_gain = np.real(np.conj(H) / (H_abs2 + noise_to_signal + eps))
    else:
        raise ValueError(f"Unknown Wiener gain variant: {variant}. Choose 'mse' or 'spec'.")

    # Regularization 1: Smooth gains across wavenumber k (last axis)
    smoothed = raw_gain.copy()
    n_k = smoothed.shape[-1]
    half_w = smooth_window // 2

    for k in range(3, n_k):
        k_start = max(0, k - half_w)
        k_end = min(n_k, k + half_w + 1)
        smoothed[..., k] = np.mean(raw_gain[..., k_start:k_end], axis=-1)

    # Regularization 2: Hard gain clipping
    gains = np.clip(smoothed, gain_min, gain_max)

    # Regularization 3: Preserve planetary scales (k <= 2)
    gains[..., :3] = 1.0

    return gains.astype(np.float32)


def apply_wiener_filter(
    field: Union[torch.Tensor, np.ndarray],
    gains: Union[torch.Tensor, np.ndarray],
    band_indices: Optional[List[np.ndarray]] = None,
    climatology: Optional[Union[torch.Tensor, np.ndarray]] = None,
    clip_q: bool = True,
    q_var_idx: Optional[int] = 2,
) -> Tuple[Union[torch.Tensor, np.ndarray], Dict[str, Any]]:
    """Apply zonal Wiener restoration gains in the Fourier domain.

    Args:
        field: Forecast field of shape (..., H=64, W=128) or (..., V=3, H=64, W=128).
        gains: Precomputed Wiener gains array/tensor.
               Shape can be (n_k,), (n_bands, n_k), or (..., n_bands, n_k).
        band_indices: List of latitude index arrays corresponding to n_bands.
        climatology: Optional climatology field for anomaly processing.
        clip_q: Whether to enforce physical non-negativity (Q >= 0).
        q_var_idx: Variable index for humidity.

    Returns:
        (filtered_field, stats_dict)
    """
    is_numpy = isinstance(field, np.ndarray)
    if is_numpy:
        x = torch.from_numpy(field.copy())
    else:
        x = field.clone()

    if isinstance(gains, np.ndarray):
        g = torch.from_numpy(gains.copy()).to(x.device, dtype=torch.float32)
    else:
        g = gains.to(x.device, dtype=torch.float32)

    stats: Dict[str, Any] = {
        "clipped_q_count": 0,
        "total_q_count": 0,
        "clipped_q_fraction": 0.0,
    }

    # Short-circuit if gains are all ones (identity)
    if torch.allclose(g, torch.ones_like(g), atol=1e-5):
        if clip_q and q_var_idx is not None and x.ndim >= 3 and x.shape[-3] > q_var_idx:
            q_slice = x[..., q_var_idx, :, :]
            clipped = q_slice < 0.0
            stats["clipped_q_count"] = int(clipped.sum().item())
            stats["total_q_count"] = int(q_slice.numel())
            stats["clipped_q_fraction"] = float(stats["clipped_q_count"] / max(1, stats["total_q_count"]))
            q_slice.clamp_(min=0.0)
        res = x.numpy() if is_numpy else x
        return res, stats

    # Work on anomalies if climatology is provided
    clim_tensor = None
    if climatology is not None:
        if isinstance(climatology, np.ndarray):
            clim_tensor = torch.from_numpy(climatology).to(x.device, dtype=x.dtype)
        else:
            clim_tensor = climatology.to(x.device, dtype=x.dtype)
        x_target = x - clim_tensor
    else:
        x_target = x

    H, W = x_target.shape[-2], x_target.shape[-1]
    # Compute zonal rFFT along longitude
    F_k = torch.fft.rfft(x_target, dim=-1)  # (..., H, n_k) complex

    if band_indices is None or len(band_indices) == 1:
        # Uniform gain across all latitudes
        # Broadcast gain across trailing dimensions
        F_k_filtered = F_k * g
    else:
        # Apply band-specific gains
        F_k_filtered = F_k.clone()
        for b_idx, lats in enumerate(band_indices):
            # g shape: (..., n_bands, n_k)
            band_gain = g[..., b_idx, :]
            # Insert singleton dimension for latitude broadcast: (..., 1, n_k)
            band_gain_lat = band_gain.unsqueeze(-2)
            F_k_filtered[..., lats, :] = F_k[..., lats, :] * band_gain_lat

    # Inverse rFFT along longitude
    y_filtered = torch.fft.irfft(F_k_filtered, n=W, dim=-1)

    # Re-add climatology
    if clim_tensor is not None:
        result = clim_tensor + y_filtered
    else:
        result = y_filtered

    # Physical constraint on Q
    if clip_q and q_var_idx is not None and result.ndim >= 3 and result.shape[-3] > q_var_idx:
        q_slice = result[..., q_var_idx, :, :]
        clipped = q_slice < 0.0
        stats["clipped_q_count"] = int(clipped.sum().item())
        stats["total_q_count"] = int(q_slice.numel())
        stats["clipped_q_fraction"] = float(stats["clipped_q_count"] / max(1, stats["total_q_count"]))
        q_slice.clamp_(min=0.0)

    res = result.numpy() if is_numpy else result
    return res, stats


def fit_wiener_gains(forecast_spectra: np.ndarray, truth_spectra: np.ndarray, snr_prior: float = 10.0) -> np.ndarray:
    """Legacy helper for backward compatibility with phase stubs."""
    ratio = np.sqrt(truth_spectra / (forecast_spectra + 1e-8))
    gains = ratio / (1.0 + (1.0 / snr_prior))
    return np.clip(gains, 0.5, 3.0)
