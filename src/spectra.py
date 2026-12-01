"""Power spectrum analysis and radial/zonal wavenumber spectral ratio computation."""

from typing import Tuple, Optional, Union
import numpy as np


def compute_zonal_power_spectrum(
    field: np.ndarray,
    latitudes: Optional[np.ndarray] = None,
    lat_min: float = 20.0,
    lat_max: float = 70.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute zonally averaged power spectrum across longitudes, optionally restricted to mid-latitudes.

    Follows standard spherical meteorological analysis: computes 1D real FFT along
    the longitude dimension for each latitude row, weights by cos(latitude), and averages
    over mid-latitudes (20 to 70 deg north/south) to eliminate pole-singularity distortions.

    Args:
        field: 2D array of shape (lat=64, lon=128) or (..., lat=64, lon=128).
        latitudes: Latitude coordinate array of length 64 (degrees).
        lat_min: Minimum absolute latitude for mid-latitude averaging (default: 20 deg).
        lat_max: Maximum absolute latitude for mid-latitude averaging (default: 70 deg).

    Returns:
        Tuple of (wavenumbers, power_spectrum) where wavenumbers has length (n_lon // 2 + 1).
    """
    field = np.asarray(field, dtype=np.float64)
    n_lon = field.shape[-1]

    # Real FFT along longitude (last axis)
    fft_vals = np.fft.rfft(field, axis=-1)
    # Power spectrum normalized by longitudinal dimension
    power = (np.abs(fft_vals) ** 2) / n_lon

    # Filter and weight by latitudes if provided
    if latitudes is not None:
        abs_lats = np.abs(latitudes)
        mask = (abs_lats >= lat_min) & (abs_lats <= lat_max)
        if not np.any(mask):
            mask = np.ones(len(latitudes), dtype=bool)

        cos_lats = np.cos(np.deg2rad(latitudes))[mask]
        weights = cos_lats / np.sum(cos_lats)

        # Apply mask and weighted average along latitude axis (-2)
        power_masked = power[..., mask, :]
        weighted_power = np.tensordot(power_masked, weights, axes=([-2], [0]))

        # Average over any remaining leading batch/time dimensions
        if weighted_power.ndim > 1:
            avg_power = np.mean(weighted_power, axis=tuple(range(weighted_power.ndim - 1)))
        else:
            avg_power = weighted_power
    else:
        # Simple arithmetic mean along latitude and leading dims
        avg_power = np.mean(power, axis=tuple(range(power.ndim - 1)))

    wavenumbers = np.arange(len(avg_power), dtype=np.int32)
    return wavenumbers, avg_power


def compute_spectral_ratio(
    pred_spectrum: Union[np.ndarray, float],
    truth_spectrum: Union[np.ndarray, float],
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute ratio of predicted to ground truth power spectra E_pred(k) / E_truth(k).

    Follows WeatherBench 2 protocol: ratio of ensemble/time-averaged power spectra
    (ratio of averages rather than average of ratios).
    """
    p_pred = np.asarray(pred_spectrum, dtype=np.float64)
    p_truth = np.asarray(truth_spectrum, dtype=np.float64)
    return p_pred / (p_truth + eps)


def compute_high_k_retention(
    spectral_ratio: np.ndarray,
    k_c: int = 8,
) -> float:
    """Compute high-wavenumber retention scalar: mean(S_f(k) / S_t(k)) for k > k_c.

    Args:
        spectral_ratio: Array of spectral ratios of shape (n_k,).
        k_c: Cutoff wavenumber separating low and high frequencies (default: 8).

    Returns:
        Scalar mean retention factor over k in (k_c, max_k].
    """
    spectral_ratio = np.asarray(spectral_ratio, dtype=np.float64)
    if len(spectral_ratio) <= k_c + 1:
        return float(spectral_ratio[-1])
    high_k_slice = spectral_ratio[k_c + 1 :]
    return float(np.mean(high_k_slice))
