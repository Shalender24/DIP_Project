"""Spatial windowing functions to eliminate boundary discontinuity and Gibbs ringing."""

import numpy as np


def create_tukey_window(size: int, alpha: float = 0.1) -> np.ndarray:
    """Create 1D Tukey (tapered cosine) window to suppress border artifacts.

    Args:
        size: Number of grid points.
        alpha: Fraction of window inside cosine taper [0, 1].

    Returns:
        1D array of window coefficients.
    """
    if alpha <= 0:
        return np.ones(size, dtype=np.float32)
    elif alpha >= 1:
        return np.hanning(size).astype(np.float32)

    x = np.linspace(0, 1, size)
    window = np.ones(size, dtype=np.float32)

    # Left taper
    left_mask = x < (alpha / 2.0)
    window[left_mask] = 0.5 * (1.0 + np.cos(2.0 * np.pi / alpha * (x[left_mask] - alpha / 2.0)))

    # Right taper
    right_mask = x > (1.0 - alpha / 2.0)
    window[right_mask] = 0.5 * (1.0 + np.cos(2.0 * np.pi / alpha * (x[right_mask] - 1.0 + alpha / 2.0)))

    return window
