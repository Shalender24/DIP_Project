"""Spherical geometry and latitude weighting utilities."""

import numpy as np


def lat_weights(lat_deg: np.ndarray) -> np.ndarray:
    """Compute normalized latitude area weights for global grid evaluation.

    Weight for latitude phi is proportional to cos(phi), normalized
    so that mean(weights) == 1.0.

    Args:
        lat_deg: 1D array of latitude coordinates in degrees [-90, 90].

    Returns:
        1D array of normalized latitude weights matching lat_deg shape.
    """
    rad = np.deg2rad(lat_deg)
    cos_lat = np.cos(rad)
    # Avoid zero division if at poles exactly
    weights = cos_lat / np.mean(cos_lat)
    return weights


def latlon_to_cartesian(lat_deg: np.ndarray, lon_deg: np.ndarray, radius: float = 1.0) -> np.ndarray:
    """Convert spherical latitude/longitude to 3D Cartesian coordinates (x, y, z).

    Args:
        lat_deg: Latitude in degrees.
        lon_deg: Longitude in degrees.
        radius: Sphere radius (default 1.0 for unit sphere).

    Returns:
        Array of shape (..., 3) with (x, y, z) coordinates.
    """
    lat_rad = np.deg2rad(lat_deg)
    lon_rad = np.deg2rad(lon_deg)

    x = radius * np.cos(lat_rad) * np.cos(lon_rad)
    y = radius * np.cos(lat_rad) * np.sin(lon_rad)
    z = radius * np.sin(lat_rad)
    return np.stack([x, y, z], axis=-1)
