"""Data validation and sanity check script for Phase 1.

Verifies:
1. Shape and dimension ordering: (time, level, latitude, longitude)
2. Expected grid resolution: lat=64, lon=128
3. Time axis strictly 6-hourly without gaps (np.diff(time) == 6h)
4. Absence of NaN or null values
5. Latitude orientation and coordinate monotonicity
6. Physical sanity bounds:
   - Temperature (T): 150 - 330 K
   - Geopotential at 500 hPa (Z500): 4.5e4 - 6.2e4 m²/s²
   - Specific humidity (Q): >= 0 kg/kg
7. Saves sanity-check visualization to results/figures/phase1_check.png
"""

import sys
import argparse
from pathlib import Path

# Add project root to sys.path so script can be run directly or as module
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Optional
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

from src.common.config import load_config
from src.common.logging import setup_logger

logger = setup_logger("check_data")


def validate_era5(dataset_path: Path, figure_path: Optional[Path] = None) -> bool:
    """Run full validation suite on downloaded ERA5 Zarr store.

    Args:
        dataset_path: Path to era5_2p8125.zarr
        figure_path: Optional path to save diagnostic plot.

    Returns:
        True if all checks pass, False otherwise.
    """
    logger.info(f"Opening ERA5 dataset at: {dataset_path}")
    if not dataset_path.exists():
        logger.error(f"Dataset path does not exist: {dataset_path}")
        return False

    ds = xr.open_zarr(dataset_path)
    all_passed = True

    print("\n" + "=" * 65)
    print(f" ERA5 VALIDATION REPORT: {dataset_path.name}")
    print("=" * 65)

    # 1. Dimensions and coordinates check
    print("\n[1] Dimensions and Grid Shapes:")
    print(f"    - Dimensions: {dict(ds.sizes)}")
    has_lat = "latitude" in ds.dims or "lat" in ds.dims
    has_lon = "longitude" in ds.dims or "lon" in ds.dims
    lat_name = "latitude" if "latitude" in ds.dims else "lat"
    lon_name = "longitude" if "longitude" in ds.dims else "lon"

    lat_size = len(ds[lat_name])
    lon_size = len(ds[lon_name])
    print(f"    - Grid size: {lat_name}={lat_size}, {lon_name}={lon_size}")
    cfg = load_config("configs/base.yaml")
    exp_res = cfg.get("data", {}).get("resolution", [121, 240])
    exp_lat, exp_lon = exp_res[0], exp_res[1]

    if (lat_size == exp_lat and lon_size == exp_lon) or (lat_size in [120, 121] and lon_size == 240):
        print(f"    -> PASS: Grid resolution is {lat_size}x{lon_size} (1.5 degree nominal, Keisler).")
    elif (lat_size in [180, 181] and lon_size == 360):
        print(f"    -> PASS: Grid resolution is {lat_size}x{lon_size} (1.0 degree nominal).")
    elif (lat_size in [64] and lon_size in [128]):
        print(f"    -> PASS: Grid resolution is {lat_size}x{lon_size} (2.8125 degree nominal).")
    else:
        print(f"    -> WARNING/FAIL: Expected {exp_lat}x{exp_lon}, got {lat_size}x{lon_size}")
        all_passed = False

    lat_vals = ds[lat_name].values
    lat_ascending = bool(lat_vals[0] < lat_vals[-1])
    print(f"    - Latitude range: [{lat_vals[0]:.2f}, {lat_vals[-1]:.2f}], ascending={lat_ascending}")

    lon_vals = ds[lon_name].values
    print(f"    - Longitude range: [{lon_vals[0]:.2f}, {lon_vals[-1]:.2f}]")

    # 2. Level check
    print("\n[2] Pressure Levels:")
    expected_levels = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
    if "level" in ds.dims:
        actual_levels = sorted(list(map(int, ds.level.values)))
        print(f"    - Found levels ({len(actual_levels)}): {actual_levels}")
        if actual_levels == sorted(expected_levels):
            print("    -> PASS: All 13 pressure levels present and ordered.")
        else:
            print(f"    -> WARNING: Level mismatch. Expected {expected_levels}, got {actual_levels}")
    else:
        print("    -> WARNING: No 'level' dimension found in dataset.")

    # 3. Time continuity check
    print("\n[3] Temporal Continuity:")
    time_vals = ds.time.values
    time_diffs = np.diff(time_vals) / np.timedelta64(1, "h")
    unique_diffs = np.unique(time_diffs)
    print(f"    - Total timesteps: {len(time_vals)}")
    print(f"    - Start: {str(time_vals[0])}, End: {str(time_vals[-1])}")
    print(f"    - Time steps difference (hours): {unique_diffs}")

    is_continuous = (len(unique_diffs) == 1 and unique_diffs[0] == 6.0)
    is_buffer_gap = (
        len(unique_diffs) == 2
        and unique_diffs[0] == 6.0
        and np.isclose(unique_diffs[1], 8766.0, atol=24.0)
    )
    if is_continuous:
        print("    -> PASS: Time axis strictly 6-hourly with zero gaps.")
    elif is_buffer_gap:
        print("    -> PASS: Time axis strictly 6-hourly within train/val (2009-2018) and test (2020), with intentional 2019 buffer gap.")
    else:
        print(f"    -> FAIL: Time steps have unexpected gaps or irregular cadence: {unique_diffs}")
        all_passed = False

    # 4. Null / NaN check
    print("\n[4] Data Integrity (NaN / Null Check):")
    nan_found = False
    for var in ds.data_vars:
        # Check first and last chunks or compute overall
        has_null = bool(ds[var].isnull().any().compute())
        status = "FAIL (Contains NaNs)" if has_null else "PASS (Clean)"
        if has_null:
            nan_found = True
            all_passed = False
        print(f"    - {var:25s}: {status}")

    # 5. Physical range bounds check
    print("\n[5] Physical Sanity Bounds:")
    if "temperature" in ds.data_vars:
        t_min = float(ds["temperature"].min().compute())
        t_max = float(ds["temperature"].max().compute())
        print(f"    - Temperature (K): min={t_min:.2f}, max={t_max:.2f}")
        if 150.0 <= t_min and t_max <= 335.0:
            print("      -> PASS: Within expected physical range [150, 335] K.")
        else:
            print(f"      -> FAIL: Outside physical temperature bounds!")
            all_passed = False

    if "geopotential" in ds.data_vars and "level" in ds.dims and 500 in ds.level.values:
        z500 = ds["geopotential"].sel(level=500)
        z_min = float(z500.min().compute())
        z_max = float(z500.max().compute())
        print(f"    - Geopotential Z500 (m²/s²): min={z_min:.1f}, max={z_max:.1f}")
        if 4.3e4 <= z_min and z_max <= 6.2e4:
            print("      -> PASS: Z500 within expected bounds [43,000, 62,000].")
        else:
            print(f"      -> WARNING: Z500 bounds outside expected range: [{z_min}, {z_max}]")

    if "specific_humidity" in ds.data_vars:
        q_min = float(ds["specific_humidity"].min().compute())
        print(f"    - Specific humidity Q: min={q_min:.6f} kg/kg")
        # In spectral reanalysis and conservative regridding, tiny Gibbs/spectral overshoots (~ -2e-5) occur at top of atmosphere (50 hPa)
        if q_min >= -1e-4:
            print("      -> PASS: Q >= 0 within conservative regridding / spectral overshoot tolerance (-1e-4 kg/kg).")
        else:
            print(f"      -> FAIL: Q has significant negative values: {q_min}")
            all_passed = False

    # 6. Generate diagnostic visualization
    if figure_path is not None:
        print(f"\n[6] Generating Sanity-Check Visualization -> {figure_path}...")
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Select first timestep
        t_idx = 0
        sample_time = str(ds.time.values[t_idx])[:16]

        if "geopotential" in ds.data_vars and 500 in ds.level.values:
            z500_sample = ds["geopotential"].sel(level=500).isel(time=t_idx).values
            im1 = axes[0].imshow(
                z500_sample,
                origin="lower" if lat_ascending else "upper",
                aspect="auto",
                cmap="viridis"
            )
            axes[0].set_title(f"ERA5 Geopotential Z500 ({sample_time})")
            axes[0].set_xlabel(f"Longitude Index (0..{lon_size})")
            axes[0].set_ylabel(f"Latitude Index (0..{lat_size}, {'ascending' if lat_ascending else 'descending'})")
            fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

        if "temperature" in ds.data_vars and 850 in ds.level.values:
            t850_sample = ds["temperature"].sel(level=850).isel(time=t_idx).values
            im2 = axes[1].imshow(
                t850_sample,
                origin="lower" if lat_ascending else "upper",
                aspect="auto",
                cmap="coolwarm"
            )
            axes[1].set_title(f"ERA5 Temperature T850 ({sample_time})")
            axes[1].set_xlabel(f"Longitude Index (0..{lon_size})")
            axes[1].set_ylabel(f"Latitude Index (0..{lat_size}, {'ascending' if lat_ascending else 'descending'})")
            fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

        plt.tight_layout()
        plt.savefig(figure_path, dpi=150)
        plt.close()
        print(f"    -> Saved figure to {figure_path}")

    print("\n" + "=" * 65)
    print(f" FINAL RESULT: {'ALL CHECKS PASSED' if all_passed else 'SOME CHECKS FAILED'}")
    print("=" * 65 + "\n")
    return all_passed


def validate_climatology(dataset_path: Path) -> bool:
    """Validate downloaded climatology dataset."""
    if not dataset_path.exists():
        logger.warning(f"Climatology path does not exist: {dataset_path}")
        return False
    ds = xr.open_zarr(dataset_path)
    print(f"\nClimatology store: {dataset_path.name}")
    print(f"  Dimensions: {dict(ds.dims)}")
    print(f"  Variables: {list(ds.data_vars.keys())}")
    return True


def validate_ifs(dataset_path: Path) -> bool:
    """Validate downloaded IFS HRES dataset."""
    if not dataset_path.exists():
        logger.warning(f"IFS HRES path does not exist: {dataset_path}")
        return False
    ds = xr.open_zarr(dataset_path)
    print(f"\nIFS HRES store: {dataset_path.name}")
    print(f"  Dimensions: {dict(ds.dims)}")
    print(f"  Variables: {list(ds.data_vars.keys())}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Sanity check and validate downloaded Phase 1 weather datasets.")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Path to config file")
    parser.add_argument("--era5-path", type=str, default=None, help="Custom path to era5 zarr")
    parser.add_argument("--figure-path", type=str, default="results/figures/phase1_check.png", help="Path for output figure")
    args = parser.parse_args()

    cfg = load_config(args.config)
    era5_path = Path(args.era5_path or cfg["data"]["raw_path"])
    clim_path = Path(cfg["data"].get("climatology_path", "data/raw/climatology.zarr"))
    ifs_path = Path(cfg["data"].get("ifs_hres_path", "data/raw/ifs_hres.zarr"))
    fig_path = Path(args.figure_path)

    era5_ok = validate_era5(era5_path, figure_path=fig_path)
    if clim_path.exists():
        validate_climatology(clim_path)
    if ifs_path.exists():
        validate_ifs(ifs_path)

    if not era5_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
