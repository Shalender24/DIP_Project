"""Baseline forecast generators and ground truth extractor (Phase 5).

Generates and saves standardized Zarr stores for all comparison baselines:
1. Ground Truth (ERA5 valid time reanalysis states)
2. Persistence (initial state frozen across all lead times)
3. Climatology (WeatherBench 2 dayofyear/hour climatology)
4. IFS HRES (operational deterministic NWP forecasts from ECMWF)

All stores share the identical dimension layout, coordinate names, and physical units:
    Dims: (init_time, lead_hours, var, latitude, longitude)
    Vars: ['Z500' [gpm], 'T850' [K], 'Q700' [g/kg]]
"""

import argparse
import os
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import xarray as xr

from src.common.logging import setup_logger
from src.data.stats import load_stats
from src.forecast import (
    denormalize_to_eval_vars,
    get_init_indices,
    EVAL_VARS,
    G_ACCEL,
)

logger = setup_logger("baselines")


def save_eval_dataset(
    data: np.ndarray,
    init_times: np.ndarray,
    lead_hours: np.ndarray,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    output_path: Path,
    baseline_name: str,
    split: str,
    attrs: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save evaluation array into a standardized Zarr store."""
    num_inits = len(init_times)
    lead_steps = len(lead_hours)

    ds = xr.Dataset(
        data_vars={
            "forecast": (
                ("init_time", "lead_hours", "var", "latitude", "longitude"),
                data.astype(np.float32),
            )
        },
        coords={
            "init_time": init_times,
            "lead_hours": lead_hours.astype(np.int32),
            "var": EVAL_VARS,
            "latitude": latitudes.astype(np.float32),
            "longitude": longitudes.astype(np.float32),
        },
        attrs={
            "baseline": baseline_name,
            "split": split,
            "units_Z500": "gpm",
            "units_T850": "K",
            "units_Q700": "g/kg",
            **(attrs or {}),
        },
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    chunk_spec = {
        "init_time": min(20, num_inits),
        "lead_hours": lead_steps,
        "var": len(EVAL_VARS),
        "latitude": len(latitudes),
        "longitude": len(longitudes),
    }
    ds = ds.chunk(chunk_spec)
    ds.to_zarr(output_path, mode="w", consolidated=True)
    logger.info(f"Saved {baseline_name} store ({split}) to: {output_path}")
    return output_path


def build_truth_store(
    split: str = "val",
    output_path: Optional[Union[str, Path]] = None,
    lead_steps: int = 20,
    init_interval_hours: int = 12,
    dry_run_count: Optional[int] = None,
    processed_dir: Union[str, Path] = "data/processed",
    stats_path: Union[str, Path] = "data/stats/state_stats.npz",
) -> Path:
    """Extract Ground Truth ERA5 states corresponding to valid forecast times."""
    if split == "test" and os.environ.get("ALLOW_TEST") != "1":
        raise PermissionError("Access to test split is protected. Set ALLOW_TEST=1.")

    processed_dir = Path(processed_dir)
    times = np.load(processed_dir / f"{split}_times.npy")
    state_mmap = np.load(processed_dir / f"{split}_state.npy", mmap_mode="r")

    stats = load_stats(stats_path)
    mean, std = stats["mean"], stats["std"]
    lats, lons = stats["latitudes"], stats["longitudes"]

    init_indices = get_init_indices(
        times=times,
        lead_steps=lead_steps,
        interval_hours=init_interval_hours,
        dry_run_count=dry_run_count,
    )
    num_inits = len(init_indices)
    init_times = times[init_indices]
    lead_hours = np.array([(s + 1) * 6 for s in range(lead_steps)], dtype=np.int32)

    logger.info(f"Extracting Truth for {split}: {num_inits} initializations x {lead_steps} leads")
    n_lat, n_lon = state_mmap.shape[-2], state_mmap.shape[-1]
    truth_array = np.empty((num_inits, lead_steps, 3, n_lat, n_lon), dtype=np.float32)

    for i, idx in enumerate(init_indices):
        valid_indices = [idx + s + 1 for s in range(lead_steps)]
        z_slice = state_mmap[valid_indices]  # (lead_steps, 78, n_lat, n_lon)
        truth_array[i] = denormalize_to_eval_vars(z_slice, mean, std)

    if output_path is None:
        output_path = Path("results/forecasts") / f"truth_{split}.zarr"

    return save_eval_dataset(
        data=truth_array,
        init_times=init_times,
        lead_hours=lead_hours,
        latitudes=lats,
        longitudes=lons,
        output_path=Path(output_path),
        baseline_name="truth",
        split=split,
        attrs={"description": f"ERA5 Ground Truth for {split} split"},
    )


def build_persistence_store(
    split: str = "val",
    output_path: Optional[Union[str, Path]] = None,
    lead_steps: int = 20,
    init_interval_hours: int = 12,
    dry_run_count: Optional[int] = None,
    processed_dir: Union[str, Path] = "data/processed",
    stats_path: Union[str, Path] = "data/stats/state_stats.npz",
) -> Path:
    """Generate Persistence baseline (freezes t=0 state across all lead times)."""
    if split == "test" and os.environ.get("ALLOW_TEST") != "1":
        raise PermissionError("Access to test split is protected. Set ALLOW_TEST=1.")

    processed_dir = Path(processed_dir)
    times = np.load(processed_dir / f"{split}_times.npy")
    state_mmap = np.load(processed_dir / f"{split}_state.npy", mmap_mode="r")

    stats = load_stats(stats_path)
    mean, std = stats["mean"], stats["std"]
    lats, lons = stats["latitudes"], stats["longitudes"]

    init_indices = get_init_indices(
        times=times,
        lead_steps=lead_steps,
        interval_hours=init_interval_hours,
        dry_run_count=dry_run_count,
    )
    num_inits = len(init_indices)
    init_times = times[init_indices]
    lead_hours = np.array([(s + 1) * 6 for s in range(lead_steps)], dtype=np.int32)

    logger.info(f"Generating Persistence for {split}: {num_inits} initializations x {lead_steps} leads")

    # Slice states at initialization time t
    init_states_z = state_mmap[init_indices]  # (num_inits, 78, n_lat, n_lon)
    init_states_phys = denormalize_to_eval_vars(init_states_z, mean, std)  # (num_inits, 3, n_lat, n_lon)

    # Replicate across all lead steps: (num_inits, lead_steps, 3, n_lat, n_lon)
    persistence_array = np.repeat(init_states_phys[:, np.newaxis, :, :, :], lead_steps, axis=1)

    if output_path is None:
        output_path = Path("results/forecasts") / f"persistence_{split}.zarr"

    return save_eval_dataset(
        data=persistence_array,
        init_times=init_times,
        lead_hours=lead_hours,
        latitudes=lats,
        longitudes=lons,
        output_path=Path(output_path),
        baseline_name="persistence",
        split=split,
        attrs={"description": f"Persistence baseline (frozen t_0 state) for {split} split"},
    )


def build_climatology_store(
    split: str = "val",
    output_path: Optional[Union[str, Path]] = None,
    lead_steps: int = 20,
    init_interval_hours: int = 12,
    dry_run_count: Optional[int] = None,
    processed_dir: Union[str, Path] = "data/processed",
    clim_path: Union[str, Path] = "data/raw/climatology.zarr",
    stats_path: Union[str, Path] = "data/stats/state_stats.npz",
) -> Path:
    """Generate WeatherBench 2 Climatology baseline mapped to valid forecast times."""
    if split == "test" and os.environ.get("ALLOW_TEST") != "1":
        raise PermissionError("Access to test split is protected. Set ALLOW_TEST=1.")

    processed_dir = Path(processed_dir)
    clim_path = Path(clim_path)
    times = np.load(processed_dir / f"{split}_times.npy")
    stats = load_stats(stats_path)
    lats, lons = stats["latitudes"], stats["longitudes"]

    init_indices = get_init_indices(
        times=times,
        lead_steps=lead_steps,
        interval_hours=init_interval_hours,
        dry_run_count=dry_run_count,
    )
    num_inits = len(init_indices)
    init_times = times[init_indices]
    lead_hours = np.array([(s + 1) * 6 for s in range(lead_steps)], dtype=np.int32)

    logger.info(f"Generating Climatology for {split}: {num_inits} inits x {lead_steps} leads")
    ds_clim = xr.open_zarr(clim_path)

    # Pre-allocate climatology array: (num_inits, lead_steps, 3, n_lat, n_lon)
    clim_array = np.empty((num_inits, lead_steps, 3, len(lats), len(lons)), dtype=np.float32)

    # For each lead step, compute valid times across all inits and vector-index climatology
    for s, lead_h in enumerate(lead_hours):
        lead_td = np.timedelta64(int(lead_h), "h")
        valid_times = pd.to_datetime(init_times + lead_td)

        doys = xr.DataArray(valid_times.day_of_year.values, dims="init")
        hours = xr.DataArray(valid_times.hour.values, dims="init")

        z500 = (
            ds_clim["geopotential"]
            .sel(dayofyear=doys, hour=hours, level=500)
            .transpose("init", "latitude", "longitude")
            .values
            / G_ACCEL
        ).astype(np.float32)
        t850 = (
            ds_clim["temperature"]
            .sel(dayofyear=doys, hour=hours, level=850)
            .transpose("init", "latitude", "longitude")
            .values
        ).astype(np.float32)
        q700 = (
            ds_clim["specific_humidity"]
            .sel(dayofyear=doys, hour=hours, level=700)
            .transpose("init", "latitude", "longitude")
            .values
            * 1000.0
        ).astype(np.float32)

        clim_array[:, s, 0, :, :] = z500
        clim_array[:, s, 1, :, :] = t850
        clim_array[:, s, 2, :, :] = q700

    if output_path is None:
        output_path = Path("results/forecasts") / f"climatology_{split}.zarr"

    return save_eval_dataset(
        data=clim_array,
        init_times=init_times,
        lead_hours=lead_hours,
        latitudes=lats,
        longitudes=lons,
        output_path=Path(output_path),
        baseline_name="climatology",
        split=split,
        attrs={"description": f"WeatherBench 2 Climatology baseline for {split} split"},
    )


def build_ifs_store(
    output_path: Optional[Union[str, Path]] = None,
    lead_steps: int = 20,
    init_interval_hours: int = 12,
    dry_run_count: Optional[int] = None,
    processed_dir: Union[str, Path] = "data/processed",
    ifs_path: Union[str, Path] = "data/raw/ifs_hres.zarr",
    stats_path: Union[str, Path] = "data/stats/state_stats.npz",
) -> Path:
    """Slice and scale IFS HRES operational forecasts for 2020 test split."""
    if os.environ.get("ALLOW_TEST") != "1":
        raise PermissionError("Access to IFS test split is protected. Set ALLOW_TEST=1.")

    processed_dir = Path(processed_dir)
    ifs_path = Path(ifs_path)
    times = np.load(processed_dir / "test_times.npy")
    stats = load_stats(stats_path)
    lats, lons = stats["latitudes"], stats["longitudes"]

    init_indices = get_init_indices(
        times=times,
        lead_steps=lead_steps,
        interval_hours=init_interval_hours,
        dry_run_count=dry_run_count,
    )
    init_times = times[init_indices]
    lead_hours = np.array([(s + 1) * 6 for s in range(lead_steps)], dtype=np.int32)
    lead_deltas = [np.timedelta64(int(h), "h") for h in lead_hours]

    logger.info(f"Slicing IFS HRES: {len(init_times)} initializations x {lead_steps} leads")
    ds_ifs = xr.open_zarr(ifs_path)

    # Intersect available init_times and lead_deltas in IFS
    available_inits = np.intersect1d(init_times, ds_ifs.time.values)
    if len(available_inits) < len(init_times):
        logger.warning(
            f"IFS store contains {len(available_inits)} of {len(init_times)} requested init times."
        )

    available_leads = np.intersect1d(lead_deltas, ds_ifs.prediction_timedelta.values)
    if len(available_leads) < len(lead_deltas):
        logger.warning(
            f"IFS store contains {len(available_leads)} of {len(lead_deltas)} requested lead times. "
            "Skipping full IFS baseline creation (detailed IFS comparison is conducted in Phase 8)."
        )
        return None

    # Subsetting IFS on (time, prediction_timedelta)
    ifs_sub = ds_ifs.sel(time=available_inits, prediction_timedelta=available_leads)
    if "latitude" in ifs_sub.dims and "longitude" in ifs_sub.dims:
        ifs_sub = ifs_sub.transpose("time", "prediction_timedelta", "level", "latitude", "longitude")

    z500 = (ifs_sub["geopotential"].sel(level=500).values / G_ACCEL).astype(np.float32)
    t850 = (ifs_sub["temperature"].sel(level=850).values).astype(np.float32)
    q700 = (ifs_sub["specific_humidity"].sel(level=700).values * 1000.0).astype(np.float32)

    # Stack to (num_inits, lead_steps, 3, n_lat, n_lon)
    ifs_array = np.stack([z500, t850, q700], axis=2)

    if output_path is None:
        output_path = Path("results/forecasts") / "ifs_test.zarr"

    return save_eval_dataset(
        data=ifs_array,
        init_times=available_inits,
        lead_hours=lead_hours,
        latitudes=lats,
        longitudes=lons,
        output_path=Path(output_path),
        baseline_name="ifs_hres",
        split="test",
        attrs={"description": "ECMWF IFS HRES Operational Forecasts (2.8125 deg)"},
    )


def build_all_baselines(
    split: str = "val",
    output_dir: Union[str, Path] = "results/forecasts",
    lead_steps: int = 20,
    init_interval_hours: int = 12,
    dry_run_count: Optional[int] = None,
) -> Dict[str, Path]:
    """Generate all baseline stores for a specified split."""
    output_dir = Path(output_dir)
    results = {}

    logger.info(f"=== Generating All Baselines for Split: {split} ===")

    # 1. Ground Truth
    results["truth"] = build_truth_store(
        split=split,
        output_path=output_dir / f"truth_{split}.zarr",
        lead_steps=lead_steps,
        init_interval_hours=init_interval_hours,
        dry_run_count=dry_run_count,
    )

    # 2. Persistence
    results["persistence"] = build_persistence_store(
        split=split,
        output_path=output_dir / f"persistence_{split}.zarr",
        lead_steps=lead_steps,
        init_interval_hours=init_interval_hours,
        dry_run_count=dry_run_count,
    )

    # 3. Climatology
    results["climatology"] = build_climatology_store(
        split=split,
        output_path=output_dir / f"climatology_{split}.zarr",
        lead_steps=lead_steps,
        init_interval_hours=init_interval_hours,
        dry_run_count=dry_run_count,
    )

    # 4. IFS HRES (only applicable for test split)
    if split == "test":
        results["ifs"] = build_ifs_store(
            output_path=output_dir / "ifs_test.zarr",
            lead_steps=lead_steps,
            init_interval_hours=init_interval_hours,
            dry_run_count=dry_run_count,
        )

    logger.info(f"=== Completed Baselines for {split} ===")
    return results


def main():
    parser = argparse.ArgumentParser(description="Baseline store generator (Phase 5)")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Dataset split")
    parser.add_argument(
        "--baseline",
        type=str,
        default="all",
        choices=["all", "truth", "persistence", "climatology", "ifs"],
        help="Which baseline to build",
    )
    parser.add_argument("--output_dir", type=str, default="results/forecasts", help="Output directory")
    parser.add_argument("--lead_steps", type=int, default=20, help="Number of 6h lead steps")
    parser.add_argument("--init_interval_hours", type=int, default=12, help="Initialization interval in hours")
    parser.add_argument("--dry_run_count", type=int, default=None, help="Limit number of initializations")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)

    if args.baseline == "all":
        build_all_baselines(
            split=args.split,
            output_dir=out_dir,
            lead_steps=args.lead_steps,
            init_interval_hours=args.init_interval_hours,
            dry_run_count=args.dry_run_count,
        )
    elif args.baseline == "truth":
        build_truth_store(
            split=args.split,
            output_path=out_dir / f"truth_{args.split}.zarr",
            lead_steps=args.lead_steps,
            init_interval_hours=args.init_interval_hours,
            dry_run_count=args.dry_run_count,
        )
    elif args.baseline == "persistence":
        build_persistence_store(
            split=args.split,
            output_path=out_dir / f"persistence_{args.split}.zarr",
            lead_steps=args.lead_steps,
            init_interval_hours=args.init_interval_hours,
            dry_run_count=args.dry_run_count,
        )
    elif args.baseline == "climatology":
        build_climatology_store(
            split=args.split,
            output_path=out_dir / f"climatology_{args.split}.zarr",
            lead_steps=args.lead_steps,
            init_interval_hours=args.init_interval_hours,
            dry_run_count=args.dry_run_count,
        )
    elif args.baseline == "ifs":
        build_ifs_store(
            output_path=out_dir / f"ifs_{args.split}.zarr",
            lead_steps=args.lead_steps,
            init_interval_hours=args.init_interval_hours,
            dry_run_count=args.dry_run_count,
        )


if __name__ == "__main__":
    main()
