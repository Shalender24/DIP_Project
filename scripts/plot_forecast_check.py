"""Diagnostic spot-check plotting script for Phase 5 forecasts.

Produces a 3x3 comparison figure:
- Columns: ERA5 Ground Truth, Model Forecast, Difference (Forecast - Truth)
- Rows: Z500 (gpm), T850 (K), Q700 (g/kg)
At lead day 3 (lead_hours = 72).
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from src.common.logging import setup_logger

logger = setup_logger("plot_forecast_check")


def plot_spot_check(
    forecast_zarr: Union[str, Path],
    truth_zarr: Union[str, Path],
    output_png: Union[str, Path],
    init_time_idx: int = 0,
    lead_hours: int = 72,
) -> Path:
    """Generate and save 3x3 diagnostic spot plot."""
    forecast_zarr = Path(forecast_zarr)
    truth_zarr = Path(truth_zarr)
    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading forecast: {forecast_zarr}")
    ds_fc = xr.open_zarr(forecast_zarr)
    logger.info(f"Loading truth: {truth_zarr}")
    ds_tr = xr.open_zarr(truth_zarr)

    # Coordinates
    lats = ds_fc.latitude.values
    lons = ds_fc.longitude.values
    init_val = ds_fc.init_time.values[init_time_idx]
    init_str = str(init_val)[:19]

    # Select init_time and lead_hours
    fc_slice = ds_fc["forecast"].sel(lead_hours=lead_hours).isel(init_time=init_time_idx)
    tr_slice = ds_tr["forecast"].sel(lead_hours=lead_hours).isel(init_time=init_time_idx)

    vars_info = [
        {"name": "Z500", "units": "gpm", "cmap": "viridis", "diff_cmap": "RdBu_r"},
        {"name": "T850", "units": "K", "cmap": "coolwarm", "diff_cmap": "RdBu_r"},
        {"name": "Q700", "units": "g/kg", "cmap": "Blues", "diff_cmap": "BrBG"},
    ]

    fig, axes = plt.subplots(3, 3, figsize=(16, 12), constrained_layout=True)
    fig.suptitle(
        f"Forecast Spot Check: Lead +{lead_hours}h (Day {lead_hours // 24}) | Init: {init_str}",
        fontsize=16,
        fontweight="bold",
    )

    for row_idx, info in enumerate(vars_info):
        v_name = info["name"]
        u_name = info["units"]

        tr_data = tr_slice.sel(var=v_name).values
        fc_data = fc_slice.sel(var=v_name).values
        diff_data = fc_data - tr_data

        vmin = min(tr_data.min(), fc_data.min())
        vmax = max(tr_data.max(), fc_data.max())
        max_diff = np.percentile(np.abs(diff_data), 99)

        # 1. Truth
        ax_tr = axes[row_idx, 0]
        im_tr = ax_tr.imshow(
            tr_data,
            origin="lower",
            extent=[lons[0], lons[-1], lats[0], lats[-1]],
            cmap=info["cmap"],
            vmin=vmin,
            vmax=vmax,
            aspect="auto",
        )
        ax_tr.set_title(f"Truth: {v_name} [{u_name}]", fontweight="semibold")
        fig.colorbar(im_tr, ax=ax_tr, orientation="horizontal", pad=0.08, shrink=0.8)

        # 2. Forecast
        ax_fc = axes[row_idx, 1]
        im_fc = ax_fc.imshow(
            fc_data,
            origin="lower",
            extent=[lons[0], lons[-1], lats[0], lats[-1]],
            cmap=info["cmap"],
            vmin=vmin,
            vmax=vmax,
            aspect="auto",
        )
        ax_fc.set_title(f"Forecast: {v_name} [{u_name}]", fontweight="semibold")
        fig.colorbar(im_fc, ax=ax_fc, orientation="horizontal", pad=0.08, shrink=0.8)

        # 3. Difference (Forecast - Truth)
        ax_df = axes[row_idx, 2]
        im_df = ax_df.imshow(
            diff_data,
            origin="lower",
            extent=[lons[0], lons[-1], lats[0], lats[-1]],
            cmap=info["diff_cmap"],
            vmin=-max_diff,
            vmax=max_diff,
            aspect="auto",
        )
        ax_df.set_title(f"Diff (Pred - True): {v_name} [{u_name}]", fontweight="semibold")
        fig.colorbar(im_df, ax=ax_df, orientation="horizontal", pad=0.08, shrink=0.8)

        for col_ax in [ax_tr, ax_fc, ax_df]:
            col_ax.set_xlabel("Longitude")
            col_ax.set_ylabel("Latitude")

    plt.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"Diagnostic plot saved to: {output_png}")
    return output_png


def main():
    parser = argparse.ArgumentParser(description="Forecast diagnostic spot-check plot")
    parser.add_argument("--forecast", type=str, required=True, help="Path to forecast zarr store")
    parser.add_argument("--truth", type=str, required=True, help="Path to truth zarr store")
    parser.add_argument("--output", type=str, required=True, help="Path to output PNG image")
    parser.add_argument("--init_idx", type=int, default=0, help="Index of initialization to plot")
    parser.add_argument("--lead_hours", type=int, default=72, help="Lead hours to plot (default 72h = Day 3)")
    args = parser.parse_args()

    plot_spot_check(
        forecast_zarr=args.forecast,
        truth_zarr=args.truth,
        output_png=args.output,
        init_time_idx=args.init_idx,
        lead_hours=args.lead_hours,
    )


if __name__ == "__main__":
    main()
