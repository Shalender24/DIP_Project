"""Diagnostic spot-check plotting script for Phase 6 post-processing.

Produces a comparison figure:
1. Top row: Zonal power spectral ratio E_model(k) / E_truth(k) for P0, P1, and P2
   across Z500, T850, and Q700 at lead day 3 (72h).
2. Bottom rows: Spatial difference fields (Forecast - Truth) for P0, P1, and P2
   to inspect edge sharpening, Gibbs ringing, and polar boundary stability.
"""

import argparse
import sys
from pathlib import Path
from typing import Union

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from src.common.logging import setup_logger
from src.spectra import compute_zonal_power_spectrum

logger = setup_logger("plot_post_check")


def plot_post_check(
    p0_zarr: Union[str, Path],
    p1_zarr: Union[str, Path],
    p2_zarr: Union[str, Path],
    truth_zarr: Union[str, Path],
    output_png: Union[str, Path],
    lead_hours: int = 72,
    init_time_idx: int = 0,
) -> Path:
    """Generate diagnostic comparison figure for P0, P1, and P2."""
    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    ds_p0 = xr.open_zarr(p0_zarr)
    ds_p1 = xr.open_zarr(p1_zarr)
    ds_p2 = xr.open_zarr(p2_zarr)
    ds_tr = xr.open_zarr(truth_zarr)

    lats = ds_p0.latitude.values
    lons = ds_p0.longitude.values
    init_str = str(ds_p0.init_time.values[init_time_idx])[:19]

    # Slices at chosen lead and init
    p0_lead = ds_p0["forecast"].sel(lead_hours=lead_hours).isel(init_time=init_time_idx).values
    p1_lead = ds_p1["forecast"].sel(lead_hours=lead_hours).isel(init_time=init_time_idx).values
    p2_lead = ds_p2["forecast"].sel(lead_hours=lead_hours).isel(init_time=init_time_idx).values
    tr_lead = ds_tr["forecast"].sel(lead_hours=lead_hours).isel(init_time=init_time_idx).values

    eval_vars = ["Z500", "T850", "Q700"]

    fig = plt.figure(figsize=(16, 11), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.2])

    fig.suptitle(
        f"Phase 6 Post-Processing Check: Lead +{lead_hours}h (Day {lead_hours // 24}) | Init: {init_str}",
        fontsize=15,
        fontweight="bold",
    )

    # 1. Top row: Zonal Spectral Ratios E_pred(k) / E_truth(k)
    for v_idx, var_name in enumerate(eval_vars):
        ax = fig.add_subplot(gs[0, v_idx])

        _, spec_tr = compute_zonal_power_spectrum(tr_lead[v_idx], latitudes=lats)
        k_w, spec_p0 = compute_zonal_power_spectrum(p0_lead[v_idx], latitudes=lats)
        _, spec_p1 = compute_zonal_power_spectrum(p1_lead[v_idx], latitudes=lats)
        _, spec_p2 = compute_zonal_power_spectrum(p2_lead[v_idx], latitudes=lats)

        ratio_p0 = spec_p0 / (spec_tr + 1e-8)
        ratio_p1 = spec_p1 / (spec_tr + 1e-8)
        ratio_p2 = spec_p2 / (spec_tr + 1e-8)

        ax.axhline(1.0, color="black", linestyle="--", alpha=0.7, label="Truth (1.0)")
        ax.plot(k_w, ratio_p0, label="P0 (Raw)", color="#1f77b4", linewidth=2.0)
        ax.plot(k_w, ratio_p1, label="P1 (Unsharp)", color="#2ca02c", linewidth=2.0)
        ax.plot(k_w, ratio_p2, label="P2 (Wiener)", color="#ff7f0e", linewidth=2.0)

        ax.set_title(f"{var_name} Spectral Ratio", fontsize=12, fontweight="bold")
        ax.set_xlabel("Zonal Wavenumber k")
        ax.set_ylabel(r"$E(k) / E_{\mathrm{truth}}(k)$")
        ax.set_xlim(0, 45)
        ax.set_ylim(0.0, 2.0)
        ax.grid(True, linestyle=":", alpha=0.6)
        if v_idx == 0:
            ax.legend(loc="upper right", frameon=True)

    # 2. Bottom row: Spatial Difference Maps (Z500)
    diff_p0 = p0_lead[0] - tr_lead[0]
    diff_p1 = p1_lead[0] - tr_lead[0]
    diff_p2 = p2_lead[0] - tr_lead[0]

    max_diff = float(np.percentile(np.abs(diff_p0), 98))
    vmin, vmax = -max_diff, max_diff

    diff_maps = [
        ("P0 - Truth (Raw Difference)", diff_p0),
        ("P1 - Truth (Unsharp Difference)", diff_p1),
        ("P2 - Truth (Wiener Difference)", diff_p2),
    ]

    for col_idx, (title, d_map) in enumerate(diff_maps):
        ax = fig.add_subplot(gs[1, col_idx])
        im = ax.imshow(
            d_map,
            origin="lower",
            extent=[float(lons.min()), float(lons.max()), float(lats.min()), float(lats.max())],
            cmap="RdBu_r",
            vmin=vmin,
            vmax=vmax,
            aspect="auto",
        )
        ax.set_title(f"Z500: {title} [gpm]", fontsize=11, fontweight="bold")
        ax.set_xlabel("Longitude [deg]")
        if col_idx == 0:
            ax.set_ylabel("Latitude [deg]")
        cbar = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.08, shrink=0.85)
        cbar.set_label("Difference [gpm]")

    plt.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved post-processing diagnostic figure: {output_png}")
    return output_png


def main():
    parser = argparse.ArgumentParser(description="Plot Phase 6 post-processing comparison figure.")
    parser.add_argument("--cond", type=str, default="C0", choices=["C0", "C1", "C2"], help="Model condition.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Dataset split.")
    parser.add_argument("--p0-store", type=str, default=None, help="P0 forecast store path.")
    parser.add_argument("--p1-store", type=str, default=None, help="P1 forecast store path.")
    parser.add_argument("--p2-store", type=str, default=None, help="P2 forecast store path.")
    parser.add_argument("--truth-store", type=str, default=None, help="Ground truth store path.")
    parser.add_argument("--output-png", type=str, default=None, help="Output PNG path.")
    parser.add_argument("--lead-hours", type=int, default=72, help="Lead hours to plot (default 72h = Day 3).")
    args = parser.parse_args()

    cond = args.cond.upper()
    split = args.split.lower()

    p0 = args.p0_store or f"results/forecasts/{cond}_seed{args.seed}_{split}.zarr"
    p1 = args.p1_store or f"results/forecasts/{cond}_seed{args.seed}_{split}_P1.zarr"
    p2 = args.p2_store or f"results/forecasts/{cond}_seed{args.seed}_{split}_P2.zarr"
    tr = args.truth_store or f"results/forecasts/truth_{split}.zarr"
    out_png = args.output_png or f"results/figures/phase6_post_check_{cond.lower()}_{split}.png"

    plot_post_check(
        p0_zarr=p0,
        p1_zarr=p1,
        p2_zarr=p2,
        truth_zarr=tr,
        output_png=out_png,
        lead_hours=args.lead_hours,
    )


if __name__ == "__main__":
    main()
