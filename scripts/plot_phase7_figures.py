"""Generate all 7 publication-grade figures for Phase 7 Evaluation.

Outputs both 300 dpi PNG and vector PDF for:
1. Fig 1: RMSE vs lead time (Z500, T850, Q700) with 95% CIs and baselines.
2. Fig 2: ACC vs lead time with 0.6 threshold.
3. Fig 3: Zonal spectral ratio curves (24h, 72h, 120h) for all 9 combos.
4. Fig 4: 3x3 Heatmaps (C x P) for RMSE change % and high-k retention.
5. Fig 5: Synoptic cyclone case study map (Truth, C0, C1, C1+P2) and error fields.
6. Fig 6: Pareto front (RMSE vs High-k Retention).
7. Fig 7: Ringing indicator artifact bar plots (P0 vs P1 vs P2).
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from src.common.logging import setup_logger
from src.spectra import compute_zonal_power_spectrum, compute_spectral_ratio

logger = setup_logger("plot_figures")

# Pre-registered project style standards (from 00_PROJECT_OVERVIEW.md)
COLOR_MAP = {
    "C0": "#1f77b4",  # Blue
    "C1": "#ff7f0e",  # Orange
    "C2": "#2ca02c",  # Green
    "persistence": "#7f7f7f",  # Grey
    "climatology": "#8c564b",  # Brown
    "ifs": "#111111",  # Dark Charcoal / Black
}

STYLE_MAP = {
    "P0": "-",   # Solid
    "P1": "--",  # Dashed
    "P2": ":",   # Dotted
}

VAR_LABELS = {
    "Z500": "Z500 [gpm]",
    "T850": "T850 [K]",
    "Q700": "Q700 [g/kg]",
}


def save_figure(fig: plt.Figure, output_base: Path, dpi: int = 300):
    """Save figure as both 300 DPI PNG and PDF."""
    output_base.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_base.with_suffix(".png")
    pdf_path = output_base.with_suffix(".pdf")
    try:
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        logger.info(f"Saved figure: {png_path} and {pdf_path}")
    except PermissionError as e:
        logger.error(f"Permission denied saving {output_base}. If the file is open in an image/PDF viewer, please close it. Error: {e}")
        raise
    finally:
        plt.close(fig)


def plot_fig1_rmse(metrics_df: pd.DataFrame, output_dir: Path):
    """Fig 1: RMSE vs lead time (6-120h) with 95% CIs and comparison baselines."""
    eval_vars = ["Z500", "T850", "Q700"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True)

    for idx, var in enumerate(eval_vars):
        ax = axes[idx]
        df_var = metrics_df[metrics_df["var"] == var]

        # 1. Models C0, C1, C2 under P0
        for cond in ["C0", "C1", "C2"]:
            combo = f"{cond}_P0"
            sub = df_var[df_var["combo"] == combo].sort_values("lead_hours")
            if len(sub) > 0:
                leads = sub["lead_hours"].values
                rmse = sub["rmse"].values
                ci_low = sub["rmse_ci_low"].values
                ci_high = sub["rmse_ci_high"].values

                ax.plot(
                    leads,
                    rmse,
                    label=cond,
                    color=COLOR_MAP[cond],
                    linestyle=STYLE_MAP["P0"],
                    linewidth=2.2,
                )
                ax.fill_between(
                    leads,
                    ci_low,
                    ci_high,
                    color=COLOR_MAP[cond],
                    alpha=0.18,
                )

        # 2. Baselines: Persistence, Climatology, IFS HRES
        for base in ["persistence", "climatology", "ifs"]:
            sub = df_var[df_var["combo"] == base].sort_values("lead_hours")
            if len(sub) > 0:
                ls = "--" if base == "persistence" else (":" if base == "climatology" else "-.")
                lbl = "IFS HRES" if base == "ifs" else base.capitalize()
                ax.plot(
                    sub["lead_hours"].values,
                    sub["rmse"].values,
                    label=lbl,
                    color=COLOR_MAP.get(base, "#333333"),
                    linestyle=ls,
                    linewidth=1.8,
                    alpha=0.85,
                )

        ax.set_title(f"{VAR_LABELS[var]} RMSE", fontsize=13, fontweight="bold")
        ax.set_xlabel("Lead Time [hours]", fontsize=11)
        ax.set_ylabel("Area-Weighted RMSE", fontsize=11)
        ax.set_xticks([24, 48, 72, 96, 120])
        ax.grid(True, linestyle="--", alpha=0.5)
        if idx == 0:
            ax.legend(loc="upper left", frameon=True, fontsize=10)

    fig.suptitle("Figure 1: Forecast Error Growth (RMSE) vs Lead Time (Test Year 2020)", fontsize=15, fontweight="bold", y=1.03)
    save_figure(fig, output_dir / "fig1_rmse_vs_lead")


def plot_fig2_acc(metrics_df: pd.DataFrame, output_dir: Path):
    """Fig 2: ACC vs lead time with 0.6 useful skill threshold."""
    eval_vars = ["Z500", "T850", "Q700"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True)

    for idx, var in enumerate(eval_vars):
        ax = axes[idx]
        df_var = metrics_df[metrics_df["var"] == var]

        # Models C0, C1, C2 under P0
        for cond in ["C0", "C1", "C2"]:
            combo = f"{cond}_P0"
            sub = df_var[df_var["combo"] == combo].sort_values("lead_hours")
            if len(sub) > 0:
                leads = sub["lead_hours"].values
                acc = sub["acc"].values
                ci_low = sub["acc_ci_low"].values
                ci_high = sub["acc_ci_high"].values

                ax.plot(
                    leads,
                    acc,
                    label=cond,
                    color=COLOR_MAP[cond],
                    linestyle=STYLE_MAP["P0"],
                    linewidth=2.2,
                )
                ax.fill_between(leads, ci_low, ci_high, color=COLOR_MAP[cond], alpha=0.18)

        # Baselines
        for base in ["persistence", "climatology", "ifs"]:
            sub = df_var[df_var["combo"] == base].sort_values("lead_hours")
            if len(sub) > 0:
                ls = "--" if base == "persistence" else (":" if base == "climatology" else "-.")
                lbl = "IFS HRES" if base == "ifs" else base.capitalize()
                ax.plot(
                    sub["lead_hours"].values,
                    sub["acc"].values,
                    label=lbl,
                    color=COLOR_MAP.get(base, "#333333"),
                    linestyle=ls,
                    linewidth=1.8,
                    alpha=0.85,
                )

        # Meteorological skill limit: ACC = 0.6
        ax.axhline(0.6, color="crimson", linestyle=":", linewidth=1.5, label="Skill Limit (0.6)")

        ax.set_title(f"{VAR_LABELS[var]} ACC", fontsize=13, fontweight="bold")
        ax.set_xlabel("Lead Time [hours]", fontsize=11)
        ax.set_ylabel("Anomaly Correlation Coefficient", fontsize=11)
        ax.set_xticks([24, 48, 72, 96, 120])
        ax.set_ylim(-0.05, 1.02)
        ax.grid(True, linestyle="--", alpha=0.5)
        if idx == 0:
            ax.legend(loc="lower left", frameon=True, fontsize=9.5)

    fig.suptitle("Figure 2: Forecast Anomaly Correlation Coefficient (ACC) vs Lead Time", fontsize=15, fontweight="bold", y=1.03)
    save_figure(fig, output_dir / "fig2_acc_vs_lead")


def plot_fig3_spectra(forecast_dir: Path, output_dir: Path, seed: int = 0, split: str = "test"):
    """Fig 3: Zonal spectral ratio curves S_f(k) / S_t(k) at 24h, 72h, 120h for all 9 combos."""
    tr_path = forecast_dir / f"truth_{split}.zarr"
    if not tr_path.exists():
        logger.warning(f"Truth store {tr_path} missing. Skipping Fig 3.")
        return

    ds_tr = xr.open_zarr(tr_path)
    lats = ds_tr.latitude.values
    leads = [24, 72, 120]
    lead_titles = ["Day 1 (+24h)", "Day 3 (+72h)", "Day 5 (+120h)"]
    eval_vars = ["Z500", "T850", "Q700"]

    # Pre-load all 9 model stores
    combos = {}
    for cond in ["C0", "C1", "C2"]:
        for post in ["P0", "P1", "P2"]:
            combo_name = f"{cond}_{post}"
            p_suffix = "" if post == "P0" else f"_{post}"
            p_path = forecast_dir / f"{cond}_seed{seed}_{split}{p_suffix}.zarr"
            if p_path.exists():
                combos[combo_name] = xr.open_zarr(p_path)

    fig, axes = plt.subplots(3, 3, figsize=(18, 14), sharex=True, sharey=True)

    for row_idx, lead in enumerate(leads):
        for col_idx, var in enumerate(eval_vars):
            ax = axes[row_idx, col_idx]

            # Truth power spectrum averaged over initializations
            tr_field = ds_tr["forecast"].sel(var=var, lead_hours=lead).values
            k_w, tr_spec = compute_zonal_power_spectrum(tr_field, latitudes=lats)

            ax.axhline(1.0, color="black", linestyle="-", linewidth=1.5, alpha=0.8, label="Truth (1.0)")
            ax.axvline(24, color="grey", linestyle=":", linewidth=1.2, label="k_c = 24")

            for combo_name, ds_fc in combos.items():
                cond, post = combo_name.split("_")
                fc_field = ds_fc["forecast"].sel(var=var, lead_hours=lead).values
                _, fc_spec = compute_zonal_power_spectrum(fc_field, latitudes=lats)
                ratio = compute_spectral_ratio(fc_spec, tr_spec)

                ax.plot(
                    k_w,
                    ratio,
                    label=combo_name if (row_idx == 0 and col_idx == 0) else None,
                    color=COLOR_MAP[cond],
                    linestyle=STYLE_MAP[post],
                    linewidth=1.8,
                )

            ax.set_title(f"{lead_titles[row_idx]} - {VAR_LABELS[var]}", fontsize=12, fontweight="bold")
            ax.set_ylim(0.0, 1.8)
            ax.grid(True, linestyle="--", alpha=0.5)

            if row_idx == 2:
                ax.set_xlabel("Zonal Wavenumber k", fontsize=11)
            if col_idx == 0:
                ax.set_ylabel("Spectral Ratio S_f(k) / S_t(k)", fontsize=11)

    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=5, fontsize=11, frameon=True)
    fig.suptitle("Figure 3: Mid-Latitude Zonal Power Spectral Ratios across Lead Times", fontsize=16, fontweight="bold", y=1.02)
    save_figure(fig, output_dir / "fig3_spectra_ratios")


def plot_fig4_heatmaps(metrics_df: pd.DataFrame, output_dir: Path):
    """Fig 4: 3x3 Heatmaps (C x P) for % RMSE change and High-k retention relative to C0_P0."""
    conditions = ["C0", "C1", "C2"]
    posts = ["P0", "P1", "P2"]
    lead = 72  # Day 3 headline lead
    var = "Z500"

    sub = metrics_df[(metrics_df["lead_hours"] == lead) & (metrics_df["var"] == var)]
    c0_p0_row = sub[sub["combo"] == "C0_P0"]
    if len(c0_p0_row) == 0:
        logger.warning("C0_P0 not found for heatmap. Skipping Fig 4.")
        return

    base_rmse = c0_p0_row.iloc[0]["rmse"]
    base_ret = c0_p0_row.iloc[0]["retention"]

    rmse_change_matrix = np.zeros((3, 3))
    retention_matrix = np.zeros((3, 3))

    for r, cond in enumerate(conditions):
        for c, post in enumerate(posts):
            combo = f"{cond}_{post}"
            c_row = sub[sub["combo"] == combo]
            if len(c_row) > 0:
                m_rmse = c_row.iloc[0]["rmse"]
                m_ret = c_row.iloc[0]["retention"]
                rmse_change_matrix[r, c] = ((m_rmse - base_rmse) / base_rmse) * 100.0
                retention_matrix[r, c] = m_ret
            else:
                rmse_change_matrix[r, c] = np.nan
                retention_matrix[r, c] = np.nan

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Panel A: % RMSE Change
    im1 = axes[0].imshow(rmse_change_matrix, cmap="RdYlBu_r", vmin=-5, vmax=5)
    axes[0].set_title("Z500 RMSE Change vs C0_P0 [%] (Lead 72h)", fontsize=13, fontweight="bold")
    axes[0].set_xticks(range(3), posts, fontsize=11)
    axes[0].set_yticks(range(3), conditions, fontsize=11)
    for r in range(3):
        for c in range(3):
            val = rmse_change_matrix[r, c]
            txt = f"{val:+.2f}%" if not np.isnan(val) else "N/A"
            axes[0].text(c, r, txt, ha="center", va="center", color="black", fontsize=11, fontweight="bold")
    fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

    # Panel B: High-k Retention
    im2 = axes[1].imshow(retention_matrix, cmap="viridis", vmin=0.3, vmax=1.2)
    axes[1].set_title("High-k Retention Factor (k > 8) (Lead 72h)", fontsize=13, fontweight="bold")
    axes[1].set_xticks(range(3), posts, fontsize=11)
    axes[1].set_yticks(range(3), conditions, fontsize=11)
    for r in range(3):
        for c in range(3):
            val = retention_matrix[r, c]
            txt = f"{val:.3f}" if not np.isnan(val) else "N/A"
            axes[1].text(c, r, txt, ha="center", va="center", color="white", fontsize=11, fontweight="bold")
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

    fig.suptitle("Figure 4: Model Condition (C) vs Post-Processing (P) 3x3 Heatmaps", fontsize=15, fontweight="bold", y=1.02)
    save_figure(fig, output_dir / "fig4_heatmaps_3x3")


def plot_fig5_case_study(forecast_dir: Path, output_dir: Path, seed: int = 0, split: str = "test"):
    """Fig 5: Synoptic storm case study map: Truth, C0_P0, C1_P0, C1_P2 and difference fields."""
    tr_path = forecast_dir / f"truth_{split}.zarr"
    c0_path = forecast_dir / f"C0_seed{seed}_{split}.zarr"
    c1_path = forecast_dir / f"C1_seed{seed}_{split}.zarr"
    c1_p2_path = forecast_dir / f"C1_seed{seed}_{split}_P2.zarr"

    if not all(p.exists() for p in [tr_path, c0_path, c1_path, c1_p2_path]):
        logger.warning("Required stores for case study missing. Skipping Fig 5.")
        return

    ds_tr = xr.open_zarr(tr_path)
    ds_c0 = xr.open_zarr(c0_path)
    ds_c1 = xr.open_zarr(c1_path)
    ds_c1_p2 = xr.open_zarr(c1_p2_path)

    lats = ds_tr.latitude.values
    lons = ds_tr.longitude.values
    lead_hours = 72

    # Identify init time with intense storm activity (maximum Z500 spatial gradient)
    z_all = ds_tr["forecast"].sel(var="Z500", lead_hours=lead_hours).values
    grad_norms = [np.mean(np.gradient(z_all[i])[0] ** 2) for i in range(len(z_all))]
    storm_idx = int(np.argmax(grad_norms))
    init_time_str = str(ds_tr.init_time.values[storm_idx])[:16]

    z_tr = ds_tr["forecast"].sel(var="Z500", lead_hours=lead_hours).isel(init_time=storm_idx).values
    z_c0 = ds_c0["forecast"].sel(var="Z500", lead_hours=lead_hours).isel(init_time=storm_idx).values
    z_c1 = ds_c1["forecast"].sel(var="Z500", lead_hours=lead_hours).isel(init_time=storm_idx).values
    z_p2 = ds_c1_p2["forecast"].sel(var="Z500", lead_hours=lead_hours).isel(init_time=storm_idx).values

    fig, axes = plt.subplots(2, 4, figsize=(22, 10))

    # Row 1: Absolute Z500 fields
    vm_min, vm_max = 5000, 5800
    levels = np.linspace(vm_min, vm_max, 25)

    im0 = axes[0, 0].contourf(lons, lats, z_tr, levels=levels, cmap="viridis")
    axes[0, 0].set_title(f"Truth (ERA5)\nInit: {init_time_str}", fontsize=12, fontweight="bold")

    axes[0, 1].contourf(lons, lats, z_c0, levels=levels, cmap="viridis")
    axes[0, 1].set_title("C0_P0 (Standard Raw)", fontsize=12, fontweight="bold")

    axes[0, 2].contourf(lons, lats, z_c1, levels=levels, cmap="viridis")
    axes[0, 2].set_title("C1_P0 (Band-Split Raw)", fontsize=12, fontweight="bold")

    axes[0, 3].contourf(lons, lats, z_p2, levels=levels, cmap="viridis")
    axes[0, 3].set_title("C1_P2 (Band-Split + Wiener)", fontsize=12, fontweight="bold")

    # Row 2: Error Fields (Forecast - Truth)
    diff_levels = np.linspace(-120, 120, 25)
    axes[1, 0].axis("off")  # Blank under truth

    im_c0_err = axes[1, 1].contourf(lons, lats, z_c0 - z_tr, levels=diff_levels, cmap="RdBu_r")
    axes[1, 1].set_title("C0_P0 Error (Forecast - Truth)", fontsize=12, fontweight="bold")

    axes[1, 2].contourf(lons, lats, z_c1 - z_tr, levels=diff_levels, cmap="RdBu_r")
    axes[1, 2].set_title("C1_P0 Error (Forecast - Truth)", fontsize=12, fontweight="bold")

    axes[1, 3].contourf(lons, lats, z_p2 - z_tr, levels=diff_levels, cmap="RdBu_r")
    axes[1, 3].set_title("C1_P2 Error (Forecast - Truth)", fontsize=12, fontweight="bold")

    for ax in axes.flat:
        if ax != axes[1, 0]:
            ax.set_xlabel("Longitude [deg]", fontsize=9)
            ax.set_ylabel("Latitude [deg]", fontsize=9)

    fig.colorbar(im0, ax=axes[0, :], fraction=0.015, pad=0.02, label="Z500 [gpm]")
    fig.colorbar(im_c0_err, ax=axes[1, 1:], fraction=0.015, pad=0.02, label="Error [gpm]")

    fig.suptitle(f"Figure 5: Synoptic Case Study (Lead +{lead_hours}h / Day 3)", fontsize=16, fontweight="bold", y=1.02)
    save_figure(fig, output_dir / "fig5_case_study_cyclone")


def plot_fig6_pareto(metrics_df: pd.DataFrame, output_dir: Path):
    """Fig 6: Pareto front (Z500 RMSE vs High-k Retention) at lead 72h."""
    sub = metrics_df[(metrics_df["lead_hours"] == 72) & (metrics_df["var"] == "Z500")]
    if len(sub) == 0:
        logger.warning("No data for Pareto plot. Skipping Fig 6.")
        return

    fig, ax = plt.subplots(figsize=(10, 7))

    for idx, row in sub.iterrows():
        combo = row["combo"]
        if combo in ["persistence", "climatology", "ifs"]:
            continue
        cond, post = combo.split("_")
        marker = "o" if post == "P0" else ("^" if post == "P1" else "s")
        ax.scatter(
            row["retention"],
            row["rmse"],
            color=COLOR_MAP[cond],
            marker=marker,
            s=130,
            label=combo,
            edgecolors="black",
            linewidth=1.2,
            zorder=4,
        )
        ax.annotate(
            combo,
            (row["retention"] + 0.01, row["rmse"] + 0.3),
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_title("Figure 6: Pareto Frontier: RMSE vs High-Frequency Retention (Z500, +72h)", fontsize=13, fontweight="bold")
    ax.set_xlabel("High-Frequency Retention Factor (k > 8) [Ideal = 1.0]", fontsize=11)
    ax.set_ylabel("Z500 RMSE [gpm] [Lower is Better]", fontsize=11)
    ax.axvline(1.0, color="grey", linestyle="--", alpha=0.7, label="Truth Target (1.0)")
    ax.grid(True, linestyle="--", alpha=0.5)

    save_figure(fig, output_dir / "fig6_pareto_front")


def plot_fig7_ringing(metrics_df: pd.DataFrame, output_dir: Path):
    """Fig 7: Ringing indicator artifact bar plots (P0 vs P1 vs P2) across models."""
    sub = metrics_df[(metrics_df["lead_hours"] == 72) & (metrics_df["var"] == "Z500")]
    if len(sub) == 0:
        logger.warning("No data for ringing plot. Skipping Fig 7.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    conditions = ["C0", "C1", "C2"]
    posts = ["P0", "P1", "P2"]
    x = np.arange(len(conditions))
    width = 0.25

    # Panel A: Ringing Fraction
    for p_idx, post in enumerate(posts):
        fracs = []
        for cond in conditions:
            row = sub[sub["combo"] == f"{cond}_{post}"]
            fracs.append(row.iloc[0]["ringing_frac"] * 100.0 if len(row) > 0 else 0.0)
        axes[0].bar(x + (p_idx - 1) * width, fracs, width, label=post, alpha=0.85)

    axes[0].set_title("Artifact Frequency: Ringing Fraction [%]", fontsize=12, fontweight="bold")
    axes[0].set_xticks(x, conditions)
    axes[0].set_ylabel("Grid Points Exceeding 0.5 sigma [%]", fontsize=10)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(title="Post-Processing")

    # Panel B: Overshoot Amplitude
    for p_idx, post in enumerate(posts):
        amps = []
        for cond in conditions:
            row = sub[sub["combo"] == f"{cond}_{post}"]
            amps.append(row.iloc[0]["ringing_amp"] if len(row) > 0 else 0.0)
        axes[1].bar(x + (p_idx - 1) * width, amps, width, label=post, alpha=0.85)

    axes[1].set_title("Artifact Severity: Mean Overshoot Amplitude [gpm]", fontsize=12, fontweight="bold")
    axes[1].set_xticks(x, conditions)
    axes[1].set_ylabel("Mean Margin Violation [gpm]", fontsize=10)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(title="Post-Processing")

    fig.suptitle("Figure 7: Gibbs Ringing & Artifact Detection (Lead 72h, Z500)", fontsize=15, fontweight="bold", y=1.02)
    save_figure(fig, output_dir / "fig7_ringing_bar_plot")


def main():
    parser = argparse.ArgumentParser(description="Phase 7 Figure Generation")
    parser.add_argument("--metrics_csv", type=str, default="results/metrics/metrics_long.csv")
    parser.add_argument("--forecast_dir", type=str, default="results/forecasts")
    parser.add_argument("--output_dir", type=str, default="results/figures")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", type=str, default="test")
    args = parser.parse_args()

    metrics_df = pd.read_csv(args.metrics_csv)
    output_dir = Path(args.output_dir)
    forecast_dir = Path(args.forecast_dir)

    logger.info("=== Generating All 7 Phase 7 Publication Figures ===")
    plot_fig1_rmse(metrics_df, output_dir)
    plot_fig2_acc(metrics_df, output_dir)
    plot_fig3_spectra(forecast_dir, output_dir, seed=args.seed, split=args.split)
    plot_fig4_heatmaps(metrics_df, output_dir)
    plot_fig5_case_study(forecast_dir, output_dir, seed=args.seed, split=args.split)
    plot_fig6_pareto(metrics_df, output_dir)
    plot_fig7_ringing(metrics_df, output_dir)
    logger.info("All figures generated successfully.")


if __name__ == "__main__":
    main()
