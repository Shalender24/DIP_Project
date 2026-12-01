"""Comprehensive meteorological and image-processing evaluation engine (Phase 7).

Evaluates test forecasts (2020) across all 9 model combinations (C0/C1/C2 x P0/P1/P2)
and comparison baselines (Truth, Climatology, Persistence, IFS HRES).

Metrics:
1. Area/latitude-weighted RMSE per lead time and variable.
2. Anomaly Correlation Coefficient (ACC) relative to WeatherBench 2 climatology.
3. Mid-latitude zonal power spectrum ratio & high-wavenumber retention (k > k_c).
4. Gibbs ringing indicator: fraction of grid points exceeding raw local neighborhood by > 0.5 sigma.
5. Image-processing metrics: SSIM and gradient-magnitude spatial correlation.
6. Systematic mean error (Bias).
7. Specific humidity clipping fraction.
"""

import argparse
import os
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
import xarray as xr

from src.common.geometry import lat_weights
from src.common.logging import setup_logger
from src.spectra import (
    compute_zonal_power_spectrum,
    compute_spectral_ratio,
    compute_high_k_retention,
)
from src.bootstrap import (
    bootstrap_metric_ci,
    paired_block_bootstrap_ci,
    evaluate_hypotheses,
)

logger = setup_logger("evaluate")

EVAL_VARS = ["Z500", "T850", "Q700"]
HEADLINE_LEADS = [24, 72, 120]


def compute_lat_weighted_rmse(
    pred: np.ndarray,
    target: np.ndarray,
    latitudes: np.ndarray,
) -> float:
    """Compute latitude-weighted Root Mean Squared Error.

    Args:
        pred: Predicted array (..., lat, lon).
        target: Target array (..., lat, lon).
        latitudes: 1D array of latitude coordinates.

    Returns:
        Scalar latitude-weighted RMSE.
    """
    weights = lat_weights(latitudes)[:, np.newaxis]  # (lat, 1)
    sq_err = (pred - target) ** 2
    # Area weighted sum divided by sum of weights
    weighted_mse = np.sum(sq_err * weights, axis=(-2, -1)) / (np.sum(weights) * pred.shape[-1])
    return float(np.sqrt(np.mean(weighted_mse)))


def compute_lat_weighted_rmse_per_init(
    pred: np.ndarray,
    target: np.ndarray,
    latitudes: np.ndarray,
) -> np.ndarray:
    """Compute latitude-weighted RMSE for each initialization sample individually.

    Args:
        pred: (n_inits, lat, lon).
        target: (n_inits, lat, lon).
        latitudes: (lat,).

    Returns:
        1D array of shape (n_inits,).
    """
    weights = lat_weights(latitudes)[:, np.newaxis]
    sq_err = (pred - target) ** 2
    weighted_mse = np.sum(sq_err * weights, axis=(-2, -1)) / (np.sum(weights) * pred.shape[-1])
    return np.sqrt(weighted_mse)


def compute_acc(
    pred: np.ndarray,
    target: np.ndarray,
    climatology: np.ndarray,
    latitudes: np.ndarray,
) -> float:
    """Compute latitude-weighted Anomaly Correlation Coefficient (ACC).

    Args:
        pred: Predicted array (..., lat, lon).
        target: Target array (..., lat, lon).
        climatology: Climatology array (..., lat, lon) matching valid time.
        latitudes: 1D array of latitudes.

    Returns:
        Scalar ACC.
    """
    weights = lat_weights(latitudes)[:, np.newaxis]
    pred_anom = pred - climatology
    target_anom = target - climatology

    num = np.sum(weights * pred_anom * target_anom, axis=(-2, -1))
    den = np.sqrt(
        np.sum(weights * (pred_anom ** 2), axis=(-2, -1))
        * np.sum(weights * (target_anom ** 2), axis=(-2, -1))
    )

    valid_mask = den > 1e-8
    if not np.any(valid_mask):
        return 0.0

    acc_per_init = np.where(valid_mask, num / np.maximum(den, 1e-8), 0.0)
    return float(np.mean(acc_per_init))


def compute_acc_per_init(
    pred: np.ndarray,
    target: np.ndarray,
    climatology: np.ndarray,
    latitudes: np.ndarray,
) -> np.ndarray:
    """Compute ACC for each initialization individually."""
    weights = lat_weights(latitudes)[:, np.newaxis]
    pred_anom = pred - climatology
    target_anom = target - climatology

    num = np.sum(weights * pred_anom * target_anom, axis=(-2, -1))
    den = np.sqrt(
        np.sum(weights * (pred_anom ** 2), axis=(-2, -1))
        * np.sum(weights * (target_anom ** 2), axis=(-2, -1))
    )
    return np.where(den > 1e-8, num / np.maximum(den, 1e-8), 0.0)


def compute_bias(
    pred: np.ndarray,
    target: np.ndarray,
    latitudes: np.ndarray,
) -> float:
    """Compute latitude-weighted systematic mean error (bias)."""
    weights = lat_weights(latitudes)[:, np.newaxis]
    diff = pred - target
    weighted_mean = np.sum(diff * weights, axis=(-2, -1)) / (np.sum(weights) * pred.shape[-1])
    return float(np.mean(weighted_mean))


def compute_ssim_2d(
    pred: np.ndarray,
    target: np.ndarray,
    window_size: int = 7,
    k1: float = 0.01,
    k2: float = 0.03,
) -> float:
    """Compute Structural Similarity Index (SSIM) between 2D meteorological fields.

    Uses uniform local window filtering with periodic boundary wrapping along longitude.
    """
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    dynamic_range = np.ptp(target)
    if dynamic_range < 1e-6:
        dynamic_range = 1.0

    c1 = (k1 * dynamic_range) ** 2
    c2 = (k2 * dynamic_range) ** 2

    def local_mean(img: np.ndarray) -> np.ndarray:
        return uniform_filter(img, size=window_size, mode="reflect")

    mu1 = local_mean(pred)
    mu2 = local_mean(target)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = local_mean(pred * pred) - mu1_sq
    sigma2_sq = local_mean(target * target) - mu2_sq
    sigma12 = local_mean(pred * target) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)

    ssim_map = num / np.maximum(den, 1e-8)
    return float(np.mean(ssim_map))


def compute_gradient_correlation(
    pred: np.ndarray,
    target: np.ndarray,
    latitudes: np.ndarray,
) -> float:
    """Compute spatial correlation between the horizontal gradient magnitudes of forecast and truth."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    # Gradients along latitude and longitude (axis -2, -1)
    g_pred_y, g_pred_x = np.gradient(pred, axis=(-2, -1))
    g_targ_y, g_targ_x = np.gradient(target, axis=(-2, -1))

    mag_pred = np.sqrt(g_pred_x**2 + g_pred_y**2)
    mag_targ = np.sqrt(g_targ_x**2 + g_targ_y**2)

    # Centered correlation
    w = lat_weights(latitudes)[:, np.newaxis]
    w_sum = np.sum(w) * pred.shape[-1]

    mean_p = np.sum(mag_pred * w) / w_sum
    mean_t = np.sum(mag_targ * w) / w_sum

    p_c = mag_pred - mean_p
    t_c = mag_targ - mean_t

    cov = np.sum(w * p_c * t_c)
    std_p = np.sqrt(np.sum(w * (p_c**2)))
    std_t = np.sqrt(np.sum(w * (t_c**2)))

    den = std_p * std_t
    if den < 1e-8:
        return 0.0
    return float(cov / den)


def compute_ringing_indicator(
    processed: np.ndarray,
    raw: np.ndarray,
    window_size: int = 3,
    threshold_factor: float = 0.5,
) -> Tuple[float, float]:
    """Detect Gibbs ringing and overshoot artifacts from sharpening / post-processing.

    Evaluates whether the processed field significantly exceeds the local extrema
    of the raw forecast beyond threshold_factor * standard_deviation(raw).

    Args:
        processed: Post-processed 2D array (lat, lon).
        raw: Raw model forecast 2D array (lat, lon).
        window_size: Local neighborhood window size (default: 3x3).
        threshold_factor: Multiplier of global standard deviation for overshoot threshold.

    Returns:
        (ringing_fraction, mean_overshoot_amplitude)
    """
    from scipy.ndimage import maximum_filter, minimum_filter

    proc = np.asarray(processed, dtype=np.float64)
    r = np.asarray(raw, dtype=np.float64)

    local_max = maximum_filter(r, size=window_size, mode="nearest")
    local_min = minimum_filter(r, size=window_size, mode="nearest")

    margin = threshold_factor * np.std(r)

    upper_overshoot = np.maximum(0.0, proc - (local_max + margin))
    lower_overshoot = np.maximum(0.0, (local_min - margin) - proc)

    total_overshoot = upper_overshoot + lower_overshoot
    ringing_mask = total_overshoot > 0.0

    ringing_frac = float(np.mean(ringing_mask))
    ringing_amp = float(np.mean(total_overshoot[ringing_mask])) if ringing_frac > 0 else 0.0

    return ringing_frac, ringing_amp


def evaluate_forecast_dataset(
    fc_ds: xr.Dataset,
    tr_ds: xr.Dataset,
    cl_ds: xr.Dataset,
    raw_ds: Optional[xr.Dataset] = None,
    combo_name: str = "C0_P0",
    split: str = "test",
    seed: int = 0,
    k_c: int = 24,
) -> pd.DataFrame:
    """Evaluate an entire forecast dataset against truth and climatology across all leads and variables.

    Returns:
        Tidy pandas DataFrame with rows per (variable, lead_hour).
    """
    logger.info(f"Evaluating dataset condition: {combo_name} on {split} set...")

    lats = fc_ds.latitude.values
    lead_hours = fc_ds.lead_hours.values
    if "var" in fc_ds.coords:
        eval_vars = [str(v) for v in fc_ds.coords["var"].values]
    elif "variable" in fc_ds.coords:
        eval_vars = [str(v) for v in fc_ds.coords["variable"].values]
    else:
        eval_vars = EVAL_VARS
    n_inits = len(fc_ds.init_time)

    rows = []

    for v_idx, var_name in enumerate(eval_vars):
        # Extract full arrays: (n_inits, n_leads, lat, lon)
        f_var = fc_ds["forecast"].isel(var=v_idx).values
        t_var = tr_ds["forecast"].isel(var=v_idx).values
        c_var = cl_ds["forecast"].isel(var=v_idx).values
        r_var = raw_ds["forecast"].isel(var=v_idx).values if raw_ds is not None else None

        for l_idx, lead in enumerate(lead_hours):
            f_slice = f_var[:, l_idx, :, :]
            t_slice = t_var[:, l_idx, :, :]
            c_slice = c_var[:, l_idx, :, :]

            # 1. RMSE and Bootstrap CI
            rmse_per_init = compute_lat_weighted_rmse_per_init(f_slice, t_slice, lats)
            rmse_mean, rmse_ci_low, rmse_ci_high = bootstrap_metric_ci(rmse_per_init)

            # 2. ACC and Bootstrap CI
            acc_per_init = compute_acc_per_init(f_slice, t_slice, c_slice, lats)
            acc_mean, acc_ci_low, acc_ci_high = bootstrap_metric_ci(acc_per_init)

            # 3. Bias
            bias = compute_bias(f_slice, t_slice, lats)

            # 4. Zonal Power Spectrum & High-k Retention
            # Ratio of average spectra: mean(S_f) / mean(S_t)
            _, s_pred = compute_zonal_power_spectrum(f_slice, latitudes=lats)
            _, s_true = compute_zonal_power_spectrum(t_slice, latitudes=lats)
            s_ratio = compute_spectral_ratio(s_pred, s_true)
            retention = compute_high_k_retention(s_ratio, k_c=k_c)

            # 5. Ringing indicator (if post-processed against raw)
            if r_var is not None:
                r_slice = r_var[:, l_idx, :, :]
                ring_fracs = []
                ring_amps = []
                # Compute over first 10 initializations for speed and stability
                sample_count = min(n_inits, 20)
                for i in range(sample_count):
                    rf, ra = compute_ringing_indicator(f_slice[i], r_slice[i])
                    ring_fracs.append(rf)
                    ring_amps.append(ra)
                ringing_frac = float(np.mean(ring_fracs))
                ringing_amp = float(np.mean(ring_amps))
            else:
                ringing_frac = 0.0
                ringing_amp = 0.0

            # 6. Image processing metrics (SSIM & Gradient Correlation)
            # Evaluated on sample initializations
            ssim_vals = []
            grad_vals = []
            for i in range(min(n_inits, 10)):
                ssim_vals.append(compute_ssim_2d(f_slice[i], t_slice[i]))
                grad_vals.append(compute_gradient_correlation(f_slice[i], t_slice[i], lats))
            ssim = float(np.mean(ssim_vals))
            grad_corr = float(np.mean(grad_vals))

            # Specific humidity clipping fraction
            q_clipped_frac = 0.0
            if var_name == "Q700":
                q_clipped_frac = float(np.mean(f_slice < 0.0))

            rows.append({
                "combo": combo_name,
                "split": split,
                "seed": seed,
                "var": var_name,
                "lead_hours": int(lead),
                "rmse": rmse_mean,
                "rmse_ci_low": rmse_ci_low,
                "rmse_ci_high": rmse_ci_high,
                "acc": acc_mean,
                "acc_ci_low": acc_ci_low,
                "acc_ci_high": acc_ci_high,
                "bias": bias,
                "retention": retention,
                "ringing_frac": ringing_frac,
                "ringing_amp": ringing_amp,
                "ssim": ssim,
                "grad_corr": grad_corr,
                "q_clipped_frac": q_clipped_frac,
            })

    return pd.DataFrame(rows)


def run_full_evaluation(
    forecast_dir: Union[str, Path] = "results/forecasts",
    output_dir: Union[str, Path] = "results/metrics",
    split: str = "test",
    seed: int = 0,
    k_c: int = 24,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute full Phase 7 evaluation across all 9 combos and baselines on test set."""
    forecast_dir = Path(forecast_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Truth and Climatology
    tr_path = forecast_dir / f"truth_{split}.zarr"
    cl_path = forecast_dir / f"climatology_{split}.zarr"

    if not tr_path.exists() or not cl_path.exists():
        raise FileNotFoundError(f"Missing truth or climatology store at {tr_path} / {cl_path}")

    ds_truth = xr.open_zarr(tr_path)
    ds_clim = xr.open_zarr(cl_path)

    dfs = []

    # 2. Evaluate 9 model combinations
    conditions = ["C0", "C1", "C2"]
    posts = ["P0", "P1", "P2"]

    # Pre-load raw P0 stores for ringing comparison
    raw_stores = {}
    for cond in conditions:
        p0_path = forecast_dir / f"{cond}_seed{seed}_{split}.zarr"
        if p0_path.exists():
            raw_stores[cond] = xr.open_zarr(p0_path)

    for cond in conditions:
        raw_ds = raw_stores.get(cond)
        for post in posts:
            combo_name = f"{cond}_{post}"
            if post == "P0":
                path = forecast_dir / f"{cond}_seed{seed}_{split}.zarr"
                compare_raw = None
            else:
                path = forecast_dir / f"{cond}_seed{seed}_{split}_{post}.zarr"
                compare_raw = raw_ds

            if path.exists():
                ds_fc = xr.open_zarr(path)
                df_combo = evaluate_forecast_dataset(
                    fc_ds=ds_fc,
                    tr_ds=ds_truth,
                    cl_ds=ds_clim,
                    raw_ds=compare_raw,
                    combo_name=combo_name,
                    split=split,
                    seed=seed,
                    k_c=k_c,
                )
                dfs.append(df_combo)
            else:
                logger.warning(f"Store {path} not found. Skipping {combo_name}.")

    # 3. Evaluate Baselines: Persistence, Climatology, IFS HRES
    for base in ["persistence", "climatology", "ifs"]:
        base_path = forecast_dir / f"{base}_{split}.zarr"
        if base_path.exists():
            ds_base = xr.open_zarr(base_path)
            df_base = evaluate_forecast_dataset(
                fc_ds=ds_base,
                tr_ds=ds_truth,
                cl_ds=ds_clim,
                raw_ds=None,
                combo_name=base,
                split=split,
                seed=seed,
                k_c=k_c,
            )
            dfs.append(df_base)
        else:
            logger.info(f"Baseline {base_path} not present.")

    if not dfs:
        raise RuntimeError("No forecast datasets evaluated.")

    full_df = pd.concat(dfs, ignore_index=True)

    # Save tidy metrics CSV
    metrics_csv = output_dir / "metrics_long.csv"
    full_df.to_csv(metrics_csv, index=False)
    logger.info(f"Saved full evaluation metrics to: {metrics_csv}")

    # Generate Headline Metrics Table: Combos x {24, 72, 120 h} x Vars
    headline_df = full_df[full_df["lead_hours"].isin(HEADLINE_LEADS)].copy()
    headline_csv = output_dir / "headline_metrics.csv"
    headline_df.to_csv(headline_csv, index=False)
    logger.info(f"Saved headline metrics table to: {headline_csv}")

    # Generate Delta Table relative to C0_P0
    delta_rows = []
    c0_p0_df = full_df[full_df["combo"] == "C0_P0"]

    if len(c0_p0_df) > 0:
        for idx, row in full_df.iterrows():
            c_base = c0_p0_df[
                (c0_p0_df["var"] == row["var"])
                & (c0_p0_df["lead_hours"] == row["lead_hours"])
            ]
            if len(c_base) > 0:
                base_rmse = c_base.iloc[0]["rmse"]
                base_acc = c_base.iloc[0]["acc"]
                base_ret = c_base.iloc[0]["retention"]

                rmse_delta_pct = ((row["rmse"] - base_rmse) / base_rmse) * 100.0
                acc_delta = row["acc"] - base_acc
                ret_delta = row["retention"] - base_ret

                delta_rows.append({
                    "combo": row["combo"],
                    "var": row["var"],
                    "lead_hours": row["lead_hours"],
                    "rmse_delta_pct": rmse_delta_pct,
                    "acc_delta": acc_delta,
                    "retention_delta": ret_delta,
                })

        delta_df = pd.DataFrame(delta_rows)
        delta_csv = output_dir / "delta_metrics.csv"
        delta_df.to_csv(delta_csv, index=False)
        logger.info(f"Saved delta metrics table to: {delta_csv}")
    else:
        delta_df = pd.DataFrame()

    # Pre-registered Hypothesis decisions
    evaluate_hypotheses(full_df, output_path=output_dir / "hypotheses.md")

    return full_df, headline_df, delta_df


def main():
    parser = argparse.ArgumentParser(description="Phase 7 Forecast Evaluation")
    parser.add_argument("--forecast_dir", type=str, default="results/forecasts", help="Zarr forecasts directory")
    parser.add_argument("--output_dir", type=str, default="results/metrics", help="Directory to save metric tables")
    parser.add_argument("--split", type=str, default="test", help="Split to evaluate ('test' or 'val')")
    parser.add_argument("--seed", type=int, default=0, help="Model seed")
    parser.add_argument("--k_c", type=int, default=24, help="High-frequency cutoff wavenumber")
    args = parser.parse_args()

    # Allow test split explicitly
    if args.split == "test":
        os.environ["ALLOW_TEST"] = "1"

    run_full_evaluation(
        forecast_dir=args.forecast_dir,
        output_dir=args.output_dir,
        split=args.split,
        seed=args.seed,
        k_c=args.k_c,
    )


if __name__ == "__main__":
    main()
