"""Phase 6 Parameter Fitting Script.

Fits P1 (Unsharp Masking) and P2 (Wiener Restoration) filters strictly on
VALIDATION data. Parameters are frozen, SHA-256 checksummed, and saved
under results/post_params/.

Pre-registered selection rule for P1:
    Among (sigma in {0.5, 1.0, 1.5, 2.0}, lambda in {0.0, 0.25, ..., 2.0}),
    choose (sigma, lambda) that minimizes:
        | mean_{k > kc} log(S_y(k) / S_truth(k)) |
    subject to:
        RMSE_candidate <= 1.02 * RMSE_raw
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, Any, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import xarray as xr

from src.common.logging import setup_logger
from src.dsp.unsharp import unsharp_mask
from src.dsp.wiener import (
    get_latitude_band_indices,
    estimate_cross_power_spectra,
    compute_wiener_gains,
    DEFAULT_LAT_EDGES,
)
from src.spectra import compute_zonal_power_spectrum

logger = setup_logger("fit_post")

EVAL_VARS = ["Z500", "T850", "Q700"]
SIGMA_GRID = [0.5, 1.0, 1.5, 2.0]
LAMBDA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


def sha256_checksum(filepath: Path) -> str:
    """Compute SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_field_rmse(pred: np.ndarray, truth: np.ndarray, lat_weights: np.ndarray) -> float:
    """Compute latitude-weighted root mean square error."""
    sq_err = (pred - truth) ** 2
    # Weighted mean along latitude (-2) and longitude (-1)
    # lat_weights shape: (H,)
    w_sq_err = np.tensordot(sq_err, lat_weights, axes=([-2], [0]))  # (..., W)
    mean_sq_err = np.mean(w_sq_err)
    return float(np.sqrt(mean_sq_err))


def fit_p1_unsharp(
    val_fc: np.ndarray,
    val_tr: np.ndarray,
    val_cl: np.ndarray,
    latitudes: np.ndarray,
    lead_hours: np.ndarray,
    k_cutoff: int = 10,
    max_rmse_inflation: float = 1.02,
) -> Dict[str, Any]:
    """Fit P1 unsharp parameters per variable and lead time on validation split."""
    logger.info("Fitting P1 (Unsharp Masking) grid search on validation data...")
    H, W = val_fc.shape[-2], val_fc.shape[-1]
    num_leads = len(lead_hours)
    num_vars = len(EVAL_VARS)

    # Latitude weights proportional to cos(lat)
    lat_rad = np.deg2rad(latitudes)
    lat_weights = np.cos(lat_rad)
    lat_weights = lat_weights / np.sum(lat_weights)

    fitted_params: Dict[str, Any] = {
        "k_cutoff": k_cutoff,
        "max_rmse_inflation": max_rmse_inflation,
        "lead_hours": lead_hours.tolist(),
        "variables": EVAL_VARS,
        "best_per_var_lead": {},
        "pareto_grid": {},
    }

    for v_idx, var_name in enumerate(EVAL_VARS):
        logger.info(f"P1 Grid search for variable: {var_name}")
        fitted_params["best_per_var_lead"][var_name] = []
        fitted_params["pareto_grid"][var_name] = []

        for l_idx, lead_h in enumerate(lead_hours):
            # Extract 2D fields across initializations: (N, H, W)
            fc_slice = val_fc[:, l_idx, v_idx, :, :]
            tr_slice = val_tr[:, l_idx, v_idx, :, :]
            cl_slice = val_cl[:, l_idx, v_idx, :, :]

            # Raw unpostprocessed baseline RMSE and high-k spectrum
            raw_rmse = compute_field_rmse(fc_slice, tr_slice, lat_weights)
            _, truth_power = compute_zonal_power_spectrum(tr_slice, latitudes=latitudes)

            best_score = float("inf")
            best_sigma = 1.0
            best_lambda = 0.0
            best_cand_rmse = raw_rmse

            lead_pareto = []

            for sigma in SIGMA_GRID:
                for lam in LAMBDA_GRID:
                    cand, _ = unsharp_mask(
                        fc_slice,
                        sigma=sigma,
                        amount=lam,
                        climatology=cl_slice,
                        clip_q=(var_name == "Q700"),
                        q_var_idx=None,  # input is already single variable (N, H, W)
                    )

                    cand_rmse = compute_field_rmse(cand, tr_slice, lat_weights)
                    _, cand_power = compute_zonal_power_spectrum(cand, latitudes=latitudes)

                    # High-k spectral log-ratio metric: | mean_{k > kc} log(S_cand / S_truth) |
                    ratio_k = (cand_power[k_cutoff:] + 1e-10) / (truth_power[k_cutoff:] + 1e-10)
                    log_ratio = np.abs(np.mean(np.log(ratio_k)))

                    rmse_ratio = cand_rmse / max(1e-8, raw_rmse)
                    is_feasible = rmse_ratio <= max_rmse_inflation

                    lead_pareto.append({
                        "sigma": float(sigma),
                        "lambda": float(lam),
                        "rmse": float(cand_rmse),
                        "rmse_ratio": float(rmse_ratio),
                        "spectral_deficit": float(log_ratio),
                        "feasible": bool(is_feasible),
                    })

                    # Selection rule: minimize spectral deficit subject to RMSE feasibility
                    if is_feasible and log_ratio < best_score:
                        best_score = log_ratio
                        best_sigma = float(sigma)
                        best_lambda = float(lam)
                        best_cand_rmse = float(cand_rmse)

            fitted_params["best_per_var_lead"][var_name].append({
                "lead_hour": int(lead_h),
                "sigma": best_sigma,
                "lambda": best_lambda,
                "raw_rmse": float(raw_rmse),
                "post_rmse": float(best_cand_rmse),
                "rmse_ratio": float(best_cand_rmse / max(1e-8, raw_rmse)),
                "spectral_deficit": float(best_score),
            })
            fitted_params["pareto_grid"][var_name].append({
                "lead_hour": int(lead_h),
                "candidates": lead_pareto,
            })

    return fitted_params


def fit_p2_wiener(
    val_fc: np.ndarray,
    val_tr: np.ndarray,
    val_cl: np.ndarray,
    latitudes: np.ndarray,
    lead_hours: np.ndarray,
) -> Dict[str, Any]:
    """Fit P2 regularized Wiener restoration gains per variable, lead, and latitude band."""
    logger.info("Fitting P2 (Wiener Restoration) transfer functions on validation data...")
    band_indices = get_latitude_band_indices(latitudes, DEFAULT_LAT_EDGES)
    num_leads = len(lead_hours)
    num_vars = len(EVAL_VARS)
    num_bands = len(band_indices)
    W = val_fc.shape[-1]
    n_k = W // 2 + 1

    gains_spec = np.zeros((num_leads, num_vars, num_bands, n_k), dtype=np.float32)
    gains_mse = np.zeros((num_leads, num_vars, num_bands, n_k), dtype=np.float32)

    for l_idx, lead_h in enumerate(lead_hours):
        for v_idx, var_name in enumerate(EVAL_VARS):
            fc_slice = val_fc[:, l_idx, v_idx, :, :]
            tr_slice = val_tr[:, l_idx, v_idx, :, :]
            cl_slice = val_cl[:, l_idx, v_idx, :, :]

            # Estimate cross-power spectra across band latitudes and inits
            S_ff, S_tt, S_ft = estimate_cross_power_spectra(
                forecast=fc_slice,
                truth=tr_slice,
                climatology=cl_slice,
                band_indices=band_indices,
            )

            # Compute regularized gains for both variants
            w_spec = compute_wiener_gains(S_ff, S_tt, S_ft, variant="spec")
            w_mse = compute_wiener_gains(S_ff, S_tt, S_ft, variant="mse")

            gains_spec[l_idx, v_idx, :, :] = w_spec
            gains_mse[l_idx, v_idx, :, :] = w_mse

    return {
        "gains_spec": gains_spec,
        "gains_mse": gains_mse,
        "lead_hours": lead_hours,
        "variables": EVAL_VARS,
        "lat_edges": np.array(DEFAULT_LAT_EDGES, dtype=np.float32),
    }


def main():
    parser = argparse.ArgumentParser(description="Fit P1 and P2 post-processing parameters on validation forecasts.")
    parser.add_argument("--cond", type=str, default="C0", choices=["C0", "C1", "C2"], help="Model condition.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--val-forecast", type=str, default=None, help="Path to validation forecast Zarr store.")
    parser.add_argument("--val-truth", type=str, default="results/forecasts/truth_val.zarr", help="Path to val truth.")
    parser.add_argument("--climatology", type=str, default="results/forecasts/climatology_val.zarr", help="Path to val climatology.")
    parser.add_argument("--output-dir", type=str, default="results/post_params", help="Output directory.")
    parser.add_argument("--k-cutoff", type=int, default=16, help="Cutoff wavenumber kc.")
    parser.add_argument("--max-rmse-inflation", type=float, default=1.02, help="Max allowed RMSE inflation factor (1.02 = +2%%).")
    args = parser.parse_args()

    cond = args.cond.upper()
    val_fc_path = args.val_forecast or f"results/forecasts/{cond}_seed{args.seed}_val.zarr"
    val_fc_path = Path(val_fc_path)
    val_tr_path = Path(args.val_truth)
    val_cl_path = Path(args.climatology)

    # STRICT STUDY GUARD: Forbid test split in fitting
    for p in [val_fc_path, val_tr_path, val_cl_path]:
        path_str = str(p).lower()
        if "test" in path_str or "2020" in path_str:
            raise PermissionError(f"Protocol violation: Test split detected in post-processing fitting: {p}")

    if not val_fc_path.exists():
        raise FileNotFoundError(f"Validation forecast store not found: {val_fc_path}")
    if not val_tr_path.exists():
        raise FileNotFoundError(f"Validation truth store not found: {val_tr_path}")

    logger.info(f"Loading validation forecast: {val_fc_path}")
    ds_fc = xr.open_zarr(val_fc_path)
    logger.info(f"Loading validation truth: {val_tr_path}")
    ds_tr = xr.open_zarr(val_tr_path)

    val_fc_arr = ds_fc["forecast"].values  # (N, L, V, H, W)
    val_tr_arr = ds_tr["forecast"].values
    latitudes = ds_fc["latitude"].values
    lead_hours = ds_fc["lead_hours"].values

    if val_cl_path.exists():
        logger.info(f"Loading validation climatology: {val_cl_path}")
        ds_cl = xr.open_zarr(val_cl_path)
        val_cl_arr = ds_cl["forecast"].values
    else:
        logger.warning(f"Climatology not found at {val_cl_path}; using mean across validation initializations.")
        val_cl_arr = np.mean(val_tr_arr, axis=0, keepdims=True)
        val_cl_arr = np.repeat(val_cl_arr, len(val_fc_arr), axis=0)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fit P1 (Unsharp)
    p1_params = fit_p1_unsharp(
        val_fc=val_fc_arr,
        val_tr=val_tr_arr,
        val_cl=val_cl_arr,
        latitudes=latitudes,
        lead_hours=lead_hours,
        k_cutoff=args.k_cutoff,
        max_rmse_inflation=args.max_rmse_inflation,
    )
    p1_file = out_dir / f"p1_{cond.lower()}_seed{args.seed}.json"
    with open(p1_file, "w", encoding="utf-8") as f:
        json.dump(p1_params, f, indent=2)
    p1_sha = sha256_checksum(p1_file)
    logger.info(f"Saved P1 parameters to: {p1_file} (SHA-256: {p1_sha})")

    # 2. Fit P2 (Wiener)
    p2_data = fit_p2_wiener(
        val_fc=val_fc_arr,
        val_tr=val_tr_arr,
        val_cl=val_cl_arr,
        latitudes=latitudes,
        lead_hours=lead_hours,
    )
    p2_file = out_dir / f"p2_{cond.lower()}_seed{args.seed}.npz"
    np.savez_compressed(
        p2_file,
        gains_spec=p2_data["gains_spec"],
        gains_mse=p2_data["gains_mse"],
        lead_hours=p2_data["lead_hours"],
        variables=p2_data["variables"],
        lat_edges=p2_data["lat_edges"],
    )
    p2_sha = sha256_checksum(p2_file)
    logger.info(f"Saved P2 parameters to: {p2_file} (SHA-256: {p2_sha})")

    print("\n" + "=" * 60)
    print("PHASE 6 POST-PROCESSING PARAMETERS FITTED & FROZEN")
    print("=" * 60)
    print(f"Condition: {cond} | Seed: {args.seed}")
    print(f"P1 JSON:   {p1_file}  [SHA-256: {p1_sha}]")
    print(f"P2 NPZ:    {p2_file}  [SHA-256: {p2_sha}]")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
