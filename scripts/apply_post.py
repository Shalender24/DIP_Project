"""Phase 6 Post-Processing Application Script.

Applies frozen P1 (Unsharp Masking) and P2 (Wiener Restoration) filters
to test (or validation) forecast Zarr stores to produce standardized:
    - {cond}_seed{s}_{split}_P1.zarr
    - {cond}_seed{s}_{split}_P2.zarr

Physical constraints:
    - Non-negativity on Q (specific humidity >= 0).
    - Detailed clipping logs and bounds checks recorded.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import xarray as xr

from src.common.logging import setup_logger
from src.baselines import save_eval_dataset
from src.dsp.unsharp import unsharp_mask
from src.dsp.wiener import (
    apply_wiener_filter,
    get_latitude_band_indices,
    DEFAULT_LAT_EDGES,
)

logger = setup_logger("apply_post")
EVAL_VARS = ["Z500", "T850", "Q700"]


def apply_p1_to_dataset(
    fc_arr: np.ndarray,
    clim_arr: np.ndarray,
    p1_params: Dict[str, Any],
    lead_hours: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply lead- and variable-specific P1 unsharp masking to full forecast tensor."""
    logger.info("Applying P1 (Unsharp Masking)...")
    out = np.zeros_like(fc_arr)
    num_leads = len(lead_hours)
    num_vars = len(EVAL_VARS)

    clipping_stats = []

    for l_idx, lead_h in enumerate(lead_hours):
        for v_idx, var_name in enumerate(EVAL_VARS):
            var_params = p1_params["best_per_var_lead"][var_name][l_idx]
            sigma = var_params["sigma"]
            lam = var_params["lambda"]

            fc_slice = fc_arr[:, l_idx, v_idx, :, :]
            cl_slice = clim_arr[:, l_idx, v_idx, :, :]

            sharpened, stats = unsharp_mask(
                fc_slice,
                sigma=sigma,
                amount=lam,
                climatology=cl_slice,
                clip_q=(var_name == "Q700"),
                q_var_idx=None,
            )
            out[:, l_idx, v_idx, :, :] = sharpened

            if var_name == "Q700":
                clipping_stats.append({
                    "lead_hour": int(lead_h),
                    "clipped_count": stats["clipped_q_count"],
                    "total_count": stats["total_q_count"],
                    "clipped_fraction": stats["clipped_q_fraction"],
                })

    return out, {"p1_clipping_stats": clipping_stats}


def apply_p2_to_dataset(
    fc_arr: np.ndarray,
    clim_arr: np.ndarray,
    p2_gains: np.ndarray,
    latitudes: np.ndarray,
    lead_hours: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply lead-, variable-, and band-specific P2 Wiener restoration to full forecast tensor."""
    logger.info("Applying P2 (Wiener Restoration)...")
    out = np.zeros_like(fc_arr)
    band_indices = get_latitude_band_indices(latitudes, DEFAULT_LAT_EDGES)
    num_leads = len(lead_hours)
    num_vars = len(EVAL_VARS)

    clipping_stats = []

    for l_idx, lead_h in enumerate(lead_hours):
        for v_idx, var_name in enumerate(EVAL_VARS):
            fc_slice = fc_arr[:, l_idx, v_idx, :, :]
            cl_slice = clim_arr[:, l_idx, v_idx, :, :]
            # Gains shape: (num_bands, n_k)
            gains_slice = p2_gains[l_idx, v_idx, :, :]

            restored, stats = apply_wiener_filter(
                fc_slice,
                gains=gains_slice,
                band_indices=band_indices,
                climatology=cl_slice,
                clip_q=(var_name == "Q700"),
                q_var_idx=None,
            )
            out[:, l_idx, v_idx, :, :] = restored

            if var_name == "Q700":
                clipping_stats.append({
                    "lead_hour": int(lead_h),
                    "clipped_count": stats["clipped_q_count"],
                    "total_count": stats["total_q_count"],
                    "clipped_fraction": stats["clipped_q_fraction"],
                })

    return out, {"p2_clipping_stats": clipping_stats}


def main():
    parser = argparse.ArgumentParser(description="Apply frozen post-processing filters to forecast stores.")
    parser.add_argument("--cond", type=str, default="C0", choices=["C0", "C1", "C2"], help="Model condition.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="Dataset split.")
    parser.add_argument("--forecast-store", type=str, default=None, help="Input raw forecast Zarr store.")
    parser.add_argument("--p1-params", type=str, default=None, help="Path to frozen P1 JSON parameter file.")
    parser.add_argument("--p2-params", type=str, default=None, help="Path to frozen P2 NPZ parameter file.")
    parser.add_argument("--p2-variant", type=str, default="spec", choices=["spec", "mse"], help="Wiener gain variant.")
    parser.add_argument("--climatology", type=str, default=None, help="Path to climatology Zarr store.")
    parser.add_argument("--output-dir", type=str, default="results/forecasts", help="Output directory.")
    args = parser.parse_args()

    cond = args.cond.upper()
    split = args.split.lower()

    if split == "test" and os.environ.get("ALLOW_TEST") != "1":
        raise PermissionError("Access to test split requires environment variable ALLOW_TEST=1.")

    raw_store = args.forecast_store or f"results/forecasts/{cond}_seed{args.seed}_{split}.zarr"
    raw_store = Path(raw_store)
    if not raw_store.exists():
        raise FileNotFoundError(f"Input forecast store not found: {raw_store}")

    p1_file = Path(args.p1_params or f"results/post_params/p1_{cond.lower()}_seed{args.seed}.json")
    p2_file = Path(args.p2_params or f"results/post_params/p2_{cond.lower()}_seed{args.seed}.npz")

    if not p1_file.exists():
        raise FileNotFoundError(f"P1 parameter file not found: {p1_file}. Run scripts/fit_post.py first.")
    if not p2_file.exists():
        raise FileNotFoundError(f"P2 parameter file not found: {p2_file}. Run scripts/fit_post.py first.")

    logger.info(f"Loading input forecast store: {raw_store}")
    ds_raw = xr.open_zarr(raw_store)
    fc_arr = ds_raw["forecast"].values
    init_times = ds_raw["init_time"].values
    lead_hours = ds_raw["lead_hours"].values
    latitudes = ds_raw["latitude"].values
    longitudes = ds_raw["longitude"].values

    clim_path = args.climatology or f"results/forecasts/climatology_{split}.zarr"
    clim_path = Path(clim_path)
    if clim_path.exists():
        logger.info(f"Loading climatology store: {clim_path}")
        ds_clim = xr.open_zarr(clim_path)
        clim_arr = ds_clim["forecast"].values
    else:
        logger.warning(f"Climatology store not found at {clim_path}. Processing without anomaly subtraction.")
        clim_arr = np.zeros_like(fc_arr)

    # 1. Apply P1 (Unsharp)
    with open(p1_file, "r", encoding="utf-8") as f:
        p1_params = json.load(f)

    p1_arr, p1_meta = apply_p1_to_dataset(fc_arr, clim_arr, p1_params, lead_hours)
    p1_output_path = Path(args.output_dir) / f"{cond}_seed{args.seed}_{split}_P1.zarr"
    save_eval_dataset(
        data=p1_arr,
        init_times=init_times,
        lead_hours=lead_hours,
        latitudes=latitudes,
        longitudes=longitudes,
        output_path=p1_output_path,
        baseline_name=f"{cond}_P1",
        split=split,
        attrs={
            "postprocessing": "P1",
            "method": "Unsharp Masking",
            "condition": cond,
            "seed": args.seed,
        },
    )

    # 2. Apply P2 (Wiener)
    p2_data = np.load(p2_file)
    gain_key = "gains_spec" if args.p2_variant == "spec" else "gains_mse"
    p2_gains = p2_data[gain_key]

    p2_arr, p2_meta = apply_p2_to_dataset(fc_arr, clim_arr, p2_gains, latitudes, lead_hours)
    p2_output_path = Path(args.output_dir) / f"{cond}_seed{args.seed}_{split}_P2.zarr"
    save_eval_dataset(
        data=p2_arr,
        init_times=init_times,
        lead_hours=lead_hours,
        latitudes=latitudes,
        longitudes=longitudes,
        output_path=p2_output_path,
        baseline_name=f"{cond}_P2",
        split=split,
        attrs={
            "postprocessing": "P2",
            "method": f"Wiener Restoration ({args.p2_variant})",
            "condition": cond,
            "seed": args.seed,
        },
    )

    print("\n" + "=" * 60)
    print("PHASE 6 POST-PROCESSING APPLICATION COMPLETE")
    print("=" * 60)
    print(f"Condition: {cond} | Seed: {args.seed} | Split: {split}")
    print(f"P1 Output: {p1_output_path}")
    print(f"P2 Output: {p2_output_path}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
