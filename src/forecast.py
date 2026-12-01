"""Autoregressive forecast generation engine (Phase 5).

Produces raw un-postprocessed (P0) multi-step forecasts from trained WeatherGNN
models and exports them to standardized Zarr stores.

Dimensions:
    (init_time, lead_hours, var, latitude, longitude)
Evaluation Variables:
    - Z500: Geopotential height at 500 hPa [gpm]
    - T850: Temperature at 850 hPa [K]
    - Q700: Specific humidity at 700 hPa [g/kg]
"""

import argparse
import os
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import torch
import xarray as xr

from src.common.logging import setup_logger
from src.data.stats import load_stats
from src.data.inputs import load_c2_matrix
from src.models.gnn import WeatherGNN
from src.rollout import autoregressive_rollout

logger = setup_logger("forecast")

# Constant evaluation variable definitions and scaling factors
EVAL_VARS = ["Z500", "T850", "Q700"]
Z500_IDX = 20  # geopotential_500
T850_IDX = 10  # temperature_850
Q700_IDX = 35  # specific_humidity_700
G_ACCEL = 9.80665  # m/s^2 for geopotential height (gpm)


def denormalize_to_eval_vars(
    state_zscore: Union[torch.Tensor, np.ndarray],
    mean: Union[torch.Tensor, np.ndarray],
    std: Union[torch.Tensor, np.ndarray],
) -> np.ndarray:
    """Extract and denormalize evaluation variables (Z500, T850, Q700) to physical units.

    Args:
        state_zscore: Normalized state array or tensor with shape (..., 78, 64, 128).
        mean: Channel means of shape (78,).
        std: Channel standard deviations of shape (78,).

    Returns:
        Array of shape (..., 3, 64, 128) in physical units:
            - channel 0: Z500 in gpm
            - channel 1: T850 in K
            - channel 2: Q700 in g/kg
    """
    if isinstance(state_zscore, torch.Tensor):
        state_np = state_zscore.detach().cpu().numpy()
    else:
        state_np = np.asarray(state_zscore)

    if isinstance(mean, torch.Tensor):
        mean_np = mean.detach().cpu().numpy()
    else:
        mean_np = np.asarray(mean)

    if isinstance(std, torch.Tensor):
        std_np = std.detach().cpu().numpy()
    else:
        std_np = np.asarray(std)

    # Physical un-normalization: x_phys = x_z * std + mean
    # 1. Z500 (index 20) in geopotential meters: Phi / 9.80665
    z500 = (state_np[..., Z500_IDX, :, :] * std_np[Z500_IDX] + mean_np[Z500_IDX]) / G_ACCEL

    # 2. T850 (index 10) in Kelvin
    t850 = state_np[..., T850_IDX, :, :] * std_np[T850_IDX] + mean_np[T850_IDX]

    # 3. Q700 (index 35) in g/kg: kg/kg * 1000.0
    q700 = (state_np[..., Q700_IDX, :, :] * std_np[Q700_IDX] + mean_np[Q700_IDX]) * 1000.0

    # Stack along variable dimension (dim - 3)
    eval_phys = np.stack([z500, t850, q700], axis=-3).astype(np.float32)
    return eval_phys


def load_model_from_checkpoint(
    checkpoint_path: Union[str, Path],
    device: torch.device,
) -> Tuple[WeatherGNN, Dict[str, Any]]:
    """Load trained WeatherGNN model and metadata from a checkpoint file."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    cfg = ckpt.get("config", {})
    cond = cfg.get("input_condition", "C0").upper()
    in_channels = cfg.get("model", {}).get("in_channels", 156 if cond == "C0" else 468)
    out_channels = cfg.get("model", {}).get("num_output_channels", 78)
    hidden_dim = cfg.get("model", {}).get("hidden_dim", 256)
    processor_layers = cfg.get("model", {}).get("processor_layers", 6)
    mesh_level = cfg.get("model", {}).get("mesh_level", 5)

    model = WeatherGNN(
        in_channels=in_channels,
        out_channels=out_channels,
        hidden_dim=hidden_dim,
        processor_layers=processor_layers,
        mesh_level=mesh_level,
        use_checkpointing=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    logger.info(
        f"WeatherGNN loaded for {cond} (epoch {ckpt.get('epoch')}, stage {ckpt.get('stage')}) on {device}"
    )
    return model, ckpt


def get_init_indices(
    times: np.ndarray,
    lead_steps: int = 20,
    interval_hours: int = 12,
    dry_run_count: Optional[int] = None,
) -> List[int]:
    """Calculate valid initialization indices given time interval and rollout length.

    Each initialization requires state at index i-1 (t-6h) and index i (t),
    and must have targets available through index i + lead_steps.
    For interval_hours=12, aligns with standard operational synoptic hours (00:00 and 12:00 UTC).
    For interval_hours=24, aligns with 00:00 UTC.
    """
    import pandas as pd

    pd_times = pd.to_datetime(times)
    total_steps = len(times)

    if interval_hours == 24:
        target_hours = {0}
    elif interval_hours == 12:
        target_hours = {0, 12}
    elif interval_hours == 6:
        target_hours = {0, 6, 12, 18}
    else:
        # Fallback to stride
        stride = max(1, interval_hours // 6)
        valid_indices = list(range(1, total_steps - lead_steps, stride))
        if dry_run_count is not None and dry_run_count > 0:
            valid_indices = valid_indices[:dry_run_count]
        return valid_indices

    valid_indices = [
        idx
        for idx in range(1, total_steps - lead_steps)
        if pd_times[idx].hour in target_hours
    ]

    if dry_run_count is not None and dry_run_count > 0:
        valid_indices = valid_indices[:dry_run_count]
        logger.info(f"Dry-run mode: limited to {len(valid_indices)} initialization steps.")

    return valid_indices


def generate_forecasts(
    checkpoint_path: Union[str, Path],
    split: str = "val",
    output_path: Optional[Union[str, Path]] = None,
    lead_steps: int = 20,
    init_interval_hours: int = 12,
    batch_size: int = 4,
    device_name: Optional[str] = None,
    dry_run_count: Optional[int] = None,
    processed_dir: Union[str, Path] = "data/processed",
    stats_path: Union[str, Path] = "data/stats/state_stats.npz",
    c2_path: Union[str, Path] = "data/stats/c2_mix.pt",
) -> Path:
    """Generate multi-step autoregressive forecasts and save to Zarr store."""
    split = split.lower()
    if split == "test" and os.environ.get("ALLOW_TEST") != "1":
        raise PermissionError(
            "Access to test split (2020) is protected. Set environment variable ALLOW_TEST=1."
        )

    processed_dir = Path(processed_dir)
    stats_path = Path(stats_path)
    checkpoint_path = Path(checkpoint_path)

    # 1. Device selection
    if device_name is not None:
        device = torch.device(device_name)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. Load model and checkpoint
    model, ckpt = load_model_from_checkpoint(checkpoint_path, device)
    cfg = ckpt.get("config", {})
    condition = cfg.get("input_condition", "C0").upper()
    k_c = cfg.get("data", {}).get("k_c", 16) if isinstance(cfg.get("data"), dict) else cfg.get("k_c", 16)
    mask_type = cfg.get("data", {}).get("mask_type", "sharp") if isinstance(cfg.get("data"), dict) else cfg.get("mask_type", "sharp")
    c2_variant = cfg.get("c2_variant", "C2b")
    stage_tag = ckpt.get("stage", "best")

    # 3. Load stats
    stats_dict = load_stats(stats_path)
    mean_th = torch.from_numpy(stats_dict["mean"]).float().to(device)
    std_th = torch.from_numpy(stats_dict["std"]).float().to(device)
    residual_scale = torch.from_numpy(stats_dict["residual_std"]).float().to(device)
    high_std = torch.from_numpy(stats_dict["high_std"]).float().to(device)
    latitudes = stats_dict["latitudes"]
    longitudes = stats_dict["longitudes"]

    c2_matrix = None
    if condition == "C2":
        c2_matrix = load_c2_matrix(c2_path, device=device)

    # 4. Load dataset state memory-mapped
    times_file = processed_dir / f"{split}_times.npy"
    state_file = processed_dir / f"{split}_state.npy"
    if not times_file.exists() or not state_file.exists():
        raise FileNotFoundError(f"Missing processed data in {processed_dir} for split {split}")

    times = np.load(times_file)
    state_mmap = np.load(state_file, mmap_mode="r")

    # 5. Determine initializations
    init_indices = get_init_indices(
        times=times,
        lead_steps=lead_steps,
        interval_hours=init_interval_hours,
        dry_run_count=dry_run_count,
    )
    num_inits = len(init_indices)
    init_times = times[init_indices]
    lead_hours = np.array([(step + 1) * 6 for step in range(lead_steps)], dtype=np.int32)

    logger.info(
        f"Generating forecasts for Condition {condition} ({split}): {num_inits} initializations, "
        f"{lead_steps} leads (up to {lead_hours[-1]}h) with interval {init_interval_hours}h."
    )

    # Pre-allocate output array: (num_inits, lead_steps, 3, n_lat, n_lon)
    n_lat, n_lon = state_mmap.shape[-2], state_mmap.shape[-1]
    forecast_eval = np.empty((num_inits, lead_steps, 3, n_lat, n_lon), dtype=np.float32)

    # 6. Batched rollout execution
    for b_start in range(0, num_inits, batch_size):
        b_end = min(b_start + batch_size, num_inits)
        b_indices = init_indices[b_start:b_end]
        current_b_size = len(b_indices)

        # Batch slices: x_prev at (idx - 1), x_curr at idx
        x_prev_list = [state_mmap[idx - 1] for idx in b_indices]
        x_curr_list = [state_mmap[idx] for idx in b_indices]

        x_prev_tensor = torch.from_numpy(np.stack(x_prev_list)).float().to(device)
        x_curr_tensor = torch.from_numpy(np.stack(x_curr_list)).float().to(device)

        # Multi-step autoregressive rollout (returns z-score predictions on CPU)
        rollout_z = autoregressive_rollout(
            model=model,
            x_prev=x_prev_tensor,
            x_curr=x_curr_tensor,
            lead_steps=lead_steps,
            condition=condition,
            k_c=k_c,
            residual_scale=residual_scale,
            high_std=high_std,
            c2_matrix=c2_matrix,
            mask_type=mask_type,
            c2_variant=c2_variant,
            device=device,
        )

        # Denormalize to evaluation variables in physical units
        eval_batch = denormalize_to_eval_vars(
            state_zscore=rollout_z,
            mean=mean_th,
            std=std_th,
        )
        forecast_eval[b_start:b_end] = eval_batch

        if (b_end % (batch_size * 10) == 0) or b_end == num_inits:
            logger.info(f"Progress: [{b_end}/{num_inits}] rollouts completed.")

    # 7. Build Xarray Dataset
    ds = xr.Dataset(
        data_vars={
            "forecast": (
                ("init_time", "lead_hours", "var", "latitude", "longitude"),
                forecast_eval,
            )
        },
        coords={
            "init_time": init_times,
            "lead_hours": lead_hours,
            "var": EVAL_VARS,
            "latitude": latitudes,
            "longitude": longitudes,
        },
        attrs={
            "condition": condition,
            "split": split,
            "stage": str(stage_tag),
            "lead_steps": lead_steps,
            "init_interval_hours": init_interval_hours,
            "checkpoint_path": str(checkpoint_path),
            "units_Z500": "gpm",
            "units_T850": "K",
            "units_Q700": "g/kg",
            "description": f"P0 raw autoregressive forecast rollout ({condition})",
        },
    )

    # 8. Export to Zarr
    if output_path is None:
        seed = cfg.get("seed", 0)
        is_stage_a = "stageA" in checkpoint_path.name
        stage_suffix = "_stageA" if is_stage_a else ""
        output_path = Path("results/forecasts") / f"{condition}_seed{seed}_{split}{stage_suffix}.zarr"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Writing forecast store to: {output_path}")

    # Chunks optimized for querying per init_time and lead_hours
    chunk_spec = {
        "init_time": min(20, num_inits),
        "lead_hours": lead_steps,
        "var": len(EVAL_VARS),
        "latitude": len(latitudes),
        "longitude": len(longitudes),
    }
    ds = ds.chunk(chunk_spec)
    ds.to_zarr(output_path, mode="w", consolidated=True)
    logger.info(f"Successfully generated and saved forecast store to {output_path}")

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Autoregressive forecast generator (Phase 5)")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Dataset split")
    parser.add_argument("--output", type=str, default=None, help="Output zarr path")
    parser.add_argument("--lead_steps", type=int, default=20, help="Rollout steps (20 steps = 5 days)")
    parser.add_argument("--init_interval_hours", type=int, default=12, help="Initialization interval in hours")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for parallel rollouts")
    parser.add_argument("--device", type=str, default=None, help="Execution device (cuda/cpu)")
    parser.add_argument("--dry_run_count", type=int, default=None, help="Limit number of rollouts for testing")
    args = parser.parse_args()

    generate_forecasts(
        checkpoint_path=args.checkpoint,
        split=args.split,
        output_path=args.output,
        lead_steps=args.lead_steps,
        init_interval_hours=args.init_interval_hours,
        batch_size=args.batch_size,
        device_name=args.device,
        dry_run_count=args.dry_run_count,
    )


if __name__ == "__main__":
    main()
