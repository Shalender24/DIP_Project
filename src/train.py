"""Full training pipeline for C0, C1, and C2 models with multi-step curriculum fine-tuning."""

import os
# Note: On Windows WDDM, expandable_segments can cause 'Failed to create GPU mapping'
import sys
if sys.platform != "win32":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import csv
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.common.config import load_config
from src.common.seed import set_seed
from src.common.logging import setup_logger, MetricLogger
from src.common.geometry import lat_weights
from src.data.dataset import WeatherDataset
from src.data.stats import load_stats, CHANNEL_NAMES
from src.data.inputs import load_c2_matrix
from src.models.gnn import WeatherGNN
from src.rollout import step, autoregressive_rollout, multistep_rollout_with_loss
from src.spectra import compute_zonal_power_spectrum

logger = setup_logger("train")

# Key variable indices in the 78-channel canonical layout
Z500_IDX = 20  # geopotential_500
T850_IDX = 10  # temperature_850
Q700_IDX = 35  # specific_humidity_700
G_ACCEL = 9.80665


def get_git_hash() -> str:
    """Retrieve git hash if available, or return fallback."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return "local_dev"


class LatitudeWeightedMSELoss(nn.Module):
    """Latitude area-weighted MSE loss on normalized residuals."""

    def __init__(self, lat_weights_tensor: torch.Tensor):
        super().__init__()
        # Ensure shape (1, 1, H, 1) for broadcasting against (B, C, H, W)
        if lat_weights_tensor.dim() == 1:
            w = lat_weights_tensor.view(1, 1, -1, 1)
        elif lat_weights_tensor.dim() == 2:
            w = lat_weights_tensor.view(1, 1, lat_weights_tensor.shape[0], 1)
        else:
            w = lat_weights_tensor
        self.register_buffer("weights", w.float())

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute latitude-weighted mean squared error.

        Args:
            pred: Predicted residuals (..., C, H, W).
            target: Ground truth residuals (..., C, H, W).

        Returns:
            Scalar loss tensor.
        """
        diff = pred - target
        sq_err = diff ** 2
        weighted = sq_err * self.weights.to(dtype=pred.dtype, device=pred.device)
        return torch.mean(weighted)


def compute_physical_rmse(
    pred_zscore: torch.Tensor,
    target_zscore: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    lat_w: torch.Tensor,
) -> Dict[str, float]:
    """Compute physical-unit latitude-weighted RMSE for key diagnostic variables.

    Slices only the 3 evaluated channels (Z500, T850, Q700) to avoid allocating
    full 78-channel denormalized tensors in host/GPU RAM.
    """
    w = lat_w.view(1, -1, 1).to(dtype=torch.float32, device=pred_zscore.device)

    def _channel_rmse(idx: int, scale: float = 1.0) -> float:
        s_c = std[idx].to(dtype=torch.float32, device=pred_zscore.device)
        diff = (pred_zscore[:, idx].float() - target_zscore[:, idx].float()) * s_c * scale
        return float(torch.sqrt(torch.mean(w * (diff ** 2))).item())

    return {
        "z500_rmse": _channel_rmse(Z500_IDX, scale=1.0 / G_ACCEL),
        "t850_rmse": _channel_rmse(T850_IDX, scale=1.0),
        "q700_rmse": _channel_rmse(Q700_IDX, scale=1000.0),
    }


def compute_spectral_retention(
    pred_field: np.ndarray,
    truth_field: np.ndarray,
    latitudes: np.ndarray,
    k_c: int = 8,
) -> float:
    """Compute high-k spectrum retention ratio (E_pred / E_truth for k > k_c).

    Args:
        pred_field: (lat, lon) or (B, lat, lon)
        truth_field: (lat, lon) or (B, lat, lon)
        latitudes: Latitude coordinates array (64,)
        k_c: Cutoff wavenumber

    Returns:
        Mean retention ratio for wavenumbers > k_c.
    """
    _, p_pred = compute_zonal_power_spectrum(pred_field, latitudes=latitudes, lat_min=20.0, lat_max=70.0)
    _, p_truth = compute_zonal_power_spectrum(truth_field, latitudes=latitudes, lat_min=20.0, lat_max=70.0)
    ratio = p_pred / (p_truth + 1e-8)
    high_k_ratio = np.mean(ratio[k_c + 1 :])
    return float(high_k_ratio)


def build_optimizer_and_scheduler(
    model: nn.Module,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    total_steps: int = 10000,
    warmup_steps: int = 500,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """Build AdamW optimizer and linear warmup with cosine decay scheduler."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LambdaLR],
    epoch: int,
    stage: str,
    seed: int,
    config: Dict[str, Any],
    stats: Dict[str, Any],
    metrics: Dict[str, Any],
    git_hash: str,
) -> None:
    """Save full training checkpoint with model weights, config, and metadata."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "epoch": epoch,
            "stage": stage,
            "seed": seed,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "config": config,
            "git_hash": git_hash,
            "metrics": metrics,
            "stats": {
                "mean": stats.get("mean"),
                "std": stats.get("std"),
                "residual_std": stats.get("residual_std"),
                "high_std": stats.get("high_std"),
                "k_c": stats.get("k_c", 8),
            },
        }
        torch.save(payload, path)
        logger.info(f"Saved checkpoint to {path}")
    except (PermissionError, RuntimeError) as e:
        logger.warning(f"Could not save checkpoint to {path} ({e}).")


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LambdaLR] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Load checkpoint weights and optimizer state."""
    logger.info(f"Loading checkpoint from {path}...")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer and "optimizer_state_dict" in ckpt and ckpt["optimizer_state_dict"] is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler and "scheduler_state_dict" in ckpt and ckpt["scheduler_state_dict"] is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    return ckpt


def evaluate_validation(
    model: nn.Module,
    val_loader: DataLoader,
    rollout_loader: Optional[DataLoader],
    loss_fn: nn.Module,
    stats: Dict[str, Any],
    condition: str,
    k_c: int,
    c2_matrix: Optional[torch.Tensor],
    device: torch.device,
    max_val_batches: Optional[int] = None,
    mask_type: str = "sharp",
    c2_variant: str = "C2b",
) -> Dict[str, float]:
    """Evaluate 1-step validation loss and 5-day (20-step) autoregressive rollout RMSE."""
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    residual_scale = torch.from_numpy(stats["residual_std"]).to(device=device, dtype=torch.float32)
    high_std = torch.from_numpy(stats["high_std"]).to(device=device, dtype=torch.float32) if "high_std" in stats else None
    mean = torch.from_numpy(stats["mean"]).cpu().float()
    std = torch.from_numpy(stats["std"]).cpu().float()
    lat_w = torch.from_numpy(stats["lat_weights"]).cpu().float()
    latitudes = stats["latitudes"]

    eval_indices = [Z500_IDX, T850_IDX, Q700_IDX]
    eval_scales = [1.0 / G_ACCEL, 1.0, 1000.0]
    rs_eval = residual_scale[eval_indices].view(1, 3, 1, 1)
    w2d = lat_w.view(1, -1, 1)

    total_1step_loss = 0.0
    count_1step = 0
    sq_err_sums = [0.0, 0.0, 0.0]
    total_spatial_elems = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            if max_val_batches and batch_idx >= max_val_batches:
                break
            inp = batch["input"].to(device, non_blocking=True)
            target_resid = batch["target_residual"].to(device, non_blocking=True)
            x_curr = batch["x_curr"].to(device, non_blocking=True)
            targets = batch["targets"]  # (B, 1, 78, H, W) on CPU

            # 1-step forward pass
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred_resid = model(inp)
                loss = loss_fn(pred_resid, target_resid)

            total_1step_loss += loss.item() * inp.shape[0]
            count_1step += inp.shape[0]

            # Accumulate 1-step physical MSE streaming over the 3 eval channels (avoids 40+ GiB RAM spike)
            pred_next_3 = (x_curr[:, eval_indices] + pred_resid[:, eval_indices] * rs_eval).detach().float().cpu()
            true_next_3 = targets[:, 0, eval_indices].detach().float().cpu()

            for i, ch_idx in enumerate(eval_indices):
                diff = (pred_next_3[:, i] - true_next_3[:, i]) * std[ch_idx] * eval_scales[i]
                sq_err_sums[i] += float(torch.sum(w2d * (diff ** 2)).item())
            total_spatial_elems += pred_next_3.shape[0] * pred_next_3.shape[2] * pred_next_3.shape[3]

    val_1step_loss = total_1step_loss / max(1, count_1step)
    denom = max(1, total_spatial_elems)
    rmse_1step = {
        "z500_rmse": math.sqrt(sq_err_sums[0] / denom),
        "t850_rmse": math.sqrt(sq_err_sums[1] / denom),
        "q700_rmse": math.sqrt(sq_err_sums[2] / denom),
    }

    # 5-day Rollout Evaluation (store only the 3 evaluated channels on CPU)
    rollout_pred_5d = []
    rollout_true_5d = []

    if rollout_loader is not None:
        if device.type == "cuda":
            torch.cuda.empty_cache()

        with torch.no_grad():
            for batch in rollout_loader:
                sub_prev = batch["x_prev"].to(device)
                sub_curr = batch["x_curr"].to(device)
                sub_targets = batch["targets"]  # (B, 20, 78, H, W) on CPU

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    rollout_preds = autoregressive_rollout(
                        model=model,
                        x_prev=sub_prev,
                        x_curr=sub_curr,
                        lead_steps=20,
                        condition=condition,
                        k_c=k_c,
                        residual_scale=residual_scale,
                        high_std=high_std,
                        c2_matrix=c2_matrix,
                        mask_type=mask_type,
                        c2_variant=c2_variant,
                    )
                # Keep only the 3 evaluation channels at Day 5
                rollout_pred_5d.append(rollout_preds[:, 19, eval_indices])
                rollout_true_5d.append(sub_targets[:, 19, eval_indices].detach().cpu())

        if device.type == "cuda":
            torch.cuda.empty_cache()

    if rollout_pred_5d:
        p_5d = torch.cat(rollout_pred_5d, dim=0).float()
        t_5d = torch.cat(rollout_true_5d, dim=0).float()
        rmse_5day = {}
        for i, (name, ch_idx) in enumerate(zip(["z500_rmse", "t850_rmse", "q700_rmse"], eval_indices)):
            diff = (p_5d[:, i] - t_5d[:, i]) * std[ch_idx] * eval_scales[i]
            rmse_5day[name] = float(torch.sqrt(torch.mean(w2d * (diff ** 2))).item())

        # Spectral retention on Z500 at 5 days
        p_z500_np = (p_5d[:, 0].numpy() * std[Z500_IDX].item() + mean[Z500_IDX].item()) / G_ACCEL
        t_z500_np = (t_5d[:, 0].numpy() * std[Z500_IDX].item() + mean[Z500_IDX].item()) / G_ACCEL
        high_k_retention_z500 = compute_spectral_retention(p_z500_np, t_z500_np, latitudes, k_c=k_c)
    else:
        rmse_5day = {"z500_rmse": 0.0, "t850_rmse": 0.0, "q700_rmse": 0.0}
        high_k_retention_z500 = 1.0

    return {
        "val_loss": val_1step_loss,
        "val_z500_rmse_1step": rmse_1step["z500_rmse"],
        "val_t850_rmse_1step": rmse_1step["t850_rmse"],
        "val_q700_rmse_1step": rmse_1step["q700_rmse"],
        "val_z500_rmse_5day": rmse_5day["z500_rmse"],
        "val_t850_rmse_5day": rmse_5day["t850_rmse"],
        "val_q700_rmse_5day": rmse_5day["q700_rmse"],
        "high_k_retention_z500_5d": high_k_retention_z500,
    }


def train_stage_a(
    cfg: Dict[str, Any],
    seed: int = 0,
    resume_path: Optional[str] = None,
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
    val_subset_size: int = 50,
    max_steps_per_epoch: Optional[int] = None,
    max_val_batches: Optional[int] = None,
) -> Path:
    """Execute Stage A single-step training."""
    condition = cfg.get("input_condition", "C0").upper()
    logger.info(f"=== Starting Stage A Training: Condition {condition}, Seed {seed} ===")

    # Device configuration
    device_name = cfg.get("train", {}).get("device", "cuda")
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device was requested in config, but torch.cuda.is_available() returned False.")
        try:
            _ = torch.zeros(1, device="cuda")
            device = torch.device("cuda")
        except Exception as e:
            raise RuntimeError(
                f"CUDA initialization failed ({e}). Check your Slurm GPU request (#SBATCH --gres=gpu:1) "
                f"and verify that CUDA_VISIBLE_DEVICES is set properly on the compute node."
            ) from e
    else:
        device = torch.device("cpu")
    logger.info(f"Execution device: {device}")

    # Paths and configurations
    ckpt_dir = Path("results/checkpoints") / condition / f"seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_csv_path = ckpt_dir / "train_log.csv"

    stats_path = Path(cfg.get("data", {}).get("stats_dir", "data/stats")) / "state_stats.npz"
    stats = load_stats(stats_path)
    k_c = cfg.get("data", {}).get("k_c", 8)
    mask_type = cfg.get("data", {}).get("mask_type", "sharp")
    c2_variant = cfg.get("data", {}).get("c2_variant", cfg.get("c2_variant", "C2b"))

    c2_matrix = None
    if "C2" in condition:
        c2_path = Path(cfg.get("data", {}).get("stats_dir", "data/stats")) / "c2_mix.pt"
        c2_matrix = load_c2_matrix(c2_path).to(device)

    # Initialize Datasets and Loaders
    batch_size = batch_size_override or cfg.get("train", {}).get("batch_size", 4)
    train_dataset = WeatherDataset(
        split="train",
        condition=condition,
        n_steps=1,
        processed_dir=cfg.get("data", {}).get("processed_dir", "data/processed"),
        stats_path=stats_path,
        k_c=k_c,
        c2_variant=c2_variant,
        mask_type=mask_type,
    )
    # Val dataset uses n_steps=1 for fast, lightweight 1-step validation
    val_dataset = WeatherDataset(
        split="val",
        condition=condition,
        n_steps=1,
        processed_dir=cfg.get("data", {}).get("processed_dir", "data/processed"),
        stats_path=stats_path,
        k_c=k_c,
        c2_variant=c2_variant,
        mask_type=mask_type,
    )

    # Dedicated small rollout dataset with n_steps=20 for 5-day evaluation
    rollout_raw_dataset = WeatherDataset(
        split="val",
        condition=condition,
        n_steps=20,
        processed_dir=cfg.get("data", {}).get("processed_dir", "data/processed"),
        stats_path=stats_path,
        k_c=k_c,
        c2_variant=c2_variant,
        mask_type=mask_type,
    )
    n_rollout = min(val_subset_size, len(rollout_raw_dataset))
    rollout_dataset = torch.utils.data.Subset(rollout_raw_dataset, range(n_rollout))

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    rollout_loader = DataLoader(
        rollout_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    # Instantiate Model
    in_channels = cfg.get("model", {}).get("in_channels", 156 if condition == "C0" else 468)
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
    ).to(device)

    # Loss, Optimizer & Scheduler
    lat_w_tensor = torch.from_numpy(stats["lat_weights"]).to(device)
    loss_fn = LatitudeWeightedMSELoss(lat_w_tensor)

    epochs = epochs_override or cfg.get("train", {}).get("epochs", 40)
    lr = float(cfg.get("train", {}).get("lr", 1e-3))
    weight_decay = float(cfg.get("train", {}).get("weight_decay", 1e-4))
    grad_clip = float(cfg.get("train", {}).get("grad_clip", 1.0))

    steps_per_epoch = max_steps_per_epoch if max_steps_per_epoch else len(train_loader)
    total_steps = steps_per_epoch * epochs
    warmup_steps = min(500, max(1, int(0.05 * total_steps)))
    optimizer, scheduler = build_optimizer_and_scheduler(
        model, lr=lr, weight_decay=weight_decay, total_steps=total_steps, warmup_steps=warmup_steps
    )

    start_epoch = 0
    best_val_1step_rmse = float("inf")
    best_val_5d_rmse = float("inf")
    git_hash = get_git_hash()

    if resume_path and Path(resume_path).exists():
        ckpt = load_checkpoint(Path(resume_path), model, optimizer, scheduler, device=device.type)
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val_1step_rmse = ckpt.get("metrics", {}).get("val_z500_rmse_1step", float("inf"))
        logger.info(f"Resumed from epoch {start_epoch} with prior best 1-step RMSE {best_val_1step_rmse:.3f}")

    # Setup CSV logger
    csv_header = [
        "epoch", "stage", "train_loss", "val_loss",
        "val_z500_rmse_1step", "val_t850_rmse_1step", "val_q700_rmse_1step",
        "val_z500_rmse_5day", "val_t850_rmse_5day", "val_q700_rmse_5day",
        "high_k_retention_z500_5d", "lr",
    ]
    try:
        if not log_csv_path.exists():
            with open(log_csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(csv_header)
    except PermissionError:
        pass

    logger.info(f"Training Stage A for {epochs} epochs (steps per epoch: {steps_per_epoch})")

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0.0
        start_time = time.time()

        for step_idx, batch in enumerate(train_loader):
            if max_steps_per_epoch and step_idx >= max_steps_per_epoch:
                break

            inp = batch["input"].to(device, non_blocking=True)
            target_resid = batch["target_residual"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred_resid = model(inp)
                loss = loss_fn(pred_resid, target_resid)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            epoch_loss += loss.item()

            if (step_idx + 1) % 5 == 0 or (step_idx + 1) == steps_per_epoch:
                logger.info(
                    f"Epoch [{epoch+1}/{epochs}] Step [{step_idx+1}/{steps_per_epoch}] "
                    f"Loss: {loss.item():.5f} LR: {scheduler.get_last_lr()[0]:.6f}"
                )

        train_loss = epoch_loss / max(1, steps_per_epoch)
        epoch_time = time.time() - start_time

        # Validation
        val_metrics = evaluate_validation(
            model=model,
            val_loader=val_loader,
            rollout_loader=rollout_loader,
            loss_fn=loss_fn,
            stats=stats,
            condition=condition,
            k_c=k_c,
            c2_matrix=c2_matrix,
            device=device,
            max_val_batches=max_val_batches,
            mask_type=mask_type,
            c2_variant=c2_variant,
        )

        logger.info(
            f"Epoch {epoch+1} finished in {epoch_time:.1f}s | "
            f"Train Loss: {train_loss:.5f} | Val Loss: {val_metrics['val_loss']:.5f} | "
            f"Val 1-step Z500: {val_metrics['val_z500_rmse_1step']:.2f} gpm, "
            f"T850: {val_metrics['val_t850_rmse_1step']:.3f} K, "
            f"Q700: {val_metrics['val_q700_rmse_1step']:.3f} g/kg | "
            f"Val 5-day Z500: {val_metrics['val_z500_rmse_5day']:.2f} gpm | "
            f"High-k Ret: {val_metrics['high_k_retention_z500_5d']:.3f}"
        )

        # Log to CSV
        try:
            with open(log_csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch + 1, "A", f"{train_loss:.6f}", f"{val_metrics['val_loss']:.6f}",
                    f"{val_metrics['val_z500_rmse_1step']:.4f}",
                    f"{val_metrics['val_t850_rmse_1step']:.4f}",
                    f"{val_metrics['val_q700_rmse_1step']:.4f}",
                    f"{val_metrics['val_z500_rmse_5day']:.4f}",
                    f"{val_metrics['val_t850_rmse_5day']:.4f}",
                    f"{val_metrics['val_q700_rmse_5day']:.4f}",
                    f"{val_metrics['high_k_retention_z500_5d']:.4f}",
                    f"{scheduler.get_last_lr()[0]:.8f}",
                ])
        except PermissionError:
            pass

        # Always save last.pt
        save_checkpoint(
            path=ckpt_dir / "last.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            stage="A",
            seed=seed,
            config=cfg,
            stats=stats,
            metrics=val_metrics,
            git_hash=git_hash,
        )

        # Model selection: best 1-step RMSE with 5-day tie breaker
        cur_1step = val_metrics["val_z500_rmse_1step"]
        cur_5day = val_metrics["val_z500_rmse_5day"]
        if cur_1step < best_val_1step_rmse or (math.isclose(cur_1step, best_val_1step_rmse, abs_tol=1e-3) and cur_5day < best_val_5d_rmse):
            best_val_1step_rmse = cur_1step
            best_val_5d_rmse = cur_5day
            save_checkpoint(
                path=ckpt_dir / "best_stageA.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                stage="A",
                seed=seed,
                config=cfg,
                stats=stats,
                metrics=val_metrics,
                git_hash=git_hash,
            )
            # Also save as overall best.pt until Stage B updates it
            save_checkpoint(
                path=ckpt_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                stage="A",
                seed=seed,
                config=cfg,
                stats=stats,
                metrics=val_metrics,
                git_hash=git_hash,
            )
            logger.info(f"*** New Best Model (Stage A): Z500 1-step RMSE {best_val_1step_rmse:.2f} gpm ***")

    logger.info(f"Stage A Training Completed for Condition {condition}, Seed {seed}.")
    return ckpt_dir / "best_stageA.pt"


def train_stage_b(
    cfg: Dict[str, Any],
    seed: int = 0,
    stage_a_ckpt: Optional[Path] = None,
    epochs_per_step: int = 2,
    curriculum_steps: List[int] = [2, 4, 8],
    val_subset_size: int = 50,
) -> Path:
    """Execute Stage B multi-step curriculum fine-tuning."""
    condition = cfg.get("input_condition", "C0").upper()
    logger.info(f"=== Starting Stage B Multi-Step Curriculum Fine-Tuning: Condition {condition}, Seed {seed} ===")

    device_name = cfg.get("train", {}).get("device", "cuda")
    device = torch.device("cuda" if (device_name == "cuda" and torch.cuda.is_available()) else "cpu")

    ckpt_dir = Path("results/checkpoints") / condition / f"seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_csv_path = ckpt_dir / "train_log.csv"

    stats_path = Path(cfg.get("data", {}).get("stats_dir", "data/stats")) / "state_stats.npz"
    stats = load_stats(stats_path)
    k_c = cfg.get("data", {}).get("k_c", 8)
    mask_type = cfg.get("data", {}).get("mask_type", "sharp")
    c2_variant = cfg.get("data", {}).get("c2_variant", cfg.get("c2_variant", "C2b"))

    c2_matrix = None
    if "C2" in condition:
        c2_path = Path(cfg.get("data", {}).get("stats_dir", "data/stats")) / "c2_mix.pt"
        c2_matrix = load_c2_matrix(c2_path).to(device)

    in_channels = cfg.get("model", {}).get("in_channels", 156 if condition == "C0" else 468)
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
    ).to(device)

    # Initialize from best Stage A checkpoint
    if stage_a_ckpt is None or not Path(stage_a_ckpt).exists():
        stage_a_ckpt = ckpt_dir / "best_stageA.pt"

    if Path(stage_a_ckpt).exists():
        load_checkpoint(Path(stage_a_ckpt), model, device=device.type)
        logger.info(f"Successfully loaded Stage A weights from {stage_a_ckpt}")
    else:
        logger.warning(f"Stage A checkpoint not found at {stage_a_ckpt}. Starting Stage B from scratch/random weights.")

    lat_w_tensor = torch.from_numpy(stats["lat_weights"]).to(device)
    loss_fn = LatitudeWeightedMSELoss(lat_w_tensor)
    residual_scale = torch.from_numpy(stats["residual_std"]).to(device)
    high_std = torch.from_numpy(stats["high_std"]).to(device) if "high_std" in stats else None

    # Stage B uses a lower fine-tuning learning rate (e.g. 1e-4)
    lr_stage_b = float(cfg.get("train", {}).get("lr_stage_b", 1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_stage_b, weight_decay=1e-4)

    val_dataset = WeatherDataset(
        split="val",
        condition=condition,
        n_steps=1,
        processed_dir=cfg.get("data", {}).get("processed_dir", "data/processed"),
        stats_path=stats_path,
        k_c=k_c,
        c2_variant=c2_variant,
        mask_type=mask_type,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.get("train", {}).get("batch_size", 4),
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    rollout_raw_dataset = WeatherDataset(
        split="val",
        condition=condition,
        n_steps=20,
        processed_dir=cfg.get("data", {}).get("processed_dir", "data/processed"),
        stats_path=stats_path,
        k_c=k_c,
        c2_variant=c2_variant,
        mask_type=mask_type,
    )
    n_rollout = min(val_subset_size, len(rollout_raw_dataset))
    rollout_dataset = torch.utils.data.Subset(rollout_raw_dataset, range(n_rollout))
    rollout_loader = DataLoader(
        rollout_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    best_val_5d_rmse = float("inf")
    git_hash = get_git_hash()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    # Curriculum training loop
    for c_step in curriculum_steps:
        logger.info(f"--- Curriculum Stage: Rollout length = {c_step} steps ({c_step * 6} hours) ---")
        train_dataset = WeatherDataset(
            split="train",
            condition=condition,
            n_steps=c_step,
            processed_dir=cfg.get("data", {}).get("processed_dir", "data/processed"),
            stats_path=stats_path,
            k_c=k_c,
            c2_variant=c2_variant,
            mask_type=mask_type,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg.get("train", {}).get("batch_size", 4),
            shuffle=True,
            num_workers=0,
            drop_last=True,
        )

        for ep in range(epochs_per_step):
            model.train()
            epoch_loss = 0.0
            start_time = time.time()

            for step_idx, batch in enumerate(train_loader):
                x_prev = batch["x_prev"].to(device, non_blocking=True)
                x_curr = batch["x_curr"].to(device, non_blocking=True)
                targets = batch["targets"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss, _ = multistep_rollout_with_loss(
                        model=model,
                        x_prev=x_prev,
                        x_curr=x_curr,
                        targets=targets,
                        loss_fn=loss_fn,
                        condition=condition,
                        k_c=k_c,
                        residual_scale=residual_scale,
                        high_std=high_std,
                        c2_matrix=c2_matrix,
                        mask_type=mask_type,
                        c2_variant=c2_variant,
                        use_checkpointing=True,
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

                epoch_loss += loss.item()

                if (step_idx + 1) % 500 == 0 or (step_idx + 1) == len(train_loader):
                    logger.info(
                        f"Curriculum {c_step}-step | Epoch [{ep+1}/{epochs_per_step}] "
                        f"Step [{step_idx+1}/{len(train_loader)}] Loss: {loss.item():.5f}"
                    )

            train_loss = epoch_loss / max(1, len(train_loader))
            epoch_time = time.time() - start_time

            # Validate
            val_metrics = evaluate_validation(
                model=model,
                val_loader=val_loader,
                rollout_loader=rollout_loader,
                loss_fn=loss_fn,
                stats=stats,
                condition=condition,
                k_c=k_c,
                c2_matrix=c2_matrix,
                device=device,
                mask_type=mask_type,
                c2_variant=c2_variant,
            )

            logger.info(
                f"Stage B (Lead {c_step}) Epoch {ep+1} | Time: {epoch_time:.1f}s | "
                f"Train Loss: {train_loss:.5f} | Val 5-day Z500: {val_metrics['val_z500_rmse_5day']:.2f} gpm"
            )

            # Check if this beats best 5-day RMSE
            if val_metrics["val_z500_rmse_5day"] < best_val_5d_rmse:
                best_val_5d_rmse = val_metrics["val_z500_rmse_5day"]
                save_checkpoint(
                    path=ckpt_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=None,
                    epoch=ep,
                    stage=f"B_{c_step}step",
                    seed=seed,
                    config=cfg,
                    stats=stats,
                    metrics=val_metrics,
                    git_hash=git_hash,
                )
                logger.info(f"*** New Overall Best Model (Stage B): 5-day Z500 RMSE {best_val_5d_rmse:.2f} gpm ***")

    logger.info(f"Stage B Multi-Step Curriculum Completed for Condition {condition}, Seed {seed}.")
    return ckpt_dir / "best.pt"


def run_dry_run(cfg: dict, seed: int = 0) -> None:
    """Execute a single forward and backward pass on a synthetic mini-batch.

    Verifies model initialization, gradient propagation, and tensor shapes
    before downloading or processing large datasets.
    """
    logger.info("=== Starting Dry Run ===")
    set_seed(seed)

    condition = cfg.get("input_condition", "C0").upper()
    in_channels = cfg.get("model", {}).get("in_channels", 156 if condition == "C0" else 468)
    out_channels = cfg.get("model", {}).get("num_output_channels", 78)
    hidden_dim = cfg.get("model", {}).get("hidden_dim", 64)
    mesh_level = cfg.get("model", {}).get("mesh_level", 5)
    batch_size = 2
    res = cfg.get("data", {}).get("resolution", [121, 240])
    lat, lon = res[0], res[1]

    logger.info(f"Instantiating WeatherGNN: in_channels={in_channels}, out={out_channels}, hidden={hidden_dim}, mesh_level={mesh_level}")
    model = WeatherGNN(
        in_channels=in_channels,
        out_channels=out_channels,
        hidden_dim=hidden_dim,
        processor_layers=2,
        mesh_level=mesh_level,
        use_checkpointing=False,
    )

    target_device = cfg.get("train", {}).get("device", "cuda")
    if target_device == "cuda" and torch.cuda.is_available():
        try:
            _ = torch.zeros(1, device="cuda")
            device = torch.device("cuda")
        except Exception as e:
            logger.warning(f"CUDA execution failed ({e}). Falling back to CPU.")
            device = torch.device("cpu")
    else:
        device = torch.device("cpu")

    model = model.to(device)
    logger.info(f"Target execution device: {device}")

    # Test single-step forward and loss
    x = torch.randn(batch_size, in_channels, lat, lon, device=device)
    target = torch.randn(batch_size, out_channels, lat, lon, device=device)
    dummy_lat_w = torch.ones(lat, 1, device=device)
    loss_fn = LatitudeWeightedMSELoss(dummy_lat_w)

    output = model(x)
    assert output.shape == target.shape, f"Shape mismatch: {output.shape} vs {target.shape}"

    loss = loss_fn(output, target)
    loss.backward()
    logger.info(f"Latitude-weighted MSE loss: {loss.item():.6f} (Backward pass successful)")

    # Test shared step function
    x_prev = torch.randn(batch_size, 78, lat, lon, device=device)
    x_curr = torch.randn(batch_size, 78, lat, lon, device=device)
    res_scale = torch.ones(78, device=device)

    x_next, resid = step(
        model=model,
        x_prev=x_prev,
        x_curr=x_curr,
        condition=condition,
        k_c=8,
        residual_scale=res_scale,
        return_residual=True,
    )
    assert x_next.shape == (batch_size, 78, lat, lon), f"step() shape mismatch: {x_next.shape}"
    assert resid.shape == (batch_size, 78, lat, lon), f"step() residual shape mismatch: {resid.shape}"
    logger.info(f"step() verified successfully: output shape {x_next.shape}")

    # Test 3-step autoregressive rollout
    rollout = autoregressive_rollout(
        model=model,
        x_prev=x_prev,
        x_curr=x_curr,
        lead_steps=3,
        condition=condition,
        k_c=8,
        residual_scale=res_scale,
    )
    assert rollout.shape == (batch_size, 3, 78, lat, lon), f"rollout shape mismatch: {rollout.shape}"
    logger.info(f"autoregressive_rollout() verified successfully: rollout shape {rollout.shape}")

    logger.info("=== Dry Run Passed Successfully ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="Weather GNN Training Entrypoint")
    parser.add_argument("--config", type=str, default="configs/c0.yaml", help="Path to config file")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--stage", type=str, default="A", choices=["A", "B", "all"], help="Training stage (A, B, or all)")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--dry_run", action="store_true", help="Execute single dry-run step and exit")
    parser.add_argument("--device", type=str, default=None, help="Device override (cpu or cuda)")
    parser.add_argument("--epochs", type=int, default=None, help="Epoch count override")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size override")
    parser.add_argument("--val_subset_size", type=int, default=50, help="Validation sample count for 5-day rollout")
    parser.add_argument("--max_steps", type=int, default=None, help="Max training steps per epoch (useful for smoke tests)")
    parser.add_argument("--val_batches", type=int, default=None, help="Max validation batches (useful for fast smoke tests)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.device:
        cfg.setdefault("train", {})["device"] = args.device
    set_seed(args.seed)

    if args.dry_run:
        run_dry_run(cfg, args.seed)
        sys.exit(0)

    logger.info(f"Training pipeline initialized: Config={args.config}, Seed={args.seed}, Stage={args.stage}")

    if args.stage in ("A", "all"):
        stage_a_ckpt = train_stage_a(
            cfg=cfg,
            seed=args.seed,
            resume_path=args.resume,
            epochs_override=args.epochs,
            batch_size_override=args.batch_size,
            val_subset_size=args.val_subset_size,
            max_steps_per_epoch=args.max_steps,
            max_val_batches=args.val_batches,
        )
    else:
        stage_a_ckpt = Path(args.resume) if args.resume else None

    if args.stage in ("B", "all"):
        train_stage_b(
            cfg=cfg,
            seed=args.seed,
            stage_a_ckpt=stage_a_ckpt,
            val_subset_size=args.val_subset_size,
        )


if __name__ == "__main__":
    main()
