"""Unit tests for Phase 4 training pipeline, loss functions, metrics, and checkpoints."""

import math
import tempfile
from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn as nn

from src.train import (
    LatitudeWeightedMSELoss,
    compute_physical_rmse,
    compute_spectral_retention,
    save_checkpoint,
    load_checkpoint,
    build_optimizer_and_scheduler,
    Z500_IDX,
    T850_IDX,
    Q700_IDX,
    G_ACCEL,
)
from src.models.gnn import WeatherGNN
from src.rollout import step, autoregressive_rollout, multistep_rollout_with_loss


def test_lat_weighted_mse_loss():
    """Verify LatitudeWeightedMSELoss computes proper cos(lat) weighted error."""
    # 2 latitudes: 0 deg (equator, cos=1), 60 deg (cos=0.5)
    # Normalized weights: mean is (1 + 0.5)/2 = 0.75, so w = [1/0.75, 0.5/0.75] = [4/3, 2/3]
    lats = np.array([0.0, 60.0])
    w = np.cos(np.deg2rad(lats))
    w = w / np.mean(w)
    loss_fn = LatitudeWeightedMSELoss(torch.from_numpy(w))

    # Batch 1, Channel 1, Lat 2, Lon 1
    # Error at lat 0 is 2.0 -> sq_err = 4.0
    # Error at lat 1 is 1.0 -> sq_err = 1.0
    # Expected weighted MSE: ((4.0 * 4/3) + (1.0 * 2/3)) / 2 = (16/3 + 2/3) / 2 = 6 / 2 = 3.0
    pred = torch.tensor([[[[2.0], [1.0]]]])
    target = torch.tensor([[[[0.0], [0.0]]]])

    loss = loss_fn(pred, target)
    assert math.isclose(loss.item(), 3.0, rel_tol=1e-5)


def test_lat_weighted_mse_backward():
    """Verify backward pass through LatitudeWeightedMSELoss."""
    w = torch.tensor([1.2, 0.8])
    loss_fn = LatitudeWeightedMSELoss(w)
    pred = torch.tensor([[[[1.0], [2.0]]]], requires_grad=True)
    target = torch.tensor([[[[0.0], [0.0]]]])
    loss = loss_fn(pred, target)
    loss.backward()
    assert pred.grad is not None
    assert pred.grad.shape == pred.shape
    assert not torch.isnan(pred.grad).any()


def test_compute_physical_rmse():
    """Verify physical RMSE calculation converts Z500, T850, and Q700 properly."""
    B, C, H, W = 1, 78, 64, 128
    mean = torch.zeros(C)
    std = torch.ones(C)
    lat_w = torch.ones(H)

    pred_zscore = torch.zeros(B, C, H, W)
    target_zscore = torch.zeros(B, C, H, W)

    # Set specific differences
    # Z500 error of 9.80665 physical units -> exactly 1.0 gpm
    pred_zscore[:, Z500_IDX] = G_ACCEL
    # T850 error of 2.5 K
    pred_zscore[:, T850_IDX] = 2.5
    # Q700 error of 0.003 kg/kg -> 3.0 g/kg
    pred_zscore[:, Q700_IDX] = 0.003

    rmse = compute_physical_rmse(pred_zscore, target_zscore, mean, std, lat_w)

    assert math.isclose(rmse["z500_rmse"], 1.0, rel_tol=1e-4)
    assert math.isclose(rmse["t850_rmse"], 2.5, rel_tol=1e-4)
    assert math.isclose(rmse["q700_rmse"], 3.0, rel_tol=1e-4)


def test_checkpoint_save_and_load(tmp_path):
    """Verify checkpoint save and load preserves model weights, config, and metadata."""
    model = WeatherGNN(in_channels=156, out_channels=78, hidden_dim=32, processor_layers=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt_file = tmp_path / "test_ckpt.pt"

    cfg = {"test_key": "val123", "model": {"hidden_dim": 32}}
    stats = {"mean": np.zeros(78), "std": np.ones(78), "residual_std": np.ones(78)}
    metrics = {"val_z500_rmse_1step": 15.5}

    save_checkpoint(
        path=ckpt_file,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        epoch=5,
        stage="A",
        seed=42,
        config=cfg,
        stats=stats,
        metrics=metrics,
        git_hash="testhash",
    )

    assert ckpt_file.exists()

    # Load into fresh model
    new_model = WeatherGNN(in_channels=156, out_channels=78, hidden_dim=32, processor_layers=1)
    new_opt = torch.optim.AdamW(new_model.parameters(), lr=1e-3)

    loaded = load_checkpoint(ckpt_file, new_model, new_opt)

    assert loaded["epoch"] == 5
    assert loaded["stage"] == "A"
    assert loaded["seed"] == 42
    assert loaded["git_hash"] == "testhash"
    assert loaded["metrics"]["val_z500_rmse_1step"] == 15.5

    # Check identical parameters
    for p1, p2 in zip(model.parameters(), new_model.parameters()):
        assert torch.allclose(p1, p2)


def test_build_optimizer_and_scheduler():
    """Verify warmup and cosine decay scheduler logic."""
    model = nn.Linear(10, 10)
    opt, sched = build_optimizer_and_scheduler(model, lr=1e-3, total_steps=100, warmup_steps=10)

    # Initial lr should be near 0 at step 0
    assert sched.get_last_lr()[0] == 0.0

    # Step through warmup
    for _ in range(10):
        opt.step()
        sched.step()
    # At warmup end, lr should be 1e-3
    assert math.isclose(sched.get_last_lr()[0], 1e-3, rel_tol=1e-3)

    # Step to end
    for _ in range(90):
        opt.step()
        sched.step()
    # Should decay to minimum threshold
    assert sched.get_last_lr()[0] < 1e-4


def test_evaluate_validation_streaming_matches_physical_rmse():
    """Verify streaming evaluate_validation matches compute_physical_rmse without storing 78ch batches."""
    from torch.utils.data import DataLoader, TensorDataset
    from src.train import evaluate_validation

    class ZeroModel(nn.Module):
        def forward(self, x):
            B, _, H, W = x.shape
            return torch.zeros(B, 78, H, W, dtype=x.dtype, device=x.device)

    B_tot, C, H, W = 4, 78, 8, 16
    x_curr = torch.zeros(B_tot, C, H, W)
    targets = torch.zeros(B_tot, 1, C, H, W)
    targets[:, 0, Z500_IDX] = G_ACCEL * 2.0  # 2.0 gpm diff
    targets[:, 0, T850_IDX] = 1.5            # 1.5 K diff
    targets[:, 0, Q700_IDX] = 0.004          # 4.0 g/kg diff

    class DictDataset(torch.utils.data.Dataset):
        def __len__(self):
            return B_tot

        def __getitem__(self, idx):
            return {
                "input": torch.zeros(156, H, W),
                "target_residual": torch.zeros(C, H, W),
                "x_curr": x_curr[idx],
                "targets": targets[idx],
            }

    loader = DataLoader(DictDataset(), batch_size=2)
    lat_w = np.ones(H, dtype=np.float32)
    stats = {
        "mean": np.zeros(C, dtype=np.float32),
        "std": np.ones(C, dtype=np.float32),
        "residual_std": np.ones(C, dtype=np.float32),
        "high_std": np.ones(C, dtype=np.float32),
        "lat_weights": lat_w,
        "latitudes": np.linspace(-80, 80, H, dtype=np.float32),
    }
    loss_fn = LatitudeWeightedMSELoss(torch.from_numpy(lat_w))
    metrics = evaluate_validation(
        model=ZeroModel(),
        val_loader=loader,
        rollout_loader=None,
        loss_fn=loss_fn,
        stats=stats,
        condition="C0",
        k_c=16,
        c2_matrix=None,
        device=torch.device("cpu"),
    )

    assert math.isclose(metrics["val_z500_rmse_1step"], 2.0, rel_tol=1e-4)
    assert math.isclose(metrics["val_t850_rmse_1step"], 1.5, rel_tol=1e-4)
    assert math.isclose(metrics["val_q700_rmse_1step"], 4.0, rel_tol=1e-4)
