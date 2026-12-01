"""Unit tests for single-step transition and autoregressive rollout engine."""

import numpy as np
import pytest
import torch

from src.models.gnn import WeatherGNN
from src.rollout import step, autoregressive_rollout, multistep_rollout_with_loss
from src.train import LatitudeWeightedMSELoss


def test_step_c0_c1_c2():
    """Verify single step() execution produces correct shapes across C0, C1, C2."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, H, W = 1, 64, 128

    x_prev = torch.randn(B, 78, H, W, device=device)
    x_curr = torch.randn(B, 78, H, W, device=device)
    res_scale = torch.ones(78, device=device) * 0.5
    high_std = torch.ones(78, device=device)

    # 1. Test C0 (in_channels=156)
    m_c0 = WeatherGNN(in_channels=156, hidden_dim=32, processor_layers=1, use_checkpointing=False).to(device)
    x_next_c0, resid_c0 = step(
        model=m_c0,
        x_prev=x_prev,
        x_curr=x_curr,
        condition="C0",
        residual_scale=res_scale,
        return_residual=True,
    )
    assert x_next_c0.shape == (B, 78, H, W)
    assert resid_c0.shape == (B, 78, H, W)
    # Check exact state transition formula
    expected_c0 = x_curr + resid_c0 * res_scale.view(1, 78, 1, 1)
    assert torch.allclose(x_next_c0, expected_c0, atol=1e-5)

    # 2. Test C1 (in_channels=468)
    m_c1 = WeatherGNN(in_channels=468, hidden_dim=32, processor_layers=1, use_checkpointing=False).to(device)
    x_next_c1 = step(
        model=m_c1,
        x_prev=x_prev,
        x_curr=x_curr,
        condition="C1",
        k_c=8,
        residual_scale=res_scale,
        high_std=high_std,
        return_residual=False,
    )
    assert x_next_c1.shape == (B, 78, H, W)

    # 3. Test C2 (in_channels=468)
    m_c2 = WeatherGNN(in_channels=468, hidden_dim=32, processor_layers=1, use_checkpointing=False).to(device)
    c2_mat = torch.randn(312, 156, device=device)
    x_next_c2 = step(
        model=m_c2,
        x_prev=x_prev,
        x_curr=x_curr,
        condition="C2",
        c2_matrix=c2_mat,
        residual_scale=res_scale,
        return_residual=False,
    )
    assert x_next_c2.shape == (B, 78, H, W)


def test_autoregressive_rollout_shapes():
    """Verify multi-step recursive rollout yields proper temporal trajectory."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, H, W = 2, 64, 128
    lead_steps = 4  # 24 hours

    model = WeatherGNN(in_channels=156, hidden_dim=32, processor_layers=1, use_checkpointing=False).to(device)
    x_prev = torch.randn(B, 78, H, W, device=device)
    x_curr = torch.randn(B, 78, H, W, device=device)
    res_scale = torch.ones(78, device=device)

    rollout = autoregressive_rollout(
        model=model,
        x_prev=x_prev,
        x_curr=x_curr,
        lead_steps=lead_steps,
        condition="C0",
        residual_scale=res_scale,
    )

    assert rollout.shape == (B, lead_steps, 78, H, W)
    assert not torch.isnan(rollout).any()
    assert not torch.isinf(rollout).any()


def test_multistep_rollout_with_loss_bptt():
    """Verify BPTT backpropagation through multi-step rollout computes gradients."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, H, W = 1, 64, 128
    n_steps = 2

    model = WeatherGNN(in_channels=156, hidden_dim=32, processor_layers=1, use_checkpointing=False).to(device)
    loss_fn = LatitudeWeightedMSELoss(torch.ones(H, device=device))

    x_prev = torch.randn(B, 78, H, W, device=device)
    x_curr = torch.randn(B, 78, H, W, device=device)
    targets = torch.randn(B, n_steps, 78, H, W, device=device)
    res_scale = torch.ones(78, device=device)

    model.train()
    total_loss, step_losses = multistep_rollout_with_loss(
        model=model,
        x_prev=x_prev,
        x_curr=x_curr,
        targets=targets,
        loss_fn=loss_fn,
        condition="C0",
        residual_scale=res_scale,
        use_checkpointing=False,
    )

    assert len(step_losses) == n_steps
    assert total_loss.requires_grad
    total_loss.backward()

    # Check gradients in model
    has_grad = False
    for p in model.parameters():
        if p.grad is not None:
            has_grad = True
            assert not torch.isnan(p.grad).any()
    assert has_grad
