"""Autoregressive multi-step rollout engine and shared step transition."""

from pathlib import Path
from typing import Dict, Any, Optional, Union, Tuple, List
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from src.common.logging import setup_logger
from src.data.inputs import build_input

logger = setup_logger("rollout")


def step(
    model: nn.Module,
    x_prev: torch.Tensor,
    x_curr: torch.Tensor,
    condition: str = "C0",
    k_c: int = 8,
    residual_scale: Optional[torch.Tensor] = None,
    high_std: Optional[torch.Tensor] = None,
    c2_matrix: Optional[torch.Tensor] = None,
    mask_type: str = "sharp",
    c2_variant: str = "C2b",
    return_residual: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Single autoregressive forecasting step shared by train, val, and rollout.

    Takes two consecutive states (t-6h, t), computes condition-specific input
    representation (recomputing frequency bands for C1 or projection for C2),
    predicts the normalized residual, and advances the state to t+6h.

    Args:
        model: WeatherGNN model.
        x_prev: State tensor at t-6h in z-score units (..., 78, 64, 128).
        x_curr: State tensor at t in z-score units (..., 78, 64, 128).
        condition: 'C0', 'C1', or 'C2'.
        k_c: Cutoff wavenumber for C1 zonal band splitting.
        residual_scale: Standard deviation of residuals for un-normalization, shape (78,).
        high_std: High-frequency band standard deviation for C1, shape (78,).
        c2_matrix: Orthogonal projection matrix for C2b, shape (312, 156).
        mask_type: 'sharp' or 'smooth' zonal FFT mask.
        c2_variant: 'C2a' or 'C2b'.
        return_residual: If True, also return predicted normalized residual.

    Returns:
        x_next: State tensor at t+6h in z-score units (..., 78, 64, 128).
        (Optional) resid: Normalized residual output of model (..., 78, 64, 128).
    """
    # 1. Build input representation according to condition
    inp = build_input(
        x_prev=x_prev,
        x_curr=x_curr,
        condition=condition,
        k_c=k_c,
        high_std=high_std,
        c2_matrix=c2_matrix,
        c2_variant=c2_variant,
        mask_type=mask_type,
    )

    # 2. Forward pass: predict normalized residual
    resid = model(inp)

    # 3. Un-normalize residual and advance state: x(t+6h) = x(t) + resid * residual_scale
    if residual_scale is not None:
        rs = residual_scale.to(dtype=resid.dtype, device=resid.device)
        target_shape = [1] * (resid.dim() - 3) + [resid.shape[-3], 1, 1]
        rs = rs.view(*target_shape)
        x_next = x_curr + resid * rs
    else:
        x_next = x_curr + resid

    if return_residual:
        return x_next, resid
    return x_next


def autoregressive_rollout(
    model: nn.Module,
    x_prev: torch.Tensor,
    x_curr: torch.Tensor,
    lead_steps: int = 20,
    condition: str = "C0",
    k_c: int = 8,
    residual_scale: Optional[torch.Tensor] = None,
    high_std: Optional[torch.Tensor] = None,
    c2_matrix: Optional[torch.Tensor] = None,
    mask_type: str = "sharp",
    c2_variant: str = "C2b",
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Perform multi-step recursive autoregressive forecast rollout.

    Stores intermediate trajectory on CPU to prevent GPU VRAM exhaustion.

    Args:
        model: Trained WeatherGNN model.
        x_prev: Initial state at t-6h (B, 78, 64, 128).
        x_curr: Initial state at t (B, 78, 64, 128).
        lead_steps: Number of recursive 6-hour steps (e.g. 20 steps = 5 days, 40 steps = 10 days).
        condition: 'C0', 'C1', or 'C2'.
        k_c: Cutoff wavenumber for C1.
        residual_scale: Normalization scale for residuals.
        high_std: Normalization scale for high frequencies in C1.
        c2_matrix: Mixing matrix for C2.
        mask_type: FFT mask type.
        c2_variant: C2 variant name.
        device: Execution device (inferred from model/tensors if None).

    Returns:
        Forecast sequence tensor of shape (B, lead_steps, 78, 64, 128) in z-score units (on CPU).
    """
    model.eval()
    predictions: List[torch.Tensor] = []

    dev = x_curr.device if device is None else device
    curr_prev = x_prev.to(dev)
    curr_curr = x_curr.to(dev)

    with torch.no_grad():
        for step_idx in range(lead_steps):
            x_next = step(
                model=model,
                x_prev=curr_prev,
                x_curr=curr_curr,
                condition=condition,
                k_c=k_c,
                residual_scale=residual_scale,
                high_std=high_std,
                c2_matrix=c2_matrix,
                mask_type=mask_type,
                c2_variant=c2_variant,
                return_residual=False,
            )
            # Store trajectory directly on CPU to prevent VRAM accumulation
            predictions.append(x_next.detach().cpu())
            curr_prev = curr_curr
            curr_curr = x_next

    # Stack along time lead dimension: (B, lead_steps, 78, 64, 128)
    return torch.stack(predictions, dim=1)


def multistep_rollout_with_loss(
    model: nn.Module,
    x_prev: torch.Tensor,
    x_curr: torch.Tensor,
    targets: torch.Tensor,
    loss_fn: nn.Module,
    condition: str = "C0",
    k_c: int = 8,
    residual_scale: Optional[torch.Tensor] = None,
    high_std: Optional[torch.Tensor] = None,
    c2_matrix: Optional[torch.Tensor] = None,
    mask_type: str = "sharp",
    c2_variant: str = "C2b",
    use_checkpointing: bool = True,
) -> Tuple[torch.Tensor, List[float]]:
    """Multi-step autoregressive rollout with backpropagation through time (BPTT).

    Used for Stage B curriculum fine-tuning (e.g., 2, 4, 8, 12 steps).
    Optionally wraps each single-step transition in gradient checkpointing
    to save VRAM on limited GPU memory.

    Args:
        model: WeatherGNN model.
        x_prev: State at t-6h (B, 78, 64, 128).
        x_curr: State at t (B, 78, 64, 128).
        targets: Target ground-truth states (B, n_steps, 78, 64, 128).
        loss_fn: Criterion computing latitude-weighted MSE between residual / state.
        condition: 'C0', 'C1', or 'C2'.
        k_c: Cutoff wavenumber.
        residual_scale: Normalization scale tensor (78,).
        high_std: C1 high band scale tensor (78,).
        c2_matrix: C2 mixing matrix.
        mask_type: Mask type.
        c2_variant: C2 variant.
        use_checkpointing: If True, uses gradient checkpointing across rollout steps.

    Returns:
        total_loss: Scalar torch.Tensor with gradients for backward pass.
        step_losses: List of float values of per-step losses.
    """
    n_steps = targets.shape[1]
    step_losses: List[float] = []
    total_loss = torch.tensor(0.0, device=x_curr.device, dtype=x_curr.dtype)

    curr_prev = x_prev
    curr_curr = x_curr

    # Broadcast residual_scale if available
    if residual_scale is not None:
        rs = residual_scale.to(dtype=x_curr.dtype, device=x_curr.device)
        rs_shape = [1] * (x_curr.dim() - 3) + [x_curr.shape[-3], 1, 1]
        rs = rs.view(*rs_shape)
        rs = torch.clamp(rs, min=1e-6)
    else:
        rs = None

    for step_idx in range(n_steps):
        target_step = targets[:, step_idx]

        # Target residual in normalized units: (target - curr_curr) / residual_scale
        if rs is not None:
            target_residual = (target_step - curr_curr) / rs
        else:
            target_residual = target_step - curr_curr

        if use_checkpointing and model.training:
            # Gradient checkpoint wrapper for step transition
            def step_fn(p, c):
                return step(
                    model=model,
                    x_prev=p,
                    x_curr=c,
                    condition=condition,
                    k_c=k_c,
                    residual_scale=residual_scale,
                    high_std=high_std,
                    c2_matrix=c2_matrix,
                    mask_type=mask_type,
                    c2_variant=c2_variant,
                    return_residual=True,
                )

            # Need tensors with requires_grad for checkpoint
            x_next, pred_residual = checkpoint(step_fn, curr_prev, curr_curr, use_reentrant=False)
        else:
            x_next, pred_residual = step(
                model=model,
                x_prev=curr_prev,
                x_curr=curr_curr,
                condition=condition,
                k_c=k_c,
                residual_scale=residual_scale,
                high_std=high_std,
                c2_matrix=c2_matrix,
                mask_type=mask_type,
                c2_variant=c2_variant,
                return_residual=True,
            )

        loss_step = loss_fn(pred_residual, target_residual)
        total_loss = total_loss + loss_step
        step_losses.append(loss_step.item())

        curr_prev = curr_curr
        curr_curr = x_next

    total_loss = total_loss / n_steps
    return total_loss, step_losses
