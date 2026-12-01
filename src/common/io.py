"""Checkpoint save/load utilities."""

from pathlib import Path
from typing import Any, Dict, Optional


def save_checkpoint(
    path: str | Path,
    model_state: Dict[str, Any],
    optimizer_state: Optional[Dict[str, Any]] = None,
    cfg: Optional[Dict[str, Any]] = None,
    stats: Optional[Dict[str, Any]] = None,
    git_hash: Optional[str] = None,
    epoch: int = 0,
    val_loss: float = float("inf"),
) -> None:
    """Save training checkpoint including model weights, config, and dataset stats.

    Args:
        path: Path where checkpoint (.pt) will be written.
        model_state: Model state dictionary.
        optimizer_state: Optimizer state dictionary.
        cfg: Experiment configuration dict.
        stats: Normalization mean/std statistics.
        git_hash: Commit hash or version string.
        epoch: Current epoch index.
        val_loss: Validation loss at checkpoint.
    """
    import torch

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model_state_dict": model_state,
        "optimizer_state_dict": optimizer_state,
        "config": cfg,
        "stats": stats,
        "git_hash": git_hash,
        "epoch": epoch,
        "val_loss": val_loss,
    }
    torch.save(payload, p)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> Dict[str, Any]:
    """Load checkpoint dict from file."""
    import torch

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    return torch.load(p, map_location=map_location, weights_only=False)
