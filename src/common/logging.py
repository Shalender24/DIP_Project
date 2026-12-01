"""Logging utilities supporting console, file, TensorBoard, and Weights & Biases."""

import logging
from pathlib import Path
from typing import Any, Dict


def setup_logger(name: str = "dip_project", log_dir: str | Path | None = None) -> logging.Logger:
    """Configure console and optional file logging.

    Args:
        name: Logger name.
        log_dir: Directory where log file should be saved.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        if log_dir is not None:
            path = Path(log_dir)
            path.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(path / "run.log", encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger


class MetricLogger:
    """Wrapper for TensorBoard and Weights & Biases metric tracking."""

    def __init__(self, backend: str | None = None, log_dir: str = "results/logs", cfg: Dict[str, Any] | None = None):
        self.backend = backend
        self.tb_writer = None
        self.wandb_run = None

        if backend == "tensorboard":
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.tb_writer = SummaryWriter(log_dir=log_dir)
            except ImportError:
                print("TensorBoard not available; metrics logging disabled.")
        elif backend == "wandb":
            try:
                import wandb

                self.wandb_run = wandb.init(project="dip-weather-gnn", config=cfg)
            except ImportError:
                print("WandB not available; metrics logging disabled.")

    def log_metrics(self, metrics: Dict[str, float], step: int) -> None:
        """Log scalar metrics at given step/epoch."""
        if self.tb_writer:
            for k, v in metrics.items():
                self.tb_writer.add_scalar(k, v, step)
        if self.wandb_run:
            self.wandb_run.log(metrics, step=step)

    def close(self) -> None:
        """Close loggers."""
        if self.tb_writer:
            self.tb_writer.close()
        if self.wandb_run:
            self.wandb_run.finish()
