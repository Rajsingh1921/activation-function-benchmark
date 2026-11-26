"""Experiment loggers: TensorBoard (default) and Weights & Biases (optional)."""
from __future__ import annotations

from pathlib import Path
from typing import Any


class TensorBoardLogger:
    def __init__(self, log_root: str | Path, act_name: str, depth: int, seed: int, config: dict):
        from torch.utils.tensorboard import SummaryWriter

        self.writer = SummaryWriter(log_dir=str(Path(log_root) / f"depth{depth}" / act_name / f"seed{seed}"))
        self.writer.add_text("config", "  \n".join(f"{k}: {v}" for k, v in config.items()))

    def log_epoch(self, epoch: int, scalars: dict[str, float], grad_norms: list[float]) -> None:
        for key, value in scalars.items():
            self.writer.add_scalar(key, value, epoch)
        for i, g in enumerate(grad_norms, start=1):
            self.writer.add_scalar(f"grad_norm/layer_{i:02d}", g, epoch)

    def close(self, summary: dict[str, Any]) -> None:
        self.writer.add_text("summary", "  \n".join(f"{k}: {v}" for k, v in summary.items()))
        self.writer.close()


class WandbLogger:
    def __init__(self, project: str, act_name: str, depth: int, seed: int, config: dict):
        import wandb  # optional dependency: pip install wandb

        self.run = wandb.init(
            project=project,
            group=f"depth-{depth}",
            name=f"{act_name}-d{depth}-s{seed}",
            job_type=act_name,
            config=config,
        )

    def log_epoch(self, epoch: int, scalars: dict[str, float], grad_norms: list[float]) -> None:
        payload = {"epoch": epoch, **scalars}
        payload.update({f"grad_norm/layer_{i:02d}": g for i, g in enumerate(grad_norms, start=1)})
        self.run.log(payload, step=epoch)

    def close(self, summary: dict[str, Any]) -> None:
        for k, v in summary.items():
            self.run.summary[k] = v
        self.run.finish()
