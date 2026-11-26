"""One benchmark run: a single (activation, depth, seed) combination."""
from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import FashionMNIST, Split, iterate_minibatches
from .models import build_net, layer_gradient_norms


@dataclass
class TrainConfig:
    epochs: int = 75          # long enough for sigmoid at depth 5 to reach the target
    batch_size: int = 64
    lr: float = 0.01          # plain SGD, identical for every run
    width: int = 128
    init: str = "kaiming"     # same weight init for every activation
    target_acc: float = 0.85  # "converged" = first epoch with val acc >= this
    eval_every: int = 100     # also check val acc every N steps, for a finer convergence measure
    device: str = "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model: nn.Module, split: Split, batch_size: int = 5000) -> tuple[float, float]:
    """Return (accuracy, mean cross-entropy) on `split`."""
    was_training = model.training
    model.eval()
    correct, loss_sum = 0, 0.0
    for i in range(0, len(split.y), batch_size):
        xb, yb = split.x[i:i + batch_size], split.y[i:i + batch_size]
        logits = model(xb)
        loss_sum += F.cross_entropy(logits, yb, reduction="sum").item()
        correct += (logits.argmax(dim=1) == yb).sum().item()
    model.train(was_training)
    return correct / len(split.y), loss_sum / len(split.y)


def run_experiment(act_name: str, depth: int, seed: int, data: FashionMNIST,
                   cfg: TrainConfig, loggers: Sequence[Any] = ()) -> dict[str, Any]:
    set_seed(seed)
    model = build_net(act_name, depth, cfg.width, cfg.init).to(cfg.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr)
    shuffle_gen = torch.Generator().manual_seed(seed)  # same batch order for every activation

    history: dict[str, list] = {"train_loss": [], "val_acc": [], "val_loss": [],
                                "grad_norms": [], "epoch_time_s": [],
                                "step_val_steps": [], "step_val_acc": []}
    steps_per_epoch = math.ceil(len(data.train.y) / cfg.batch_size)
    step = 0
    diverged = False
    model.train()

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        loss_sum = torch.zeros((), device=cfg.device)
        n_seen = 0
        for b, (xb, yb) in enumerate(iterate_minibatches(data.train, cfg.batch_size, shuffle_gen)):
            loss = F.cross_entropy(model(xb), yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if b == 0:  # first batch of epoch; epoch 1's entry is the gradient at initialization
                history["grad_norms"].append(layer_gradient_norms(model))
            optimizer.step()
            loss_sum += loss.detach() * len(yb)
            n_seen += len(yb)
            step += 1
            if cfg.eval_every and step % cfg.eval_every == 0:
                history["step_val_steps"].append(step)
                history["step_val_acc"].append(evaluate(model, data.val)[0])

        train_loss = (loss_sum / n_seen).item()
        val_acc, val_loss = evaluate(model, data.val)
        history["train_loss"].append(train_loss)
        history["val_acc"].append(val_acc)
        history["val_loss"].append(val_loss)
        history["epoch_time_s"].append(time.perf_counter() - t0)

        for lg in loggers:
            lg.log_epoch(epoch, {"train/loss": train_loss, "val/acc": val_acc, "val/loss": val_loss},
                         history["grad_norms"][-1])

        if not math.isfinite(train_loss):
            diverged = True
            break

    epochs_to_target = next((i + 1 for i, acc in enumerate(history["val_acc"])
                             if acc >= cfg.target_acc), None)
    time_to_target = (sum(history["epoch_time_s"][:epochs_to_target])
                      if epochs_to_target is not None else None)
    steps_to_target = next((s for s, acc in zip(history["step_val_steps"], history["step_val_acc"])
                            if acc >= cfg.target_acc), None)
    test_acc, test_loss = evaluate(model, data.test)

    result = {
        "activation": act_name,
        "depth": depth,
        "seed": seed,
        "config": asdict(cfg),
        "n_params": sum(p.numel() for p in model.parameters()),
        "history": history,
        "steps_per_epoch": steps_per_epoch,
        "epochs_to_target": epochs_to_target,
        "steps_to_target": steps_to_target,
        "time_to_target_s": time_to_target,
        "final_val_acc": history["val_acc"][-1],
        "best_val_acc": max(history["val_acc"]),
        "test_acc": test_acc,
        "test_loss": test_loss,
        "train_time_s": sum(history["epoch_time_s"]),
        "diverged": diverged,
    }
    summary = {k: result[k] for k in ("epochs_to_target", "steps_to_target", "final_val_acc",
                                      "test_acc", "train_time_s")}
    for lg in loggers:
        lg.close(summary)
    return result
