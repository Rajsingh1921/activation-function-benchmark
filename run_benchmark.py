"""Main benchmark sweep: every (depth, activation, seed) combination.

Each finished run is saved to results/runs/*.json, so an interrupted sweep
resumes where it left off. Afterwards run `python analyze.py`.

Examples:
    python run_benchmark.py                          # full sweep: 3 depths x 7 activations x 3 seeds
    python run_benchmark.py --workers 4              # run 4 trainings in parallel
    python run_benchmark.py --depths 3 --seeds 0 --epochs 2   # quick smoke test
    python run_benchmark.py --wandb                  # also log to Weights & Biases
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import torch

from afb.data import load_fashion_mnist
from afb.loggers import TensorBoardLogger, WandbLogger
from afb.models import ACTIVATIONS, INIT_SCHEMES
from afb.train import TrainConfig, run_experiment

DEPTHS = [3, 5, 10]
SEEDS = [0, 1, 2]

_DATA = None  # per-process dataset cache


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--depths", type=int, nargs="+", default=DEPTHS)
    p.add_argument("--activations", nargs="+", default=list(ACTIVATIONS), choices=list(ACTIVATIONS))
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    p.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    p.add_argument("--lr", type=float, default=TrainConfig.lr)
    p.add_argument("--width", type=int, default=TrainConfig.width)
    p.add_argument("--init", default=TrainConfig.init, choices=INIT_SCHEMES,
                   help="weight init, applied identically to every activation")
    p.add_argument("--target", type=float, default=TrainConfig.target_acc,
                   help="validation accuracy that counts as converged")
    p.add_argument("--eval-every", type=int, default=TrainConfig.eval_every,
                   help="extra val-acc check every N steps (0 = per epoch only)")
    p.add_argument("--device", default="cpu", help="cpu | mps | cuda (cpu is fastest for these small MLPs)")
    p.add_argument("--workers", type=int, default=1, help="parallel training processes")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="results", help="where per-run JSON files go")
    p.add_argument("--tb-dir", default="runs", help="TensorBoard log directory")
    p.add_argument("--no-tensorboard", action="store_true")
    p.add_argument("--wandb", action="store_true", help="also log to Weights & Biases")
    p.add_argument("--wandb-project", default="activation-function-benchmark")
    p.add_argument("--overwrite", action="store_true", help="re-run combinations that already have results")
    return p.parse_args()


def run_path(out: Path, depth: int, act: str, seed: int) -> Path:
    return out / "runs" / f"d{depth:02d}_{act}_s{seed}.json"


def _init_worker(data_dir: str, device: str, threads: int) -> None:
    global _DATA
    torch.set_num_threads(threads)
    _DATA = load_fashion_mnist(data_dir, device=device)


def _run_job(depth: int, act: str, seed: int, cfg: TrainConfig, args: argparse.Namespace) -> dict:
    config = {**asdict(cfg), "activation": act, "depth": depth, "seed": seed}
    loggers = []
    if not args.no_tensorboard:
        loggers.append(TensorBoardLogger(args.tb_dir, act, depth, seed, config))
    if args.wandb:
        loggers.append(WandbLogger(args.wandb_project, act, depth, seed, config))

    result = run_experiment(act, depth, seed, _DATA, cfg, loggers)

    path = run_path(Path(args.out), depth, act, seed)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    tmp.replace(path)  # atomic: a crash never leaves a half-written result
    return result


def _fmt(result: dict, target: float) -> str:
    ett = result["epochs_to_target"]
    ett_s = f"{ett:>2d}" if ett is not None else " -"
    flag = "  DIVERGED" if result["diverged"] else ""
    return (f"depth={result['depth']:<2d} {result['activation']:<10s} seed={result['seed']} | "
            f"val_acc={result['final_val_acc']:.4f} test_acc={result['test_acc']:.4f} | "
            f"epochs_to_{target:.0%}={ett_s} | {result['train_time_s']:.1f}s{flag}")


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                      width=args.width, init=args.init, target_acc=args.target,
                      eval_every=args.eval_every, device=args.device)
    out = Path(args.out)
    (out / "runs").mkdir(parents=True, exist_ok=True)

    jobs = [(d, a, s) for d in args.depths for a in args.activations for s in args.seeds]
    todo = [j for j in jobs if args.overwrite or not run_path(out, *j).exists()]
    print(f"{len(jobs)} runs requested, {len(jobs) - len(todo)} already done, {len(todo)} to run.")
    print(f"Config: {asdict(cfg)}  workers={args.workers}")
    if not todo:
        return

    load_fashion_mnist(args.data_dir)  # download once before any workers start
    threads = max(1, (os.cpu_count() or 1) // args.workers)
    start = time.perf_counter()

    if args.workers == 1:
        _init_worker(args.data_dir, args.device, threads)
        for i, job in enumerate(todo, 1):
            print(f"[{i:>3d}/{len(todo)}] " + _fmt(_run_job(*job, cfg, args), cfg.target_acc), flush=True)
    else:
        with ProcessPoolExecutor(args.workers, initializer=_init_worker,
                                 initargs=(args.data_dir, args.device, threads)) as pool:
            futures = [pool.submit(_run_job, *job, cfg, args) for job in todo]
            for i, fut in enumerate(as_completed(futures), 1):
                print(f"[{i:>3d}/{len(todo)}] " + _fmt(fut.result(), cfg.target_acc), flush=True)

    print(f"Done in {(time.perf_counter() - start) / 60:.1f} min. Next: python analyze.py")


if __name__ == "__main__":
    main()
