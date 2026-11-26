"""Aggregate benchmark runs into tables, figures and a markdown report.

    python analyze.py                  # reads results/runs/*.json
    python analyze.py --results results

Outputs (inside --results):
    summary.csv            per (depth, activation) means/stds over seeds
    speedup.csv            convergence speed-up of every activation vs sigmoid
    figures/*.png          learning curves, vanishing-gradient plots, heatmaps
    REPORT.md              write-up with the numbers for the resume line
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

from afb.models import ACTIVATIONS, RELU_FAMILY  # noqa: E402

# ---------------------------------------------------------------------------
# Style: fixed categorical slots (validated palette), recessive chrome.
# An activation keeps the same color in every figure.
# ---------------------------------------------------------------------------
ACT_ORDER = list(ACTIVATIONS)  # sigmoid, tanh, relu, leaky_relu, elu, swish, gelu
LABELS = {"sigmoid": "Sigmoid", "tanh": "Tanh", "relu": "ReLU", "leaky_relu": "Leaky ReLU",
          "elu": "ELU", "swish": "Swish", "gelu": "GELU"}
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
COLORS = dict(zip(ACT_ORDER, SLOTS))

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, NEUTRAL_FILL = "#e1e0d9", "#c3c2b7", "#f0efec"
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10, "text.color": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlecolor": INK, "axes.labelcolor": INK2, "axes.labelsize": 9.5,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 1.6, "lines.solid_capstyle": "round",
        "savefig.dpi": 160, "savefig.bbox": "tight",
    })


def legend_row(fig, acts, y=1.0) -> None:
    handles = [plt.Line2D([], [], color=COLORS[a], lw=2.4) for a in acts]
    fig.legend(handles, [LABELS[a] for a in acts], loc="lower left", bbox_to_anchor=(0.01, y),
               ncol=len(acts), handlelength=1.6, columnspacing=1.4)


# ---------------------------------------------------------------------------
# Loading & aggregation
# ---------------------------------------------------------------------------
def load_runs(results_dir: Path) -> tuple[pd.DataFrame, dict]:
    runs, rows = {}, []
    for f in sorted((results_dir / "runs").glob("*.json")):
        r = json.loads(f.read_text())
        runs[(r["depth"], r["activation"], r["seed"])] = r
        rows.append({
            "depth": r["depth"], "activation": r["activation"], "seed": r["seed"],
            "test_acc": r["test_acc"], "final_val_acc": r["final_val_acc"], "best_val_acc": r["best_val_acc"],
            "epochs_to_target": r["epochs_to_target"], "steps_to_target": r["steps_to_target"],
            "train_time_s": r["train_time_s"], "steps_per_epoch": r["steps_per_epoch"],
            "epochs": r["config"]["epochs"], "target": r["config"]["target_acc"], "diverged": r["diverged"],
        })
    if not rows:
        raise SystemExit(f"No runs in {results_dir / 'runs'} - run `python run_benchmark.py` first.")
    df = pd.DataFrame(rows)
    for col in ("epochs_to_target", "steps_to_target"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df, runs


def order(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["activation"] = pd.Categorical(df["activation"], ACT_ORDER, ordered=True)
    return df.sort_values(["depth", "activation"]).reset_index(drop=True)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Mean/std over seeds. Runs that never hit the target are censored at the
    epoch budget, so their 'epochs to target' is a lower bound."""
    df = df.copy()
    df["ett_cens"] = df["epochs_to_target"].fillna(df["epochs"])
    df["stt_cens"] = df["steps_to_target"].fillna(df["epochs"] * df["steps_per_epoch"])
    s = df.groupby(["depth", "activation"]).agg(
        n_seeds=("seed", "count"),
        test_acc_mean=("test_acc", "mean"), test_acc_std=("test_acc", "std"),
        val_acc_mean=("final_val_acc", "mean"), val_acc_std=("final_val_acc", "std"),
        best_val_acc_mean=("best_val_acc", "mean"),
        n_reached=("epochs_to_target", "count"),
        epochs_to_target_mean=("ett_cens", "mean"), epochs_to_target_std=("ett_cens", "std"),
        steps_to_target_mean=("stt_cens", "mean"),
        train_time_s_mean=("train_time_s", "mean"),
    ).reset_index()
    return order(s)


def compute_speedups(summary: pd.DataFrame) -> pd.DataFrame:
    """speedup = (T_sigmoid - T_act) / T_sigmoid * 100, T = epochs (or steps) to target."""
    rows = []
    for depth, grp in summary.groupby("depth"):
        g = grp.set_index("activation")
        present = set(grp.activation.astype(str))
        if "sigmoid" not in present:
            continue
        sig = g.loc["sigmoid"]
        candidates = [(a, [a]) for a in ACT_ORDER if a != "sigmoid" and a in present]
        family = [a for a in RELU_FAMILY if a in present]
        if family:
            candidates.append(("relu_family", family))
        for name, members in candidates:
            m = g.loc[members]
            e_act, s_act = m["epochs_to_target_mean"].mean(), m["steps_to_target_mean"].mean()
            row = {"depth": depth, "activation": name,
                   "sigmoid_reached": f"{int(sig.n_reached)}/{int(sig.n_seeds)}",
                   "act_reached": f"{int(m.n_reached.sum())}/{int(m.n_seeds.sum())}",
                   "sigmoid_epochs": sig.epochs_to_target_mean, "act_epochs": e_act,
                   "sigmoid_steps": sig.steps_to_target_mean, "act_steps": s_act,
                   "epoch_speedup_pct": np.nan, "step_speedup_pct": np.nan,
                   "lower_bound": bool(sig.n_reached < sig.n_seeds)}
            if sig.n_reached > 0:
                row["epoch_speedup_pct"] = (sig.epochs_to_target_mean - e_act) / sig.epochs_to_target_mean * 100
                row["step_speedup_pct"] = (sig.steps_to_target_mean - s_act) / sig.steps_to_target_mean * 100
            rows.append(row)
    return pd.DataFrame(rows)


def seeds_for(runs: dict, depth: int, act: str) -> list[int]:
    return sorted(s for (d, a, s) in runs if d == depth and a == act)


def stack(runs: dict, depth: int, act: str, key: str) -> np.ndarray:
    series = [runs[(depth, act, s)]["history"][key] for s in seeds_for(runs, depth, act)]
    n = min(len(x) for x in series)
    return np.array([x[:n] for x in series], dtype=float)


def geomean(a: np.ndarray, axis: int = 0) -> np.ndarray:
    return np.exp(np.log(np.clip(a, 1e-30, None)).mean(axis=axis))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _log_epoch_axis(ax, max_epoch: int) -> None:
    ax.set_xscale("log")
    ticks = [t for t in (0.1, 0.3, 1, 3, 10, 30) if t < max_epoch] + [max_epoch]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_xlim(0.1, max_epoch)
    ax.grid(which="minor", visible=False)


def fig_val_acc(runs, depths, acts, target, budget, path) -> None:
    fig, axes = plt.subplots(1, len(depths), figsize=(4.2 * len(depths), 3.6), sharey=True)
    for ax, depth in zip(np.atleast_1d(axes), depths):
        for act in acts:
            if not seeds_for(runs, depth, act):
                continue
            r0 = runs[(depth, act, seeds_for(runs, depth, act)[0])]
            acc = stack(runs, depth, act, "step_val_acc")
            x = np.array(r0["history"]["step_val_steps"][:acc.shape[1]]) / r0["steps_per_epoch"]
            ax.plot(x, acc.mean(0), color=COLORS[act])
        ax.axhline(target, color=INK2, lw=0.9, ls=(0, (4, 3)))
        ax.text(0.105, target + 0.012, f"{target:.0%} target", color=INK2, fontsize=8.5)
        _log_epoch_axis(ax, budget)
        ax.set_ylim(0, 0.95)
        ax.set_title(f"{depth} hidden layers")
        ax.set_xlabel("Epoch (log scale)")
    np.atleast_1d(axes)[0].set_ylabel("Validation accuracy (mean of seeds)")
    np.atleast_1d(axes)[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    legend_row(fig, acts, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def fig_train_loss(runs, depths, acts, budget, path) -> None:
    fig, axes = plt.subplots(1, len(depths), figsize=(4.2 * len(depths), 3.6), sharey=True)
    for ax, depth in zip(np.atleast_1d(axes), depths):
        for act in acts:
            if not seeds_for(runs, depth, act):
                continue
            loss = stack(runs, depth, act, "train_loss")
            ax.plot(np.arange(1, loss.shape[1] + 1), loss.mean(0), color=COLORS[act])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ticks = [1, 3, 10, 30, budget]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.grid(which="minor", visible=False)
        ax.set_title(f"{depth} hidden layers")
        ax.set_xlabel("Epoch (log scale)")
    np.atleast_1d(axes)[0].set_ylabel("Training loss (cross-entropy, log scale)")
    legend_row(fig, acts, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def fig_vanishing_sigmoid_vs_relu(runs, depths, path) -> None:
    """Pseudocode's core plot: grad norm per layer at initialization, sigmoid vs ReLU."""
    acts = [a for a in ("sigmoid", "relu") if any(seeds_for(runs, d, a) for d in depths)]
    fig, axes = plt.subplots(1, len(depths), figsize=(4.2 * len(depths), 3.6), sharey=True)
    for ax, depth in zip(np.atleast_1d(axes), depths):
        for act in acts:
            if not seeds_for(runs, depth, act):
                continue
            g = np.array([runs[(depth, act, s)]["history"]["grad_norms"][0] for s in seeds_for(runs, depth, act)])
            layers = np.arange(1, g.shape[1] + 1)
            ax.fill_between(layers, g.min(0), g.max(0), color=COLORS[act], alpha=0.15, lw=0)
            ax.plot(layers, geomean(g), color=COLORS[act], marker="o", ms=5.5,
                    mec=SURFACE, mew=1.5)
            ax.annotate(LABELS[act], (layers[0], geomean(g)[0]), xytext=(2, 9), textcoords="offset points",
                        color=INK, fontsize=9, va="bottom", ha="left")
        ax.set_yscale("log")
        ax.grid(which="minor", visible=False)
        n_layers = depth + 1
        ax.set_xticks(range(1, n_layers + 1))
        ax.set_xticklabels([str(i) if i not in (1, n_layers) else ("1\ninput" if i == 1 else f"{i}\noutput")
                            for i in range(1, n_layers + 1)])
        ax.set_title(f"{depth} hidden layers")
        ax.set_xlabel("Linear layer index")
    first = np.atleast_1d(axes)[0]
    first.set_ylabel("Weight-gradient norm at init (log scale)")
    lo, hi = first.get_ylim()
    first.set_ylim(lo, hi * 10)  # headroom so the direct labels clear the panel titles
    legend_row(fig, acts, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def fig_grad_profile_all(runs, depth, acts, path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for act in acts:
        if not seeds_for(runs, depth, act):
            continue
        g = np.array([runs[(depth, act, s)]["history"]["grad_norms"][0] for s in seeds_for(runs, depth, act)])
        layers = np.arange(1, g.shape[1] + 1)
        ax.plot(layers, geomean(g), color=COLORS[act], marker="o", ms=5, mec=SURFACE, mew=1.2)
    ax.set_yscale("log")
    ax.grid(which="minor", visible=False)
    n_layers = depth + 1
    ax.set_xticks(range(1, n_layers + 1))
    ax.set_xticklabels([str(i) if i not in (1, n_layers) else ("1\ninput" if i == 1 else f"{i}\noutput")
                        for i in range(1, n_layers + 1)])
    ax.set_xlabel("Linear layer index")
    ax.set_ylabel("Weight-gradient norm at init (log scale)")
    ax.set_title(f"Per-layer gradient norm at initialization, {depth} hidden layers")
    legend_row(fig, acts, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def fig_grad_heatmap(runs, depth, acts, path) -> None:
    """Layer x epoch gradient norms: does the gradient ever reach the early layers?"""
    acts = [a for a in acts if seeds_for(runs, depth, a)]
    mats = {a: geomean(stack3(runs, depth, a)) for a in acts}  # (epochs, layers)
    vmin = max(min(m.min() for m in mats.values()), 1e-12)
    vmax = max(m.max() for m in mats.values())
    norm = LogNorm(vmin=vmin, vmax=vmax)
    fig, axes = plt.subplots(1, len(acts), figsize=(4.6 * len(acts), 3.8), sharey=True)
    for ax, act in zip(np.atleast_1d(axes), acts):
        m = mats[act].T  # (layers, epochs)
        im = ax.imshow(m, aspect="auto", origin="lower", cmap=SEQ_BLUE, norm=norm, interpolation="nearest",
                       extent=(0.5, m.shape[1] + 0.5, 0.5, m.shape[0] + 0.5))
        ax.grid(False)
        ax.set_title(f"{LABELS[act]}, {depth} hidden layers")
        ax.set_xlabel("Epoch")
        for s in ax.spines.values():
            s.set_visible(False)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel("Linear layer (1 = input)")
    first.set_yticks(range(1, depth + 2))
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("Weight-gradient norm (log scale)", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=8)
    fig.savefig(path)
    plt.close(fig)


def stack3(runs, depth, act) -> np.ndarray:
    """(seeds, epochs, layers) gradient norms recorded at the first batch of each epoch."""
    series = [runs[(depth, act, s)]["history"]["grad_norms"] for s in seeds_for(runs, depth, act)]
    n = min(len(x) for x in series)
    return np.array([x[:n] for x in series], dtype=float)


def fig_epochs_heatmap(summary, depths, acts, budget, path) -> None:
    s = summary.set_index(["depth", "activation"])
    fig, ax = plt.subplots(figsize=(1.6 * len(depths) + 2.2, 0.48 * len(acts) + 1.4))
    norm = LogNorm(vmin=1, vmax=budget)
    for i, act in enumerate(acts):
        for j, depth in enumerate(depths):
            if (depth, act) not in s.index:
                continue
            row = s.loc[(depth, act)]
            if row.n_reached == 0:
                color, text, tc = NEUTRAL_FILL, "not reached", INK2
            else:
                v = row.epochs_to_target_mean
                color = SEQ_BLUE(norm(v))
                text = f"{v:.1f}" if row.n_reached == row.n_seeds else f"≥{v:.1f}"
                tc = "#ffffff" if norm(v) > 0.45 else INK
            ax.add_patch(plt.Rectangle((j + 0.03, i + 0.04), 0.94, 0.92, color=color, lw=0))
            ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", color=tc, fontsize=9.5)
    ax.set_xlim(0, len(depths))
    ax.set_ylim(len(acts), 0)
    ax.set_xticks(np.arange(len(depths)) + 0.5)
    ax.set_xticklabels([f"{d} layers" for d in depths])
    ax.set_yticks(np.arange(len(acts)) + 0.5)
    ax.set_yticklabels([LABELS[a] for a in acts])
    ax.xaxis.tick_top()
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"Epochs to target validation accuracy (mean of seeds; budget {budget})", pad=26)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_test_acc(summary, depths, acts, path) -> None:
    s = summary.set_index(["depth", "activation"])
    fig, axes = plt.subplots(1, len(depths), figsize=(3.6 * len(depths), 0.42 * len(acts) + 1.3), sharey=True)
    for ax, depth in zip(np.atleast_1d(axes), depths):
        present = [a for a in acts if (depth, a) in s.index]
        y = np.array([acts.index(a) for a in present])
        means = np.array([s.loc[(depth, a)].test_acc_mean for a in present])
        stds = np.nan_to_num(np.array([s.loc[(depth, a)].test_acc_std for a in present]))
        ax.barh(y, means, height=0.62, color=[COLORS[a] for a in present], lw=0)
        ax.errorbar(means, y, xerr=stds, fmt="none", ecolor=INK2, elinewidth=0.9, capsize=0)
        for yi, m in zip(y, means):
            ax.text(m + 0.02, yi, f"{m:.1%}", va="center", fontsize=8.5, color=INK)
        ax.set_xlim(0, 1.13)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{depth} hidden layers")
        ax.set_xlabel("Test accuracy (mean ± std of seeds)")
    first = np.atleast_1d(axes)[0]
    first.set_yticks(range(len(acts)))
    first.set_yticklabels([LABELS[a] for a in acts])
    first.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def pct(x: float, std: float | None = None) -> str:
    if std is None or np.isnan(std):
        return f"{x:.2%}"
    return f"{x:.2%} ± {std:.2%}"


def ett_str(row) -> str:
    if row.n_reached == 0:
        return "not reached"
    s = f"{row.epochs_to_target_mean:.1f}"
    if row.n_reached == row.n_seeds and not np.isnan(row.epochs_to_target_std):
        s += f" ± {row.epochs_to_target_std:.1f}"
    if row.n_reached < row.n_seeds:
        s = f"≥{s} ({int(row.n_reached)}/{int(row.n_seeds)} seeds)"
    return s


def stt_str(row) -> str:
    if row.n_reached == 0:
        return "—"
    s = f"{row.steps_to_target_mean:,.0f}"
    return s if row.n_reached == row.n_seeds else f"≥{s}"


def speed_str(v: float, lower: bool) -> str:
    if np.isnan(v):
        return "n/a (sigmoid never converged)"
    return f"{'≥' if lower else ''}{v:.1f}%"


def write_report(df, summary, speed, runs, depths, acts, cfg, path: Path) -> str:
    target, budget = cfg["target_acc"], cfg["epochs"]
    seeds = sorted(int(s) for s in df.seed.unique())
    L: list[str] = []
    w = L.append

    w("# Activation Function Benchmark — Fashion-MNIST\n")
    w(f"Identical MLPs (width {cfg['width']}, {', '.join(map(str, depths))} hidden layers) trained with plain SGD "
      f"(lr={cfg['lr']}, batch={cfg['batch_size']}, {budget} epochs, {cfg.get('init', 'default')} init) — "
      f"**only the hidden activation changes**. For each seed every activation starts from the same weights "
      f"and sees the same batch order. Results are averaged over seeds {seeds}. "
      f"\"Converged\" means validation accuracy ≥ {target:.0%}.\n")

    # ---- headline
    fam = speed[(speed.activation == "relu_family") & speed.epoch_speedup_pct.notna()]
    relu = speed[(speed.activation == "relu") & speed.epoch_speedup_pct.notna()]
    never = [d for d in depths
             if summary[(summary.depth == d) & (summary.activation == "sigmoid")].n_reached.sum() == 0]
    w("## Headline numbers\n")
    if len(fam):
        lo = fam.loc[fam.epoch_speedup_pct.idxmin()]
        hi = fam.loc[fam.epoch_speedup_pct.idxmax()]
        w(f"- **ReLU family ({', '.join(LABELS[a] for a in RELU_FAMILY)}) reached {target:.0%} in "
          f"{speed_str(lo.epoch_speedup_pct, lo.lower_bound)}–{speed_str(hi.epoch_speedup_pct, hi.lower_bound)} "
          f"fewer epochs than sigmoid** (depths where sigmoid converged: "
          f"{', '.join(str(int(d)) for d in fam.depth)}).")
        for _, r in fam.iterrows():
            w(f"  - {int(r.depth)} layers: sigmoid {r.sigmoid_epochs:.1f} epochs vs ReLU family {r.act_epochs:.1f} "
              f"→ {speed_str(r.epoch_speedup_pct, r.lower_bound)} faster "
              f"({r.sigmoid_epochs / r.act_epochs:.1f}× fewer epochs; {speed_str(r.step_speedup_pct, r.lower_bound)} "
              f"measured in SGD steps).")
    for _, r in relu.iterrows():
        w(f"- Plain ReLU alone, {int(r.depth)} layers: {speed_str(r.epoch_speedup_pct, r.lower_bound)} faster than sigmoid.")
    for d in never:
        sig_acc = summary[(summary.depth == d) & (summary.activation == "sigmoid")].test_acc_mean.iloc[0]
        w(f"- **At {d} hidden layers sigmoid never converged** within {budget} epochs "
          f"(test accuracy {sig_acc:.1%} ≈ chance), while every ReLU-family net did.")

    # gradient ratios
    deepest = max(depths)
    ratio = {}
    for act in acts:
        if seeds_for(runs, deepest, act):
            g = geomean(np.array([runs[(deepest, act, s)]["history"]["grad_norms"][0]
                                  for s in seeds_for(runs, deepest, act)]))
            ratio[act] = g[0] / g[-1]
    if "sigmoid" in ratio and "relu" in ratio:
        w(f"- Vanishing gradients, {deepest} layers, at initialization: the first layer's gradient norm is "
          f"**{ratio['sigmoid']:.1e}×** the output layer's for sigmoid vs **{ratio['relu']:.1e}×** for ReLU "
          f"(≈{np.log10(ratio['relu'] / ratio['sigmoid']):.1f} orders of magnitude smaller for sigmoid).")
    w("")

    # ---- resume line
    if len(fam):
        resume_pct = fam.epoch_speedup_pct.min()  # conservative: smallest gain across depths
        lb = "≥" if fam.loc[fam.epoch_speedup_pct.idxmin()].lower_bound else ""
        depth_txt = (", ".join(f"{d}-" for d in depths[:-1]) + f" and {depths[-1]}"
                     if len(depths) > 1 else str(depths[0]))
        w("## Resume line (filled in)\n")
        w(f"> Benchmarked {len(acts)} activation functions across {depth_txt}-layer networks on Fashion-MNIST; "
          f"showed ReLU-family units converged {lb}{resume_pct:.0f}% faster than sigmoid and diagnosed vanishing "
          f"gradients via per-layer gradient norms.\n")
        w(f"The {lb}{resume_pct:.0f}% figure is the most conservative depth (smallest gain), measured in epochs to "
          f"{target:.0%} validation accuracy with speedup = (E_sigmoid − E_relu_family) / E_sigmoid.\n")

    # ---- main table
    w("## Results by depth and activation\n")
    w(f"| Depth | Activation | Test acc | Final val acc | Epochs to {target:.0%} | Steps to {target:.0%} | Train time (s) |")
    w("|---:|---|---:|---:|---:|---:|---:|")
    for _, r in summary.iterrows():
        w(f"| {r.depth} | {LABELS[r.activation]} | {pct(r.test_acc_mean, r.test_acc_std)} | "
          f"{pct(r.val_acc_mean, r.val_acc_std)} | {ett_str(r)} | {stt_str(r)} | {r.train_time_s_mean:.0f} |")
    w("\nTrain time is wall-clock with several runs sharing the CPU, so compare it within a table, not across machines.\n")

    # ---- speedup table
    w("## Convergence speed-up vs sigmoid\n")
    w("| Depth | Activation | Epochs (sigmoid → act) | Speed-up (epochs) | Speed-up (steps) |")
    w("|---:|---|---:|---:|---:|")
    for _, r in speed.iterrows():
        name = "**ReLU family (mean)**" if r.activation == "relu_family" else LABELS[r.activation]
        epochs_txt = "—" if np.isnan(r.epoch_speedup_pct) else f"{r.sigmoid_epochs:.1f} → {r.act_epochs:.1f}"
        w(f"| {r.depth} | {name} | {epochs_txt} | {speed_str(r.epoch_speedup_pct, r.lower_bound)} | "
          f"{speed_str(r.step_speedup_pct, r.lower_bound)} |")
    w("")

    # ---- gradient table
    w("## Vanishing-gradient diagnosis\n")
    w("Ratio of the first (input) layer's weight-gradient norm to the output layer's, measured on the first "
      "batch (i.e. at initialization), geometric mean over seeds. Values far below 1 mean the early layers "
      "barely learn.\n")
    w("| Activation | " + " | ".join(f"{d} layers" for d in depths) + " |")
    w("|---|" + "---:|" * len(depths))
    for act in acts:
        cells = []
        for d in depths:
            if seeds_for(runs, d, act):
                g = geomean(np.array([runs[(d, act, s)]["history"]["grad_norms"][0] for s in seeds_for(runs, d, act)]))
                cells.append(f"{g[0] / g[-1]:.1e}")
            else:
                cells.append("—")
        w(f"| {LABELS[act]} | " + " | ".join(cells) + " |")
    w("")

    # ---- figures
    w("## Figures\n")
    for fname, caption in [
        ("vanishing_gradients_sigmoid_vs_relu.png", "Per-layer gradient norm at initialization — sigmoid vs ReLU"),
        (f"grad_norm_heatmap_depth{deepest}.png", f"Gradient norm per layer over training, {deepest} layers"),
        (f"grad_profile_all_depth{deepest}.png", f"Per-layer gradient norm at initialization, all activations, {deepest} layers"),
        ("val_acc_curves.png", "Validation accuracy during training"),
        ("train_loss_curves.png", "Training loss"),
        ("epochs_to_target_heatmap.png", f"Epochs to {target:.0%} validation accuracy"),
        ("test_accuracy.png", "Final test accuracy"),
    ]:
        w(f"### {caption}\n\n![{caption}](figures/{fname})\n")

    # ---- which activation for which layer
    w("## Which activation suits which layer\n")
    w("**Hidden layers — what this benchmark shows**\n")
    for d in depths:
        sd = summary[summary.depth == d]
        best = sd.loc[sd.test_acc_mean.idxmax()]
        reached = sd[sd.n_reached == sd.n_seeds]
        fastest = reached.loc[reached.steps_to_target_mean.idxmin()] if len(reached) else None
        line = f"- {d} layers: best test accuracy **{LABELS[best.activation]}** ({best.test_acc_mean:.2%})"
        if fastest is not None:
            line += f"; fastest to {target:.0%} **{LABELS[fastest.activation]}** ({fastest.steps_to_target_mean:,.0f} steps)"
        sig = sd[sd.activation == "sigmoid"].iloc[0]
        line += f"; sigmoid {sig.test_acc_mean:.2%}."
        w(line)
    w("")
    w("- **Default to the ReLU family** (ReLU, Leaky ReLU, ELU) or its smooth cousins (Swish/SiLU, GELU). "
      "Their derivative is ≈1 for positive inputs, so the backward signal does not shrink layer by layer and "
      "convergence speed is roughly independent of depth.")
    w("- **Avoid sigmoid in hidden layers.** Its derivative is at most 0.25, so a gradient passing through *n* "
      "sigmoid layers is scaled by ≤0.25ⁿ; its outputs are also not zero-centred. That is the vanishing gradient "
      "visible in the plots above, and it gets worse with depth.")
    w("- **Tanh** is zero-centred with a maximum slope of 1, so it trains far better than sigmoid. It is a "
      "reasonable choice for shallow nets and the standard choice inside RNN/LSTM gates and cells, but it still "
      "saturates for large inputs.")
    w("- **Leaky ReLU / ELU** keep a non-zero gradient for negative inputs, which avoids \"dead\" ReLU units when "
      "learning rates are high or inputs are poorly scaled.\n")
    w("**Output layer — choose by task, not by trainability**\n")
    w("| Task | Output activation | Loss |")
    w("|---|---|---|")
    w("| Multi-class, one label (Fashion-MNIST) | Softmax | Cross-entropy (PyTorch `CrossEntropyLoss` applies log-softmax to raw logits) |")
    w("| Binary or multi-label | Sigmoid (one per label) | Binary cross-entropy (`BCEWithLogitsLoss`) |")
    w("| Regression | Linear (identity) | MSE / Huber |")
    w("| Positive-valued regression | Softplus or exp | MSE / Poisson NLL |")
    w("")
    w("In this benchmark the output layer is linear and softmax is folded into the loss. That is numerically "
      "more stable than an explicit softmax followed by log.\n")

    text = "\n".join(L)
    path.write_text(text)
    return text


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results")
    args = p.parse_args()

    results = Path(args.results)
    figs = results / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    setup_style()

    df, runs = load_runs(results)
    cfg = next(iter(runs.values()))["config"]
    depths = sorted(df.depth.unique().tolist())
    acts = [a for a in ACT_ORDER if a in set(df.activation)]
    budget, target = int(df.epochs.max()), float(df.target.iloc[0])

    summary = aggregate(df)
    speed = compute_speedups(summary)
    summary.to_csv(results / "summary.csv", index=False)
    speed.to_csv(results / "speedup.csv", index=False)

    fig_vanishing_sigmoid_vs_relu(runs, depths, figs / "vanishing_gradients_sigmoid_vs_relu.png")
    fig_grad_heatmap(runs, max(depths), [a for a in ("sigmoid", "relu") if a in acts],
                     figs / f"grad_norm_heatmap_depth{max(depths)}.png")
    fig_grad_profile_all(runs, max(depths), acts, figs / f"grad_profile_all_depth{max(depths)}.png")
    fig_val_acc(runs, depths, acts, target, budget, figs / "val_acc_curves.png")
    fig_train_loss(runs, depths, acts, budget, figs / "train_loss_curves.png")
    fig_epochs_heatmap(summary, depths, acts, budget, figs / "epochs_to_target_heatmap.png")
    fig_test_acc(summary, depths, acts, figs / "test_accuracy.png")

    write_report(df, summary, speed, runs, depths, acts, cfg, results / "REPORT.md")

    # Console summary
    print(f"Loaded {len(df)} runs: depths={depths}, activations={len(acts)}, seeds={sorted(int(s) for s in df.seed.unique())}")
    show = summary[["depth", "activation", "test_acc_mean", "n_reached", "epochs_to_target_mean",
                    "steps_to_target_mean"]].copy()
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nSpeed-up vs sigmoid (ReLU family):")
    print(speed[speed.activation == "relu_family"][["depth", "sigmoid_epochs", "act_epochs",
                                                     "epoch_speedup_pct", "step_speedup_pct",
                                                     "lower_bound"]].to_string(index=False))
    print(f"\nWrote {results / 'REPORT.md'}, summary.csv, speedup.csv and figures/ ({len(list(figs.glob('*.png')))} PNGs)")


if __name__ == "__main__":
    main()
