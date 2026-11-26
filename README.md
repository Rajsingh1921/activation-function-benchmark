# Activation Function Benchmark (Fashion-MNIST)

**Live interactive results:** https://rajsingh1921.github.io/activation-function-benchmark/

This project trains identical MLPs that differ **only** in their hidden-layer activation. For each one it measures
convergence speed and final accuracy, and it uses per-layer gradient norms to diagnose vanishing gradients in
deep sigmoid networks.

**Activations (7):** Sigmoid, Tanh, ReLU, Leaky ReLU (0.01), ELU, Swish (SiLU), GELU
**Depths:** 3, 5 and 10 hidden layers (width 128) · **Seeds:** 0, 1, 2 · **63 training runs in total**

## Results

> Benchmarked 7 activation functions across 3-, 5- and 10-layer networks on Fashion-MNIST; showed ReLU-family
> units converged **92% faster** than sigmoid and diagnosed vanishing gradients via per-layer gradient norms.

| Depth | Sigmoid: epochs to 85% val acc | ReLU family (ReLU / Leaky ReLU / ELU): epochs | Speed-up | Sigmoid test acc | Best test acc |
|---:|---:|---:|---:|---:|---:|
| 3  | 31.0 | 2.4 | **92.1%** (12.7× fewer epochs) | 86.7% | 88.3% (Swish) |
| 5  | 53.0 | 2.3 | **95.6%** (22.7× fewer epochs) | 85.3% | 88.1% (ELU) |
| 10 | never reached in 75 epochs | 2.6 | — | **10.0% (chance)** | 87.9% (Leaky ReLU) |

All values are means over 3 seeds. The 92% on the resume line is the most conservative depth.

- **Vanishing gradients:** in the 10-layer sigmoid net, the input layer's gradient norm at initialization is
  3.4 × 10⁻⁵ times the output layer's. For ReLU the ratio is ≈1.1, a gap of about 4.5 orders of magnitude.
  The gradient norm shrinks by roughly 3× per sigmoid layer and stays that way throughout training
  (`results/figures/grad_norm_heatmap_depth10.png`). As a result the network never leaves 10% accuracy.
- **Tanh** converged as fast as the ReLU family here (2.0–2.3 epochs). The problem is specific to sigmoid:
  its slope is at most 0.25 and its outputs are not zero-centred.
- **Final accuracy** of all non-sigmoid activations is within about 1 point (87.5–88.3%) at every depth. The
  choice among them matters far less than avoiding sigmoid in hidden layers.

The full write-up is in [results/REPORT.md](results/REPORT.md), and all figures are in [results/figures/](results/figures/).

![Per-layer gradient norms at initialization, sigmoid vs ReLU](results/figures/vanishing_gradients_sigmoid_vs_relu.png)
![Validation accuracy during training](results/figures/val_acc_curves.png)

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run_benchmark.py --workers 6     # full sweep, ~20 min on an 8-core laptop CPU
python analyze.py                       # tables, figures and results/REPORT.md
tensorboard --logdir runs               # per-run curves and per-layer gradient norms
```

Useful flags:

| Flag | Purpose |
|---|---|
| `--depths 3 --seeds 0 --epochs 2` | quick smoke test |
| `--workers N` | train N runs in parallel (CPU threads are split between them) |
| `--wandb` | also log to Weights & Biases (`pip install wandb`, then `wandb login`, or set `WANDB_MODE=offline`) |
| `--init {kaiming,xavier,default}` | weight init. The same init is applied to every activation |
| `--epochs`, `--lr`, `--batch-size`, `--width`, `--target` | training settings |
| `--overwrite` | re-run combinations that already have a result file |

Each finished run is saved to `results/runs/d{depth}_{activation}_s{seed}.json`. If a sweep is interrupted,
running it again skips the runs that are already done.

## Project layout

```
afb/models.py      ACTIVATIONS, build_net(), layer_gradient_norms()
afb/data.py        Fashion-MNIST as in-memory tensors, fixed 55k/5k train/val split
afb/train.py       run_experiment(): SGD training loop, convergence + gradient tracking
afb/loggers.py     TensorBoard and Weights & Biases loggers
run_benchmark.py   the sweep over depth x activation x seed (resumable, parallel)
analyze.py         seed-averaged tables, speed-up vs sigmoid, figures, REPORT.md
results/           per-run JSON, summary.csv, speedup.csv, figures/, REPORT.md
docs/              interactive results site served by GitHub Pages
                   (rebuild its data: python docs/build_data.py . docs/data.json)
```

## Experimental design

- **Only the activation changes.** Activation modules have no parameters and draw no random numbers. For a given
  seed, every activation therefore starts from bit-identical weights and sees the same mini-batch order.
- **Optimizer:** plain SGD with lr = 0.01 and batch size 64, for 75 epochs in every run. There is no momentum,
  scheduler or normalization, because any of these would hide differences between activations.
- **Init:** Kaiming-normal (He) weights with zero biases, the same for every activation. With PyTorch's default
  `nn.Linear` init, even 10-layer ReLU nets stayed at chance accuracy for 10+ epochs, so the comparison would
  mostly measure the init. Use `--init default` to reproduce that.
- **Convergence:** the first epoch at which validation accuracy reaches 85%. Validation accuracy is also
  checked every 100 SGD steps, which gives a finer-grained "steps to 85%".
  `speedup = (T_sigmoid − T_act) / T_sigmoid × 100`.
- **Vanishing gradients:** the L2 norm of each `Linear` layer's weight gradient, recorded on the first batch of
  every epoch. Epoch 1's record is the gradient at initialization.
- **Output layer:** linear logits, with softmax inside `CrossEntropyLoss`.
- **Splits:** 55k train / 5k validation (fixed split) from the official training set. The test set is the official
  10k set.
