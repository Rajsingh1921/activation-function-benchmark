# Activation Function Benchmark — Fashion-MNIST

Identical MLPs (width 128, 3, 5, 10 hidden layers) trained with plain SGD (lr=0.01, batch=64, 75 epochs, kaiming init) — **only the hidden activation changes**. For each seed every activation starts from the same weights and sees the same batch order. Results are averaged over seeds [0, 1, 2]. "Converged" means validation accuracy ≥ 85%.

## Headline numbers

- **ReLU family (ReLU, Leaky ReLU, ELU) reached 85% in 92.1%–95.6% fewer epochs than sigmoid** (depths where sigmoid converged: 3, 5).
  - 3 layers: sigmoid 31.0 epochs vs ReLU family 2.4 → 92.1% faster (12.7× fewer epochs; 94.6% measured in SGD steps).
  - 5 layers: sigmoid 53.0 epochs vs ReLU family 2.3 → 95.6% faster (22.7× fewer epochs; 97.3% measured in SGD steps).
- Plain ReLU alone, 3 layers: 92.5% faster than sigmoid.
- Plain ReLU alone, 5 layers: 95.6% faster than sigmoid.
- **At 10 hidden layers sigmoid never converged** within 75 epochs (test accuracy 10.0% ≈ chance), while every ReLU-family net did.
- Vanishing gradients, 10 layers, at initialization: the first layer's gradient norm is **3.4e-05×** the output layer's for sigmoid vs **1.1e+00×** for ReLU (≈4.5 orders of magnitude smaller for sigmoid).

## Resume line (filled in)

> Benchmarked 7 activation functions across 3-, 5- and 10-layer networks on Fashion-MNIST; showed ReLU-family units converged 92% faster than sigmoid and diagnosed vanishing gradients via per-layer gradient norms.

The 92% figure is the most conservative depth (smallest gain), measured in epochs to 85% validation accuracy with speedup = (E_sigmoid − E_relu_family) / E_sigmoid.

## Results by depth and activation

| Depth | Activation | Test acc | Final val acc | Epochs to 85% | Steps to 85% | Train time (s) |
|---:|---|---:|---:|---:|---:|---:|
| 3 | Sigmoid | 86.67% ± 0.13% | 87.89% ± 0.28% | 31.0 ± 2.0 | 24,900 | 48 |
| 3 | Tanh | 87.78% ± 0.40% | 88.79% ± 0.37% | 2.0 ± 0.0 | 1,567 | 60 |
| 3 | ReLU | 87.66% ± 0.74% | 88.46% ± 0.62% | 2.3 ± 0.6 | 1,200 | 46 |
| 3 | Leaky ReLU | 87.86% ± 0.37% | 88.68% ± 0.17% | 2.7 ± 0.6 | 1,533 | 46 |
| 3 | ELU | 88.18% ± 0.14% | 88.60% ± 0.24% | 2.3 ± 0.6 | 1,300 | 64 |
| 3 | Swish | 88.34% ± 0.16% | 88.79% ± 0.18% | 2.7 ± 0.6 | 1,433 | 52 |
| 3 | GELU | 87.87% ± 0.18% | 88.39% ± 0.32% | 2.3 ± 0.6 | 1,233 | 59 |
| 5 | Sigmoid | 85.27% ± 0.91% | 86.49% ± 0.83% | 53.0 ± 2.0 | 44,733 | 69 |
| 5 | Tanh | 87.79% ± 0.49% | 88.30% ± 0.48% | 2.0 ± 0.0 | 1,133 | 101 |
| 5 | ReLU | 87.58% ± 0.22% | 88.20% ± 0.75% | 2.3 ± 0.6 | 1,233 | 65 |
| 5 | Leaky ReLU | 87.51% ± 0.10% | 88.27% ± 0.27% | 2.3 ± 0.6 | 1,400 | 60 |
| 5 | ELU | 88.13% ± 0.14% | 88.39% ± 0.48% | 2.3 ± 1.5 | 1,033 | 102 |
| 5 | Swish | 86.79% ± 2.47% | 86.94% ± 2.22% | 2.7 ± 1.2 | 1,400 | 76 |
| 5 | GELU | 87.84% ± 0.41% | 88.31% ± 0.17% | 2.3 ± 0.6 | 1,233 | 79 |
| 10 | Sigmoid | 10.00% ± 0.00% | 10.19% ± 0.36% | not reached | — | 114 |
| 10 | Tanh | 87.58% ± 0.11% | 88.37% ± 0.31% | 2.3 ± 0.6 | 1,067 | 295 |
| 10 | ReLU | 87.60% ± 0.15% | 88.40% ± 0.38% | 3.0 ± 1.0 | 1,467 | 195 |
| 10 | Leaky ReLU | 87.85% ± 0.12% | 88.40% ± 0.52% | 2.3 ± 0.6 | 1,400 | 143 |
| 10 | ELU | 87.54% ± 0.94% | 87.94% ± 1.48% | 2.3 ± 0.6 | 967 | 227 |
| 10 | Swish | 87.43% ± 0.34% | 87.96% ± 0.28% | 2.7 ± 1.2 | 1,367 | 165 |
| 10 | GELU | 87.43% ± 0.69% | 87.91% ± 0.38% | 2.3 ± 0.6 | 1,367 | 124 |

Train time is wall-clock with several runs sharing the CPU, so compare it within a table, not across machines.

## Convergence speed-up vs sigmoid

| Depth | Activation | Epochs (sigmoid → act) | Speed-up (epochs) | Speed-up (steps) |
|---:|---|---:|---:|---:|
| 3 | Tanh | 31.0 → 2.0 | 93.5% | 93.7% |
| 3 | ReLU | 31.0 → 2.3 | 92.5% | 95.2% |
| 3 | Leaky ReLU | 31.0 → 2.7 | 91.4% | 93.8% |
| 3 | ELU | 31.0 → 2.3 | 92.5% | 94.8% |
| 3 | Swish | 31.0 → 2.7 | 91.4% | 94.2% |
| 3 | GELU | 31.0 → 2.3 | 92.5% | 95.0% |
| 3 | **ReLU family (mean)** | 31.0 → 2.4 | 92.1% | 94.6% |
| 5 | Tanh | 53.0 → 2.0 | 96.2% | 97.5% |
| 5 | ReLU | 53.0 → 2.3 | 95.6% | 97.2% |
| 5 | Leaky ReLU | 53.0 → 2.3 | 95.6% | 96.9% |
| 5 | ELU | 53.0 → 2.3 | 95.6% | 97.7% |
| 5 | Swish | 53.0 → 2.7 | 95.0% | 96.9% |
| 5 | GELU | 53.0 → 2.3 | 95.6% | 97.2% |
| 5 | **ReLU family (mean)** | 53.0 → 2.3 | 95.6% | 97.3% |
| 10 | Tanh | — | n/a (sigmoid never converged) | n/a (sigmoid never converged) |
| 10 | ReLU | — | n/a (sigmoid never converged) | n/a (sigmoid never converged) |
| 10 | Leaky ReLU | — | n/a (sigmoid never converged) | n/a (sigmoid never converged) |
| 10 | ELU | — | n/a (sigmoid never converged) | n/a (sigmoid never converged) |
| 10 | Swish | — | n/a (sigmoid never converged) | n/a (sigmoid never converged) |
| 10 | GELU | — | n/a (sigmoid never converged) | n/a (sigmoid never converged) |
| 10 | **ReLU family (mean)** | — | n/a (sigmoid never converged) | n/a (sigmoid never converged) |

## Vanishing-gradient diagnosis

Ratio of the first (input) layer's weight-gradient norm to the output layer's, measured on the first batch (i.e. at initialization), geometric mean over seeds. Values far below 1 mean the early layers barely learn.

| Activation | 3 layers | 5 layers | 10 layers |
|---|---:|---:|---:|
| Sigmoid | 1.1e-01 | 1.2e-02 | 3.4e-05 |
| Tanh | 2.9e+00 | 3.2e+00 | 3.9e+00 |
| ReLU | 1.9e+00 | 1.5e+00 | 1.1e+00 |
| Leaky ReLU | 2.0e+00 | 1.5e+00 | 1.2e+00 |
| ELU | 2.5e+00 | 2.2e+00 | 1.9e+00 |
| Swish | 3.0e+00 | 2.9e+00 | 3.9e+00 |
| GELU | 2.7e+00 | 2.2e+00 | 2.5e+00 |

## Figures

### Per-layer gradient norm at initialization — sigmoid vs ReLU

![Per-layer gradient norm at initialization — sigmoid vs ReLU](figures/vanishing_gradients_sigmoid_vs_relu.png)

### Gradient norm per layer over training, 10 layers

![Gradient norm per layer over training, 10 layers](figures/grad_norm_heatmap_depth10.png)

### Per-layer gradient norm at initialization, all activations, 10 layers

![Per-layer gradient norm at initialization, all activations, 10 layers](figures/grad_profile_all_depth10.png)

### Validation accuracy during training

![Validation accuracy during training](figures/val_acc_curves.png)

### Training loss

![Training loss](figures/train_loss_curves.png)

### Epochs to 85% validation accuracy

![Epochs to 85% validation accuracy](figures/epochs_to_target_heatmap.png)

### Final test accuracy

![Final test accuracy](figures/test_accuracy.png)

## Which activation suits which layer

**Hidden layers — what this benchmark shows**

- 3 layers: best test accuracy **Swish** (88.34%); fastest to 85% **ReLU** (1,200 steps); sigmoid 86.67%.
- 5 layers: best test accuracy **ELU** (88.13%); fastest to 85% **ELU** (1,033 steps); sigmoid 85.27%.
- 10 layers: best test accuracy **Leaky ReLU** (87.85%); fastest to 85% **ELU** (967 steps); sigmoid 10.00%.

- **Default to the ReLU family** (ReLU, Leaky ReLU, ELU) or its smooth cousins (Swish/SiLU, GELU). Their derivative is ≈1 for positive inputs, so the backward signal does not shrink layer by layer and convergence speed is roughly independent of depth.
- **Avoid sigmoid in hidden layers.** Its derivative is at most 0.25, so a gradient passing through *n* sigmoid layers is scaled by ≤0.25ⁿ; its outputs are also not zero-centred. That is the vanishing gradient visible in the plots above, and it gets worse with depth.
- **Tanh** is zero-centred with a maximum slope of 1, so it trains far better than sigmoid. It is a reasonable choice for shallow nets and the standard choice inside RNN/LSTM gates and cells, but it still saturates for large inputs.
- **Leaky ReLU / ELU** keep a non-zero gradient for negative inputs, which avoids "dead" ReLU units when learning rates are high or inputs are poorly scaled.

**Output layer — choose by task, not by trainability**

| Task | Output activation | Loss |
|---|---|---|
| Multi-class, one label (Fashion-MNIST) | Softmax | Cross-entropy (PyTorch `CrossEntropyLoss` applies log-softmax to raw logits) |
| Binary or multi-label | Sigmoid (one per label) | Binary cross-entropy (`BCEWithLogitsLoss`) |
| Regression | Linear (identity) | MSE / Huber |
| Positive-valued regression | Softplus or exp | MSE / Poisson NLL |

In this benchmark the output layer is linear and softmax is folded into the loss. That is numerically more stable than an explicit softmax followed by log.
