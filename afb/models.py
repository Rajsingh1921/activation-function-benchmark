"""Network builder and the 7 activation functions under test.

Every network is an MLP whose only varying component is the hidden-layer
activation. Activation modules have no parameters and draw no random numbers,
so for a given seed every activation starts from *identical* weights.
"""
from __future__ import annotations

from functools import partial

import torch.nn as nn

ACTIVATIONS: dict[str, type[nn.Module] | partial] = {
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "leaky_relu": partial(nn.LeakyReLU, negative_slope=0.01),
    "elu": nn.ELU,
    "swish": nn.SiLU,  # Swish with beta=1 (a.k.a. SiLU)
    "gelu": nn.GELU,
}

# Units counted as "ReLU family" for the headline convergence comparison.
RELU_FAMILY = ("relu", "leaky_relu", "elu")


INIT_SCHEMES = ("kaiming", "xavier", "default")


def build_net(act_name: str, depth: int, width: int = 128, init: str = "kaiming",
              in_dim: int = 784, n_classes: int = 10) -> nn.Sequential:
    """MLP with `depth` hidden layers of `width` units.

    The output layer is linear: softmax lives inside the cross-entropy loss,
    which is the numerically stable way to train a multi-class classifier.

    `init` is applied identically regardless of activation, so networks that
    share a seed are bit-for-bit identical at step 0:
      kaiming - He normal (fan_in, ReLU gain), zero bias
      xavier  - Glorot normal, zero bias
      default - PyTorch's built-in nn.Linear init
    """
    act = ACTIVATIONS[act_name]
    layers: list[nn.Module] = [nn.Linear(in_dim, width), act()]
    for _ in range(depth - 1):
        layers += [nn.Linear(width, width), act()]
    layers.append(nn.Linear(width, n_classes))
    net = nn.Sequential(*layers)

    if init != "default":
        for m in net.modules():
            if isinstance(m, nn.Linear):
                if init == "kaiming":
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                elif init == "xavier":
                    nn.init.xavier_normal_(m.weight)
                else:
                    raise ValueError(f"unknown init {init!r}; choose from {INIT_SCHEMES}")
                nn.init.zeros_(m.bias)
    return net


def layer_gradient_norms(model: nn.Module) -> list[float]:
    """L2 norm of each Linear layer's weight gradient, ordered input -> output."""
    return [m.weight.grad.norm().item()
            for m in model.modules()
            if isinstance(m, nn.Linear) and m.weight.grad is not None]
