"""What a policy costs to run, so the simulated robot's computer pays for it."""

from typing import Any

import torch
from stable_baselines3.common.policies import BasePolicy
from torch import nn


def count_macs(policy: BasePolicy) -> int:
    """Multiply-accumulates of one decision, counted in the layers that actually run."""
    total = 0

    def linear(layer: Any, inputs: Any, output: torch.Tensor) -> None:
        nonlocal total
        total += output.numel() * layer.in_features

    def convolution(layer: Any, inputs: Any, output: torch.Tensor) -> None:
        nonlocal total
        total += output.numel() * layer.weight[0].numel()

    hooks = []
    for module in policy.modules():
        if isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear))
        elif isinstance(module, nn.Conv1d | nn.Conv2d):
            hooks.append(module.register_forward_hook(convolution))
    try:
        policy.predict(policy.observation_space.sample(), deterministic=True)
    finally:
        for hook in hooks:
            hook.remove()
    return total
