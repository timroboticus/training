"""Rows of observations as declared parts: each part's size and how it looks in a mirror. A practice
declares its rows once; their sizes and `mirrored` follow from that."""

from collections.abc import Callable
from typing import Any

import torch
from tensordict import TensorDict

Mirror = Callable[[torch.Tensor], torch.Tensor]
"""How the numbers of a part, in its last dimension, look in a mirror."""


def same(values: torch.Tensor) -> torch.Tensor:
    return values


def flipped(values: torch.Tensor) -> torch.Tensor:
    """Left and right swap places, as two switches under two feet."""
    return values.flip(-1)


def negated(values: torch.Tensor) -> torch.Tensor:
    return -values


def signs(device: Any, *values: float) -> Mirror:
    factors = torch.tensor(values, device=device)
    return lambda v: v * factors


def joints(robots: Any) -> Mirror:
    """One number for each joint: the other side's, with the sign that it has there."""
    return lambda v: v[..., robots.mirror] * robots.mirror_sign


def pairs(device: Any) -> Mirror:
    """Points of the left and the right foot (x right): they swap, and x turns."""
    across = torch.tensor([-1.0, 1, 1], device=device)
    return lambda v: (v.unflatten(-1, (2, 3)).flip(-2) * across).flatten(-2)


def picture(width: int) -> Mirror:
    """Rows of `width` pixels, or several such pictures: each row the other way round."""
    return lambda v: v.unflatten(-1, (-1, width)).flip(-1).flatten(-2)


class Row:
    """Named parts one after another: (name, size, mirror)."""

    def __init__(self, *parts: tuple[str, int, Mirror]) -> None:
        self.parts = parts
        self.sizes = [p[1] for p in parts]
        self.width = sum(self.sizes)

    def __add__(self, other: "Row") -> "Row":
        return Row(*self.parts, *other.parts)

    def mirrored(self, values: torch.Tensor) -> torch.Tensor:
        assert values.shape[-1] == self.width, (values.shape, self.width)
        pieces = values.split(self.sizes, -1)
        return torch.cat([p[2](v) for p, v in zip(self.parts, pieces, strict=True)], -1)

    def times(self, count: int, name: str = "frames") -> tuple[str, int, Mirror]:
        """A part of `count` of these rows, oldest first."""

        def mirror(values: torch.Tensor) -> torch.Tensor:
            return self.mirrored(values.unflatten(-1, (count, self.width))).flatten(-2)

        return name, count * self.width, mirror


class Observed:
    """What a practice declares: its `policy` and `critic` rows, and how its actions mirror."""

    def __init__(self, policy: Row, critic: Row, actions: Mirror) -> None:
        self.policy, self.critic, self.actions = policy, critic, actions


def mirrored(
    env: Any, obs: TensorDict | None, actions: torch.Tensor | None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Everything again as seen in a mirror, from `env.observed`: for rsl-rl's symmetry."""
    observed: Observed = env.observed
    if obs is not None:
        both = {
            "policy": observed.policy.mirrored(obs["policy"]),
            "critic": observed.critic.mirrored(obs["critic"]),
        }
        obs = TensorDict.cat([obs, TensorDict(both, obs.batch_size).to(obs.device)], 0)
    if actions is not None:
        actions = torch.cat([actions, observed.actions(actions)], 0)
    return obs, actions
