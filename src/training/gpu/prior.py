"""A motion prior (Peng et al., "AMP", 2021): a small network that tells the robot's movements from
recorded ones, and pays the robot for movements that it takes for recorded.

A practice gives it pairs of moments that follow each other, as rows of whatever it measures of the
body. The recorded pairs are measured the same way, from recordings fitted to the robot.
"""

from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import torch

HIDDEN = (512, 256)
KEPT = 400_000
"""Pairs of the robot's own that it remembers."""
PENALTY = 5.0
"""On the gradient at recorded pairs, which keeps the judge from growing ever sharper."""


def clips(folder: Path, host: mj.MjModel, fps: int, kinds: list[str] | None = None) -> list[Any]:
    """Recordings fitted to the robot, each as (name, qpos, qvel), at `fps` moments a second.
    Files are `.npz` with `fps` and `qpos` (the trunk's place and turn, then every joint)."""
    found = []
    for file in sorted(folder.glob("*.npz")):
        data = np.load(file, allow_pickle=True)
        if kinds and str(data["kind"]) not in kinds:
            continue
        every = round(float(data["fps"]) / fps)
        if every < 1 or abs(float(data["fps"]) / every - fps) > 0.5:
            continue
        qpos = np.zeros((len(data["qpos"][::every]), host.nq))
        qpos[:] = host.qpos0
        width = data["qpos"].shape[1]
        qpos[:, :width] = data["qpos"][::every]
        qvel = np.zeros((len(qpos), host.nv))
        for i in range(len(qpos) - 1):
            mj.mj_differentiatePos(host, qvel[i], 1 / fps, qpos[i], qpos[i + 1])
        qvel[-1] = qvel[-2]
        found.append((file.stem, qpos, qvel))
    return found


class Prior:
    """`recorded` are pairs of rows, the earlier moment first: clips × 2 × width."""

    def __init__(self, recorded: torch.Tensor, rate: float = 1e-4) -> None:
        self.recorded = recorded.flatten(1)
        device, width = recorded.device, self.recorded.shape[1]
        self.mean = self.recorded.mean(0)
        self.spread = self.recorded.std(0).clamp(min=0.05)
        layers: list[torch.nn.Module] = []
        for a, b in zip((width, *HIDDEN), HIDDEN, strict=False):
            layers += [torch.nn.Linear(a, b), torch.nn.ReLU()]
        self.judge = torch.nn.Sequential(*layers, torch.nn.Linear(HIDDEN[-1], 1)).to(device)
        self.adam = torch.optim.Adam(self.judge.parameters(), rate, weight_decay=1e-4)
        self.own = torch.zeros(KEPT, width, device=device)
        self.count = 0

    def _scaled(self, pairs: torch.Tensor) -> torch.Tensor:
        return (pairs - self.mean) / self.spread

    def pay(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        """From 0 for a pair that it knows as the robot's own to 1 for one that looks recorded. It
        remembers the pair."""
        pairs = torch.cat([before, after], 1).nan_to_num()
        some = pairs[torch.rand(len(pairs), device=pairs.device) < 0.25]
        at = (self.count + torch.arange(len(some), device=pairs.device)) % KEPT
        self.own[at] = some
        self.count += len(some)
        with torch.no_grad():
            score = self.judge(self._scaled(pairs))[:, 0]
        return (1 - 0.25 * (score - 1).square()).clamp(min=0)

    def learn(self, rounds: int = 4, size: int = 4096) -> dict[str, float]:
        """Recorded pairs should score 1 and the robot's own -1 (least squares)."""
        have = min(self.count, KEPT)
        if have < size:
            return {}
        device = self.own.device
        real = fake = torch.zeros((), device=device)
        for _ in range(rounds):
            theirs = self.recorded[torch.randint(0, len(self.recorded), (size,), device=device)]
            ours = self.own[torch.randint(0, have, (size,), device=device)]
            theirs = self._scaled(theirs).requires_grad_(True)
            real, fake = self.judge(theirs), self.judge(self._scaled(ours))
            slope = torch.autograd.grad(real.sum(), theirs, create_graph=True)[0]
            loss = (real - 1).square().mean() + (fake + 1).square().mean()
            loss = loss + PENALTY * slope.square().sum(1).mean()
            self.adam.zero_grad()
            loss.backward()
            self.adam.step()
        return {"/prior recorded": float(real.mean()), "/prior own": float(fake.mean())}
