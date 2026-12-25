"""What every batch of robots in a simulator has in common: `Robots`, `Ducks` and `Arms`
build on it."""

from typing import Any

import torch

from training.gpu.physics import Physics


def ahead_left_up(v: torch.Tensor) -> torch.Tensor:
    """From the model's x right, y ahead, z up."""
    return torch.stack([v[..., 1], -v[..., 0], v[..., 2]], -1)


def remembered(kept: torch.Tensor, new: torch.Tensor, fresh: torch.Tensor) -> torch.Tensor:
    """The moments in `kept`, oldest first, after `new` has come; a robot in `fresh` has just
    started and remembers nothing else."""
    new = new[:, None]
    return torch.where(fresh[:, None, None], new, torch.cat([kept[:, 1:], new], 1))


class Batch:
    """Its subclass sets `physics`, `spread`, `qpos`, `qvel`, `target` (what the drives go for) and
    `_q` and `_v`, where the driven joints are in `qpos` and `qvel`."""

    physics: Physics
    spread: Any
    qpos: torch.Tensor
    qvel: torch.Tensor
    target: torch.Tensor
    _q: torch.Tensor
    _v: torch.Tensor

    def step(self) -> None:
        """One decision: the drives go for `target`, after each robot's own delay."""
        if self.spread:
            self.physics.delay.random_(0, self.spread.delay_steps + 1)
        self.physics.step()

    def forward(self) -> None:
        """Brings everything that follows from the state up to date."""
        self.physics.forward()

    def place(
        self, mask: torch.Tensor, qpos: torch.Tensor, qvel: torch.Tensor, target: torch.Tensor
    ) -> None:
        """Starts the robots in `mask` again in another state."""
        mask = mask[:, None]
        self.qpos.copy_(torch.where(mask, qpos, self.qpos))
        self.qvel.copy_(torch.where(mask, qvel, self.qvel))
        self.target.copy_(torch.where(mask, target, self.target))
        self._placed(mask, qpos)
        self.physics.restart(mask[:, 0])

    def _placed(self, mask: torch.Tensor, qpos: torch.Tensor) -> None:
        """What else a robot starts with."""

    @property
    def angles(self) -> torch.Tensor:
        return self.qpos[:, self._q]

    @property
    def speeds(self) -> torch.Tensor:
        return self.qvel[:, self._v]

    @property
    def torques(self) -> torch.Tensor:
        return self.physics.state("actuator_force")[:, : len(self._q)]

    @property
    def gyro(self) -> torch.Tensor:
        """Of a robot whose trunk moves freely."""
        return ahead_left_up(self.qvel[:, 3:6])
