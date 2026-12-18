"""Run settings, read from a TOML file."""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from robots_gym import GoalTask, WorldConfig


@dataclass(frozen=True)
class RunConfig:
    seed: int = 0
    total_steps: int = 1_000_000
    num_envs: int = 64
    frame_stack: int = 4
    device: str = "auto"
    world: dict[str, Any] = field(default_factory=dict)
    task: dict[str, Any] = field(default_factory=dict)
    policy: dict[str, Any] = field(default_factory=dict)
    ppo: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "RunConfig":
        return cls(**tomllib.loads(path.read_text()))

    def world_config(self) -> WorldConfig:
        tuples: dict[str, Any] = {
            k: tuple(v) if isinstance(v, list) else v for k, v in self.world.items()
        }
        return WorldConfig(**tuples)

    def make_task(self) -> GoalTask:
        return GoalTask(**self.task)
