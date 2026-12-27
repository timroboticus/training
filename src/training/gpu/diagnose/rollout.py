"""A run's practice, a network that moves its robots, and the moments of their first tries."""

import inspect
import json
import os
import tomllib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from training.gpu.preflight import everyone
from training.gpu.robots import DECISION_HZ, Network
from training.gpu.train import make_env, practice

Measure = Callable[[Any], dict[str, torch.Tensor]]
"""What to keep of a practice's state, a value for each robot."""
ENDS = ("won", "fell", "dropped", "moved", "late")
"""The ways a try ends, in the order they are counted: a try that won also ran out of time."""


def on_processor() -> None:
    """Practices made from here on run in plain MuJoCo on the processor, beside a training."""
    os.environ["ROBOTS_PHYSICS"], os.environ["ROBOTS_SIM_DEVICE"] = "mujoco", "cpu"


def open_run(run: Path, robots: int, settings: dict[str, Any] | None = None, **made: Any) -> Any:
    """The practice of a run's folder (config.toml and robot.json) with so many robots. Of
    `settings`, the practice is made with those it takes when it is made, such as `physics_hz`; the
    others are set on it afterwards, such as `roam`."""
    config = tomllib.loads((run / "config.toml").read_text())
    robot = json.loads((run / "robot.json").read_text())
    settings = settings or {}
    taken = inspect.signature(practice(config["task"])[1].__init__).parameters
    made |= {k: v for k, v in settings.items() if k in taken}
    env = make_env(config, robot, num_envs=robots, **made)
    for name, value in settings.items():
        if name not in taken:
            if not hasattr(env, name):
                raise ValueError(f"the practice {config['task']} has no setting {name}")
            setattr(env, name, value)
    return env


class Pilot:
    """A network that moves a practice's robots: by what the practice tells its policy, or with
    `own_senses` a whole-body student by what the robot itself senses. `helped` leaves on the
    help that the practice gives while it trains."""

    def __init__(self, env: Any, file: Path, own_senses: bool = False, helped: bool = False):
        self.env = env
        self.network: Callable[[torch.Tensor], torch.Tensor] = Network(file, env.device)
        self.senses, self.obs = None, None
        if hasattr(env, "led"):
            env.led = 1.0 if helped else 0.0
        if own_senses:
            from training.gpu.copy_whole import Senses  # noqa: PLC0415

            env.absolute, self.senses = True, Senses(env)

    def begin(self) -> None:
        """The robots have all started anew."""
        self.after(self.env.get_observations(), everyone(self.env))

    def seen(self) -> torch.Tensor:
        assert self.obs is not None
        return self.senses.all() if self.senses else self.obs["policy"]

    def after(self, obs: Any, done: torch.Tensor) -> None:
        self.obs = obs
        if self.senses:
            self.senses.look(done)


@dataclass
class Moment:
    """One decision of every robot."""

    step: int
    first: torch.Tensor
    """The robots that were still in their first try."""
    seen: torch.Tensor
    actions: torch.Tensor
    done: torch.Tensor
    ended: dict[str, torch.Tensor]
    at: dict[str, torch.Tensor]
    """What `measure` found after the step, before the robots whose try ended started anew."""

    def ends(self) -> dict[str, torch.Tensor]:
        """The first tries that ended now, each under the first of `ENDS` that applies."""
        left, found = self.done & self.first, {}
        for how in ENDS:
            if how in self.ended:
                found[how] = left & self.ended[how]
                left = left & ~self.ended[how]
        return found


@contextmanager
def _before_restart(env: Any, hook: Callable[[], None]) -> Iterator[None]:
    """A practice starts the robots whose try ended anew inside `step`, and their last state is
    gone when it returns. So `hook` runs just before that."""
    inner = env._restart

    def restart(mask: torch.Tensor) -> None:
        hook()
        inner(mask)

    env._restart = restart
    try:
        yield
    finally:
        del env._restart


def rollout(
    env: Any,
    pilot: Pilot,
    start: str | None = None,
    measure: Measure | None = None,
    level: float | None = None,
    steps: int | None = None,
    seed: int = 5,
) -> Iterator[Moment]:
    """Every robot begins a try (at `start`, for a practice with `begin`; at `level`, where it
    has levels) and the network moves them, until each one's first try has ended or for `steps`
    decisions."""
    torch.manual_seed(seed)
    if level is not None:
        env.level.values.fill_(level)
    if start:
        env.begin(start)
    pilot.begin()
    first = everyone(env)
    measure = measure or (lambda _: {})
    found: list[dict[str, torch.Tensor]] = []
    with _before_restart(env, lambda: found.append(measure(env))):
        for step in range(steps or env.max_episode_length + DECISION_HZ):
            with torch.no_grad():
                seen = pilot.seen()
                actions = pilot.network(seen)
                obs, _, done, _ = env.step(actions)
                at = found.pop() if found else measure(env)
                pilot.after(obs, done)
            ended = getattr(env, "ended", {})
            yield Moment(step, first, seen, actions, done, ended, at)
            first = first & ~done
            if steps is None and not first.any():
                return
