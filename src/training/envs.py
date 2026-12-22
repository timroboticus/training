"""Connects robots-gym to Stable-Baselines3."""

from collections.abc import Sequence
from dataclasses import replace
from itertools import islice
from typing import Any

import numpy as np
from gymnasium import spaces
from robots_gym import RobotVectorEnv, WorldConfig
from robots_gym.scenarios import test_seeds
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import VecEnv

from training.config import RunConfig
from training.cost import count_macs


def numbers(observations: Any) -> np.ndarray:
    """Observations of a task that returns one row of numbers, the only kind trained here so far."""
    if isinstance(observations, dict):
        raise NotImplementedError("training on pictures is not supported yet")
    return observations


class Sb3VecEnv(VecEnv):
    """A `RobotVectorEnv` with the interface Stable-Baselines3 expects."""

    def __init__(self, env: RobotVectorEnv, seed: int) -> None:
        super().__init__(env.num_envs, env.single_observation_space, env.single_action_space)
        self.env = env
        self._first_seed: int | None = seed

    def reset(self) -> np.ndarray:
        seed, self._first_seed = self._first_seed, None
        return numbers(self.env.reset(seed=seed)[0])

    def step_async(self, actions: np.ndarray) -> None:
        self._pending = actions

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        observations, rewards, terminated, truncated, info = self.env.step(self._pending)
        done = terminated | truncated
        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        for i in np.flatnonzero(done):
            infos[i] = {
                "terminal_observation": info["final_obs"][i],
                "TimeLimit.truncated": bool(truncated[i]),
                "outcome": next(
                    (name for name, mask in info["outcome"].items() if mask[i]), "other"
                ),
            }
        return numbers(observations), rewards, done, infos

    def close(self) -> None:
        pass

    def get_attr(self, attr_name: str, indices: Any = None) -> list[Any]:
        return [getattr(self.env, attr_name, None)] * self.num_envs

    def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
        raise NotImplementedError

    def env_method(self, method_name: str, *args: Any, indices: Any = None, **kw: Any) -> list[Any]:
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class: Any, indices: Any = None) -> list[bool]:
        return [False] * self.num_envs


class FrameStack:
    """Keeps the last frames of every environment, newest last, like SB3's `VecFrameStack`."""

    def __init__(self, frames: int) -> None:
        self.frames = frames
        self._stack = np.zeros((0, 0), np.float32)

    def __call__(self, observations: np.ndarray, first: bool) -> np.ndarray:
        n, width = observations.shape
        if first:
            self._stack = np.zeros((n, width * self.frames), np.float32)
        self._stack = np.concatenate([self._stack[:, width:], observations], axis=1)
        return self._stack


def world_for_policy(config: RunConfig) -> WorldConfig:
    """The configured world, with the robot's computer loaded by the configured network."""
    world = config.world_config()
    probe = RobotVectorEnv(1, world, config.make_task())
    if isinstance(probe.single_observation_space, spaces.Dict):
        raise ValueError(
            f"training on pictures is not supported yet, and {type(probe.task).__name__} observes "
            "them: use a task whose `observe` returns one row of numbers per robot"
        )
    size = probe.task.observation_size * config.frame_stack
    observation_space = spaces.Box(-np.inf, np.inf, (size,), np.float32)
    policy = ActorCriticPolicy(
        observation_space, probe.single_action_space, lambda _: 0.0, **config.policy
    )
    policy.observation_space = spaces.Box(-1.0, 1.0, (size,), np.float32)
    return replace(world, macs=count_macs(policy))


def episode_seeds(count: int) -> Sequence[int]:
    """Fixed evaluation arenas: the first test seeds of `robots_gym.scenarios`, which training on
    `RobotVectorEnv(..., train_only=True)` never meets."""
    return list(islice(test_seeds(0), count))
