"""Measures how fast this computer simulates and trains."""

import argparse
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from robots_gym import RobotVectorEnv, Signals, StepResult, Task, WorldConfig
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecFrameStack

from training.config import RunConfig
from training.envs import Sb3VecEnv, numbers

RESTART_EVERY = 50


class FixedRestarts(Task):
    """Another task, but exactly 1 in `RESTART_EVERY` environments restarts per step."""

    def __init__(self, task: Task) -> None:
        self.task = task

    def bind(self, config: Any, num_envs: int) -> None:
        self.task.bind(config, num_envs)
        self.observation_size = self.task.observation_size
        self._age = np.arange(num_envs)

    def reset(self, signals: Signals, mask: np.ndarray) -> None:
        self.task.reset(signals, mask)

    def observe(self, signals: Signals) -> np.ndarray:
        return numbers(self.task.observe(signals))

    def step(self, signals: Signals, actions: np.ndarray) -> StepResult:
        result = self.task.step(signals, actions)
        self._age += 1
        restart = self._age % RESTART_EVERY == 0
        return StepResult(result.reward, np.zeros_like(restart), restart, {"restart": restart})


def simulate(envs: int, world: WorldConfig, task: Task, seconds: float = 3.0) -> str:
    """Steps per second while driving forward with random throttle and steer."""
    env = RobotVectorEnv(envs, world, task)
    env.reset(seed=0)
    shape = env.single_action_space.shape
    assert shape
    actions = np.random.default_rng(0).uniform(-1.0, 1.0, (256, envs, shape[0]))
    actions[:, :, 0] = 0.3 + 0.7 * np.abs(actions[:, :, 0])
    actions = actions.astype(np.float32)
    steps = restarts = 0
    start = time.perf_counter()
    while (elapsed := time.perf_counter() - start) < seconds:
        _, _, terminated, truncated, _ = env.step(actions[steps % len(actions)])
        steps += 1
        restarts += np.count_nonzero(terminated | truncated)
    return (
        f"{steps * envs / elapsed:7.0f} steps/s, {restarts / (steps * envs):.1%} restart per step"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, nargs="?", default=Path("configs/goal.toml"))
    parser.add_argument("--seconds", type=float, default=3.0, help="per simulation measurement")
    args = parser.parse_args()
    config = RunConfig.load(args.config)
    world = config.world_config()

    for envs in (1, 16, 64, 128, 256):
        speed = simulate(envs, world, config.make_task(), args.seconds)
        print(f"simulation, {envs:>3} envs: {speed}")
    speed = simulate(config.num_envs, world, FixedRestarts(config.make_task()), args.seconds)
    print(f"simulation, {config.num_envs:>3} envs: {speed} (fixed)")

    cards = {"cuda": torch.cuda.is_available(), "xpu": torch.xpu.is_available()}
    for device in ["cpu", *(name for name, there in cards.items() if there)]:
        run = replace(config, device=device)
        env = Sb3VecEnv(RobotVectorEnv(run.num_envs, run.world_config(), run.make_task()), 0)
        model = PPO(
            "MlpPolicy",
            VecFrameStack(env, run.frame_stack),
            policy_kwargs=run.policy,
            device=device,
            **run.ppo,
        )
        steps = 3 * run.num_envs * run.ppo.get("n_steps", 2048)
        start = time.perf_counter()
        model.learn(steps)
        print(f"training on {device:>4}:     {steps / (time.perf_counter() - start):7.0f} steps/s")


if __name__ == "__main__":
    main()
