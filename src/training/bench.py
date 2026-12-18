"""Measures how fast this computer simulates and trains."""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from robots_gym import RobotVectorEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecFrameStack

from training.config import RunConfig
from training.envs import Sb3VecEnv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, nargs="?", default=Path("configs/goal.toml"))
    config = RunConfig.load(parser.parse_args().config)

    for envs in (1, 16, 64, 128, 256):
        env = RobotVectorEnv(envs, config.world_config())
        env.reset(seed=0)
        actions = np.zeros((envs, 2), np.float32)
        steps, start = 0, time.perf_counter()
        while time.perf_counter() - start < 3.0:
            env.step(actions)
            steps += envs
        print(f"simulation, {envs:>3} envs: {steps / (time.perf_counter() - start):7.0f} steps/s")

    for device in ["cpu"] + ["cuda"] * torch.cuda.is_available():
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
