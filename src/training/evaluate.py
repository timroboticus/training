"""Measures a trained policy on arenas it has never seen, next to a scripted driver."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from robots_gym import RobotVectorEnv, WorldConfig

from training.config import RunConfig
from training.envs import episode_seeds
from training.policies import Driver, ScriptedDriver, TrainedPolicy


def evaluate(driver: Driver, config: RunConfig, world: WorldConfig, episodes: int) -> dict:
    """One episode in each of the fixed evaluation arenas."""
    env = RobotVectorEnv(episodes, world, config.make_task())
    observations, info = env.reset(options={"episode_seeds": list(episode_seeds(episodes))})
    running = np.ones(episodes, bool)
    seconds = np.zeros(episodes)
    hottest = np.full(episodes, -np.inf)
    slowest = np.full(episodes, np.inf)
    latency = np.zeros(episodes)
    ended: dict[str, np.ndarray] = {}
    first = True
    while running.any():
        actions = driver(observations, info["signals"], first)
        first = False
        observations, _, terminated, truncated, info = env.step(actions)
        signals = info["signals"]
        seconds += running / world.control_hz
        hottest = np.where(running, np.maximum(hottest, signals["computer_c"][:, 0]), hottest)
        slowest = np.where(running, np.minimum(slowest, signals["computer_speed"][:, 0]), slowest)
        latency = np.where(
            running, np.maximum(latency, signals["computer_latency_s"][:, 0]), latency
        )
        done = running & (terminated | truncated)
        for name, mask in info["outcome"].items():
            ended[name] = ended.get(name, np.zeros(episodes, bool)) | (mask & done)
        running &= ~done
    success = ended["success"]
    return {
        "episodes": episodes,
        **{name: float(mask.mean()) for name, mask in ended.items()},
        "median_seconds_to_goal": float(np.median(seconds[success])) if success.any() else None,
        "peak_computer_c": float(hottest.max()),
        "throttled": float((slowest < 1.0).mean()),
        "max_latency_ms": float(1000 * latency.max()),
    }


def table(results: dict[str, dict[str, Any]]) -> str:
    rows = [f"{'':<24}" + "".join(f"{name:>12}" for name in results)]
    for key in next(iter(results.values())):
        cells = []
        for result in results.values():
            value = result[key]
            percent = isinstance(value, float) and not key.startswith(("median", "peak", "max"))
            cells.append(
                "-"
                if value is None
                else f"{value:.1%}"
                if percent
                else f"{value:.1f}"
                if isinstance(value, float)
                else str(value)
            )
        rows.append(f"{key:<24}" + "".join(f"{c:>12}" for c in cells))
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--macs", type=float, help="pretend the network is this big")
    parser.add_argument("--ambient", type=float, help="air temperature, °C")
    args = parser.parse_args()

    config = RunConfig.load(args.run / "config.toml")
    macs = args.macs or json.loads((args.run / "run.json").read_text())["macs"]
    world = replace(config.world_config(), macs=macs)
    if args.ambient is not None:
        world = replace(world, ambient_c=(args.ambient, args.ambient))
    results = {
        "trained": evaluate(
            TrainedPolicy(args.run, config.frame_stack), config, world, args.episodes
        ),
        "scripted": evaluate(ScriptedDriver(), config, world, args.episodes),
    }
    print(table(results))
    if args.macs is None and args.ambient is None:
        (args.run / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
