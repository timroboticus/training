"""Measures a trained policy on arenas it has never seen, next to a scripted driver."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from robots_gym import GoalTask, LifeMeter, PartLife, RobotVectorEnv, WorldConfig

from training.config import RunConfig
from training.envs import episode_seeds, numbers
from training.policies import Driver, ScriptedDriver, TrainedPolicy


def evaluate(
    driver: Driver,
    config: RunConfig,
    world: WorldConfig,
    episodes: int,
    seeds: Sequence[int] | None = None,
) -> tuple[dict, list[PartLife]]:
    """One episode in each of the fixed evaluation arenas, or in those of `seeds`. Also how long
    each part would last."""
    env = RobotVectorEnv(episodes, world, config.make_task())
    observations, info = env.reset(
        options={"episode_seeds": list(seeds or episode_seeds(episodes))}
    )
    running = np.ones(episodes, bool)
    seconds = np.zeros(episodes)
    hottest = np.full(episodes, -np.inf)
    slowest = np.full(episodes, np.inf)
    latency = np.zeros(episodes)
    charge = start = info["signals"]["battery_soc"][:, 0].astype(float)
    life = LifeMeter(env.sim_config, world.control_hz)
    ended: dict[str, np.ndarray] = {}
    first = True
    while running.any():
        actions = driver(numbers(observations), info["signals"], first)
        first = False
        observations, _, terminated, truncated, info = env.step(actions)
        signals = info["signals"]
        life.add(signals, running)
        seconds += running / world.control_hz
        hottest = np.where(running, np.maximum(hottest, signals["computer_c"][:, 0]), hottest)
        slowest = np.where(running, np.minimum(slowest, signals["computer_speed"][:, 0]), slowest)
        latency = np.where(
            running, np.maximum(latency, signals["computer_latency_s"][:, 0]), latency
        )
        # A new episode has a new battery, and begins in the step after the last one.
        charge = np.where(running, signals["battery_soc"][:, 0], charge)
        done = running & (terminated | truncated)
        for name, mask in info["outcome"].items():
            ended[name] = ended.get(name, np.zeros(episodes, bool)) | (mask & done)
        running &= ~done
    to_goal = {}
    if (success := ended.get("success")) is not None:
        median = float(np.median(seconds[success])) if success.any() else None
        to_goal = {"median_seconds_to_goal": median}
    parts = life.parts()
    if success is not None:
        goals, used = int(success.sum()), float((start - charge).sum())
        to_goal["goals_per_charge"] = goals / used if used > 0 else None
        to_goal["goals_before_failure"] = goals / life.hours * parts[0].hours
    results = {
        "episodes": episodes,
        **{name: float(mask.mean()) for name, mask in ended.items()},
        **to_goal,
        "peak_computer_c": float(hottest.max()),
        "throttled": float((slowest < 1.0).mean()),
        "max_latency_ms": float(1000 * latency.max()),
        "hours_to_first_failure": parts[0].hours,
        "peak_part_c": max(part.hottest_c for part in parts),
    }
    return results, parts


def no_baseline_reason(config: RunConfig, world: WorldConfig) -> str | None:
    """Why the scripted driver can't drive this run's robot and task, if it can't."""
    if not isinstance(config.make_task(), GoalTask):
        return "it only knows GoalTask"
    sensors = len(world.build().range_max_m)
    if sensors != 3:
        return f"it needs 3 range sensors (front, left, right), this robot has {sensors}"
    return None


def evaluate_run(
    run: Path, episodes: int = 200, macs: float | None = None, ambient_c: float | None = None
) -> dict[str, dict[str, Any]]:
    """Prints the results, and saves them unless `macs` or `ambient_c` changes the conditions."""
    config = RunConfig.load(run / "config.toml")
    real_macs = json.loads((run / "run.json").read_text())["macs"]
    world = replace(config.world_config(), macs=real_macs if macs is None else macs)
    if ambient_c is not None:
        world = replace(world, ambient_c=(ambient_c, ambient_c))
    trained = TrainedPolicy(run, config.frame_stack)
    measured = {"trained": evaluate(trained, config, world, episodes)}
    if reason := no_baseline_reason(config, world):
        print(f"no scripted driver to compare with: {reason}")
    else:
        measured["scripted"] = evaluate(ScriptedDriver(), config, world, episodes)
    results = {name: result for name, (result, _) in measured.items()}
    print(table(results))
    print(life_table(measured["trained"][1]))
    if macs is None and ambient_c is None:
        (run / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def table(results: dict[str, dict[str, Any]]) -> str:
    rows = [f"{'':<24}" + "".join(f"{name:>12}" for name in results)]
    for key in next(iter(results.values())):
        cells = []
        for result in results.values():
            value = result[key]
            percent = isinstance(value, float) and not key.startswith(
                ("median", "peak", "max", "hours", "goals")
            )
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


def life_table(parts: list[PartLife], rows: int = 8) -> str:
    lines = [
        "",
        f"{'weakest parts (estimates)':<36}{'hours':>12}{'broken/h':>12}{'hottest °C':>12}",
    ]
    for part in parts[:rows]:
        lines.append(
            f"{part.name:<36}{part.hours:>12.0f}{part.broken_per_hour:>12.2f}"
            f"{part.hottest_c:>12.0f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--macs", type=float, help="pretend the network is this big")
    parser.add_argument("--ambient", type=float, help="air temperature, °C")
    args = parser.parse_args()
    evaluate_run(args.run, args.episodes, args.macs, args.ambient)


if __name__ == "__main__":
    main()
