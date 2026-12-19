"""Shows a trained policy driving, one unseen arena after another."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from robots_gym import view

from training.config import RunConfig
from training.envs import episode_seeds, numbers
from training.policies import TrainedPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()

    config = RunConfig.load(args.run / "config.toml")
    macs = json.loads((args.run / "run.json").read_text())["macs"]
    policy = TrainedPolicy(args.run, config.frame_stack)

    def decide(observations: Any, first: bool) -> np.ndarray:
        return policy(numbers(observations), {}, first)

    world = replace(config.world_config(), macs=macs)
    view(decide, world, config.make_task(), episode_seeds(args.episodes))


if __name__ == "__main__":
    main()
