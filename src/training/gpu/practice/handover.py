"""Whether two student networks hand over to each other: on a flat floor all robots walk with the
first, then with the second, then with the first again, and falls are counted in each part.

    python -m training.gpu.practice.handover configs/humanoid-crouch.toml FIRST.bin SECOND.bin \\
        --robot ROBOT.json
"""

import argparse
import json
import tomllib
from pathlib import Path

import torch

from training.gpu.copy_stairs import Senses
from training.gpu.practice.crouch import top
from training.gpu.robots import DECISION_HZ, Network
from training.gpu.stairs import MOST
from training.gpu.train import make_env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--robot", type=Path, required=True)
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--seconds", type=float, default=6, help="each part")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())
    config["env"]["flat"] = 1.0
    env = make_env(config, json.loads(args.robot.read_text()), num_envs=args.robots, seed=7)
    env.get_observations()
    senses = Senses(env)
    networks = [Network(file, env.device) for file in (args.first, args.second)]
    steps = int(args.seconds * DECISION_HZ)
    with torch.no_grad():
        for part, which in enumerate((0, 1, 0, 1)):
            fell, tops = 0, []
            for step in range(steps):
                chosen = networks[which](senses.all()).clamp(-MOST, MOST)
                _, _, done, _ = env.act(chosen, torch.zeros_like(chosen))
                senses.look(done)
                fell += int(env.fell.sum())
                if step in (int(1.5 * DECISION_HZ), steps - 1):
                    tops.append(round(float(top(env.robots).mean()), 3))
            name = (args.first, args.second)[which].parent.name
            print(
                f"part {part} with {name}: {fell} of {args.robots} fell, "
                f"top after 1.5 s and at the end {tops}"
            )


if __name__ == "__main__":
    main()
