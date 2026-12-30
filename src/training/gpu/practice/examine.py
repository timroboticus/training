"""Examines a student network in its practice on the card, on draws that the practice didn't have:
another seed, any level, with the spread of bodies and noise.

    python -m training.gpu.practice.examine configs/humanoid-crouch.toml NETWORK.bin \\
        --robot ROBOT.json
"""

import argparse
import json
import tomllib
from pathlib import Path

import torch

from training.gpu.copy_stairs import Senses
from training.gpu.robots import DECISION_HZ, Network
from training.gpu.stairs import MOST
from training.gpu.train import make_env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("network", type=Path)
    parser.add_argument("--robot", type=Path, required=True)
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--level", type=float, help="instead of any")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())
    robot = json.loads(args.robot.read_text())
    env = make_env(config, robot, num_envs=args.robots, seed=args.seed)
    env.any_height = args.level is None
    if args.level is not None:
        env.level.values.fill_(args.level)
        env.level.up = env.level.down = 0.0
    everyone = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    env._restart(everyone)
    env.robots.forward()
    student = Network(args.network, env.device)
    env.get_observations()
    senses = Senses(env)
    sums: dict[str, list[float]] = {}
    ended = fell = over = 0
    with torch.no_grad():
        for _ in range(int(args.seconds * DECISION_HZ)):
            chosen = student(senses.all()).clamp(-MOST, MOST)
            _, _, done, extras = env.act(chosen, torch.zeros_like(chosen))
            senses.look(done)
            lane = ~env._flat
            ended += int((done & lane).sum())
            fell += int((env.fell & lane).sum())
            over += int((env.over & lane).sum())
            for key, value in extras["log"].items():
                if "/reward" not in key and "/level" not in key:
                    total = sums.setdefault(key.strip("/"), [0.0, 0])
                    total[0] += float(value)
                    total[1] += 1
    falls = sums.pop("falls per minute")[0] / (args.seconds * DECISION_HZ)
    found = {
        "stations": ended,
        "over": over,
        "fell": fell,
        "falls per minute, all": round(falls, 2),
    }
    found |= {k: round(total / count, 3) for k, (total, count) in sums.items()}
    print(json.dumps(found))


if __name__ == "__main__":
    main()
