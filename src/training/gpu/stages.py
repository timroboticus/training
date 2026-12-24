"""Says how a trained network's tries end from each kind of start of its practice: how many reach
the goal, run out of time, fall or drop the thing. It runs in plain MuJoCo on the processor, so it
can run beside a training.

    python -m training.gpu.stages runs/NAME [--robots 256] [--helped]

The practice must have `starts`, `begin(kind)` and, after each step, `ended`: for each way that a
try can end, which robots' tries just ended so. `--helped` leaves on the help that the practice
gives while it trains, to tell what the network can't do from what the help can't do either.
"""

import argparse
import json
import os
import tomllib
from pathlib import Path

os.environ["ROBOTS_PHYSICS"], os.environ["ROBOTS_SIM_DEVICE"] = "mujoco", "cpu"

import torch  # noqa: E402

from training.gpu.robots import DECISION_HZ, Network  # noqa: E402
from training.gpu.train import make_env  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="a run's folder, with config.toml and policy.bin")
    parser.add_argument("--robots", type=int, default=256)
    parser.add_argument("--start", action="append", help="only these kinds of start")
    parser.add_argument("--helped", action="store_true", help="with the practice's help")
    parser.add_argument("--level", type=float, help="difficulty, where the practice has levels")
    parser.add_argument(
        "--student",
        type=Path,
        help="a whole-body student's policy.bin, by its own senses; `run` is then its teacher's",
    )
    args = parser.parse_args()
    config = tomllib.loads((args.run / "config.toml").read_text())
    robot = json.loads((args.run / "robot.json").read_text())
    env = make_env(config, robot, num_envs=args.robots, spread=False)
    network = Network(args.student or args.run / "policy.bin", env.device)
    senses = None
    if args.student:
        from training.gpu.copy_whole import Senses  # noqa: PLC0415

        env.absolute, senses = True, Senses(env)
    if args.level is not None:
        env.level.values.fill_(args.level)
    if hasattr(env, "led"):
        env.led = 1.0 if args.helped else 0.0
    name = args.student or args.run.name
    print(f"{name}, {args.robots} robots, {'helped' if args.helped else 'alone'}")
    for kind in args.start or env.starts:
        env.begin(kind)
        obs = env.get_observations()
        first = torch.ones(args.robots, dtype=torch.bool)
        if senses:
            senses.look(first)
            senses.look(first)
        ends: dict[str, int] = {}
        for _ in range(env.max_episode_length + DECISION_HZ):
            with torch.no_grad():
                seen = senses.all() if senses else obs["policy"]
                obs, _, done, _ = env.step(network(seen))
            if senses:
                senses.look(done)
            # The first way that applies: a try that won also ran out of time.
            left = done & first
            for how in ("won", "fell", "dropped", "late"):
                ends[how] = ends.get(how, 0) + int((left & env.ended[how]).sum())
                left = left & ~env.ended[how]
            first &= ~done
        shown = ", ".join(f"{how} {100 * n / args.robots:.0f} %" for how, n in ends.items())
        print(f"{kind:<10} {shown}", flush=True)


if __name__ == "__main__":
    main()
