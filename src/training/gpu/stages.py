"""Says how a trained network's tries end from each kind of start of its practice: how many reach
the goal, run out of time, fall or drop the thing. It runs in plain MuJoCo on the processor, so it
can run beside a training.

    python -m training.gpu.stages runs/NAME [--robots 256] [--helped]

The practice must have `starts`, `begin(kind)` and, after each step, `ended`: for each way that a
try can end, which robots' tries just ended so. `--helped` leaves on the help that the practice
gives while it trains, to tell what the network can't do from what the help can't do either.
"""

import argparse
from collections import Counter
from pathlib import Path

from training.gpu.diagnose.rollout import ENDS, Pilot, on_processor, open_run, rollout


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
    on_processor()
    env = open_run(args.run, args.robots, spread=False)
    file = args.student or args.run / "policy.bin"
    pilot = Pilot(env, file, own_senses=bool(args.student), helped=args.helped)
    name = args.student or args.run.name
    print(f"{name}, {args.robots} robots, {'helped' if args.helped else 'alone'}")
    for kind in args.start or env.starts:
        ends: Counter[str] = Counter(dict.fromkeys(ENDS, 0))
        for moment in rollout(env, pilot, kind, level=args.level):
            for how, mask in moment.ends().items():
                ends[how] += int(mask.sum())
        shown = ", ".join(f"{how} {100 * n / args.robots:.0f} %" for how, n in ends.items())
        print(f"{kind:<10} {shown}", flush=True)


if __name__ == "__main__":
    main()
