"""Sums up what happened to the things in exams of `--exam`, for each arena, level and network.

    python -m training.gpu.practice.carried EXAM.json [MORE.json ...] [--network whole]

Passed (every thing within reach of its mark, let go of, without a fall) with where the share likely
is (Wilson's 95 % range), then of the things themselves: how many were gripped, lifted, dropped and
ended in their places, and the middle distance from the mark at the end. Tries without anything to
carry are left out.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from robots_gym.scenarios import likely_range


def share(count: int, of: int) -> str:
    low, high = likely_range(count, of) if of else (0.0, 1.0)
    return f"{count:3}/{of:<3} {100 * low:3.0f}-{100 * high:3.0f} %"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("exams", nargs="+", type=Path)
    parser.add_argument("--network", help="only this one")
    args = parser.parse_args()
    tries = [t for file in args.exams for t in json.loads(file.read_text())["tries"]]
    groups = defaultdict(list)
    for t in tries:
        if t.get("things") and args.network in (None, t["network"]):
            groups[t["arena"], t["level"], t["network"]].append(t)
    if not groups:
        raise SystemExit("no try with a thing to carry")
    print(f"{'':46}{'passed':>18}{'fell':>18}   things: gripped lifted dropped there   off (m)")
    for (arena, level, network), rows in sorted(groups.items(), key=str):
        things = [thing for t in rows for thing in t["things"]]
        keys = ("gripped", "lifted", "dropped", "there")
        counts = [sum(thing[key] for thing in things) for key in keys]
        print(
            f"{arena:26}{level:<5}{network:15}"
            f"{share(sum(t['passed'] for t in rows), len(rows)):>18}"
            f"{share(sum(t['fell'] for t in rows), len(rows)):>18}   {len(things):6}: "
            f"{counts[0]:7} {counts[1]:6} {counts[2]:7} {counts[3]:5}   "
            f"{median(thing['off'] for thing in things):.3f}"
        )


if __name__ == "__main__":
    main()
