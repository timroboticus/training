"""Compares two networks in exams of `--exam`, try by try: the same arena, level and seed.

    python -m training.gpu.practice.compare EXAM.json [MORE.json ...] --old agility --new terrain

For each arena and level: how many each passed with where the share likely is (Wilson's 95 % range),
and the seeds that only the new one or only the old one passed. Of the tries that only one of them
passed, the last column says where the new one's share likely is: wholly above 50 %, it is better.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from robots_gym.scenarios import likely_range


def share(passed: int, of: int) -> str:
    low, high = likely_range(passed, of) if of else (0.0, 1.0)
    return f"{passed:3}/{of:<3} {100 * low:3.0f}-{100 * high:3.0f} %"


def pairs(tries: list[dict], old: str, new: str) -> dict[tuple, list[tuple[int, bool, bool]]]:
    """For each arena and level, the seeds that both tried: seed, old passed, new passed."""
    by: dict[str, dict[tuple, bool]] = {old: {}, new: {}}
    for t in tries:
        if t["network"] in by:
            by[t["network"]][t["arena"], t["level"], t["seed"]] = t["passed"]
    found = defaultdict(list)
    for key in sorted(by[old].keys() & by[new].keys(), key=str):
        found[key[:2]].append((key[2], by[old][key], by[new][key]))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("exams", nargs="+", type=Path)
    parser.add_argument("--old", required=True)
    parser.add_argument("--new", required=True)
    parser.add_argument("--seeds", action="store_true", help="list the seeds won and lost")
    args = parser.parse_args()
    tries = [t for file in args.exams for t in json.loads(file.read_text())["tries"]]
    found = pairs(tries, args.old, args.new)
    if not found:
        raise SystemExit(f"no try that both {args.old} and {args.new} made")
    print(f"{'':20}{args.old:>20}{args.new:>20}   won lost   of those, {args.new}")
    total = [0, 0, 0, 0, 0]
    for (arena, level), rows in found.items():
        won = [seed for seed, a, b in rows if b and not a]
        lost = [seed for seed, a, b in rows if a and not b]
        counts = [len(rows), sum(a for _, a, _ in rows), sum(b for _, _, b in rows)]
        total = [x + y for x, y in zip(total, [*counts, len(won), len(lost)], strict=True)]
        print(
            f"{arena:13}{level:<7}{share(counts[1], counts[0]):>20}"
            f"{share(counts[2], counts[0]):>20}   {len(won):3} {len(lost):4}   "
            f"{share(len(won), len(won) + len(lost))}"
        )
        if args.seeds:
            print(f"    won {won}\n    lost {lost}")
    n, a, b, won, lost = total
    both = share(won, won + lost)
    print(f"{'all':20}{share(a, n):>20}{share(b, n):>20}   {won:3} {lost:4}   {both}")


if __name__ == "__main__":
    main()
