"""Compares the exams of runs: how many robots passed, where the share likely is (Wilson's 95 %
range), and the seeds that now pass or no longer pass, the last run against the first.

    exams runs/a [runs/b ...]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def likely_range(hits: int, total: int) -> tuple[float, float]:
    """Where the share is, 95 % sure (Wilson's interval)."""
    if total == 0:
        return 0.0, 1.0
    z2 = 1.96**2
    middle = (hits + z2 / 2) / (total + z2)
    margin = (z2 * (hits * (total - hits) / total + z2 / 4)) ** 0.5 / (total + z2)
    return middle - margin, middle + margin


def passed(records: list[dict]) -> int:
    return sum(r["outcome"] == "pass" for r in records)


def compare(old: list[dict], new: list[dict]) -> dict[str, list[str]]:
    """Of the robots in both, by kind and seed: those that now pass, and no longer do."""
    before = {(r["kind"], r["seed"]): r["outcome"] == "pass" for r in old}
    both = [r for r in new if (r["kind"], r["seed"]) in before]
    found: dict[str, list[str]] = {"now passes": [], "no longer passes": []}
    for r in both:
        now = r["outcome"] == "pass"
        if now != before[r["kind"], r["seed"]]:
            found["now passes" if now else "no longer passes"].append(f"{r['kind']} {r['seed']}")
    return found


def load(run: Path) -> dict[str, dict]:
    files = sorted((run / "exams").glob("*.json"))
    return {p.stem: json.loads(p.read_text()) for p in files if p.stem != "peaks"}


def cell(records: list[dict]) -> str:
    low, high = likely_range(passed(records), len(records))
    return f"{passed(records):3}/{len(records):<3} {100 * low:3.0f}-{100 * high:3.0f} %"


def table(runs: list[Path]) -> None:
    exams = {run: load(run) for run in runs}
    names = sorted({name for found in exams.values() for name in found})
    for name in names:
        print(f"\n{name}: passed of all, and where the share likely is (95 %)")
        print(f"  {'':28}" + "".join(f"{run.name:>22}" for run in runs))
        rows: dict[str, dict[Path, list[dict]]] = defaultdict(dict)
        for run in runs:
            records = exams[run].get(name, {}).get("records", [])
            for r in records:
                rows[r["kind"]].setdefault(run, []).append(r)
            rows["all"][run] = records
        for kind, by_run in rows.items():
            cells = [cell(by_run[run]) if by_run.get(run) else "-" for run in runs]
            print(f"  {kind[:28]:28}" + "".join(f"{c:>22}" for c in cells))
        first, last = exams[runs[0]].get(name), exams[runs[-1]].get(name)
        if len(runs) > 1 and first and last:
            for title, seeds in compare(first["records"], last["records"]).items():
                print(f"  {title} in {runs[-1].name}: {len(seeds)}", *seeds[:20], sep="\n    ")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="+", type=Path)
    table(parser.parse_args().runs)


if __name__ == "__main__":
    main()
