"""What differs between runs and how their rewards went: the settings of `config.toml` that differ,
how `git/training.diff` differs, the last and best value of each reward term and of the level
in the learning curves, and the terms that never moved.

    report runs/a [runs/b ...]
"""

import argparse
import difflib
import json
import math
import tomllib
from collections.abc import Callable
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def flat(table: dict, prefix: str = "") -> dict[str, object]:
    found: dict[str, object] = {}
    for key, value in table.items():
        if isinstance(value, dict):
            found |= flat(value, f"{prefix}{key}.")
        else:
            found[f"{prefix}{key}"] = value
    return found


def settings(run: Path) -> dict[str, object]:
    path = run / "config.toml"
    return flat(tomllib.loads(path.read_text())) if path.exists() else {}


def config_diff(runs: list[Path]) -> list[str]:
    tables = [settings(run) for run in runs]
    keys = sorted({k for t in tables for k in t})
    return [
        f"  {key}: " + " | ".join(repr(t.get(key, "-")) for t in tables)
        for key in keys
        if len({repr(t.get(key, "-")) for t in tables}) > 1
    ]


def code_diff(first: Path, last: Path) -> list[str]:
    old, new = (run / "git" / "training.diff" for run in (first, last))
    if not old.exists() and not new.exists():
        return []
    lines = [p.read_text().splitlines() if p.exists() else [] for p in (old, new)]
    return list(difflib.unified_diff(lines[0], lines[1], str(old), str(new), lineterm="", n=1))


POINTS = 200
"""Of each curve that a run keeps."""


def is_term(tag: str) -> bool:
    """A reward term or the level, as the practices on the graphics card log them."""
    return tag.startswith("/reward ") or tag == "/level"


def curves(run: Path, kept: Callable[[str], bool] = is_term) -> dict[str, list[float]]:
    """The reward terms and the level, step by step: from the run's `curves.json`, or else from its
    learning curves."""
    if (run / "curves.json").exists():
        saved = json.loads((run / "curves.json").read_text())
        return {tag: values for tag, values in saved.items() if kept(tag)}
    if not any(run.rglob("events.out.tfevents.*")):
        return {}
    events = EventAccumulator(str(run), size_guidance={"scalars": 0})
    events.Reload()
    return {
        tag: [e.value for e in events.Scalars(tag)] for tag in events.Tags()["scalars"] if kept(tag)
    }


def thinned(run: Path) -> dict[str, list[float | None]]:
    """Every curve of a run in at most `POINTS` values, the last one among them."""
    found = {}
    for tag, values in curves(run, lambda tag: not tag.endswith("/time")).items():
        step = max(1, math.ceil(len(values) / POINTS))
        some = values[::-1][::step][::-1]
        found[tag] = [round(v, 5) if math.isfinite(v) else None for v in some]
    return found


def terms(run: Path) -> tuple[list[str], list[str]]:
    """Lines of the last and best value of each term, and the terms that never moved."""
    lines, still = [], []
    for tag, values in sorted(curves(run).items()):
        finite = [v for v in values if v is not None and math.isfinite(v)]
        if not finite:
            still.append(f"{tag} (never a number)")
            continue
        lines.append(f"  {tag[:44]:44} last {finite[-1]:10.4g}  best {max(finite):10.4g}")
        if min(finite) == max(finite):
            still.append(f"{tag} (always {finite[0]:.4g})")
    return lines, still


def report(runs: list[Path]) -> None:
    if len(runs) > 1:
        print("Settings that differ (" + " | ".join(run.name for run in runs) + "):")
        print(*config_diff(runs) or ["  none"], sep="\n")
        changed = code_diff(runs[0], runs[-1])
        print(f"Code that differs from {runs[0].name} in {runs[-1].name}: {len(changed)} lines")
        print(*changed[:200], sep="\n")
    for run in runs:
        lines, still = terms(run)
        print(f"{run.name}: reward terms and level")
        print(*lines or ["  none found"], sep="\n")
        if still:
            print("  never moved:", *still, sep="\n    ")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="+", type=Path)
    report(parser.parse_args().runs)


if __name__ == "__main__":
    main()
