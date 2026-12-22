"""Breeds robot designs: tries choices of parts, materials and sizes, and keeps what lasts."""

import argparse
import json
import random
import tomllib
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from robots_gym import PickRule, Signals, WorldConfig
from robots_gym._sim import SimConfig, design_choices, design_variant
from robots_gym.config import bodies_folder

from training.config import RunConfig
from training.envs import episode_seeds
from training.evaluate import evaluate
from training.policies import Driver, ScriptedDriver, TrainedPolicy

Design = tuple[int, ...]
"""Which option of each choice."""


@dataclass(frozen=True)
class Choice:
    name: str
    options: dict[str, dict[str, str]]
    """By name: what to replace in the robot file, and with what. The first changes nothing.
    Empty with `variants`."""


@dataclass(frozen=True)
class Plan:
    config: RunConfig
    choices: list[Choice]
    driver: str = "scripted"
    score: str = "goals_before_failure"
    least_success: float = 0.95
    """Share of the original robot's success that a design has to reach."""
    population: int = 8
    generations: int = 5
    episodes: int = 128
    seed: int = 0
    variants: Path | None = None
    """A file of framework's `Variants`, whose choices are used instead of text replacements."""
    text: str = field(default="", repr=False)

    @classmethod
    def load(cls, path: Path) -> "Plan":
        settings = tomllib.loads(path.read_text())
        robot = {key: settings.pop(key) for key in ("world", "task") if key in settings}
        variants = settings.pop("variants", None)
        if variants is not None:
            variants = (path.parent / variants).resolve()
            choices = [
                Choice(name, {option: {} for option in options})
                for name, options in design_choices(variants)
            ]
        else:
            choices = [
                Choice(name, {"original": {}} | options)
                for name, options in settings.pop("choices").items()
            ]
        config = RunConfig(**robot, folder=path.parent.resolve())
        driver = settings.pop("driver", cls.driver)
        if driver not in ("scripted", "pick"):
            driver = str(path.parent / driver)
        text = Path(config.world_config().robot).read_text()
        return cls(config, choices, driver, **settings, variants=variants, text=text)

    def robot(self, design: Design) -> str:
        return self.files(design)[0]

    def files(self, design: Design) -> tuple[str, str | None]:
        """The robot file, and its body if a variant changes it."""
        if self.variants is not None:
            robot = Path(self.config.world_config().robot)
            text, body = design_variant(self.variants, robot, list(design), bodies_folder())
            original = robot.with_suffix("") / "body.ron"
            unchanged = body is None or (original.exists() and body == original.read_text())
            return text, None if unchanged else body
        text = self.text
        for choice, option in zip(self.choices, design, strict=True):
            changes = list(choice.options.values())[option]
            for old, new in changes.items():
                if old not in text:
                    raise KeyError(f"choices.{choice.name}: the robot file has no `{old}`")
                text = text.replace(old, new)
        return text, None

    def label(self, design: Design) -> str:
        names = [list(c.options)[i] for c, i in zip(self.choices, design, strict=True) if i]
        return ", ".join(names) or "original"


class _Pick:
    """`PickRule` as a driver."""

    def __init__(self, config: SimConfig) -> None:
        self._rule = PickRule(config)
        self._time_s = np.zeros(0)

    def __call__(self, observations: np.ndarray, signals: Signals, first: bool) -> np.ndarray:
        time_s = signals["time_s"][:, 0]
        # The clock starts again with a new episode.
        restarted = np.full(len(time_s), True) if first else time_s < self._time_s
        self._time_s = time_s
        return self._rule(signals, restarted)


def _driver(plan: Plan, world: WorldConfig) -> tuple[Driver, WorldConfig]:
    if plan.driver == "scripted":
        return ScriptedDriver(), world
    if plan.driver == "pick":
        return _Pick(world.build()), world
    run = Path(plan.driver)
    macs = json.loads((run / "run.json").read_text())["macs"]
    trained = TrainedPolicy(run, RunConfig.load(run / "config.toml").frame_stack)
    return trained, replace(world, macs=macs)


def measure(plan: Plan, design: Design, out: Path, first_seed: int = 0) -> dict[str, Any]:
    """Raises `ValueError` for a design that can't be built."""
    # The body of an arm is in a folder beside its robot file.
    original = Path(plan.config.world_config().robot)
    file = out / f"{'-'.join(map(str, design))}.ron"
    text, body = plan.files(design)
    file.write_text(text)
    extras, link = original.with_suffix(""), file.with_suffix("")
    if body is not None:
        if not (extras / "body.ron").exists():
            raise ValueError(f"{original.name} has no body beside it to change")
        link.mkdir(exist_ok=True)
        for item in extras.iterdir():
            if item.name != "body.ron" and not (link / item.name).exists():
                (link / item.name).symlink_to(item.resolve())
        (link / "body.ron").write_text(body)
    elif extras.is_dir() and not link.exists():
        link.symlink_to(extras.resolve())
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        driver, world = _driver(plan, replace(plan.config.world_config(), robot=file))
        world.build()
        overlaps = [
            line for w in warned for line in str(w.message).splitlines() if "overlap" in line
        ]
        if overlaps:
            raise ValueError(overlaps[0])
        seeds = [first_seed + seed for seed in episode_seeds(plan.episodes)]
        result, parts = evaluate(driver, plan.config, world, plan.episodes, seeds)
    return result | {"design": plan.label(design), "file": file.name, "weakest": parts[0].name}


def breed(plan: Plan, parents: list[Design], known: set[Design], rng: random.Random) -> Design:
    """A mix of two parents with one choice changed, that nobody has tried."""
    sizes = [len(choice.options) for choice in plan.choices]
    for _ in range(1000):
        pair = [rng.choice(parents), rng.choice(parents)]
        child = [rng.choice(genes) for genes in zip(*pair, strict=True)]
        at = rng.randrange(len(sizes))
        child[at] = rng.randrange(sizes[at])
        if tuple(child) not in known:
            return tuple(child)
    raise StopIteration


def search(plan: Plan, out: Path) -> list[dict[str, Any]]:
    """The best designs first, then those that succeed too rarely. Prints every generation."""
    out.mkdir(parents=True)
    rng = random.Random(plan.seed)
    original: Design = (0,) * len(plan.choices)
    results: dict[Design, dict[str, Any]] = {original: measure(plan, original, out)}
    tried: set[Design] = {original}
    needed = plan.least_success * results[original]["success"]

    def rank(design: Design) -> tuple[bool, float]:
        result = results[design]
        good = result["success"] >= needed
        return good, result[plan.score] if good else result["success"]

    print(f"original: {_line(results[original])}", flush=True)
    for generation in range(1, plan.generations + 1):
        parents = sorted(results, key=rank, reverse=True)[: max(2, plan.population // 2)]
        for _ in range(plan.population):
            try:
                child = breed(plan, parents, tried, rng)
            except StopIteration:
                break
            tried.add(child)
            try:
                results[child] = measure(plan, child, out)
            except ValueError as error:
                print(
                    f"  can't be built: {plan.label(child)}: {str(error).strip().splitlines()[-1]}"
                )
        best = max(results, key=rank)
        print(f"generation {generation}: {_line(results[best])}", flush=True)

    ranked = [results[design] for design in sorted(results, key=rank, reverse=True)]
    # In new arenas, since the best of many has had some luck.
    best = max(results, key=rank)
    fresh = [measure(plan, design, out, first_seed=1_000_000) for design in {original: 0, best: 0}]
    (out / "designs.json").write_text(
        json.dumps({"designs": ranked, "fresh": fresh}, indent=2) + "\n"
    )
    print("\n" + table(ranked[:10]) + "\n\nIn new arenas:\n" + table(fresh))
    return ranked


def _line(result: dict[str, Any]) -> str:
    return (
        f"{result['design']}: {result['success']:.1%} success, "
        f"{result['goals_before_failure']:.0f} goals before {result['weakest']} fails"
    )


def table(results: list[dict[str, Any]]) -> str:
    rows = [f"{'success':>8}{'goals/life':>12}{'goals/charge':>14}{'hours':>8}  weakest, design"]
    for r in results:
        charge = r["goals_per_charge"]
        rows.append(
            f"{r['success']:>8.1%}{r['goals_before_failure']:>12.0f}"
            f"{'-' if charge is None else f'{charge:.0f}':>14}"
            f"{r['hours_to_first_failure']:>8.0f}  {r['weakest']} | {r['design']}"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--name", help="folder in runs/, by default the plan's name")
    args = parser.parse_args()
    out = Path("runs") / (args.name or args.plan.stem)
    if out.exists():
        parser.error(f"{out} exists; pass another --name")
    search(Plan.load(args.plan), out)


if __name__ == "__main__":
    main()
