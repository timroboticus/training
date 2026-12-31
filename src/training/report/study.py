"""A study: a question that was asked before its runs, and what those runs measured.

`studies/NAME.toml` holds the part that nobody can work out afterwards:

    question = "Does a teacher help a robot of any shape learn to move?"
    expects = "students are ahead of robots that learn alone after 50 rounds"
    tests = ["T003"]            # theories of reports/theories.json that it tries, if any
    baseline = "move-alone"     # the run that the others are held against
    exam = "held-out-seen"      # the exam that decides
    runs = ["move-teacher-*"]   # besides the runs started with --study NAME

A study of several robots has a group for each, with a baseline and runs of its own:

    [groups.dozer]
    baseline = "dozer-simple"
    runs = ["dozer-learned-*"]
"""

import json
import math
import time
import tomllib
from pathlib import Path

from training.lab.exam import by_chance
from training.lab.registry import STUDIES, Lab
from training.report import checks, facts, theories

SKELETON = """question = ""
# What you expect to see, and what would speak against it.
expects = ""
# What is known beforehand and can't be measured: how the exam is taken, what the robots are.
known = ""
# Theories of reports/theories.json that it tries.
tests = []
# The run that the others are held against, and the exam that decides.
baseline = ""
exam = ""
# Runs by name or pattern, besides those started with --study {name}.
runs = []
# Or a baseline and runs for each of several robots:
# [groups.NAME]
# baseline = ""
# runs = []
"""


def new(name: str, studies: Path = STUDIES) -> Path:
    file = studies / f"{name}.toml"
    if file.exists():
        raise SystemExit(f"{file} is there already")
    studies.mkdir(exist_ok=True)
    file.write_text(SKELETON.format(name=name))
    return file


def groups(asked: dict) -> dict[str, dict]:
    """The study's groups, each with a baseline and runs of its own: one for each robot, say. A
    study without groups is one group."""
    return asked.get("groups") or {"": {k: asked.get(k) for k in ("baseline", "runs")}}


def folders(name: str, asked: dict, runs: Path) -> dict[Path, str | None]:
    """The study's runs with the baseline of each, in the order they started: those it names and
    those that name it."""
    found: dict[Path, str | None] = {}
    for group in groups(asked).values():
        baseline = group.get("baseline") or None
        for pattern in group.get("runs") or []:
            found |= {f: baseline for f in runs.glob(pattern) if f.is_dir()}
    for file in runs.glob("*/lab.json"):
        if json.loads(file.read_text()).get("study") == name:
            found.setdefault(file.parent, asked.get("baseline") or None)
    for baseline in {b for b in found.values() if b and (runs / b).is_dir()}:
        found[runs / baseline] = None
    return dict(sorted(found.items(), key=lambda f: (f[1] is not None, f[0].stat().st_mtime)))


def number(exam: dict) -> float:
    return exam["share"] if "share" in exam else exam["mean"]


def error(exam: dict) -> float | None:
    """The standard error squared of an exam's number, if it can be known."""
    if "share" in exam:
        return exam["share"] * (1 - exam["share"]) / exam["tries"]
    return None if exam["spread"] is None else exam["spread"] ** 2 / exam["tries"]


def against(base: dict, new: dict) -> dict:
    """One exam of a run beside the baseline's: how far apart, and how far chance alone reaches.
    On the tries that both had: those that got better and worse, and how likely that split is."""
    a, b = number(base), number(new)
    errors = (error(base), error(new))
    chance = None if None in errors else round(2 * math.sqrt(sum(errors)), 4)  # type: ignore[arg-type]
    found = {
        "baseline": a,
        "run": b,
        "difference": round(b - a, 4),
        "chance": chance,
        "beyond_chance": None if chance is None else abs(b - a) > chance,
        "same_tries": None,
    }
    if base.get("outcomes") and new.get("outcomes"):
        both = base["outcomes"].keys() & new["outcomes"].keys()
        won = sum(new["outcomes"][k] > base["outcomes"][k] for k in both)
        lost = sum(base["outcomes"][k] > new["outcomes"][k] for k in both)
        found |= {
            "same_tries": len(both),
            "now_passes": won,
            "no_longer_passes": lost,
            "by_chance": round(by_chance(won, lost), 3),
        }
        # Measured on the very same tries, a run is held against the baseline try by try: what
        # differs from one try to the next is then no part of chance.
        paired = "mean" in new and len(both) == base["tries"] == new["tries"] and len(both) > 1
        if paired:
            apart = facts.measure([new["outcomes"][k] - base["outcomes"][k] for k in both])
            found["chance"] = round(2 * apart["spread"] / math.sqrt(len(both)), 4)
            found["beyond_chance"] = abs(b - a) > found["chance"]
        found["try_by_try"] = paired
    return found


def across(compare: dict[str, dict], baselines: dict[str, str | None]) -> dict[str, dict]:
    """Each exam over all runs that were held against a baseline: how many came out better, worse
    or within chance, and the differences run by run and as each baseline's runs spread."""
    found: dict[str, dict] = {}
    for run, exams in compare.items():
        for exam, held in exams.items():
            told = found.setdefault(
                exam, {"runs": 0, "better": 0, "worse": 0, "within_chance": 0, "by_baseline": {}}
            )
            told["runs"] += 1
            sure, more = held["beyond_chance"], held["difference"] > 0
            told["better" if sure and more else "worse" if sure else "within_chance"] += 1
            told["by_baseline"].setdefault(baselines[run], []).append(held["difference"])
    for told in found.values():
        every = [d for some in told["by_baseline"].values() for d in some]
        told["mean_difference"] = round(sum(every) / len(every), 4)
        means = [sum(some) / len(some) for some in told["by_baseline"].values()]
        told["baselines_better"] = sum(m > 0 for m in means)
        told["baselines"] = len(means)
        told["by_baseline"] = {
            base: {"least": min(some), "most": max(some), "runs": len(some)}
            for base, some in told["by_baseline"].items()
        }
    return found


def is_seed(key: str) -> bool:
    """A setting that makes a run another try of the same thing, and not another thing."""
    return key.rsplit(".", 1)[-1] == "seed"


def differ(base: dict, run: dict) -> dict[str, dict]:
    """What is not the same in a run and its baseline: settings, the commit of each module, and the
    command but for the run's own name."""

    def table(told: dict) -> dict:
        command = (told["command"] or "").replace(told["name"], "NAME") or None
        code = {f"code/{module}": commit for module, commit in (told["code"] or {}).items()}
        return (told["settings"] or {}) | code | {"command": command}

    old, new = table(base), table(run)
    if base["settings"] is None:
        # A baseline that was never trained has no settings to differ in: it is the lesson itself.
        old, new = ({"command": told["command"]} for told in (old, new))
    return {
        key: {"baseline": old.get(key), "run": new.get(key)}
        for key in sorted(old.keys() | new.keys())
        if old.get(key) != new.get(key)
    }


def arms(differs: dict[str, dict], baselines: dict[str, str | None]) -> list[list[str]]:
    """The runs that are tries of the same thing: the same baseline and the same changes to it,
    but for the seed."""
    found: dict[str, list[str]] = {}
    for run, changed in differs.items():
        same = {k: v["run"] for k, v in changed.items() if not is_seed(k)}
        found.setdefault(json.dumps([baselines[run], same], sort_keys=True), []).append(run)
    return list(found.values())


SHARED = ("settings", "packages", "machine", "code")


def shared(runs: dict[str, dict]) -> dict[str, dict]:
    """What is the same in every run that has it, said once and taken out of each run."""
    found = {}
    for key in SHARED:
        tables = [run[key] for run in runs.values() if run[key]]
        if len(tables) < 2:
            continue
        found[key] = {k: v for k, v in tables[0].items() if all(t.get(k) == v for t in tables)}
        for run in runs.values():
            if run[key]:
                run[key] = {k: v for k, v in run[key].items() if k not in found[key]}
    return found


def report(
    name: str,
    runs: Path = Path("runs"),
    lab: Lab | None = None,
    studies: Path = STUDIES,
    reports: Path = Path("reports"),
) -> dict:
    asked = tomllib.loads((studies / f"{name}.toml").read_text())
    baselines = {f.name: base for f, base in folders(name, asked, runs).items()}
    found = {run: facts.run(runs / run, lab) for run in baselines}
    compare, differs = {}, {}
    for run, baseline in baselines.items():
        if baseline in found:
            differs[run] = differ(found[baseline], found[run])
            mine, base = found[run]["exams"], found[baseline]["exams"]
            pairs = {e: (base[e], mine[e]) for e in sorted(base.keys() & mine.keys())}
            compare[run] = {e: against(a, b) for e, (a, b) in pairs.items() if a["tries"]}
    for told in found.values():
        for exam in told["exams"].values():
            exam.pop("outcomes", None)
    known = theories.load(reports)
    ended = [r for r in found.values() if r["ended"]]
    made = {
        "schema": 1,
        "kind": "study",
        "name": name,
        "made": time.strftime("%Y-%m-%d"),
        "question": asked.get("question") or None,
        "expects": asked.get("expects") or None,
        "known": asked.get("known") or None,
        "tests": {t: known[t] for t in asked.get("tests", []) if t in known},
        "baselines": baselines,
        "exam": asked.get("exam") or None,
        "runs": found,
        "differ": differs,
        "arms": arms(differs, baselines),
        "compare": compare,
        "across": across(compare, baselines),
        "hours": round(sum(r["ended"]["minutes"] for r in ended) / 60, 1) if ended else None,
    }
    made["cautions"] = checks.cautions(made, lab)
    made["same_in_every_run"] = shared(found)
    return made
