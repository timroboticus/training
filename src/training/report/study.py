"""A study: a question that was asked before its runs, and what those runs measured.

`studies/NAME.toml` holds the part that nobody can work out afterwards:

    question = "Does a teacher help a robot of any shape learn to move?"
    expects = "students are ahead of robots that learn alone after 50 rounds"
    tests = ["T003"]            # theories of reports/theories.json that it tries, if any
    baseline = "move-alone"     # the run that the others are held against
    exam = "held-out-seen"      # the exam that decides
    runs = ["move-teacher-*"]   # besides the runs started with --study NAME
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
# Theories of reports/theories.json that it tries.
tests = []
# The run that the others are held against, and the exam that decides.
baseline = ""
exam = ""
# Runs by name or pattern, besides those started with --study {name}.
runs = []
"""


def new(name: str, studies: Path = STUDIES) -> Path:
    file = studies / f"{name}.toml"
    if file.exists():
        raise SystemExit(f"{file} is there already")
    studies.mkdir(exist_ok=True)
    file.write_text(SKELETON.format(name=name))
    return file


def folders(name: str, asked: dict, runs: Path) -> list[Path]:
    """The study's runs, in the order they started: those it names and those that name it."""
    found = {f for pattern in asked.get("runs", []) for f in runs.glob(pattern) if f.is_dir()}
    for file in runs.glob("*/lab.json"):
        if json.loads(file.read_text()).get("study") == name:
            found.add(file.parent)
    found.discard(runs / asked.get("baseline", ""))
    return sorted(found, key=lambda f: (f.stat().st_mtime, f.name))


def against(base: dict, new: dict) -> dict:
    """One exam of a run beside the baseline's: how far apart, and how far chance alone reaches."""
    a, b = base["share"], new["share"]
    chance = 2 * math.sqrt(a * (1 - a) / base["tries"] + b * (1 - b) / new["tries"])
    found = {
        "baseline": a,
        "run": b,
        "difference": round(b - a, 3),
        "chance": round(chance, 3),
        "beyond_chance": abs(b - a) > chance,
        "same_tries": None,
    }
    if base.get("outcomes") and new.get("outcomes"):
        both = base["outcomes"].keys() & new["outcomes"].keys()
        won = sum(new["outcomes"][k] and not base["outcomes"][k] for k in both)
        lost = sum(base["outcomes"][k] and not new["outcomes"][k] for k in both)
        found |= {
            "same_tries": len(both),
            "now_passes": won,
            "no_longer_passes": lost,
            "by_chance": round(by_chance(won, lost), 3),
        }
    return found


def commands(runs: dict[str, dict]) -> dict[str, dict]:
    """Each run's command with NAME for its own name, as a table of one line."""
    return {
        name: {"command": (run["command"] or "").replace(name, "NAME") or None}
        for name, run in runs.items()
    }


def differ(tables: dict[str, dict]) -> dict[str, dict]:
    """The settings, commits or commands that are not the same in every run."""
    keys = sorted({k for t in tables.values() for k in t})
    found = {key: {name: t.get(key) for name, t in tables.items()} for key in keys}
    return {k: v for k, v in found.items() if len({json.dumps(x) for x in v.values()}) > 1}


def report(
    name: str,
    runs: Path = Path("runs"),
    lab: Lab | None = None,
    studies: Path = STUDIES,
    reports: Path = Path("reports"),
) -> dict:
    asked = tomllib.loads((studies / f"{name}.toml").read_text())
    baseline = asked.get("baseline") or None
    found = {f.name: facts.run(f, lab) for f in folders(name, asked, runs)}
    if baseline and (runs / baseline).is_dir():
        found = {baseline: facts.run(runs / baseline, lab)} | found
    compare = {}
    if baseline and baseline in found:
        for run, told in found.items():
            if run != baseline:
                same = found[baseline]["exams"].keys() & told["exams"].keys()
                pairs = {e: (found[baseline]["exams"][e], told["exams"][e]) for e in sorted(same)}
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
        "tests": {t: known[t] for t in asked.get("tests", []) if t in known},
        "baseline": baseline,
        "exam": asked.get("exam") or None,
        "runs": found,
        "differ": {
            "settings": differ({n: r["settings"] or {} for n, r in found.items()}),
            "code": differ({n: r["code"] or {} for n, r in found.items()}),
            "command": differ(commands(found)),
        },
        "compare": compare,
        "hours": round(sum(r["ended"]["minutes"] for r in ended) / 60, 1) if ended else None,
    }
    made["cautions"] = checks.cautions(made, lab)
    return made
