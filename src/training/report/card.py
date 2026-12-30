"""A card for each published network: what it does, how it was examined, what it came from, where
it is weakest, and how it compares with the one published before it."""

import json
import subprocess
from pathlib import Path

from training import teachers
from training.lab.registry import Lab
from training.report import facts


def tag_before() -> str | None:
    done = subprocess.run(
        ["git", "describe", "--tags", "--abbrev=0"], capture_output=True, text=True
    )
    return done.stdout.strip() or None


def published_before() -> dict[str, dict]:
    """`teachers.json` of the release before this one."""
    show = ["git", "show", f"{tag_before()}:{teachers.INDEX}"]
    done = subprocess.run(show, capture_output=True, text=True)
    return json.loads(done.stdout) if done.returncode == 0 else {}


def worst(exams: dict[str, dict], count: int = 3) -> list[dict]:
    """The kinds of try that it passes least."""
    kinds = [
        {"exam": exam, "kind": kind} | told
        for exam, found in exams.items()
        for kind, told in found.get("kinds", {}).items()
        if told.get("share") is not None
    ]
    return sorted(kinds, key=lambda k: k["share"])[:count]


def card(name: str, entry: dict, runs: Path, lab: Lab | None, before: dict | None) -> dict:
    folder, tries = runs / entry["run"], entry.get("tries")
    run = facts.run(folder, lab) if folder.is_dir() else None
    for exam in (run or {}).get("exams", {}).values():
        exam.pop("outcomes", None)
    score = entry["went well"]
    if before and before["policy"] == entry["policy"]:
        before = None
    return {
        "name": name,
        "says": entry["says"],
        "joints": entry["joints"],
        "release": entry["release"],
        "policy": entry["policy"],
        "trains_further": entry["trains further"],
        "fetch": f"go-task teachers -- {name}",
        "exam": facts.share(round(score * tries), tries) if tries else {"share": score},
        "before": {k: before[k] for k in ("went well", "run", "release")} if before else None,
        "run": run,
        "worst": worst(run["exams"]) if run else [],
    }


def cards(release: str, runs: Path, lab: Lab | None) -> dict[str, dict]:
    """A card for every network that this release publishes."""
    before = published_before()
    return {
        name: card(name, entry, runs, lab, before.get(name))
        for name, entry in teachers.loads(teachers.INDEX).items()
        if entry["release"] == release
    }
