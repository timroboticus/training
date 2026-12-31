"""A release's report: a card for every network it publishes, and every study that has runs which
no earlier release reported."""

import json
import time
from pathlib import Path

from training.lab.registry import STUDIES, Lab
from training.report import card, study


def reported(reports: Path, release: str) -> dict[str, set[str]]:
    """The runs of each study that earlier releases reported."""
    found: dict[str, set[str]] = {}
    for file in reports.glob("v*/report.json"):
        if file.parent.name != release:
            for name, told in json.loads(file.read_text())["studies"].items():
                found.setdefault(name, set()).update(told["runs"])
    return found


def report(
    release: str,
    runs: Path = Path("runs"),
    lab: Lab | None = None,
    studies: Path = STUDIES,
    reports: Path = Path("reports"),
) -> dict:
    before, found = reported(reports, release), {}
    for file in sorted(studies.glob("*.toml")):
        told = study.report(file.stem, runs, lab, studies, reports)
        if told["runs"] and not told["runs"].keys() <= before.get(file.stem, set()):
            found[file.stem] = told
    return {
        "schema": 1,
        "kind": "release",
        "name": release,
        "made": time.strftime("%Y-%m-%d"),
        "before": card.tag_before(),
        "cards": card.cards(release, runs, lab),
        "studies": found,
    }
