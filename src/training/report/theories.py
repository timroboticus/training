"""What we think is true and have yet to show, kept from one report to the next, and what others
have published that we read: `reports/theories.json` and `reports/research.json`.

A theory is `open`, `supported`, `refuted` or `dropped`. Each change of it names the report and the
facts it rests on.
"""

import json
import time
from pathlib import Path

STATES = ("open", "supported", "refuted", "dropped")


def load(reports: Path, name: str = "theories") -> dict[str, dict]:
    file = reports / f"{name}.json"
    return json.loads(file.read_text()) if file.exists() else {}


def keep(reports: Path, name: str, found: dict) -> None:
    reports.mkdir(parents=True, exist_ok=True)
    (reports / f"{name}.json").write_text(json.dumps(found, indent=2) + "\n")


def accept(reports: Path, report: str, reasoning: dict) -> list[str]:
    """Puts a checked answer's theories and sources into the two files. Says what changed."""
    known, read, told = load(reports), load(reports, "research"), []
    for source in reasoning.get("research", []):
        entry = read.setdefault(
            source["key"],
            {k: source.get(k) for k in ("title", "authors", "year", "url", "says")}
            | {"read": time.strftime("%Y-%m-%d"), "reports": []},
        )
        if report not in entry["reports"]:
            entry["reports"].append(report)
    changes = reasoning.get("theories", {})
    for theory in changes.get("new", []):
        if any(t["says"] == theory["says"] for t in known.values()):
            continue
        number = f"T{len(known) + 1:03}"
        rests = all(b.startswith("research/") for b in theory["because"])
        known[number] = {
            "says": theory["says"],
            "state": "open",
            "rests_on": "read elsewhere, not tried here" if rests else "measured here",
            "test": theory.get("test"),
            "evidence": [{"report": report, "state": "open", "because": theory["because"]}],
        }
        told.append(f"{number} is new: {theory['says']}")
    for update in changes.get("updates", []):
        theory = known[update["id"]]
        if any(e["report"] == report and e["state"] == update["state"] for e in theory["evidence"]):
            continue
        theory["state"] = update["state"]
        theory["evidence"].append(
            {"report": report, "state": update["state"], "because": update["because"]}
        )
        told.append(f"{update['id']} is now {update['state']}")
    keep(reports, "theories", known)
    keep(reports, "research", read)
    return told
