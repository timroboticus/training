"""What a run kept, as one table: its record, settings, exams, curves and what it came from.
What was not recorded is `None` and named in `missing`, never guessed.
"""

import json
import math
import re
from pathlib import Path
from typing import Any

from robots_gym.scenarios import likely_range

from training.lab.registry import Lab, sha, size
from training.report.compare import curves, flat, settings

HOME = re.compile(r"/(?:home|Users)/[^/\s\"']+/")


def clean(found: Any) -> Any:
    """Without the folders of whoever ran it: a report is published."""
    if isinstance(found, str):
        return HOME.sub("", found)
    if isinstance(found, dict):
        return {clean(k): clean(v) for k, v in found.items()}
    if isinstance(found, list | tuple):
        return [clean(v) for v in found]
    return found


def share(passed: int, tries: int) -> dict:
    low, high = likely_range(passed, tries) if tries else (0.0, 1.0)
    return {
        "tries": tries,
        "passed": passed,
        "share": round(passed / tries, 3) if tries else None,
        "low": round(low, 3),
        "high": round(high, 3),
    }


def kept_exam(file: Path) -> dict:
    """An exam of `runs/x/exams/`, with each kind of try by itself and every try's outcome."""
    records = json.loads(file.read_text())["records"]
    kinds: dict[str, list[dict]] = {}
    for r in records:
        kinds.setdefault(r["kind"], []).append(r)

    def passed(some: list[dict]) -> int:
        return sum(r["outcome"] == "pass" for r in some)

    return share(passed(records), len(records)) | {
        "source": "exams",
        "kinds": {kind: share(passed(some), len(some)) for kind, some in kinds.items()},
        "outcomes": {f"{r['kind']} {r['seed']}": r["outcome"] == "pass" for r in records},
    }


def lab_exam(line: dict) -> dict:
    """A line of the lab's table. Its tries are read if the exam's file is still there."""
    file = Path(line["file"])
    tries = json.loads(file.read_text())["tries"] if file.exists() else []
    counts = ("gripped", "lifted", "dropped", "fell", "faults", "verdicts")
    return share(line["passed"], line["tries"]) | {
        "source": "lab",
        "at": line["at"],
        "set": line["set"],
        "seeds": line["seeds"],
        "told_where_things_are_by": line["rule"],
        "arena": line["arena"],
        "level": line["level"],
        "code": line["code"],
        **{k: line[k] for k in counts if k in line},
        "outcomes": {str(t["seed"]): bool(t["passed"]) for t in tries} or None,
    }


def exams(run: Path, lab: Lab | None) -> dict[str, dict]:
    found = {
        f.stem: kept_exam(f) for f in sorted((run / "exams").glob("*.json")) if f.stem != "peaks"
    }
    if lab:
        networks = {sha(f)[:10] for f in run.glob("*.bin")}
        for line in lab.results():
            digest, _, name = line["id"].partition("-")
            if digest in networks or line.get("run") == run.name:
                found[name] = lab_exam(line)
    return found


def learned(run: Path) -> tuple[dict[str, dict], list[str]]:
    """The first, last and best value of each curve, and the reward terms that never moved."""
    found, still = {}, []
    for tag, values in sorted(curves(run, lambda tag: not tag.endswith("/time")).items()):
        finite = [v for v in values if v is not None and math.isfinite(v)]
        if not finite:
            continue
        found[tag.strip("/")] = {
            "first": round(finite[0], 4),
            "last": round(finite[-1], 4),
            "best": round(max(finite), 4),
        }
        if tag.startswith("/reward ") and min(finite) == max(finite):
            still.append(tag.strip("/"))
    return found, still


def lineage(run: Path, record: dict) -> list[str]:
    """The runs it came from, the first one first, as far as they are beside it."""
    found: list[str] = []
    while (parent := (record.get("parent") or {}).get("run")) and parent not in found:
        found.insert(0, parent)
        file = run.parent / parent / "lab.json"
        record = json.loads(file.read_text()) if file.exists() else {}
    return found


def run(folder: Path, lab: Lab | None = None) -> dict:
    record = json.loads((folder / "lab.json").read_text()) if (folder / "lab.json").exists() else {}
    curved, still = learned(folder)
    network = (record.get("ended") or {}).get("network")
    if not network and (folder / "policy.bin").exists():
        network = size(folder / "policy.bin")
    found = {
        "name": folder.name,
        "study": record.get("study"),
        "note": record.get("note"),
        "started": record.get("started"),
        "ended": record.get("ended"),
        "command": " ".join(record["command"]) if record.get("command") else None,
        "settings": settings(folder) or flat(record.get("config") or {}) or None,
        "simulator": record.get("simulator"),
        "device": record.get("device"),
        "code": record.get("code"),
        "packages": record.get("packages"),
        "machine": {k: v for k, v in record.get("machine", {}).items() if k != "host"} or None,
        "parent": record.get("parent"),
        "teacher": record.get("teacher"),
        "lineage": lineage(folder, record),
        "network": network,
        "exams": exams(folder, lab),
        "curves": curved or None,
        "never_moved": still,
    }
    asked = ("started", "ended", "settings", "code", "machine", "network", "curves", "study")
    found["missing"] = [k for k in asked if found[k] is None]
    if not found["exams"]:
        found["missing"].append("exams")
    return clean(found)


def at(report: Any, path: str) -> Any:
    """What a report says at `runs/x/exams/getup/passed`. `KeyError` if it says nothing there."""
    for part in path.strip("/").split("/"):
        if isinstance(report, list) and part.isdigit() and int(part) < len(report):
            report = report[int(part)]
        elif isinstance(report, dict) and part in report:
            report = report[part]
        else:
            raise KeyError(path)
    return report
