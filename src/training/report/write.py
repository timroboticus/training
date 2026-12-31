"""The reasoning of a report, from any program that can write it: `$ROBOTS_WRITER` gets the brief
on its input and answers with `reasoning.json`. An answer is kept only if it holds to the facts.
"""

import json
import os
import re
import shlex
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from training.report import brief, facts, theories

TEXTS = ("summary", "method", "results", "conclusion")
NUMBER = re.compile(r"(?<![\w.\-/])\d+(?:\.\d+)?(?![\w/])")
FREE = 10
"""Whole numbers up to here need no fact: two runs, three stages."""
SOURCES = 5


def numbers(found: Any) -> set[float]:
    """Every number in the facts, also those inside their texts."""
    if isinstance(found, bool) or found is None:
        return set()
    if isinstance(found, int | float):
        # Without its sign: "8.25 fewer" says -8.25.
        return {abs(float(found))}
    if isinstance(found, str):
        return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", found)}
    values = found.values() if isinstance(found, dict) else found
    return set().union(*(numbers(v) for v in values)) if values else set()


def unknown(text: str, known: set[float]) -> list[str]:
    """The numbers of a text that the facts don't have, as they are or as per cent."""
    missing = []
    for token in NUMBER.findall(text):
        value, places = float(token), len(token.partition(".")[2])
        if places == 0 and (value <= FREE or value in (95, 100)):
            continue
        near = 0.5 * 10**-places + 1e-9
        if not any(abs(k - value) <= near or abs(100 * k - value) <= near for k in known):
            missing.append(token)
    return missing


def plain(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def shows(url: str, title: str) -> str | None:
    """Why a source can't be taken, if its page does not answer or does not have its title."""
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "report-check"})
        with urllib.request.urlopen(request, timeout=30) as page:
            text = page.read(4_000_000).decode(errors="replace")
    except (OSError, ValueError) as error:
        return f"{url} does not answer: {error}"
    return None if plain(title) in plain(text) else f"{url} does not show the title {title!r}"


def check(report: dict, reasoning: Any, reports: Path, offline: bool = False) -> list[str]:
    """Why an answer is refused. Nothing, if it holds to the facts."""
    if not isinstance(reasoning, dict):
        return ["the answer is not a JSON object"]
    refused = [f"{k} is missing" for k in TEXTS if not isinstance(reasoning.get(k), str)]
    known, thought = numbers(report), theories.load(reports)
    read = theories.load(reports, "research")
    sources = reasoning.get("research", [])
    changes = reasoning.get("theories", {})
    claims = [*changes.get("new", []), *changes.get("updates", [])]
    texts = [reasoning.get(k) for k in TEXTS] + reasoning.get("limits", [])
    texts += reasoning.get("next", []) + [t.get("says") for t in changes.get("new", [])]
    for text in texts:
        if isinstance(text, str) and (missing := unknown(text, known)):
            refused.append(f"numbers that are not in the facts: {', '.join(missing)} in {text!r}")
    keys = {s.get("key") for s in sources} | read.keys()
    for claim in claims:
        if not claim.get("because"):
            refused.append(f"a theory without `because`: {claim.get('says') or claim.get('id')}")
        for path in claim.get("because", []):
            if path.startswith("research/"):
                if path.removeprefix("research/") not in keys:
                    refused.append(f"no source {path}")
                continue
            try:
                if facts.at(report, path) is None:
                    refused.append(f"{path} was not recorded")
            except KeyError:
                refused.append(f"the facts have nothing at {path}")
    for update in changes.get("updates", []):
        if update.get("id") not in thought:
            refused.append(f"no theory {update.get('id')}")
        if update.get("state") not in theories.STATES:
            refused.append(f"{update.get('id')}: no state {update.get('state')}")
    if len(sources) > SOURCES:
        refused.append(f"more than {SOURCES} sources")
    for source in sources:
        if lacks := [k for k in ("key", "title", "url", "says", "use") if not source.get(k)]:
            refused.append(f"a source without {', '.join(lacks)}")
        elif not source["url"].startswith(("https://", "http://")):
            refused.append(f"{source['url']} is no address")
        elif not offline and (why := shows(source["url"], source["title"])):
            refused.append(why)
    return refused


def answer(text: str) -> Any:
    """The JSON object in what a writer said, which may have put words or a fence around it."""
    try:
        return json.loads(text[text.index("{") : text.rindex("}") + 1])
    except ValueError:
        return None


def write(folder: Path, reports: Path, offline: bool = False) -> list[str]:
    """Asks the writer, twice if its first answer is refused, and keeps a good answer as
    `reasoning.json`. Says why there is none."""
    command = os.environ.get("ROBOTS_WRITER")
    if not command:
        return ["no writer: $ROBOTS_WRITER names the program that writes the reasoning"]
    report = json.loads((folder / "report.json").read_text())
    known, read = theories.load(reports), theories.load(reports, "research")
    refused: list[str] = []
    for _ in range(2):
        asked = brief.brief(report, known, read, refused)
        (folder / "brief.md").write_text(asked)
        done = subprocess.run(shlex.split(command), input=asked, capture_output=True, text=True)
        if done.returncode != 0:
            return [f"the writer failed: {done.stderr.strip()[-300:]}"]
        reasoning = answer(done.stdout)
        refused = check(report, reasoning, reports, offline)
        if not refused:
            (folder / "reasoning.json").write_text(json.dumps(reasoning, indent=2) + "\n")
            return []
    return refused
