"""Examines every new snapshot of a training that is running and says when something looks wrong.

The training's folder is here or on another machine (`alias:folder`, an alias of ssh; $ROBOTS_SSH
has more options for ssh, such as `-F FILE`). Snapshots from elsewhere are fetched, examined here.
"""

import os
import shlex
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from training.lab import exam
from training.lab.registry import Lab, sha


def ssh() -> list[str]:
    return ["ssh", *shlex.split(os.environ.get("ROBOTS_SSH", "")), "-o", "ConnectTimeout=15"]


def fetch(source: str, lab: Lab) -> Path:
    """The folder with the training's snapshots, fetched first if it is on another machine."""
    if ":" not in source:
        return Path(source)
    alias, folder = source.split(":", 1)
    mirror = lab.folder / "fetched" / alias / Path(folder).name
    mirror.mkdir(parents=True, exist_ok=True)
    files = [*lab.settings.watch["snapshots"], "config.toml", "lab.json"]
    wanted = [f"--include={name}" for name in files]
    command = ["rsync", "-a", "--timeout=60", "-e", shlex.join(ssh()), *wanted, "--exclude=*"]
    subprocess.run([*command, f"{source.rstrip('/')}/", f"{mirror}/"], check=False)
    return mirror


def last_line(source: str, log: str) -> str:
    if ":" in source:
        command = [*ssh(), source.split(":")[0], f"tail -c 2000 {shlex.quote(log)}"]
        text = subprocess.run(command, capture_output=True, text=True, errors="replace").stdout
    else:
        text = Path(log).read_text(errors="replace")[-2000:] if Path(log).exists() else ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][:200] if lines else "nothing in the log"


def alarms(before: dict | None, now: dict, limits: dict) -> list[str]:
    """What looks wrong in an exam, against the snapshot before it."""
    found = []
    if now["faults"] > limits["fault_share"] * now["tries"]:
        found.append(f"{now['faults']} of {now['tries']} tries ended with a broken part")
    if before and before["tries"] == now["tries"]:
        if before["passed"] - now["passed"] >= limits["passed_fell_by"]:
            found.append(f"passed fell from {before['passed']} to {now['passed']}")
        if now["fell"] - before["fell"] >= limits["falls_rose_by"]:
            found.append(f"falls rose from {before['fell']} to {now['fell']}")
    return found


def watch(
    lab: Lab,
    source: str,
    log: str | None = None,
    every: float = 60,
    once: bool = False,
    say: Callable[[str], None] = print,
) -> None:
    limits = lab.settings.watch
    seeds = lab.settings.set("selection", limits["seeds"])
    seen: dict[str, str] = {}
    before: dict[str, dict] = {}
    warned = False
    while True:
        folder = fetch(source, lab)
        files = [folder / name for name in limits["snapshots"] if (folder / name).exists()]
        for file in files:
            digest = sha(file)
            if seen.get(file.name) == digest:
                continue
            seen[file.name], warned = digest, False
            try:
                result = lab.examine(file, seeds)
            except RuntimeError as error:
                say(f"LOOK: {error}")
                continue
            say(f"{time.strftime('%H:%M')} {file.name} {digest[:10]}: {exam.funnel(result)}")
            for alarm in alarms(before.get(file.name), result, limits):
                say(f"LOOK: {file.name}: {alarm}")
            before[file.name] = result
        newest = max((f.stat().st_mtime for f in files), default=None)
        old = (time.time() - newest) / 60 if newest else None
        if not warned and (old is None or old > limits["stale_minutes"]):
            what = "no snapshot" if old is None else f"no new snapshot for {old:.0f} minutes"
            say(f"LOOK: {what} in {source}")
            warned = True
        if log:
            say(f"      log: {last_line(source, log)}")
        if once:
            return
        time.sleep(every)
