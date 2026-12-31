"""What was trained and how it did: a `lab.json` in every run's folder, and the lab's folder with
one table of every exam (`results.jsonl`), a copy of every network examined and the best one's name.
"""

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import tomllib
from importlib import metadata
from pathlib import Path

from training.lab import exam
from training.lab.exam import Seeds, Settings

PACKAGES = ("training", "robots-gym", "torch", "mujoco", "mujoco-warp", "rsl-rl-lib")


def sha(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def git(folder: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else ""


def code() -> dict[str, str]:
    """The commit of the root and of every module in this checkout, with `+` where files differ."""
    found = {"judge": exam.judge()}
    root = exam.found_root()
    if root is None:
        return found
    folders = {"root": root} | {m.name: m for m in sorted((root / "modules").glob("*/"))}
    for name, folder in folders.items():
        if commit := git(folder, "rev-parse", "--short", "HEAD"):
            dirty = git(folder, "status", "--porcelain", "--untracked-files=no")
            found[name] = commit + ("+" if dirty else "")
    return found


def packages() -> dict[str, str]:
    found = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def machine() -> dict[str, str]:
    found = {"host": socket.gethostname(), "cores": str(os.cpu_count())}
    try:
        query = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
        found["gpu"] = subprocess.run(query, capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    return found


def run_of(file: Path) -> Path | None:
    """The run's folder that a file is in, if any."""
    for folder in file.resolve().parents:
        if (folder / "lab.json").exists() or (folder / "config.toml").exists():
            return folder
    return None


STUDIES = Path("studies")


def study(name: str | None) -> str | None:
    """A study's name, if its question is written down: a run can't answer one that nobody asked."""
    if name and not (STUDIES / f"{name}.toml").exists():
        raise SystemExit(f"no {STUDIES / name}.toml: `report new {name}` writes one to fill in")
    return name


def size(file: Path) -> dict:
    """What a network takes in and gives out, and what one decision costs."""
    from robots_gym.network import load  # noqa: PLC0415

    layers = load(file)
    return {
        "sha256": sha(file),
        "inputs": int(layers[0][0].shape[1]),
        "outputs": len(layers[-1][1]),
        "parameters": sum(w.size + b.size for w, b in layers),
        "macs": sum(w.size for w, _ in layers),
    }


def record_run(
    run: Path,
    config: Path | None = None,
    parent: Path | None = None,
    study: str | None = None,
    note: str | None = None,
    teacher: Path | None = None,
) -> dict:
    """Writes `run/lab.json`: the command, the settings, the code, the machine, the network or
    checkpoint it went on from, the teacher it copies, and the study it belongs to. A trainer
    calls it once its folder exists.
    """
    record: dict = {
        "name": run.name,
        "study": study,
        "note": note,
        "simulator": os.environ.get("ROBOTS_PHYSICS"),
        "device": os.environ.get("ROBOTS_SIM_DEVICE"),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": sys.argv,
        "config": tomllib.loads(config.read_text()) if config else None,
        "config_file": str(config) if config else None,
        "code": code(),
        "packages": packages(),
        "machine": machine(),
        "parent": None,
        "teacher": None,
    }
    for role, file in (("parent", parent), ("teacher", teacher)):
        if file:
            origin = run_of(file)
            record[role] = {
                "file": str(file),
                "sha256": sha(file),
                "run": origin.name if origin else None,
            }
    (run / "lab.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def finish_run(run: Path, why: str, rounds: int | None = None, steps: int | None = None) -> None:
    """Adds how a run ended to its `lab.json`, and keeps its learning curves in `curves.json`, which
    outlives the computer it ran on. `why` is `time`, `never paid: ...`, `interrupted` or
    `failed: ...`.
    """
    from training.report.compare import thinned  # noqa: PLC0415

    file = run / "lab.json"
    if not file.exists():
        return
    record = json.loads(file.read_text())
    began = time.mktime(time.strptime(record["started"], "%Y-%m-%d %H:%M:%S"))
    network = run / "policy.bin"
    record["ended"] = {
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "minutes": round((time.time() - began) / 60, 1),
        "why": why,
        "rounds": rounds,
        "steps": steps,
        "network": size(network) if network.exists() else None,
    }
    file.write_text(json.dumps(record, indent=2) + "\n")
    if curves := thinned(run):
        (run / "curves.json").write_text(json.dumps(curves) + "\n")


class Lab:
    def __init__(self, folder: Path | None = None, settings: Settings | None = None):
        self.folder = folder or Path(os.environ.get("ROBOTS_LAB", "runs/lab"))
        self.settings = settings or Settings.load()
        self.table = self.folder / "results.jsonl"

    def results(self) -> list[dict]:
        if not self.table.exists():
            return []
        return [json.loads(line) for line in self.table.read_text().splitlines() if line]

    def result(self, name: str) -> dict:
        """A line of the table by its id or the start of it; of several, the newest."""
        found = [r for r in self.results() if r["id"].startswith(name)]
        if not found:
            raise KeyError(f"no result {name} in {self.table}")
        return found[-1]

    def tries(self, result: dict | str) -> list[dict]:
        if isinstance(result, str):
            file = Path(result)
            result = {"file": result} if file.suffix == ".json" else self.result(result)
        return json.loads(Path(result["file"]).read_text())["tries"]

    def keep(self, network: Path) -> Path:
        """A copy of the network under its hash: a training writes over its snapshots."""
        kept = self.folder / "networks" / f"{sha(network)[:10]}.bin"
        if not kept.exists():
            kept.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(network, kept)
        return kept

    def examine(
        self, network: Path, seeds: Seeds, goal: str | None = None, again: bool = False
    ) -> dict:
        """Examines a network on a set of seeds, keeps the exam's file beside the network's run and
        adds a line to the table. The exam of a network, seeds and code is the same every time, so
        one that the table has is not run again.
        """
        goal = goal or self.settings.exam["goal"]
        kept = self.keep(network).resolve()
        name, now = f"{kept.stem}-{seeds.name}-{goal}", code()
        if not again:
            for r in reversed(self.results()):
                if r["id"] == name and r["code"] == now and Path(r["file"]).exists():
                    return r
        run = run_of(network)
        out = ((run or self.folder) / "exams" / "rust" / f"{name}.json").resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        began = time.monotonic()
        exam.run(self.settings.command(out, kept, seeds, goal), out.with_suffix(".log"))
        return self.record(out, network, seeds, goal, time.monotonic() - began)

    def record(
        self, file: Path, network: Path | None, seeds: Seeds, goal: str, seconds: float = 0.0
    ) -> dict:
        """Adds an exam's file to the table. Also for exams that were made by hand."""
        tries = json.loads(file.read_text())["tries"]
        if sorted(t["seed"] for t in tries) != list(range(seeds.first, seeds.end)):
            raise ValueError(f"{file} does not have just the seeds {seeds} of {seeds.name}")
        run = run_of(network) if network else None
        digest = sha(network)[:10] if network and network.exists() else "unknown"
        e = self.settings.exam
        line = {
            "id": f"{digest}-{seeds.name}-{goal}",
            "at": time.strftime("%Y-%m-%d %H:%M"),
            "network": f"{run.name}/{network.name}" if run and network else str(network),
            "run": run.name if run else None,
            "rule": goal,
            "arena": e["arena"],
            "level": e["level"],
            "set": seeds.name,
            "seeds": str(seeds),
            **exam.summary(tries),
            "file": str(file.resolve()),
            "code": code(),
            "seconds": round(seconds),
        }
        self.folder.mkdir(parents=True, exist_ok=True)
        with self.table.open("a") as table:
            table.write(json.dumps(line) + "\n")
        return line

    def best(self) -> dict | None:
        file = self.folder / "best.json"
        return json.loads(file.read_text()) if file.exists() else None

    def promote(self, network: Path) -> tuple[bool, str]:
        """Names the network the best if it did better than the best on the held-out seeds. It must
        have been examined on the selection seeds first: the held-out ones are not for choosing.
        """
        chosen_on = self.settings.set("selection")
        digest = sha(network)[:10]
        ids = {r["id"] for r in self.results()}
        goal = self.settings.exam["goal"]
        if f"{digest}-{chosen_on.name}-{goal}" not in ids:
            return False, f"examine it on the selection seeds first ({chosen_on})"
        new = self.examine(network, self.settings.set("held-out"))
        old = self.best()
        if old:
            was = self.examine(Path(old["network"]), self.settings.set("held-out"))
            found = exam.compare(self.tries(was), self.tries(new))
            told = (
                f"held-out: {new['passed']}/{new['tries']} (fell {new['fell']}) against the best's "
                f"{was['passed']}/{was['tries']} (fell {was['fell']}); won {len(found['won'])}, "
                f"lost {len(found['lost'])} seeds, by chance {found['by chance']}"
            )
            if (new["passed"], -new["fell"]) <= (was["passed"], -was["fell"]):
                return False, f"not better, the best stays. {told}"
        else:
            told = f"held-out: {new['passed']}/{new['tries']} (fell {new['fell']}); the first best"
        best = {"network": str(self.keep(network).resolve()), "was": new["network"]}
        best |= {"result": new["id"], "since": new["at"]}
        (self.folder / "best.json").write_text(json.dumps(best, indent=2) + "\n")
        return True, f"the best is now {new['network']}. {told}"


def runs(folder: Path) -> list[dict]:
    """Every run under a folder that has a `lab.json`, oldest first."""
    found = [
        json.loads(f.read_text()) | {"folder": str(f.parent)} for f in folder.glob("*/lab.json")
    ]
    return sorted(found, key=lambda r: r["started"])


def status(run: Path, lab: Lab) -> dict:
    """Where a run is: its record, its newest snapshot, the end of its log, its latest exams."""
    record = json.loads((run / "lab.json").read_text()) if (run / "lab.json").exists() else {}
    snapshots = sorted(run.glob("*.bin"), key=lambda f: f.stat().st_mtime)
    log = run.parent / f"{run.name}.log"
    lines = log.read_text(errors="replace").splitlines() if log.exists() else []
    return {
        "name": run.name,
        "started": record.get("started"),
        "parent": record.get("parent"),
        "code": record.get("code"),
        "snapshot": snapshots[-1].name if snapshots else None,
        "snapshot_minutes_old": round((time.time() - snapshots[-1].stat().st_mtime) / 60)
        if snapshots
        else None,
        "log": [line[:300] for line in lines[-3:]],
        "results": [r for r in lab.results() if r["run"] == run.name][-5:],
    }
