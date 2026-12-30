"""The Rust exam of a network: the one command line, the seed sets, and what an exam's file says."""

import math
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from robots_gym.scenarios import likely_range

CHECKOUT = Path(__file__).parents[3]
SETTINGS = CHECKOUT / "configs" / "lab" / "whole-body.toml"


def root() -> Path:
    """The project's root: $ROBOTS_ROOT, or the folder above here with `scripts/local.sh`."""
    if given := os.environ.get("ROBOTS_ROOT"):
        return Path(given)
    for folder in [Path.cwd(), *Path.cwd().parents, *Path(__file__).parents]:
        if (folder / "scripts" / "local.sh").exists():
            return folder
    raise SystemExit("set ROBOTS_ROOT to the project's root (the folder with scripts/local.sh)")


def found_root() -> Path | None:
    try:
        return root()
    except SystemExit:
        return None


def release() -> str:
    """Where the module exams publishes the program that judges, at the version that pyproject.toml
    pins."""
    return tomllib.loads((CHECKOUT / "pyproject.toml").read_text())["tool"]["training"]["exam"]


def judge() -> str:
    """What judged, for an exam's record: the version of exams, or what replaced it."""
    return os.environ.get("ROBOTS_EXAM") or release().split("/")[-2]


def program() -> Path:
    """The program `exam` of that release, with its networks and the robot's files beside it:
    downloaded once into the user's cache."""
    address = release()
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    folder = cache / "robots" / "exams" / address.split("/")[-2]
    if not (folder / "exam").exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        # Beside it first, then moved: two labs that start together never see half of it.
        new = Path(tempfile.mkdtemp(dir=folder.parent))
        try:
            with (
                urllib.request.urlopen(address) as download,
                tarfile.open(fileobj=download, mode="r|gz") as packed,
            ):
                packed.extractall(new, filter="data")
            if not folder.exists():
                new.rename(folder)
        finally:
            shutil.rmtree(new, ignore_errors=True)
    return folder / "exam"


@dataclass(frozen=True)
class Seeds:
    name: str
    first: int
    end: int

    def __str__(self) -> str:
        return f"{self.first}..{self.end}"

    def __len__(self) -> int:
        return self.end - self.first


@dataclass(frozen=True)
class Settings:
    exam: dict
    seeds: dict[str, str]
    watch: dict
    clips: dict

    @staticmethod
    def load(path: Path | None = None) -> "Settings":
        found = tomllib.loads((path or SETTINGS).read_text())
        return Settings(found["exam"], found["seeds"], found["watch"], found["clips"])

    def set(self, name: str, first: int | None = None) -> Seeds:
        """A named set, or only its first seeds: `selection.20` is not `selection`."""
        start, end = (int(n) for n in self.seeds[name].split(".."))
        if first is None or first >= end - start:
            return Seeds(name, start, end)
        return Seeds(f"{name}.{first}", start, start + first)

    def base(self) -> list[str]:
        if given := os.environ.get("ROBOTS_EXAM"):
            return shlex.split(given)
        # In the project's checkout an exam takes one of the slots that heavy jobs share.
        found = found_root()
        slot = found / "scripts" / "heavy.sh" if found else None
        return [*([str(slot)] if slot and slot.exists() else []), str(program())]

    def course(self, network: Path, seeds: Seeds | str, goal: str | None = None) -> list[str]:
        e = self.exam
        return [
            *("--arena", e["arena"], "--network", e["network"].format(file=network)),
            *("--seeds", str(seeds), "--goal", goal or e["goal"]),
        ]

    def command(self, out: Path, network: Path, seeds: Seeds, goal: str | None = None) -> list[str]:
        e = self.exam
        return [
            *self.base(),
            *("--exam", str(out), "--levels", str(e["level"]), "--jobs", str(e["jobs"])),
            *self.course(network, seeds, goal),
        ]

    def window(self, network: Path, seed: int, goal: str | None = None) -> list[str]:
        """A window on one try, counted as the exam counts it."""
        level = ("--level", str(self.exam["level"]), "--exact")
        given = os.environ.get("ROBOTS_WINDOW")
        base = shlex.split(given) if given else list(self.exam["window"])
        return [*base, *level, *self.course(network, f"{seed}..{seed + 1}", goal)]

    def clip(
        self, out: Path, network: Path, seed: int, goal: str | None, options: list[str]
    ) -> list[str]:
        """Pictures of one try, counted as the exam counts it, into a folder."""
        level = ("--clip", str(out), "--level", str(self.exam["level"]))
        return [*self.base(), *level, *self.course(network, f"{seed}..{seed + 1}", goal), *options]


def environment() -> dict[str, str]:
    """With the objects and bodies of the project's checkout, if there is one; else the programs
    look in the user's cache."""
    env = dict(os.environ)
    if found := found_root():
        env.setdefault("ROBOTS_OBJECTS", str(found / "artifacts" / "objects"))
        env.setdefault("ROBOTS_BODIES", str(found / "artifacts" / "robots"))
    return env


def run(command: list[str], log: Path) -> None:
    with log.open("w") as out:
        done = subprocess.run(command, cwd=found_root(), env=environment(), stdout=out, stderr=out)
    if done.returncode:
        raise RuntimeError(f"the exam failed ({done.returncode}), see {log}: {shlex.join(command)}")


def kind(verdict: str) -> str:
    """A verdict without its numbers, so that tries of one kind count together."""
    return re.sub(r"[\d.]+ m|\d+ times", "..", verdict)


def summary(tries: list[dict]) -> dict:
    """What the results table keeps of an exam. `faults` are tries that ended with a broken part."""
    passed, of = sum(t["passed"] for t in tries), len(tries)
    low, high = likely_range(passed, of)
    return {
        "tries": of,
        "passed": passed,
        "low": round(low, 3),
        "high": round(high, 3),
        **{k: sum(bool(t.get(k)) for t in tries) for k in ("gripped", "lifted", "dropped", "fell")},
        "faults": sum(bool(t.get("broken")) for t in tries),
        "verdicts": dict(Counter(kind(t.get("verdict", "?")) for t in tries).most_common()),
    }


def funnel(s: dict) -> str:
    top = next((f"{n} {k}" for k, n in s["verdicts"].items() if k != "placed"), "")
    return (
        f"gripped {s['gripped']} > lifted {s['lifted']} > let go {s['dropped']} > placed "
        f"{s['passed']} of {s['tries']} ({100 * s['low']:.0f}-{100 * s['high']:.0f} %)"
        f" | fell {s['fell']}, faults {s['faults']} | most: {top}"
    )


def by_chance(won: int, lost: int) -> float:
    """How likely a split at least this uneven is when neither is better (sign test, two-sided)."""
    n, k = won + lost, max(won, lost)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2**n)


def compare(old: list[dict], new: list[dict]) -> dict:
    """On the seeds that both tried: the tries that only one of them passed, with both verdicts."""
    before = {t["seed"]: t for t in old}
    both = [(before[t["seed"]], t) for t in new if t["seed"] in before]

    def flips(now: bool) -> list[dict]:
        return [
            {"seed": b["seed"], "old": a.get("verdict", "?"), "new": b.get("verdict", "?")}
            for a, b in both
            if b["passed"] == now and a["passed"] != now
        ]

    won, lost = flips(True), flips(False)
    return {
        "seeds": len(both),
        "old passed": sum(a["passed"] for a, _ in both),
        "new passed": sum(b["passed"] for _, b in both),
        "won": won,
        "lost": lost,
        "by chance": round(by_chance(len(won), len(lost)), 3),
    }


def story(tries: list[dict], seed: int) -> list[str]:
    for t in tries:
        if t["seed"] == seed:
            told = [
                f"{at:6.2f} s  {what}"
                for at, what in sorted(t.get("story", []), key=lambda e: e[0])
            ]
            return [*told, f"verdict: {t.get('verdict', '?')}"]
    raise KeyError(f"no try with seed {seed}")
