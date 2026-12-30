"""Reads what the Rust exam of the humanoid example writes (`--exam FILE.json`): how many tries
passed, how they went by verdict, the same funnel as `practice`, and where the hand was when it
first touched and gripped the thing."""

import json
import re
from pathlib import Path

import torch

from training.gpu.diagnose.practice import share

HAND = re.compile(r"its hand (-?\d+) cm ahead, (-?\d+) cm left and (-?\d+) cm above")
STOOD = re.compile(r"touches the thing, standing ([\d.]+)")
LET_GO = ("let go .. from the mark", "let go at the mark, and it did not stay")
WAS_PLACED = ("placed it, then moved it away", "placed")


def read(file: Path) -> list[dict]:
    return json.loads(file.read_text())["tries"]


def kind(verdict: str) -> str:
    """A verdict without its numbers."""
    return re.sub(r"[\d.]+ m|\d+ times", "..", verdict)


def by_verdict(tries: list[dict]) -> dict[str, list[dict]]:
    """Most common first."""
    kinds: dict[str, list[dict]] = {}
    for t in tries:
        kinds.setdefault(kind(t["verdict"]), []).append(t)
    return dict(sorted(kinds.items(), key=lambda k: -len(k[1])))


def funnel(tries: list[dict]) -> dict[str, int]:
    """How many tries got to each stage of `practice.STAGES` or beyond. The exam does not say
    whether a robot that never touched the thing reached it, and of one that held the thing to the
    end not whether it carried it to the mark: those count as not."""
    how = [kind(t["verdict"]).removeprefix("fell; ") for t in tries]
    released = [h in (*LET_GO, *WAS_PLACED) for h in how]
    placed = [h in WAS_PLACED for h in how]
    return {
        "touched": sum(h != "never reached it" for h in how),
        "gripped": sum(t["gripped"] or t["lifted"] for t in tries),
        "lifted": sum(t["lifted"] for t in tries),
        "carried": sum(released),
        "let go near the mark": sum(released),
        "placed": sum(placed),
        "stayed": sum(t["passed"] for t in tries),
    }


def story(t: dict, pattern: re.Pattern, starts: str = "") -> list[float] | None:
    """The numbers of the first event of a try's story that fits."""
    for _, what in t["story"]:
        if what.startswith(starts) and (found := pattern.search(what)):
            return [float(x) for x in found.groups()]
    return None


def hand(tries: list[dict]) -> dict[str, torch.Tensor]:
    """Where the nearest hand was from the thing's middle (ahead, left, above; m) at each try's
    first touch and first grip."""
    found = {}
    for when, starts in (("first touch", "touches the thing"), ("first grip", "grips it")):
        rows = [story(t, HAND, starts) for t in tries]
        found[when] = torch.tensor([r for r in rows if r]).reshape(-1, 3) / 100
    return found


def stood(tries: list[dict], lifted: bool | None = None) -> list[float]:
    """How far the trunk stood from the thing at each try's first touch, sorted."""
    picked = [t for t in tries if lifted is None or t["lifted"] == lifted]
    return sorted(s[0] for t in picked if (s := story(t, STOOD)))


def report(tries: list[dict]) -> list[str]:
    lines = [
        f"passed {sum(t['passed'] for t in tries)} of {len(tries)}",
        f"  likely {share(sum(t['passed'] for t in tries), len(tries))}",
    ]
    for verdict, mine in by_verdict(tries).items():
        extra = ""
        if "standing" in verdict:
            away = sorted(float(re.findall(r"standing ([\d.]+)", t["verdict"])[0]) for t in mine)
            extra = f"  standing {away[0]:.2f}..{away[-1]:.2f} m"
        if "let go .. from" in verdict:
            off = sorted(float(re.findall(r"let go ([\d.]+)", t["verdict"])[0]) for t in mine)
            extra = f"  {off[0]:.2f}..{off[-1]:.2f} m, median {off[len(off) // 2]:.2f}"
        seeds = [t["seed"] % 1000 for t in mine][:8]
        lines.append(f"{len(mine):3}  {verdict}{extra}   seeds {seeds}")
    for name, pick in (("lifted", True), ("not lifted", False)):
        if d := stood(tries, pick):
            lines.append(
                f"first touch, {name}: standing {d[0]:.2f}..{d[-1]:.2f} m, "
                f"median {d[len(d) // 2]:.2f} ({len(d)})"
            )
    return lines
