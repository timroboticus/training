"""What a whole-body student gets, by meaning: reads a `--dump` of the Rust exam, tells what the
robot believed against the truth, and compares the inputs it got there with those it gets in
practice."""

import json
import math
from pathlib import Path
from typing import Any

import torch

from training.gpu.copy_stairs import HEIGHT, WIDTH
from training.gpu.copy_whole import FRAMES, PICTURES
from training.gpu.diagnose.practice import carrying
from training.gpu.diagnose.rollout import Pilot, rollout
from training.gpu.whole import SENSED, TOLD_M

AXES = ("ahead", "left", "up")
WHEN = {
    "near": lambda at: (at["stood"] < 0.55) & ~at["gripped"],
    "held": lambda at: at["gripped"] & ~at["lifted"],
    "always": lambda at: torch.ones_like(at["gripped"]),
}
"""The moments of practice to compare with."""


def names(joints: list[str]) -> list[tuple[int, str, str]]:
    """Of each input of `copy_whole.Senses`: how many moments or pictures ago, which part of
    `whole.SENSED` or which picture, and which of its numbers."""
    row: list[tuple[str, str]] = []
    for part, size in SENSED:
        if not size:
            items = joints
        elif part in ("thing", "mark"):
            items = list(AXES)
        else:
            items = [str(i) for i in range(size)]
        row += [(part, item) for item in items]
    found = [(FRAMES - 1 - f, part, item) for f in range(FRAMES) for part, item in row]
    for p in range(PICTURES):
        for part in ("wide picture", "middle picture"):
            found += [(p, part, f"row {i // WIDTH} col {i % WIDTH}") for i in range(WIDTH * HEIGHT)]
    return found


def read(file: Path) -> dict[str, Any]:
    """A dump, with `names` of its inputs."""
    dump = json.loads(file.read_text())
    joints = [j["drive"].removesuffix(" drive").removesuffix("_joint") for j in dump["joints"]]
    dump["names"] = names(joints)
    assert len(dump["names"]) == dump["inputs"], "not the inputs of a whole-body student"
    return dump


def believed(dump: dict[str, Any], tick: dict[str, Any]) -> tuple[list[float], list[float]]:
    """Where the newest moment of a tick's inputs says the thing and the mark are, and where they
    really are, as the robot is told them: no farther than `TOLD_M`."""
    told = [
        tick["inputs"][i]
        for i, (ago, part, _) in enumerate(dump["names"])
        if ago == 0 and part in ("thing", "mark")
    ]
    true = []
    for at in (tick["really"][:3], tick["really"][3:]):
        by = min(1.0, TOLD_M / max(math.hypot(at[0], at[1]), 1e-6))
        true += [at[0] * by, at[1] * by, at[2]]
    return told, true


def trace(dump: dict[str, Any], every: int = 25) -> list[str]:
    """Every so many decisions: what it believed, and how far that was from the truth."""
    lines = ["  time held | thing told (really) | mark told (really) | thing off cm | mark off cm"]

    def both(told: list[float], true: list[float]) -> str:
        return (
            " ".join(f"{a:+.2f}" for a in told) + " (" + " ".join(f"{a:+.2f}" for a in true) + ")"
        )

    for tick in dump["ticks"][::every]:
        if not tick["really"]:
            continue
        told, true = believed(dump, tick)
        off = [100 * math.dist(told[i : i + 3], true[i : i + 3]) for i in (0, 3)]
        lines.append(
            f"{tick['time']:6.1f} {int(tick['held']):4} | {both(told[:3], true[:3])} | "
            f"{both(told[3:], true[3:])} | {off[0]:5.1f} | {off[1]:5.1f}"
        )
    return lines


def release(dump: dict[str, Any], after_s: float = 6.0) -> str:
    """Where the thing and the mark really were, and where it believed the mark, when it let go
    of the thing near the mark."""
    was, ticks = False, [t for t in dump["ticks"] if t["really"]]
    for i, tick in enumerate(ticks):
        mark = tick["really"][3:]
        if was and not tick["held"] and tick["time"] > after_s and math.hypot(*mark[:2]) < 1.2:
            before = ticks[max(0, i - 3)]
            told, true = believed(dump, before)
            off = math.hypot(told[3] - true[3], told[4] - true[4])
            return (
                f"lets go at {tick['time']:.1f} s; the thing "
                f"{100 * math.dist(before['really'][:3], before['really'][3:]):.0f} cm from the "
                f"mark; it believed the mark {100 * off:.0f} cm aside of where it was and "
                f"{100 * (told[5] - true[5]):+.0f} cm above, and the thing "
                f"{100 * math.dist(told[:3], told[3:]):.0f} cm from the mark"
            )
        was = tick["held"]
    return "never lets go near the mark"


def rows(dump: dict[str, Any], start_s: float, end_s: float, held: bool | None) -> torch.Tensor:
    """The inputs of the dump's decisions in that time, with `held` only those that touched the
    thing or did not."""
    kept = [
        t["inputs"]
        for t in dump["ticks"]
        if start_s <= t["time"] <= end_s and held in (None, t["held"])
    ]
    return torch.tensor(kept).reshape(-1, dump["inputs"])


def practised(env: Any, pilot: Pilot, when: str, start: str = "far", **how: Any) -> torch.Tensor:
    """What the student got in the moments of practice that `WHEN` picks. `how` as for `rollout`."""
    kept, ok = [], torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for moment in rollout(env, pilot, start, carrying, **how):
        kept.append(moment.seen[ok])
        ok = WHEN[when](moment.at) & ~moment.done
    return torch.cat(kept)


def compare(
    dump: dict[str, Any], exam: torch.Tensor, practice: torch.Tensor, top: int = 25
) -> list[str]:
    """The inputs of the newest moment that differ most between exam and practice, in spreads of
    practice; and how much each picture shows."""
    mean, std = practice.mean(0), practice.std(0)
    there = exam.mean(0)
    z = (there - mean) / std.clamp(min=0.02)
    named = dump["names"]
    newest = [i for i, (ago, part, _) in enumerate(named) if ago == 0 and "picture" not in part]
    lines = [f"{'newest moment':40} {'exam':>8} {'practice':>9} {'spread':>7} {'spreads off':>12}"]
    for i in sorted(newest, key=lambda i: -abs(float(z[i])))[:top]:
        label = f"{named[i][1]} {named[i][2]}"
        lines.append(f"{label:40} {there[i]:+8.3f} {mean[i]:+9.3f} {std[i]:7.3f} {z[i]:+12.1f}")
    for ago in range(PICTURES):
        for part in ("wide picture", "middle picture"):
            mine = [i for i, (a, p, _) in enumerate(named) if (a, p) == (ago, part)]
            lines.append(
                f"{part} {ago}: exam mean {exam[:, mine].mean():.3f}, nothing seen in "
                f"{100 * (exam[:, mine] == 0).float().mean():.0f} % | practice mean "
                f"{practice[:, mine].mean():.3f}, nothing seen in "
                f"{100 * (practice[:, mine] == 0).float().mean():.0f} %"
            )
    return lines


def answers(
    dump: dict[str, Any], network: Any, exam: torch.Tensor, practice: torch.Tensor
) -> list[str]:
    """How much the network's answer to the exam's inputs changes when one part of them is put at
    practice's mean: which part's difference matters."""
    groups: dict[str, list[int]] = {}
    for i, (_, part, _) in enumerate(dump["names"]):
        groups.setdefault("pictures" if "picture" in part else part, []).append(i)
    mean = practice.mean(0)
    with torch.no_grad():
        base = network(exam)
        lines = [
            f"mean size of an action: exam {base.abs().mean():.3f}, "
            f"practice {network(practice).abs().mean():.3f}"
        ]
        for part, mine in groups.items():
            changed = exam.clone()
            changed[:, mine] = mean[mine]
            off = (network(changed) - base).abs().mean()
            lines.append(f"  with practice's mean {part:9}: the actions change by {off:.3f}")
    return lines
