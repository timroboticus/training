"""How the tries of a practice that carries a thing to a mark (`whole`) go and end.

The stages are those that the Rust exam's verdicts tell apart (`examples/humanoid/src/tasks.rs` in
the root), so that a practice and an exam can stand side by side. Each is counted for a try that got
that far or further."""

from collections import Counter
from typing import Any

import torch
from robots_gym.scenarios import likely_range

from training.gpu import checks as check
from training.gpu.diagnose.rollout import Moment, Pilot, rollout
from training.gpu.preflight import body
from training.gpu.whole import TOLD_AT_M

STAGES = (
    "reached", "touched", "gripped", "lifted", "carried", "let go near the mark", "placed",
    "stayed",
)  # fmt: skip
NEAR_M = 1.0
"""Let go further from the mark than this, the exam calls it lost on the way."""
FAULTS = ("physics fault: not finite", "physics fault: too fast")
CAUSES = (
    "stayed", *FAULTS, "fell: tilted", "fell: low", "dropped", "moved off its mark", "out of time",
)  # fmt: skip
SHARES = torch.tensor([0.1, 0.5, 0.9])


def carrying(env: Any) -> dict[str, torch.Tensor]:
    """What the funnel goes by. Touching is by the pads of the hands only; the exam counts any
    part of the robot."""
    s = env._state()
    thing, held = s["thing"], s["gripped"]
    off = env._hands() - thing[:, None]
    nearest = off[torch.arange(len(off)), off.norm(dim=-1).argmin(1)]
    return {
        "stood": env._local(thing)[:, :2].norm(dim=1),
        "touched": s["touching"].flatten(1).any(1),
        "gripped": held,
        "lifted": check.lifted(s["bottom"] - s["ground"], held, env.checks),
        "off": s["off"],
        "placed": s["placed"],
        "hand": env._local(nearest, offset=False),
        **moving(env),
    }


def moving(env: Any) -> dict[str, torch.Tensor]:
    """What tells a real fall from physics that went wrong, for any practice with legs."""
    r = body(env)
    speeds = r.qvel.abs().nan_to_num(nan=0.0)
    things = torch.stack([speeds[:, v : v + 3].norm(dim=1) for v in r.thing_v.tolist()], 1)
    return {
        **check.faults(r),
        "tilted": r.up[:, 2] < env.checks.fallen_up,
        "fastest": speeds.amax(1),
        "fastest dof": speeds.argmax(1),
        "thing_mps": things.amax(1) if things.shape[1] else torch.zeros_like(speeds[:, 0]),
    }


class Funnel:
    """Counts the first tries of a rollout that `carrying` measured, or `moving`: then only how
    they ended."""

    def __init__(self, env: Any) -> None:
        n, device = env.num_envs, env.device
        self.count, self.host = n, body(env).host
        self.ever = {s: torch.zeros(n, dtype=torch.bool, device=device) for s in STAGES}
        self.cause = torch.full((n,), -1, device=device)
        self.fastest = torch.zeros(n, device=device)
        self.thing_mps = torch.zeros(n, device=device)
        self.dofs: Counter[str] = Counter()
        empty = torch.full((n, 3), float("nan"), device=device)
        self.hand = {"first touch": empty.clone(), "first grip": empty.clone()}
        self.stood = empty[:, 0].clone()

    def add(self, m: Moment) -> None:
        self.count_ends(m)
        at, first, ever = m.at, m.first, self.ever
        if "off" not in at:
            return
        for when, name in (("first touch", "touched"), ("first grip", "gripped")):
            new = first & at[name] & ~ever[name]
            self.hand[when][new] = at["hand"][new]
            if name == "touched":
                self.stood[new] = at["stood"][new]
        near = at["off"] < NEAR_M
        ever["let go near the mark"] |= first & ever["lifted"] & ~at["touched"] & near
        ever["carried"] |= first & at["lifted"] & near
        ever["reached"] |= first & (at["stood"] < TOLD_AT_M)
        for name in ("touched", "gripped", "lifted", "placed"):
            ever[name] |= first & at[name]

    def count_ends(self, m: Moment) -> None:
        at, ends = m.at, m.ends()
        fell = ends.get("fell", torch.zeros_like(m.done))
        self.ever["stayed"] |= ends["won"]
        found = {
            "stayed": ends["won"],
            FAULTS[0]: fell & at["not finite"],
            FAULTS[1]: fell & at["too fast"],
            "fell: tilted": fell & at["tilted"],
            "fell: low": fell,
            "dropped": ends.get("dropped", torch.zeros_like(fell)),
            "moved off its mark": ends.get("moved", torch.zeros_like(fell)),
            "out of time": ends["late"],
        }
        left = m.done & m.first
        for i, name in enumerate(CAUSES):
            self.cause[left & found[name]] = i
            left = left & ~found[name]
        for mine, name in ((self.fastest, "fastest"), (self.thing_mps, "thing_mps")):
            mine.copy_(torch.where(m.first, torch.maximum(mine, at[name]), mine))
        for dof in at["fastest dof"][found[FAULTS[1]]].tolist():
            self.dofs[self.host.joint(int(self.host.dof_jntid[dof])).name] += 1

    def stages(self) -> dict[str, int]:
        """How many tries got to each stage or beyond it."""
        got = torch.stack([self.ever[s] for s in STAGES])
        beyond = got.flip(0).cumsum(0).flip(0) > 0
        return dict(zip(STAGES, beyond.sum(1).tolist(), strict=True))

    def furthest(self) -> torch.Tensor:
        """For each try, the last of `STAGES` it got to, -1 for none."""
        got = torch.stack([self.ever[s] for s in STAGES]).int()
        last = len(STAGES) - 1 - got.flip(0).argmax(0)
        return torch.where(got.any(0), last, -1)

    def causes(self) -> dict[str, tuple[int, dict[str, int]]]:
        """How many tries ended each way, and how far those had got."""
        found, furthest = {}, self.furthest()
        for i, name in [*enumerate(CAUSES), (-1, "did not end")]:
            mine = self.cause == i
            got = Counter(furthest[mine].tolist())
            far = {"nothing" if s < 0 else STAGES[s]: n for s, n in sorted(got.items())}
            if mine.any():
                found[name] = (int(mine.sum()), far)
        return found

    def faults(self) -> int:
        return sum(n for name, (n, _) in self.causes().items() if name in FAULTS)


def funnel(env: Any, pilot: Pilot, start: str | None, **how: Any) -> Funnel:
    """`how` as for `rollout`. A practice that carries nothing gets its ends counted only."""
    found = Funnel(env)
    measure = carrying if hasattr(env, "_mark") else moving
    for moment in rollout(env, pilot, start, measure, **how):
        found.add(moment)
    return found


def share(hits: int, total: int) -> str:
    """With where the share likely is (Wilson's 95 % range)."""
    low, high = likely_range(hits, total)
    return f"{100 * hits / max(total, 1):3.0f} % ({100 * low:.0f}-{100 * high:.0f})"


def spread(values: torch.Tensor, scale: float = 1.0, form: str = "+.0f") -> str:
    """The values below which 10, 50 and 90 % lie."""
    values = values[~values.isnan()].float()
    if not len(values):
        return "-"
    return " / ".join(format(scale * float(q), form) for q in torch.quantile(values, SHARES))


def stage_table(columns: dict[str, tuple[int, dict[str, int]]]) -> list[str]:
    """Funnels side by side: for each, how many tries and how many got to each stage."""
    lines = [f"{'':22}" + "".join(f"{name[:27]:>29}" for name in columns)]
    lines.append(f"{'tries':22}" + "".join(f"{n:>29}" for n, _ in columns.values()))
    for stage in STAGES:
        cells = [share(got[stage], n) if stage in got else "-" for n, got in columns.values()]
        lines.append(f"{stage:22}" + "".join(f"{c:>29}" for c in cells))
    return lines


def cause_lines(found: Funnel) -> list[str]:
    lines = ["how the tries ended, and how far those had got:"]
    for name, (n, far) in found.causes().items():
        got = ", ".join(f"{stage} {count}" for stage, count in far.items())
        lines.append(f"  {name:26} {share(n, found.count)}   {got}")
    return lines


def hand_lines(hand: dict[str, torch.Tensor], stood: torch.Tensor) -> list[str]:
    """Where the nearest hand is from the thing's middle, as the exam's story tells it."""
    lines = []
    for when, off in hand.items():
        n = int((~off[:, 0].isnan()).sum())
        ahead, left, above = (spread(off[:, i], 100) for i in range(3))
        lines.append(
            f"{when} ({n}): hand from the thing's middle, cm, 10 / 50 / 90 %: "
            f"ahead {ahead} | left {left} | above {above}"
        )
    lines.append(f"standing at the first touch, m: {spread(stood, form='.2f')}")
    return lines


def physics_line(name: str, found: Funnel) -> str:
    causes = found.causes()
    lost, fast = (causes.get(f, (0, {}))[0] for f in FAULTS)
    tilted = causes.get("fell: tilted", (0, {}))[0]
    dofs = ", ".join(f"{joint} {n}" for joint, n in found.dofs.most_common(3))
    return (
        f"{name:28} physics faults {share(lost + fast, found.count)} (not finite {lost}, "
        f"too fast {fast}) | fell by tilt {share(tilted, found.count)} | fastest thing "
        f"{float(found.thing_mps.max()):.0f} m/s, over 10 m/s in "
        f"{share(int((found.thing_mps > 10).sum()), found.count)} | fastest of anything "
        f"{float(found.fastest.max()):.0f} m/s or rad/s" + (f" | too fast: {dofs}" if dofs else "")
    )
