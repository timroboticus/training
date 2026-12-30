"""What counts as fallen, gripped, lifted, placed or knelt, the same in every practice and for every
robot: feet, knees and pads are found by their roles (ADR 0035). A practice's `[checks]` table
changes the thresholds; each practice keeps its own defaults (ADR 0042)."""

from dataclasses import dataclass, fields, replace
from typing import Any, Protocol

import torch


@dataclass(frozen=True)
class Checks:
    fallen_up: float = 0.5
    """The trunk's up below this is fallen."""
    fallen_m: float = 0.0
    """So is a trunk whose origin is lower than this above the ground, 0 for no such test."""
    fallen_share: float = 0.0
    """Or lower than this share of its height when it stands."""
    head_m: float = 0.0
    """Counts the trunk's top instead, this far above the origin along its up."""
    lifted_m: float = 0.05
    """Above where a thing rested, held."""
    placed_m: float = 0.03
    """From the goal, across the floor."""
    flat_m: float = 0.005
    """A placed thing lies within this of its height when it rests."""
    calm_mps: float = 0.02
    knee_m: float = 0.02
    """A knee pad this close to the floor kneels."""
    knee_pad_m: float = 0.045
    """The knee pad's radius."""

    def changed(self, table: dict[str, Any] | None) -> "Checks":
        """With the values of a `[checks]` table."""
        return replace(self, **known(self, table or {}, "checks"))


def known(defaults: Any, table: dict[str, Any], name: str) -> dict[str, Any]:
    """The values of a TOML table for a dataclass, which has every key."""
    names = {f.name for f in fields(defaults)}
    unknown = sorted(set(table) - names)
    if unknown:
        raise ValueError(f"[{name}] has no {', '.join(unknown)}: it has {', '.join(sorted(names))}")
    return {k: tuple(v) if isinstance(v, list) else v for k, v in table.items()}


class Moving(Protocol):
    qpos: torch.Tensor
    qvel: torch.Tensor


class Body(Moving, Protocol):
    @property
    def up(self) -> torch.Tensor: ...


FAST = 200.0
"""A speed, in m/s or rad/s, that nothing here really reaches."""


def faults(r: Moving) -> dict[str, torch.Tensor]:
    """How the simulation of each robot went wrong, if it did: one way for each robot."""
    lost = ~torch.isfinite(r.qpos).all(1)
    return {"not finite": lost, "too fast": ~lost & ~(r.qvel.abs().amax(1) < FAST)}


def broken(r: Moving) -> torch.Tensor:
    """The simulation of these robots went wrong."""
    return torch.stack(list(faults(r).values())).any(0)


def fallen(
    r: Body,
    checks: Checks,
    ground: torch.Tensor | float = 0.0,
    low_m: torch.Tensor | float | None = None,
    stand_m: float = 0.0,
) -> torch.Tensor:
    """Broken, tilted too far, or too low over the `ground` below the trunk. `low_m` takes the place
    of `checks.fallen_m` where that depends on the place."""
    up = r.up[:, 2]
    out = broken(r) | (up < checks.fallen_up)
    low = checks.fallen_m if low_m is None else low_m
    if checks.fallen_share:
        low = checks.fallen_share * stand_m
    if isinstance(low, torch.Tensor) or low:
        height = r.qpos[:, 2] - ground
        if checks.head_m:
            height = height + checks.head_m * up
        out = out | (height < low)
    return out


def pads(r: Any) -> torch.Tensor:
    """Of each hand, a pad of the fixed finger and one of the moving finger: hands × 2 geoms."""
    return torch.stack(r.pads)


def pads_touching(r: Any, things: torch.Tensor) -> torch.Tensor:
    """For each robot, hand and pad, whether it touches one of `things`."""
    ours = pads(r)
    return r.pairs_touch(ours.flatten(), things).reshape(r.count, *ours.shape)


def gripped(touching: torch.Tensor) -> torch.Tensor:
    """A hand holds a thing between all its pads or fingers: robots × hands × pads."""
    return touching.all(-1).any(-1)


def lifted(risen_m: torch.Tensor, held: torch.Tensor, checks: Checks) -> torch.Tensor:
    """Held, and higher than where it rested."""
    return held & (risen_m > checks.lifted_m)


def placed(
    off_m: torch.Tensor,
    over_m: torch.Tensor,
    touched: torch.Tensor,
    speed_mps: torch.Tensor,
    checks: Checks,
) -> torch.Tensor:
    """At the goal, lying (`over_m` is its bottom over where it rests), let go of and still."""
    there = off_m < checks.placed_m
    lies = over_m.abs() < checks.flat_m
    return there & lies & ~touched & (speed_mps < checks.calm_mps)


def knees(r: Any) -> torch.Tensor:
    """What each leg kneels on: one shape."""
    found = [leg["knee"] for leg in r.roles.legs]
    if not all(len(k) == 1 for k in found):
        raise ValueError("kneeling needs a knee of one shape on each leg")
    return torch.tensor([r.host.geom(k[0]).id for k in found], device=r.device)


def knelt(r: Any, checks: Checks, at: torch.Tensor | None = None) -> torch.Tensor:
    """For each robot and leg, whether its knee is down: `at` are the knees' heights, if known."""
    heights = r.geom_pos[:, knees(r), 2] if at is None else at
    return heights - checks.knee_pad_m < checks.knee_m


def weights(defaults: dict[str, float], table: dict[str, float] | None) -> dict[str, float]:
    """A practice's reward weights, by term, with those of its `[reward]` table."""
    unknown = sorted(set(table or {}) - set(defaults))
    if unknown:
        raise ValueError(f"[reward] has no {', '.join(unknown)}: it has {', '.join(defaults)}")
    return defaults | (table or {})
