"""How hard practice is, as the robot learns (ADR 0042): a `Level` for each robot, or a `StartBank`
of starts in groups. A practice's `[curriculum]` table changes the numbers; each practice keeps its
own defaults."""

from dataclasses import dataclass, replace
from typing import Any

import torch

from training.gpu.checks import known


@dataclass(frozen=True)
class Pace:
    """How a `Level` moves."""

    start: tuple[float, float] = (0.0, 0.2)
    """Where the levels begin, drawn between the two."""
    up: float = 0.1
    """After an episode that went well."""
    down: float = 0.05
    """After one that didn't."""
    target: float | None = None
    """The share of episodes that should go well: sets `down` to `up × target / (1 − target)`."""
    resumed: tuple[float, float] | None = None
    """Where they begin again for a network that comes from another run, if anywhere else."""
    redraw_at_top: bool = False
    """A robot that does well at the top goes on from anywhere."""

    def changed(self, table: dict[str, Any] | None) -> "Pace":
        return replace(self, **known(self, table or {}, "curriculum"))


class Level:
    """Each robot's difficulty from 0 to 1. It settles where `down / (up + down)` of the episodes
    go well."""

    def __init__(self, count: int, device: torch.device, pace: Pace) -> None:
        self.pace = pace
        self.up = pace.up
        self.down = pace.down
        if pace.target is not None:
            self.down = pace.up * pace.target / (1 - pace.target)
        self.values = self._between(pace.start, torch.zeros(count, device=device))
        self.went_well = torch.zeros((), device=device)
        """Of the episodes that ended lately."""

    @staticmethod
    def _between(span: tuple[float, float], like: torch.Tensor) -> torch.Tensor:
        low, high = span
        return low + (high - low) * torch.rand_like(like)

    def update(
        self, done: torch.Tensor, success: torch.Tensor, counts: torch.Tensor | None = None
    ) -> None:
        """After a step: `counts` are the robots whose episodes change their level."""
        won, lost = done & success, done & ~success
        if counts is not None:
            won, lost = won & counts, lost & counts
        self.values = (self.values + self.up * won - self.down * lost).clamp(0, 1)
        if self.pace.redraw_at_top:
            top = won & (self.values >= 1)
            self.values = torch.where(top, torch.rand_like(self.values), self.values)
        ended = (won | lost).sum()
        keep = 0.995**ended
        self.went_well = keep * self.went_well + (1 - keep) * won.sum() / ended.clamp(min=1)

    def resumed(self) -> None:
        if self.pace.resumed:
            self.values = self._between(self.pace.resumed, self.values)

    def log(self) -> dict[str, torch.Tensor]:
        return {"/level": self.values.mean(), "/level went well": self.went_well}


@dataclass(frozen=True)
class Draws:
    """How a `StartBank` draws."""

    target: float = 0.5
    """A group is learned once this share of its starts go well."""
    forget: float = 0.995
    """Of what it knew of a group, what is left after one more episode."""
    spread: float = 0.3
    """Odds shared by every group."""
    next: float = 0.5
    """For the first group that isn't learned: the groups are in order."""
    family: float = 0.4
    """For the first of each family that isn't learned."""
    resumed: float | None = 0.5
    """What a network that comes from another run knows of every group."""

    def changed(self, table: dict[str, Any] | None) -> "Draws":
        return replace(self, **known(self, table or {}, "curriculum"))


class StartBank:
    """Starts in named groups, each a row of every tensor in `rows`. Draws mostly from the groups
    that go well only sometimes, so that practice moves on as the robot learns."""

    def __init__(
        self,
        groups: list[tuple[str, dict[str, torch.Tensor]]],
        draws: Draws,
        hopes: dict[str, float] | None = None,
        families: tuple[str, ...] = (),
    ) -> None:
        self.draws, self.families = draws, families
        self.names = [name for name, _ in groups]
        self.rows = {k: torch.cat([g[k] for _, g in groups]) for k in groups[0][1]}
        device = next(iter(self.rows.values())).device
        sizes = [len(next(iter(g.values()))) for _, g in groups]
        self.sizes = torch.tensor(sizes, device=device)
        self.first = self.sizes.cumsum(0) - self.sizes
        hopes = hopes or {}
        self.success = torch.tensor([hopes.get(n, 0.0) for n in self.names], device=device)

    def odds(self) -> torch.Tensor:
        d, success = self.draws, self.success
        odds = success * (1 - success) + d.spread / len(self.names)
        odds[(success < d.target).int().argmax()] += d.next
        for family in self.families:
            fails = [i for i, n in enumerate(self.names) if n == family and success[i] < d.target]
            if fails:
                odds[fails[0]] += d.family
        return odds

    def draw(
        self, count: int, only: str | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Groups and rows for `count` starts, if `only` is given from its groups alone."""
        odds = self.odds()
        if only is not None:
            odds = odds * torch.tensor([n == only for n in self.names], device=odds.device)
        group = torch.multinomial(odds, count, replacement=True)
        within = torch.rand(count, device=group.device) * self.sizes[group]
        pick = self.first[group] + within.long().clamp(max=self.sizes[group] - 1)
        return group, {k: v[pick] for k, v in self.rows.items()}

    def learn(self, group: torch.Tensor, success: torch.Tensor) -> None:
        ended = torch.bincount(group, minlength=len(self.names))
        wins = torch.bincount(group, success, minlength=len(self.names))
        keep = self.draws.forget**ended
        self.success = keep * self.success + (1 - keep) * wins / ended.clamp(min=1)

    def resumed(self) -> None:
        if self.draws.resumed is not None:
            self.success.fill_(self.draws.resumed)

    def log(self, prefix: str) -> dict[str, torch.Tensor]:
        """For each name, the share of its starts that go well."""
        names = dict.fromkeys(self.names)
        ids = {n: [i for i, m in enumerate(self.names) if m == n] for n in names}
        return {f"{prefix}{n}": self.success[i].mean() for n, i in ids.items()}


def resumed(env: Any) -> None:
    """A network that comes from another run: every level and bank of `env` starts where such a
    network can practise."""
    for value in vars(env).values():
        if isinstance(value, Level | StartBank):
            value.resumed()
