"""All terrain, walked as a human does: the stations of the example's arenas (`src/arenas`, written
by `--export` and read by `layouts.py`) instead of the agility course's own. Bars and tunnels,
which need a crouch, are left out.

    cargo run --release -- --export layouts.json --seeds 0..1000
    python -m training.gpu.train configs/humanoid-terrain.toml --robot ROBOT.json \\
        --name terrain-1 --resume runs/human-1/model.pt
"""

import math
import os
from typing import Any

import torch
from tensordict import TensorDict

from training.gpu import preflight
from training.gpu.agility import BEYOND_M, STATIONS, tops
from training.gpu.places import AWAY
from training.gpu.practice import layouts
from training.gpu.practice.human import DOWN_M, Human
from training.gpu.robots import rotation
from training.gpu.stairs import LOOK_RAD

LEFT_OUT = ("crouch",)
"""Gaits of stations that another practice teaches."""
AHEAD_M = 0.5
"""It aims at the point this far ahead on its path."""
NEAR_M = (0.3, 1.0)
"""Where a station begins for those that start from standing right before it."""
EDGE_M = 0.02
"""Ground this much higher ahead of a foot is an edge."""
REACH_M = (0.05, 0.1, 0.15, 0.2)
"""Where ahead of its toes a swinging foot looks for one."""
CLEAR_M = 0.04
"""How far over an edge ahead a swinging foot should be."""
SLOW = ("balance",)
"""Stations with this gait are walked, not run."""


class Terrain(Human):
    """The student in the example's own simulator loses what the teacher here has: some robots get
    their actions a decision late, and drives that are weaker than they say."""

    SLABS = layouts.BOXES
    REWARD = Human.REWARD | {"clearance": -3.0}

    def __init__(
        self,
        *args: Any,
        layouts_file: str,
        near: float = 0.5,
        late: float = 0.3,
        weak: float = 0.8,
        **more: Any,
    ) -> None:
        """`layouts_file`: what `--export` wrote. `near`: the share that starts from standing right
        before its station. `late`: the share whose actions come a decision late. `weak`: the
        least share of its torque limits that a robot gets."""
        every = layouts.load(os.path.expandvars(layouts_file))
        kept = {name: s for name, s in every.items() if s.gait not in LEFT_OUT}
        # The agility course's own first, in its order: the first is the sprint.
        self.STATIONS = tuple(
            [n for n in STATIONS if n in kept] + sorted(set(kept) - set(STATIONS))
        )
        self._near, self._late_share, self._weak = near, late, weak
        self._layouts = [kept[name] for name in self.STATIONS]
        super().__init__(*args, **more)

    def _prepare(self) -> None:
        super()._prepare()
        n, device = self.num_envs, self.device
        every = self._layouts = [
            layouts.Layouts(
                **{
                    k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in vars(s).items()
                }
            )
            for s in self._layouts
        ]
        self._first = torch.tensor([0, *[len(s.level) for s in every]], device=device).cumsum(0)

        def joined(name: str) -> torch.Tensor:
            parts = [getattr(s, name) for s in every]
            if parts[0].dim() == 3 and name in ("void", "path"):
                # As many points for every station: the last one again, and no void as (0, 0).
                most = max(p.shape[1] for p in parts)
                last = 1.0 if name == "path" else 0.0
                parts = [
                    torch.cat([p, last * p[:, -1:].repeat(1, most - p.shape[1], 1)], 1)
                    for p in parts
                ]
            return torch.cat(parts)

        self._all = {
            k: joined(k) for k in ("at", "half", "quat", "obstacle", "void", "path", "length")
        }
        self._slow = torch.tensor([s.gait in SLOW for s in every], device=device)[self.station]
        self._void = torch.zeros(n, self._all["void"].shape[1], 2, device=device)
        self._path = torch.zeros(n, self._all["path"].shape[1], 2, device=device)
        self._obstacle = torch.zeros(n, self.SLABS, dtype=torch.bool, device=device)
        self._looking = False
        self._late = torch.zeros(n, dtype=torch.bool, device=device)
        self._held_back = torch.zeros(n, self.num_actions, device=device)
        self._strength = torch.ones(n, device=device)

    def _restart(self, mask: torch.Tensor) -> None:
        r, n, device = self.robots, self.num_envs, self.device

        def between(low: float, high: float) -> torch.Tensor:
            return low + (high - low) * torch.rand(n, device=device)

        if self.any_height:
            self.level.values = torch.where(mask, between(0, 1), self.level.values)
        pick = torch.zeros(n, dtype=torch.long, device=device)
        for i, station in enumerate(self._layouts):
            pick = torch.where(
                self.station == i, self._first[i] + station.near(self.level.values), pick
            )
        near = torch.rand(n, device=device) < self._near
        start = torch.where(near, between(*NEAR_M), between(0.5, 1.4))
        along = torch.stack([torch.zeros_like(start), start], 1)
        at, half, quat = (self._all[k][pick] for k in ("at", "half", "quat"))
        at = at + torch.cat([along, torch.zeros(n, 1, device=device)], 1)[:, None]
        at[..., 2] = torch.where(self._flat[:, None], AWAY, at[..., 2])
        void = self._all["void"][pick]
        void = torch.where(
            (void[..., 1:] > void[..., :1]) & ~self._flat[:, None, None],
            void + start[:, None, None],
            0.0,
        )
        path = self._all["path"][pick] + along.flip(1)[:, None]

        rows = mask[:, None, None]
        self._at = torch.where(rows, at, self._at)
        self._half = torch.where(rows, half, self._half)
        self._turn = torch.where(rows[..., None], rotation(quat), self._turn)
        self._obstacle = torch.where(mask[:, None], self._all["obstacle"][pick], self._obstacle)
        self._void = torch.where(rows, void, self._void)
        self._path = torch.where(rows, path, self._path)
        self._end = torch.where(mask, start + self._all["length"][pick], self._end)
        r.furnish(mask, at, quat, half)

        heading = torch.where(self._flat, between(-math.pi, math.pi), between(-0.3, 0.3))
        qpos = self._stand.repeat(n, 1)
        qpos[:, 0] = between(-0.2, 0.2)
        qpos[:, 3], qpos[:, 6] = torch.cos(heading / 2), torch.sin(heading / 2)
        qpos[:, r._q] += 0.05 * torch.randn(n, self.num_actions, device=device)
        qpos[:, r.head_q[0]] = torch.where(self._flat, between(-1.5, 1.5), between(-0.1, 0.1))
        qpos[:, r.head_q[1]] = LOOK_RAD + between(-0.05, 0.05)
        r.place(mask, qpos, 0.1 * torch.randn_like(r.qvel), qpos[:, r._q].clone())
        self._own = torch.where(mask[:, None], self._wishes(), self._own)
        for values in (self._last, self._before, self._fed, self._air):
            values.masked_fill_(mask[:, None], 0.0)
        for values in (self._flying, self._best_flight, self.episode_length_buf):
            values.masked_fill_(mask, 0)
        self._begin(mask)
        self._late = torch.where(mask, torch.rand(n, device=device) < self._late_share, self._late)
        self._held_back.masked_fill_(mask[:, None], 0.0)
        if self.noise:
            share = torch.where(mask, between(self._weak, 1.0), self._strength)
            self._strength = share
            r.use(share[:, None])

    def _wishes(self) -> torch.Tensor:
        wish = super()._wishes()
        slow = 0.35 + 0.35 * torch.rand(self.num_envs, device=self.device)
        wish[:, 0] = torch.where(self._slow & ~self._flat, slow, wish[:, 0])
        return wish

    def _aim(self) -> None:
        """Towards the point a little ahead on the path."""
        r = self.robots
        ahead = (r.qpos[:, 1] + AHEAD_M)[:, None]
        along, aside = self._path.unbind(-1)
        i = ((along <= ahead).sum(1) - 1).clamp(0, along.shape[1] - 2)[:, None]
        a, b = along.gather(1, i), along.gather(1, i + 1)
        part = ((ahead - a) / (b - a).clamp(min=1e-3)).clamp(0, 1)
        goal = (aside.gather(1, i) * (1 - part) + aside.gather(1, i + 1) * part)[:, 0]
        wanted = torch.atan2(r.qpos[:, 0] - goal, torch.full_like(goal, AHEAD_M)).clamp(-0.9, 0.9)
        follow = (1.5 * (wanted - self._heading())).clamp(-0.75, 0.75)
        self._wish = self._own.clone()
        self._wish[:, 2] = torch.where(self._flat, self._own[:, 2], follow)

    def height(self, points: torch.Tensor) -> torch.Tensor:
        """Of what it can step on. The teacher also sees what is in its way."""
        at = self._at
        if not self._looking:
            at = at.clone()
            at[..., 2] = torch.where(self._obstacle, AWAY, at[..., 2])
        return tops(points, at, self._turn, self._half)

    def get_observations(self) -> TensorDict:
        self._looking = True
        obs = super().get_observations()
        self._looking = False
        return obs

    def success(self) -> torch.Tensor:
        return ~self._flat & (self.robots.qpos[:, 1] > self._end + BEYOND_M)

    def act(
        self, whole: torch.Tensor, correction: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        now = torch.where(self._late[:, None], self._held_back, whole)
        self._held_back = whole.clone()
        return super().act(now, correction)

    def _judge(
        self, whole: torch.Tensor, correction: torch.Tensor, fallen: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        """A foot that swings towards an edge is to be well above it: toes that hit an edge are
        how it falls at hurdles, gaps, kerbs and stairs."""
        reward, log = super()._judge(whole, correction, fallen)
        r = self.robots
        lowest, toes = self.feet.lowest()
        forward = torch.nn.functional.normalize(rotation(r.qpos[:, 3:7])[:, :2, 1], dim=1)
        reach = torch.tensor(REACH_M, device=self.device)
        ahead = toes[:, :, None] + reach[:, None] * forward[:, None, None]
        tops_ahead = self.height(ahead.flatten(1, 2)).unflatten(1, ahead.shape[1:3]).amax(-1)
        below = self.height(r.geom_pos[:, r.feet, :2])
        swings = lowest - below > DOWN_M
        edge = swings & (tops_ahead > below + EDGE_M)
        short = ((CLEAR_M - (lowest - tops_ahead)) / CLEAR_M).clamp(0, 1)
        part = self.weights["clearance"] * (edge * short).sum(1)
        self.parts["clearance"] = part
        log["/reward clearance"] = part.nan_to_num().mean()
        if edge.any():
            log["/clears edges by m"] = (lowest - tops_ahead)[edge].mean()
        return torch.where(fallen, reward, reward + 0.1 * part.nan_to_num()), log

    def probes(self) -> dict:
        inherited = super().probes()

        def before_an_edge() -> None:
            inherited["hanging"]()
            preflight.lift(self.robots, 0.03)

        return inherited | {"clearance": before_an_edge}

    def matters(self) -> torch.Tensor:
        """For a student that copies: the moments near an edge count three times."""
        return torch.where(self._rough & ~self._flat, 3.0, 1.0)
