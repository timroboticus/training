"""Reads the layouts of the arenas' fixed stations, which `examples/humanoid` writes with

    cargo run --release -- --export layouts.json --seeds 0..1000

One source: `src/arenas/` builds the stations, for the practice here and for the exam and the
window there.

The file is one JSON object:

    {"lane_m": 1.6,
     "stations": {NAME: {"gait": "walk" | "crouch" | "leap" | "balance",
                         "layouts": [LAYOUT, ...]}, ...}}

    LAYOUT = {"level": 0..1, "seed": int,
              "length": metres from where the station begins to where it ends,
              "boxes": [[x, y, z, hx, hy, hz, qw, qx, qy, qz], ...],   at most 24
              "obstacle": [0 | 1, ...],                                one for each box
              "void": [[from, to], ...],
              "path": [[along, aside], ...]}

Frame: x to the right, y ahead along the lane, z up. The station begins at y = 0 on a floor at z =
0, and the lane is `lane_m` wide around x = 0. A box has its middle, its half sizes along its own
axes, and its turn as a quaternion. `obstacle` is 1 for a box that is in the way (a bar, a wall)
and 0 for one to step on. Between `from` and `to` along the lane the bare floor is out of bounds.
`path` is what to follow: `aside` is x, to the right; it begins at along 0 and ends at `length`.
Seeds are below 1 000 000: the exam has those from there on.

NAME is one of sprint, hurdles, slabs, boxes, gaps, ramps, beam, stones, stairs, kerbs, rubble,
sideslope, zigzag, bars, tunnel, leap, slalom, corridor. The shape of a station depends on the
seed, its measures on the level, so the same seed at another level is the same station, easier or
harder.

Beside `stations`, the file has the stations with something to carry, which `load` here does not
read:

    {"lead_m": [1.0, 1.4], "between_m": 1.0, "seed_step": 7919, "floor_friction": 0.7,
     "carrying": {NAME: {"layouts": [CARRY, ...]}, ...}}

    CARRY = LAYOUT, without the limit of 24 boxes, and
            "what": ["table" | "shelf" | "mat" | "pallet", ...],   one for each box
            "friction": [number, ...],                             one for each box
            "thing": {"name": "parcel" | "box" | "floor",
                      "at": [x, y, z],          its middle as it stands at first
                      "half": [hx, hy, hz],     half its size, in the same frame; it is not turned
                      "kg": number, "friction": number,
                      "both_hands": bool,       too wide for one gripper
                      "within": metres from its mark, level, that still count} | null,
            "mark": [x, y, z] | null             where the middle of its bottom should end

NAME is one of warehouse, pickup, dropoff, box, floor. A `pickup` has no mark and a `dropoff` no
thing: in a lane `pickup+...+dropoff` the thing goes to the mark of the next dropoff. A lane begins
with `lead_m` of floor (drawn from the seed), has `between_m` of floor between two stations, and
its station number i (from 0) has the seed of the lane plus i times `seed_step`. A thing is in its
place when its middle is within `within` of the mark, level, its middle no higher than 1 cm above
`mark` z + hz and no lower than 5 mm above `mark` z, and nothing of the robot touches it, for 1 s.
The exam passes a try if that holds for every thing and the robot never fell. A `box` is 0.3 kg at
level 0 and 1 kg at level 1; nothing else of these stations depends on the level but the mats of
the warehouse.

Changed 2026-12-23: bars and tunnel are clear from 1.05 m (level 0) down to 0.94 m (level 1), plus
up to 3 cm by the seed; they were 0.80 to 0.62 m, lower than the motors can hold the robot.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import torch

BOXES = 24
AWAY_M = -100.0
"""z of the boxes that only fill a row up."""


@dataclass
class Layouts:
    """One station, `n` layouts sorted by level. Rows with fewer boxes are filled with tiny boxes
    far below the floor, with fewer points with their last point again, with fewer voids with (0,
    0)."""

    gait: str
    level: torch.Tensor  # n
    seed: torch.Tensor  # n
    length: torch.Tensor  # n
    at: torch.Tensor  # n × 24 × 3
    half: torch.Tensor  # n × 24 × 3
    quat: torch.Tensor  # n × 24 × 4, (w, x, y, z)
    obstacle: torch.Tensor  # n × 24, bool
    count: torch.Tensor  # n, boxes that are there
    void: torch.Tensor  # n × voids × 2
    path: torch.Tensor  # n × points × 2

    def near(self, level: torch.Tensor) -> torch.Tensor:
        """A random layout for each level asked for, of the 16 nearest in level."""
        at = torch.searchsorted(self.level, level.to(self.level.device).contiguous())
        at = at + torch.randint_like(at, -8, 8)
        return at.clamp(0, len(self.level) - 1)


def load(file: str | Path, device: str | torch.device = "cpu") -> dict[str, Layouts]:
    stations = json.loads(Path(file).read_text())["stations"]
    return {name: _station(s, torch.device(device)) for name, s in stations.items()}


def _station(station: dict, device: torch.device) -> Layouts:
    rows = sorted(station["layouts"], key=lambda row: row["level"])
    n = len(rows)
    voids = max(1, *(len(row["void"]) for row in rows))
    points = max(len(row["path"]) for row in rows)
    boxes = torch.zeros(n, BOXES, 10)
    boxes[..., 2], boxes[..., 3:6], boxes[..., 6] = AWAY_M, 0.01, 1.0
    obstacle = torch.zeros(n, BOXES, dtype=torch.bool)
    void, path = torch.zeros(n, voids, 2), torch.zeros(n, points, 2)
    for i, row in enumerate(rows):
        count = len(row["boxes"])
        if count > BOXES:
            raise ValueError(f"a layout with {count} boxes; the most is {BOXES}")
        if count:
            boxes[i, :count] = torch.tensor(row["boxes"])
            obstacle[i, :count] = torch.tensor(row["obstacle"], dtype=torch.bool)
        if row["void"]:
            void[i, : len(row["void"])] = torch.tensor(row["void"])
        way = torch.tensor(row["path"])
        path[i, : len(way)], path[i, len(way) :] = way, way[-1]

    def column(key: str, kind: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.tensor([row[key] for row in rows], dtype=kind, device=device)

    boxes = boxes.to(device)
    return Layouts(
        gait=station["gait"],
        level=column("level"),
        seed=column("seed", torch.long),
        length=column("length"),
        at=boxes[..., :3].contiguous(),
        half=boxes[..., 3:6].contiguous(),
        quat=boxes[..., 6:].contiguous(),
        obstacle=obstacle.to(device),
        count=torch.tensor([len(row["boxes"]) for row in rows], device=device),
        void=void.to(device),
        path=path.to(device),
    )
