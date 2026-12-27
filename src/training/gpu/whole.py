"""One network for the whole body: it carries a thing from one table to a mark on another, and
moves every joint itself, legs, arms, grippers and head. Nothing tells it when to reach, grip, walk
or let go. This is the teacher: it knows where everything is.

Tries begin at every stage of the job (far away, at the table, gripped, carrying, over the mark), so
that the late stages are learned before the early ones lead to them. Some begin where a try has gone
wrong (`missed`, `lying`, `nudged`), and some go on after the thing is placed (`linger`).
"""

import copy
import math
from dataclasses import replace
from importlib import resources
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import torch
from tensordict import TensorDict

from training.gpu import checks as check
from training.gpu import preflight
from training.gpu.contract import HUMANOID, WHOLE, walk_row, whole_row
from training.gpu.curriculum import Level, Pace
from training.gpu.getup import standing
from training.gpu.kneel import quat_mul
from training.gpu.layout import Mirror, Observed, Row, flipped, negated, same, signs
from training.gpu.layout import mirrored as mirrored
from training.gpu.prior import Prior, clips
from training.gpu.robots import (
    DECISION_HZ,
    PHYSICS_HZ,
    Network,
    Robots,
    ahead_left_up,
    body_joints,
    mirrored_joints,
    rotation,
)
from training.gpu.spread import ROBOTS
from training.gpu.stairs import MOST as WALK_MOST
from training.gpu.stairs import WALK_RAD
from training.gpu.table import grippers, width_m, yaw_quat

STEP_RAD = WHOLE["whole_step_rad"]
"""How far an action of 1 moves a joint's target in one decision."""
MOST = WHOLE["whole_most"]
PRESS_RAD = WHOLE["whole_press_rad"]
# An arm's joint may be told this far past its end, so that its motor can bear a load there:
# the motor pulls by how far the joint is from what it is told.
ARM_PRESS_RAD = WHOLE["whole_arm_press_rad"]
# How far away the robot is told that a place is, at most (m).
TOLD_M = WHOLE["whole_told_m"]
JAW_RAD_S = 3.0
"""How fast the grippers' servos are told to turn, as the program of robots-gym does."""
KINDS = ("far", "at", "gripped", "carry", "over", "let", "grasp", "short", "missed", "placed")
"""Where a try begins."""
FAR, AT, GRIPPED, CARRY, OVER, LET, GRASP, SHORT, MISSED, PLACED = range(10)
MISSED_M, MISSED_FAR_M = (0.05, 0.13), 0.1
"""How far from the pads of a hand that has just missed it the thing is, and how much further for a
quarter of them: out of the arm's easy reach from where the robot stands."""
NUDGE_AT_M, NUDGE_M = 0.08, (0.03, 0.08)
"""How near a hand comes to a thing before the thing is nudged, and how far that moves it."""
LINGER_S = 5.0
"""How long a try that lingers goes on after the thing has stood on its mark for a second."""
TOLD_OFF_M = (0.015, 0.015, 0.01)
# It is told the places again when it first comes this near one, as `Told::Near` of the example.
TOLD_NEAR_M = 1.0
SEES_RAD, SEES_M, SEEN_OFF_M = math.radians(25), 2.0, 0.01
"""How far off its camera's axis and how far away it sees the thing and the mark, and how wrong."""
# And the mark once more this near it: a metre of steps is reckoned 7 cm wrong in the example.
TOLD_AT_M = 0.6
# Of the tries that begin over the mark, the share with the mark this far along the table: a thing
# put down beside its mark has to be taken again.
ASIDE, ASIDE_M = 0.3, 0.15
"""How wrong the places that it is told may be, each way."""
DRIFT = 0.08
"""And how much further off its own reckoning takes them, for each metre that it walks."""
TURN_DRIFT_RAD_S = 0.004
"""How fast its reckoning of where it faces may drift: the gyro's bias, which it adds up."""
# No higher than the arenas' tables (0.3 to 0.6 m) and the arm: from a table whose top is
# at 0.7 m it grips the thing in 2 of 100 tries.
TOP_M = (0.3, 0.62)
TABLE_HALF_M = ((0.2, 0.5), (0.2, 0.35))
"""Across and deep."""
THING_HALF_M = ((0.025, 0.03), (0.02, 0.03), (0.037, 0.044))
IN_M = (0.05, 0.2)
"""From a table's near edge to the thing's middle."""
SENSED = (
    ("thing", 3), ("mark", 3), ("gyro", 3), ("down", 3),
    ("angles", 0), ("speeds", 0), ("told", 0), ("last", 0),
)  # fmt: skip
"""The parts of the row of `Whole.senses`, in order: each one's size, 0 for one number a joint."""
AISLE_M = (0.45, 0.6)
"""From the middle of an aisle to the edge of a table that faces it: 0.5 m in the arenas."""
APART_M = 0.12
"""From a table to the middle of any part of the robot that is no higher, where a try begins."""
# From the trunk to a table's edge, at least. It was 0.2 until the name was given a second time
# further down, for the thing above its table; the networks kept since practised with that 0.05.
CLEAR_M = 0.05
PRESS_M = 0.01
OWN_GRIP = {
    "turn_rad": 0.35,
    "out_m": (0.005, 0.028),
    "pads_up_m": (-0.005, 0.015),
    "shut_rad": 0.5,
}
"""How a thing sits in a hand that took it by itself, measured over the exam's grips: turned between
the pads by up to so much, its middle so far out towards the jaw's mouth, the pads so far above its
middle, and the jaw told so much further shut than where it touches."""
SETTLE_STEPS = 3
"""For so many decisions a try that begins with the thing in the hand has the thing's weight borne:
a jaw is slow, and where it begins touching, the contact first pushes it open."""
CLASP_M = (0.04, 0.115, 6)
"""The widths of thing, from the least to the greatest and how many, that `holds` works out a jaw's
angle for."""
"""A gripper that holds is told to be this much narrower than the thing."""
STAND_OFF_M = 0.15
"""How near a table's edge the walk takes the trunk."""
TUCKED_M = (0.32, 0.15, 0.12)
"""Where it carries a thing: ahead of the trunk, to the side of the hand, and at the most this
far above the trunk's origin."""
OFF_TABLE_M = 0.05
"""How far above its table a thing is clear of it, and for how many steps before the legs go."""
CLEAR_STEPS = 8
# From the middle of a pad to the side of a thing that it presses on.
PAD_M = 0.01
GRIP = (1.5, 0.6)
"""The thing's friction against the pads, at the lowest level and at the highest."""
EASE_STEPS = (10, 20)
"""The guide waits this many steps at the start of a try, then takes this many to reach its pace."""
SAG_M = 0.1
"""About how far a stretched arm sinks with the thing in its hand, when told no higher."""
HAND_AT_M = 0.12
"""How near the thing a hand is at it."""
ARM_REACH_M = (0.27, 0.5)
"""How far ahead of the trunk a hand reaches a thing on a table."""
HAND_ASIDE_M = (0.05, 0.3)
"""How far to the side of the trunk a hand reaches a thing with ease: in front of a shoulder. Nearer
the middle the arm cannot hold its pads level; the elbow's roll is at its end there."""
GRASP_M = 0.42
"""How far ahead of the trunk a thing is easy to grip."""
REACH_M = 0.4
"""Nearer than this, the trunk need not come."""
DOWN_M = 0.045
"""A foot whose middle is lower than this stands."""
LOW_M = 0.15
"""A thing whose middle is lower than this lies on the floor: out of reach over straight legs."""
FLOOR_AHEAD_M, FLOOR_ASIDE_M = (-0.05, 0.2), (0.17, 0.3)
"""Where a hand reaches a thing on the floor with the legs bent: ahead of the trunk, and to that
hand's side. Nearer the middle the knees are in the way."""
FLOOR_LANE_M = (0.25, 0.45)
"""How far from the middle of an aisle a thing lies on its floor, as in the arenas."""
HAND_OVER_FLOOR_M = 0.08
"""How far above the floor the pads of a hand that hangs are, when the trunk is low enough."""


def sides(device: Any) -> Mirror:
    """Points of the left and the right side, ahead, left and up: they swap, and left turns."""
    across = torch.tensor([1.0, -1, 1], device=device)
    return lambda v: (v.unflatten(-1, (2, 3)).flip(-2) * across).flatten(-2)


def hands_pads(values: torch.Tensor) -> torch.Tensor:
    """Two numbers for each hand: the hands swap."""
    return values.unflatten(-1, (2, 2)).flip(-2).flatten(-2)


def turned(way: torch.Tensor, by: torch.Tensor) -> torch.Tensor:
    """Directions on the floor plan, turned left."""
    cos, sin = torch.cos(by), torch.sin(by)
    return torch.stack([way[:, 0] * cos - way[:, 1] * sin, way[:, 0] * sin + way[:, 1] * cos], 1)


def on_its_side(place: torch.Tensor, yaw: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    """Where and how a thing lies on its side that would stand at `place`, turned by `yaw`."""
    turn = yaw_quat(yaw) * math.sqrt(0.5)
    flat = torch.stack([turn[:, 0], turn[:, 0], turn[:, 3], turn[:, 3]], 1)
    low = place[:, 2] - half[:, 2] + half[:, 1]
    return torch.cat([place[:, :2], low[:, None], flat], 1)


def over_table(table: torch.Tensor, point: torch.Tensor, inside_m: float = 0.0) -> torch.Tensor:
    """Whether a point is over a table (its middle, yaw, top, half across and deep), at least
    `inside_m` from its edges."""
    off = point[:, :2] - table[:, :2]
    cos, sin = torch.cos(table[:, 2]), torch.sin(table[:, 2])
    across = off[:, 0] * cos + off[:, 1] * sin
    deep = -off[:, 0] * sin + off[:, 1] * cos
    return (across.abs() < table[:, 4] - inside_m) & (deep.abs() < table[:, 5] - inside_m)


def clasp(
    host: Any, data: Any, jaw: int, limits: tuple[float, float], pads: np.ndarray, thing: int
) -> tuple[list[float], list[float]]:
    """For each width of `CLASP_M`, the angle of a jaw at which the hand as it is in `data` just
    touches an upright thing that wide on both sides, and how far from the middle between its pads
    towards the moving one that thing then is. From the shapes themselves: a jaw turns about a
    pin, so its pad and finger are askew to the thing and an edge of them reaches it first."""
    fixed, moving = (
        [
            g for g in range(host.ngeom)
            if host.geom_bodyid[g] == host.geom_bodyid[pad] and host.geom_contype[g]
        ]
        for pad in pads
    )  # fmt: skip
    size = host.geom_size[thing].copy()

    def room(angle: float, aside: float) -> tuple[float, float]:
        data.qpos[jaw] = angle
        mj.mj_kinematics(host, data)
        a, b = data.geom_xpos[pads]
        way = (b - a)[:2] / np.linalg.norm((b - a)[:2])
        data.geom_xpos[thing] = (a + b) / 2 + [*(way * aside), 0.005]
        data.geom_xmat[thing] = [way[0], -way[1], 0, way[1], way[0], 0, 0, 0, 1]
        return tuple(
            min(mj.mj_geomDistance(host, data, g, thing, 0.05, None) for g in side)
            for side in (fixed, moving)
        )  # fmt: skip

    angles, asides = [], []
    for width in np.linspace(*CLASP_M):
        host.geom_size[thing] = [width / 2, 0.025, 0.04]
        (low, high), aside = limits, 0.0
        for _ in range(10):
            angle = (low + high) / 2
            for _ in range(2):
                to_fixed, to_moving = room(angle, aside)
                aside += (to_moving - to_fixed) / 2
            low, high = (angle, high) if to_fixed + to_moving < 0 else (low, angle)
        angles.append(high)
        asides.append(aside)
    host.geom_size[thing] = size
    return angles, asides


def holds(
    r: Robots, stand: np.ndarray, kp: np.ndarray, tops: tuple[float, float], wanted: int = 768
) -> dict[str, np.ndarray]:
    """Poses in which a hand holds an upright thing in front of the robot, over a table that
    nothing of the robot touches: any arm angles that do, found by trying. With each, what to tell
    the arm so that it stays there against its own weight."""
    host, rng = copy.deepcopy(r.host), np.random.default_rng(0)
    data = mj.MjData(host)
    box = int(r.boxes[0])
    pads = [p.cpu().numpy() for p in r.pads]
    names = [j["name"] for j in r.joints]
    low, high = r.low.cpu().numpy(), r.high.cpu().numpy()
    q, v = r._q.cpu().numpy(), r._v.cpu().numpy()
    arms = [np.array([names.index(j) for j in a["joints"]]) for a in r.roles.arms]
    links = [host.body(a["hand"]["link"]).id for a in r.roles.arms]
    points = [np.array(a["hand"]["points"]) for a in r.roles.arms]
    jaws = r.hand_q.cpu().numpy()
    ours = host.geom_bodyid != 0
    ours[r.things.cpu().numpy()] = False
    found: dict[str, list[Any]] = {"pose": [], "target": [], "side": [], "jaw": [], "aside": []}
    thing = int(r.things[0])
    for _ in range(400 * wanted):
        if len(found["side"]) >= wanted:
            break
        side = int(rng.integers(2))
        if found["side"].count(side) >= wanted // 2:
            continue
        arm = arms[side]
        angles = rng.uniform(low[arm], high[arm])
        data.qpos[:] = stand
        data.qpos[q[arm]] = angles
        data.qpos[jaws] = 0.0
        host.geom_pos[box] = [0, 0, -9]
        mj.mj_kinematics(host, data)
        fixed, moving = data.geom_xpos[pads[side]]
        middle, across = (fixed + moving) / 2, moving - fixed
        # The model's y is ahead, and x to the right.
        ahead, left, up = middle[1] - stand[1], stand[0] - middle[0], middle[2]
        beside = left if side == 0 else -left
        way = data.xmat[links[side]].reshape(3, 3) @ points[side]
        top = up - 0.028
        if (
            abs(across[2]) > 0.2 * np.linalg.norm(across)
            or not 0.27 < ahead < 0.55
            or not 0.02 < beside < 0.35
            or not tops[0] < top < tops[1]
            or way[1] < 0.3
        ):
            continue
        near = max(ahead - IN_M[1], CLEAR_M)
        host.geom_pos[box] = [stand[0], stand[1] + near + 0.4, top / 2]
        host.geom_size[box] = [0.6, 0.4, top / 2]
        mj.mj_forward(host, data)
        pairs = data.contact.geom[: data.ncon]
        deep = data.contact.dist[: data.ncon] < 0
        if (deep & ours[pairs].any(1) & (ours[pairs].all(1) | (pairs == box).any(1))).any():
            continue
        target = angles + data.qfrc_bias[v[arm]] / kp[arm]
        pose, told = r.start.cpu().numpy().copy(), r.start.cpu().numpy().copy()
        pose[arm], told[arm] = angles, target
        found["pose"].append(pose[np.concatenate(arms)])
        found["target"].append(told[np.concatenate(arms)])
        found["side"].append(side)
        limits = host.jnt_range[np.flatnonzero(host.jnt_qposadr == jaws[side])[0]]
        angles, asides = clasp(host, data, jaws[side], (limits[0], limits[1]), pads[side], thing)
        found["jaw"].append(angles)
        found["aside"].append(asides)
    if not found["side"]:
        raise ValueError("no pose of an arm holds a thing over a table")
    return {name: np.array(values) for name, values in found.items()}


def squats(
    r: Robots, stand: np.ndarray, kp: np.ndarray, limits: np.ndarray, least_m: float,
    wanted: int = 128,
) -> dict[str, np.ndarray]:  # fmt: skip
    """Poses in which the robot stands on both soles with its legs bent alike and the pads of a
    hand around a thing on the floor: found by trying, as `holds`. Kept are those that it can
    stay in: its weight over its soles, no joint past `limits` (N·m), the trunk above `least_m`
    and nothing but the soles on the floor. With each, what to tell every joint so that it stays
    there, and how high and how turned the trunk is."""
    host, rng = copy.deepcopy(r.host), np.random.default_rng(0)
    data = mj.MjData(host)
    host.geom_pos[r.boxes.cpu().numpy()] = [0, 0, -9]
    names = [j["name"] for j in r.joints]
    low, high = r.low.cpu().numpy(), r.high.cpu().numpy()
    q, v = r._q.cpu().numpy(), r._v.cpu().numpy()
    arms = [np.array([names.index(j) for j in a["joints"]]) for a in r.roles.arms]
    bends = np.array([[names.index(j) for j in leg["bends"]] for leg in r.roles.legs])
    sign = r.mirror_sign.cpu().numpy()[bends[1]]
    pads = [p.cpu().numpy() for p in r.pads]
    feet = r.feet.cpu().numpy()
    soles = host.geom_bodyid[feet]
    ours = host.geom_bodyid != 0
    ours[r.things.cpu().numpy()] = False
    standing = ours.copy()
    standing[feet] = False
    floor = host.geom_bodyid == 0
    data.qpos[:] = stand
    mj.mj_kinematics(host, data)
    flat = data.geom_xmat[feet[0]].reshape(3, 3).copy()
    tall = stand[2]

    def inside() -> float:
        """How far inside its soles its weight is, ahead and behind, at the least."""
        reach = np.abs(data.geom_xmat[feet].reshape(-1, 3, 3)[:, 1]) @ host.geom_size[feet].T
        along, ahead = data.geom_xpos[feet, 1], data.subtree_com[1, 1]
        return min(
            (along + reach.diagonal()).min() - ahead, ahead - (along - reach.diagonal()).max()
        )

    # The legs first: how the trunk then stands over flat soles does not depend on the arms.
    legs = []
    for _ in range(4000):
        angles = r.start.cpu().numpy().copy()
        angles[bends[0]] = rng.uniform(low[bends[0]], high[bends[0]])
        angles[bends[1]] = sign * angles[bends[0]]
        data.qpos[:] = stand
        data.qpos[q] = angles
        mj.mj_kinematics(host, data)
        turn, quat = flat @ data.geom_xmat[feet[0]].reshape(3, 3).T, np.zeros(4)
        mj.mju_mat2Quat(quat, turn.ravel())
        data.qpos[3:7] = quat
        mj.mj_kinematics(host, data)
        reach = np.abs(data.geom_xmat[feet].reshape(-1, 3, 3)[:, 2]) @ host.geom_size[feet].T
        data.qpos[2] -= (data.geom_xpos[feet, 2] - reach.diagonal()).min() - 0.002
        mj.mj_forward(host, data)
        if inside() > 0.05 and turn[2, 2] > 0.8 and least_m < data.qpos[2] < tall - 0.06:
            legs.append((angles, data.qpos[2:7].copy()))
    found: dict[str, list[Any]] = {"pose": [], "target": [], "side": [], "trunk": []}
    for _ in range(4000 * wanted if legs else 0):
        if len(found["side"]) >= wanted:
            break
        side = int(rng.integers(2))
        if found["side"].count(side) >= wanted // 2:
            continue
        angles, trunk = legs[rng.integers(len(legs))]
        angles = angles.copy()
        angles[arms[side]] = rng.uniform(low[arms[side]], high[arms[side]])
        data.qpos[:] = stand
        data.qpos[q], data.qpos[2:7] = angles, trunk
        mj.mj_kinematics(host, data)
        fixed, moving = data.geom_xpos[pads[side]]
        across = moving - fixed
        if (fixed[2] + moving[2]) / 2 > 0.06 or abs(across[2]) > 0.2 * np.linalg.norm(across):
            continue
        mj.mj_forward(host, data)
        if inside() < 0.04:
            continue
        pairs = data.contact.geom[: data.ncon]
        deep = data.contact.dist[: data.ncon] < -0.001
        if (deep & (ours[pairs].all(1) | (standing[pairs].any(1) & floor[pairs].any(1)))).any():
            continue
        # The floor's push on each sole, the least that holds the trunk; then the joints' share.
        push = []
        for sole, geom in zip(soles, feet, strict=True):
            along, around = np.zeros((3, host.nv)), np.zeros((3, host.nv))
            mj.mj_jac(host, data, along, around, data.geom_xpos[geom], sole)
            push.append(np.vstack([along, around]).T)
        push = np.hstack(push)
        weight = data.qfrc_bias.copy()
        force = np.linalg.lstsq(push[:6], weight[:6], rcond=None)[0]
        torque = (weight - push @ force)[v]
        if (np.abs(torque) > 0.8 * limits).any() or min(force[2], force[8]) <= 0:
            continue
        found["pose"].append(angles)
        found["target"].append(angles + torque / kp)
        found["side"].append(side)
        found["trunk"].append(trunk)
    return {name: np.array(values) for name, values in found.items()}


class Whole:
    """An environment for rsl-rl. `starts` is how many tries begin at each of `KINDS`, as shares."""

    CHECKS = check.Checks(fallen_up=0.5, fallen_m=0.33, lifted_m=0.03, placed_m=0.05)
    REWARD = {
        "alive": 1.0,
        "style": 0.0,
        "follow": 0.0,
        "reach": 1.0,
        "approach": 2.0,
        "face": 0.3,
        "gaze": 0.5,
        "open": 0.3,
        "shut": 1.0,
        "astride": 3.0,
        "level": 4.0,
        "pose": 3.0,
        "grip": 3.0,
        "lift": 3.0,
        "carry": 4.0,
        "tuck": 3.0,
        "lower": 3.0,
        "release": 5.0,
        "placed": 20.0,
        "strides": 2.0,
        "upright": -2.0,
        "torque": -0.02,
        "jerk": -0.01,
        "smooth": -0.005,
        "limits": -1.0,
        "past": -5.0,
        "itself": -0.2,
        "bumps": -0.1,
        "stoop": -4.0,
        "squat": 0.0,
        "slide": -1.0,
        "pushed": -2.0,
        "moves": -0.005,
    }
    PACE = Pace(start=(0.0, 0.0), up=0.05, down=0.02)
    """Tables further away and further apart."""
    STARTS = {
        "far": 0.2, "at": 0.15, "gripped": 0.25, "carry": 0.2, "over": 0.2, "missed": 0.0,
        "placed": 0.0,
    }  # fmt: skip

    def __init__(
        self,
        robot: dict[str, Any],
        num_envs: int,
        torque_limits_nm: dict[str, float],
        episode_s: float = 20.0,
        spread: bool = True,
        seed: int = 0,
        starts: dict[str, float] | None = None,
        motions: str | None = None,
        guided: bool = False,
        led: float = 0.0,
        steadied: str | None = None,
        midstep: float = 0.5,
        tiptoe: float = 0.0,
        aisle: float = 0.5,
        physics_hz: int = PHYSICS_HZ,
        sees: bool = False,
        shelves: float = 0.0,
        lying: float = 0.0,
        nudged: float = 0.0,
        linger: float = 0.0,
        gazes: bool = False,
        own_grip: bool = False,
        floor: float = 0.0,
        top_m: tuple[float, float] = TOP_M,
        in_m: tuple[float, float] = IN_M,
        motion_kinds: list[str] | None = None,
        checks: dict[str, Any] | None = None,
        reward: dict[str, float] | None = None,
        curriculum: dict[str, Any] | None = None,
    ) -> None:
        torch.manual_seed(seed)
        self.checks = self.CHECKS.changed(checks)
        self.weights = check.weights(self.REWARD, reward)
        limits = [torque_limits_nm[j["motor"]] for j in body_joints(robot)]
        spread_by = replace(ROBOTS, friction=(0.45, 1.0)) if spread else None
        # A thing squeezed between the pads is shot away now and then at 250 steps a second, and the
        # try then counts as broken: a third of the tries along an aisle, where it is carried
        # longest. At 500 a quarter of those remain.
        self.robots = r = Robots(
            robot, num_envs, limits, spread_by, boxes=2, contacts=80, things=1,
            substeps=physics_hz // DECISION_HZ,
        )  # fmt: skip
        # Each robot's own, from before the first step: `_restart` sets the thing's.
        r.physics.own("geom_friction")
        n, device, host = num_envs, r.device, r.host
        self.num_envs, self.device, self.cfg = n, device, {}
        every = [j["name"] for j in robot["joints"]]
        self.num_actions = len(every)
        self.max_episode_length = int(episode_s * DECISION_HZ)
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=device)
        self.stand_m, _ = standing(r)

        def tensor(values: Any, kind: Any = torch.float32) -> torch.Tensor:
            return torch.tensor(np.array(values), device=device, dtype=kind)

        ids = [host.joint(name).id for name in every]
        self._q = tensor(host.jnt_qposadr[ids], torch.long)
        self._v = tensor(host.jnt_dofadr[ids], torch.long)
        self._low, self._high = tensor(host.jnt_range[ids].T)
        self._start = tensor([j["start_rad"] for j in robot["joints"]])
        self._least = self._low.clone()
        """A jaw may be told past where its tips meet, to press."""
        self._least[len(r.joints) + len(r.head_q) :] -= PRESS_RAD
        self._most = self._high.clone()
        mirror, mirror_sign = mirrored_joints(host, every, r.roles.mirrors)
        mirror_sign = tensor(mirror_sign)
        body, head = len(r.joints), len(r.head_q)
        self._body, self._head = slice(0, body), slice(body, body + head)
        self._jaws = slice(body + head, len(every))
        names = [j["name"] for j in r.joints]
        self._arm = tensor([names.index(j) for a in r.roles.arms for j in a["joints"]], torch.long)
        self._least[self._arm] -= ARM_PRESS_RAD
        self._most[self._arm] += ARM_PRESS_RAD
        self._pads = check.pads(r)
        solid = host.geom_bodyid != 0
        solid[r.things.cpu().numpy()] = False
        self._solid = tensor(np.flatnonzero(solid), torch.long)
        self._bound = tensor(host.geom_rbound[solid])
        self._grippers = grippers(r.roles.hands, device)
        shares = self.STARTS | (starts or {})
        if set(shares) != set(KINDS):
            raise ValueError(f"`starts` has {', '.join(KINDS)}")
        self._shares = tensor([shares[k] for k in KINDS])

        stand = r.qpos[0].clone()
        stand[:3] = tensor([0.0, 0.0, self.stand_m + 0.005])
        stand[3:7] = tensor([1.0, 0, 0, 0])
        stand[r._q], stand[r.head_q], stand[r.hand_q] = r.start, r.head_start, 0.0
        self._stand = stand
        kp = [j["stiffness_nm_per_rad"] * j["gear_efficiency"] for j in r.joints]
        self.top_m, self.in_m = tuple(top_m), tuple(in_m)
        self.shelves = shelves
        self.lying = lying
        # The share of tries in which the thing is moved a few centimetres, and half of those laid
        # on its side, as a hand first comes near it: what a hand that misses does to a thing.
        self.nudged = nudged
        # The share of tries that go on for `LINGER_S` after the thing has stood on its mark for a
        # second, and are lost if it leaves the mark then: the hand has to go and stay away.
        self.linger = linger
        # A try that begins with the thing in the hand has it as the robot's own grips leave it,
        # not square in the middle of the pads: see `OWN_GRIP`.
        self.own_grip = own_grip
        self.gazes = gazes
        # What these and the kinds of start that came later draw from, so that a practice without
        # them is the same try for try as before there were any.
        self._dice = torch.Generator(device=device).manual_seed(seed)
        # The share of the tries from far, from standing at the thing and with a hand at it in
        # which the thing is on the floor, not on a table. With any, a thing that falls to the
        # floor does not end a try: it is picked up again.
        self.floor = floor
        bank = holds(r, stand.cpu().numpy().astype(np.float64), np.array(kp), self.top_m)
        self._bank = {
            k: tensor(v, torch.long if k == "side" else torch.float32) for k, v in bank.items()
        }

        def joints_all(values: torch.Tensor) -> torch.Tensor:
            return values[..., mirror] * mirror_sign

        vector, turn = signs(device, 1, -1, 1), signs(device, -1, 1, -1)
        own = Row(
            ("gyro", 3, turn), ("up", 3, vector), ("angles", len(every), joints_all),
            ("speeds", len(every), joints_all), ("told", len(every), joints_all),
            ("last", len(every), joints_all),
        )  # fmt: skip
        table = Row(("at", 3, vector), ("sin", 1, negated), ("cos", 1, same), ("half", 2, same))
        world = Row(
            ("height", 1, same), ("speed", 3, vector), ("thing", 3, vector),
            ("thing sin", 1, negated), ("thing cos", 1, same), ("thing up", 1, same),
            ("thing half", 3, same), ("thing speed", 3, vector), ("mark", 3, vector),
            table.times(2, "tables"), ("hands", 6, sides(device)), ("to thing", 6, sides(device)),
            ("touching", 4, hands_pads), ("feet", 6, sides(device)), ("down", 2, flipped),
        )  # fmt: skip
        torques = Row(("torques", body, lambda t: t[..., r.mirror] * r.mirror_sign))
        self.observed = Observed(
            own + world, own + world + torques + Row(("left", 1, same)), joints_all
        )

        def per_env(*shape: int) -> torch.Tensor:
            return torch.zeros(n, *shape, device=device)

        self._act, self._before = per_env(len(every)), per_env(len(every))
        self._did = per_env(len(every))
        self._told = self._start.repeat(n, 1)
        """What each joint is told: the actions move it."""
        self.kind = torch.zeros(n, dtype=torch.long, device=device)
        self._tables = per_env(2, 6)
        """Of each table: its middle on the floor plan, yaw, top, half across and deep."""
        self._half, self._mark, self._rest = per_env(3), per_env(3), per_env(3)
        self._placed_s, self._air, self._far = per_env(), per_env(2), per_env()
        self._feet_at = per_env(2, 3)
        self._told_at, self._drift, self._walked = per_env(2, 3), per_env(2), per_env()
        self._turns = per_env()
        self._told_step = per_env().long()
        self._neared = per_env(3).bool()
        self.noise = 1.0 if spread else 0.0
        self.level = Level(n, device, self.PACE.changed(curriculum))
        self._won = torch.zeros(len(KINDS), device=device)
        """Of the tries of each kind that ended lately, the share that placed the thing."""
        # The legs' own walking network shows the legs how to get somewhere, while it practises.
        self.walking = Network(Path(robot["walking"]), device) if guided else None
        legs = [i for i in range(len(r.joints)) if i not in set(self._arm.tolist())]
        self._legs = tensor(legs, torch.long)
        self._seeks, self._said = per_env(2), per_env(len(r.joints))
        self._low_in_hand, self._holds, self._settled = (per_env().bool() for _ in range(3))
        self._resting = per_env().bool()
        self._settling = per_env().long()
        self._borne = r.physics.state("xfrc_applied")
        self._thing_body = int(r.host.geom_bodyid[int(r.things[0])])
        self._nudges, self._lingers, self._stood = (per_env().bool() for _ in range(3))
        self._floor, self._was_low = per_env().bool(), per_env().bool()
        """Whose thing lies on the floor with no pose of an arm known for it, and whose thing was
        down at the floor a step ago."""
        self._parked = per_env().bool()
        self._low_m = self.stand_m - max(self._hang() - HAND_OVER_FLOOR_M, 0.0)
        """How high the trunk is when a hand that hangs is at a thing on the floor."""
        self._squats = None
        if floor:
            bank = squats(
                r, stand.cpu().numpy().astype(np.float64), np.array(kp), np.array(limits),
                self.checks.fallen_m + 0.02,
            )  # fmt: skip
            if len(bank["side"]):
                self._squats = {
                    k: tensor(v, torch.long if k == "side" else torch.float32)
                    for k, v in bank.items()
                }
                self._low_m = float(self._squats["trunk"][:, 0].median())
        self._clear = per_env().long()
        self._reached, self._reaches = per_env(len(self._arm) // 2), per_env().long()
        self._tall = per_env()
        self.wished: torch.Tensor | None = None  # for trying the guide by hand
        self.arms_hidden = True
        self.raised = 0.5
        self.direct = True
        # For a network that learned its legs from the guide: where the guide does not move the
        # legs, the action's leg part is angles as the walking network gives them, not steps.
        self.absolute = False
        self.heard = False
        """Whether the guide remembers what a network that gives the legs angles told them, as
        its own last word: what it then wants follows from what that network can sense."""
        # How far away a try from far may begin at the least level, as a level: for a network
        # that is to learn the walk there before the practice's level lets it out.
        self.roam = 0.0
        self.led, self._led = led, per_env().bool()
        self.midstep = midstep
        # Tries that begin at the table have the thing up to this much higher (m) than a hand
        # reaches while the robot stands as it does: it must stretch its legs or rise on its toes.
        self.tiptoe = tiptoe
        # The share of tries whose tables stand as in the arenas' warehouse: side-on along an
        # aisle, on opposite sides of it, the second one some metres further along.
        self.aisle = aisle
        self.sees = sees
        # A network that robots-gym ships, by its path in the package.
        shipped = Path(str(resources.files("robots_gym") / steadied)) if steadied else None
        self.steadying = Network(shipped, device) if guided and shipped else None
        self._rows = per_env(HUMANOID["frames"], 9 + 3 * len(r.joints))
        self._anew = ~per_env().bool()
        self._walks = None
        self.prior = self._recorded(Path(motions), motion_kinds) if motions else None
        if motions:
            steps = clips(Path(motions), r.host, DECISION_HZ, ["walk", "turn"])
            self._walks = tuple(
                torch.tensor(np.concatenate([c[i] for c in steps]), dtype=torch.float32).to(device)
                for i in (1, 2)
            )
        self._restart(preflight.everyone(self))
        r.forward()
        self._moved = self._style()

    def _hang(self) -> float:
        """How high the pads of the hands are while the robot stands with its arms hanging."""
        data = mj.MjData(self.robots.host)
        data.qpos[:] = self._stand.cpu().numpy()
        mj.mj_kinematics(self.robots.host, data)
        return float(data.geom_xpos[self._pads.flatten().cpu().numpy(), 2].mean())

    def _style(self) -> torch.Tensor:
        """What the motion prior sees of a moment: the body without its grippers."""
        r = self.robots
        at = r.qpos[:, :3]
        speed = ahead_left_up((r.qvel[:, None, :3] @ rotation(r.qpos[:, 3:7]))[:, 0])
        # Arms and legs: the head looks at its work and the grippers are not a person's hands.
        limbs = slice(0, self._head.start)
        angles = (r.qpos[:, self._q] - self._start)[:, limbs]
        speeds = r.qvel[:, self._v][:, limbs] * HUMANOID["speed_scale"]
        ends = torch.cat([self._hands(), r.geom_pos[:, r.feet]], 1)
        columns = [at[:, 2:3], r.up, speed, r.gyro, angles, speeds, self._local(ends).flatten(1)]
        return torch.cat(columns, 1).nan_to_num()

    def _recorded(self, folder: Path, kinds: list[str] | None) -> Prior:
        """Every pair of moments of the recordings, measured as `_style` measures the robots: each
        robot of the simulator stands in for one moment."""
        r, n = self.robots, self.num_envs
        found = clips(folder, r.host, DECISION_HZ, kinds)
        if not found:
            raise ValueError(f"no recordings in {folder}")
        qpos = torch.tensor(np.concatenate([c[1] for c in found]), dtype=torch.float32)
        qvel = torch.tensor(np.concatenate([c[2] for c in found]), dtype=torch.float32)
        last = torch.zeros(len(qpos), dtype=torch.bool)
        last[torch.tensor([len(c[1]) for c in found]).cumsum(0) - 1] = True
        rows = []
        for a in range(0, len(qpos), n):
            some = slice(a, min(a + n, len(qpos)))
            count = some.stop - some.start
            r.qpos[:count], r.qvel[:count] = qpos[some].to(r.device), qvel[some].to(r.device)
            r.forward()
            rows.append(self._style()[:count].clone())
        rows = torch.cat(rows)
        first = torch.nonzero(~last[:-1])[:, 0].to(r.device)
        self.motion_s = len(qpos) / DECISION_HZ
        return Prior(torch.stack([rows[first], rows[first + 1]], 1))

    def after_round(self) -> dict[str, float]:
        """After each round of practice the prior learns to tell the robots from the recordings."""
        return self.prior.learn() if self.prior else {}

    # Where a try begins

    def _clasp(self, pick: torch.Tensor, width: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The jaw's angle at which the hand of pose `pick` of the bank just touches a thing so
        wide on both sides, and how far towards the moving pad that thing is then."""
        least, most, count = CLASP_M
        at = ((width - least) / (most - least) * (count - 1)).clamp(0, count - 1.001)
        below, share = at.long()[:, None], (at - at.long())[:, None]
        jaw, aside = self._bank["jaw"][pick], self._bank["aside"][pick]
        jaw, aside = (
            (v.gather(1, below) * (1 - share) + v.gather(1, below + 1) * share)[:, 0]
            for v in (jaw, aside)
        )
        return jaw, aside

    def _hold_angle(self, side: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
        """The angle of the jaw of hand `side` at which its pads are `width` apart."""
        gripper = self._grippers[side]
        low, high = self._low[self._jaws][side] - 0.5, self._high[self._jaws][side].clone()
        for _ in range(20):
            jaw = (low + high) / 2
            below = width_m(gripper, jaw) < width
            low, high = torch.where(below, jaw, low), torch.where(below, high, jaw)
        return (low + high) / 2

    def _table(
        self, edge: torch.Tensor, inward: torch.Tensor, top: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A table whose near edge is at `edge` (its middle, and the way from there into the
        table): the table, and a place `inward` from that edge, a little to either side."""
        n, device = self.num_envs, self.device
        u = lambda: torch.rand(n, device=device)  # noqa: E731
        at, deep_axis = edge[:, :2], edge[:, 2:]
        across = TABLE_HALF_M[0][0] + (TABLE_HALF_M[0][1] - TABLE_HALF_M[0][0]) * u()
        deep = TABLE_HALF_M[1][0] + (TABLE_HALF_M[1][1] - TABLE_HALF_M[1][0]) * u()
        side_axis = torch.stack([deep_axis[:, 1], -deep_axis[:, 0]], 1)
        aside = (2 * u() - 1) * (across - 0.08)
        middle = at + deep_axis * deep[:, None] - side_axis * aside[:, None]
        yaw = torch.atan2(-deep_axis[:, 0], deep_axis[:, 1])
        place = at + deep_axis * inward[:, None]
        return torch.stack([middle[:, 0], middle[:, 1], yaw, top, across, deep], 1), place

    def _apart(self, table: torch.Tensor, place: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The table and a place on it, moved away from the robot until no part of the robot
        that is lower than its top is within `APART_M` of it."""
        r = self.robots
        at, front, _ = self._frame()
        limbs = r.geom_pos[:, r._limbs]
        low = limbs[..., 2] < table[:, None, 3] + 0.05
        away = torch.nn.functional.normalize(table[:, :2] - at[:, :2] + 1e-3 * front, dim=1)
        cos, sin = torch.cos(table[:, None, 2]), torch.sin(table[:, None, 2])
        for _ in range(12):
            off = limbs[..., :2] - table[:, None, :2]
            inside = torch.stack(
                [cos * off[..., 0] + sin * off[..., 1], cos * off[..., 1] - sin * off[..., 0]], -1
            )
            gap = (inside.abs() - table[:, None, 4:6]).clamp(min=0).norm(dim=-1)
            gap = torch.where(low, gap, math.inf).amin(1)
            move = away * (APART_M + 0.05 - gap).clamp(min=0)[:, None] * (gap < APART_M)[:, None]
            table = torch.cat([table[:, :2] + move, table[:, 2:]], 1)
            place = place + move
        return table, place

    def _roll(self, *shape: int) -> torch.Tensor:
        return torch.rand(self.num_envs, *shape, device=self.device, generator=self._dice)

    def _room(self, at: torch.Tensor, reach: torch.Tensor) -> torch.Tensor:
        """How far a thing whose middle is `at` and whose corners are `reach` from it would be
        from the nearest part of the robot, each part taken as a ball."""
        parts = self.robots.geom_pos[:, self._solid]
        return ((parts - at[:, None]).norm(dim=-1) - self._bound).amin(1) - reach

    def _nudge(self) -> None:
        """As a hand first comes near a thing that stands on the first table, the thing is moved
        away from it a little, and half of the time laid on its side."""
        r, roll = self.robots, self._roll
        thing, quat = self._thing()
        off = thing[:, None] - self._hands()
        apart = off.norm(dim=-1)
        away = off[torch.arange(len(off), device=self.device), apart.argmin(1)][:, :2]
        away = torch.nn.functional.normalize(away, dim=1)
        upright = rotation(quat)[:, 2, 2] > 0.95
        free = ~self._holds & ~self._between(thing).any(1) & self._on(0, thing)
        to = thing.clone()
        by = NUDGE_M[0] + (NUDGE_M[1] - NUDGE_M[0]) * roll()
        to[:, :2] += turned(away, 1.2 * (2 * roll() - 1)) * by[:, None]
        now = self._nudges & free & upright & (apart.amin(1) < NUDGE_AT_M)
        reach = torch.hypot(self._half[:, 0], self._half[:, 1:].amax(1))
        now = now & over_table(self._tables[:, 0], to, 0.04) & (self._room(to, reach) > 0.005)
        yaw = 2 * math.pi * roll()
        stands = torch.cat([to, yaw_quat(yaw)], 1)
        whole = torch.where((roll() < 0.5)[:, None], on_its_side(to, yaw, self._half), stands)
        q, v = r.thing_q[0], r.thing_v[0]
        r.qpos[:, q : q + 7] = torch.where(now[:, None], whole, r.qpos[:, q : q + 7])
        r.qvel[:, v : v + 6] = torch.where(now[:, None], 0.0, r.qvel[:, v : v + 6])
        self._nudges = self._nudges & ~now
        r.forward()

    def _restart(self, mask: torch.Tensor) -> None:
        r, n, device = self.robots, self.num_envs, self.device
        u = lambda *shape: torch.rand(n, *shape, device=device)  # noqa: E731
        kind = torch.multinomial(self._shares, n, replacement=True)
        self.kind = torch.where(mask, kind, self.kind)
        kind, level = self.kind, self.level.values
        roll = self._roll
        holding = kind >= GRIPPED
        # `missed`: the hand is at the table as one that held the thing, shut or half shut on
        # nothing, and the thing stands or lies a few centimetres from it.
        # `placed`: as `let`, with the mark where the thing stands.
        missed, set_down = kind == MISSED, (kind == LET) | (kind == PLACED)
        # `grasp`: as `gripped`, on the first table, but the hand around the thing is still open.
        # `short`: as `grasp`, but the open hand is still a few centimetres short of the thing.
        short = kind == SHORT
        # `at`: the thing stands where a hand could hold it, and the arms still hang.
        near = kind == AT
        on_first = (kind == GRIPPED) | (kind == GRASP) | short | near | missed
        away_from_it = (kind == CARRY) | (kind == OVER) | set_down
        pick = torch.randint(0, len(self._bank["side"]), (n,), device=device)
        pose, told, side = (self._bank[k][pick] for k in ("pose", "target", "side"))
        crouched = torch.zeros_like(mask)
        if self._squats is not None:
            # The tries that begin with a hand at the thing or around it: bent down to the floor.
            crouched = (u() < self.floor) & ((kind == GRIPPED) | (kind == GRASP) | short)
            low = torch.randint(0, len(self._squats["side"]), (n,), device=device)
            bent, bent_told, trunk = (self._squats[k][low] for k in ("pose", "target", "trunk"))
            side = torch.where(crouched, self._squats["side"][low], side)
            told = torch.where(crouched[:, None], bent_told[:, self._arm], told)
        # What the arm that reaches was told where a hand held the thing just there.
        reached = told.reshape(n, 2, -1)[torch.arange(n, device=device), side]
        self._reached = torch.where(mask[:, None], reached, self._reached)
        self._reaches = torch.where(mask, side, self._reaches)
        half = torch.stack([lo + (hi - lo) * u() for lo, hi in THING_HALF_M], 1)

        heading = 2 * math.pi * u()
        qpos = self._stand.repeat(n, 1)
        qpos[:, 3], qpos[:, 6] = torch.cos(heading / 2), torch.sin(heading / 2)
        qpos[:, r._q] += 0.03 * torch.randn(n, len(r.joints), device=device)
        qvel = 0.05 * torch.randn_like(r.qvel)
        if self._walks is not None:
            # Some of the tries that have somewhere to walk start in the middle of a recorded step.
            moving = ((kind == FAR) | (kind == CARRY)) & (u() < self.midstep)
            walk_q, walk_v = self._walks
            frame = torch.randint(0, len(walk_q), (n,), device=device)
            q, v = walk_q[frame], walk_v[frame]
            w, x, y, z = q[:, 3:7].unbind(1)
            turn = heading - torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            c, sn = torch.cos(turn / 2), torch.sin(turn / 2)
            quat = torch.stack([c * w - sn * z, c * x - sn * y, c * y + sn * x, c * z + sn * w], 1)
            cos, sin = torch.cos(turn), torch.sin(turn)
            along = torch.stack([cos * v[:, 0] - sin * v[:, 1], sin * v[:, 0] + cos * v[:, 1]], 1)
            body = slice(7, 7 + self._jaws.start)
            dofs = slice(6, 6 + self._jaws.start)
            taken = moving[:, None]
            qpos[:, 2:3] = torch.where(taken, q[:, 2:3], qpos[:, 2:3])
            qpos[:, 3:7] = torch.where(taken, quat, qpos[:, 3:7])
            qpos[:, body] = torch.where(taken, q[:, body], qpos[:, body])
            qvel[:, :2] = torch.where(taken, along, qvel[:, :2])
            qvel[:, 2:6] = torch.where(taken, v[:, 2:6], qvel[:, 2:6])
            qvel[:, dofs] = torch.where(taken, v[:, dofs], qvel[:, dofs])
        target = qpos[:, r._q].clone()
        arm_q = r._q[self._arm]
        qpos[:, arm_q] = torch.where(holding[:, None], pose, qpos[:, arm_q])
        target[:, self._arm] = torch.where(holding[:, None], told, target[:, self._arm])
        if self._squats is not None:
            low = crouched[:, None]
            qpos[:, r._q] = torch.where(low, bent, qpos[:, r._q])
            target = torch.where(low, bent_told.clamp(r.low, r.high), target)
            qpos[:, 2:3] = torch.where(low, trunk[:, :1], qpos[:, 2:3])
            qpos[:, 3:7] = torch.where(low, quat_mul(qpos[:, 3:7], trunk[:, 1:]), qpos[:, 3:7])
        which = torch.arange(n, device=device)
        jaws = torch.zeros(n, 2, device=device)
        # `let`: the thing stands on its mark and the hand around it has opened.
        wider = 0.03 * (set_down | (kind == GRASP)) + 0.04 * short
        width = 2 * half[:, 0] + wider
        own = self.own_grip & ((kind == GRIPPED) | (kind == CARRY) | (kind == OVER)) & ~crouched
        askew = OWN_GRIP["turn_rad"] * (2 * u() - 1) * own
        # Turned between the pads, a thing is as wide as its corners reach.
        width = torch.where(
            own,
            2 * (half[:, 0] * torch.cos(askew) + 0.5 * half[:, 1] * torch.sin(askew).abs()),
            width,
        )
        angle, off_middle = self._clasp(pick, width - 0.001)
        # The bank's poses stand; of a hand at the floor only the width between its pads is known.
        angle = torch.where(crouched, self._hold_angle(side, width - 0.001), angle)
        off_middle = off_middle * ~crouched
        jaws[which, side] = angle
        jaws = jaws * holding[:, None]
        jaws_told = torch.zeros(n, 2, device=device)
        tight = width - PRESS_M + 0.5 * wider
        jaws_told[which, side] = torch.where(
            crouched, self._hold_angle(side, tight), self._clasp(pick, tight)[0]
        )
        harder = (jaws_told[which, side] - OWN_GRIP["shut_rad"]).clamp(
            min=self._low[self._jaws][side]
        )
        jaws_told[which, side] = torch.where(own, harder, jaws_told[which, side])
        jaws_told = jaws_told * holding[:, None]
        if missed.any():
            shut = self._hold_angle(side, 2 * half[:, 0] * roll())
            shut = shut.clamp(min=self._low[self._jaws][side])
            jaws[which, side] = torch.where(missed, shut, jaws[which, side])
            jaws_told[which, side] = torch.where(missed, shut, jaws_told[which, side])
        qpos[:, r.hand_q] = jaws
        # Where the pads of a hand that held the thing would be, for those whose arms hang.
        held = qpos.clone()
        held[:, arm_q] = torch.where(near[:, None], pose, held[:, arm_q])
        r.place(mask, held, qvel, target)
        r.forward()
        pads = r.geom_pos[:, self._pads][which, side].clone()
        r.place(mask, qpos, qvel, target)
        r.hand_target.copy_(torch.where(mask[:, None], jaws_told, r.hand_target))
        r.head_target.copy_(torch.where(mask[:, None], r.head_start, r.head_target))
        told_all = torch.cat([target, r.head_start.repeat(n, 1), jaws_told], 1)
        self._told = torch.where(mask[:, None], told_all, self._told)
        r.forward()

        at = r.qpos[:, :2]
        front = torch.stack([-torch.sin(heading), torch.cos(heading)], 1)
        gap, across = pads.mean(1), pads[:, 1] - pads[:, 0]
        to_moving = torch.nn.functional.normalize(across[:, :2], dim=1)
        clasped = gap[:, :2] + to_moving * off_middle[:, None]
        ahead = ((gap[:, :2] - at) * front).sum(1)
        inward = self.in_m[0] + (self.in_m[1] - self.in_m[0]) * u()
        top = self.top_m[0] + (self.top_m[1] - self.top_m[0]) * u(2)

        # Far from the robot.
        out = level.clamp(min=self.roam)
        way = turned(front, (2 * u() - 1) * (0.3 + 0.9 * out))
        # The table may stand side-on to where the robot comes from, as in an aisle: then it has
        # to walk round to the edge that the thing is at. Side-on it is farther off, so that
        # the robot does not begin inside it.
        skew = 1.5 * (2 * u() - 1)
        far = 0.3 + 0.55 * torch.sin(skew).abs() + (0.3 + 1.9 * out) * u()
        edge = torch.cat([at + way * far[:, None], turned(way, skew)], 1)
        # An aisle: it goes about the way the robot faces, with the robot near its middle.
        aisle = u() < self.aisle
        lane = turned(front, 0.3 * (2 * u() - 1))
        side = torch.where(u() < 0.5, -1.0, 1.0)[:, None]
        aside = side * torch.stack([-lane[:, 1], lane[:, 0]], 1)
        aisle_m = (AISLE_M[0] + (AISLE_M[1] - AISLE_M[0]) * u() + 0.1 * (2 * u() - 1))[:, None]
        # The arenas' first table is 2 to 2.8 m along the aisle.
        along = (0.6 + 1.2 * out + 1.2 * u())[:, None]
        beside = torch.cat([at + lane * along + aside * aisle_m, aside], 1)
        edge = torch.where(aisle[:, None], beside, edge)
        lain = torch.zeros_like(mask)
        if self.floor:
            # The first table is the floor itself: a table with its top at 0, wherever the
            # robot may stand. In an aisle the thing lies nearer the middle than a table stands.
            lain = (u() < self.floor) & ((kind == FAR) | near)
            lane_m = (FLOOR_LANE_M[0] + (FLOOR_LANE_M[1] - FLOOR_LANE_M[0]) * u() - 0.05)[:, None]
            nearer = torch.cat([at + lane * along + aside * lane_m, aside], 1)
            beside = torch.where(lain[:, None], nearer, beside)
            edge = torch.where((lain & aisle)[:, None], beside, edge)
            inward = torch.where(lain, 0.05, inward)
            top[:, 0] = torch.where(lain, 0.0, top[:, 0])
        first, thing = self._table(edge, inward, top[:, 0])
        first, thing = (
            torch.where(lain[:, None], flat, clear)
            for flat, clear in zip((first, thing), self._apart(first, thing), strict=True)
        )
        # In its hand: the table is where the thing is.
        held_in = torch.minimum(inward, ahead - CLEAR_M)
        into = turned(front, 0.35 * (2 * u() - 1))
        bottom = gap[:, 2] - half[:, 2] + 0.01 * u() + near * self.tiptoe * u()
        low, high = OWN_GRIP["pads_up_m"]
        bottom = torch.where(own, gap[:, 2] - half[:, 2] - low - (high - low) * u(), bottom)
        # Half of the short ones have the hand above the thing, where a hand that comes up past
        # the table's edge arrives: its pads up to 6 cm over the thing's top, and beside it.
        above = short & (u() < 0.5)
        bottom = bottom - above * (0.045 + 0.035 * u())
        # Bent down, the thing stands on the floor, or is in the hand no lower than that.
        on_floor = torch.where(kind == GRIPPED, bottom.clamp(min=0.002), 0.002)
        bottom = torch.where(crouched, on_floor, bottom)
        edge = torch.cat([gap[:, :2] - into * held_in[:, None], into], 1)
        # Half of those that begin with the thing gripped have it lifted off the table already,
        # the step between gripping and carrying.
        raised = (kind == GRIPPED) & (u() < self.raised)
        # The arm sinks under the thing's weight until it is told higher, so the gap is more.
        sunk = torch.where(raised, SAG_M + 0.06 + 0.08 * u(), 0.002)
        under, _ = self._table(edge, held_in, bottom - sunk)
        first = torch.where(on_first[:, None], under, first)
        if self._squats is not None:
            flat, _ = self._table(
                torch.cat([gap[:, :2] - 0.2 * front, front], 1), inward, 0 * top[:, 0]
            )
            first = torch.where(crouched[:, None], flat, first)
        faced = torch.where(on_first[:, None], edge, beside)
        behind = torch.cat([at - front * 1.2, -front], 1)
        # In an aisle it carries from a table on the other side, anywhere back along it.
        other = torch.cat([at - lane * (4 * u() - 0.5)[:, None] - aside * aisle_m, -aside], 1)
        behind = torch.where((aisle & (kind == CARRY))[:, None], other, behind)
        away, left_at = self._apart(*self._table(behind, inward, top[:, 0]))
        thing = torch.where(away_from_it[:, None], left_at, thing)
        first = torch.where(away_from_it[:, None], away, first)

        # The second table: from the first one, or from the robot that carries.
        back = torch.nn.functional.normalize(at - first[:, :2], dim=1)
        # At first it stands beside the first one, a turn and a step away; later anywhere around.
        swing = (1.2 + 0.5 * u() + (2 * u() - 1) * 1.2 * level) * torch.where(u() < 0.5, -1.0, 1.0)
        out = turned(back, swing)
        apart = 0.45 + 0.3 * u() + 2.2 * level * u() + first[:, 5]
        edge = torch.cat([first[:, :2] + out * apart[:, None], out], 1)
        # In an aisle it faces the first one from the other side, 3.2 to 4 m further along in
        # the arenas, and nearer at the low levels.
        inwards = faced[:, 2:]
        further = (0.9 + 2.1 * level + 1.4 * u())[:, None]
        width = 2 * (AISLE_M[0] + (AISLE_M[1] - AISLE_M[0]) * u())[:, None]
        if self.floor:
            # The thing lies in the aisle, and the table across it stands where tables do.
            width = torch.where(lain[:, None], width / 2 + lane_m + 0.05, width)
        along = side * torch.stack([inwards[:, 1], -inwards[:, 0]], 1)
        opposite = faced[:, :2] - inwards * width + along * further
        edge = torch.where(aisle[:, None], torch.cat([opposite, -inwards], 1), edge)
        # At first the second table is mostly no higher than where the thing starts.
        from_m = torch.where(on_first, bottom - raised * SAG_M, top[:, 0])
        easy_top = (from_m - 0.1 * u()).clamp(min=0.25)
        second_top = torch.where((u() < 0.8 - 0.5 * level) & ~lain & ~crouched, easy_top, top[:, 1])
        second, mark = self._apart(*self._table(edge, inward, second_top))
        # Half of them a step ahead, the others a turn and a few steps away: what lies between
        # putting down and leaving the first table.
        wide = u() < 0.5
        out = turned(front, (2 * u() - 1) * (0.3 + 0.9 * wide + 1.2 * level))
        edge = torch.cat([at + out * (0.5 + (0.8 * wide + 2.5 * level) * u())[:, None], out], 1)
        # In an aisle the table that it carries to is beside its way, up to 4.2 m along.
        along = (0.3 + (1.2 + 2.7 * level) * u())[:, None]
        beside = torch.cat([at + lane * along + aside * aisle_m, aside], 1)
        edge = torch.where(aisle[:, None], beside, edge)
        # At first the table that it carries to is mostly lower than the thing in its hand.
        lower = u() < 0.8 - 0.5 * level
        carried_top = torch.where(lower, bottom - 0.02 - 0.08 * u(), top[:, 1])
        carried, carried_mark = self._apart(*self._table(edge, inward, carried_top))
        carrying = (kind == CARRY)[:, None]
        second, mark = (
            torch.where(carrying, carried, second),
            torch.where(carrying, carried_mark, mark),
        )
        beside_m = torch.where(u() < ASIDE, ASIDE_M * (2 * u() - 1), 0.0)[:, None]
        along_edge = torch.stack([-into[:, 1], into[:, 0]], 1)
        over_mark = gap[:, :2] + 0.03 * (2 * u(2) - 1) + beside_m * along_edge
        edge = torch.cat([over_mark - into * held_in[:, None], into], 1)
        drop = torch.where(set_down, 0.001, 0.01 + 0.03 * u())
        below, _ = self._table(edge, held_in, bottom - drop)
        there = ((kind == OVER) | set_down)[:, None]
        second, mark = torch.where(there, below, second), torch.where(there, over_mark, mark)

        tables = torch.stack([first, second], 1)
        chosen = mask[:, None]
        self._furnish(mask, tables, half)
        mark = torch.cat([mark, (tables[:, 1, 3] + half[:, 2])[:, None]], 1)
        self._mark = torch.where(chosen, mark, self._mark)

        rests = torch.cat([thing, (top[:, 0] + half[:, 2] + 0.002)[:, None]], 1)
        yaw = 2 * math.pi * u()
        in_hand = torch.cat([clasped, (bottom + half[:, 2])[:, None]], 1)
        mouth = torch.nn.functional.normalize(torch.stack([-across[:, 1], across[:, 0]], 1), dim=1)
        mouth = mouth * torch.where((mouth * front).sum(1) < 0, -1.0, 1.0)[:, None]
        low, high = OWN_GRIP["out_m"]
        in_hand[:, :2] -= own[:, None] * mouth * (low + (high - low) * u())[:, None]
        ahead_m = torch.where(above, 0.03 * u(), 0.02 + 0.1 * u())
        aside_m = torch.where(above, 0.06 * (2 * u() - 1), 0.04 * (2 * u() - 1) * (ahead_m > 0.08))
        sideways = torch.stack([-mouth[:, 1], mouth[:, 0]], 1)
        in_hand[:, :2] += short[:, None] * (mouth * ahead_m[:, None] + sideways * aside_m[:, None])
        # Where the hand is open around the thing, the thing stands against its fixed pad.
        to_fixed = -torch.nn.functional.normalize(across[:, :2], dim=1)
        in_hand[:, :2] += (kind == GRASP)[:, None] * to_fixed * (wider / 2 - 0.001)[:, None]
        in_reach = holding | near
        at_hand = in_hand.clone()
        if missed.any():
            # Half of them knocked over. Ahead of the hand's mouth or beside it, not behind, where
            # the palm is; and on the table: else on the other side, else straight ahead.
            # As near as the shut hand leaves room: places are drawn until one is clear of every
            # part of the robot, each taken as a ball.
            lies = roll() < 0.5
            reach = torch.hypot(half[:, 0], torch.where(lies, half[:, 2], half[:, 1]))
            left = missed
            in_hand[:, :2] += missed[:, None] * mouth * (MISSED_M[1] + MISSED_FAR_M)
            for _ in range(16):
                by, far = 1.7 * (2 * roll() - 1), MISSED_M[0] + (MISSED_M[1] - MISSED_M[0]) * roll()
                far = far + MISSED_FAR_M * roll() * (roll() < 0.25)
                moved = torch.cat(
                    [at_hand[:, :2] + turned(mouth, by) * far[:, None], at_hand[:, 2:]], 1
                )
                fits = left & (self._room(moved, reach) > 0.005) & over_table(first, moved, 0.04)
                in_hand = torch.where(fits[:, None], moved, in_hand)
                left = left & ~fits
        place = torch.where(in_reach[:, None], in_hand, rests)
        yaw = torch.where(in_reach & ~lain, torch.atan2(across[:, 1], across[:, 0]) + askew, yaw)
        if self.floor:
            # Standing at a thing on the floor: it lies where a hand reaches it once the legs
            # bend, on the side of the hand that is to take it.
            here = lain & near
            ahead_m = FLOOR_AHEAD_M[0] + (FLOOR_AHEAD_M[1] - FLOOR_AHEAD_M[0]) * u()
            aside_m = FLOOR_ASIDE_M[0] + (FLOOR_ASIDE_M[1] - FLOOR_ASIDE_M[0]) * u()
            aside_m = aside_m * torch.where(self._reaches == 0, 1.0, -1.0)
            sideways = torch.stack([-front[:, 1], front[:, 0]], 1)
            spot = at + front * ahead_m[:, None] + sideways * aside_m[:, None]
            around, _ = self._table(torch.cat([spot - 0.2 * front, front], 1), inward, 0 * inward)
            tables[:, 0] = torch.where(here[:, None], around, tables[:, 0])
            on_floor = torch.cat([spot, rests[:, 2:]], 1)
            place = torch.where(here[:, None], on_floor, place)
            self._furnish(mask, tables, half)
        self._floor = torch.where(mask, lain, self._floor)
        self._was_low, self._parked = self._was_low | mask, self._parked & ~mask
        q, qv = r.thing_q[0], r.thing_v[0]
        whole = torch.cat([place, yaw_quat(yaw)], 1)
        if self.lying:
            # A share of the things that stand on a table lie on their side there, as one does
            # that a hand has knocked over.
            down = ~holding & (u() < self.lying)
            whole = torch.where(down[:, None], on_its_side(place, yaw, half), whole)
        if missed.any():
            turn = yaw + math.pi * roll()
            stands = torch.cat([place, yaw_quat(turn)], 1)
            knocked = torch.where(lies[:, None], on_its_side(place, turn, half), stands)
            whole = torch.where(missed[:, None], knocked, whole)
        if (kind == PLACED).any():
            spot = place[:, :2] + 0.01 * (2 * roll(2) - 1)
            mark[:, :2] = torch.where((kind == PLACED)[:, None], spot, mark[:, :2])
            self._mark = torch.where(chosen, mark, self._mark)
        r.qpos[:, q : q + 7] = torch.where(chosen, whole, r.qpos[:, q : q + 7])
        # A thing in the hand of a robot that walks goes along with it.
        in_grip = (kind == GRIPPED) | (kind == CARRY) | (kind == OVER)
        along_too = torch.zeros(n, 6, device=device)
        along_too[:, :2] = r.qvel[:, :2] * in_grip[:, None]
        r.qvel[:, qv : qv + 6] = torch.where(chosen, along_too, r.qvel[:, qv : qv + 6])
        self._settling = torch.where(mask, SETTLE_STEPS * in_grip, self._settling)
        self._rest = torch.where(chosen, place, self._rest)
        if self.shelves:
            self._shelve(mask)
        # What it was told: where the thing stood, and the mark, each a little wrong.
        # A hand that missed shut where it was told that the thing stood.
        stood = torch.where(on_first[:, None], torch.where(missed[:, None], at_hand, place), rests)
        told = torch.stack([stood, mark], 1) + torch.tensor(TOLD_OFF_M, device=device) * (
            2 * u(2, 3) - 1
        )
        self._told_at = torch.where(chosen[:, None], told, self._told_at)
        self._drift = torch.where(chosen, DRIFT * (2 * u(2) - 1), self._drift)
        self._turns = torch.where(mask, TURN_DRIFT_RAD_S * (2 * u() - 1), self._turns)
        self._walked = torch.where(mask, 0.0, self._walked)
        self._told_step = torch.where(mask, 0, self._told_step)
        self._neared = self._neared & ~mask[:, None]
        self._said = torch.where(chosen, 0.0, self._said)
        self._led = torch.where(mask, u() < self.led, self._led)
        self._anew = self._anew | mask
        self._tall = torch.where(mask, r.qpos[:, 2], self._tall)
        self._tall = torch.where(mask & crouched, self._stand[2], self._tall)
        # What the guide goes by, before the first step says it.
        grips = (self.kind >= GRIPPED) & (self.kind <= OVER)
        self._holds = torch.where(mask, grips, self._holds)
        on_table = (self.kind == GRIPPED) & ~raised
        self._resting = torch.where(mask, on_table, self._resting)
        self._clear = torch.where(mask, CLEAR_STEPS * ~on_table, self._clear)
        self._settled = torch.where(mask, set_down, self._settled)
        self._low_in_hand = self._low_in_hand & ~mask
        self._stood = self._stood & ~mask
        self._nudges = torch.where(mask, roll() < self.nudged, self._nudges)
        self._lingers = torch.where(mask, roll() < self.linger, self._lingers)

        self._act = torch.where(chosen, 0.0, self._act)
        self._did = torch.where(chosen, 0.0, self._did)
        self._before = torch.where(chosen, 0.0, self._before)
        for values in (self._placed_s, self._air):
            values.masked_fill_(mask.reshape(-1, *[1] * (values.dim() - 1)), 0.0)
        self.episode_length_buf.masked_fill_(mask, 0)
        # The hand holds a thing in a wedge, which lets go of a slippery one when the body
        # shakes: the thing is rough at first and as smooth as cardboard at the top.
        rough = r.physics.own("geom_friction")[:, r.things[0], 0]
        rough.copy_(torch.where(mask, GRIP[0] + (GRIP[1] - GRIP[0]) * level, rough))
        r.physics.restart(mask)
        self._fresh = mask.clone()

    def _furnish(self, mask: torch.Tensor, tables: torch.Tensor, half: torch.Tensor) -> None:
        chosen = mask[:, None]
        self._tables = torch.where(chosen[:, None], tables, self._tables)
        self._half = torch.where(chosen, half, self._half)
        middle = torch.cat([tables[..., :2], tables[..., 3:4] / 2], -1)
        size = torch.stack([tables[..., 4], tables[..., 5], tables[..., 3] / 2], -1)
        if self.floor:
            # A table that is the floor has no box: it waits under the floor.
            none = tables[..., 3] < 1e-3
            middle[..., 2] = torch.where(none, -1.0, middle[..., 2])
            size[..., 2] = torch.where(none, 0.01, size[..., 2])
        self.robots.furnish(mask, middle, yaw_quat(tables[..., 2]), size)
        self.robots.shape_things(mask, half[:, None])

    def _shelve(self, mask: torch.Tensor) -> None:
        """Behind a share of the tables a shelf with boxes on it, which only the camera sees: a
        workplace has things behind its tables, and a network that never saw any reaches wrong
        when it does."""
        r, n, dev = self.robots, self.num_envs, self.device

        def u(low: float, high: float, *shape: int) -> torch.Tensor:
            return low + (high - low) * torch.rand(n, 2, *shape, device=dev)

        tables = self._tables
        cos, sin = tables[..., 2].cos(), tables[..., 2].sin()
        off = torch.stack([self._rest, self._mark], 1)[..., :2] - tables[..., :2]
        local = torch.stack(
            [cos * off[..., 0] + sin * off[..., 1], cos * off[..., 1] - sin * off[..., 0]], -1
        )
        # The thing or the mark is near the edge that the robot comes to: the shelf is opposite.
        deep = (local.abs() / tables[..., 4:6]).argmax(-1, keepdim=True)
        back = -torch.sign(local.gather(-1, deep))
        back = torch.where(back == 0, torch.ones_like(back), back)
        depth = 0.15 * u(0.7, 1.3, 1)
        far = back * (tables[..., 4:6].gather(-1, deep) + u(0.0, 0.3, 1) + depth)
        levels = torch.tensor([0.5, 0.95, 1.4], device=dev) + u(-0.1, 0.1, 3)
        zero, wide = torch.zeros(n, 2, 1, device=dev), 0.6 * u(0.8, 1.2, 1)
        boards = (
            zero.expand(-1, -1, 3),
            wide.expand(-1, -1, 3),
            levels,
            torch.full_like(levels, 0.02),
        )
        ends = (torch.cat([-wide, wide], -1), torch.full((n, 2, 2), 0.015, device=dev))
        ends = (
            *ends,
            torch.full((n, 2, 2), 0.7, device=dev),
            torch.full((n, 2, 2), 0.7, device=dev),
        )
        along = torch.tensor([-0.4, 0.0, 0.4] * 2, device=dev) * wide / 0.6 + u(-0.04, 0.04, 6)
        tall = u(0.075, 0.15, 6)
        boxes = (along, u(0.06, 0.15, 6), levels[..., [0, 0, 0, 1, 1, 1]] + tall, tall)
        side, half_side, high, half_high = (
            torch.cat(v, -1) for v in zip(boards, ends, boxes, strict=True)
        )
        far, depth = far.expand_as(side), depth.expand_as(side)
        x_deep = (deep == 0).expand_as(side)
        x, y = torch.where(x_deep, far, side), torch.where(x_deep, side, far)
        cos, sin = cos[..., None], sin[..., None]
        at = torch.stack(
            [tables[..., 0:1] + cos * x - sin * y, tables[..., 1:2] + sin * x + cos * y, high], -1
        )
        there = torch.rand(n, 2, 1, device=dev) < self.shelves
        at[..., 2] = torch.where(there, at[..., 2], torch.full_like(high, -50.0))
        half = torch.stack(
            [
                torch.where(x_deep, depth, half_side),
                torch.where(x_deep, half_side, depth),
                half_high,
            ],
            -1,
        )
        turn = rotation(yaw_quat(tables[..., 2]))[:, :, None].expand(-1, -1, side.shape[-1], -1, -1)
        new = tuple(v.flatten(1, 2) for v in (at, turn, half))
        old = r.scenery if r.scenery is not None and r.scenery[0].dim() == 3 else new
        chosen = mask.reshape(-1, 1, 1)
        r.scenery = (
            torch.where(chosen, new[0], old[0]),
            torch.where(chosen[..., None], new[1], old[1]),
            torch.where(chosen, new[2], old[2]),
        )

    # A try that is given, not drawn: one that another simulator recorded (`parity.py`).

    def stage(
        self, tables: torch.Tensor, half: torch.Tensor, mark: torch.Tensor, told_at: torch.Tensor
    ) -> None:
        """Every robot's two tables (of each its middle on the floor plan, yaw, top, half across
        and deep), half the thing's size, the middle of the thing on its mark, and where it was
        told that the thing and the mark are, in the world."""
        self._furnish(preflight.everyone(self), tables, half)
        self._mark, self._told_at = mark.clone(), told_at.clone()
        self._rest = told_at[:, 0].clone()
        self.kind.fill_(FAR)

    def put(
        self, qpos: torch.Tensor, qvel: torch.Tensor, told: torch.Tensor, last: torch.Tensor
    ) -> None:
        """Every robot in this state, with what each joint is told and its last action, as if
        its try had just begun."""
        r, everyone = self.robots, preflight.everyone(self)
        r.place(everyone, qpos, qvel, told[:, self._body])
        r.head_target.copy_(told[:, self._head])
        r.hand_target.copy_(told[:, self._jaws])
        r.physics.restart(everyone)
        self._told = told.clone()
        self._act, self._before, self._did = last.clone(), last.clone(), last.clone()
        self._walked.zero_()
        self._neared.zero_()
        self._placed_s.zero_()
        self._told_step.zero_()
        self.episode_length_buf.zero_()
        self._tall = r.qpos[:, 2].clone()
        self._fresh = everyone
        r.forward()
        self._moved = self._style()

    @property
    def told(self) -> torch.Tensor:
        """The angle that each joint is told, in the network's order."""
        return self._told

    # What it knows

    def _frame(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r = self.robots
        front = torch.nn.functional.normalize(rotation(r.qpos[:, 3:7])[:, :2, 1], dim=1)
        left = torch.stack([-front[:, 1], front[:, 0]], 1)
        return r.qpos[:, :3], front, left

    def _local(self, points: torch.Tensor, offset: bool = True) -> torch.Tensor:
        """Ahead, left and up of the trunk's origin, as the trunk is turned (not tilted)."""
        at, front, left = self._frame()
        shape = [len(at)] + [1] * (points.dim() - 2)
        off = points - at.reshape(*shape, 3) if offset else points
        return torch.stack(
            [(off[..., :2] * front.reshape(*shape, 2)).sum(-1),
             (off[..., :2] * left.reshape(*shape, 2)).sum(-1), off[..., 2]], -1,
        )  # fmt: skip

    def looks(self, own: torch.Tensor) -> torch.Tensor:
        """The head's steps: those that turn its camera to the mark once the thing is in a hand and
        clear of its table, and `own` otherwise. For a network that copies another one, which knew
        where the mark is without looking; a head that was told where to look before the grip too
        made such a network reach worse."""
        r = self.robots
        eye, view = r.camera
        carries = (self._holds & ~self._resting)[:, None]
        to = self._mark - eye

        def turned(way: torch.Tensor) -> torch.Tensor:
            way = self._local(way, offset=False)
            return torch.stack(
                [torch.atan2(way[:, 1], way[:, 0]), torch.atan2(way[:, 2], way[:, :2].norm(dim=1))],
                1,
            )

        off = turned(to) - turned(view[:, :, 1])
        off[:, 0] = (off[:, 0] + math.pi) % (2 * math.pi) - math.pi
        head = self._head
        asked = (r.qpos[:, r.head_q] + off).clamp(self._least[head], self._most[head])
        steps = ((asked - self._told[:, head]) / STEP_RAD).clamp(-MOST, MOST)
        return torch.where(carries, steps, own)

    def _hands(self) -> torch.Tensor:
        return self.robots.geom_pos[:, self._pads].mean(2)

    def _thing(self) -> tuple[torch.Tensor, torch.Tensor]:
        r, q = self.robots, self.robots.thing_q[0]
        return r.qpos[:, q : q + 3], r.qpos[:, q + 3 : q + 7]

    def _touching(self) -> torch.Tensor:
        return check.pads_touching(self.robots, self.robots.things)

    def _between(self, thing: torch.Tensor) -> torch.Tensor:
        """For each hand, whether the thing's middle is between its two pads."""
        pads = self.robots.geom_pos[:, self._pads]
        fixed, moving = pads[:, :, 0], pads[:, :, 1]
        across = moving - fixed
        off = thing[:, None] - fixed
        t = (off * across).sum(-1) / across.square().sum(-1).clamp(min=1e-6)
        aside = (off - t[..., None] * across).norm(dim=-1)
        return (t > 0.1) & (t < 0.9) & (aside < 0.03)

    def _astride(self, thing: torch.Tensor) -> torch.Tensor:
        """How nearly the hand that reaches has the thing between its pads, from 0 to 1."""
        pads = self.robots.geom_pos[:, self._pads]
        fixed, across = pads[:, :, 0], pads[:, :, 1] - pads[:, :, 0]
        off = thing[:, None] - fixed
        t = (off * across).sum(-1) / across.square().sum(-1).clamp(min=1e-6)
        aside = (off - t[..., None] * across).norm(dim=-1)
        near = (torch.exp(-aside / 0.03) + torch.exp(-aside / 0.15)) / 2
        # Lined up with the mouth of the hand counts from a way back: a hand that comes from the
        # side ends with a pad against the thing, and from there no small move brings it between.
        # Against the fixed pad, not in the middle: the pad that closes then presses the thing
        # on the other one. Across a gap it pushes the thing near its top, and the thing tips.
        against = (self._half[:, 0] + PAD_M)[:, None]
        beside = (t * across.norm(dim=-1) - against).abs()
        lined = (torch.exp(-beside / 0.02) + torch.exp(-beside / 0.06)) / 2
        # Only with the pads beside each other: one above the other, the thing never comes between.
        flat = 1 - torch.nn.functional.normalize(across, dim=-1)[..., 2].abs()
        return (lined * near * flat).gather(1, self._reaches[:, None])[:, 0]

    def _posed(self, s: dict[str, torch.Tensor]) -> torch.Tensor:
        """How nearly the arm on the thing's side is told what an arm was told that held the
        thing where it stood at the start, from 0 to 1, while the thing still stands there on
        the first table. An arm that comes another way ends with a joint at its end and a pad
        on top of the thing."""
        arms = self._arm.reshape(2, -1)[self._reaches]
        miss = (self._told.gather(1, arms) - self._reached).abs().mean(1)
        still = (s["thing"] - self._rest).norm(dim=1) < 0.03
        known = ((self.kind == AT) | (self.kind == GRASP) | (self.kind == SHORT)) & ~self._floor
        # It goes on while it holds the thing: else gripping would cost what the pose paid.
        return torch.where(s["gripped"], 1.0, known * still * torch.exp(-miss / 0.15))

    def _level(self, thing: torch.Tensor) -> torch.Tensor:
        """How level the hand that reaches holds its pads, one beside the other, as it nears the
        thing, from 0 to 1. With one above the other the table is in the lower one's way."""
        pads = self.robots.geom_pos[:, self._pads]
        across = torch.nn.functional.normalize(pads[:, :, 1] - pads[:, :, 0], dim=-1)
        away = (pads.mean(2) - thing[:, None]).norm(dim=-1)
        level = (1 - across[..., 2].abs()) * torch.exp(-away / 0.3)
        return level.gather(1, self._reaches[:, None])[:, 0]

    def _on(self, table: int, thing: torch.Tensor) -> torch.Tensor:
        """Whether the thing's middle is over that table."""
        return over_table(self._tables[:, table], thing)

    def _own(self) -> list[torch.Tensor]:
        r = self.robots
        angles = r.qpos[:, self._q] - self._start
        speeds = r.qvel[:, self._v] * HUMANOID["speed_scale"]
        last = self._did if self.absolute else self._act
        return [r.gyro, r.up, angles, speeds, self._told - self._start, last]

    def _known(self) -> torch.Tensor:
        r = self.robots
        at, front, _ = self._frame()
        thing, quat = self._thing()
        facing = torch.atan2(front[:, 1], front[:, 0]) - math.pi / 2
        turn = rotation(quat)
        yaw = torch.atan2(turn[:, 1, 0], turn[:, 0, 0]) - facing
        v = r.thing_v[0]
        tables = self._tables
        table_at = torch.cat([tables[..., :2], tables[..., 3:4]], -1)
        table_yaw = tables[..., 2] - facing[:, None]
        table = torch.cat(
            [self._local(table_at), torch.sin(2 * table_yaw)[..., None],
             torch.cos(2 * table_yaw)[..., None], tables[..., 4:] * 2], -1,
        )  # fmt: skip
        hands = self._local(self._hands())
        there = self._local(thing)
        feet = r.geom_pos[:, r.feet]
        speed = ahead_left_up((r.qvel[:, None, :3] @ rotation(r.qpos[:, 3:7]))[:, 0])
        columns = [
            *self._own(), at[:, 2:3], speed, there, torch.sin(2 * yaw)[:, None],
            torch.cos(2 * yaw)[:, None], turn[:, 2, 2:3], self._half * 10,
            self._local(r.qvel[:, v : v + 3], offset=False), self._local(self._mark),
            table.flatten(1), hands.flatten(1), (there[:, None] - hands).flatten(1) * 3,
            self._touching().flatten(1).float(), self._local(feet).flatten(1),
            (feet[..., 2] < DOWN_M).float(),
        ]  # fmt: skip
        return torch.cat(columns, 1).nan_to_num()

    def senses(self) -> torch.Tensor:
        """What the robot itself knows of a moment, as `whole_row` of robots-gym builds it: where it
        was told that the thing stood and the mark is, by its own reckoning, and what it measures
        of its body."""
        r, noise = self.robots, self.noise

        def rough(values: torch.Tensor, size: float) -> torch.Tensor:
            return values + noise * size * torch.randn_like(values)

        off = (self._drift * self._walked[:, None] * noise)[:, None]
        told = self._told_at.clone()
        told[..., :2] += off
        places = self._local(told)
        # Its reckoning of where it faces drifts with time, and the places turn about it.
        by = self._turns * noise * (self.episode_length_buf - self._told_step) / DECISION_HZ
        cos, sin = torch.cos(by)[:, None], torch.sin(by)[:, None]
        ahead, left = places[..., 0].clone(), places[..., 1].clone()
        places[..., 0], places[..., 1] = cos * ahead - sin * left, sin * ahead + cos * left
        if self.sees:
            # What its camera has in view it sees where it is, as a detector on its picture would
            # say: a thing that the hand has pushed is no longer where it was told.
            eye, view = r.camera
            true = torch.stack([self._thing()[0], self._mark], 1)
            to = true - eye[:, None]
            far = to.norm(dim=-1)
            along = (to * view[:, None, :, 1]).sum(-1) / far.clamp(min=1e-6)
            seen = (along > math.cos(SEES_RAD)) & (far < SEES_M)
            true = true + noise * SEEN_OFF_M * torch.randn_like(true)
            sight = self._local(true)
            places = torch.where(seen[..., None], sight, places)
            # What it saw last is what it knows from then on, as in robots-gym: kept so that
            # its reckoning, drifting on from here, gives this place now.
            ahead = cos * sight[..., 0] + sin * sight[..., 1]
            left = cos * sight[..., 1] - sin * sight[..., 0]
            at, front, side = self._frame()
            flat = (
                at[:, None, :2]
                + ahead[..., None] * front[:, None]
                + left[..., None] * side[:, None]
            )
            kept = torch.cat([flat - off, true[..., 2:]], -1)
            self._told_at = torch.where(seen[..., None], kept, self._told_at)
        angles = rough(r.qpos[:, self._q], 0.01) - self._start
        speeds = rough(r.qvel[:, self._v], 0.2)
        told = self._told - self._start
        row = whole_row(
            places, rough(r.gyro, 0.05), rough(r.up, 0.02), angles, speeds, told, self._act
        )
        return row.nan_to_num()

    def sensed(self) -> Row:
        """`senses`'s row, for its mirror image."""
        vector, turn = signs(self.device, 1, -1, 1), signs(self.device, -1, 1, -1)
        every, swap = self.num_actions, self.observed.actions
        mirrors = [vector, vector, turn, vector, swap, swap, swap, swap]
        parts = zip(SENSED, mirrors, strict=True)
        return Row(*((name, size or every, mirror) for (name, size), mirror in parts))

    def get_observations(self) -> TensorDict:
        known = self._known()
        left = 1 - self.episode_length_buf / self.max_episode_length
        critic = torch.cat([known, 0.1 * self.robots.torques, left[:, None]], 1).nan_to_num()
        groups = {"policy": known, "critic": critic}
        return TensorDict(groups, batch_size=self.num_envs, device=self.device)

    # What it does

    def success(self) -> torch.Tensor:
        """The thing has stood on its mark for a second, let go of; where the try lingers, for
        `LINGER_S` more."""
        return self._placed_s > 1.0 + LINGER_S * self._lingers

    def _shown(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The steps that the walking network would take with the legs towards where the robot is
        going, and whether it is far enough from there to walk."""
        if self.walking is None:
            return None
        r = self.robots
        at, front, left = self._frame()
        thing = self._thing()[0][:, :2]
        # With the thing in its hand, the thing is to come over the mark; before that, the thing
        # is to come within reach, ahead of the trunk.
        reach = at[:, :2] + GRASP_M * front
        # A thing on the floor is to come beside the feet, where a hand gets down to it.
        low = ~self._holds & (self._thing()[0][:, 2] < LOW_M) & (self.floor > 0)
        reach = torch.where(low[:, None], at[:, :2], reach)
        gap = torch.where(self._holds[:, None], self._seeks - thing, thing - reach)
        ahead, aside = (gap * front).sum(1), (gap * left).sum(1)
        # A hand is beside the trunk, so the thing is to come ahead of a shoulder, not the chest.
        side = torch.where(aside < 0, -1.0, 1.0)
        beside = side * (aside.abs() - aside.abs().clamp(*HAND_ASIDE_M))
        beside = torch.where(low, side * (aside.abs() - aside.abs().clamp(*FLOOR_ASIDE_M)), beside)
        aside = torch.where(self._holds, aside, beside)
        # Nor need it come to the middle of the arm's reach: a step or a turn for that moves
        # the thing from where the arm was going.
        short = ahead - ahead.clamp(ARM_REACH_M[0] - GRASP_M, ARM_REACH_M[1] - GRASP_M)
        short = torch.where(low, ahead - ahead.clamp(*FLOOR_AHEAD_M), short)
        ahead = torch.where(self._holds, ahead, short)
        far = torch.hypot(ahead, aside)
        # With the thing lower than the table ahead it waits a step away until it is raised.
        # And it does not walk off with a thing that still rests on its table.
        near_mark = (self._seeks - at[:, :2]).norm(dim=1) < 0.65
        waits = self._resting | (self._low_in_hand & near_mark)
        # With a hand at the thing the legs stand, and the arm does the rest.
        to_hand = (self._hands() - self._thing()[0][:, None]).norm(dim=-1).amin(1)
        waits = waits | (~self._holds & (to_hand < HAND_AT_M))
        if self.floor:
            # Nor does the walk take over legs that are bent low: they stand up first.
            waits = waits | (at[:, 2] < self._tall - 0.1)
            # Once it stands where a hand gets down to the thing it stays, until the thing is a
            # step away: no hand is at a thing on the floor to hold the legs still, and legs
            # that bend move the trunk, so that walk and bending legs would take turns.
            self._parked = low & ((far <= 0.06) | (self._parked & (far < 0.15)))
            waits = waits | self._parked
        # Nor does it walk its knees into a table: the arm does the rest from a step away.
        tables = self._tables
        off = at[:, None, :2] - tables[..., :2]
        cos, sin = torch.cos(tables[..., 2]), torch.sin(tables[..., 2])
        inside = torch.stack(
            [cos * off[..., 0] + sin * off[..., 1], cos * off[..., 1] - sin * off[..., 0]], -1
        )
        half = tables[..., 4:6]
        edge = (inside.abs() - half).clamp(min=0).norm(dim=-1)
        # Ahead is where the table's nearest point is, not its middle: beside a table that it
        # has turned away from, it is free to walk.
        to = torch.maximum(torch.minimum(inside, half), -half) - inside
        to = torch.stack(
            [cos * to[..., 0] - sin * to[..., 1], sin * to[..., 0] + cos * to[..., 1]], -1
        )
        before = (torch.nn.functional.normalize(to, dim=-1) * front[:, None]).sum(-1) > 0.6
        blocking = (edge < STAND_OFF_M) & before & (tables[..., 3] > 1e-3)
        blocked = blocking.any(1)
        # On which side the table in its way is: it steps aside along it, away from that side.
        beside = (
            (torch.nn.functional.normalize(to, dim=-1) * left[:, None]).sum(-1) * blocking
        ).sum(1)
        go = (far > 0.06) & ~waits & ~self._settled
        # With the thing in its hand and a way to go it turns its trunk to the mark, as a person
        # faces where they carry something. Turning by where the thing must go would point it
        # anywhere when the hand is off to one side. Near the mark the thing's own way counts.
        # It goes to where it can stand at the edge that the mark is nearest to, an arm's length
        # from the mark: from another edge the mark may be out of reach.
        second = self._tables[:, 1]
        deep = torch.stack([-torch.sin(second[:, 2]), torch.cos(second[:, 2])], 1)
        inner = ((second[:, :2] - self._seeks) * deep).sum(1)
        into = deep * torch.where(inner < 0, -1.0, 1.0)[:, None]
        to_spot = self._seeks - GRASP_M * into - at[:, :2]
        bearing = torch.atan2((to_spot * left).sum(1), (to_spot * front).sum(1))
        on_the_way = self._holds & (to_spot.norm(dim=1) > 0.15)
        angle = torch.where(on_the_way, bearing, torch.atan2(aside, ahead))
        # Before it has the thing it goes likewise to the edge that the thing is nearest to, and
        # turns to face the table there: from beside a table the hand does not come round the thing.
        first = self._tables[:, 0]
        deep = torch.stack([-torch.sin(first[:, 2]), torch.cos(first[:, 2])], 1)
        inner = ((first[:, :2] - thing) * deep).sum(1)
        into = deep * torch.where(inner < 0, -1.0, 1.0)[:, None]
        to_edge = thing - GRASP_M * into - at[:, :2]
        skewed = torch.atan2((into * left).sum(1), (into * front).sum(1))
        seeking = ~self._holds & ~waits & self._on(0, self._thing()[0]) & ~low
        coming = seeking & (to_edge.norm(dim=1) > 0.35)
        turning = seeking & ~coming & (skewed.abs() > 0.5)
        bearing = torch.atan2((to_edge * left).sum(1), (to_edge * front).sum(1))
        angle = torch.where(coming, bearing, torch.where(turning, skewed, angle))
        on_the_way = on_the_way | coming | turning
        go = go | ((coming | turning) & ~self._settled)
        # Not yet where it can stand, it goes there, however near the thing is to its mark.
        long = (far > 0.15) | on_the_way
        go = go & (long | ~blocked)
        # At a table it turns on the spot until the table is no longer ahead.
        stride = ~blocked * ~turning * 0.4 * torch.cos(angle).clamp(min=0)
        # A long way: it turns to it and walks. A short way: one step ahead, back or aside, and
        # not slower than the walk can step; the walk learned these one at a time.
        along = ahead.abs() > aside.abs()
        # Turned to where it goes with a table still in the way, on its way with the thing.
        dodge = (
            -0.15
            * torch.where(beside < 0, -1.0, 1.0)
            * (blocked & on_the_way & (angle.abs() < 0.4))
        )
        pace = (1.5 * far).clamp(min=0.12, max=0.2)
        wish = (
            torch.stack(
                [
                    torch.where(long, stride, along * pace * ahead.sign()),
                    torch.where(long, dodge, ~along * pace * aside.sign()),
                    torch.where(long, 1.5 * angle, 0.0).clamp(-1, 1),
                ],
                1,
            )
            * go[:, None]
        )
        # With a thing in its hand or an arm out for it, it turns gently.
        close = (thing - at[:, :2]).norm(dim=1) < 0.7
        gentle = torch.where(self._holds | close, 0.5, 1.0)
        wish[:, 2] = wish[:, 2].clamp(-gentle, gentle)
        # It stands for a moment at the start of a try and then eases into its walk: the hand has
        # to settle on what it holds first.
        ease = ((self.episode_length_buf - EASE_STEPS[0]) / EASE_STEPS[1]).clamp(0, 1)
        go = go & (ease > 0)
        wish = wish * ease[:, None]
        if self.wished is not None:
            wish, go = self.wished.expand(len(wish), -1), torch.ones_like(go)
        self._wish = wish
        told = self._told[:, self._body]
        # It remembers what it said itself, as where it learned, not what the legs were told.
        angles, speeds = r.angles - r.start, r.speeds
        if self.arms_hidden:
            # It learned to walk with its arms near its sides: with one held out it stands.
            angles, speeds = angles.clone(), speeds.clone()
            angles[:, self._arm], speeds[:, self._arm] = 0.0, 0.0
        seen = torch.cat([wish, r.gyro, -r.up, angles, speeds, self._said], 1)
        self._said = self.walking(seen)
        if self.steadying is not None:
            # With an arm held out it falls without the correction that it has in robots-gym.
            row = walk_row(seen, len(r.joints))[:, None]
            frames = torch.cat([self._rows[:, 1:], row], 1)
            self._rows = torch.where(self._anew[:, None, None], row, frames)
            self._anew = torch.zeros_like(self._anew)
            self._said = self._said + self.steadying(self._rows.flatten(1))
        wanted = r.start + WALK_RAD * self._said.clamp(-WALK_MOST, WALK_MOST)
        self._wanted = wanted[:, self._legs]
        return ((wanted - told) / STEP_RAD).clamp(-MOST, MOST)[:, self._legs], go

    def _state(self) -> dict[str, torch.Tensor]:
        """What the reward and the end of a try go by."""
        r = self.robots
        thing, quat = self._thing()
        touching = self._touching()
        gripped = check.gripped(touching)
        # Its lowest point, however it is turned: in the hand it tilts with the hand, which has
        # no joint to keep it upright, and it may lie where it is put, as in the exam.
        bottom = thing[:, 2] - (rotation(quat)[:, 2].abs() * self._half).sum(1)
        tops = self._tables[..., 3]
        over = torch.stack([self._on(0, thing), self._on(1, thing)], 1)
        ground = (tops * over).amax(1)
        off = (thing[:, :2] - self._mark[:, :2]).norm(dim=1)
        stands = over[:, 1] & ((bottom - tops[:, 1]).abs() < 0.01)
        v = r.thing_v[0]
        calm = r.qvel[:, v : v + 3].norm(dim=1) < 0.05
        there = stands & (off < self.checks.placed_m)
        dropped = (bottom < ground - 0.05) | (~over.any(1) & ~gripped & (bottom < 0.25))
        return {
            "thing": thing, "touching": touching, "gripped": gripped, "bottom": bottom,
            "ground": ground, "off": off, "there": there, "stands": stands,
            "placed": there & ~touching.flatten(1).any(1) & calm,
            # Where things are picked up from the floor, one that lies there is not lost.
            "dropped": dropped & (self.floor == 0),
            "floored": ~gripped & (thing[:, 2] < LOW_M),
        }  # fmt: skip

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        r = self.robots
        if self.nudged:
            self._nudge()
        a = actions.clamp(-MOST, MOST)
        if self.gazes:
            # The head looks where `looks` says, as the legs go where the guide says: the rest of
            # the body learns with the head that a network copying this one is given.
            a = a.clone()
            a[:, self._head] = self.looks(a[:, self._head])
        change = (a - self._act).square().sum(1)
        bend = (a - 2 * self._act + self._before).square().sum(1)
        self._before, self._act = self._act, a
        shown = self._shown()
        # For a network that learns its legs from the guide: its steps, and where it goes.
        self.shown = shown
        # Where its own steps would bring the legs, whoever moves them.
        own = (self._told + STEP_RAD * a)[:, self._legs]
        if shown is not None:
            # In some robots the walking network moves the legs itself while there is a way to go,
            # so that the rest of the body practises on a robot that walks.
            a = a.clone()
            legs = self._legs[None].expand(len(a), -1)
            taken = (self._led & shown[1])[:, None]
            a.scatter_(1, legs, torch.where(taken, shown[0], a[:, self._legs]))
        step = STEP_RAD * a
        most = JAW_RAD_S / DECISION_HZ
        step[:, self._jaws] = step[:, self._jaws].clamp(-most, most)
        was = self._told
        asked = was + step
        self._told = asked.clamp(self._least, self._most)
        if shown is not None and self.direct:
            # Legs that the guide moves get its angles as they are, as the walking network's
            # legs do where it runs: through steps of a limited size they lag and walk roughly.
            legs = self._legs
            exact = self._wanted.clamp(self._least[legs], self._high[legs])
            self._told[:, legs] = torch.where(taken, exact, self._told[:, legs])
        if self.absolute:
            legs = self._legs
            given = r.start[legs] + WALK_RAD * actions[:, legs].clamp(-WALK_MOST, WALK_MOST)
            given = given.clamp(self._least[legs], self._high[legs])
            self._told[:, legs] = torch.where(self._led[:, None], self._told[:, legs], given)
            # A network that copies another gives its legs angles. The one it copies learned with
            # its own last steps before it, so it is shown the steps that those angles came to.
            stepped = ((self._told - was) / STEP_RAD).clamp(-MOST, MOST)[:, legs]
            self._did = self._act.clone()
            self._did[:, legs] = torch.where(self._led[:, None], self._did[:, legs], stepped)
            if self.heard:
                said = (self._told[:, legs] - r.start[legs]) / WALK_RAD
                self._said[:, legs] = torch.where(self._led[:, None], self._said[:, legs], said)
        # Steps past a joint's end do nothing, so nothing would tell the network to stop them.
        past = (asked - self._told).abs().sum(1)
        r.target.copy_(self._told[:, self._body])
        r.head_target.copy_(self._told[:, self._head])
        r.hand_target.copy_(self._told[:, self._jaws])
        weight = -float(r.host.opt.gravity[2] * r.host.body_mass[self._thing_body])
        self._borne[:, self._thing_body, 2] = weight * (self._settling > 0)
        self._settling = (self._settling - 1).clamp(min=0)
        r.step()
        r.forward()
        self.episode_length_buf += 1

        moved, was = self._style(), self._moved
        w = self.weights
        s = self._state()
        thing, gripped = s["thing"], s["gripped"]
        at, front, _ = self._frame()
        hands = self._hands()
        apart = (hands - thing[:, None]).norm(dim=-1)
        # Coming from far, the hand that reaches is the one on the thing's side, as in every pose
        # that holds a thing: with the other one a joint of the arm ends at its end. Only that
        # hand's reach is paid, or it takes either hand and half of the time the wrong one.
        aside = ((thing[:, :2] - r.qpos[:, :2]) * self._frame()[2]).sum(1)
        free = (self.kind == FAR) & ~gripped & (apart.amin(1) > 0.15)
        sided = torch.where(aside > 0.03, 0, torch.where(aside < -0.03, 1, self._reaches))
        self._reaches = torch.where(free, sided, self._reaches)
        near = apart.gather(1, self._reaches[:, None])[:, 0]
        # Before it has the thing it goes for the thing, then for the mark.
        seeking = ~gripped & ~s["there"]
        goal = torch.where(gripped[:, None], self._mark, thing)
        to_goal = goal[:, :2] - at[:, :2]
        far = to_goal.norm(dim=1)
        fresh = self._fresh
        style = self.prior.pay(was, moved) if self.prior and w["style"] else 0 * far
        coming = torch.where(fresh, 0.0, (self._far - far) * DECISION_HZ)
        self._far = far
        self._seeks = self._mark[:, :2].clone()
        self._holds = gripped
        # The legs wait until the thing has been clear of its table for a moment: stepping with
        # a hand that still leans on a table throws the robot over.
        clear_of_it = s["bottom"] - s["ground"] > OFF_TABLE_M
        self._clear = torch.where(clear_of_it, self._clear + 1, 0)
        self._resting = gripped & (self._clear < CLEAR_STEPS) & (s["off"] > 0.1)
        # With a way to go it holds the thing close to its body, as a person would.
        held = self._local(thing)
        # And no higher than its chest: else it carries the thing above its head.
        # Or as high as the table that it goes to asks.
        top = (self._tables[:, 1, 3] + 0.1 - at[:, 2]).clamp(min=TUCKED_M[2])
        miss = torch.stack(
            [
                held[:, 0] - TUCKED_M[0],
                held[:, 1].abs() - TUCKED_M[1],
                (held[:, 2] - top).clamp(min=0),
            ],
            1,
        ).norm(dim=1)
        on_the_way = gripped & (s["off"] > 0.3) & ~self._resting
        tucked = on_the_way * (torch.exp(-miss / 0.1) + (1 - miss / 0.5).clamp(min=0)) / 2
        self._settled = s["there"]
        # With a thing on the floor at its feet the trunk is to come down, not to stay up.
        bends = s["floored"] & (far < 0.6) & (self.floor > 0)
        spilt = s["floored"] & ~self._was_low & (self.floor > 0)
        self._was_low = thing[:, 2] < LOW_M
        follow = 0 * far
        if shown is not None:
            # By how near its own steps bring the legs to where the guide wants them, in radians:
            # the guide's steps themselves are nearly always the largest there are, and say little.
            miss = (own - self._wanted).abs().mean(1)
            # Where the guide waits it pays what following pays the others just now: else what
            # makes the guide wait or go, such as resting the thing or lifting it, would pay.
            match = ((1 - miss / 0.4).clamp(min=0) + torch.exp(-miss / 0.08)) / 2
            goes = shown[1].bool()
            usual = (match * goes).sum() / goes.sum().clamp(min=1)
            follow = torch.where(goes, match, usual)
        self._walked += r.qvel[:, :2].norm(dim=1) / DECISION_HZ
        places = torch.stack([thing[:, :2], self._mark[:, :2]], 1)
        off = (places - at[:, None, :2]).norm(dim=2)
        by = torch.cat([off < TOLD_NEAR_M, off[:, 1:] < TOLD_AT_M], 1)
        again = (by & ~self._neared).any(1)
        self._neared |= by
        self._walked = torch.where(again, 0.0, self._walked)
        self._told_step = torch.where(again, self.episode_length_buf, self._told_step)
        walks = far > REACH_M
        way = to_goal / far.clamp(min=1e-3)[:, None]
        eye, view = r.camera
        # It looks at the thing until it has it in its hand, and from then on at the mark: the
        # network that copies this one has only the camera to see them with, and puts the thing
        # down by what it sees of the mark.
        seen = (torch.nn.functional.normalize(thing - eye, dim=1) * view[:, :, 1]).sum(1)
        ahead = (torch.nn.functional.normalize(self._mark - eye, dim=1) * view[:, :, 1]).sum(1)
        # Steep all the way, by the angle that it is off, and more within the camera's middle.
        off_rad = torch.acos(torch.where(gripped, ahead, seen).clamp(-1, 1))
        looking = 1 - off_rad / (math.pi / 2) + 0.5 * (off_rad < math.radians(15))
        jaws = r.qpos[:, r.hand_q]
        jaws = (jaws - self._low[self._jaws]) / (self._high[self._jaws] - self._low[self._jaws])
        between = self._between(thing)
        opening = (jaws * ((apart < 0.15) & ~between)).amax(1) * seeking
        closing = ((1 - jaws) * between).amax(1) * seeking
        aloft = ((s["bottom"] - s["ground"]) / 0.08).clamp(0, 1)
        close = s["off"] < 1.2 * self.checks.placed_m
        # Near the table that it goes to, the thing is also to be higher than that table.
        clear = ((s["bottom"] - self._tables[:, 1, 3] + 0.01) / 0.05).clamp(0, 1)
        aloft = torch.where(gripped & (s["off"] < 0.6), torch.minimum(aloft, clear), aloft)
        self._low_in_hand = gripped & (clear < 0.5)
        aloft = torch.where(close, 1.0, aloft)
        depth = (s["bottom"] - self._tables[:, 1, 3]).abs()
        away = (near / 0.15).clamp(max=1)
        # On its mark the thing counts as held, so that letting go of it costs nothing.
        # No edge at the mark's 5 cm: what stands near it pays by how near, held or not.
        on = s["stands"] * torch.exp(-s["off"] / (0.8 * self.checks.placed_m))
        # A try that lingers has done its work once the thing has stood for a second: from then
        # on it is paid in full wherever on the mark the thing stands, and taking the thing up
        # again to put it nearer the middle pays nothing.
        on = torch.where(self._lingers & self._stood, s["there"].float(), on)
        # Put down beside its mark, it counts for as little as it is far from it.
        has = torch.maximum(gripped.float(), on)
        nearest = self._reaches[:, None]
        # By what the jaw is told, which the next step changes, not by where it is.
        span = self._high[self._jaws] - self._least[self._jaws]
        told = (self._told[:, self._jaws] - self._least[self._jaws]) / span
        letting = told.gather(1, nearest)[:, 0] * on
        free = ~s["touching"].flatten(1).any(1)
        feet = r.geom_pos[:, r.feet]
        down = feet[..., 2] < DOWN_M
        slid = (feet[..., :2] - self._feet_at[..., :2]).norm(dim=-1) * DECISION_HZ
        slid = torch.where(fresh[:, None], 0.0, slid)
        self._feet_at = feet.clone()
        landed = down & (self._air > 0)
        strides = (landed * (self._air - 0.2).clamp(max=0.15)).sum(1) * walks
        self._air = torch.where(down, 0.0, self._air + 1 / DECISION_HZ)
        moved = (thing[:, :2] - self._rest[:, :2]).norm(dim=1) * seeking
        self._rest = torch.where(gripped[:, None], thing, self._rest)
        every = r.physics.state("actuator_force")
        beyond = (self._low + 0.02 - r.qpos[:, self._q]).clamp(0)
        beyond = beyond + (r.qpos[:, self._q] - self._high + 0.02).clamp(0)
        parts = {
            "alive": w["alive"] + 0 * far,
            "style": w["style"] * style,
            "follow": w["follow"] * follow,
            # It goes on while it holds the thing: else closing the hand costs what reaching paid.
            "reach": w["reach"]
            * ~s["there"]
            * ((1 - near / 0.6).clamp(min=0) + torch.exp(-near / 0.1) + torch.exp(-near / 0.03)),
            "approach": w["approach"] * walks * coming.clamp(-0.5, 0.8),
            "face": w["face"] * (way * front).sum(1) * (far < 1.5),
            "gaze": w["gaze"] * looking,
            "open": w["open"] * opening,
            "shut": w["shut"] * closing,
            # By how nearly, where `open` and `shut` only know between the pads or not: else
            # the open hand stops beside the thing. It goes on while it holds, as `reach` does.
            "astride": w["astride"] * ~s["there"] * self._astride(thing),
            # It goes on in full while it holds: else shutting the hand on the thing costs it.
            "level": w["level"] * ~s["there"] * torch.where(s["gripped"], 1.0, self._level(thing)),
            "pose": w["pose"] * self._posed(s),
            "grip": w["grip"] * has,
            "lift": w["lift"] * has * aloft,
            "carry": w["carry"]
            * has
            * (aloft > 0.3)
            * (
                torch.exp(-s["off"] / 1.0)
                + torch.exp(-s["off"] / 0.15)
                + torch.exp(-s["off"] / 0.03)
            ),
            "tuck": w["tuck"] * tucked,
            "lower": w["lower"] * has * close * torch.exp(-depth / 0.02),
            "release": w["release"] * letting,
            "placed": w["placed"] * on * (1 + free * (1 + away)),
            "strides": w["strides"] * strides,
            "upright": w["upright"] * (1 - r.up[:, 2]),
            "torque": w["torque"] * (every / r._most[..., 1].clamp(min=1e-3)).square().sum(1),
            "moves": w["moves"] * a.square().sum(1),
            "jerk": w["jerk"] * change,
            "smooth": w["smooth"] * bend,
            "limits": w["limits"] * beyond.sum(1),
            "past": w["past"] * past,
            "itself": w["itself"] * r.touches(boxes=False).clamp(max=5),
            "bumps": w["bumps"] * r.touches(boxes=True).clamp(max=5),
            # Else it sinks down and props itself against the table, and never leaves.
            "stoop": w["stoop"] * ~bends * ((self._tall - 0.03 - r.qpos[:, 2]) / 0.1).clamp(0, 1),
            "squat": w["squat"] * bends * (1 - (r.qpos[:, 2] - self._low_m).abs() / 0.1).clamp(0),
            "slide": w["slide"] * (slid * down).sum(1).clamp(max=2),
            "pushed": w["pushed"] * moved.clamp(max=0.3),
        }
        total = sum(parts.values())
        assert isinstance(total, torch.Tensor)
        self.parts = parts
        fell = check.fallen(r, self.checks)
        dropped = s["dropped"] & ~fell
        # A try that lingers is lost when the thing leaves the mark that it stood on.
        left_mark = self._lingers & self._stood & ~s["there"] & ~fell & ~dropped
        lost = dropped | left_mark | spilt
        reward = torch.where(fell, -10.0, torch.where(lost, -5.0, 0.1 * total)).nan_to_num()
        log = {f"/reward {k}": v.float().nan_to_num().mean() for k, v in parts.items()}

        self._placed_s = torch.where(s["placed"], self._placed_s + 1 / DECISION_HZ, 0.0)
        self._stood = self._stood | (self._placed_s > 1.0)
        won = self.success()
        late = self.episode_length_buf >= self.max_episode_length
        done = fell | lost | late | won
        self.ended = {
            "fell": fell, "dropped": dropped, "moved": left_mark, "late": late, "won": won,
        }  # fmt: skip
        counts = (self.kind <= AT) | (self.kind == GRIPPED) | (self.kind >= GRASP)
        counts = counts & (self.kind != PLACED)
        self.level.update(done, won, counts)
        ended = torch.bincount(self.kind[done], minlength=len(KINDS))
        wins = torch.bincount(self.kind[done & won], minlength=len(KINDS))
        keep = 0.99**ended
        self._won = keep * self._won + (1 - keep) * wins / ended.clamp(min=1)
        log["/falls per minute"] = fell.float().mean() * 60 * DECISION_HZ
        log["/drops per minute"] = dropped.float().mean() * 60 * DECISION_HZ
        if self.linger:
            log["/moved off the mark per minute"] = left_mark.float().mean() * 60 * DECISION_HZ
        log["/gripped"] = gripped.float().mean()
        log["/there"] = s["there"].float().mean()
        for name, share in zip(KINDS, self._won, strict=True):
            log[f"/placed from {name}"] = share
        log |= self.level.log()
        self._fresh = torch.zeros_like(done)
        self._restart(done)
        r.forward()
        self._moved = self._style()
        # A try that placed the thing goes on in the critic's eyes: standing there is worth more.
        return (
            self.get_observations(),
            reward,
            done,
            {"time_outs": (late | won) & ~fell, "log": log},
        )

    # Before practice: a state in which each term must fire (ADR 0042).

    starts = KINDS

    def begin(self, kind: str) -> None:
        """Every robot starts anew at one of `KINDS`."""
        self._begin(KINDS.index(kind), None)

    def _begin(self, kind: int, floor: float | None = 0.0) -> None:
        """`floor`: the share of them whose thing is on the floor, in a practice that has such
        tries, or None for its own share."""
        shares, usual = self._shares, self.floor
        self._shares = torch.nn.functional.one_hot(torch.tensor(kind), len(KINDS)).to(shares)
        self.floor = usual if floor is None or not usual else floor
        self._restart(preflight.everyone(self))
        self._shares, self.floor = shares, usual
        self.robots.forward()

    def _put(self, at: torch.Tensor) -> None:
        r, q = self.robots, self.robots.thing_q[0]
        r.qpos[:, q : q + 3] = at
        r.qpos[:, q + 3 : q + 7] = torch.tensor([1.0, 0, 0, 0], device=self.device)
        r.forward()

    def probes(self) -> dict[str, preflight.Probe]:
        r = self.robots

        def settle() -> None:
            # Where a try begins with the thing in the hand, the pads are some millimetres
            # inside it and spring apart at the first step; the hand has it again a step or two
            # later. At 500 physics steps a second no robot of a few holds it after one step.
            for _ in range(2):
                self.step(torch.zeros_like(self._act))

        def held() -> None:
            self._begin(GRIPPED)
            settle()

        def lifted() -> None:
            self._begin(CARRY)
            settle()

        def lowered() -> None:
            self._begin(OVER)
            q = r.thing_q[0]
            self._mark[:, :2] = r.qpos[:, q : q + 2]
            self._tables[:, 1, 3] = r.qpos[:, q + 2] - self._half[:, 2] - 0.005
            return None

        def stands() -> None:
            # In a practice with things on the floor, a try that began with one there.
            self._begin(FAR, 1.0)
            self._put(self._mark + torch.tensor([0, 0, 0.001], device=self.device))

        def bent() -> None:
            """Down at a thing on the floor: in a pose that holds, if the robot has one."""
            self._begin(AT if self._squats is None else GRASP, 1.0)
            if self._squats is None:
                r.qpos[:, 2] = self._low_m
                r.forward()

        def stooped() -> None:
            self._begin(AT)
            self._tall += 0.15

        def won() -> None:
            stands()
            self._placed_s.fill_(1.5 + LINGER_S)

        def walking() -> None:
            self._begin(FAR)
            self.episode_length_buf.fill_(sum(EASE_STEPS))
            self._tables[:, 0, :2] += 3.0
            self._put(self._rest + torch.tensor([3.0, 3.0, 0], device=self.device))
            self._rest[:, :2] += 3.0
            thing, _ = self._thing()
            at, _, _ = self._frame()
            way = torch.nn.functional.normalize(thing[:, :2] - at[:, :2], dim=1)
            r.qvel[:, :2] = 0.5 * way
            self._far = (thing[:, :2] - at[:, :2]).norm(dim=1)
            self._fresh.fill_(False)

        def landing() -> None:
            walking()
            self._air.fill_(0.4)

        def coming() -> torch.Tensor:
            self._begin(AT)
            self._put(self._hands()[:, 0] + torch.tensor([0, 0, 0.1], device=self.device))
            self._rest = self._thing()[0].clone()
            return torch.zeros_like(self._act)

        def inside() -> torch.Tensor:
            self._begin(AT)
            self._put(self._hands()[:, 0])
            self._rest = self._thing()[0].clone()
            return torch.zeros_like(self._act)

        def posed() -> torch.Tensor:
            self._begin(AT)
            self._told.scatter_(1, self._arm.reshape(2, -1)[self._reaches], self._reached)
            return torch.zeros_like(self._act)

        def shoved() -> None:
            self._begin(AT)
            self._rest[:, :2] += 0.1

        def sliding() -> None:
            self._begin(FAR)
            self._feet_at = r.geom_pos[:, r.feet] + 0.01
            self._fresh.fill_(False)

        low = self._low[self._body]

        def shut() -> torch.Tensor:
            """Jaws pressed shut on nothing: their tips meet."""
            self._begin(FAR)
            r.qpos[:, r.hand_q] = self._low[self._jaws]
            r.forward()
            pressed = torch.zeros_like(self._act)
            pressed[:, self._jaws] = -MOST
            self._told[:, self._jaws] = self._least[self._jaws]
            return pressed

        return {
            "alive": preflight.as_is,
            "style": preflight.as_is,
            "follow": walking,
            "reach": preflight.as_is,
            "approach": walking,
            "face": lambda: self._begin(AT),
            "gaze": preflight.as_is,
            "open": coming,
            "shut": inside,
            "astride": inside,
            "level": inside,
            "pose": posed,
            "grip": held,
            "lift": lifted,
            "carry": lifted,
            "tuck": lifted,
            "lower": lowered,
            "release": stands,
            "placed": stands,
            "strides": landing,
            "upright": lambda: preflight.tilt(r),
            "torque": preflight.as_is,
            "moves": preflight.shaken(self),
            "jerk": preflight.shaken(self),
            "smooth": preflight.shaken(self),
            "limits": lambda: preflight.at_limits(r, r._q, low),
            "past": shut,
            "itself": shut,
            "bumps": lambda: preflight.boxed(r, r.feet[0]),
            "stoop": stooped,
            "squat": bent,
            "slide": sliding,
            "pushed": shoved,
            preflight.SUCCESS: won,
        }

    def proofs(self) -> dict[str, preflight.Proof]:
        """The kinds of start and the settings that make a try go wrong or go on: each does what
        it is for."""
        still = torch.zeros_like(self._act)

        def most(of: torch.Tensor, share: float = 0.95) -> bool:
            """A few always begin oddly, such as with the thing at the very edge of its table."""
            return float(of.float().mean()) > share

        def thing_to(at: torch.Tensor, towards: torch.Tensor, m: float) -> None:
            """The thing stands `m` from `at` towards the middle of a table."""
            way = torch.nn.functional.normalize(towards[:, :2] - at[:, :2], dim=1)
            top = (towards[:, 3] + self._half[:, 2] + 0.001)[:, None]
            self._put(torch.cat([at[:, :2] + m * way, top], 1))

        def missed() -> bool:
            self._begin(MISSED)
            s = self._state()
            near = (self._hands() - s["thing"][:, None]).norm(dim=-1).amin(1)
            beside = ~self._between(s["thing"]).any(1) & self._on(0, s["thing"])
            free = ~s["touching"].flatten(1).any(1)
            opening = still.clone()
            opening[:, self._jaws] = MOST
            for _ in range(5):
                self.step(opening)
            pays = float(self.parts["open"].mean()) > 0
            return pays and most(beside & free & (near > 0.03) & (near < 0.3))

        def placed() -> bool:
            self._begin(PLACED)
            s = self._state()
            return most(s["there"] & ~s["gripped"], 0.8)

        def nudged() -> bool:
            self._begin(GRASP)
            hand = self._hands()[torch.arange(self.num_envs, device=self.device), self._reaches]
            thing_to(hand, self._tables[:, 0], 0.06)
            self._nudges.fill_(True)
            was = self._thing()[0].clone()
            self.step(still)
            return float(((self._thing()[0] - was).norm(dim=1) > 0.02).float().mean()) > 0.5

        def stood() -> None:
            self._begin(FAR)
            self._put(self._mark + torch.tensor([0, 0, 0.001], device=self.device))
            self._lingers.fill_(True)

        def lingers() -> bool:
            stood()
            self._placed_s.fill_(1.5)
            self.step(still)
            goes_on = not most(self.ended["won"], 0.02) and most(self._stood)
            self._placed_s.fill_(1.0 + LINGER_S)
            self.step(still)
            return goes_on and most(self.ended["won"])

        def moved() -> bool:
            stood()
            self._stood.fill_(True)
            thing_to(self._mark, self._tables[:, 1], 0.1)
            self.step(still)
            return most(self.ended["moved"])

        return {
            "start missed": missed,
            "start placed": placed,
            "nudged": nudged,
            "linger": lingers,
            "moved off its mark": moved,
        }
