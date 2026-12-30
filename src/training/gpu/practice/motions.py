"""Recorded human motion, fitted to a robot's body: for a motion prior and for tracking.

    python -m training.gpu.practice.motions --robot ROBOT.json --out DIR [--only 07_01 ...] \\
        [--jobs 6]

Downloads the clips of `CLIPS` from the CMU Graphics Lab Motion Capture Database (`mocap.py`) and,
for each, solves the trunk's pose and the joints' angles at 50 Hz so that the robot's feet, hands,
elbows, trunk and head follow the human, shrunk to the robot's leg. Time is shrunk with it, by the
square root of the leg's ratio (the same Froude number, as `gait.py`). The hips are then moved
until the planted feet can hold the robot, and inverse dynamics says what each joint must give
while they carry it. A clip is kept if the joints stay within `MOST` of their peak torque in nine
moments of ten and the feet are where they should be; if not it is tried again with shorter
steps, less lean and more time (`WAYS`), and dropped when none of them does. Writes `NAME.npz` at
25 Hz, `hz50/NAME.npz`, the same mirrored (`NAME_m`), `index.json`, `CREDITS.md` and `pictures/`.

What a human does and this robot can't is left out: a planted foot is level on the ground, since
the ankle's motor can't hold the robot on a foot's edge, the arms keep a human's angles and not
his hands' places (they are longer), and what the hands carry weighs nothing.
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

from training.gpu.practice import gait, mocap

HZ = 50
MOST = 1.2
"""Of a joint's peak torque, for the joint that works hardest, in nine moments of ten."""
UNHELD = 0.2
"""Of the robot's weight that nothing carries, at most, in nine moments of ten."""
# (steps so long, the trunk leaning so far, time so slow) of a human's, tried in turn.
WAYS = (
    (1.0, 1.0, 1.0),
    (0.85, 1.0, 1.0),
    (0.85, 1.0, 1.3),
    (0.7, 0.75, 1.3),
    (0.7, 0.75, 1.7),
    (0.55, 0.5, 1.7),
    (0.55, 0.5, 2.2),
)
FRICTION = 0.7
GRAVITY = 9.81

# (clip, kind, what CMU says it is, from second, to second of the recording or None, flat ground)
CLIPS: list[tuple[str, str, str, float, float | None, bool]] = [
    ("07_01", "walk", "walk", 0, None, True),
    ("07_04", "walk", "slow walk", 0, None, True),
    ("08_01", "walk", "walk", 0, None, True),
    ("08_04", "walk", "slow walk", 0, None, True),
    ("35_01", "walk", "walk", 0, None, True),
    ("37_01", "walk", "slow walk", 0, None, True),
    ("16_33", "walk", "slow walk, stop", 0, None, True),
    ("82_08", "walk", "stand still; casual walk forward", 0, None, True),
    ("82_14", "walk", "walk forward and slow down", 0, None, True),
    ("143_32", "walk", "Walk", 0, None, True),
    ("16_17", "turn", "walk, 90-degree left turn", 0, None, True),
    ("16_19", "turn", "walk, 90-degree right turn", 0, None, True),
    ("83_36", "turn", "walk forward turn 90 degrees left walk forward", 0, None, True),
    ("83_37", "turn", "walk forward turn 90 degrees right walk forward", 0, None, True),
    ("36_02", "turn", "walk forward, turn around, walk back", 0, 25, True),
    ("143_29", "turn", "Pacing", 0, None, True),
    ("143_38", "turn", "Walk Digital 8", 0, None, True),
    ("38_04", "turn", "walk around, frequent turns, cyclic walk along a line", 0, 25, True),
    ("143_39", "backward", "Walk Backwards", 0, None, True),
    ("76_09", "backward", "walking backwards", 0, None, True),
    ("143_40", "sideways", "Walk Sideways", 0, None, True),
    (
        "41_02",
        "sideways",
        "navigate - walk forward, backward, sideways, on a diagonal",
        0,
        25,
        True,
    ),
    ("09_12", "sideways", "navigate - walk forward, backward, sideways", 0, 25, True),
    ("140_06", "idle", "Idle", 0, None, True),
    ("140_07", "idle", "Idle", 0, None, True),
    ("77_02", "idle", "standing", 0, None, True),
    ("40_10", "idle", "wait for bus", 0, 25, True),
    ("62_13", "pick_table", "moving a stool", 0, None, True),
    ("62_20", "pick_table", "closing, moving and opening a box", 0, None, True),
    ("62_11", "pick_table", "cleaning up", 0, None, True),
    ("62_19", "pick_table", "opening a box", 0, None, True),
    ("80_08", "pick_table", "picking up something", 0, None, True),
    ("15_06", "pick_table", "lean forward, reach for", 0, None, True),
    ("13_08", "pick_table", "unscrew bottlecap, drink soda, screw on bottlecap", 0, None, True),
    ("143_10", "carry_box", "Walk And Pick up Tool Box", 0, None, True),
    ("143_12", "carry_box", "Walk And Pick up Toolbox", 0, None, True),
    ("143_11", "carry_box", "Walk And Pick up Box", 0, None, True),
    ("143_13", "carry_box", "Walk and Pick up Laundry Basket", 0, None, True),
    ("79_25", "carry_box", "moving heavy box", 0, None, True),
    ("26_09", "floor", "bend, pick up", 0, None, True),
    ("26_10", "floor", "bend, lift", 0, None, True),
    ("26_11", "floor", "bend, lift", 0, None, True),
    ("02_06", "floor", "bend over, scoop up, rise, lift arm", 0, None, True),
    ("64_26", "floor", "Picking up Ball", 0, None, True),
    ("64_27", "floor", "Picking up Ball", 0, None, True),
    ("77_08", "floor", "investigating thing on ground with two hands", 0, None, True),
    ("77_06", "floor", "searching ground", 0, None, True),
    ("22_14", "floor", "alternating squats (2 subjects - subject A)", 0, None, True),
    ("74_07", "floor", "lifting up", 0, None, True),
    ("36_01", "uneven", "walk on uneven terrain", 0, None, False),
    ("36_04", "uneven", "walk on uneven terrain", 0, None, False),
    ("36_10", "uneven", "walk on uneven terrain", 0, None, False),
    ("03_01", "uneven", "walk on uneven terrain", 0, None, False),
    ("83_27", "uneven", "walk forward stepping up stairs", 0, None, False),
    ("83_09", "uneven", "short step forward and down", 0, None, False),
    ("83_25", "uneven", "short step forward and up", 0, None, False),
    ("83_20", "uneven", "medium step forward", 0, None, False),
    ("143_14", "uneven", "Walk And Step Over", 0, None, False),
    ("143_15", "uneven", "Walk And Step Over", 0, None, False),
    ("143_17", "uneven", "Walk Up Stairs And Over", 0, None, False),
    ("76_08", "uneven", "careful stepping over things", 0, None, False),
    ("76_06", "uneven", "avoid stepping on something", 0, None, False),
    ("13_35", "uneven", "climb 3 steps", 0, None, False),
]

# Per metre or per radian that a part is off.
W_FOOT, W_FOOT_TURN, W_SWING = 10.0, 3.0, 0.3
W_HIP = np.array([6.0, 6.0, 0.7])
W_TRUNK, W_HAND, W_ELBOW, W_HEAD = 2.0, 2.0, 0.6, 0.5
W_APART, W_STAY, W_REST, W_SMOOTH = 40.0, 0.03, 0.02, 0.6
APART_M = 0.003
NEAR_M = 0.03
TWIST_RAD = 0.4
ROLL = 0.6
"""Of a human foot's pitch in the air, at the robot's, whose foot is twice as long for its
leg."""
ROLL_RAD = (-0.3, 0.6)
LOWER_M = 0.006
"""The hips so far under a human's, shrunk: a leg that is quite straight has nowhere to go."""
WIDER_M = 0.025
FORWARD = 0.5
"""The robot's ankle is so far from a human's ankle to the ball of his foot: what the foot
carries is then as far behind the ankle when it lands as ahead of it when it leaves."""
HOLD_M = 0.03
"""An ankle holds the robot when the ground pushes within so far of it."""
ROUNDS, LEAN = 5, 1.3
SOFT = 0.3
STRAIGHTER = 0.6
"""Of how far a human's hips sink while he walks: the robot's knees tire of bending."""
HAND_M = 0.05
KNEE_RAD = 0.1
ASTRAY_M = 0.01
"""A fit whose feet are further than this from where they should be isn't one, nor one with a
part this deep in another or in the ground."""


def _smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    """Along time, without a shift."""
    if sigma <= 0:
        return values
    reach = int(math.ceil(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    flat = values.reshape(len(values), -1)
    padded = np.pad(flat, ((reach, reach), (0, 0)), mode="edge")
    out = np.stack([np.convolve(padded[:, c], kernel, "valid") for c in range(flat.shape[1])], 1)
    return out.reshape(values.shape)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _about_z(angle: np.ndarray | float) -> np.ndarray:
    angle = np.asarray(angle, dtype=float)
    out = np.zeros((*angle.shape, 3, 3))
    out[..., 0, 0], out[..., 1, 1], out[..., 2, 2] = np.cos(angle), np.cos(angle), 1.0
    out[..., 0, 1], out[..., 1, 0] = -np.sin(angle), np.sin(angle)
    return out


def _foot_turn(yaw: float, heel_up: float) -> np.ndarray:
    """A foot that points along +y at rest: turned, and pitched about its own side axis."""
    c, s = math.cos(heel_up), math.sin(heel_up)
    return _about_z(yaw) @ np.array([[1.0, 0, 0], [0, c, s], [0, -s, c]])


def _rotvec(turn: np.ndarray) -> np.ndarray:
    """The rotation as an axis times its angle."""
    quat, out = np.zeros(4), np.zeros(3)
    mj.mju_mat2Quat(quat, turn.reshape(9))
    mj.mju_quat2Vel(out, quat, 1.0)
    return out


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Stretches of true, as first and one past the last."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flags.astype(int), [0]])))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def _nonnegative(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The x ≥ 0 that makes ‖a x − b‖ least (Lawson and Hanson)."""
    count = a.shape[1]
    x, free = np.zeros(count), np.zeros(count, dtype=bool)
    for _ in range(3 * count):
        pull = a.T @ (b - a @ x)
        pull[free] = -np.inf
        best = int(np.argmax(pull))
        if pull[best] < 1e-9:
            break
        free[best] = True
        while True:
            trial = np.zeros(count)
            trial[free] = np.linalg.lstsq(a[:, free], b, rcond=None)[0]
            if trial[free].min() > 0:
                break
            behind = free & (trial <= 0)
            step = (x[behind] / (x[behind] - trial[behind])).min()
            x += step * (trial - x)
            free &= x > 1e-12
            if not free.any():
                break
        x = trial * free
    return x


class Body:
    """The robot's model, and where its roles are in it."""

    def __init__(self, robot: dict[str, Any]) -> None:
        from training.gpu.robots import Roles, host_model

        joints = robot["joints"]
        self.model = m = host_model(robot["mjcf"], joints, [j["torque_limit_nm"] for j in joints])
        self.roles = roles = Roles.of(robot)
        self.names = [j["name"] for j in joints]
        self.q = np.array([m.joint(n).qposadr[0] for n in self.names])
        self.v = np.array([m.joint(n).dofadr[0] for n in self.names])
        self.peak = np.array([j["peak_torque_nm"] for j in joints])
        self.start = m.qpos0.copy()
        self.start[3] = 1.0
        jaws = [h["joint"] for h in roles.hands]
        for joint in joints:
            if joint["name"] in jaws:
                self.start[m.joint(joint["name"]).qposadr[0]] = joint["start_rad"]
        self.trunk = int(m.jnt_bodyid[0])
        solved = [n for n in self.names if n not in jaws]
        self.dofs = np.concatenate([np.arange(6), [m.joint(n).dofadr[0] for n in solved]])
        self.dof_q = np.array([m.joint(n).qposadr[0] for n in solved])
        self.low, self.high = np.full(m.nq, -np.inf), np.full(m.nq, np.inf)
        for name in solved:
            self.low[m.joint(name).qposadr[0]], self.high[m.joint(name).qposadr[0]] = m.joint(
                name
            ).range

        data = mj.MjData(m)
        data.qpos[:] = self.start
        mj.mj_kinematics(m, data)
        self.legs = [gait.leg(m, role) for role in roles.legs]
        for _, knee, _ in self.legs:
            # A knee that is quite straight can't be told to shorten the leg.
            at = m.joint(knee.name).qposadr[0]
            bent = knee.zero + knee.sign * KNEE_RAD
            if knee.sign > 0:
                self.low[at] = max(self.low[at], bent)
            else:
                self.high[at] = min(self.high[at], bent)
        self.hip = [m.joint(leg[0].name).id for leg in self.legs]
        self.foot = [m.geom(role["foot"][0]).id for role in roles.legs]
        self.leg_m = float(np.mean([data.xanchor[j][2] for j in self.hip]))
        knee, low = (data.xanchor[m.joint(self.legs[0][k].name).id] for k in (1, 2))
        self.ankle_m = float(low[2])
        self.thigh_m = float(np.linalg.norm(data.xanchor[self.hip[0]] - knee))
        self.limb_m = float(
            np.linalg.norm(data.xanchor[self.hip[0]] - knee) + np.linalg.norm(knee - low)
        )
        first = self.foot[0]
        self.foot_rest = data.geom_xmat[first].reshape(3, 3).copy()
        self.foot_half = np.abs(self.foot_rest) @ m.geom_size[first]
        self.ankle_at = [
            self.foot_rest.T @ (data.xanchor[m.joint(leg[2].name).id] - data.geom_xpos[foot])
            for leg, foot in zip(self.legs, self.foot, strict=True)
        ]
        self.hip_at = [
            data.xanchor[j] - np.mean([data.xanchor[k] for k in self.hip], 0) for j in self.hip
        ]
        ankle = data.xanchor[m.joint(self.legs[0][2].name).id]
        # From the middle of a foot's box to the point over it that a human's ankle leads.
        self.ankle = np.array(
            [0.0, ankle[1] - data.geom_xpos[first][1], ankle[2] - data.geom_xpos[first][2]]
        )
        self.foot_aside = float(abs(data.geom_xpos[first][0]))
        self.arms = [gait.arm(m, role) for role in roles.arms]
        self.shoulder = [m.joint(role["joints"][1]).id for role in roles.arms]
        self.elbow = [m.joint(arm[1].name).id for arm in self.arms]
        # A hand is at the middle between its pads, which the jaw's start leaves open.
        self.hand = []
        for hand in roles.hands:
            pads = [m.geom(name).id for pad in hand["pads"] for name in pad]
            palm = int(m.geom_bodyid[pads[0]])
            off = data.geom_xpos[pads].mean(0) - data.xpos[palm]
            self.hand.append((palm, data.xmat[palm].reshape(3, 3).T @ off))
        shoulder, elbow = data.xanchor[self.shoulder[0]], data.xanchor[self.elbow[0]]
        self.upper_m = float(np.linalg.norm(elbow - shoulder))
        self.arm_m = float(np.linalg.norm(self.hand_at(data, 0) - shoulder))
        self.arm_dofs = [[m.joint(n).dofadr[0] for n in role["joints"]] for role in roles.arms]
        head = roles.head or {}
        self.camera = m.body(head["camera"]).id if head else None
        self.head_dofs = [m.joint(n).dofadr[0] for n in roles.head_joints]
        if self.camera is not None:
            self.looks = data.xmat[self.camera].reshape(3, 3).T @ gait.AHEAD
        self.floor = m.geom("floor").id
        self.mass = float(m.body_subtreemass[self.trunk])
        # Shapes that touch while the robot only stands are its own business.
        m.geom_margin[:] = 0.01
        mj.mj_collision(m, data)
        self.touching = {self._pair(c) for c in data.contact[: data.ncon]}
        m.geom_margin[:] = NEAR_M

    def _pair(self, contact: Any) -> tuple[int, int]:
        bodies = self.model.geom_bodyid
        return int(bodies[contact.geom1]), int(bodies[contact.geom2])

    def hand_at(self, data: mj.MjData, side: int) -> np.ndarray:
        body, at = self.hand[side]
        return data.xpos[body] + data.xmat[body].reshape(3, 3) @ at

    def foot_corners(self, middle: np.ndarray, turn: np.ndarray) -> np.ndarray:
        """The four corners of a sole, the hind ones first."""
        x, y, z = self.foot_half
        return middle + np.array([[-x, -y, -z], [x, -y, -z], [-x, y, -z], [x, y, -z]]) @ turn.T


@dataclass
class Aims:
    """What the robot should be at, at each of its moments."""

    foot: np.ndarray
    """Moments × feet × 3: the middle of the foot's box."""
    foot_turn: np.ndarray
    """Moments × feet × 3 × 3, from a foot at rest that points ahead."""
    down: np.ndarray
    """Moments × feet: on the ground, on an edge at least."""
    step: np.ndarray
    """Moments × feet: the height of the ground under a planted foot."""
    hip: np.ndarray
    trunk: np.ndarray
    hand: np.ndarray
    """Moments × arms × 3, from the shoulder."""
    elbow: np.ndarray
    reach: np.ndarray
    """Moments × arms × (how much it counts from 0 to 1, how high over the floor the hand is)."""
    looks: np.ndarray


def _still(human: mocap.Human, side: str) -> np.ndarray:
    """At 120 Hz, whether a human's foot rests on the ground with heel and toes."""
    points = (human.points[f"{side}ankle"], human.points[f"{side}ball"])
    return np.all(
        [np.linalg.norm(np.gradient(p, 1 / mocap.HZ, axis=0), axis=1) < 0.2 for p in points], 0
    )


def _planted(human: mocap.Human, side: str, flat: bool) -> np.ndarray:
    """At 120 Hz, whether a human's foot is on the ground: its heel or its toes stay."""
    still = _still(human, side)
    down = np.zeros(len(still), dtype=bool)
    for point in (human.points[f"{side}ankle"], human.points[f"{side}ball"]):
        speed = np.linalg.norm(np.gradient(point, 1 / mocap.HZ, axis=0), axis=1)
        if flat and still.any():
            down |= (speed < 1.0) & (point[:, 2] < np.median(point[still, 2]) + 0.03)
        else:
            down |= speed < 0.35
    for first, last in _runs(~down):
        if last - first < 0.08 * mocap.HZ and first > 0 and last < len(down):
            down[first:last] = True
    for first, last in _runs(down):
        if last - first < 0.15 * mocap.HZ:
            down[first:last] = False
    return down


def prepare(human: mocap.Human, start_s: float, end_s: float | None, flat: bool) -> mocap.Human:
    """Cut, smoothed, turned to start at 0 facing ahead, and on its ground."""
    first = int(start_s * mocap.HZ)
    last = None if end_s is None else int(end_s * mocap.HZ)
    points = {k: _smooth(v[first:last], 0.03 * mocap.HZ) for k, v in human.points.items()}
    turns = {k: v[first:last] for k, v in human.turns.items()}
    faces = turns["root"][:10] @ np.array([0.0, -1.0, 0.0])
    yaw = math.atan2(faces[:, 0].mean(), faces[:, 1].mean())
    turn = _about_z(yaw)
    middle = 0.5 * (points["lhip"][0] + points["rhip"][0]) * [1, 1, 0]
    points = {k: (v - middle) @ turn.T for k, v in points.items()}
    # The skeleton rests facing −y; from here on rest faces +y as the robot does.
    half = _about_z(math.pi)
    turns = {k: turn @ v @ half for k, v in turns.items()}
    rest = {k: v @ half.T for k, v in human.rest.items()}
    out = mocap.Human(points, turns, rest)
    low = np.concatenate([points[f"{s}ball"][_still(out, s)] for s in mocap.SIDES])
    if len(low) == 0:
        low = np.concatenate([points[f"{s}ball"] for s in mocap.SIDES])
    plane = np.array([0.0, 0.0, np.percentile(low[:, 2], 5)])
    if flat and np.ptp(low[:, :2], axis=0).max() > 1.0:
        # The studio's floor isn't level in every recording.
        plane = np.linalg.lstsq(np.c_[low[:, :2], np.ones(len(low))], low[:, 2], rcond=None)[0]
    for value in points.values():
        value[:, 2] -= value[:, :2] @ plane[:2] + plane[2]
    return out


def _frame(up: np.ndarray, aside: np.ndarray) -> np.ndarray:
    """Columns right, ahead, up."""
    up = _unit(up)
    aside = _unit(aside - (aside * up).sum(-1, keepdims=True) * up)
    return np.stack([aside, np.cross(up, aside), up], -1)


def aims(
    body: Body, human: mocap.Human, flat: bool, way: tuple[float, float, float]
) -> tuple[Aims, float]:
    """The human, shrunk to the robot in one of `WAYS`: what to follow, and how much faster time
    runs."""
    stride, leans, stretch = way
    p, rest = human.points, human.rest
    count = len(p["root"])
    thigh = np.linalg.norm(rest["lknee"] - rest["lhip"])
    shin = np.linalg.norm(rest["lankle"] - rest["lknee"])
    down120 = {s: _planted(human, s, flat) for s in mocap.SIDES}
    standing = np.concatenate([p[f"{s}ankle"][down120[s], 2] for s in mocap.SIDES])
    ankle_m = float(np.median(standing)) if len(standing) else 0.08
    # The robot's ankle is high for its leg. What is above the ankle shrinks alike, so that a
    # straight leg stays straight.
    size = body.limb_m / (thigh + shin)
    pace = math.sqrt(body.leg_m / (thigh + shin + ankle_m)) * stretch
    moments = int((count - 1) / mocap.HZ * pace * HZ) + 1
    at = np.arange(moments) / HZ / pace * mocap.HZ
    near = np.minimum(np.round(at).astype(int), count - 1)

    def then(values: np.ndarray) -> np.ndarray:
        low = np.minimum(at.astype(int), count - 2)
        part = (at - low).reshape(-1, *[1] * (values.ndim - 1))
        return values[low] * (1 - part) + values[low + 1] * part

    hips = 0.5 * (p["lhip"] + p["rhip"])
    across = (p["rshoulder"] - p["lshoulder"]) + (p["rhip"] - p["lhip"])
    rest_hips = 0.5 * (rest["lhip"] + rest["rhip"])
    rest_across = (rest["rshoulder"] - rest["lshoulder"]) + (rest["rhip"] - rest["lhip"])
    trunk = _frame(p["neck"] - hips, across) @ _frame(rest["neck"] - rest_hips, rest_across).T
    over = size * np.array([stride, stride, 1.0])
    # Shorter steps spread the legs less, so the hips sink less; a squat stays as deep.
    sunk = np.maximum(thigh + shin - (hips[:, 2] - ankle_m), 0.0) / (thigh + shin)
    deep = np.clip((sunk - 0.1) / 0.15, 0.0, 1.0)
    shallow = STRAIGHTER * stride**2
    sunk *= shallow + (1 - shallow) * deep * deep * (3 - 2 * deep)
    hip = hips * over
    hip[:, 2] = body.ankle_m + body.limb_m * (1 - sunk) - LOWER_M
    wider = body.foot_aside - over[0] * 0.5 * abs(rest["rhip"][0] - rest["lhip"][0]) + WIDER_M
    arm = sum(
        np.linalg.norm(rest[f"l{a}"] - rest[f"l{b}"])
        for a, b in (("shoulder", "elbow"), ("elbow", "wrist"), ("wrist", "hand"))
    )

    foot = np.zeros((moments, 2, 3))
    foot_turn = np.zeros((moments, 2, 3, 3))
    down = np.zeros((moments, 2), dtype=bool)
    step = np.zeros((moments, 2))
    hand, elbow = np.zeros((moments, 2, 3)), np.zeros((moments, 2, 3))
    reach = np.zeros((moments, 2, 2))
    for i, side in enumerate(mocap.SIDES):
        down[:, i] = down120[side][near]
    tracks: list[tuple[np.ndarray, np.ndarray, np.ndarray, list[Any]]] = []
    for i, side in enumerate(mocap.SIDES):
        sign = -1.0 if side == "l" else 1.0
        points_to = human.turns[f"{side}foot"] @ gait.AHEAD
        heel_up = -np.arcsin(np.clip(points_to[:, 2], -1, 1))
        # Which way it is turned shows at its side, however steep the foot.
        aside = human.turns[f"{side}foot"][:, :, 0]
        yaw = _smooth(np.unwrap(np.arctan2(aside[:, 1], aside[:, 0])), 0.05 * mocap.HZ)
        # A human who turns on the spot twists his legs further than the robot's hips go.
        faces = np.arctan2(trunk[:, 1, 0], trunk[:, 0, 0])
        twist = (yaw - faces + np.pi) % (2 * np.pi) - np.pi
        yaw -= twist - np.clip(twist, -TWIST_RAD, TWIST_RAD)
        planted = down120[side]
        if planted.any():
            heel_up -= np.median(heel_up[planted])
        heel_up = np.clip(ROLL * _smooth(heel_up, 0.03 * mocap.HZ), *ROLL_RAD)
        ankle = p[f"{side}ankle"] * over
        ankle[:, :2] += sign * wider * trunk[:, :2, 0]
        ankle[:, :2] += FORWARD * over[0] * (p[f"{side}ball"] - p[f"{side}ankle"])[:, :2]
        ankle[:, 2] += body.foot_half[2] + body.ankle[2] - ankle_m * size
        ankle_then, yaw_then = then(ankle), then(yaw)
        # The ankle's motor can't hold the robot on the edge of so long a foot: on the ground
        # the foot is level, and rolls as a human's only in the air.
        heel_then = _smooth(np.where(down[:, i], 0.0, then(heel_up)), 1.5) * ~down[:, i]
        stands = []
        for first, last in _runs(planted):
            still = np.arange(first, last)
            level = still[np.abs(heel_up[still]) < 0.08]
            level = level if len(level) else still[[np.argmin(np.abs(heel_up[still]))]]
            place = ankle[level].mean(0)
            high = float(p[f"{side}ball"][level, 2].mean()) * size
            ground = 0.0 if flat or high < 0.02 else high
            place[2] = ground + body.foot_half[2] + body.ankle[2]
            now = np.flatnonzero((near >= first) & (near < last))
            if len(now):
                stands.append((now, place, ground))
        tracks.append((ankle_then, yaw_then, heel_then, stands))
    _beside(body, tracks)
    for i, (ankle_then, yaw_then, heel_then, stands) in enumerate(tracks):
        off = np.zeros((moments, 3))
        known = np.zeros(moments, dtype=bool)
        for now, place, ground in stands:
            known[now] = True
            step[now, i] = ground
            # It stays in its place, and turns there as far as the human turns on his: further
            # than a hip twists, he spins on the ball of his foot.
            foot_turn[now, i] = _about_z(yaw_then[now])
            foot[now, i] = place - foot_turn[now, i] @ body.ankle
            off[now] = place - ankle_then[now]
        if not known.any():
            known[0] = True
        # In the air the foot follows the human's, bent to leave and to land where it stands.
        marks = np.flatnonzero(known)
        for axis in range(3):
            off[:, axis] = np.interp(np.arange(moments), marks, off[marks, axis])
        path = np.c_[ankle_then + off, yaw_then, heel_then]
        for first, last in _runs(~down[:, i]):
            if first == 0 or last == moments:
                continue
            # Slower off the ground and onto it than a human's foot, which weighs less.
            part = (np.arange(first, last) - first + 1) / (last - first + 1)
            part -= SOFT * np.sin(2 * np.pi * part) / (2 * np.pi)
            when = first - 1 + (last - first + 1) * part
            for column in range(path.shape[1]):
                path[first:last, column] = np.interp(when, np.arange(moments), path[:, column])
        for moment in np.flatnonzero(~down[:, i]):
            turn = _foot_turn(path[moment, 3], path[moment, 4])
            middle = path[moment, :3] - turn @ body.ankle
            lowest = body.foot_corners(middle, turn)[:, 2].min()
            middle[2] += max(0.0, 0.002 - lowest)
            foot[moment, i], foot_turn[moment, i] = middle, turn
    for i, side in enumerate(mocap.SIDES):
        shoulder = p[f"{side}shoulder"]
        hand[:, i] = then((p[f"{side}hand"] - shoulder) * body.arm_m / arm)
        elbow[:, i] = then(_unit(p[f"{side}elbow"] - shoulder) * body.upper_m)
        # A hand near the floor is as near to it as the human's, whatever the arm's length.
        height = p[f"{side}hand"][:, 2]
        low = np.clip(2 - height / (0.5 * (shin + ankle_m)), 0.0, 1.0)
        reach[:, i, 0] = then(low * low * (3 - 2 * low))
        reach[:, i, 1] = then(np.maximum(height * size, HAND_M))

    trunk_then = trunk[near]
    if leans < 1:
        for t in range(moments):
            up = trunk_then[t, :, 2]
            axis = np.cross([0.0, 0.0, 1.0], up)
            angle = math.atan2(np.linalg.norm(axis), up[2])
            back, quat = np.zeros(9), np.zeros(4)
            mj.mju_axisAngle2Quat(quat, _unit(axis), (leans - 1) * angle)
            mj.mju_quat2Mat(back, quat)
            trunk_then[t] = back.reshape(3, 3) @ trunk_then[t]
    looks = _unit(then(human.turns["head"] @ gait.AHEAD))
    out = Aims(foot, foot_turn, down, step, then(hip), trunk_then, hand, elbow, reach, looks)
    within_reach(body, out)
    return out, pace


def _beside(body: Body, tracks: list[tuple[np.ndarray, np.ndarray, np.ndarray, list[Any]]]) -> None:
    """Moves the places where the feet stand apart until the soles are beside each other and not
    on each other: the robot's feet are long for its legs, and a human's who turns on the spot
    stand close."""
    half = body.foot_half[:2] + 0.004

    def sole(track: int, place: np.ndarray, moment: int) -> tuple[np.ndarray, np.ndarray]:
        turn = _about_z(tracks[track][1][moment])
        return (place - turn @ body.ankle)[:2], turn[:2, :2]

    for _ in range(4):
        for now_a, place_a, ground_a in tracks[0][3]:
            for now_b, place_b, ground_b in tracks[1][3]:
                if abs(ground_a - ground_b) > 2 * body.foot_half[2]:
                    continue
                push = np.zeros(2)
                for moment in np.intersect1d(now_a, now_b):
                    (at_a, turn_a), (at_b, turn_b) = (
                        sole(0, place_a, moment),
                        sole(1, place_b, moment),
                    )
                    least = None
                    for axis in np.concatenate([turn_a.T, turn_b.T]):
                        reach = sum(np.abs(turn.T @ axis) @ half for turn in (turn_a, turn_b))
                        gap = float((at_a - at_b) @ axis)
                        over = reach - abs(gap)
                        if least is None or over < least[0]:
                            least = (over, axis * (1.0 if gap >= 0 else -1.0))
                    if least is not None and least[0] > np.linalg.norm(push):
                        push = least[0] * least[1]
                place_a[:2] += 0.5 * push
                place_b[:2] -= 0.5 * push


def within_reach(body: Body, aims: Aims) -> None:
    """Lowers the hips to where both legs reach their feet with the knees still bent a little:
    a solver can't shorten a leg that is straight, and would push the foot into the ground."""
    shin = body.limb_m - body.thigh_m
    most = math.sqrt(body.thigh_m**2 + shin**2 + 2 * body.thigh_m * shin * math.cos(3 * KNEE_RAD))
    top = np.full(len(aims.hip), np.inf)
    for i in range(2):
        ankle = aims.foot[:, i] + (aims.foot_turn[:, i] @ body.foot_rest @ body.ankle_at[i])
        hip = aims.hip + aims.trunk @ body.hip_at[i]
        away = np.linalg.norm((hip - ankle)[:, :2], axis=1)
        up = np.sqrt(np.maximum(most**2 - away**2, (0.5 * most) ** 2))
        top = np.minimum(top, ankle[:, 2] + up - (aims.trunk @ body.hip_at[i])[:, 2])
    aims.hip[:, 2] = np.minimum(aims.hip[:, 2], np.minimum(top, _smooth(top, 1.5)))


class Fit:
    """Solves the robot's pose for what it should be at, moment by moment."""

    def __init__(self, body: Body) -> None:
        self.body = body
        self.data = mj.MjData(body.model)
        self.jacp, self.jacr = np.zeros((3, body.model.nv)), np.zeros((3, body.model.nv))

    def _point(self, at: np.ndarray, of: int) -> np.ndarray:
        mj.mj_jac(self.body.model, self.data, self.jacp, None, at, of)
        return self.jacp.copy()

    def _rows(self, aims: Aims, t: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
        b, m, d = self.body, self.body.model, self.data
        rows, off = [], []

        def add(
            jac: np.ndarray, error: np.ndarray, weight: Any, only: list[int] | None = None
        ) -> None:
            if only is not None:
                kept = np.zeros_like(jac)
                kept[:, only] = jac[:, only]
                jac = kept
            rows.append(np.atleast_1d(weight)[:, None] * jac)
            off.append(weight * error)

        for i, geom in enumerate(b.foot):
            mj.mj_jacGeom(m, d, self.jacp, self.jacr, geom)
            # A foot in the air gives way, to the other foot or the hips: one that stands doesn't.
            weight = W_FOOT * (3.0 if aims.down[t, i] else W_SWING)
            add(self.jacp.copy(), aims.foot[t, i] - d.geom_xpos[geom], np.full(3, weight))
            now = d.geom_xmat[geom].reshape(3, 3)
            wanted = aims.foot_turn[t, i] @ b.foot_rest
            add(self.jacr.copy(), _rotvec(wanted @ now.T), np.full(3, W_FOOT_TURN))
        hips = [d.xanchor[j] for j in b.hip]
        jac = np.mean([self._point(d.xanchor[j], m.jnt_bodyid[j]) for j in b.hip], 0)
        add(jac, aims.hip[t] - np.mean(hips, 0), W_HIP)
        mj.mj_jacBody(m, d, None, self.jacr, b.trunk)
        add(
            self.jacr.copy(),
            _rotvec(aims.trunk[t] @ d.xmat[b.trunk].reshape(3, 3).T),
            np.full(3, W_TRUNK),
        )
        for i, (link, _) in enumerate(b.hand):
            shoulder, elbow = d.xanchor[b.shoulder[i]], d.xanchor[b.elbow[i]]
            at = b.hand_at(d, i)
            base = self._point(shoulder, m.jnt_bodyid[b.shoulder[i]])
            counts, high = aims.reach[t, i]
            jac = self._point(at, link)
            weight = W_HAND * np.array([1.0, 1.0, 1 - counts])
            add(jac - base, aims.hand[t, i] - (at - shoulder), weight, b.arm_dofs[i])
            if counts > 0:
                add(jac[2:], np.array([high - at[2]]), np.full(1, W_HAND * counts), b.arm_dofs[i])
            jac = self._point(elbow, m.jnt_bodyid[b.elbow[i]]) - base
            add(jac, aims.elbow[t, i] - (elbow - shoulder), np.full(3, W_ELBOW), b.arm_dofs[i])
        if b.camera is not None:
            mj.mj_jacBody(m, d, None, self.jacr, b.camera)
            looks = d.xmat[b.camera].reshape(3, 3) @ b.looks
            jac = -np.cross(np.eye(3), looks) @ self.jacr
            add(jac, aims.looks[t] - looks, np.full(3, W_HEAD), b.head_dofs)
        return rows, off

    def _near(self, down: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For each two shapes that are near each other: how their distance changes with the
        joints, and the distance."""
        b, m, d = self.body, self.body.model, self.data
        mj.mj_collision(m, d)
        rows, gaps = [np.zeros((0, m.nv))], []
        for contact in d.contact[: d.ncon]:
            pair = b._pair(contact)
            stands = [down[i] for i, foot in enumerate(b.foot) if foot == contact.geom2]
            if contact.geom1 == b.floor and stands:
                if stands[0]:
                    continue
            elif pair in b.touching:
                continue
            normal = contact.frame[:3]
            jac = normal @ (self._point(contact.pos, pair[1]) - self._point(contact.pos, pair[0]))
            rows.append(jac[None])
            gaps.append(contact.dist)
        return np.vstack(rows)[:, b.dofs], np.array(gaps)

    def _least(self, jac: np.ndarray, error: np.ndarray, q: np.ndarray) -> np.ndarray:
        b = self.body
        free = np.ones(len(b.dofs), dtype=bool)
        move = np.zeros(len(b.dofs))
        for _ in range(4):
            a = jac[:, free]
            rest_of = error - jac[:, ~free] @ move[~free]
            move[free] = np.linalg.solve(a.T @ a + 1e-4 * np.eye(free.sum()), a.T @ rest_of)
            # A joint at its stop leaves the others to do what they can.
            reach = np.clip(q[b.dof_q] + move[6:], b.low[b.dof_q], b.high[b.dof_q])
            out = free[6:] & (np.abs(reach - q[b.dof_q] - move[6:]) > 1e-9)
            if not out.any():
                break
            move[6:][out] = (reach - q[b.dof_q])[out]
            free[6:] &= ~out
        return move

    def solve(
        self, q: np.ndarray, aims: Aims, t: int, near: np.ndarray | None, weight: float, turns: int
    ) -> np.ndarray:
        """From `q`, the pose at moment `t` that stays near `near`."""
        b, m, d = self.body, self.body.model, self.data
        q = q.copy()
        stay = np.zeros(m.nv)
        for turn in range(turns + 6):
            d.qpos[:] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            closer, gaps = self._near(aims.down[t])
            # As long as it takes to get one part out of another.
            if turn >= turns and (not len(gaps) or gaps.min() >= 0):
                break
            rows, off = self._rows(aims, t)
            if near is not None:
                mj.mj_differentiatePos(m, stay, 1.0, q, near)
                rows.append(weight * np.eye(m.nv))
                off.append(weight * stay)
            # Arms and head towards where they start, lightly: nothing else says how an arm
            # that hangs is turned.
            rest = np.zeros(m.nv)
            mj.mj_differentiatePos(m, rest, 1.0, q, b.start)
            rest[:6] = 0
            rest[
                [v for leg in b.roles.legs for v in (m.joint(n).dofadr[0] for n in leg["joints"])]
            ] = 0
            rows.append(W_REST * np.eye(m.nv))
            off.append(W_REST * rest)
            jac, error = np.vstack(rows)[:, b.dofs], np.concatenate(off)
            # Only what would come too near is held apart: held always, a hand that swings by
            # a leg would be kept off it and let into it in turn.
            held = gaps < APART_M
            for _ in range(4):
                move = self._least(
                    np.vstack([jac, W_APART * closer[held]]),
                    np.concatenate([error, W_APART * (APART_M - gaps[held])]),
                    q,
                )
                more = ~held & (gaps + closer @ move < APART_M - 1e-4)
                if not more.any():
                    break
                held |= more
            move *= min(1.0, 0.5 / max(np.abs(move).max(), 1e-9))
            step = np.zeros(m.nv)
            step[b.dofs] = move
            new = q.copy()
            mj.mj_integratePos(m, new, step, 1.0)
            q = np.clip(new, b.low, b.high)
            if np.abs(move).max() < 1e-4 and turn > 0:
                break
        return q

    def once(self, aims: Aims) -> np.ndarray:
        b, m = self.body, self.body.model
        count = len(aims.hip)
        q = b.start.copy()
        q[:3] = aims.hip[0] + [0, 0, b.start[2] - b.leg_m]
        first = np.zeros((count, m.nq))
        for t in range(count):
            q = self.solve(q, aims, t, q if t else None, W_STAY, 12 if t == 0 else 4)
            first[t] = q
        # Again, near a smoothed copy of the first: the feet stay where they stand, the rest
        # loses its jitter.
        smooth = _smooth(first, 0.03 * HZ)
        smooth[:, 3:7] = _unit(smooth[:, 3:7])
        out = np.zeros_like(first)
        for t in range(count):
            out[t] = self.solve(first[t], aims, t, smooth[t], W_SMOOTH, 3)
        return out

    def all(self, aims: Aims) -> np.ndarray:
        """The whole clip, with the hips moved to where the robot keeps its balance: `aims.hip`
        is changed."""
        qpos = self.once(aims)
        for _ in range(ROUNDS):
            off, height = off_balance(self.body, qpos, aims)
            if np.abs(off).max() < 0.005:
                break
            aims.hip[:, :2] += LEAN * lean(off, height)
            within_reach(self.body, aims)
            qpos = self.once(aims)
        return qpos


def off_balance(body: Body, qpos: np.ndarray, aims: Aims) -> tuple[np.ndarray, float]:
    """From the point on the ground that the motion leans on (moments × 2) to the nearest that
    the ankles of the planted feet can hold it at, and how high the robot's weight is."""
    m = body.model
    d = mj.MjData(m)
    count = len(qpos)
    qvel = velocities(m, qpos, HZ)
    middle, spin, ankle = np.zeros((count, 3)), np.zeros((count, 3)), np.zeros((count, 2, 3))
    for t in range(count):
        d.qpos[:], d.qvel[:] = qpos[t], qvel[t]
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_comVel(m, d)
        mj.mj_subtreeVel(m, d)
        middle[t], spin[t] = d.subtree_com[body.trunk], d.subtree_angmom[body.trunk]
        for i, geom in enumerate(body.foot):
            turn = d.geom_xmat[geom].reshape(3, 3) @ body.foot_rest.T
            ankle[t, i] = d.geom_xpos[geom] + turn @ (body.ankle * [1, 1, 0])
    push = _smooth(np.gradient(np.gradient(middle, 1 / HZ, axis=0), 1 / HZ, axis=0), 1.0)
    twist = _smooth(np.gradient(spin, 1 / HZ, axis=0), 1.0) / body.mass
    lift = np.maximum(push[:, 2] + GRAVITY, 1.0)
    ground = np.where(aims.down.any(1), (aims.step * aims.down).max(1), 0.0)
    high = middle[:, 2] - ground
    on = middle[:, :2] - (high / lift)[:, None] * push[:, :2]
    on += np.stack([-twist[:, 1], twist[:, 0]], 1) / lift[:, None]
    off = np.zeros((count, 2))
    for t in range(count):
        feet = ankle[t, aims.down[t], :2]
        if len(feet) == 0:
            continue
        near = feet[0]
        if len(feet) == 2:
            line = feet[1] - feet[0]
            along = np.clip((on[t] - feet[0]) @ line / max(line @ line, 1e-9), 0, 1)
            near = feet[0] + along * line
        gap = near - on[t]
        off[t] = gap * max(0.0, 1 - HOLD_M / max(np.linalg.norm(gap), 1e-9))
    # At the ends nothing says how the motion goes on, and a jolt isn't for the hips to mend.
    off[:5] = off[-5:] = 0
    return np.clip(off, -0.1, 0.1), float(high.mean())


def lean(off: np.ndarray, height: float) -> np.ndarray:
    """How far to move the robot's weight at each moment, so that the point it leans on moves by
    `off`: a mass on a stick of this height, c − (h / g) c̈ = p, solved for the whole clip."""
    count = len(off)
    stick = height / GRAVITY * HZ * HZ
    system = np.eye(count) * (1 + 2 * stick)
    system[np.arange(count - 1), np.arange(1, count)] = -stick
    system[np.arange(1, count), np.arange(count - 1)] = -stick
    system[0, 0] = system[-1, -1] = 1 + stick
    return np.linalg.solve(system, off)


def velocities(model: mj.MjModel, qpos: np.ndarray, hz: float) -> np.ndarray:
    """By differences, each moment from the one before to the one after."""
    qvel = np.zeros((len(qpos), model.nv))
    for t in range(len(qpos)):
        a, b = max(t - 1, 0), min(t + 1, len(qpos) - 1)
        mj.mj_differentiatePos(model, qvel[t], (b - a) / hz, qpos[a], qpos[b])
    return qvel


def dynamics(body: Body, qpos: np.ndarray, aims: Aims) -> tuple[np.ndarray, np.ndarray]:
    """What the joints' motors must give at each moment for the motion, as shares of their peaks
    (moments × joints), and the share of the robot's weight that the feet can't carry.

    The planted feet push at the corners of their soles that are on the ground, never pull, and
    don't slip; of all such pushes, the ones that ask the least of the motors."""
    m = body.model
    saved = m.opt.disableflags
    m.opt.disableflags = saved | mj.mjtDisableBit.mjDSBL_CONSTRAINT
    d = mj.MjData(m)
    qvel = velocities(m, qpos, HZ)
    qacc = _smooth(np.gradient(qvel, 1 / HZ, axis=0), 1.0)
    ratio, unheld = np.zeros((len(qpos), len(body.v))), np.zeros(len(qpos))
    slant = FRICTION / math.sqrt(2)
    pushes = np.array(
        [[slant, slant, 1], [-slant, slant, 1], [slant, -slant, 1], [-slant, -slant, 1.0]]
    )
    jacp = np.zeros((3, m.nv))
    weight = body.mass * GRAVITY
    scale = np.ones(m.nv)
    scale[:3], scale[3:6] = 30 / weight, 30 / (weight * 0.1)
    scale[body.v] = 1 / body.peak
    for t in range(len(qpos)):
        d.qpos[:], d.qvel[:], d.qacc[:] = qpos[t], qvel[t], qacc[t]
        mj.mj_inverse(m, d)
        needed = d.qfrc_inverse.copy()
        columns = []
        for i, geom in enumerate(body.foot):
            if not aims.down[t, i]:
                continue
            turn = d.geom_xmat[geom].reshape(3, 3) @ body.foot_rest.T
            corners = body.foot_corners(d.geom_xpos[geom], turn)
            for corner in corners[corners[:, 2] < corners[:, 2].min() + 0.004]:
                mj.mj_jac(m, d, jacp, None, corner, m.geom_bodyid[geom])
                columns.append(jacp.T @ pushes.T)
        given = np.zeros(m.nv)
        if columns:
            a = np.hstack(columns)
            given = a @ _nonnegative(scale[:, None] * a, scale * needed)
        left = needed - given
        ratio[t] = np.abs(left[body.v]) / body.peak
        unheld[t] = np.linalg.norm(left[:3]) / weight + np.linalg.norm(left[3:6]) / (weight * 0.1)
    m.opt.disableflags = saved
    return ratio, unheld


def mirror_of(body: Body) -> tuple[np.ndarray, np.ndarray]:
    """For each joint, the joint that is its mirror image and the sign of its angle there, found by
    posing the robot and looking."""
    m = body.model
    pairs = dict(body.roles.mirrors) | {b: a for a, b in body.roles.mirrors}
    other = np.array([body.names.index(pairs.get(n, n)) for n in body.names])
    sign = np.ones(len(body.names))

    def posed(joint: int | None, angle: float) -> np.ndarray:
        d = mj.MjData(m)
        d.qpos[:] = body.start
        if joint is not None:
            d.qpos[body.q[joint]] += angle
        mj.mj_kinematics(m, d)
        return d.geom_xpos[1:].copy()

    rest = posed(None, 0.0)
    twin = np.argmin(np.linalg.norm(rest[:, None] * [-1, 1, 1] - rest[None], axis=-1), axis=1)
    for joint in range(len(body.names)):
        high = m.jnt_range[m.joint(body.names[joint]).id][1]
        angle = 0.2 if body.start[body.q[joint]] + 0.2 <= high else -0.2
        moved = (posed(joint, angle) - rest) * [-1, 1, 1]
        gaps = [
            np.abs((posed(other[joint], s * angle) - rest)[twin] - moved).sum() for s in (1, -1)
        ]
        sign[joint] = 1.0 if gaps[0] <= gaps[1] else -1.0
    return other, sign


def mirrored(body: Body, qpos: np.ndarray, flip: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    other, sign = flip
    out = qpos.copy()
    out[:, 0] *= -1
    out[:, 5:7] *= -1
    out[:, body.q[other]] = sign * qpos[:, body.q]
    return out


def measured(body: Body, qpos: np.ndarray) -> dict[str, np.ndarray]:
    """Where hands, feet and head are, and how deep anything is in anything else."""
    m = body.model
    d = mj.MjData(m)
    count = len(qpos)
    out = {
        "hands": np.zeros((count, 2, 3)),
        "feet": np.zeros((count, 2, 3)),
        "feet_turn": np.zeros((count, 2, 3, 3)),
        "head": np.zeros((count, 3)),
        "hips": np.zeros((count, 3)),
        "inside_m": np.zeros(count),
        "lowest_m": np.zeros(count),
    }
    margin, m.geom_margin[:] = m.geom_margin.copy(), 0.0
    for t in range(count):
        d.qpos[:] = qpos[t]
        mj.mj_kinematics(m, d)
        mj.mj_collision(m, d)
        for i in range(2):
            out["hands"][t, i] = body.hand_at(d, i)
            out["feet"][t, i] = d.geom_xpos[body.foot[i]]
            out["feet_turn"][t, i] = d.geom_xmat[body.foot[i]].reshape(3, 3) @ body.foot_rest.T
        out["hips"][t] = np.mean([d.xanchor[j] for j in body.hip], 0)
        if body.camera is not None:
            out["head"][t] = d.xpos[body.camera]
        for i in range(2):
            sole = body.foot_corners(out["feet"][t, i], out["feet_turn"][t, i])[:, 2].min()
            out["lowest_m"][t] = min(out["lowest_m"][t], sole)
        for contact in d.contact[: d.ncon]:
            if body._pair(contact) in body.touching:
                continue
            if body.floor in (contact.geom1, contact.geom2):
                out["lowest_m"][t] = min(out["lowest_m"][t], contact.dist)
            else:
                out["inside_m"][t] = max(out["inside_m"][t], -contact.dist)
    m.geom_margin[:] = margin
    return out


def hull(points: np.ndarray) -> list[tuple[float, float]]:
    """The outline around some points on a plane."""
    points = sorted(map(tuple, points))

    def half(row: list) -> list:
        out: list = []
        for p in row:
            while len(out) > 1 and (
                (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])
                <= 0
            ):
                out.pop()
            out.append(p)
        return out[:-1]

    return half(points) + half(points[::-1])


def picture(body: Body, qpos: np.ndarray, step: np.ndarray, file: Path, count: int = 8) -> None:
    """Poses spread over the clip as a strip: from the robot's right side above, from its front
    below. Every shape is the outline of its box, the far side's darker; the line is the ground
    under a planted foot."""
    from PIL import Image, ImageDraw

    m = body.model
    d = mj.MjData(m)
    wide, high, scale = 250, 330, 290
    chosen = np.linspace(0, len(qpos) - 1, count).astype(int)
    strip = Image.new("RGB", (wide * count, 2 * high), "white")
    draw = ImageDraw.Draw(strip)
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    for i, t in enumerate(chosen):
        d.qpos[:] = qpos[t]
        mj.mj_kinematics(m, d)
        ahead = _unit(d.xmat[body.trunk].reshape(3, 3)[:, 1] * [1, 1, 0])
        aside = np.array([ahead[1], -ahead[0], 0.0])
        ground = float(step[t].min())
        for row, (across, depth) in enumerate(((ahead, aside), (aside, -ahead))):
            shapes = []
            for geom in range(m.ngeom):
                if m.geom_bodyid[geom] == 0:
                    continue
                middle, half = m.geom_aabb[geom].reshape(2, 3)
                world = (
                    d.geom_xpos[geom]
                    + (middle + corners * half) @ d.geom_xmat[geom].reshape(3, 3).T
                )
                off = world - [qpos[t, 0], qpos[t, 1], 0]
                shapes.append((float((off @ depth).mean()), np.stack([off @ across, off[:, 2]], 1)))
            base = (row + 1) * high - 15
            for far, flat in sorted(shapes, key=lambda shape: shape[0]):
                x = i * wide + wide / 2 + scale * flat[:, 0]
                y = base - scale * flat[:, 1]
                shade = int(np.clip(150 - 900 * far, 40, 230))
                draw.polygon(hull(np.stack([x, y], 1)), fill=(shade, shade, 255), outline="black")
            draw.line([i * wide, base, (i + 1) * wide, base], fill="black")
            if ground > 0.005:
                y = base - scale * ground
                draw.line([i * wide + 60, y, (i + 1) * wide - 60, y], fill="red")
        draw.text((i * wide + 4, 4), f"{t / HZ:.1f} s", fill="black")
    file.parent.mkdir(parents=True, exist_ok=True)
    strip.save(file)


def slide(
    feet: np.ndarray, feet_turn: np.ndarray, body: Body, down: np.ndarray
) -> tuple[float, float]:
    """How far the lowest edge of a planted foot moves over the ground from one moment to the next,
    on average and at worst, in metres."""
    moved = []
    for i in range(2):
        for first, last in _runs(down[:, i]):
            corners = np.stack(
                [body.foot_corners(feet[t, i], feet_turn[t, i]) for t in range(first, last)]
            )
            for t in range(1, len(corners)):
                low = corners[t, :, 2] < corners[t, :, 2].min() + 0.003
                low &= corners[t - 1, :, 2] < corners[t - 1, :, 2].min() + 0.003
                if low.any():
                    moved.append(
                        np.linalg.norm((corners[t] - corners[t - 1])[low, :2], axis=1).max()
                    )
    return (float(np.mean(moved)), float(np.max(moved))) if moved else (0.0, 0.0)


def fit_clip(job: tuple[Any, ...]) -> dict[str, Any]:
    try:
        return _fit_clip(*job)
    except Exception as problem:
        return {"clip": job[1], "kind": job[2], "kept": False, "problem": repr(problem)}


def _fit_clip(
    robot: dict[str, Any],
    clip: str,
    kind: str,
    says: str,
    start_s: float,
    end_s: float | None,
    flat: bool,
    out: Path,
) -> dict[str, Any]:
    body = Body(robot)
    asf, amc = mocap.download(clip, out / "cmu")
    human = prepare(mocap.read(asf, amc), start_s, end_s, flat)
    entry: dict[str, Any] = {"clip": clip, "kind": kind, "description": says, "kept": False}
    for way in WAYS:
        wanted, pace = aims(body, human, flat, way)
        qpos = Fit(body).all(wanted)
        ratio, unheld = dynamics(body, qpos, wanted)
        worst, loose = float(np.percentile(ratio.max(1), 90)), float(np.percentile(unheld, 90))
        entry |= {
            "torque_ratio": round(worst, 2),
            "unheld": round(loose, 2),
            "stride": way[0],
            "lean": way[1],
            "time_scale": round(pace, 3),
        }
        seen = measured(body, qpos)
        off = np.linalg.norm(seen["feet"] - wanted.foot, axis=-1)
        astray = float(np.percentile(off[wanted.down], 99)) if wanted.down.any() else 0.0
        sagged = float(np.percentile(np.abs(seen["hips"] - wanted.hip)[:, 2], 99))
        inside = max(float(seen["inside_m"].max()), float(-seen["lowest_m"].min()))
        if worst <= MOST and loose <= UNHELD and astray <= ASTRAY_M and inside <= ASTRAY_M:
            entry["kept"] = True
            break
    shoulders = _shoulders(body, qpos)
    entry |= {
        "seconds": round(len(qpos) / HZ, 2),
        "torque_ratio_max": round(float(ratio.max()), 2),
        "worst_joint": body.names[int(np.argmax(np.percentile(ratio, 99, axis=0)))],
        "foot_error_m": round(float(np.linalg.norm(seen["feet"] - wanted.foot, axis=-1).mean()), 4),
        "foot_error_worst_m": round(astray, 4),
        "hip_height_error_worst_m": round(sagged, 4),
        "torque_ratio_p99": round(float(np.percentile(ratio.max(1), 99)), 2),
        "fastest_rad_s": round(
            float(np.percentile(np.abs(velocities(body.model, qpos, HZ)[:, body.v]).max(1), 99)), 1
        ),
        "hand_error_m": round(
            float(np.linalg.norm(seen["hands"] - shoulders - wanted.hand, axis=-1).mean()), 4
        ),
        "inside_m": round(float(seen["inside_m"].max()), 4),
        "under_floor_m": round(float(-seen["lowest_m"].min()), 4),
        "at_stop": _at_stop(body, qpos),
    }
    entry["foot_slide_m"], entry["foot_slide_worst_m"] = (
        round(v, 4) for v in slide(seen["feet"], seen["feet_turn"], body, wanted.down)
    )
    if not entry["kept"]:
        picture(body, qpos, wanted.step, out / "pictures" / "dropped" / f"{clip}.png")
        return entry
    flip = mirror_of(body)
    for name, pose, down, step in (
        (clip, qpos, wanted.down, wanted.step),
        (f"{clip}_m", mirrored(body, qpos, flip), wanted.down[:, ::-1], wanted.step[:, ::-1]),
    ):
        seen = measured(body, pose)
        for hz, folder in ((HZ, out / "hz50"), (HZ // 2, out)):
            every = HZ // hz
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                folder / f"{name}.npz",
                fps=hz,
                qpos=_ordered(body, pose)[::every],
                qvel=_ordered(body, velocities(body.model, pose, HZ), True)[::every],
                feet_down=down[::every],
                ground_m=step[::every],
                hands=seen["hands"][::every],
                feet=seen["feet"][::every],
                head=seen["head"][::every],
                torque_ratio=ratio.max(1)[::every],
                joints=np.array(body.names),
                subject=clip.split("_")[0],
                trial=clip.split("_")[1],
                description=says,
                kind=kind,
                mirrored=name != clip,
                time_scale=pace,
            )
    picture(body, qpos, wanted.step, out / "pictures" / f"{clip}.png")
    return entry


def _ordered(body: Body, values: np.ndarray, speeds: bool = False) -> np.ndarray:
    """The trunk, then the joints in the robot's own order."""
    if speeds:
        return np.concatenate([values[:, :6], values[:, body.v]], 1)
    return np.concatenate([values[:, :7], values[:, body.q]], 1)


def _shoulders(body: Body, qpos: np.ndarray) -> np.ndarray:
    d = mj.MjData(body.model)
    out = np.zeros((len(qpos), 2, 3))
    for t in range(len(qpos)):
        d.qpos[:] = qpos[t]
        mj.mj_kinematics(body.model, d)
        out[t] = [d.xanchor[j] for j in body.shoulder]
    return out


def _at_stop(body: Body, qpos: np.ndarray) -> dict[str, float]:
    """Joints that are at a stop for more than a tenth of the clip, and for how much of it."""
    low, high = body.low[body.q], body.high[body.q]
    share = ((qpos[:, body.q] < low + 0.01) | (qpos[:, body.q] > high - 0.01)).mean(0)
    return {n: round(float(s), 2) for n, s in zip(body.names, share, strict=True) if s > 0.1}


CREDITS = """# Credits

The motions in this folder are fitted from recordings of the CMU Graphics Lab Motion Capture
Database, http://mocap.cs.cmu.edu. Each file names its subject and trial.

> The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with
> funding from NSF EIA-0196217.

## Terms, in CMU's words

Read on 2026-12-23. mocap.cs.cmu.edu itself didn't answer that day; these are the Internet
Archive's copies of its pages.

From the front page (https://web.archive.org/web/20261214165403/http://mocap.cs.cmu.edu/):

> This dataset of motions is free for all uses.

> This data is free for use in research projects. You may include this data in commercially-sold
> products, but you may not resell this data directly, even in converted form. If you publish
> results obtained using this data, we would appreciate it if you would send the citation to your
> published paper to jkh+mocap@cs.cmu.edu, and also would add this text to your acknowledgments
> section: The data used in this project was obtained from mocap.cs.cmu.edu. The database was
> created with funding from NSF EIA-0196217.

From its questions and answers (https://web.archive.org/web/20261207122856/http://mocap.cs.cmu.edu/faqs.php):

> How can I use this data? The motion capture data may be copied, modified, or redistributed
> without permission.

So: networks trained on these motions may be published and sold. The motions themselves, as
recorded in `cmu/` or as fitted here, may be passed on, but not sold as data.

## What was done to them

`training.gpu.practice.motions` shrinks each recording to the robot's leg, speeds it up by
the square root of that, and solves the robot's joints to follow it. Where the robot's motors
couldn't follow, the steps are shorter, the trunk leans less and time runs slower than that:
`index.json` lists the clips and says how much for each.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*", help="these clips, and index.json is left alone")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    robot = json.loads(args.robot.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "CREDITS.md").write_text(CREDITS)
    jobs = [(robot, *clip, args.out) for clip in CLIPS if not args.only or clip[0] in args.only]
    # One after the other, and gently: the database asks not to be crawled.
    for job in list(jobs):
        try:
            mocap.download(job[1], args.out / "cmu")
        except OSError as problem:
            print(problem)
            jobs.remove(job)
    entries = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for entry in pool.map(fit_clip, jobs):
            print(json.dumps(entry), flush=True)
            entries.append(entry)
    if not args.only:
        (args.out / "index.json").write_text(
            json.dumps({"hz": [HZ // 2, HZ], "clips": entries}, indent=1)
        )


if __name__ == "__main__":
    main()
