"""How a human's hip, knee and ankle bend over one stride, for a robot of another size.

The curves are approximate averages of healthy adults, read at every 5 % of the stride from one
heel strike to the next of the same foot: walking at a free pace (about 1.3 m/s) after Winter,
"The Biomechanics and Motor Control of Human Gait" (1991), and Perry & Burnfield, "Gait Analysis"
(2010); slow running (about 3 m/s) after Novacheck, "The biomechanics of running" (1998). They are
typed in from those figures, not measured data, and good to a few degrees.

A smaller walker moves alike at the same Froude number v² / (g × leg) (Alexander 1989): stride
length is about 2.3 × leg × Froude^0.3, and walking turns into running near Froude 0.5.

    # how the curves map to the robot's joints, and a check
    python -m training.gpu.practice.gait ROBOT.json
"""

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import torch

POINTS = 21
# Degrees. Hip and knee: bent is positive. Ankle: toes up is positive. All 0 standing straight.
WALK = {
    "hip": [30, 29, 25, 20, 15, 10, 5, 0, -5, -9, -10, -7, 0, 8, 17, 25, 30, 33, 33, 31, 30],
    "knee": [5, 12, 18, 20, 17, 13, 9, 6, 5, 8, 14, 26, 40, 55, 63, 62, 52, 35, 17, 4, 5],
    "ankle": [0, -5, -4, 0, 3, 5, 7, 8, 10, 10, 7, -3, -15, -18, -10, -4, 0, 2, 2, 1, 0],
}
RUN = {
    "hip": [30, 28, 24, 18, 11, 4, -3, -8, -10, -8, -2, 8, 18, 28, 36, 41, 43, 42, 38, 33, 30],
    "knee": [20, 30, 38, 42, 40, 34, 27, 22, 22, 30, 45, 62, 78, 88, 90, 82, 66, 46, 28, 18, 20],
    "ankle": [5, 12, 20, 25, 26, 20, 8, -8, -20, -22, -15, -8, -3, 0, 2, 4, 5, 5, 5, 5, 5],
}
BENDS = ("hip", "knee", "ankle")
STANCE = (0.62, 0.40)
"""Share of the stride that a foot is down, walking and running."""
MID_STANCE = (0.30, 0.20)
"""Where in the stride the trunk is over the foot."""
GRAVITY = 9.81
FREE_PACE = 0.21
"""Froude number of the walk that the curves were measured at."""
RUNS = (0.45, 0.55)
"""Froude numbers between which walking turns into running."""
ARM_SWING = 0.6
"""Of the hip's swing, at the shoulder."""
ELBOW_RAD = (0.3, 1.2)
"""Bent so far walking and running."""
AHEAD = np.array([0.0, 1.0, 0.0])


@dataclass(frozen=True)
class Joint:
    name: str
    sign: float
    """What a human's positive angle is at this joint."""
    zero: float
    """The joint's angle where the human's is 0."""
    low: float
    high: float

    def rad(self, human: float) -> float:
        return self.zero + self.sign * human


def _pose(host: mj.MjModel, angles: dict[str, float]) -> mj.MjData:
    data = mj.MjData(host)
    data.qpos[3] = 1.0
    for name, angle in angles.items():
        data.qpos[host.joint(name).qposadr[0]] = angle
    mj.mj_kinematics(host, data)
    return data


def _scan(host: mj.MjModel, name: str, pose: dict[str, float], cost: Any) -> float:
    """The angle of a joint, in its range, where `cost` of the posed robot is least."""
    low, high = host.joint(name).range
    tries = np.linspace(low, high, 2001)
    return float(tries[np.argmin([cost(_pose(host, pose | {name: q})) for q in tries])])


def _cross(a: np.ndarray, b: np.ndarray) -> float:
    """Seen from the side: 0 for two lines that go the same way."""
    return float(a[1] * b[2] - a[2] * b[1])


def toe_of(host: mj.MjModel, foot: str, data: mj.MjData) -> np.ndarray:
    """From the middle of a foot's box to its front end."""
    geom = host.geom(foot)
    axis = int(np.argmax(geom.size))
    long = data.geom_xmat[geom.id].reshape(3, 3)[:, axis] * geom.size[axis]
    return long * np.sign(long @ AHEAD)


def toe_axis(host: mj.MjModel, foot: str) -> tuple[int, float]:
    """Which axis of a foot's box points at its toe, and with which sign, standing straight."""
    geom = host.geom(foot)
    axis = int(np.argmax(geom.size))
    data = _pose(host, {})
    return axis, float(np.sign(data.geom_xmat[geom.id].reshape(3, 3)[:, axis] @ AHEAD))


def leg(host: mj.MjModel, role: dict[str, Any]) -> list[Joint]:
    """Hip, knee and ankle of one leg, from the model: where each is straight, and which way it
    bends as a human's does."""
    hip, knee, ankle = role["bends"]
    foot = role["foot"][0]

    def at(data: mj.MjData, name: str) -> np.ndarray:
        return data.xanchor[host.joint(name).id]

    def bent(d: mj.MjData) -> float:
        return abs(_cross(at(d, knee) - at(d, hip), at(d, ankle) - at(d, knee)))

    pose: dict[str, float] = {}
    pose[knee] = _scan(host, knee, pose, bent)
    pose[hip] = _scan(host, hip, pose, lambda d: abs(float((at(d, ankle) - at(d, hip)) @ AHEAD)))
    pose[ankle] = _scan(host, ankle, pose, lambda d: abs(float(toe_of(host, foot, d)[2])))

    def moved(name: str, what: Any) -> float:
        """How `what` changes as the joint turns on."""
        more = what(_pose(host, pose | {name: pose[name] + 0.1}))
        return float(more - what(_pose(host, pose)))

    signs = {
        # A hip that bends brings the foot ahead, a knee that bends takes it back, and an ankle
        # that bends lifts the toes.
        hip: np.sign(moved(hip, lambda d: at(d, ankle) @ AHEAD)),
        knee: -np.sign(moved(knee, lambda d: at(d, ankle) @ AHEAD)),
        ankle: np.sign(moved(ankle, lambda d: toe_of(host, foot, d)[2])),
    }
    return [Joint(n, float(signs[n]), pose[n], *host.joint(n).range) for n in (hip, knee, ankle)]


def arm(host: mj.MjModel, role: dict[str, Any]) -> list[Joint]:
    """Shoulder and elbow of one arm: the first and the last of its joints that turn about the
    line from side to side. Positive swings the hand ahead."""
    data = _pose(host, {})
    aside = [n for n in role["joints"] if abs(data.xaxis[host.joint(n).id][0]) > 0.7]
    hand = host.body(role["hand"]["link"]).id if role.get("hand") else None

    def ahead(d: mj.MjData) -> float:
        if hand is not None:
            return float(d.xpos[hand] @ AHEAD)
        return float(d.xanchor[host.joint(role["joints"][-1]).id] @ AHEAD)

    found = []
    for name in (aside[0], aside[-1]):
        sign = np.sign(ahead(_pose(host, {name: 0.1})) - ahead(data))
        found.append(Joint(name, float(sign), 0.0, *host.joint(name).range))
    return found


def check(host: mj.MjModel, role: dict[str, Any], joints: list[Joint]) -> None:
    """Poses the leg and looks: straight and flat at 0, the knee bends backwards."""
    hip, knee, ankle = joints
    foot = role["foot"][0]

    def at(data: mj.MjData, joint: Joint) -> np.ndarray:
        return data.xanchor[host.joint(joint.name).id]

    def posed(hip_deg: float, knee_deg: float, ankle_deg: float) -> mj.MjData:
        human = zip(joints, (hip_deg, knee_deg, ankle_deg), strict=True)
        return _pose(host, {j.name: j.rad(math.radians(deg)) for j, deg in human})

    straight = posed(0, 0, 0)
    line = at(straight, ankle) - at(straight, hip)
    off = at(straight, knee) - at(straight, hip)
    assert abs(_cross(line, off)) / np.linalg.norm(line) < 0.002, "not straight at 0"
    assert abs(line @ AHEAD) < 0.002, "the straight leg isn't upright"
    assert abs(toe_of(host, foot, straight)[2]) < 0.001, "the foot isn't flat at 0"
    knelt = posed(0, 60, 0)
    assert at(knelt, ankle) @ AHEAD < at(knelt, knee) @ AHEAD - 0.05, "the knee bends forwards"
    assert at(knelt, ankle)[2] > at(straight, ankle)[2] + 0.02
    lifted = posed(30, 0, 0)
    assert at(lifted, knee) @ AHEAD > at(straight, knee) @ AHEAD + 0.02, "the hip bends backwards"
    assert toe_of(host, foot, posed(0, 0, 10))[2] > 0.005, "the ankle bends the toes down"


class Gait:
    """The curves for one robot, as tensors: what its joints should be at where in the stride."""

    def __init__(self, host: mj.MjModel, roles: Any, names: list[str], device: Any) -> None:
        """`names`: the joints in the order of the angles that `off` gets."""
        self.legs = [leg(host, role) for role in roles.legs]
        self.arms = [arm(host, role) for role in roles.arms]
        for role, joints in zip(roles.legs, self.legs, strict=True):
            check(host, role, joints)
        # Arms and legs side by side: the arm on a leg's side.
        assert len(self.arms) in (0, len(self.legs))
        straight = _pose(host, {j.name: j.zero for joints in self.legs for j in joints})
        hip = straight.xanchor[host.joint(self.legs[0][0].name).id]
        sole = straight.geom_xpos[host.geom(roles.legs[0]["foot"][0]).id]
        self.leg_m = float(hip[2] - sole[2] + host.geom(roles.legs[0]["foot"][0]).size.min())

        def tensor(values: Any) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.float32, device=device)

        def column(of: str, joints: list[list[Joint]]) -> torch.Tensor:
            return tensor([[getattr(j, of) for j in group] for group in joints])

        self.tables = tensor(np.radians([[t[b] for b in BENDS] for t in (WALK, RUN)]))
        self.leg_q = torch.tensor(
            [[names.index(j.name) for j in g] for g in self.legs], device=device
        )
        self.leg_sign, self.leg_zero = column("sign", self.legs), column("zero", self.legs)
        self.leg_low, self.leg_high = column("low", self.legs), column("high", self.legs)
        self.arm_q = torch.tensor(
            [[names.index(j.name) for j in g] for g in self.arms], device=device
        )
        self.arm_sign = column("sign", self.arms)
        self.arm_low, self.arm_high = column("low", self.arms), column("high", self.arms)
        # The second leg is half a stride behind the first.
        self.shift = tensor([i / len(self.legs) for i in range(len(self.legs))])

    def froude(self, mps: torch.Tensor) -> torch.Tensor:
        return mps.square() / (GRAVITY * self.leg_m)

    def stride_m(self, mps: torch.Tensor) -> torch.Tensor:
        return 2.3 * self.leg_m * self.froude(mps).pow(0.3)

    def rate_hz(self, mps: torch.Tensor) -> torch.Tensor:
        """Strides per second at a speed."""
        return mps / self.stride_m(mps).clamp(min=1e-3)

    def runs(self, mps: torch.Tensor) -> torch.Tensor:
        """0 walking, 1 running."""
        low, high = RUNS
        return ((self.froude(mps) - low) / (high - low)).clamp(0, 1)

    def size(self, mps: torch.Tensor) -> torch.Tensor:
        """How much of the curves a speed takes: slow steps are short, and standing is straight."""
        free = math.sqrt(FREE_PACE * GRAVITY * self.leg_m)
        full = self.stride_m(torch.tensor(free, device=mps.device))
        return (self.stride_m(mps) / full).clamp(max=1.1) * (mps / 0.1).clamp(max=1)

    def human(self, phase: torch.Tensor, mps: torch.Tensor) -> torch.Tensor:
        """A human's angles (robots × legs × hip, knee, ankle) at `phase` of the first leg's
        stride, 0 to 1 from its heel strike."""
        each = (phase[:, None] + self.shift) % 1 * (POINTS - 1)
        low = each.floor().long().clamp(max=POINTS - 2)
        part = (each - low)[..., None]
        tables = self.tables.permute(0, 2, 1)
        both = tables[:, low] * (1 - part) + tables[:, low + 1] * part
        runs = self.runs(mps)[:, None, None]
        return self.size(mps)[:, None, None] * (both[0] * (1 - runs) + both[1] * runs)

    def legs_rad(self, phase: torch.Tensor, mps: torch.Tensor) -> torch.Tensor:
        """The same as angles of the robot's joints, within their ranges."""
        angles = self.leg_zero + self.leg_sign * self.human(phase, mps)
        return angles.clamp(self.leg_low, self.leg_high)

    def arms_rad(self, phase: torch.Tensor, mps: torch.Tensor) -> torch.Tensor:
        """Shoulder and elbow of each arm: it swings against the leg on its side."""
        hip = self.human(phase, mps)[..., 0]
        # Around the hip's middle over a stride, so that the arms swing as far back as ahead.
        runs = self.runs(mps)
        middle = self.tables[0, 0, :-1].mean() * (1 - runs) + self.tables[1, 0, :-1].mean() * runs
        middle = (self.size(mps) * middle)[:, None]
        low, high = ELBOW_RAD
        elbow = ((low + (high - low) * runs) * (mps / 0.1).clamp(max=1))[:, None]
        human = torch.stack([-ARM_SWING * (hip - middle), elbow.expand_as(hip)], -1)
        return (self.arm_sign * human).clamp(self.arm_low, self.arm_high)

    def stance_share(self, mps: torch.Tensor) -> torch.Tensor:
        """Share of the stride that a human's foot is down."""
        return STANCE[0] + (STANCE[1] - STANCE[0]) * self.runs(mps)

    def stance(self, phase: torch.Tensor, mps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """For each leg, whether a human's foot is down now, and whether the trunk is over it."""
        each = (phase[:, None] + self.shift) % 1
        runs = self.runs(mps)[:, None]
        down = STANCE[0] + (STANCE[1] - STANCE[0]) * runs
        middle = MID_STANCE[0] + (MID_STANCE[1] - MID_STANCE[0]) * runs
        return each < down, (each - middle).abs() < 0.08


def of(robots: Any) -> Gait:
    """For a batch of `training.gpu.robots.Robots`."""
    return Gait(robots.host, robots.roles, [j["name"] for j in robots.joints], robots.device)


def main() -> None:
    from training.gpu.robots import Roles, body_joints, host_model

    robot = json.loads(Path(sys.argv[1]).read_text())
    everything = robot["joints"]
    host = host_model(robot["mjcf"], everything, [j["torque_limit_nm"] for j in everything])
    gait = Gait(host, Roles.of(robot), [j["name"] for j in body_joints(robot)], "cpu")
    print(f"leg {gait.leg_m:.3f} m; a human's angle is sign × (joint − zero)")
    for joint in [j for group in gait.legs + gait.arms for j in group]:
        print(f"  {joint.name:<26} sign {joint.sign:+.0f}  zero {joint.zero:+.3f} rad")
    print(
        "m/s  strides/s  stride m  runs  size  hip, knee and ankle of the first leg at heel strike"
    )
    for mps in (0.2, 0.4, 0.7, 1.0, 1.2, 1.4, 1.5):
        v, start = torch.tensor([mps]), torch.zeros(1)
        angles = gait.legs_rad(start, v)[0, 0].tolist()
        print(
            f"{mps:.1f}  {float(gait.rate_hz(v)):9.2f}  {float(gait.stride_m(v)):8.2f}"
            f"  {float(gait.runs(v)):4.2f}  {float(gait.size(v)):4.2f}  "
            + " ".join(f"{a:+.2f}" for a in angles)
        )


if __name__ == "__main__":
    main()
