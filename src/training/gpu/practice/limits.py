"""What the motors can hold and how high they can hop, in plain MuJoCo on the processor: static
torques of crouches and one-leg stances, and a random search for the highest hop.

    python -m training.gpu.practice.limits ROBOT.json [statics|hop]
"""

import json
import sys
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

from training.gpu.robots import Roles, host_model

FRICTION = 0.45
"""The least that practice spreads over."""
INSIDE = 0.8
"""Share of the sole that the centre of pressure may use."""


class Body:
    def __init__(self, robot: dict[str, Any]) -> None:
        self.joints = robot["joints"]
        peaks = [j["peak_torque_nm"] for j in self.joints]
        self.m = m = host_model(robot["mjcf"], self.joints, peaks)
        self.d = mj.MjData(m)
        roles = Roles.of(robot)
        self.legs = [[m.joint(n).qposadr[0] for n in leg["joints"]] for leg in roles.legs]
        self.feet = [m.geom(leg["foot"][0]).id for leg in roles.legs]
        self.q = np.array([m.joint(j["name"]).qposadr[0] for j in self.joints])
        self.v = np.array([m.joint(j["name"]).dofadr[0] for j in self.joints])
        gears = [j["gear_efficiency"] for j in self.joints]
        self.peak = np.array(peaks) * np.array(gears)
        self.start = np.array([j["start_rad"] for j in self.joints])
        self.own = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0]
        self.stand_m, self.top_m = self.pose(self.start, 0)[:2]

    def pose(self, angles: np.ndarray, foot: int) -> tuple[float, float]:
        """Stands the robot with these joint angles on a flat `foot`. Returns the height of the
        trunk and of its highest point."""
        m, d = self.m, self.d
        d.qpos[:] = 0
        d.qpos[3] = 1
        d.qpos[self.q] = angles
        mj.mj_kinematics(m, d)
        up = d.geom_xmat[self.feet[foot]].reshape(3, 3)[:, 2]
        # The smallest turn that brings the sole's normal up.
        axis = np.cross(up, [0, 0, 1])
        angle = np.arctan2(np.linalg.norm(axis), up[2])
        quat = np.zeros(4)
        mj.mju_axisAngle2Quat(quat, axis / max(np.linalg.norm(axis), 1e-9), angle)
        d.qpos[3:7] = quat
        mj.mj_kinematics(m, d)
        g = self.feet[foot]
        d.qpos[2] = self.m.geom_size[g, 2] - d.geom_xpos[g, 2]
        mj.mj_forward(m, d)
        turn = np.abs(d.geom_xmat[self.own].reshape(-1, 3, 3)[:, 2])
        tops = d.geom_xpos[self.own, 2] + (turn * m.geom_aabb[self.own, 3:]).sum(1)
        return float(d.qpos[2]), float(tops.max())

    def touches_itself(self) -> bool:
        d, m = self.d, self.m
        return any(
            m.geom_bodyid[c.geom1] != 0 and m.geom_bodyid[c.geom2] != 0 and c.dist < 0
            for c in d.contact[: d.ncon]
        )

    def statics(self, on: list[int]) -> np.ndarray | None:
        """Share of its peak that each joint needs to hold the pose on the feet `on`, with the
        loads between the feet that need the least. None if it can't stand so."""
        m, d = self.m, self.d
        gravity = d.qfrc_bias.copy()
        jac = []
        for foot in on:
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mj.mj_jacGeom(m, d, jp, jr, self.feet[foot])
            jac += [jp, jr]
        all_ = np.concatenate(jac)
        a = all_[:, :6].T
        b = all_[:, self.v].T
        w, *_ = np.linalg.lstsq(a, gravity[:6], rcond=None)
        if len(on) > 1:
            null = np.linalg.svd(a)[2][6:].T
            weight = np.ones(len(self.v))
            for _ in range(30):
                scale = (weight / self.peak)[:, None]
                z, *_ = np.linalg.lstsq(
                    scale * (b @ null), scale[:, 0] * (gravity[self.v] - b @ w), rcond=None
                )
                share = np.abs(gravity[self.v] - b @ (w + null @ z)) / self.peak
                weight = 0.5 * weight + 0.5 * (share / share.max()) ** 3 + 1e-3
            w = w + null @ z
        for i, foot in enumerate(on):
            g = self.feet[foot]
            force, torque = w[6 * i : 6 * i + 3], w[6 * i + 3 : 6 * i + 6]
            if force[2] <= 1 or np.hypot(*force[:2]) > FRICTION * force[2]:
                return None
            # Where the force goes through the sole, in the foot's frame.
            at = np.cross([0, 0, 1], torque) / force[2]
            at = d.geom_xmat[g].reshape(3, 3).T @ at
            if (np.abs(at[:2]) > INSIDE * m.geom_size[g, :2]).any():
                return None
        return np.abs(gravity[self.v] - b @ w) / self.peak


def crouches(body: Body) -> list[dict[str, Any]]:
    """For each height of the trunk, the pose on two feet that asks the least of its motors."""
    best: dict[int, dict[str, Any]] = {}
    left, right = body.legs
    index = {q: i for i, q in enumerate(body.q)}
    for knee in np.arange(0.0, 2.41, 0.05):
        for ankle in np.arange(-0.75, 0.76, 0.05):
            for hip in np.arange(-1.85, 0.5, 0.05):
                angles = body.start.copy()
                for leg in (left, right):
                    for q, value in zip(leg[2:5], (hip, knee, ankle), strict=True):
                        angles[index[q]] = value
                height, top = body.pose(angles, 0)
                lean = float(np.arccos(body.d.xmat[1].reshape(3, 3)[2, 2]))
                if lean > 0.5 or body.touches_itself():
                    continue
                share = body.statics([0, 1])
                if share is None:
                    continue
                percent = round(100 * height / body.stand_m / 5) * 5
                found = {
                    "trunk %": percent, "trunk m": height, "top m": top, "lean rad": lean,
                    "hip": hip, "knee": knee, "ankle": ankle, "most": float(share.max()),
                    "at": body.joints[int(share.argmax())]["name"],
                }  # fmt: skip
                if percent not in best or found["most"] < best[percent]["most"]:
                    best[percent] = found
    return [best[k] for k in sorted(best, reverse=True)]


def one_leg(body: Body, tries: int, seed: int = 0) -> list[dict[str, Any]]:
    """The same on the left foot alone, with the right one off the floor."""
    rng = np.random.default_rng(seed)
    best: dict[int, dict[str, Any]] = {}
    left, right = body.legs
    index = {q: i for i, q in enumerate(body.q)}
    low, high = body.m.jnt_range[[body.m.joint(j["name"]).id for j in body.joints]].T
    for n in range(tries):
        angles = body.start.copy()
        if n < tries // 2 or not best:
            for q in left + right:
                i = index[q]
                angles[i] = rng.uniform(max(low[i], -1.2), min(high[i], 1.6))
            angles[index[left[1]]] = rng.uniform(-0.2, 0.2)
        else:
            # Near one of the best so far.
            near = best[rng.choice(list(best))]
            for q, value in zip(left + right, near["left"] + near["right"], strict=True):
                i = index[q]
                angles[i] = np.clip(value + 0.05 * rng.standard_normal(), low[i], high[i])
        height, top = body.pose(angles, 0)
        d, m = body.d, body.m
        other = body.feet[1]
        reach = (np.abs(d.geom_xmat[other].reshape(3, 3)[2]) * m.geom_size[other]).sum()
        lean = float(np.arccos(d.xmat[1].reshape(3, 3)[2, 2]))
        if d.geom_xpos[other, 2] - reach < 0.03 or lean > 0.4 or body.touches_itself():
            continue
        if d.geom_xpos[body.own, 2].min() < 0.0:
            continue
        share = body.statics([0])
        if share is None:
            continue
        percent = round(100 * height / body.stand_m / 5) * 5
        found = {
            "trunk %": percent, "trunk m": height, "top m": top, "lean rad": lean,
            "left": [float(angles[index[q]]) for q in left],
            "right": [float(angles[index[q]]) for q in right],
            "most": float(share.max()), "at": body.joints[int(share.argmax())]["name"],
        }  # fmt: skip
        if percent not in best or found["most"] < best[percent]["most"]:
            best[percent] = found
    return [best[k] for k in sorted(best, reverse=True)]


HOP_STEPS = (50, 30, 60)
"""Steps of 0.02 s to settle in the crouch, to push off and fly, and to stand after. The robot
decides every 0.04 s, so the search has the finer hand."""
PHYSICS_PER_DECISION = 5


def hop(body: Body, x: np.ndarray) -> dict[str, float]:
    """One hop on the spot: a crouch, then targets for a push, each joint with its own delay, then
    the standing pose. `x`: crouch (hip, knee, ankle), push (hip, knee, ankle), delays of hip and
    ankle after the knee in s, when to stand again in s, and the arms' shoulder pitch in the
    crouch and in the push."""
    m, d = body.m, body.d
    index = {q: i for i, q in enumerate(body.q)}
    shoulders = [i for i, j in enumerate(body.joints) if j["name"].endswith("shoulder_pitch")]

    def legs(angles: np.ndarray, bends: Any, arms: float) -> np.ndarray:
        for leg in body.legs:
            for q, value in zip(leg[2:5], bends, strict=True):
                angles[index[q]] = value
        angles[shoulders] = arms
        return angles

    crouch = legs(body.start.copy(), x[:3], x[9])
    mj.mj_resetData(m, d)
    body.pose(crouch, 0)
    nothing = {"feet m": 0.0, "flight s": 0.0, "impact N": 0.0, "stands": 0.0, "rise mps": 0.0}
    if body.touches_itself():
        return nothing
    d.ctrl[:] = crouch
    settle, fly, stand = HOP_STEPS
    feet, size = body.feet, m.geom_size[body.feet]
    best = flight = longest = impact = rise = 0.0
    for step in range(settle + fly + stand):
        t = (step - settle) / 50
        if step == settle and (np.abs(d.qvel[:6]).max() > 0.3 or d.qpos[2] < 0.15):
            return nothing
        if np.abs(d.qvel).max() > 60:
            return nothing
        if t >= 0:
            pushed = [x[3 + i] if t >= delay else x[i] for i, delay in enumerate((x[6], 0, x[7]))]
            target = legs(body.start.copy(), pushed, x[10])
            if t >= x[8]:
                target = body.start.copy()
            d.ctrl[:] = target
        for _ in range(PHYSICS_PER_DECISION):
            mj.mj_step(m, d)
            reach = (np.abs(d.geom_xmat[feet].reshape(-1, 3, 3)[:, 2]) * size).sum(1)
            low = float((d.geom_xpos[feet, 2] - reach).min())
            floor = [c for c in d.contact[: d.ncon] if 0 in (c.geom1, c.geom2)]
            upright = d.xmat[1].reshape(3, 3)[2, 2] > 0.85
            if t >= 0 and upright:
                rise = max(rise, float(d.qvel[2]))
                if not floor:
                    best = max(best, low)
                flight = flight + m.opt.timestep if not floor else 0.0
                longest = max(longest, flight)
                if longest > 0.02 and floor:
                    force = np.zeros(6)
                    for c in floor:
                        mj.mj_contactForce(
                            m,
                            d,
                            int(np.flatnonzero(d.contact.efc_address == c.efc_address)[0]),
                            force,
                        )
                        impact = max(impact, float(force[0]))
    stands = d.xmat[1].reshape(3, 3)[2, 2] > 0.9 and d.qpos[2] > 0.8 * body.stand_m
    return {
        "feet m": best, "flight s": longest, "impact N": impact, "stands": float(stands),
        "rise mps": rise,
    }  # fmt: skip


HOP_LOW = np.array([-1.85, 0.3, -0.75, -1.0, -0.6, -0.4, -0.08, -0.08, 0.1, -1.5, -3.0])
HOP_HIGH = np.array([0.0, 2.4, 0.75, 1.0, 0.6, 1.4, 0.08, 0.08, 0.5, 1.5, 3.0])


def _score(args: tuple[dict[str, Any], np.ndarray, bool]) -> tuple[float, dict[str, float]]:
    robot, x, landed = args
    global _BODY
    if "_BODY" not in globals():
        _BODY = Body(robot)
    found = hop(_BODY, x)
    score = found["feet m"] + 0.01 * found["rise mps"]
    return score * (0.3 + 0.7 * found["stands"] if landed else 1.0), found


def highest_hop(
    robot: dict[str, Any], landed: bool, rounds: int = 40, each: int = 96, seed: int = 0
) -> tuple[np.ndarray, dict[str, float]]:
    """A search that keeps the best quarter of each round and draws the next around them. With
    `landed`, only hops after which it stands count."""
    from multiprocessing import Pool

    rng = np.random.default_rng(seed)
    mean, spread = (HOP_LOW + HOP_HIGH) / 2, (HOP_HIGH - HOP_LOW) / 4
    top: tuple[float, np.ndarray, dict[str, float]] = (-1.0, mean, {})
    with Pool(6) as pool:
        for _ in range(rounds):
            xs = np.clip(mean + spread * rng.standard_normal((each, len(mean))), HOP_LOW, HOP_HIGH)
            scores = pool.map(_score, [(robot, x, landed) for x in xs])
            order = np.argsort([-s for s, _ in scores])
            if scores[order[0]][0] > top[0]:
                top = (scores[order[0]][0], xs[order[0]], scores[order[0]][1])
            elite = xs[order[: each // 4]]
            mean = elite.mean(0)
            spread = 0.7 * spread + 0.3 * elite.std(0) + 0.002 * (HOP_HIGH - HOP_LOW)
    return top[1], top[2]


def main() -> None:
    robot = json.loads(Path(sys.argv[1]).read_text())
    what = sys.argv[2] if len(sys.argv) > 2 else "statics"
    np.set_printoptions(precision=2, suppress=True)
    if what == "statics":
        body = Body(robot)
        print(
            f"stands {body.stand_m:.3f} m, top {body.top_m:.3f} m, peaks {sorted(set(body.peak))}"
        )
        for name, rows in (("two feet", crouches(body)), ("left foot", one_leg(body, 400_000))):
            print(name)
            for row in rows:
                print(
                    json.dumps(
                        {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}
                    )
                )
    else:
        for landed in (False, True):
            x, found = highest_hop(robot, landed)
            print("lands and stands" if landed else "any landing", x, json.dumps(found))


if __name__ == "__main__":
    main()
