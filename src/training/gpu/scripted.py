"""robots-gym's scripted rule with an arm in plain MuJoCo, on the processor: shows whether things
are held there as in our simulator, and makes states to begin practice from.

python -m training.gpu.scripted ROBOT.json [--tries 20]
"""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
from robots_gym import SO101, PickRule, WorldConfig

from training.gpu.arm import DECISION_HZ, SUBSTEPS, finger_geoms, host_model, ours, theirs

APART_M = 0.08
ASIDE_RAD = np.pi / 3


@dataclass
class Try:
    """What happened, and the states on the way: what the rule did, the state and the targets."""

    half_m: np.ndarray
    states: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=list)
    held: float = 0.0
    """Share of the time that both fingers touched the block while the rule carried it."""
    lifted_m: float = 0.0
    off_m: float = np.inf
    """From the goal at the end."""
    placed: bool = False


def somewhere(rng: np.random.Generator, near: float, far: float, height: float) -> np.ndarray:
    side, out = rng.uniform(-ASIDE_RAD, ASIDE_RAD), rng.uniform(near, far)
    return np.array([out * np.sin(side), height, -out * np.cos(side)])


def pick(robot: dict[str, Any], config: Any, seed: int, side_m: float = 0.04) -> Try:
    """One try. The rule gets the true place of the block while no finger touches it: what the
    camera sees isn't simulated."""
    rng = np.random.default_rng(seed)
    model = host_model(robot)
    half = np.full(3, side_m / 2)
    body = model.body("block").id
    geom = model.body_geomadr[body]
    share = side_m**3 / (8 * model.geom_size[geom].prod())
    model.body_mass[body] *= share
    model.body_inertia[body] *= share ** (5 / 3)
    model.geom_size[geom] = half
    model.geom_rbound[geom] = np.linalg.norm(half)
    model.geom_aabb[geom, 3:] = half
    data = mj.MjData(model)
    mj.mj_setConst(model, data)
    names = [j["name"] for j in robot["joints"]]
    q = [model.joint(n).qposadr[0] for n in names]
    b = model.jnt_qposadr[model.body_jntadr[body]]
    base = model.body("base").pos
    near, far = robot["reach_m"]
    at, goal = somewhere(rng, near, far, half[2]), np.zeros(3)
    while np.linalg.norm(goal - at) < APART_M or not goal.any():
        goal = somewhere(rng, near, far, half[2])
    turn = rng.uniform(-np.pi, np.pi)
    data.qpos[q] = data.ctrl[:] = [j["start_rad"] for j in robot["joints"]]
    data.qpos[b : b + 3] = base + theirs(at)
    data.qpos[b + 3 : b + 7] = [np.cos(turn / 2), 0, 0, np.sin(turn / 2)]
    seen, box = np.array([*at, 0.0]), np.array([np.cos(turn), -np.sin(turn), *[side_m] * 3])
    fingers = finger_geoms(model, robot["hand"]["fingers"])
    rule, result = PickRule(config), Try(half)
    touching = []
    for step in range(15 * DECISION_HZ):
        mj.mj_forward(model, data)
        angles = data.qpos[q].copy()
        pairs = [{*c.geom} for c in data.contact if c.dist < 0]
        touched = [any(geom in p and p & set(f) for p in pairs) for f in fingers]
        seen[3] += 1 / DECISION_HZ
        if not any(touched):
            x = data.xmat[body].reshape(3, 3)[:, 0]
            seen = np.array([*ours(data.qpos[b : b + 3] - base), 0.0])
            box[:2] = x[0], -x[1]
        signals = {
            "time_s": np.array([[step / DECISION_HZ]]),
            "joint_angles_rad": angles[None],
            "hand_m": np.array([config.arm_hand(angles)[0]]),
            "goal_m": goal[None],
            "thing_seen_m": seen[None],
            "thing_seen_box": box[None],
        }
        action = rule(signals, np.array([step == 0]))[0]
        doing = rule.steps()[0]
        data.ctrl[:] = config.arm_angles(action)
        result.states.append((doing, data.qpos.copy(), data.qvel.copy(), data.ctrl.copy()))
        mj.mj_step(model, data, SUBSTEPS)
        if doing in ("lift", "carry"):
            touching.append(all(touched))
            result.lifted_m = max(result.lifted_m, data.qpos[b + 2] - base[2] - half[2])
    end = ours(data.qpos[b : b + 3] - base)
    result.held = float(np.mean(touching)) if touching else 0.0
    result.off_m = float(np.linalg.norm((end - goal)[[0, 2]]))
    result.placed = result.off_m < 0.03 and abs(end[1] - half[2]) < 0.005
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", type=Path, help="from `python -m robots_gym.practice`")
    parser.add_argument("--tries", type=int, default=20)
    args = parser.parse_args()
    robot = json.loads(args.robot.read_text())
    config = WorldConfig(robot=SO101, thing="block").build()
    tries = [pick(robot, config, seed) for seed in range(args.tries)]
    print(f"placed {sum(t.placed for t in tries)} of {len(tries)}")
    print(f"off the goal: {1000 * np.median([t.off_m for t in tries]):.1f} mm in the middle")
    print(f"lifted: {100 * min(t.lifted_m for t in tries):.1f} cm at least")
    print(f"held by both fingers on the way: {100 * min(t.held for t in tries):.0f}% at least")


if __name__ == "__main__":
    main()
