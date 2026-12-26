"""Before practice (ADR 0042): every reward term and the success test of a practice must fire in a
state made for it. A few robots without spread are put in each state that a practice's `probes()`
makes, and step once. What is no term, such as a kind of start, a practice proves in `proofs()`.
`--audit` instead reports how big each term is and how often it fires, under random actions and
scripted ones.

python -m training.gpu.preflight configs/x.toml --robot ROBOT.json [--audit]
"""

import argparse
import json
import math
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

Probe = Callable[[], torch.Tensor | None]
"""Puts the robots in a state where a term must fire. Returns the actions for the step, if not
zeros."""
Proof = Callable[[], bool]
"""Puts the robots in a state, steps them if it must, and says whether what it is named for
happened: for what is no term of the reward, such as a kind of start or a way that a try ends."""
SUCCESS = "success"
COUNT = 8


def body(env: Any) -> Any:
    return env.arms if hasattr(env, "arms") and not hasattr(env, "robots") else env.robots


def everyone(env: Any) -> torch.Tensor:
    return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)


def fresh(env: Any) -> None:
    env._restart(everyone(env))
    body(env).forward()


def check(env: Any) -> tuple[list[str], list[str]]:
    """What doesn't fire, and the terms that have no probe."""
    probes: dict[str, Probe] = env.probes()
    weights = env.weights
    problems = [
        f"a probe for {t}, which isn't a term" for t in probes if t not in [*weights, SUCCESS]
    ]
    for name, probe in probes.items():
        if name in weights and not weights[name]:
            continue
        fresh(env)
        actions = probe()
        # What the practice works out as it observes, such as the walking policy's action.
        env.get_observations()
        if actions is None:
            actions = torch.zeros(env.num_envs, env.num_actions, device=env.device)
        if name == SUCCESS:
            body(env).forward()
            value = float(env.success().float().mean())
        else:
            _, reward, _, extras = env.step(actions)
            value = float(extras["log"][f"/reward {name}"])
            if not torch.isfinite(reward).all():
                problems.append(f"{name}: the reward isn't finite")
        # The log has NaN as 0 and infinity as the largest float.
        if value == 0 or not math.isfinite(value) or abs(value) > 1e30:
            problems.append(f"{name} doesn't fire where it must: {value}")
    proofs: dict[str, Proof] = env.proofs() if hasattr(env, "proofs") else {}
    for name, proof in proofs.items():
        fresh(env)
        if not proof():
            problems.append(f"{name} doesn't happen where it must")
    missing = [t for t, w in weights.items() if w and t not in probes]
    if SUCCESS not in probes:
        missing.append(SUCCESS)
    return problems, missing


def run(config: dict[str, Any], robot: dict[str, Any], count: int = COUNT) -> list[str]:
    """Prints what it finds, and returns what is wrong."""
    from training.gpu.train import make_env, practice

    small = getattr(practice(config["task"])[1], "PREFLIGHT", {})
    env = make_env(config, robot, num_envs=count, spread=False, **small)
    problems, missing = check(env)
    for problem in problems:
        print(f"preflight: {problem}")
    if missing:
        print(f"preflight: no probe for {', '.join(missing)}")
    if not problems:
        proofs = len(env.proofs()) if hasattr(env, "proofs") else 0
        print(
            f"preflight: {len(env.probes())} probes fire" + f", {proofs} proofs hold" * bool(proofs)
        )
    return problems


class Watch:
    """Says which terms that pay have never fired after `iterations` of practice."""

    def __init__(self, weights: dict[str, float], iterations: int) -> None:
        self.paying = [t for t, w in weights.items() if w > 0]
        self.iterations, self.seen = iterations, 0
        self.fired: dict[str, torch.Tensor] = {}

    def __call__(self, logs: list[dict[str, Any]]) -> list[str]:
        if not self.iterations or self.seen >= self.iterations:
            return []
        for log in logs:
            for term in self.paying:
                if (value := log.get(f"/reward {term}")) is not None:
                    value = torch.as_tensor(value).abs()
                    self.fired[term] = self.fired.get(term, 0) + value
        self.seen += 1
        if self.seen < self.iterations:
            return []
        return [t for t in self.paying if float(self.fired.get(t, 0.0)) == 0]


# States that many practices need.


def lie(r: Any) -> None:
    """On its back, a little above the floor."""
    r.qpos[:, 2] = 0.3
    turn = [math.cos(math.pi / 4), -math.sin(math.pi / 4), 0, 0]
    r.qpos[:, 3:7] = torch.tensor(turn, device=r.qpos.device)
    r.forward()


def tilt(r: Any, rad: float = 0.3) -> None:
    turn = [math.cos(rad / 2), math.sin(rad / 2), 0, 0]
    r.qpos[:, 3:7] = torch.tensor(turn, device=r.qpos.device)
    r.forward()


def spin(r: Any) -> None:
    r.qvel[:, 3:5] = 1.0


def lift(r: Any, m: float) -> None:
    r.qpos[:, 2] += m
    r.forward()


def ahead(r: Any, mps: float) -> None:
    """Moving the way it faces."""
    from training.gpu.robots import rotation

    front = torch.nn.functional.normalize(rotation(r.qpos[:, 3:7])[:, :2, 1], dim=1)
    r.qvel[:, :2] = mps * front


def at_limits(r: Any, q: torch.Tensor, low: torch.Tensor) -> None:
    """Every joint at its lower end."""
    r.qpos[:, q] = low
    r.forward()


def posed(
    r: Any, q: torch.Tensor, low: torch.Tensor, high: torch.Tensor, test: Callable, tries: int = 200
) -> None:
    """Random poses high above the floor until `test` holds for each robot, or as many as do."""
    found = torch.zeros(r.qpos.shape[0], dtype=torch.bool, device=r.qpos.device)
    lift(r, 1.0)
    for _ in range(tries):
        angles = low + (high - low) * torch.rand(len(found), len(q), device=found.device)
        r.qpos[:, q] = torch.where(found[:, None], r.qpos[:, q], angles)
        r.forward()
        found |= test()
        if found.all():
            break
    r.forward()


def boxed(r: Any, geom: torch.Tensor | int, half_m: float = 0.05) -> None:
    """Moves the first box of each robot onto one of its geoms."""
    at = r.geom_pos[:, r.boxes].clone()
    at[:, 0] = r.geom_pos[:, geom]
    half = r.box_half().clone()
    half[:, 0] = half_m
    quat = r.physics.state("geom_xquat")[:, r.boxes].clone()
    every = torch.ones(r.count, dtype=torch.bool, device=r.device)
    r.furnish(every, at, quat, half)
    r.forward()


def shaken(env: Any) -> Probe:
    return lambda: torch.randn(env.num_envs, env.num_actions, device=env.device)


def as_is() -> None:
    return None


def walking(env: Any) -> dict[str, Probe]:
    """For the terms of a robot with legs on a `Robots`."""
    r = env.robots
    q, low, high = r._q, r.low, r.high

    def apart() -> torch.Tensor:
        from training.gpu.robots import rotation

        feet = r.geom_pos[:, r.feet] - r.qpos[:, None, :3]
        place = torch.einsum("nfi,nij->nfj", feet, rotation(r.qpos[:, 3:7]))
        return (place[:, 0] - place[:, 1]).norm(dim=1)

    def narrow() -> torch.Tensor:
        """Feet near each other but not touching, and held there: the walking policy parts them."""
        from training.gpu.stairs import WALK_RAD

        near = 0.15
        posed(
            r, q, r.start - near, r.start + near,
            lambda: (apart() < 0.09) & (r.touches(boxes=False) == 0),
        )  # fmt: skip
        env.get_observations()
        return (r.angles - r.start) / WALK_RAD - env._base

    probes: dict[str, Probe] = {
        "upright": lambda: tilt(r),
        "wobble": lambda: spin(r),
        "jerk": shaken(env),
        "smooth": shaken(env),
        "torque": as_is,
        "speed": as_is,
        "limits": lambda: at_limits(r, q, low),
        "itself": lambda: posed(r, q, low, high, lambda: r.touches(boxes=False) > 0),
        "narrow": narrow,
        "arms": shaken(env),
    }
    return {term: probe for term, probe in probes.items() if term in env.weights}


# The audit.


def audit(config: dict[str, Any], robot: dict[str, Any], count: int, steps: int) -> None:
    """For each term, under random actions and scripted ones: its mean, its spread, and the share of
    steps and robots in which it isn't 0."""
    from training.gpu.train import make_env

    env = make_env(config, robot, num_envs=count)
    scripted = env.scripted() if hasattr(env, "scripted") else None
    policies: dict[str, Callable[[], torch.Tensor]] = {
        "random": lambda: (
            config["init_std"] * torch.randn(env.num_envs, env.num_actions, device=env.device)
        ),
        "scripted" if scripted else "zero actions": scripted
        or (lambda: torch.zeros(env.num_envs, env.num_actions, device=env.device)),
    }
    for name, policy in policies.items():
        fresh(env)
        sums: dict[str, list[float]] = {}
        for _ in range(steps):
            env.step(policy())
            for term, value in env.parts.items():
                v = torch.as_tensor(value, device=env.device).float().expand(env.num_envs)
                v = v.nan_to_num()
                total = sums.setdefault(term, [0.0, 0.0, 0.0])
                total[0] += float(v.sum())
                total[1] += float(v.square().sum())
                total[2] += float((v != 0).sum())
        n = steps * env.num_envs
        print(f"\n{name}, {count} robots for {steps} steps")
        print(f"{'term':<12} {'mean':>10} {'spread':>10} {'fires':>7}")
        for term, (total, square, fires) in sums.items():
            mean = total / n
            spread = math.sqrt(max(square / n - mean * mean, 0.0))
            print(f"{term:<12} {mean:>10.4f} {spread:>10.4f} {fires / n:>7.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--robot", type=Path, help="from `python -m robots_gym.practice`")
    parser.add_argument("--audit", action="store_true", help="instead of the probes")
    parser.add_argument("--count", type=int, help=f"robots: {COUNT}, or 64 for the audit")
    parser.add_argument("--steps", type=int, default=200, help="of the audit")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())
    robot = json.loads(
        (args.robot or Path("runs") / ROBOT.get(config["task"], "robot.json")).read_text()
    )
    np.set_printoptions(precision=3, suppress=True)
    if args.audit:
        audit(config, robot, args.count or 64, args.steps)
    elif run(config, robot, args.count or COUNT):
        raise SystemExit(1)


ROBOT = {
    "pick": "arm.json",
    "duck": "duck.json",
    "kneel": "robot-hands.json",
    "step": "robot-hands.json",
    "table": "robot-hands.json",
}
"""What `go-task` makes in runs/ for each task, if not robot.json."""


if __name__ == "__main__":
    main()
