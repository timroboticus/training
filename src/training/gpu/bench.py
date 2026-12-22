"""How fast each simulator runs the practices on this computer: decisions per second, the share
of the time in the simulator, and memory. Random actions, no learning. Each case runs alone in a
process of its own and is stopped at a time limit.

    python -m training.gpu.bench [--practices duck arm] [--envs 64 256] [--simulators mujoco]
"""

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
import tomllib
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from robots_gym import HUMANOID, OPEN_DUCK_MINI, SO101, WorldConfig
from robots_gym.capacity import probe

from training.gpu.physics import chosen

CONFIGS = Path(__file__).parents[3] / "configs"
PRACTICES = {
    "duck": ("duck-walk.toml", {"robot": OPEN_DUCK_MINI, "obstacles": 0, "picture_px": None}, {}),
    "arm": ("arm-pick.toml", {"robot": SO101, "thing": "block"}, {}),
    "humanoid": (
        "humanoid-roam.toml",
        {"robot": HUMANOID, "obstacles": 0, "picture_px": None},
        {"climber": ""},
    ),
}
SIMULATORS = {
    "mujoco": {"ROBOTS_PHYSICS": "mujoco", "ROBOTS_SIM_DEVICE": "cpu"},
    "warp:cpu": {"ROBOTS_PHYSICS": "warp", "ROBOTS_SIM_DEVICE": "cpu"},
    "warp:cuda": {"ROBOTS_PHYSICS": "warp", "ROBOTS_SIM_DEVICE": "cuda"},
}


def practice(name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The config of a practice, with what the bench can't have taken out, and its robot."""
    file, world, changes = PRACTICES[name]
    config = tomllib.loads((CONFIGS / file).read_text())
    config["env"] = {**config["env"], **changes}
    return config, json.loads(json.dumps(WorldConfig(**world).build().practice()))


def measure(config: dict[str, Any], robot: dict[str, Any], seconds: float) -> dict[str, Any]:
    """In this process."""
    from training.gpu.train import make_env

    card = chosen()[1].type == "cuda"
    free_before = torch.cuda.mem_get_info()[0] if card else 0
    began = time.perf_counter()
    env = make_env(config, robot)
    built_s = time.perf_counter() - began
    physics = next(v.physics for v in vars(env).values() if hasattr(v, "physics"))
    in_physics = [0.0]

    def timed(work: Any) -> Any:
        def run() -> None:
            start = time.perf_counter()
            work()
            if env.device.type == "cuda":
                torch.cuda.synchronize()
            in_physics[0] += time.perf_counter() - start

        return run

    physics.step, physics.forward = timed(physics.step), timed(physics.forward)
    shape = (env.num_envs, env.num_actions)
    for _ in range(3):
        env.step(2 * torch.rand(shape, device=env.device) - 1)
    in_physics[0], decisions, began = 0.0, 0, time.perf_counter()
    while (elapsed := time.perf_counter() - began) < seconds:
        env.step(2 * torch.rand(shape, device=env.device) - 1)
        decisions += 1
    return {
        "decisions_per_s": decisions * env.num_envs / elapsed,
        "physics_share": in_physics[0] / elapsed,
        "built_s": built_s,
        "peak_ram_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        "card_gb": max(0.0, free_before - torch.cuda.mem_get_info()[0]) / 1e9 if card else 0.0,
    }


def run_case(
    config: dict[str, Any],
    robot: dict[str, Any],
    simulator: str,
    num_envs: int,
    seconds: float,
    limit_s: float,
) -> dict[str, Any]:
    """`measure` in a process of its own, so that its memory is its own and it can be stopped."""
    case = {"simulator": simulator, "num_envs": num_envs}
    with tempfile.TemporaryDirectory() as folder:
        given = Path(folder) / "case.json"
        config = {**config, "num_envs": num_envs}
        given.write_text(json.dumps({"config": config, "robot": robot, "seconds": seconds}))
        command = [sys.executable, "-m", "training.gpu.bench", "--case", str(given)]
        environment = {**os.environ, **SIMULATORS[simulator]}
        try:
            done = subprocess.run(
                command, env=environment, capture_output=True, text=True, timeout=limit_s
            )
        except subprocess.TimeoutExpired:
            return {**case, "error": f"not done in {limit_s:.0f} s"}
    if done.returncode:
        lines = done.stderr.strip().splitlines() or ["no output"]
        return {**case, "error": lines[-1]}
    return {**case, **json.loads(done.stdout.strip().splitlines()[-1])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practices", nargs="+", default=list(PRACTICES))
    parser.add_argument("--simulators", nargs="+", default=None, help="default: all that can run")
    parser.add_argument("--envs", nargs="+", type=int, default=[64, 256, 1024, 4096])
    parser.add_argument("--seconds", type=float, default=5.0, help="measured, in each case")
    parser.add_argument("--limit", type=float, default=240.0, help="seconds a case may take")
    parser.add_argument("--case", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.case:
        given = json.loads(args.case.read_text())
        print(json.dumps(measure(given["config"], given["robot"], given["seconds"])))
        return
    found = probe()
    simulators = args.simulators or [
        s for s in SIMULATORS if s != "warp:cuda" or found.card == "nvidia"
    ]
    cases = []
    for name in args.practices:
        config, robot = practice(name)
        for simulator in simulators:
            # A simulator too slow for fewer robots is too slow for more.
            for num_envs in sorted(args.envs):
                case = {"practice": name}
                case |= run_case(config, robot, simulator, num_envs, args.seconds, args.limit)
                cases.append(case)
                print(json.dumps(case), flush=True)
                if "error" in case:
                    break
    out = Path("runs/bench") / f"{time.strftime('%Y-%m-%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"probe": asdict(found), "cases": cases}, indent=1))
    print(f"{out}")


if __name__ == "__main__":
    main()
