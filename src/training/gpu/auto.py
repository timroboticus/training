"""`num_envs = "auto"`: as many robots as this computer simulates fastest, within its memory. It
measures, with random actions, a few seconds for each number it tries."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from robots_gym.capacity import gpu_share, probe

from training.gpu.bench import run_case
from training.gpu.physics import chosen

TRIED = (64, 256, 512, 1024, 2048, 4096, 8192, 16384)
MEMORY_SHARE = 0.8
BETTER = 1.05
"""How much more a number of robots must do in a second to be worth more memory."""


def simulator() -> str:
    """The one `physics.make` takes."""
    which, place = chosen()
    return "mujoco" if which == "mujoco" else f"warp:{place.type}"


def choose(
    config: dict[str, Any], robot: dict[str, Any], seconds: float = 3.0, limit_s: float = 300.0
) -> tuple[int, dict[str, Any]]:
    """The number of robots, and how it was found."""
    found, taken = probe(), simulator()
    measured: list[dict[str, Any]] = []
    case: dict[str, Any] = {"error": "nothing was tried"}
    for count in TRIED:
        if len(measured) >= 2:
            small, larger = measured[0], measured[1]
            share = (count - small["num_envs"]) / (larger["num_envs"] - small["num_envs"])
            ram = small["peak_ram_gb"] + share * (larger["peak_ram_gb"] - small["peak_ram_gb"])
            card = small["card_gb"] + share * (larger["card_gb"] - small["card_gb"])
            if ram > MEMORY_SHARE * found.ram_gb:
                break
            if taken == "warp:cuda" and card > MEMORY_SHARE * gpu_share() * found.card_gb:
                break
        case = run_case(config, robot, taken, count, seconds, limit_s)
        print(json.dumps(case), flush=True)
        if "error" in case:
            break
        measured.append(case)
        best = max(m["decisions_per_s"] for m in measured[:-1]) if len(measured) > 1 else 0
        if len(measured) > 2 and case["decisions_per_s"] < BETTER * best:
            break
    if not measured:
        raise SystemExit(f"num_envs = auto: not even {TRIED[0]} robots ran ({case['error']})")
    top = max(m["decisions_per_s"] for m in measured)
    choice = min(m["num_envs"] for m in measured if m["decisions_per_s"] * BETTER >= top)
    record = {"choice": choice, "simulator": taken, "probe": asdict(found)}
    return choice, {**record, "measured": measured}


def num_envs(config: dict[str, Any], robot: dict[str, Any], run: Path) -> int:
    """The config's `num_envs`; if it is `"auto"`, chosen here and written to `num_envs.json`."""
    if config["num_envs"] != "auto":
        return config["num_envs"]
    choice, found = choose(config, robot)
    (run / "num_envs.json").write_text(json.dumps(found, indent=1))
    print(f"num_envs = {choice}, of what {found['simulator']} does fastest here")
    return choice
