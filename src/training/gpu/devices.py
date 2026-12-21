"""Where robots are simulated, and where their network learns. `$ROBOTS_SIM_DEVICE` and
`$ROBOTS_NET_DEVICE` choose, such as `cpu`, `cuda` or `xpu`; otherwise the best there is."""

import os
from collections.abc import Callable
from typing import Any

import torch
import warp as wp
from robots_gym.capacity import gpu_share


def sim_device() -> str:
    """MuJoCo Warp runs on `cuda` or the processor. AMD's builds of Warp and PyTorch call their
    cards `cuda` too."""
    there = torch.cuda.is_available() and wp.is_cuda_available()
    chosen = os.environ.get("ROBOTS_SIM_DEVICE") or ("cuda" if there else "cpu")
    if chosen.partition(":")[0] not in ("cuda", "cpu"):
        raise SystemExit(f"MuJoCo Warp can't simulate on {chosen!r}, only on cuda or cpu")
    if chosen != "cpu" and not there:
        raise SystemExit("ROBOTS_SIM_DEVICE is cuda, but Warp and PyTorch don't both find a card")
    return chosen


def net_device() -> str:
    """Anything that PyTorch runs on. Apple's `mps` only if asked for."""
    if chosen := os.environ.get("ROBOTS_NET_DEVICE"):
        return chosen
    if sim_device() != "cpu":
        return sim_device()
    return "xpu" if torch.xpu.is_available() else "cpu"


def prepare() -> None:
    """Before a program trains: says where it runs, and sets PyTorch up for it."""
    sim, net = sim_device(), net_device()
    print(f"simulating on {sim}, learning on {net}")
    if sim == "cpu":
        print("MuJoCo Warp is very slow on the processor: good for trying things, not for training")
    if net.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True


def limit_memory() -> None:
    """Keeps to `$ROBOTS_GPU` of the card's memory, where PyTorch can."""
    if net_device().startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(gpu_share())


def beside_the_robots(mirrored: Callable[..., Any]) -> Callable[..., Any]:
    """`mirrored` of a task, for a network that learns on another device than the robots'."""

    def moved(env: Any, obs: Any, actions: Any) -> Any:
        home = next(v.device for v in (obs, actions) if v is not None)
        there = [None if v is None else v.to(env.device) for v in (obs, actions)]
        return tuple(None if v is None else v.to(home) for v in mirrored(env, *there))

    return moved
