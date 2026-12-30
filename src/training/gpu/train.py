"""Trains a network for a robot with joints on the graphics card, with rsl-rl's PPO."""

import argparse
import contextlib
import importlib
import json
import shutil
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from robots_gym import network
from robots_gym.capacity import gpu_share
from rsl_rl.runners import OnPolicyRunner

from training.gpu import curriculum, preflight
from training.gpu.attended import Attendant, attended
from training.gpu.auto import num_envs
from training.lab.registry import finish_run, record_run, study

RESUMED_RATE = 1e-4
UNFIRED_ITERATIONS = 200
"""After so many iterations, a practice in which a term that pays has never fired stops."""

TASKS = {
    "agility": "training.gpu.agility:Agility",
    "course": "training.gpu.course:Course",
    "duck": "training.gpu.duck:Duck",
    "getup": "training.gpu.getup:GetUp",
    "kneel": "training.gpu.kneel:Kneel",
    "legs": "training.gpu.legs:Legs",
    "move": "training.gpu.move:Move",
    "pick": "training.gpu.pick:Pick",
    "roam": "training.gpu.roam:Roam",
    "stairs": "training.gpu.stairs:Stairs",
    "table": "training.gpu.table:TablePick",
    "step": "training.gpu.step:Step",
    "whole": "training.gpu.whole:Whole",
}


def practice(task: str) -> tuple[Any, type]:
    """The module and class of a task: one of `TASKS`, or `package.module:Class` of your own."""
    if task not in TASKS and ":" not in task:
        raise ValueError(f"no task {task}: package.module:Class, or {', '.join(sorted(TASKS))}")
    path, _, name = TASKS.get(task, task).partition(":")
    # Runs from when these were beside the root's humanoid example name them so.
    if path.startswith("practice."):
        path = "training.gpu." + path
    module = importlib.import_module(path)
    return module, getattr(module, name)


def make_env(config: dict[str, Any], robot: dict[str, Any], **changes: Any) -> Any:
    """With the config's `[checks]`, `[reward]` and `[curriculum]` tables, where it has them."""
    tables = {k: config[k] for k in ("checks", "reward", "curriculum") if k in config}
    settings = {"num_envs": config["num_envs"], **config["env"], **tables, **changes}
    return practice(config["task"])[1](robot, **settings)


def runner_config(config: dict[str, Any]) -> dict[str, Any]:
    net = {"class_name": "MLPModel", "hidden_dims": config["net_arch"], "obs_normalization": True}
    noise = {"class_name": "GaussianDistribution", "init_std": config["init_std"]}
    noise["std_range"] = (0.05, config["init_std"])
    module, _ = practice(config["task"])
    symmetry = {
        "data_augmentation_func": f"{module.__name__}:mirrored",
        "use_data_augmentation": True,
    }
    if not hasattr(module, "mirrored"):
        symmetry = None
    return {
        "num_steps_per_env": config["steps_per_env"],
        "save_interval": 100,
        "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
        "actor": {**net, "distribution_cfg": noise},
        "critic": dict(net),
        "algorithm": {"class_name": "PPO", "symmetry_cfg": symmetry, **config["ppo"]},
    }


def save_network(policy: Any, file: Path) -> None:
    """In the format of `policy.bin` in robots-gym's bodies, with the scaling of the inputs in the
    first layer."""
    state = {k: v.detach().cpu().numpy() for k, v in policy.state_dict().items()}
    keys = [k for k in state if k.startswith("mlp") and k.endswith("weight")]
    layers = [(state[k], state[k.replace("weight", "bias")]) for k in keys]
    scale = state["obs_normalizer._std"][0] + policy.obs_normalizer.eps
    weights, biases = layers[0]
    layers[0] = (weights / scale, biases - weights @ (state["obs_normalizer._mean"][0] / scale))
    # Beside it first, then moved over it: a robot that runs the file never reads half of it.
    new = file.with_name(file.name + ".new")
    new.write_bytes(network.save(layers))
    new.replace(file)


def widened(saved: dict[str, Any], now: dict[str, Any]) -> dict[str, Any]:
    """A saved model for a network that has got more inputs since, at the end. It ignores them at
    first. A critic that sees other things starts anew."""
    for part in ("actor_state_dict", "critic_state_dict"):
        old, new = saved[part], now[part]
        if (
            part == "critic_state_dict"
            and old["mlp.0.weight"].shape[1] > new["mlp.0.weight"].shape[1]
        ):
            saved[part] = new
            continue
        for name in ("mlp.0.weight", *(f"obs_normalizer.{k}" for k in ("_mean", "_var", "_std"))):
            more = new[name].shape[1] - old[name].shape[1]
            filler = 0.0 if name.endswith(("weight", "mean")) else 1.0
            old[name] = torch.nn.functional.pad(old[name], (0, more), value=filler)
    saved["optimizer_state_dict"] = now["optimizer_state_dict"]
    return saved


def train(
    config_path: Path,
    robot_path: Path,
    run: Path,
    minutes: float | None,
    resume: Path | None,
    check: bool = True,
    attendant: Attendant | None = None,
    study: str | None = None,
    note: str | None = None,
) -> None:
    """`check` runs the preflight first."""
    attendant = attendant or Attendant()
    config = tomllib.loads(config_path.read_text())
    if run.exists():
        raise SystemExit(f"{run} already exists: pass another --name")
    robot = json.loads(robot_path.read_text())
    if check and preflight.run(config, robot):
        raise SystemExit("the preflight failed: see above, or pass --no-preflight")
    run.mkdir(parents=True)
    shutil.copy(config_path, run / "config.toml")
    record_run(run, config_path, resume, study, note)
    shutil.copy(robot_path, run / "robot.json")
    config["num_envs"] = num_envs(config, robot, run)
    env = attended(make_env(config, robot), attendant)
    settings = runner_config(config)
    if not getattr(env, "symmetric", True):
        settings["algorithm"]["symmetry_cfg"] = None
    runner = OnPolicyRunner(env, settings, str(run), device=str(env.device))
    critic_s = 30 if resume else 0
    if config.get("quiet_start") and not resume:
        last = [p for n, p in runner.alg.get_policy().named_parameters() if n.startswith("mlp")]
        for value in last[-2:]:
            value.data.mul_(0.01)
    if resume:
        loaded = torch.load(resume, weights_only=True, map_location=runner.device)
        saved = widened(loaded, runner.alg.save())
        torch.save(saved, run / "resumed.pt")
        runner.load(str(run / "resumed.pt"))
        policy: Any = runner.alg.get_policy()
        policy.distribution.std_param.data.fill_(config["init_std"])
        for value in policy.parameters():
            value.requires_grad_(False)
        curriculum.resumed(env)
    # Some actions can't bear as much noise as others.
    most = config["init_std"] * torch.tensor(getattr(env, "noise_shares", 1.0), device=env.device)
    card = gpu_share()
    if env.device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(card, env.device.index or 0)
    limit_s = 60 * (minutes or config["minutes"])
    began = rested = attendant.now()
    watch = preflight.Watch(env.weights, config.get("unfired_iterations", UNFIRED_ITERATIONS))

    class OutOfTime(Exception):
        pass

    why, rounds = "time", 0

    def after(runner: Any, iteration: int, *_: Any) -> None:
        nonlocal rested, why, rounds
        rounds += 1
        attendant.rest((attendant.now() - rested) * (1 / card - 1))
        rested = attendant.now()
        share = (rested - began) / limit_s
        # Beyond its limit the noise would get no gradient and never shrink again.
        spread = runner.alg.get_policy().distribution.std_param
        spread.data.copy_(torch.minimum(spread.data, most))
        # A network that came from elsewhere is kept until the critic knows what it is worth.
        learns = attendant.now() - began > critic_s
        for value in runner.alg.get_policy().parameters():
            if learns and not value.requires_grad:
                # A network that doesn't change drives the adaptive rate up to its limit, and the
                # first steps at that rate would wreck it.
                runner.alg.learning_rate = RESUMED_RATE
            value.requires_grad_(learns)
        # A practice may learn something of its own between rounds, such as a motion prior.
        if hasattr(env, "after_round"):
            for name, value in env.after_round().items():
                runner.logger.writer.add_scalar(name.lstrip("/"), value, iteration)
        if iteration % config.get("network_every", 50) == 0:
            save_network(runner.alg.get_policy(), run / "policy.bin")
            attendant.saved(run / "policy.bin")
        if unfired := watch(runner.logger.ep_extras):
            print(f"{run}: stops, as {', '.join(unfired)} never paid in {watch.iterations} rounds")
            why = f"never paid: {', '.join(unfired)}"
            raise OutOfTime
        # So many rounds are the same lesson on any computer, which so many minutes are not.
        if share >= 1 or rounds >= config.get("rounds", rounds + 1):
            raise OutOfTime

    runner.iteration_callbacks.append(after)
    try:
        with contextlib.suppress(OutOfTime):
            runner.learn(10**9, init_at_random_ep_len=True)
        runner.save(str(run / "model.pt"))
        save_network(runner.alg.get_policy(), run / "policy.bin")
        attendant.saved(run / "policy.bin")
    except BaseException as error:
        why = "interrupted" if isinstance(error, KeyboardInterrupt) else f"failed: {error}"
        raise
    finally:
        finish_run(run, why, rounds, rounds * env.num_envs * config["steps_per_env"])
    print(f"{run}: trained for {(attendant.now() - began) / 60:.0f} minutes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--robot", type=Path, required=True, help="from `python -m robots_gym.practice`"
    )
    parser.add_argument("--name", required=True, help="run folder under runs/")
    parser.add_argument("--minutes", type=float, help="instead of the config's")
    parser.add_argument("--resume", type=Path, help="a run's model.pt to go on from")
    parser.add_argument("--no-preflight", action="store_true", help="practice without the probes")
    parser.add_argument("--study", help="the question it helps to answer: studies/NAME.toml")
    parser.add_argument("--note", help="why this run, in a line, for its report")
    args = parser.parse_args()
    study(args.study)
    np.set_printoptions(precision=3, suppress=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    run = Path("runs") / args.name
    train(
        args.config,
        args.robot,
        run,
        args.minutes,
        args.resume,
        not args.no_preflight,
        study=args.study,
        note=args.note,
    )


if __name__ == "__main__":
    main()
