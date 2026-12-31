"""Trains a policy with PPO."""

import argparse
import json
import shutil
import tempfile
import time
from collections import Counter, deque
from importlib.metadata import version
from pathlib import Path

import numpy as np
from robots_gym import RobotVectorEnv, WorldConfig
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import VecFrameStack, VecNormalize

from training.config import RunConfig, copy_inputs
from training.envs import Sb3VecEnv, world_for_policy
from training.lab.registry import finish_run, record_run, study

RUNS = Path("runs")


class OutcomeLogger(BaseCallback):
    """Logs how the last 1000 episodes ended."""

    def __init__(self) -> None:
        super().__init__()
        self.outcomes: deque[str] = deque(maxlen=1000)
        self.names: set[str] = set()

    def _on_step(self) -> bool:
        self.outcomes.extend(i["outcome"] for i in self.locals["infos"] if "outcome" in i)
        return True

    def _on_rollout_end(self) -> None:
        counts = Counter(self.outcomes)
        self.names |= counts.keys()
        for name in sorted(self.names):
            self.logger.record(f"outcome/{name}", counts[name] / len(self.outcomes))


def new_model(config_path: Path, run: Path) -> tuple[PPO, RunConfig, WorldConfig]:
    """Everything that comes before training, in a new folder `run`."""
    config = RunConfig.load(config_path)
    world = world_for_policy(config)
    copy_inputs(config_path, run)
    modules = ("robots-gym", "training", "stable-baselines3", "torch")
    details = {"macs": world.macs, "versions": {m: version(m) for m in modules}}
    (run / "run.json").write_text(json.dumps(details, indent=2) + "\n")
    # Observations are already scaled by the task; only rewards need it, for the critic.
    env = VecNormalize(make_env(config, world), norm_obs=False, gamma=config.ppo.get("gamma", 0.99))
    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs=config.policy,
        seed=config.seed,
        device=config.device,
        tensorboard_log=str(run / "tensorboard"),
        verbose=1,
        **config.ppo,
    )
    return model, config, world


def make_env(config: RunConfig, world: WorldConfig) -> VecFrameStack:
    env = Sb3VecEnv(
        RobotVectorEnv(config.num_envs, world, config.make_task(), train_only=True), config.seed
    )
    return VecFrameStack(env, config.frame_stack)


def check(config_path: Path) -> None:
    """Loads everything and takes one step with the untrained policy, without training."""
    with tempfile.TemporaryDirectory() as folder:
        model, _, world = new_model(config_path, Path(folder) / "run")
        env = model.get_env()
        assert env is not None
        observations = env.reset()
        assert isinstance(observations, np.ndarray)
        env.step(model.predict(observations)[0])
    print(
        f"{config_path} is ready to train: {env.num_envs} robots, "
        f"{observations.shape[1]} numbers in, {world.macs:.0f} MACs per decision"
    )


def train(
    config_path: Path,
    name: str | None = None,
    resume: bool = False,
    study: str | None = None,
    note: str | None = None,
) -> Path:
    run = RUNS / (name or f"{config_path.stem}-{time.strftime('%Y%m%d-%H%M%S')}")
    checkpoints = run / "checkpoints"
    if not resume and run.exists():
        raise SystemExit(f"{run} already exists; pass --resume or another --name")
    try:
        if resume:
            config = RunConfig.load(run / "config.toml")
            world = world_for_policy(config)
            latest = max(
                checkpoints.glob("ppo_*_steps.zip"), key=lambda p: int(p.stem.split("_")[1])
            )
            steps = latest.stem.split("_")[1]
            normalized = VecNormalize.load(
                str(checkpoints / f"ppo_vecnormalize_{steps}_steps.pkl"), make_env(config, world)
            )
            model = PPO.load(latest, env=normalized, device=config.device)
            print(f"resuming from {latest}")
        else:
            model, config, world = new_model(config_path, run)
            record_run(run, config_path, study=study, note=note)
        print(f"{run}: {world.macs:.0f} MACs per decision, training on {model.device}")

        every = max(1, config.total_steps // 10 // config.num_envs)
        save = CheckpointCallback(every, str(checkpoints), "ppo", save_vecnormalize=True)
        model.learn(
            config.total_steps - model.num_timesteps,
            callback=[save, OutcomeLogger()],
            log_interval=10,
            tb_log_name="ppo",
            reset_num_timesteps=not resume,
        )
    except BaseException:
        # Nothing to resume from, and the folder would be in the way of the next try.
        if not resume and not any(checkpoints.glob("*.zip")):
            shutil.rmtree(run, ignore_errors=True)
        raise
    model.save(run / "model.zip")
    finish_run(run, "time", steps=model.num_timesteps)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, nargs="?", default=Path("configs/goal.toml"))
    parser.add_argument("--name", help="run folder under runs/ (default: config name and time)")
    parser.add_argument("--resume", action="store_true", help="continue --name's last checkpoint")
    parser.add_argument("--check", action="store_true", help="load everything, but don't train")
    parser.add_argument("--study", help="the question it helps to answer: studies/NAME.toml")
    parser.add_argument("--note", help="why this run, in a line, for its report")
    args = parser.parse_args()
    study(args.study)
    if args.check:
        check(args.config)
        return
    if args.resume and not args.name:
        parser.error("--resume needs --name")
    run = train(args.config, args.name, args.resume, args.study, args.note)
    print(f"done: evaluate with `go-task eval -- {run}`, watch with `go-task watch -- {run}`")


if __name__ == "__main__":
    main()
