"""Trains a policy with PPO."""

import argparse
import json
import shutil
import time
from collections import Counter, deque
from importlib.metadata import version
from pathlib import Path

from robots_gym import RobotVectorEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import VecFrameStack, VecNormalize

from training.config import RunConfig
from training.envs import Sb3VecEnv, world_for_policy

RUNS = Path("runs")


class OutcomeLogger(BaseCallback):
    """Logs how the last 1000 episodes ended."""

    def __init__(self) -> None:
        super().__init__()
        self.outcomes: deque[str] = deque(maxlen=1000)

    def _on_step(self) -> bool:
        self.outcomes.extend(i["outcome"] for i in self.locals["infos"] if "outcome" in i)
        return True

    def _on_rollout_end(self) -> None:
        counts = Counter(self.outcomes)
        for name in ("success", "collision", "timeout", "tipped", "power_lost"):
            self.logger.record(f"outcome/{name}", counts[name] / max(1, len(self.outcomes)))


def train(config_path: Path, name: str | None = None, resume: bool = False) -> Path:
    run = RUNS / (name or f"{config_path.stem}-{time.strftime('%Y%m%d-%H%M%S')}")
    checkpoints = run / "checkpoints"
    if resume:
        config_path = run / "config.toml"
    elif run.exists():
        raise SystemExit(f"{run} already exists; pass --resume or another --name")
    config = RunConfig.load(config_path)
    world = world_for_policy(config)

    env = Sb3VecEnv(RobotVectorEnv(config.num_envs, world, config.make_task()), config.seed)
    stacked = VecFrameStack(env, config.frame_stack)
    if resume:
        latest = max(checkpoints.glob("ppo_*_steps.zip"), key=lambda p: int(p.stem.split("_")[1]))
        steps = latest.stem.split("_")[1]
        normalized = VecNormalize.load(
            str(checkpoints / f"ppo_vecnormalize_{steps}_steps.pkl"), stacked
        )
        model = PPO.load(latest, env=normalized, device=config.device)
        print(f"resuming from {latest}")
    else:
        checkpoints.mkdir(parents=True)
        shutil.copy(config_path, run / "config.toml")
        modules = ("robots-gym", "training", "stable-baselines3", "torch")
        details = {"macs": world.macs, "versions": {m: version(m) for m in modules}}
        (run / "run.json").write_text(json.dumps(details, indent=2) + "\n")
        # Observations are already scaled by the task; only rewards need it, for the critic.
        normalized = VecNormalize(stacked, norm_obs=False, gamma=config.ppo.get("gamma", 0.99))
        model = PPO(
            "MlpPolicy",
            normalized,
            policy_kwargs=config.policy,
            seed=config.seed,
            device=config.device,
            tensorboard_log=str(run / "tensorboard"),
            verbose=1,
            **config.ppo,
        )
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
    model.save(run / "model.zip")
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, nargs="?", default=Path("configs/goal.toml"))
    parser.add_argument("--name", help="run folder under runs/ (default: config name and time)")
    parser.add_argument("--resume", action="store_true", help="continue --name's last checkpoint")
    args = parser.parse_args()
    if args.resume and not args.name:
        parser.error("--resume needs --name")
    run = train(args.config, args.name, args.resume)
    print(f"done: evaluate with `task eval -- {run}`, watch with `task watch -- {run}`")


if __name__ == "__main__":
    main()
