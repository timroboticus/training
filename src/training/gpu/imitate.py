"""Teaches a network that can already stand up from a crouch the movements that `search.py` found,
by copying replays that went well. Practice with `train.py --resume` then makes it reliable.

    python -m training.gpu.imitate configs/humanoid-getup.toml --robot JSON --model MODEL.pt OUT.pt
"""

import argparse
import json
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

from training.gpu.getup import ACTION_RAD, GetUp, feet_under, lying
from training.gpu.robots import DECISION_HZ
from training.gpu.train import make_env, runner_config

REST_S = 0.6
FINISH_S = 3.0


def replay(
    env: GetUp, policy: torch.nn.Module, movements: dict, on_back: bool
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """What the robots observed and aimed for, of those that ended up on their feet, and their
    share."""
    r, n = env.robots, env.num_envs
    everyone = torch.ones(n, dtype=torch.bool, device=env.device)
    r.place(everyone, lying(r, on_back), 0 * r.qvel, r.start.repeat(n, 1))
    r.forward()
    env._last.zero_()
    env._frames = env._row()[:, None].repeat(1, env._frames.shape[1], 1)

    aims = []
    for name in ["roll", "rise"] if on_back else ["rise"]:
        knots = torch.tensor(movements[name]["targets_rad"], device=env.device)
        steps = int(movements[name]["seconds"] * DECISION_HZ)
        for at in np.linspace(0, len(knots) - 1.001, steps):
            k, part = int(at), at % 1
            aims.append((knots[k] * (1 - part) + knots[k + 1] * part - r.start) / ACTION_RAD)
        if name == "roll":
            aims += [torch.zeros_like(r.start)] * int(REST_S * DECISION_HZ)

    seen, done = [], []
    squats = everyone
    observation = env.get_observations()
    for step in range(len(aims) + int(FINISH_S * DECISION_HZ)):
        if step == len(aims):
            squats = (feet_under(r, env._foot_up) > 0.6) & (r.qpos[:, 2] > 0.5 * env.stand_m)
        with torch.no_grad():
            action = aims[step].repeat(n, 1) if step < len(aims) else policy(observation)
        seen.append(observation["policy"].half())
        done.append(action.half())
        env.episode_length_buf.zero_()
        # A little off, so that it also sees how to go on from beside the path.
        observation, *_ = env.step(action + 0.05 * torch.randn_like(action))
    keep = squats & (r.qpos[:, 2] > 0.5 * env.stand_m)
    return torch.stack(seen)[:, keep], torch.stack(done)[:, keep], keep.float().mean().item()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--robot", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    config = tomllib.loads(args.config.read_text())
    movements = json.loads(Path(config["env"]["movements"]).read_text())
    env = make_env(config, json.loads(args.robot.read_text()), num_envs=2048)
    runner = OnPolicyRunner(env, runner_config(config), None, device=str(env.device))
    runner.load(str(args.model), map_location=runner.device)
    policy: Any = runner.alg.get_policy()

    seen, done = [], []
    for on_back in (True, False):
        observed, aimed, share = replay(env, policy, movements, on_back)
        print(f"from its {'back' if on_back else 'belly'}: {share:.0%} of the replays go well")
        seen.append(observed.flatten(0, 1))
        done.append(aimed.flatten(0, 1))
    # And what it can already do, so that it doesn't forget.
    env._restart(torch.ones(env.num_envs, dtype=torch.bool, device=env.device))
    with torch.no_grad():
        everything = torch.cat(
            [env._starts.rows["qpos"][env._starts.first[i] :][:512] for i in range(4)]
        )
        r = env.robots
        poses = everything[torch.arange(env.num_envs, device=env.device) % len(everything)]
        everyone = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        r.place(everyone, poses, 0 * r.qvel, poses[:, r._q].clone())
        observation = env.get_observations()
        for _ in range(4 * DECISION_HZ):
            action = policy(observation)
            seen.append(observation["policy"].half())
            done.append(action.half())
            env.episode_length_buf.zero_()
            observation, *_ = env.step(action + 0.3 * torch.randn_like(action))

    x, y = torch.cat(seen), torch.cat(done)
    adam = torch.optim.Adam(policy.mlp.parameters(), 1e-3)
    batch = 8192
    steps = args.epochs * (len(x) // batch)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(adam, steps)
    scale = policy.obs_normalizer
    total = torch.zeros((), device=env.device)
    for _ in range(steps):
        pick = torch.randint(len(x), (batch,), device=env.device)
        error = policy.mlp(scale(x[pick].float())) - y[pick].float()
        loss = error.square().mean()
        adam.zero_grad()
        loss.backward()
        adam.step()
        plan.step()
        total = loss.detach()
    print(f"copied {len(x)} moments, left with an error of {total.sqrt() * ACTION_RAD:.3f} rad")
    policy.distribution.std_param.data.fill_(config["init_std"])
    saved = torch.load(args.model, weights_only=True, map_location=runner.device)
    saved |= runner.alg.save()
    saved["optimizer_state_dict"]["state"] = {}
    torch.save(saved, args.out)


if __name__ == "__main__":
    main()
