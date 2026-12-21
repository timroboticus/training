"""Teaches a network that has only the robot's own senses what the teacher of `stairs.py` does. The
network walks itself, and the teacher says what it would have done.

    python -m training.gpu.copy_stairs configs/humanoid-stairs.toml --robot JSON \\
        --teacher runs/x/policy.bin --name y
"""

import argparse
import json
import time
import tomllib
from pathlib import Path

import torch
from rsl_rl.modules import EmpiricalNormalization

from training.gpu.devices import prepare
from training.gpu.robots import Network, camera_rays
from training.gpu.stairs import MOST, Stairs, mirrored_senses
from training.gpu.train import make_env, save_network

WIDTH, HEIGHT, FOV_DEG = 32, 18, (87.0, 58.0)
NEAR_M, FAR_M = 0.3, 3.0
FRAMES = 5
PICTURES, AGO = 4, 12
"""It remembers what is at its feet by now, where it can't see: steps between its pictures."""
ROW = WIDTH * HEIGHT + 2
"""A picture, and how the head was turned then."""
ROLLOUT, EPOCHS, BATCHES = 24, 2, 8


class Student(torch.nn.Module):
    def __init__(self, inputs: int, hidden: list[int], outputs: int) -> None:
        super().__init__()
        widths = [inputs, *hidden, outputs]
        layers: list[torch.nn.Module] = []
        for a, b in zip(widths, widths[1:], strict=False):
            layers += [torch.nn.Linear(a, b), torch.nn.ELU()]
        self.mlp = torch.nn.Sequential(*layers[:-1])
        self.obs_normalizer = EmpiricalNormalization(inputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.obs_normalizer(x))


class Senses:
    """What the robot knows of the world. `walker.rs` in robots-gym builds the same row: the last
    moments, oldest first, and the pictures, newest first."""

    def __init__(self, env: Stairs) -> None:
        self.env = env
        n, device = env.num_envs, env.device
        self.rays = camera_rays(WIDTH, HEIGHT, FOV_DEG, device)
        self.pictures = torch.zeros(n, (PICTURES - 1) * AGO + 4, ROW, device=device)
        self.frames = self._row()[:, None].repeat(1, FRAMES, 1)
        self.look(torch.ones(n, dtype=torch.bool, device=device))

    def _row(self) -> torch.Tensor:
        row = self.env.seen.clone()
        joints = self.env.num_actions
        row[:, 9 + joints : 9 + 2 * joints] *= 0.05
        return row

    def picture(self) -> torch.Tensor:
        env = self.env
        depth = env.robots.sight(*env.robots.camera, self.rays)
        depth = depth * (1 + env.noise * 0.01 * depth * torch.randn_like(depth))
        near = torch.where((depth >= NEAR_M) & (depth <= FAR_M), 1 - depth / FAR_M, 0.0)
        head = env.robots.qpos[:, env.robots.head_q]
        return torch.cat([near, head + env.noise * 0.01 * torch.randn_like(head)], 1)

    def look(self, fresh: torch.Tensor) -> None:
        """After every step. Robots in `fresh` have just started."""
        new = self.picture()[:, None]
        kept = torch.cat([self.pictures[:, 1:], new], 1)
        self.pictures = torch.where(fresh[:, None, None], new, kept)
        row = self._row()[:, None]
        kept = torch.cat([self.frames[:, 1:], row], 1)
        self.frames = torch.where(fresh[:, None, None], row, kept)

    def all(self) -> torch.Tensor:
        n, device = self.env.num_envs, self.env.device
        late = torch.randint(1, 4, (n,), device=device)
        robots = torch.arange(n, device=device)
        seen = [self.pictures[robots, -late - i * AGO] for i in range(PICTURES)]
        return torch.cat([self.frames.flatten(1), *seen], 1)

    def mirrored(self, seen: torch.Tensor) -> torch.Tensor:
        frames, rows = seen.split([seen.shape[1] - PICTURES * ROW, PICTURES * ROW], 1)
        frames = mirrored_senses(self.env, frames.unflatten(1, (FRAMES, -1))).flatten(1)
        pictures, head = rows.unflatten(1, (PICTURES, ROW)).split([WIDTH * HEIGHT, 2], -1)
        pictures = pictures.unflatten(-1, (HEIGHT, WIDTH)).flip(-1).flatten(-2)
        head = head * torch.tensor([-1.0, 1], device=seen.device)
        return torch.cat([frames, torch.cat([pictures, head], -1).flatten(1)], 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--robot", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--name", required=True, help="run folder under runs/")
    parser.add_argument("--minutes", type=float, default=20)
    parser.add_argument("--resume", type=Path, help="a run's model.pt to go on from")
    args = parser.parse_args()
    prepare()
    config = tomllib.loads(args.config.read_text())
    run = Path("runs") / args.name
    run.mkdir(parents=True)
    env = make_env(config, json.loads(args.robot.read_text()), num_envs=2048)
    env.any_height = True
    teacher = Network(args.teacher, env.device)
    obs = env.get_observations()
    senses = Senses(env)
    r = env.robots
    student = Student(senses.all().shape[1], config["net_arch"], env.num_actions).to(env.device)
    if args.resume:
        student.load_state_dict(torch.load(args.resume, map_location=env.device))
    adam = torch.optim.Adam(student.mlp.parameters(), 1e-3)
    began, round_ = time.monotonic(), 0
    over = fell = 0.0
    while (share := (time.monotonic() - began) / (60 * args.minutes)) < 1:
        for group in adam.param_groups:
            group["lr"] = 1e-3 * (1 - 0.95 * share)
        seen, wanted = [], []
        # At first the teacher walks most of the robots.
        leads = 0.0 if args.resume else max(0.0, 1 - share / 0.15)
        led = torch.rand(env.num_envs, 1, device=env.device) < leads
        with torch.no_grad():
            for _ in range(ROLLOUT):
                right = env.total(teacher(obs["policy"]))
                mine = senses.all()
                if share < 0.2:
                    student.obs_normalizer.update(mine)
                seen.append(mine)
                wanted.append(right)
                chosen = torch.where(led, right, student(mine)).clamp(-MOST, MOST)
                obs, _, done, _ = env.act(chosen, torch.zeros_like(chosen))
                senses.look(done)
                over += float((env.over & ~led[:, 0]).sum())
                failed = (done & ~env.over) & ~env._flat & ~led[:, 0]
                fell += float(failed.sum())
        x, y = torch.cat(seen), torch.cat(wanted)
        total = torch.zeros((), device=env.device)
        for _ in range(EPOCHS):
            for pick in torch.randperm(len(x), device=env.device).chunk(BATCHES):
                a, b = x[pick], y[pick]
                flip = torch.rand(len(a), device=env.device) < 0.5
                a = torch.where(flip[:, None], senses.mirrored(a), a)
                b = torch.where(flip[:, None], b[:, r.mirror] * r.mirror_sign, b)
                loss = torch.nn.functional.smooth_l1_loss(student(a), b)
                adam.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.mlp.parameters(), 1.0)
                adam.step()
                total = loss.detach()
        round_ += 1
        if round_ % 25 == 0:
            rise = 100 * float(env.rise[~env._flat].mean())
            print(
                f"{100 * share:3.0f}%: error {float(total):.4f}, steps of {rise:.1f} cm, over in"
                f" {over / max(1, over + fell):.0%}",
                flush=True,
            )
            over = fell = 0.0
            save_network(student, run / "policy.bin")
            torch.save(student.state_dict(), run / "model.pt")
    save_network(student, run / "policy.bin")


if __name__ == "__main__":
    main()
