"""Teaches a network that has only the robot's own senses what the teacher of `stairs.py` or
`agility.py` does. The network walks itself, and the teacher says what it would have done.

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

from training.gpu.batch import remembered
from training.gpu.contract import HUMANOID
from training.gpu.layout import Row, picture, signs
from training.gpu.robots import DECISION_HZ, Network, camera_rays
from training.gpu.stairs import MOST, Stairs, walk
from training.gpu.train import make_env, save_network

(WIDTH, HEIGHT), FOV_DEG = HUMANOID["depth_px"], (87.0, 58.0)
NEAR_M, FAR_M = 0.3, 3.0
FRAMES = HUMANOID["frames"]
PICTURES = HUMANOID["stairs_pictures"]
AGO = round(HUMANOID["stairs_ago_s"] * DECISION_HZ)
"""It remembers what is at its feet by now, where it can't see: steps between its pictures."""
ROW = WIDTH * HEIGHT + 2
"""A picture, and how the head was turned then."""
ROLLOUT, EPOCHS, BATCHES = 24, 2, 8


def newest(
    pictures: torch.Tensor, new: torch.Tensor, fresh: torch.Tensor, share: float
) -> torch.Tensor:
    """The camera's picture now: a new one in `share` of the steps, and else the last one again."""
    comes = fresh | (torch.rand_like(fresh, dtype=torch.float) < share)
    return torch.where(comes[:, None], new, pictures[:, -1])


def delayed(pictures: torch.Tensor, count: int) -> list[torch.Tensor]:
    """The pictures that a network gets, the newest first and then `AGO` steps apart: a picture is
    one to three steps old when the network decides."""
    robots = torch.arange(len(pictures), device=pictures.device)
    late = torch.randint(1, 4, robots.shape, device=pictures.device)
    return [pictures[robots, -late - i * AGO] for i in range(count)]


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

    def __init__(self, env: Stairs, picture_hz: float = DECISION_HZ) -> None:
        """`picture_hz`: how often the camera has a new picture, if not at every decision."""
        self.env, self.new = env, picture_hz / DECISION_HZ
        n, device = env.num_envs, env.device
        self.rays = camera_rays(WIDTH, HEIGHT, FOV_DEG, device)
        self.pictures = torch.zeros(n, (PICTURES - 1) * AGO + 4, ROW, device=device)
        self.frames = self._row()[:, None].repeat(1, FRAMES, 1)
        self.look(torch.ones(n, dtype=torch.bool, device=device))

    def _row(self) -> torch.Tensor:
        row = self.env.seen.clone()
        joints = self.env.num_actions
        row[:, 9 + joints : 9 + 2 * joints] *= HUMANOID["speed_scale"]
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
        new = self.picture()
        if self.new < 1:
            new = newest(self.pictures, new, fresh, self.new)
        self.pictures = remembered(self.pictures, new, fresh)
        self.frames = remembered(self.frames, self._row(), fresh)

    def all(self) -> torch.Tensor:
        return torch.cat([self.frames.flatten(1), *delayed(self.pictures, PICTURES)], 1)

    def mirrored(self, seen: torch.Tensor) -> torch.Tensor:
        r = self.env.robots
        taken = Row(
            ("picture", WIDTH * HEIGHT, picture(WIDTH)), ("head", 2, signs(r.device, -1, 1))
        )
        return Row(walk(r).times(FRAMES), taken.times(PICTURES, "pictures")).mirrored(seen)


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
    parser.add_argument(
        "--picture-hz", type=float, default=DECISION_HZ, help="new pictures a second, if fewer"
    )
    parser.add_argument("--robots", type=int, default=2048)
    parser.add_argument(
        "--led", type=float, default=0.15, help="share of the time until the student walks alone"
    )
    parser.add_argument("--rate", type=float, default=1e-3, help="learning rate at the start")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="passes over a round's moments")
    parser.add_argument("--batches", type=int, default=BATCHES, help="steps of learning in a pass")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    config = tomllib.loads(args.config.read_text())
    run = Path("runs") / args.name
    run.mkdir(parents=True)
    env = make_env(config, json.loads(args.robot.read_text()), num_envs=args.robots)
    env.any_height = True
    teacher = Network(args.teacher, env.device)
    obs = env.get_observations()
    senses = Senses(env, args.picture_hz)
    r = env.robots
    student = Student(senses.all().shape[1], config["net_arch"], env.num_actions).to(env.device)
    if args.resume:
        student.load_state_dict(torch.load(args.resume, map_location=env.device))
    adam = torch.optim.Adam(student.mlp.parameters(), 1e-3)
    began, round_ = time.monotonic(), 0
    over = fell = 0.0
    while (share := (time.monotonic() - began) / (60 * args.minutes)) < 1:
        for group in adam.param_groups:
            group["lr"] = args.rate * (1 - share) + 5e-5 * share
        seen, wanted, weights = [], [], []
        # At first the teacher walks most of the robots.
        leads = 0.0 if args.resume or not args.led else max(0.0, 1 - share / args.led)
        led = torch.rand(env.num_envs, 1, device=env.device) < leads
        with torch.no_grad():
            for _ in range(ROLLOUT):
                right = env.total(teacher(obs["policy"]))
                mine = senses.all()
                if share < 0.2:
                    student.obs_normalizer.update(mine)
                seen.append(mine)
                wanted.append(right)
                # A practice may say which moments matter more, as those before an edge.
                weights.append(env.matters() if hasattr(env, "matters") else led[:, 0] * 0 + 1)
                chosen = torch.where(led, right, student(mine)).clamp(-MOST, MOST)
                obs, _, done, _ = env.act(chosen, torch.zeros_like(chosen))
                senses.look(done)
                over += float((env.over & ~led[:, 0]).sum())
                failed = (done & ~env.over) & ~env._flat & ~led[:, 0]
                fell += float(failed.sum())
        x, y, w = torch.cat(seen), torch.cat(wanted), torch.cat(weights)
        total = torch.zeros((), device=env.device)
        for _ in range(args.epochs):
            for pick in torch.randperm(len(x), device=env.device).chunk(args.batches):
                a, b = x[pick], y[pick]
                flip = torch.rand(len(a), device=env.device) < 0.5
                a = torch.where(flip[:, None], senses.mirrored(a), a)
                b = torch.where(flip[:, None], b[:, r.mirror] * r.mirror_sign, b)
                off = torch.nn.functional.smooth_l1_loss(student(a), b, reduction="none").mean(1)
                loss = (off * w[pick]).sum() / w[pick].sum()
                adam.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.mlp.parameters(), 1.0)
                adam.step()
                total = loss.detach()
        round_ += 1
        if round_ % 25 == 0:
            print(
                f"{100 * share:3.0f}%: error {float(total):.4f}, {env.practises()}, over in"
                f" {over / max(1, over + fell):.0%}",
                flush=True,
            )
            over = fell = 0.0
            save_network(student, run / "policy.bin")
            torch.save(student.state_dict(), run / "model.pt")
    save_network(student, run / "policy.bin")


if __name__ == "__main__":
    main()
