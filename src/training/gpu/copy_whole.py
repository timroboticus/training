"""Teaches a network that has only the robot's own senses what the teacher of `whole.py` does. The
network moves the robot itself, and the teacher says what it would have done (DAgger).

    python -m training.gpu.copy_whole configs/humanoid-whole.toml --robot JSON \\
        --teacher runs/x/policy.bin --name y
"""

import argparse
import copy
import json
import tomllib
from pathlib import Path

import torch

from training.gpu.attended import Attendant, attended
from training.gpu.batch import remembered
from training.gpu.contract import HUMANOID, WHOLE
from training.gpu.copy_stairs import (
    AGO,
    FAR_M,
    FOV_DEG,
    HEIGHT,
    NEAR_M,
    WIDTH,
    Student,
    delayed,
    newest,
)
from training.gpu.layout import Row, picture
from training.gpu.robots import DECISION_HZ, Network, camera_rays
from training.gpu.train import make_env, save_network
from training.gpu.whole import FAR, MOST, STEP_RAD, WALK_RAD, Whole
from training.lab.registry import finish_run, record_run, study

FRAMES = WHOLE["whole_frames"]
PICTURES = WHOLE["whole_pictures"]
FINER = HUMANOID["finer"]
ROLLOUT = 24
FINE_M = 0.15
HIDDEN = [1024, 512, 256]
STEADY = 0.9995
GAMMA, LAMBDA = 0.99, 0.95


def rays(device: torch.device) -> torch.Tensor:
    """Those of the camera's small picture, then those of the middle of its finer one."""
    wide = camera_rays(WIDTH, HEIGHT, FOV_DEG, device)
    fine = camera_rays(FINER * WIDTH, FINER * HEIGHT, FOV_DEG, device)
    fine = fine.reshape(FINER * HEIGHT, FINER * WIDTH, 3)
    top, left = (FINER - 1) * HEIGHT // 2, (FINER - 1) * WIDTH // 2
    middle = fine[top : top + HEIGHT, left : left + WIDTH]
    return torch.cat([wide, middle.reshape(-1, 3)])


class Senses:
    """What the robot knows of the world, as `walker.rs` in robots-gym builds it for a whole-body
    network: the last moments, oldest first, then the pictures, newest first."""

    def __init__(self, env: Whole, picture_hz: float = 15.0) -> None:
        self.env, self.new = env, picture_hz / DECISION_HZ
        self.rays = rays(env.device)
        first = self.picture()[:, None]
        self.pictures = first.repeat(1, (PICTURES - 1) * AGO + 4, 1)
        self.frames = env.senses()[:, None].repeat(1, FRAMES, 1)

    def picture(self) -> torch.Tensor:
        env = self.env
        depth = env.robots.sight(*env.robots.camera, self.rays)
        depth = depth * (1 + env.noise * 0.01 * depth * torch.randn_like(depth))
        return torch.where((depth >= NEAR_M) & (depth <= FAR_M), 1 - depth / FAR_M, 0.0)

    def look(self, fresh: torch.Tensor) -> None:
        """After every step. Robots in `fresh` have just started."""
        new = newest(self.pictures, self.picture(), fresh, self.new)
        self.pictures = remembered(self.pictures, new, fresh)
        self.frames = remembered(self.frames, self.env.senses(), fresh)

    def all(self) -> torch.Tensor:
        return torch.cat([self.frames.flatten(1), *delayed(self.pictures, PICTURES)], 1)

    def mirrored(self, seen: torch.Tensor) -> torch.Tensor:
        taken = ("pictures", PICTURES * 2 * WIDTH * HEIGHT, picture(WIDTH))
        return Row(self.env.sensed().times(FRAMES), taken).mirrored(seen)


def keep(student: Student, steady: Student, run: Path) -> None:
    steady.obs_normalizer.load_state_dict(student.obs_normalizer.state_dict())
    save_network(student, run / "policy.bin")
    save_network(steady, run / "steady.bin")
    torch.save(student.state_dict(), run / "model.pt")


def main(attendant: Attendant | None = None, arguments: list[str] | None = None) -> None:
    """`arguments` are those of the command line, which is read without them."""
    attendant = attendant or Attendant()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--robot", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--name", required=True, help="run folder under runs/")
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument(
        "--follow", help="copy whichever teacher was written last, such as 'runs/whole-*'"
    )
    parser.add_argument("--resume", type=Path, help="a run's model.pt to go on from")
    parser.add_argument("--robots", type=int, default=2048)
    parser.add_argument(
        "--led", type=float, default=0.3, help="share of the time until the student moves alone"
    )
    parser.add_argument("--rate", type=float, default=1e-3, help="learning rate at the start")
    parser.add_argument("--epochs", type=int, default=4, help="passes over a round's moments")
    parser.add_argument("--legs", type=float, default=3.0, help="weight of the legs' error")
    parser.add_argument("--roam", type=float, default=0.0, help="least level of how far `far` is")
    parser.add_argument("--far", type=float, help="share of the tries that begin far away")
    parser.add_argument("--heard", action="store_true", help="the guide hears the student's legs")
    parser.add_argument("--gaze", action="store_true", help="carrying, the head looks at the mark")
    parser.add_argument("--batches", type=int, default=16, help="steps of learning in a pass")
    parser.add_argument(
        "--reward",
        type=float,
        default=0.0,
        help="besides copying, learn from the practice's reward (PPO), weighted so; 0 copies only",
    )
    parser.add_argument(
        "--spread", type=float, default=0.1, help="how far it tries off, in actions"
    )
    parser.add_argument("--warm", type=int, default=40, help="rounds before the reward counts")
    parser.add_argument(
        "--fine",
        type=float,
        default=1.0,
        help="weight of the few moments with a hand at the thing or the thing at its mark",
    )
    parser.add_argument("--study", help="the question it helps to answer: studies/NAME.toml")
    parser.add_argument("--note", help="why this run, in a line, for its report")
    args = parser.parse_args(arguments)
    study(args.study)
    torch.backends.cuda.matmul.allow_tf32 = True
    config = tomllib.loads(args.config.read_text())
    run = Path("runs") / args.name
    run.mkdir(parents=True)
    record_run(run, args.config, args.resume, args.study, args.note, args.teacher)
    robot = json.loads(args.robot.read_text())
    env = attended(make_env(config, robot, num_envs=args.robots), attendant)
    # The one that copies moves its own head, also where the one it copies had it moved for it.
    env.gazes = False
    env.led, env.absolute, env.roam = 0.0, True, args.roam
    env.heard = args.heard
    if args.far is not None:
        others = env._shares.sum() - env._shares[FAR]
        env._shares[FAR] = others * args.far / (1 - args.far)
    teacher, taught = Network(args.teacher, env.device), args.teacher.stat().st_mtime
    obs = env.get_observations()
    senses = Senses(env)
    mirror = env.observed.actions
    student = Student(senses.all().shape[1], HIDDEN, env.num_actions).to(env.device)
    if args.resume:
        student.load_state_dict(torch.load(args.resume, map_location=env.device))
    adam = torch.optim.Adam(student.mlp.parameters(), 1e-3)
    # Copying alone stops well short of its teacher: it loses a little at every stage of a try and
    # runs out of time. So it may also learn from the reward as the teacher did, by trying a little
    # off what it would do. The judge of how well a moment goes sees the practice's truth.
    judge = Student(obs["critic"].shape[1], [512, 256, 128], 1).to(env.device)
    judge_adam = torch.optim.Adam(judge.mlp.parameters(), 1e-3)
    # Its weights averaged over about the last 2000 steps of learning: one moment's weights differ
    # more from the next than the exam can bear.
    steady = copy.deepcopy(student)
    # The walk forgives the least: a leg's angle a little off, and it falls.
    heed = torch.ones(env.num_actions, device=env.device)
    heed[env._legs] = args.legs
    began, round_ = attendant.now(), 0
    logs: dict[str, float] = {}
    while (share := (attendant.now() - began) / (60 * args.minutes)) < 1:
        for group in adam.param_groups:
            group["lr"] = args.rate * (1 - share) + 5e-5 * share
        if args.follow:
            newest = max(Path().glob(f"{args.follow}/policy.bin"), key=lambda f: f.stat().st_mtime)
            if newest.stat().st_mtime > taught:
                teacher, taught = Network(newest, env.device), newest.stat().st_mtime
                print(f"the teacher is now {newest}", flush=True)
        seen, wanted, fine = [], [], []
        tried, known, paid, ended, means = [], [], [], [], []
        # At first the teacher moves most of the robots; some it always moves.
        leads = 0.1 if args.resume or not args.led else max(0.1, 1 - share / args.led)
        led = torch.rand(env.num_envs, 1, device=env.device) < leads
        with torch.no_grad():
            for _ in range(ROLLOUT):
                right = teacher(obs["policy"]).clamp(-MOST, MOST)
                if args.gaze:
                    right[:, env._head] = env.looks(right[:, env._head])
                mine = senses.all()
                thing = env._thing()[0]
                at_hand = (env._hands() - thing[:, None]).norm(dim=-1).amin(1) < FINE_M
                at_mark = (thing[:, :2] - env._mark[:, :2]).norm(dim=1) < FINE_M
                fine.append(1 + (args.fine - 1) * (at_hand | at_mark).float())
                if share < 0.2:
                    student.obs_normalizer.update(mine)
                seen.append(mine)
                mean = student(mine)
                off = args.spread * torch.randn_like(mean) if args.reward else 0.0
                chosen = torch.where(led, right, mean + off)
                if args.reward:
                    judge.obs_normalizer.update(obs["critic"])
                    worth = judge(obs["critic"])[:, 0]
                    known.append(obs["critic"])
                    means.append(mean)
                    tried.append(chosen)
                # The guide moves the legs of the robots that the teacher moves, and no others.
                env._led.copy_(led[:, 0])
                legs, start = env._legs, env.robots.start[env._legs]
                stood = env._told[:, legs] + STEP_RAD * right[:, legs]
                obs, reward, done, extras = env.step(chosen)
                if args.reward:
                    # A try that time ended would have gone on: what it was worth then still counts.
                    paid.append(reward + GAMMA * worth * extras["time_outs"])
                    ended.append(done.float())
                # The legs are learned as angles, the guide's where it goes and else where the
                # teacher's steps would bring them: the guide's angles do not fit through steps,
                # and the guide is not there when this one runs.
                goes = env.shown[1][:, None]
                right = right.clone()
                right[:, legs] = (torch.where(goes, env._wanted, stood) - start) / WALK_RAD
                wanted.append(right)
                senses.look(done)
                for name, value in extras["log"].items():
                    logs[name] = 0.98 * logs.get(name, float(value)) + 0.02 * float(value)
        x, y, counts = torch.cat(seen), torch.cat(wanted), torch.cat(fine)
        counts = counts / counts.mean()
        total = torch.zeros((), device=env.device)
        if args.reward:
            with torch.no_grad():
                worths = torch.stack([judge(k)[:, 0] for k in known])
                after, gain = (
                    judge(obs["critic"])[:, 0],
                    torch.zeros(env.num_envs, device=env.device),
                )
                gains = torch.zeros_like(worths)
                for t in reversed(range(ROLLOUT)):
                    goes_on = 1 - ended[t]
                    step = paid[t] + GAMMA * after * goes_on - worths[t]
                    gain = step + GAMMA * LAMBDA * goes_on * gain
                    gains[t], after = gain, worths[t]
                returns = (gains + worths).flatten()
                own = ~led[:, 0].repeat(ROLLOUT)
                gains = gains.flatten()
                gains = (gains - gains[own].mean()) / gains[own].std().clamp(min=1e-6)
                states, acts, before = torch.cat(known), torch.cat(tried), torch.cat(means)
            logs["paid a step"] = float(torch.stack(paid).mean())
        for _ in range(args.epochs):
            for pick in torch.randperm(len(x), device=env.device).chunk(args.batches):
                a, b = x[pick], y[pick]
                flip = torch.rand(len(a), device=env.device) < 0.5
                a = torch.where(flip[:, None], senses.mirrored(a), a)
                b = torch.where(flip[:, None], mirror(b), b)
                miss = torch.nn.functional.smooth_l1_loss(student(a), b, reduction="none")
                loss = copied = (miss * heed * counts[pick, None]).mean()
                if args.reward:
                    told = judge(states[pick])[:, 0]
                    judge_loss = torch.nn.functional.smooth_l1_loss(told, returns[pick])
                    judge_adam.zero_grad()
                    judge_loss.backward()
                    judge_adam.step()
                if args.reward and round_ >= args.warm:
                    # How much likelier what it tried has become, no further than a fifth (PPO).
                    was = ((acts[pick] - before[pick]) ** 2).sum(1)
                    now = ((acts[pick] - student(x[pick])) ** 2).sum(1)
                    ratio = torch.exp(((was - now) / (2 * args.spread**2)).clamp(-3, 3))
                    gained = torch.minimum(ratio * gains[pick], ratio.clamp(0.8, 1.2) * gains[pick])
                    mine_too = own[pick].float()
                    loss = loss - args.reward * (gained * mine_too).sum() / mine_too.sum().clamp(
                        min=1
                    )
                adam.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.mlp.parameters(), 1.0)
                adam.step()
                with torch.no_grad():
                    both = zip(steady.mlp.parameters(), student.mlp.parameters(), strict=True)
                    for kept, new in both:
                        kept.lerp_(new, 1 - STEADY)
                total = copied.detach()
        round_ += 1
        if round_ % 25 == 0:
            shown = {k: round(v, 3) for k, v in logs.items() if "reward" not in k}
            print(
                f"{100 * share:3.0f}%: error {float(total):.4f}, led {leads:.2f}, {shown}",
                flush=True,
            )
            keep(student, steady, run)
            attendant.saved(run / "steady.bin")
    keep(student, steady, run)
    attendant.saved(run / "steady.bin")
    finish_run(run, "time", round_, round_ * ROLLOUT * env.num_envs)


if __name__ == "__main__":
    main()
