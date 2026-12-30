"""Searches for movements that get a robot up, without any network: it tries thousands of random
ones and goes on from the best. This shows whether the motors are strong enough at all, and gives
`getup.py` moments to practise from.

    python -m training.gpu.search configs/humanoid-getup.toml --robot JSON OUT.json
"""

import argparse
import json
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from training.gpu.getup import feet_under, lying, standing
from training.gpu.robots import DECISION_HZ, Robots, body_joints
from training.gpu.spread import ROBOTS

BEST = 32


class Search:
    """Tries movements that start lying still. A movement is a row of joint angles to aim for,
    evenly spread over its time."""

    def __init__(self, robots: Robots, tries: int, symmetric: bool) -> None:
        self.robots = r = robots
        self.tries, self.crowds = tries, r.count // tries
        self.stand_m, self.foot_up = standing(r)
        names = [j["name"] for j in r.joints]
        right = {other for _, other in r.roles.mirrors}
        free = [i for i, n in enumerate(names) if not symmetric or n not in right]
        self._free = free
        where = {joint: k for k, joint in enumerate(free)}
        self._source = [where.get(i, where.get(r.mirror[i], 0)) for i in range(len(names))]
        signs = [1.0 if i in where else float(r.mirror_sign[i]) for i in range(len(names))]
        self._sign = torch.tensor(signs, device=r.device)

    def whole(self, knots: torch.Tensor) -> torch.Tensor:
        """All joints, with the right side as the mirror image of the left if it is symmetric."""
        return knots[..., self._source] * self._sign

    def run(
        self,
        on_back: bool,
        seconds: float,
        knots: int,
        rounds: int,
        worth: Callable[["Search"], torch.Tensor],
        late: Callable[["Search"], torch.Tensor],
    ) -> tuple[torch.Tensor, float]:
        r, n, device = self.robots, self.robots.count, self.robots.device
        crowd = torch.arange(n, device=device) // self.tries
        steps = int(seconds * DECISION_HZ)
        everyone = torch.ones(n, dtype=torch.bool, device=device)
        begin = lying(r, on_back)
        reach = r.limits / r.stiffness
        low, high = (r.low - reach)[self._free], (r.high + reach)[self._free]
        mean = r.start[self._free].repeat(self.crowds, knots, 1)
        spread = torch.full_like(mean, 0.7)
        top = mean.clone()
        top_score = torch.full((self.crowds,), -1e9, device=device)
        at = torch.linspace(0, knots - 1.001, steps)
        for round_ in range(rounds):
            tried = mean[crowd] + spread[crowd] * torch.randn(n, *mean.shape[1:], device=device)
            tried[:: self.tries], tried[1 :: self.tries] = mean, top
            tried = torch.minimum(torch.maximum(tried, low), high)
            r.place(everyone, begin, 0 * r.qvel, r.start.repeat(n, 1))
            score = torch.zeros(n, device=device)
            for step, moment in enumerate(at.tolist()):
                k, part = int(moment), moment % 1
                aim = tried[:, k] * (1 - part) + tried[:, k + 1] * part
                r.target.copy_(self.whole(aim))
                r.step()
                r.forward()
                score += worth(self) * (0.3 + (step / steps) ** 2) / steps
            score = (score + late(self)).nan_to_num(-1e9)
            for i in range(self.crowds):
                own = slice(i * self.tries, (i + 1) * self.tries)
                scores, which = score[own].topk(BEST)
                good = tried[own][which]
                mean[i] = 0.2 * mean[i] + 0.8 * good.mean(0)
                spread[i] = (0.3 * spread[i] + 0.7 * good.std(0)).clamp(min=0.06)
                if scores[0] > top_score[i]:
                    top_score[i], top[i] = scores[0], good[0]
            if round_ % 10 == 9:
                print(f"  round {round_ + 1}: best {top_score.max():.2f}", flush=True)
        winner = int(top_score.argmax())
        return self.whole(top[winner]), float(top_score[winner])


def getting_up(search: Search) -> torch.Tensor:
    r = search.robots
    hips = (r.qpos[:, 2] / search.stand_m).clamp(0, 1.02)
    up, under = r.up[:, 2], feet_under(r, search.foot_up)
    off = (r.angles - r.start).square().mean(1)
    stance = hips.square() * under * torch.exp(-off / 0.1) * up.clamp(0, 1)
    return 0.3 * up + 0.6 * under + 1.5 * hips * (0.2 + 0.8 * under) + 2 * stance


def onto_belly(search: Search) -> torch.Tensor:
    return -2 * search.robots.up[:, 0]


def calmly_on_belly(search: Search) -> torch.Tensor:
    r = search.robots
    off = (r.angles - r.start).square().mean(1)
    return -r.up[:, 0] - 0.05 * r.qvel[:, :6].norm(dim=1) - off


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--robot", type=Path, required=True)
    args = parser.parse_args()
    robot = json.loads(args.robot.read_text())
    strength = tomllib.loads(args.config.read_text())["env"]["torque_limits_nm"]
    body = body_joints(robot)
    limits = [strength[j["motor"]] for j in body]
    # They all differ, so that what wins doesn't depend on one robot.
    robots = Robots(robot, 4096, limits, ROBOTS)
    found: dict[str, Any] = {"joints": [j["name"] for j in body]}
    print("From its belly onto its feet:")
    up, _ = Search(robots, 512, symmetric=True).run(False, 5.0, 13, 60, getting_up, getting_up)
    print("From its back onto its belly:")
    roll, _ = Search(robots, 1024, symmetric=False).run(
        True, 2.4, 7, 30, onto_belly, calmly_on_belly
    )
    for name, seconds, knots in (("rise", 5.0, up), ("roll", 2.4, roll)):
        targets = [[round(v, 3) for v in row] for row in knots.tolist()]
        found[name] = {"seconds": seconds, "targets_rad": targets}
    args.out.write_text(json.dumps(found))


if __name__ == "__main__":
    main()
