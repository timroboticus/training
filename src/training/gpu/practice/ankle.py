"""The moment through the ankles' pitch joints, whose gear breaks in one blow above 16 N·m (a toe
that stubs an edge, a hard landing). For any practice on `Agility`: add `"ankle"` to its `REWARD`,
`ankle.probe(self)` to its probes, and call `cost` from `_judge` and `forget` from `_restart`."""

from typing import Any

import torch

from training.gpu import preflight

EASY_NM, BREAKS_NM = 12.0, 16.0
"""Costs from the first on; the gear breaks at the second. Walking takes 6 to 9."""


def moment(env: Any) -> torch.Tensor:
    """What the floor and the joint's stops turn each ankle with, which its gear has to hold: N·m
    for each robot and leg, read every 0.04 s: a shorter blow can be missed."""
    r = env.robots
    names = [j["name"] for j in r.joints]
    dofs = r._v[[names.index(n) for n in r.roles.bends(2)]]
    return r.physics.state("qfrc_constraint")[:, dofs].abs()


def cost(env: Any, fallen: torch.Tensor, log: dict) -> torch.Tensor:
    """N·m above what is easy, for each robot. Also logs the peaks of the episodes that end."""
    now = moment(env)
    if not hasattr(env, "ankle_peak"):
        env.ankle_peak = torch.zeros(env.num_envs, device=env.device)
    env.ankle_peak = torch.maximum(env.ankle_peak, now.amax(1))
    ends = fallen | (env.episode_length_buf >= env.max_episode_length) | env.success()
    if ends.any():
        log["/ankle peak N·m"] = env.ankle_peak[ends].mean()
        log["/ankle broke"] = (env.ankle_peak[ends] > BREAKS_NM).float().mean()
    return (now - EASY_NM).clamp(0, 20).sum(1)


def forget(env: Any, mask: torch.Tensor) -> None:
    if hasattr(env, "ankle_peak"):
        env.ankle_peak.masked_fill_(mask, 0.0)


def probe(env: Any) -> preflight.Probe:
    """Standing with both feet turned hard at the ankle, toes into the floor."""

    def stubbed() -> None:
        r = env.robots
        names = [j["name"] for j in r.joints]
        ankles = r._q[[names.index(n) for n in r.roles.bends(2)]]
        r.qpos[:, ankles] += 0.4
        r.forward()

    return stubbed
