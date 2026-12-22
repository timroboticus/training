"""Needs an NVIDIA card, the `warp` extra and the humanoid's files."""

import math

import pytest
import torch

pytest.importorskip("mujoco_warp")
pytest.importorskip("rsl_rl")
if not torch.cuda.is_available():
    pytest.skip("needs an NVIDIA card", allow_module_level=True)

from robots_gym import HUMANOID, WorldConfig

from training.gpu import course, kneel, legs, preflight, roam, stairs, table
from training.gpu.robots import Robots, cast


@pytest.fixture(scope="module")
def with_hands() -> dict:
    try:
        world = WorldConfig(robot=HUMANOID, obstacles=0, picture_px=None, hands=True)
        return world.build().practice()
    except ValueError as error:
        pytest.skip(str(error))


def test_a_block_between_the_pads_counts_as_gripped(with_hands: dict) -> None:
    env = table.TablePick(with_hands, 4, spread=False)
    r = env.robots
    assert not env.gripped().any()
    # One hand's pads, and a cube a little wider than the gap between them, in the middle.
    pads = r.geom_pos[:, env._pads[0]]
    gap = (pads[:, 1] - pads[:, 0]).norm(dim=1)
    half = (gap / 2 + 0.002)[:, None].expand(4, 3)
    r.shape_things(torch.ones(4, dtype=torch.bool, device=r.device), half[:, None])
    q = r.thing_q[0]
    r.qpos[:, q : q + 3] = pads.mean(1)
    r.forward()
    assert env.gripped().all()


def test_the_preflight_finds_pads_that_are_elsewhere(with_hands: dict) -> None:
    env = table.TablePick(with_hands, 8, spread=False)
    assert preflight.check(env) == ([], [])
    hand = with_hands["roles"]["arms"][0]["hand"]
    wrong = {
        **with_hands,
        "roles": {**with_hands["roles"], "arms": [dict(a) for a in with_hands["roles"]["arms"]]},
    }
    wrong["roles"]["arms"][0]["hand"] = {
        **hand,
        "pads": [with_hands["roles"]["legs"][0]["foot"], hand["pads"][1]],
    }
    problems, _ = preflight.check(table.TablePick(wrong, 8, spread=False))
    assert any(p.startswith("grip ") for p in problems)


@pytest.fixture(scope="module")
def robot() -> dict:
    try:
        return WorldConfig(robot=HUMANOID, obstacles=0, picture_px=None).build().practice()
    except ValueError as error:
        pytest.skip(str(error))


def test_drives_pull_like_the_simulators(robot: dict) -> None:
    """A spring with a damper within the torque limit, then through the gears."""
    robots = Robots(robot, 64)
    qpos, qvel = robots.qpos.clone(), torch.zeros_like(robots.qvel)
    qpos[:, 2] = 5.0
    qpos[:, robots._q] = robots.start
    qvel[:, robots._v] = torch.randn(64, 22, device=robots.device)
    target = robots.start + 0.5 * torch.randn(64, 22, device=robots.device)
    robots.place(torch.ones(64, dtype=torch.bool, device=robots.device), qpos, qvel, target)
    everything = torch.cat([target, robots.head_start.repeat(64, 1)], 1)
    robots.physics.state("ctrl").copy_(everything)
    robots.forward()
    damping = torch.tensor([j["damping_nm_s_per_rad"] for j in robots.joints], device="cuda")
    gears = torch.tensor([j["gear_efficiency"] for j in robots.joints], device="cuda")
    pull = robots.stiffness * (target - robots.angles) - damping * robots.speeds
    expected = torch.minimum(torch.maximum(pull, -robots.limits), robots.limits) * gears
    assert torch.allclose(robots.torques, expected, atol=1e-3)


def test_a_mirrored_room_looks_mirrored(robot: dict) -> None:
    env = roam.Roam(robot, 16, spread=False)
    seen = env.get_observations()
    twice, _ = roam.mirrored(env, roam.mirrored(env, seen, None)[0][16:], None)
    assert torch.allclose(twice[16:]["policy"], seen["policy"])


def test_a_mirrored_course_looks_mirrored(robot: dict) -> None:
    env = course.Course(robot, 16, str(HUMANOID.with_suffix("") / "legs.bin"), spread=False)
    seen = env.get_observations()
    twice, _ = course.mirrored(env, course.mirrored(env, seen, None)[0][16:], None)
    assert torch.allclose(twice[16:]["policy"], seen["policy"])
    assert torch.allclose(twice[16:]["critic"], seen["critic"])


def test_a_mug_stands_out_from_the_floor(robot: dict) -> None:
    env = course.Course(robot, 2, str(HUMANOID.with_suffix("") / "legs.bin"), spread=False)
    env.noise = 0.0
    eye = torch.tensor([[0.0, 0, course.EYE_M]] * 2, device="cuda")
    down, up = math.sin(0.5), math.cos(0.5)
    turn = torch.tensor([[[1.0, 0, 0], [0, up, down], [0, -down, up]]] * 2, device="cuda")
    at = torch.tensor([[[0.0, 1.54, 0.05]], [[0, 9, 0.05]]], device="cuda")
    half = torch.full((2, 1, 3), 0.04, device="cuda")
    half[..., 2] = 0.05
    flat = torch.eye(3, device="cuda").expand(2, 1, 3, 3)
    depth = cast(eye, env._fine @ turn.transpose(1, 2), at, flat, half)
    tall = env._tallest(depth, torch.ones_like(depth, dtype=torch.bool), turn) * course.TALL_M
    assert 0.06 < tall[0].max() <= 0.1
    assert tall[1].abs().max() < 0.002


def test_mirrored_stairs_look_mirrored(robot: dict) -> None:
    strength = {j["motor"]: j["peak_torque_nm"] for j in robot["joints"]}
    env = stairs.Stairs(robot, 16, strength, spread=False)
    seen = env.get_observations()
    twice, _ = stairs.mirrored(env, stairs.mirrored(env, seen, None)[0][16:], None)
    assert torch.allclose(twice[16:]["critic"], seen["critic"])


def test_mirrored_legs_look_mirrored(robot: dict) -> None:
    env = legs.Legs(robot, 16, spread=False)
    seen = env.get_observations()
    twice, _ = legs.mirrored(env, legs.mirrored(env, seen, None)[0][16:], None)
    assert torch.allclose(twice[16:]["policy"], seen["policy"])
    assert torch.allclose(twice[16:]["critic"], seen["critic"])


def test_a_mirrored_kneel_looks_mirrored() -> None:
    try:
        world = WorldConfig(robot=HUMANOID, obstacles=0, picture_px=None, hands=True)
        robot = world.build().practice()
    except ValueError as error:
        pytest.skip(str(error))
    strength = {j["motor"]: j["peak_torque_nm"] for j in robot["joints"]}
    env = kneel.Kneel(robot, 16, strength, spread=False)
    assert env.robots.angles.shape[1] == 22
    seen = env.get_observations()
    twice, _ = kneel.mirrored(env, kneel.mirrored(env, seen, None)[0][16:], None)
    assert torch.allclose(twice[16:]["policy"], seen["policy"])
    assert torch.allclose(twice[16:]["critic"], seen["critic"])
