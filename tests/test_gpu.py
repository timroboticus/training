"""Needs an NVIDIA card, the `warp` extra and the humanoid's files."""

import pytest
import torch

pytest.importorskip("mujoco_warp")
pytest.importorskip("rsl_rl")
if not torch.cuda.is_available():
    pytest.skip("needs an NVIDIA card", allow_module_level=True)

from robots_gym import HUMANOID, WorldConfig

from training.gpu import course, legs, roam, stairs
from training.gpu.robots import Robots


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
    robots.data.ctrl.assign(everything.cpu().numpy())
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
