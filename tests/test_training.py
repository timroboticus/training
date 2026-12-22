import re
import shutil
from pathlib import Path

import pytest
from gymnasium import spaces
from robots_gym import ROVER_PI
from stable_baselines3.common.policies import ActorCriticPolicy

from training import train as train_module
from training.config import RunConfig
from training.cost import count_macs
from training.envs import world_for_policy
from training.evaluate import evaluate, evaluate_run
from training.generations import Plan, search
from training.policies import ScriptedDriver, TrainedPolicy

CONFIG = """
total_steps = 512
num_envs = 8
frame_stack = 2
device = "cpu"
[task]
time_limit_s = 2.0
[policy]
net_arch = [16]
[ppo]
n_steps = 32
batch_size = 64
n_epochs = 1
"""

TASK = """
import numpy as np
from robots_gym import StepResult, Task


class Wait(Task):
    def __init__(self, steps):
        self.steps = steps

    def bind(self, config, num_envs):
        self.observation_size = 1
        self.age = np.zeros(num_envs)

    def reset(self, signals, mask):
        self.age[mask] = 0

    def observe(self, signals):
        return signals["time_s"].astype(np.float32)

    def step(self, signals, actions):
        self.age += 1
        done = self.age >= self.steps
        return StepResult(np.ones(len(done), np.float32), done, done & False, {"waited": done})
"""


def test_counts_only_the_layers_that_decide() -> None:
    box = spaces.Box(-1, 1, (10,))
    policy = ActorCriticPolicy(box, spaces.Box(-1, 1, (2,)), lambda _: 0.0, net_arch=[32, 8])
    assert count_macs(policy) == 10 * 32 + 32 * 8 + 8 * 2


def test_check_finds_mistakes_without_training(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "tiny.toml"
    path.write_text(CONFIG + '[world]\nrobot = "ROVER_PI"\n')
    train_module.check(path)
    assert "ready to train" in capsys.readouterr().out

    pictures = '[task]\ntype = "robots_gym:FindTask"\n[world]\nrobot = "ROVER_CAM"\nmarker = true\n'
    for text, message in (
        (pictures, "pictures is not supported"),
        ('[world]\nrobot = "ROVER"\n', "built in are .*ROVER_CAM"),
    ):
        path.write_text(text)
        with pytest.raises(ValueError, match=message):
            train_module.check(path)


def test_failed_start_leaves_no_run_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_module, "RUNS", tmp_path / "runs")
    path = tmp_path / "tiny.toml"
    path.write_text(CONFIG + "no_such_setting = 1\n")
    with pytest.raises(TypeError, match="no_such_setting"):
        train_module.train(path, "broken")
    assert not (tmp_path / "runs" / "broken").exists()


def test_train_evaluate_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_module, "RUNS", tmp_path / "runs")
    path = tmp_path / "tiny.toml"
    path.write_text(CONFIG)
    run = train_module.train(path, "tiny")

    config = RunConfig.load(run / "config.toml")
    world = world_for_policy(config)
    for driver in (TrainedPolicy(run, config.frame_stack), ScriptedDriver()):
        result, parts = evaluate(driver, config, world, 8)
        endings = ("success", "collision", "tipped", "power_lost", "timeout")
        assert sum(result[k] for k in endings) == pytest.approx(1.0)
        assert parts[0].hours == result["hours_to_first_failure"]

    (run / "model.zip").unlink()
    train_module.train(path, "tiny", resume=True)
    assert (run / "model.zip").exists()


def test_run_folder_keeps_a_robot_with_one_range_sensor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train_module, "RUNS", tmp_path / "runs")
    mine = tmp_path / "mine"
    (mine / "my-parts" / "parts").mkdir(parents=True)
    robot = re.sub(r".*(left_sonar|right_sonar).*\n", "", ROVER_PI.read_text())
    (mine / "robot_1.ron").write_text(robot)
    (mine / "robot_1").mkdir()
    (mine / "robot_1" / "body.ron").write_text("()")
    world = (
        '[world]\n# robot = "old.ron"\nrobot = "robot_1.ron"  # mine\nparts_dirs = ["my-parts"]\n'
    )
    (mine / "tiny.toml").write_text(CONFIG + world)
    run = train_module.train(mine / "tiny.toml", "one")
    shutil.rmtree(mine)

    assert '# robot = "old.ron"\nrobot = "robot.ron"  # mine\n' in (run / "config.toml").read_text()
    assert (run / "robot" / "body.ron").exists()
    assert evaluate_run(run, episodes=4).keys() == {"trained"}
    assert (run / "evaluation.json").exists()


def test_custom_task_next_to_the_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_module, "RUNS", tmp_path / "runs")
    (tmp_path / "waiting.py").write_text(TASK)
    path = tmp_path / "tiny.toml"
    path.write_text(CONFIG.replace("time_limit_s = 2.0", 'type = "waiting:Wait"\nsteps = 5'))
    run = train_module.train(path, "wait")

    assert (run / "waiting.py").exists()
    result = evaluate_run(run, episodes=4)["trained"]
    assert result["waited"] == 1.0
    assert "median_seconds_to_goal" not in result


def test_breeds_designs_that_can_be_built(tmp_path: Path) -> None:
    plan = tmp_path / "plan.toml"
    plan.write_text("""
population = 3
generations = 1
episodes = 4
[task]
time_limit_s = 2.0
[choices.computer]
"no such part" = { "raspberry-pi-5" = "abacus" }
sunk = { "(-0.015, 0.010, 0.0155)" = "(-0.015, 0.0, 0.0155)" }
[choices.plate]
aluminium = { 'chassis_material: "abs"' = 'chassis_material: "aluminium-6061"' }
""")
    ranked = search(Plan.load(plan), tmp_path / "out")
    assert {result["design"] for result in ranked} <= {"original", "aluminium"}
    assert (tmp_path / "out" / "designs.json").exists()


def test_breeds_designs_from_typed_variants(tmp_path: Path) -> None:
    (tmp_path / "variants.ron").write_text("""(choices: [
        (name: "computer", options: [
            (name: "no such part", set: {"electronics.parts.pi.part": "abacus"}),
        ]),
        (name: "plate", options: [
            (name: "aluminium", set: {"base.chassis_material": "aluminium-6061"}),
        ]),
    ])""")
    plan = tmp_path / "plan.toml"
    plan.write_text("""
variants = "variants.ron"
population = 3
generations = 1
episodes = 4
[task]
time_limit_s = 2.0
""")
    loaded = Plan.load(plan)
    assert 'chassis_material: "aluminium-6061"' in loaded.robot((0, 1))
    ranked = search(loaded, tmp_path / "out")
    assert {result["design"] for result in ranked} <= {"original", "aluminium"}
