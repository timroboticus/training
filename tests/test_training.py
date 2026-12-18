from pathlib import Path

import pytest
from gymnasium import spaces
from stable_baselines3.common.policies import ActorCriticPolicy

from training import train as train_module
from training.config import RunConfig
from training.cost import count_macs
from training.envs import world_for_policy
from training.evaluate import evaluate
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


def test_counts_only_the_layers_that_decide() -> None:
    box = spaces.Box(-1, 1, (10,))
    policy = ActorCriticPolicy(box, spaces.Box(-1, 1, (2,)), lambda _: 0.0, net_arch=[32, 8])
    assert count_macs(policy) == 10 * 32 + 32 * 8 + 8 * 2


def test_train_evaluate_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_module, "RUNS", tmp_path / "runs")
    path = tmp_path / "tiny.toml"
    path.write_text(CONFIG)
    run = train_module.train(path, "tiny")

    config = RunConfig.load(run / "config.toml")
    world = world_for_policy(config)
    for driver in (TrainedPolicy(run, config.frame_stack), ScriptedDriver()):
        result = evaluate(driver, config, world, 8)
        endings = ("success", "collision", "tipped", "power_lost", "timeout")
        assert sum(result[k] for k in endings) == pytest.approx(1.0)

    (run / "model.zip").unlink()
    train_module.train(path, "tiny", resume=True)
    assert (run / "model.zip").exists()
