"""Needs the `warp` extra, but no graphics card."""

import re
from pathlib import Path

import pytest

pytest.importorskip("mujoco_warp")
pytest.importorskip("rsl_rl")

import warp as wp

from training.gpu.attended import Attendant
from training.gpu.train import train

HERE = Path(__file__).parent


def test_an_attendant_hears_of_a_practice_and_ends_it(tmp_path: Path, monkeypatch) -> None:
    class Ends(Attendant):
        steps, networks = 0, 0

        def now(self) -> float:
            return 1e9 if self.steps >= 6 else super().now()

        def stepped(self, env, log) -> None:
            assert "/level" in log
            self.steps += 1

        def saved(self, network: Path) -> None:
            assert network.exists()
            self.networks += 1

    config = (HERE.parent / "configs" / "any-move.toml").read_text()
    few = re.sub(r"(num_envs|steps_per_env) = \d+", r"\1 = 4", config)
    (tmp_path / "config.toml").write_text(few)
    monkeypatch.setenv("ROBOTS_SIM_DEVICE", "cpu")
    robot, ends = HERE / "data" / "four-legs.json", Ends()
    with wp.ScopedDevice("cpu"):
        train(tmp_path / "config.toml", robot, tmp_path / "run", 10, None, False, ends)
    assert ends.steps == 8, "it ends its round"
    assert ends.networks == 2
    assert (tmp_path / "run" / "model.pt").exists()
