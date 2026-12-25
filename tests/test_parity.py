"""A try that the exam recorded, replayed in the practice on plain MuJoCo. Needs the humanoid's
files. `data/whole-dump.json.gz` is the first decisions of `humanoid --dump`."""

import tomllib
from pathlib import Path

import pytest

pytest.importorskip("rsl_rl")

from robots_gym import HUMANOID, WorldConfig

from training.gpu.parity import Parity, Recording, compare

HERE = Path(__file__).parent


def test_the_practice_takes_a_recorded_try_and_says_where_it_parts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ROBOTS_PHYSICS", "mujoco")
    monkeypatch.setenv("ROBOTS_SIM_DEVICE", "cpu")
    try:
        world = WorldConfig(robot=HUMANOID, obstacles=0, picture_px=None, hands=True)
        robot = world.build().practice()
    except ValueError as error:
        pytest.skip(str(error))
    config = tomllib.loads((HERE.parent / "configs/humanoid-whole-sees.toml").read_text())
    recording = Recording(HERE / "data/whole-dump.json.gz")
    parity = Parity(recording, config, robot)
    # The same actions become the same joint targets in both.
    known = parity.known()
    assert (known["told"] - recording.targets)[~known["ended"]].abs().max() < 0.01
    text = compare(parity).text("parity")
    for part in ("TOP DIFFERENCES", "WHAT IT KNOWS", "ONE STEP", "OPEN LOOP"):
        assert part in text
