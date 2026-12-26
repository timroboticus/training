"""What makes practice harder or easier, and the tables of the configs. No simulator."""

import math
import tomllib
from pathlib import Path

import pytest
import torch

from training.gpu.checks import Checks, weights
from training.gpu.curriculum import Draws, Level, Pace, StartBank
from training.gpu.preflight import Watch

CONFIGS = Path(__file__).parent.parent / "configs"


def run(level: Level, chance: float, episodes: int) -> None:
    """Episodes that go well by chance, one per robot at a time."""
    done = torch.ones(len(level.values), dtype=torch.bool)
    for _ in range(episodes):
        level.update(done, torch.rand(len(level.values)) < chance)


def test_a_level_climbs_while_it_goes_well_and_falls_when_not() -> None:
    torch.manual_seed(0)
    level = Level(100, torch.device("cpu"), Pace())
    run(level, 1.0, 20)
    assert (level.values == 1).all()
    run(level, 0.0, 30)
    assert (level.values == 0).all()


def test_a_level_settles_where_its_target_says() -> None:
    torch.manual_seed(0)
    level = Level(1000, torch.device("cpu"), Pace(up=0.02, target=0.7))
    # A robot that succeeds less often the harder it gets.
    for _ in range(3000):
        level.update(torch.ones(1000, dtype=torch.bool), torch.rand(1000) > level.values)
    assert abs(float(level.values.mean()) - 0.3) < 0.03
    assert abs(float(level.went_well) - 0.7) < 0.03


def test_only_ended_episodes_that_count_move_a_level() -> None:
    level = Level(4, torch.device("cpu"), Pace(start=(0.5, 0.5)))
    done = torch.tensor([True, True, False, True])
    counts = torch.tensor([True, True, True, False])
    level.update(done, torch.tensor([True, False, True, False]), counts)
    assert level.values.tolist() == pytest.approx([0.6, 0.45, 0.5, 0.5])


def test_a_level_begins_again_where_a_resumed_network_can_practise() -> None:
    level = Level(100, torch.device("cpu"), Pace(resumed=(0.6, 1.0)))
    assert level.values.max() <= 0.2
    level.resumed()
    assert level.values.min() >= 0.6
    still = Level(100, torch.device("cpu"), Pace(start=(0.0, 0.0)))
    still.resumed()
    assert (still.values == 0).all()


def test_at_the_top_a_level_goes_on_from_anywhere() -> None:
    torch.manual_seed(0)
    level = Level(100, torch.device("cpu"), Pace(start=(1.0, 1.0), redraw_at_top=True))
    run(level, 1.0, 1)
    assert level.values.max() < 1


def test_a_bank_moves_on_to_the_next_group_once_one_is_learned() -> None:
    torch.manual_seed(0)
    groups = [(name, {"x": torch.full((10,), float(i))}) for i, name in enumerate("abc")]
    bank = StartBank(groups, Draws())
    for _ in range(300):
        group, rows = bank.draw(64)
        assert (rows["x"] == group.float()).all()
        # The robot can do a, b half of the time and c never.
        learned = (group == 0) | ((group == 1) & (torch.rand(64) < 0.5))
        bank.learn(group, learned.float())
    assert bank.success[0] > 0.5 and bank.success[2] < 0.5
    drawn = torch.bincount(bank.draw(10000)[0], minlength=3) / 10000
    assert drawn[1] > drawn[0]
    assert (bank.draw(100, only="c")[0] == 2).all()
    log = bank.log("/from ")
    assert list(log) == ["/from a", "/from b", "/from c"]


def test_a_bank_knows_every_group_half_for_a_resumed_network() -> None:
    bank = StartBank([("a", {"x": torch.zeros(3)})], Draws(resumed=0.5))
    bank.resumed()
    assert bank.success.tolist() == [0.5]


def test_tables_that_name_nothing_are_refused() -> None:
    with pytest.raises(ValueError, match="fallen_degrees"):
        Checks().changed({"fallen_degrees": 30})
    with pytest.raises(ValueError, match="pace"):
        Pace().changed({"pace": 1.0})
    with pytest.raises(ValueError, match="speeed"):
        weights({"speed": 1.0}, {"speeed": 2.0})
    assert Pace().changed({"start": [0.1, 0.3]}).start == (0.1, 0.3)


def test_the_watch_says_which_paying_terms_never_fired() -> None:
    watch = Watch({"near": 1.0, "placed": 4.0, "torque": -0.1}, iterations=2)
    logs = [{"/reward near": torch.tensor(0.3), "/reward placed": torch.tensor(0.0)}]
    assert watch(logs) == []
    assert watch(logs) == ["placed"]
    assert watch(logs) == []


def test_every_table_of_a_config_names_what_its_practice_has() -> None:
    pytest.importorskip("mujoco_warp")
    pytest.importorskip("rsl_rl")
    from training.gpu.train import practice

    found = 0
    for file in CONFIGS.glob("*.toml"):
        config = tomllib.loads(file.read_text())
        if not isinstance(config.get("task"), str):
            continue
        _, task = practice(config["task"])
        weights(task.REWARD, config.get("reward"))
        if "checks" in config:
            task.CHECKS.changed(config["checks"])
        if "curriculum" in config:
            (getattr(task, "PACE", None) or task.DRAWS).changed(config["curriculum"])
        found += "reward" in config
    assert found


def test_a_task_of_ones_own() -> None:
    pytest.importorskip("rsl_rl")
    from training.gpu.train import practice

    module, task = practice("training.gpu.agility:Agility")
    assert (module.__name__, task.__name__) == ("training.gpu.agility", "Agility")
    with pytest.raises(ValueError, match="no task fly"):
        practice("fly")


def test_a_table_has_an_edge_and_a_thing_on_its_side_lies_lower() -> None:
    pytest.importorskip("rsl_rl")
    from training.gpu.whole import on_its_side, over_table

    table = torch.tensor([[1.0, 2.0, math.pi / 2, 0.4, 0.3, 0.2]])
    points = torch.tensor([[1.15, 2.0], [1.0, 2.1], [1.25, 2.0]])
    assert over_table(table, points).tolist() == [True, True, False]
    assert over_table(table, points, 0.1).tolist() == [False, True, False]
    half = torch.tensor([[0.03, 0.02, 0.04]])
    lain = on_its_side(torch.tensor([[0.0, 0.0, 0.44]]), torch.zeros(1), half)
    assert lain[0, 2] == pytest.approx(0.42)
    assert lain[0, 3:].norm() == pytest.approx(1.0)
