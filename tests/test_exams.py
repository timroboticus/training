import json
import tomllib
from pathlib import Path

from robots_gym import RobotVectorEnv, WorldConfig
from robots_gym.scenarios import is_test
from torch.utils.tensorboard import SummaryWriter

from training.envs import episode_seeds
from training.exams import compare, likely_range
from training.humanoid import Record, write
from training.queue import Job, Peak, startable
from training.report import config_diff, terms

CONFIGS = Path(__file__).parents[1] / "configs" / "exams"


def test_wilson_range_on_known_values():
    low, high = likely_range(5, 10)
    assert round(low, 4) == 0.2366 and round(high, 4) == 0.7634
    low, high = likely_range(0, 10)
    assert abs(low) < 1e-12 and round(high, 4) == 0.2775
    assert likely_range(0, 0) == (0.0, 1.0)


def test_seeds_that_now_pass_and_no_longer_do():
    old = [
        {"kind": "back", "seed": 1, "outcome": "pass"},
        {"kind": "back", "seed": 2, "outcome": "fell"},
    ]
    new = [
        {"kind": "back", "seed": 1, "outcome": "fail"},
        {"kind": "back", "seed": 2, "outcome": "pass"},
    ]
    assert compare(old, new) == {"now passes": ["back 2"], "no longer passes": ["back 1"]}


def test_records_are_written_with_the_robots_hashes(tmp_path):
    robot = tmp_path / "robot.ron"
    robot.write_text("()")
    (tmp_path / "robot").mkdir()
    (tmp_path / "robot" / "walk.bin").write_bytes(b"net")
    path = write(
        tmp_path / "run", "walk", {"exam": "walk", "robot": robot}, [Record(3, "ahead", "pass")]
    )
    found = json.loads(path.read_text())
    assert found["records"] == [
        {"seed": 3, "kind": "ahead", "outcome": "pass", "time_s": None, "value": None}
    ]
    assert list(found["networks"]) == [str(tmp_path / "robot" / "walk.bin")]


def test_every_exam_config_names_an_exam():
    for path in CONFIGS.glob("*.toml"):
        config = tomllib.loads(path.read_text())
        assert {"exam", "practice", "scenario", "args", "metric"} <= config.keys(), path


def test_training_never_meets_the_evaluation_seeds():
    fixed = set(episode_seeds(200))
    assert all(is_test(s) for s in fixed)
    env = RobotVectorEnv(1, WorldConfig(), train_only=True)
    assert not any(env._next_seed(0) in fixed or is_test(env._next_seed(0)) for _ in range(5000))


def test_report_finds_terms_that_never_moved(tmp_path):
    for name, still in (("a", 1.0), ("b", 2.0)):
        run = tmp_path / name
        run.mkdir()
        (run / "config.toml").write_text(f"minutes = {still}\n[reward]\nup = 1\n")
        writer = SummaryWriter(str(run))
        for step in range(5):
            writer.add_scalar("/reward up", float(step), step)
            writer.add_scalar("/reward still", still, step)
            writer.add_scalar("/level", step / 4, step)
        writer.close()
    assert config_diff([tmp_path / "a", tmp_path / "b"]) == ["  minutes: 1.0 | 2.0"]
    lines, still = terms(tmp_path / "a")
    assert len(lines) == 3 and "last          4  best          4" in lines[2]
    assert still == ["/reward still (always 1)"]


def test_an_exam_starts_only_when_it_fits():
    jobs = [Job(Path("runs/a"), name, ()) for name in ("getup", "walk", "stairs")]
    peaks = {"getup": Peak(4000), "walk": Peak(3000)}
    assert startable(jobs, [], {}, 64_000, 8000) == jobs[:1]
    assert startable(jobs[1:], [(jobs[0], 100, 0)], {}, 64_000, 8000) == []
    assert startable(jobs[:2], [], peaks, 64_000, 8000) == jobs[:2]
    assert startable(jobs[:2], [], peaks, 6000, 8000) == jobs[:1]
    # A running exam that has not reached its peak yet keeps that room.
    assert startable(jobs[1:2], [(jobs[0], 1000, 0)], peaks, 6000, 8000) == []
    assert startable(jobs[1:2], [(jobs[0], 4000, 0)], peaks, 6000, 8000) == jobs[1:2]
    assert startable(jobs[:2], [], {k: Peak(1, 5000) for k in peaks}, 64_000, 8000) == jobs[:1]
    assert startable(jobs[:2], [], peaks, 64_000, 8000, at_most=1) == jobs[:1]
