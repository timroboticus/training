import json
from pathlib import Path

import pytest

from training import teachers
from training.teachers import choose, sha


def run(folder: Path, name: str, model: bool = False) -> Path:
    made = folder / name
    made.mkdir()
    (made / "policy.bin").write_bytes(name.encode())
    if model:
        (made / "model.pt").touch()
    return made


def test_a_clearly_better_teacher_wins(tmp_path: Path) -> None:
    good, old = run(tmp_path, "good"), run(tmp_path, "old", model=True)
    assert choose([(0.9, good), (0.7, old)], sha(b"old"))[1] == good


def test_equal_ones_keep_the_published_then_what_trains_further(tmp_path: Path) -> None:
    best, old = run(tmp_path, "best"), run(tmp_path, "old")
    model = run(tmp_path, "model", model=True)
    equal = [(0.82, best), (0.81, model), (0.80, old)]
    assert choose(equal, sha(b"old"))[1] == old
    assert choose(equal, "")[1] == model


def test_a_named_run_is_published_and_a_student_beside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    runs = tmp_path / "runs"
    runs.mkdir()
    (tmp_path / "practice.toml").write_text('task = "whole"')
    for name in ("shines", "teaches", "student"):
        (run(runs, name, model=name != "teaches") / "config.toml").write_text('task = "whole"')
    (tmp_path / "configs").mkdir()
    teachers.SKILLS.write_text("""
        [skills.whole]
        says = "carries"
        config = "practice.toml"
        run = "teaches"
        [students.whole-26-student]
        says = "carries by its own senses"
        run = "student"
        went_well = 0.8
    """)
    scores = {"shines": 0.9, "teaches": 0.7, "student": 0.0}
    monkeypatch.setattr(teachers, "joints", lambda run: 26)
    monkeypatch.setattr(teachers, "today", lambda count: tmp_path)
    monkeypatch.setattr(teachers, "exam", lambda some, *_: [scores[r.name] for r in some])
    teachers.pick(runs, "v1.0.0", [])
    index = json.loads(teachers.INDEX.read_text())
    assert {title: it["run"] for title, it in index.items()} == {
        "whole-26": "teaches",
        "whole-26-further": "shines",
        "whole-26-student": "student",
    }
