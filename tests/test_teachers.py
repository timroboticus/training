from pathlib import Path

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
