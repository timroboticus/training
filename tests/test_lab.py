import json
import os
import sys
from pathlib import Path

import pytest
from PIL import Image

from training.lab import clips, exam
from training.lab.exam import Settings
from training.lab.registry import Lab, record_run, runs
from training.lab.watch import alarms, watch

# Stands in for the Rust exam: the first tries pass, as many as the network's file says.
FAKE = """
import json, sys
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
first, end = map(int, a["--seeds"].split(".."))
passes = int(open(a["--network"].split(":")[1]).read())
tries = [
    {"seed": s, "passed": s - first < passes, "gripped": True, "lifted": True, "dropped": True,
     "fell": False, "broken": [], "story": [[1.0, "grips it"]],
     "verdict": "placed" if s - first < passes else "let go 0.20 m from the mark"}
    for s in range(first, end)
]
json.dump({"tries": tries}, open(a["--exam"], "w"))
"""


@pytest.fixture
def lab(tmp_path, monkeypatch):
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    monkeypatch.setenv("ROBOTS_EXAM", f"{sys.executable} {fake}")
    monkeypatch.setenv("ROBOTS_ROOT", str(tmp_path))
    return Lab(tmp_path / "lab")


def network(folder: Path, name: str, passes: int) -> Path:
    file = folder / name
    file.write_text(str(passes))
    return file


def test_a_run_is_recorded_with_what_it_went_on_from(tmp_path):
    first, second = tmp_path / "runs" / "a", tmp_path / "runs" / "b"
    first.mkdir(parents=True)
    second.mkdir()
    config = tmp_path / "c.toml"
    config.write_text("minutes = 5\n")
    record_run(first, config)
    (first / "model.pt").write_text("weights")
    record_run(second, config, first / "model.pt")
    found = {r["name"]: r for r in runs(tmp_path / "runs")}
    assert found["a"]["config"] == {"minutes": 5} and found["a"]["parent"] is None
    assert found["b"]["parent"]["run"] == "a"


def test_an_exam_is_kept_beside_its_run_and_in_the_table(lab, tmp_path):
    run = tmp_path / "runs" / "a"
    run.mkdir(parents=True)
    (run / "config.toml").write_text("")
    result = lab.examine(network(run, "policy.bin", 3), lab.settings.set("selection", 4))
    assert (result["passed"], result["tries"], result["set"]) == (3, 4, "selection.4")
    assert Path(result["file"]).parent == run / "exams" / "rust"
    assert result["verdicts"] == {"placed": 3, "let go .. from the mark": 1}
    assert lab.examine(run / "policy.bin", lab.settings.set("selection", 4)) == result
    assert len(lab.results()) == 1


def test_two_results_are_compared_on_the_seeds_of_both(lab, tmp_path):
    few = lab.examine(network(tmp_path, "few.bin", 2), lab.settings.set("selection", 6))
    more = lab.examine(network(tmp_path, "more.bin", 5), lab.settings.set("selection", 6))
    found = exam.compare(lab.tries(few["id"]), lab.tries(more["id"]))
    assert [flip["seed"] for flip in found["won"]] == [1000102, 1000103, 1000104]
    assert found["lost"] == [] and found["by chance"] == 0.25
    assert exam.story(lab.tries(more), 1000100) == ["  1.00 s  grips it", "verdict: placed"]


def test_the_best_is_replaced_only_by_a_better_one_on_the_held_out_seeds(lab, tmp_path):
    good, worse, better = (network(tmp_path, f"{n}.bin", n) for n in (10, 9, 11))
    assert not lab.promote(good)[0]
    for file in (good, worse, better):
        lab.examine(file, lab.settings.set("selection"))
    assert lab.promote(good)[0]
    assert not lab.promote(worse)[0]
    assert lab.best()["was"].endswith("10.bin")
    assert lab.promote(better)[0]
    assert lab.best()["result"].endswith("-held-out-seen")


def test_an_exam_made_by_hand_must_have_the_seeds_of_its_set(lab, tmp_path):
    file = tmp_path / "exam.json"
    file.write_text(json.dumps({"tries": [{"seed": 5, "passed": True}]}))
    with pytest.raises(ValueError):
        lab.record(file, None, lab.settings.set("held-out"), "seen")


def test_the_watcher_says_what_looks_wrong():
    limits = Settings.load().watch
    before = {"tries": 20, "passed": 9, "fell": 0, "faults": 0}
    now = {"tries": 20, "passed": 3, "fell": 4, "faults": 3}
    assert len(alarms(before, now, limits)) == 3
    assert alarms(before, before, limits) == []


def test_the_watcher_examines_a_new_snapshot_once(lab, tmp_path):
    network(tmp_path, "policy.bin", 7)
    said: list[str] = []
    watch(lab, str(tmp_path), once=True, say=said.append)
    watch(lab, str(tmp_path), once=True, say=said.append)
    assert "placed 7 of 20" in said[0] and len(lab.results()) == 1


def test_old_recordings_go_and_the_oldest_until_they_fit(tmp_path):
    for age, name in enumerate(("newest", "newer", "old", "older")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "side.png").write_bytes(bytes(400_000))
        os.utime(folder, (1000 - 3600 * age, 1000 - 3600 * age))
    gone = clips.prune(tmp_path, hours=2.5, megabytes=0.5, now=1000)
    assert [f.name for f in gone] == ["older", "old", "newer"]
    assert [f.name for f in clips.recordings(tmp_path)] == ["newest"]
    assert clips.clear(tmp_path) == 400_000 and not tmp_path.exists()


def test_a_sheet_has_every_picture_and_the_pictures_are_deleted(tmp_path):
    frames = [{"view": "side", "file": f"side-{i:02}.png", "time": float(i)} for i in range(5)]
    for frame in frames:
        Image.new("RGB", (40, 30), "red").save(tmp_path / frame["file"])
    made = clips.sheets(tmp_path, "side", frames, [[2.0, "grips it"]], "a try")
    assert list(tmp_path.iterdir()) == made == [tmp_path / "side.png"]
    assert Image.open(made[0]).width == 4 * 40
    assert (
        clips.caption(2.3, [[2.0, "grips it"], [9.0, "lifts it"]])
        == "2.30 s: 0.30 s after 2.00 grips it"
    )


def test_the_judge_is_fetched_once(tmp_path, monkeypatch):
    import tarfile  # noqa: PLC0415

    (tmp_path / "exam").write_text("the program")
    packed = tmp_path / "v9" / "exams-9-x86_64-linux.tar.gz"
    packed.parent.mkdir()
    with tarfile.open(packed, "w:gz") as out:
        out.add(tmp_path / "exam", "./exam")
    monkeypatch.setattr(exam, "release", lambda: packed.as_uri())
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("ROBOTS_EXAM", raising=False)
    program = exam.program()
    assert program == tmp_path / "cache" / "robots" / "exams" / "v9" / "exam"
    packed.unlink()
    assert exam.program().read_text() == "the program"
    assert exam.judge() == "v9"
