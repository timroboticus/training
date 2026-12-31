import json
from pathlib import Path

import pytest

from training.lab.registry import finish_run, record_run
from training.report import cli, facts, render, study, theories, write


def exam(run: Path, passes: int, tries: int = 100) -> None:
    records = [
        {"seed": seed, "kind": "back", "outcome": "pass" if seed < passes else "fail"}
        for seed in range(tries)
    ]
    (run / "exams").mkdir()
    (run / "exams" / "getup.json").write_text(json.dumps({"records": records}))


@pytest.fixture
def made(tmp_path, monkeypatch) -> dict:
    """A study of two runs: the baseline passes 50 of 100, the other 80 and has one more change."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROBOTS_ROOT", str(tmp_path))
    Path("studies").mkdir()
    Path("studies/hips.toml").write_text(
        'question = "Do softer hips get it up more often?"\nbaseline = "stiff"\nexam = "getup"\n'
    )
    for name, passes, text in (("stiff", 50, "kp = 60\n"), ("soft", 80, "kp = 30\nminutes = 9\n")):
        run = Path("runs") / name
        run.mkdir(parents=True)
        (run / "config.toml").write_text(text)
        record_run(run, run / "config.toml", study="hips", note=f"/home/someone/{name}")
        finish_run(run, "time", rounds=120)
        exam(run, passes)
    told = study.report("hips")
    return {"schema": 1, "kind": "study", "name": "hips", "made": "today", "cards": {}} | {
        "studies": {"hips": told}
    }


def test_a_study_holds_its_runs_against_the_baseline(made):
    told = made["studies"]["hips"]
    assert list(told["runs"]) == ["stiff", "soft"]
    assert told["runs"]["soft"]["ended"]["rounds"] == 120
    assert told["runs"]["soft"]["note"] == "soft"
    held = told["compare"]["soft"]["getup"]
    assert (held["difference"], held["beyond_chance"]) == (0.3, True)
    assert (held["now_passes"], held["no_longer_passes"]) == (30, 0)
    assert facts.at(made, "studies/hips/runs/soft/exams/getup/passed") == 80
    kinds = {c["kind"] for c in told["cautions"]}
    assert {"several changes", "ran once", "not recorded"} <= kinds
    assert "within chance" not in kinds


def test_measured_numbers_and_a_baseline_for_each_robot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROBOTS_ROOT", str(tmp_path))
    Path("studies").mkdir()
    groups = "".join(
        f'[groups.{robot}]\nbaseline = "{robot}-simple"\nruns = ["{robot}-learned-*"]\n'
        for robot in ("dozer", "plop")
    )
    Path("studies/pays.toml").write_text('exam = "packages"\n' + groups)
    brought = {"dozer-simple": [10, 30, 20], "dozer-learned-1": [12, 33, 21]}
    brought |= {
        "dozer-learned-2": [13, 32, 22],
        "plop-simple": [5, 6, 7],
        "plop-learned-1": [6, 5, 7],
    }
    for name, values in brought.items():
        run = Path("runs") / name
        (run / "exams").mkdir(parents=True)
        seed = name[-1] if "learned" in name else "0"
        (run / "config.toml").write_text(
            f"[env]\nseed = {seed}\nlearns = {str('learned' in name).lower()}\n"
        )
        records = [{"seed": i, "kind": "hall", "value": v} for i, v in enumerate(values)]
        (run / "exams" / "packages.json").write_text(
            json.dumps({"unit": "packages an hour", "records": records})
        )
    told = study.report("pays")
    assert told["baselines"]["plop-learned-1"] == "plop-simple"
    assert told["runs"]["dozer-simple"]["exams"]["packages"]["mean"] == 20
    # Two more in each hall is little beside what halls differ by, and much hall by hall.
    held = told["compare"]["dozer-learned-1"]["packages"]
    assert (held["difference"], held["beyond_chance"], held["now_passes"]) == (2, True, 3)
    assert held["try_by_try"] and held["chance"] < 2
    assert told["compare"]["plop-learned-1"]["packages"]["beyond_chance"] is False
    assert sorted(map(len, told["arms"])) == [1, 2]
    over = told["across"]["packages"]
    assert (over["runs"], over["better"], over["within_chance"]) == (3, 2, 1)
    assert (over["baselines_better"], over["baselines"]) == (1, 2)
    ran_once = next(c for c in told["cautions"] if c["kind"] == "ran once")
    assert ran_once["about"] == ["study"]
    assert "plop-learned-1" in ran_once["says"] and "dozer" not in ran_once["says"]
    report = {"name": "pays", "made": "today", "kind": "study", "cards": {}}
    assert "22 packages an hour" in render.markdown(report | {"studies": {"pays": told}})


def test_a_report_reads_the_same_each_time(made):
    assert render.markdown(made) == render.markdown(json.loads(json.dumps(made)))
    assert "80 of 100, 80 %" in render.markdown(made)
    assert "not written" in render.markdown(made)


def test_reasoning_is_kept_only_if_it_holds_to_the_facts(made, tmp_path):
    reports = tmp_path / "reports"
    good = {
        "summary": "Softer hips passed 80 of 100, the stiff ones 50 %.",
        "method": "Two runs.",
        "results": "A difference of 0.3.",
        "conclusion": "Softer hips get it up more often.",
        "limits": ["Each ran once."],
        "theories": {
            "new": [
                {
                    "says": "Softer hips bear the push better.",
                    "because": ["studies/hips/compare/soft/getup/difference", "research/hips-2024"],
                    "test": "Run both again with other seeds.",
                }
            ]
        },
        "research": [
            {
                "key": "hips-2024",
                "title": "Hips",
                "url": "https://example.org/hips",
                "says": "Found 12 % more with 3.5 times the gain.",
                "use": "Try lower gains.",
            }
        ],
        "next": [],
    }
    assert write.check(made, good, reports, offline=True) == []
    assert "From other people's work" in render.markdown(made, good)
    assert theories.accept(reports, "hips", good) == [
        "T001 is new: " + good["theories"]["new"][0]["says"]
    ]
    assert theories.accept(reports, "hips", good) == []
    assert theories.load(reports, "research")["hips-2024"]["reports"] == ["hips"]

    bad = good | {"summary": "It passed 93 % of 100."}
    bad["theories"] = {
        "new": [{"says": "x", "because": ["studies/hips/nowhere", "research/none"]}],
        "updates": [{"id": "T009", "state": "proven", "because": ["studies/hips/hours"]}],
    }
    refused = " ".join(write.check(made, bad, reports, offline=True))
    for why in ("93", "nothing at studies/hips/nowhere", "no source", "no theory T009", "no state"):
        assert why in refused


def test_a_writer_is_any_program(made, tmp_path, monkeypatch):
    folder = tmp_path / "reports" / "studies" / "hips"
    folder.mkdir(parents=True)
    (folder / "report.json").write_text(json.dumps(made))
    assert "no writer" in write.write(folder, tmp_path / "reports")[0]
    answer = tmp_path / "answer.json"
    texts = {k: "Nothing yet." for k in write.TEXTS}
    answer.write_text("Here it is:\n```json\n" + json.dumps(texts) + "\n```\n")
    monkeypatch.setenv("ROBOTS_WRITER", f"cat {answer}")
    assert write.write(folder, tmp_path / "reports") == []
    assert json.loads((folder / "reasoning.json").read_text()) == texts
    assert "Do softer hips" in (folder / "brief.md").read_text()
    # Made again without a writer, the reasoning stays, since it still holds.
    monkeypatch.delenv("ROBOTS_WRITER")
    cli.make(made, folder, tmp_path / "reports", offline=True)
    assert json.loads((folder / "reasoning.json").read_text()) == texts
