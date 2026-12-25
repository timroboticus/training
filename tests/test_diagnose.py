"""The diagnoses, without a simulator; and one short rollout in plain MuJoCo on the processor,
which needs the `warp` extra and the humanoid's files."""

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("mujoco_warp")

from training.gpu.copy_stairs import HEIGHT, WIDTH
from training.gpu.copy_whole import FRAMES, PICTURES
from training.gpu.diagnose import exam, inputs, practice
from training.gpu.diagnose.__main__ import settings
from training.gpu.diagnose.rollout import Moment, Pilot, on_processor, open_run
from training.gpu.whole import KINDS

TRIES = [
    {
        "seed": 1000100, "passed": True, "gripped": True, "lifted": True, "verdict": "placed",
        "story": [
            [4.9, "touches the thing, standing 0.54 m from it, its hand -2 cm ahead, 1 cm left"
                  " and 2 cm above the thing's middle"],
            [5.0, "grips it, its hand 2 cm ahead, -0 cm left and 1 cm above the thing's middle"],
        ],
    },
    {
        "seed": 1000101, "passed": False, "gripped": True, "lifted": True,
        "verdict": "fell; let go 0.24 m from the mark", "story": [],
    },
    {
        "seed": 1000102, "passed": False, "gripped": False, "lifted": False,
        "verdict": "took hold 3 times and never lifted it, standing 0.52 m away", "story": [],
    },
    {
        "seed": 1000103, "passed": False, "gripped": False, "lifted": False,
        "verdict": "never reached it", "story": [],
    },
]  # fmt: skip


def test_an_exam_is_counted_by_verdict_and_by_stage() -> None:
    kinds = exam.by_verdict(TRIES)
    assert "took hold .. and never lifted it, standing .. away" in kinds
    assert exam.funnel(TRIES) == {
        "touched": 3, "gripped": 2, "lifted": 2, "carried": 2, "let go near the mark": 2,
        "placed": 1, "stayed": 1,
    }  # fmt: skip
    assert exam.hand(TRIES)["first touch"].tolist() == [pytest.approx([-0.02, 0.01, 0.02])]
    assert exam.stood(TRIES) == [0.54]
    assert exam.report(TRIES)[0] == "passed 1 of 4"


def moment(at: dict, done: list[bool], **ended: list[bool]) -> Moment:
    n = len(done)
    still = {
        "stood": torch.ones(n), "off": torch.full((n,), 2.0), "hand": torch.zeros(n, 3),
        "fastest": torch.zeros(n), "thing_mps": torch.zeros(n),
        "fastest dof": torch.zeros(n, dtype=torch.long),
    }  # fmt: skip
    flags = ("touched", "gripped", "lifted", "placed", "not finite", "too fast", "tilted")
    still |= {name: torch.zeros(n, dtype=torch.bool) for name in flags}
    ends = {how: torch.tensor(ended.get(how, [False] * n)) for how in ("won", "fell", "late")}
    at = still | {k: torch.tensor(v) for k, v in at.items()}
    first = torch.ones(n, dtype=torch.bool)
    return Moment(0, first, torch.zeros(n, 1), torch.zeros(n, 1), torch.tensor(done), ends, at)


def test_a_funnel_counts_a_try_for_every_stage_up_to_where_it_got() -> None:
    host = SimpleNamespace(dof_jntid=[0], joint=lambda _: SimpleNamespace(name="a joint"))
    env = SimpleNamespace(num_envs=3, device="cpu", robots=SimpleNamespace(host=host))
    found = practice.Funnel(env)
    # The first lifts the thing and is then shot away by the physics, the second falls over
    # before it touches anything, the third began with the thing in its hand and places it.
    found.add(moment({"lifted": [True, False, False]}, [False] * 3))
    found.add(
        moment(
            {
                "too fast": [True, False, False],
                "tilted": [True, True, False],
                "placed": [False, False, True],
            },
            [True] * 3,
            fell=[True, True, False],
            won=[False, False, True],
        )  # fmt: skip
    )
    assert found.stages() == {
        "reached": 2, "touched": 2, "gripped": 2, "lifted": 2, "carried": 1,
        "let go near the mark": 1, "placed": 1, "stayed": 1,
    }  # fmt: skip
    assert found.causes() == {
        "stayed": (1, {"stayed": 1}),
        "physics fault: too fast": (1, {"lifted": 1}),
        "fell: tilted": (1, {"nothing": 1}),
    }
    assert found.faults() == 1
    assert found.dofs == {"a joint": 1}


def test_every_input_of_a_student_has_a_name() -> None:
    joints = [f"joint {i}" for i in range(26)]
    named = inputs.names(joints)
    assert len(named) == FRAMES * (12 + 4 * 26) + PICTURES * 2 * WIDTH * HEIGHT
    assert named[0] == (FRAMES - 1, "thing", "ahead")
    newest = (FRAMES - 1) * (12 + 4 * 26)
    assert named[newest + 3] == (0, "mark", "ahead")
    assert named[newest + 12] == (0, "angles", "joint 0")
    assert named[-1] == (PICTURES - 1, "middle picture", f"row {HEIGHT - 1} col {WIDTH - 1}")


def test_a_dump_tells_what_was_believed_against_the_truth(tmp_path: Path) -> None:
    joints = [{"drive": f"j{i}_joint drive"} for i in range(26)]
    count = len(inputs.names(["" for _ in joints]))
    newest = (FRAMES - 1) * (12 + 4 * 26)
    row = [0.0] * count
    row[newest : newest + 6] = [0.5, 0.0, 0.1, 0.8, 0.0, 0.2]
    ticks = [
        {"time": t, "held": t < 7, "really": [0.5, 0.1, 0.1, 0.9, 0.0, 0.2], "inputs": row}
        for t in (6.5, 7.0)
    ]
    file = tmp_path / "dump.json"
    file.write_text(json.dumps({"inputs": count, "joints": joints, "ticks": ticks}))
    dump = inputs.read(file)
    told, true = inputs.believed(dump, dump["ticks"][0])
    # The mark is told no farther than 0.8 m away.
    assert told == [0.5, 0.0, 0.1, 0.8, 0.0, 0.2]
    assert true == pytest.approx([0.5, 0.1, 0.1, 0.8, 0.0, 0.2])
    assert inputs.release(dump).startswith("lets go at 7.0 s")
    assert len(inputs.rows(dump, 0, 9, held=True)) == 1


def test_settings_are_read_as_numbers_where_they_are() -> None:
    found = settings(["physics_hz=500", "top_m=0.3,0.42", "sees=true", "steadied=a/b.bin"])
    assert found == {"physics_hz": 500, "top_m": (0.3, 0.42), "sees": True, "steadied": "a/b.bin"}


def test_a_rollout_counts_every_first_try_once(tmp_path: Path) -> None:
    from robots_gym import HUMANOID, WorldConfig

    try:
        robot = WorldConfig(robot=HUMANOID, obstacles=0, picture_px=None, hands=True)
        robot = robot.build().practice()
    except ValueError as error:
        pytest.skip(str(error))
    starts = "\n".join(f"{kind} = 1.0" for kind in KINDS)
    (tmp_path / "config.toml").write_text(
        'task = "whole"\nnum_envs = 4\n[env]\nepisode_s = 1.0\n[env.torque_limits_nm]\n'
        f"mad-m6c12-150kv = 12.0\nmad-5010-110kv = 8.0\n[env.starts]\n{starts}\n"
    )
    (tmp_path / "robot.json").write_text(json.dumps(robot))
    on_processor()
    env = open_run(tmp_path, 4, {"physics_hz": 500, "roam": 1.0}, spread=False)
    assert env.roam == 1.0
    # A network that always answers 0: the robots stand still until the time is up.
    width = env.get_observations()["policy"].shape[1]
    layer = struct.pack("<III", 1, env.num_actions, width)
    (tmp_path / "policy.bin").write_bytes(layer + bytes(4 * env.num_actions * (width + 1)))
    found = practice.funnel(env, Pilot(env, tmp_path / "policy.bin"), "gripped")
    causes = found.causes()
    assert sum(n for n, _ in causes.values()) == 4
    assert "did not end" not in causes
    assert found.stages()["reached"] == 4
    gripped = found.ever["gripped"]
    assert gripped.any()
    assert (found.hand["first grip"][gripped].norm(dim=1) < 0.05).all()
