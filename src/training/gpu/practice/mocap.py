"""Recordings of the CMU Graphics Lab Motion Capture Database: get them, read them.

The files are CMU's own (a skeleton `.asf` per subject, joint angles `.amc` per trial, 120 Hz).
mocap.cs.cmu.edu is asked first, and the Internet Archive's copy of it when it doesn't answer.
"""

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SITE = "http://mocap.cs.cmu.edu"
ARCHIVE = "https://web.archive.org/web/{}id_/"
HZ = 120.0
# mocap.cs.cmu.edu/faqs.php: lengths are inches, shrunk by the 0.45 of the skeleton's header.
METRES = (1.0 / 0.45) * 2.54 / 100.0
# CMU has y up, and its skeletons rest facing +z with the left side at +x. Here z is up, and a
# rotation takes one to the other, so left stays left.
TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
SIDES = ("l", "r")


def _get(url: str, seconds: float) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(request, timeout=seconds).read()


def fetch(path: str, to: Path) -> None:
    """One file of the database, unless it is there."""
    if to.exists():
        return
    to.parent.mkdir(parents=True, exist_ok=True)
    problem: Exception | None = None
    # The archive turns a visitor away for a while after a few files in a row, and its newest
    # copy of a file is sometimes a copy of an error.
    for url, seconds, wait in (
        (SITE + path, 8.0, 0.0),
        (ARCHIVE.format("2") + SITE + path, 60.0, 0.0),
        (ARCHIVE.format("2015") + SITE + path, 60.0, 5.0),
        (ARCHIVE.format("2") + SITE + path, 60.0, 30.0),
        (ARCHIVE.format("2015") + SITE + path, 60.0, 90.0),
    ):
        time.sleep(wait)
        try:
            data = _get(url, seconds)
        except OSError as error:
            problem = error
            continue
        if b":bonedata" in data or b":DEGREES" in data:
            to.write_bytes(data)
            time.sleep(3.0)
            return
        problem = ValueError(f"{url} isn't a recording")
    raise OSError(f"couldn't get {path}: {problem}")


def download(clip: str, folder: Path) -> tuple[Path, Path]:
    """The skeleton and the trial of a clip such as `07_01`."""
    subject = clip.split("_")[0]
    asf, amc = folder / f"{subject}.asf", folder / f"{clip}.amc"
    fetch(f"/subjects/{subject}/{subject}.asf", asf)
    fetch(f"/subjects/{subject}/{clip}.amc", amc)
    return asf, amc


def _turn(axis: int, degrees: np.ndarray) -> np.ndarray:
    """Rotations (... × 3 × 3) about x, y or z."""
    rad = np.radians(np.asarray(degrees, dtype=float))
    cos, sin = np.cos(rad), np.sin(rad)
    out = np.zeros((*rad.shape, 3, 3))
    a, b = (axis + 1) % 3, (axis + 2) % 3
    out[..., axis, axis] = 1.0
    out[..., a, a], out[..., b, b] = cos, cos
    out[..., a, b], out[..., b, a] = -sin, sin
    return out


def _euler(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return _turn(2, z) @ _turn(1, y) @ _turn(0, x)


@dataclass
class Bone:
    name: str
    parent: str
    along: np.ndarray
    """From its start to its end at rest, in CMU's frame and units."""
    frame: np.ndarray
    """The frame that its angles turn in."""
    dof: list[str]


def skeleton(asf: Path) -> dict[str, Bone]:
    text = asf.read_text(errors="replace")
    bones: dict[str, Bone] = {}
    for block in text.split(":bonedata")[1].split(":hierarchy")[0].split("begin")[1:]:
        fields: dict[str, list[str]] = {}
        for line in block.split("end")[0].strip().splitlines():
            words = line.split()
            if words and not words[0].startswith("("):
                fields[words[0]] = words[1:]
        direction = np.array([float(v) for v in fields["direction"]])
        axis = [float(v) for v in fields["axis"][:3]]
        bones[fields["name"][0]] = Bone(
            fields["name"][0],
            "",
            direction * float(fields["length"][0]),
            _euler(*(np.array(v) for v in axis)),
            fields.get("dof", []),
        )
    for line in text.split(":hierarchy")[1].splitlines():
        words = line.split()
        if len(words) > 1:
            for child in words[1:]:
                bones[child].parent = words[0]
    return bones


@dataclass
class Human:
    """A trial as points and directions over time, in metres, z up, as recorded at 120 Hz."""

    points: dict[str, np.ndarray]
    """Frames × 3: `hip`, `knee`, `ankle`, `ball`, `toe`, `shoulder`, `elbow`, `wrist`, `hand` with
    `l` or `r` in front, and `root`, `neck`, `head`."""
    turns: dict[str, np.ndarray]
    """Frames × 3 × 3 for `root`, `thorax`, `head`, `lfoot` and `rfoot`: how the part is turned
    from the skeleton's rest, which faces −y with z up after the change of axes."""
    rest: dict[str, np.ndarray]
    """The points of the skeleton at rest."""


JOINTS = {
    "hip": "{}hipjoint",
    "knee": "{}femur",
    "ankle": "{}tibia",
    "ball": "{}foot",
    "toe": "{}toes",
    "shoulder": "{}clavicle",
    "elbow": "{}humerus",
    "wrist": "{}radius",
    "hand": "{}hand",
}
"""A point is where this bone ends."""


def read(asf: Path, amc: Path) -> Human:
    bones = skeleton(asf)
    frames: list[dict[str, list[float]]] = []
    for line in amc.read_text(errors="replace").splitlines():
        words = line.split()
        if not words or words[0][0] in "#:":
            continue
        if words[0].isdigit():
            frames.append({})
        else:
            frames[-1][words[0]] = [float(v) for v in words[1:]]
    # A file that was cut short ends in half a frame.
    frames = [f for f in frames if len(f) == len(frames[0])]
    count = len(frames)
    root = np.array([f["root"] for f in frames])
    turned = {"root": _euler(root[:, 3], root[:, 4], root[:, 5])}
    ends = {"root": root[:, :3]}
    rest_turn = {"root": np.eye(3)[None]}
    rest_ends = {"root": np.zeros((1, 3))}

    def place(name: str) -> None:
        bone = bones[name]
        if bone.parent not in turned:
            place(bone.parent)
        angles = {"rx": np.zeros(count), "ry": np.zeros(count), "rz": np.zeros(count)}
        values = np.array([f[name] for f in frames]) if bone.dof else np.zeros((count, 0))
        for column, dof in enumerate(bone.dof):
            angles[dof] = values[:, column]
        local = bone.frame @ _euler(angles["rx"], angles["ry"], angles["rz"]) @ bone.frame.T
        turned[name] = turned[bone.parent] @ local
        ends[name] = ends[bone.parent] + turned[name] @ bone.along
        rest_turn[name] = rest_turn[bone.parent]
        rest_ends[name] = rest_ends[bone.parent] + bone.along[None]

    for name in bones:
        if name not in turned:
            place(name)

    def metres(values: np.ndarray) -> np.ndarray:
        return values @ TO_Z_UP.T * METRES

    named = {f"{s}{point}": bone.format(s) for point, bone in JOINTS.items() for s in SIDES}
    named |= {"root": "root", "neck": "lowerneck", "head": "head"}
    return Human(
        {point: metres(ends[bone]) for point, bone in named.items()},
        {b: TO_Z_UP @ turned[b] @ TO_Z_UP.T for b in ("root", "thorax", "head", "lfoot", "rfoot")},
        {point: metres(rest_ends[bone])[0] for point, bone in named.items()},
    )
