import re
from pathlib import Path

SOURCES = Path(__file__).parents[1] / "src" / "training"
PART_NAMES = re.compile(
    r'"[^"\n]*(shape \d+|_ankle|_knee|hip_|_shoulder_|_elbow_|_palm|_jaw\b|'
    r'(arm|leg|hand|knee)_(left|right|\{)|head_(pan|tilt))[^"\n]*"'
)
"""Names of the parts of our robots. Practices find parts by their roles (ADR 0035)."""


def test_no_practice_names_the_parts_of_a_robot() -> None:
    found = []
    for file in SOURCES.rglob("*.py"):
        found += [f"{file.name}: {m.group()}" for m in PART_NAMES.finditer(file.read_text())]
    assert not found
