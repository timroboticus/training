"""For a program that lets robots practise beside something else, such as a game: it hears how the
practice goes, and can pause or stop it.

`training.gpu.train.train` and `training.gpu.copy_whole.main` take an `Attendant` of its own.
"""

import time
from pathlib import Path
from typing import Any


class Attendant:
    """This one only lets the practice go on."""

    def now(self) -> float:
        """Seconds that count towards the practice's minutes: leave a pause out. To stop, say a very
        large number, not infinity: the practice ends its round and saves."""
        return time.monotonic()

    def rest(self, seconds: float) -> None:
        """The practice gives the card away for so long."""
        time.sleep(seconds)

    def stepped(self, env: Any, log: dict[str, Any]) -> None:
        """After each decision of the robots. While this waits, the practice is paused."""

    def saved(self, network: Path) -> None:
        """The robot can try this network."""


def attended(env: Any, attendant: Attendant) -> Any:
    """`env`, whose steps `attendant` hears of."""
    step = env.step

    def stepped(actions: Any) -> Any:
        result = step(actions)
        attendant.stepped(env, result[3]["log"])
        return result

    env.step = stepped
    return env
