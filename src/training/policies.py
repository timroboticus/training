"""Things that drive a robot: a trained network or a hand-written rule."""

from pathlib import Path
from typing import Protocol

import numpy as np
from robots_gym import Signals, estimated_goal
from stable_baselines3 import PPO

from training.envs import FrameStack


class Driver(Protocol):
    def __call__(self, observations: np.ndarray, signals: Signals, first: bool) -> np.ndarray: ...


class TrainedPolicy:
    def __init__(self, run: Path, frame_stack: int) -> None:
        self._model = PPO.load(run / "model.zip", device="cpu")
        self._stack = FrameStack(frame_stack)

    def __call__(self, observations: np.ndarray, signals: Signals, first: bool) -> np.ndarray:
        return self._model.predict(self._stack(observations, first), deterministic=True)[0]


class ScriptedDriver:
    """Turn towards the goal and drive; turn away from what the range sensors see. The baseline a
    trained policy has to beat. Needs three range sensors in the robot file: front, left, right."""

    def __init__(self, avoid_below_m: float = 0.35) -> None:
        self.avoid_below_m = avoid_below_m

    def __call__(self, observations: np.ndarray, signals: Signals, first: bool) -> np.ndarray:
        _, bearing = estimated_goal(signals)
        ranges = np.nan_to_num(signals["ranges_m"], nan=np.inf)
        front, left, right = ranges[:, 0], ranges[:, 1], ranges[:, 2]
        steer = np.clip(-2.0 * bearing, -1.0, 1.0)
        throttle = np.where(np.abs(bearing) < 0.5, 0.5, 0.1)

        blocked = np.minimum(front, np.minimum(left, right)) < self.avoid_below_m
        steer = np.where(blocked, np.where(left < right, 1.0, -1.0), steer)
        throttle = np.where(blocked, np.where(front < self.avoid_below_m, 0.0, 0.3), throttle)
        return np.column_stack([throttle, steer]).astype(np.float32)
