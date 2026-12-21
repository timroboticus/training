"""Needs the `warp` extra, but no graphics card."""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

pytest.importorskip("mujoco_warp")
pytest.importorskip("rsl_rl")

from training.gpu import devices


@pytest.fixture(autouse=True)
def no_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("ROBOTS_SIM_DEVICE", "ROBOTS_NET_DEVICE"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    ("cuda", "xpu", "expected"),
    [
        (True, False, ("cuda", "cuda")),
        (False, True, ("cpu", "xpu")),
        (False, False, ("cpu", "cpu")),
    ],
)
def test_takes_the_best_there_is(
    monkeypatch: pytest.MonkeyPatch, cuda: bool, xpu: bool, expected: tuple[str, str]
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(devices.wp, "is_cuda_available", lambda: cuda)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: xpu)
    assert (devices.sim_device(), devices.net_device()) == expected


def test_refuses_to_simulate_where_warp_cannot(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROBOTS_SIM_DEVICE", "xpu")
    with pytest.raises(SystemExit, match="only on cuda or cpu"):
        devices.sim_device()


def test_mirrors_beside_the_robots_and_comes_back() -> None:
    class Env:
        device = torch.device("cpu")

    def mirrored(env: Env, obs: None, actions: torch.Tensor) -> tuple[None, torch.Tensor]:
        # Fails if the two are on different devices.
        return obs, torch.cat([actions, actions * torch.tensor([1.0, -1.0], device=env.device)])

    # Tensors without values know their device even where there is no such card.
    with FakeTensorMode():
        actions = torch.ones(3, 2, device="cuda")
        seen, both = devices.beside_the_robots(mirrored)(Env(), None, actions)
    assert seen is None
    assert both.device.type == "cuda"
    assert both.shape == (6, 2)
