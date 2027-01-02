"""Which layers of a real network are drawn once, ×N: only those that do the same thing."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

import tensorgami as tg  # noqa: E402


def counts(fig: tg.Figure) -> dict[str, int]:
    return {g.id: g.count for g in fig.graph.groups if g.count > 1}


def details(fig: tg.Figure, label: str) -> list[str]:
    return [n.detail for n in fig.scene.nodes if n.label == label]


def conv(kernel: int, **options) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(8, 8, kernel, **options), nn.BatchNorm2d(8), nn.ReLU())


def test_growing_dilations_are_drawn_and_named():
    layers = [conv(3, padding=d, dilation=d) for d in (1, 2, 4, 8)]
    fig = tg.draw(nn.Sequential(*layers), torch.randn(1, 8, 32, 32))
    assert counts(fig) == {}
    assert details(fig, "Conv 3×3") == ["8", "8, d2", "8, d4", "8, d8"]


class Coupling(nn.Module):
    """RealNVP's layer: one half of the features moves by what a network makes of the other."""

    def __init__(self, flip: int) -> None:
        super().__init__()
        self.flip, self.net = flip, nn.Linear(4, 4)

    def forward(self, x):
        a, b = (x[:, 4:], x[:, :4]) if self.flip else (x[:, :4], x[:, 4:])
        b = b + torch.tanh(self.net(a))
        return torch.cat([b, a] if self.flip else [a, b], 1)


def test_layers_that_take_turns_are_not_copies():
    x = torch.randn(2, 8)
    assert counts(tg.draw(nn.Sequential(Coupling(0), Coupling(0)), x)) == {"0": 2}
    assert counts(tg.draw(nn.Sequential(Coupling(0), Coupling(1)), x)) == {}


class Residual(nn.Module):
    def __init__(self, rate: float) -> None:
        super().__init__()
        self.norm, self.drop, self.linear = nn.LayerNorm(8), nn.Dropout(rate), nn.Linear(8, 8)

    def forward(self, x):
        return self.linear(self.drop(x) + self.norm(x))


def test_two_models_of_one_kind_stay_two():
    x = torch.randn(1, 8)
    fig = tg.draw(
        {"student": Residual(0.1), "teacher": Residual(0.1)},
        {"student": x, "teacher": x},
        links=[("student", "teacher.input")],
    )
    assert [(g.title, g.badge) for g in fig.scene.groups] == [("student", ""), ("teacher", "")]
