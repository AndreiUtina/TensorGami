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


class InvertedResidual(nn.Module):
    """MobileNet's block: a 1×1 convolution, then a 3×3 one on each channel alone. Here both
    give the same shapes."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(conv(1), conv(3, padding=1, groups=8))

    def forward(self, x):
        return x + self.layers(x)


def test_two_kinds_of_convolution_inside_a_repeated_block():
    model = nn.Sequential(InvertedResidual(), InvertedResidual())
    fig = tg.draw(model, torch.randn(1, 8, 16, 16))
    assert counts(fig) == {"0": 2}  # not a stack inside the stack: "Conv 1×1 ×2"
    assert details(fig, "Conv 1×1") == ["8"] and details(fig, "Conv 3×3") == ["8, g8"]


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


class Axial(nn.Module):
    """Attention along the rows (axis 1) or the columns (axis 2) of a grid of tokens."""

    def __init__(self, axis: int) -> None:
        super().__init__()
        self.axis, self.attention = axis + 1, nn.MultiheadAttention(8, 2, batch_first=True)

    def forward(self, x):
        lines = x.transpose(1, self.axis).flatten(0, 1)
        y, _ = self.attention(lines, lines, lines)
        return x + y.view(x.shape).transpose(1, self.axis)


@pytest.mark.parametrize(
    ("layer", "shape"), [(Coupling, (2, 8)), (Axial, (1, 4, 4, 8))], ids=["halves", "axes"]
)
def test_layers_that_take_turns_are_not_copies(layer, shape):
    x = torch.randn(shape)
    assert counts(tg.draw(nn.Sequential(layer(0), layer(0)), x)) == {"0": 2}
    assert counts(tg.draw(nn.Sequential(layer(0), layer(1)), x)) == {}


class Residual(nn.Module):
    def __init__(self, rate: float) -> None:
        super().__init__()
        self.norm, self.drop, self.linear = nn.LayerNorm(8), nn.Dropout(rate), nn.Linear(8, 8)

    def forward(self, x):
        return self.linear(self.drop(x) + self.norm(x))


def test_a_dropout_rate_that_grows_with_depth_is_left_out():
    x = torch.randn(1, 8)
    fig = tg.draw(nn.Sequential(*(Residual(0.1) for _ in range(3))), x)
    assert counts(fig) == {"0": 3} and details(fig, "Dropout") == ["p = 0.1"]
    fig = tg.draw(nn.Sequential(*(Residual(0.1 * k) for k in (1, 2, 3))), x)
    assert counts(fig) == {"0": 3} and details(fig, "Dropout") == [""]  # true of all three


def test_a_layer_named_by_the_user_is_drawn():
    x = torch.randn(1, 8)
    model = nn.Sequential(*(Residual(0.1) for _ in range(3)))
    fig = tg.draw(model, x, overrides={"2": {"label": "Adapter"}})
    assert counts(fig) == {"0": 2} and [g.title for g in fig.scene.groups] == [
        "Residual",
        "Adapter",
    ]


def test_two_models_of_one_kind_stay_two():
    x = torch.randn(1, 8)
    fig = tg.draw(
        {"student": Residual(0.1), "teacher": Residual(0.1)},
        {"student": x, "teacher": x},
        links=[("student", "teacher.input")],
    )
    assert [(g.title, g.badge) for g in fig.scene.groups] == [("student", ""), ("teacher", "")]
