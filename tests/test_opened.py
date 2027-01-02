"""``"leaf": False`` opens a module that would be one box: a norm written by hand, an attention
block, a recurrent cell, or one that the user gave a category of its own."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from figure_checks import check_figure  # noqa: E402
from figure_texts import boxes, own, weight, words  # noqa: E402
from models.convlstm import ConvLSTMForecaster  # noqa: E402
from models.handwritten import Net  # noqa: E402
from torch import nn  # noqa: E402

import tensorgami as tg  # noqa: E402
from tensorgami.importers.torch import trace  # noqa: E402
from tensorgami.ir import ROLE, Graph, GraphBuilder, RepeatKind, from_json, to_json  # noqa: E402
from tensorgami.transforms import simplify  # noqa: E402
from tensorgami.vocabulary import OpCategory as C  # noqa: E402

OPEN = {"leaf": False}


def rms_norm(name: str = "RMSNorm") -> nn.Module:
    """Without a layer inside: one box."""
    return own(
        name,
        lambda net, x: x / x.pow(2).mean(-1, keepdim=True).sqrt() * net.scale,
        scale=weight(8),
    )


def block() -> nn.Module:
    return own("Block", lambda net, x: x + net.a(net.norm(x)), a=nn.Linear(8, 8), norm=rms_norm())


def four_blocks() -> nn.Sequential:
    """As classes of this name, one each, would be four kinds of blocks."""
    first = block()
    others = [block() for _ in range(3)]
    for other in others:
        other.__class__, other.norm.__class__ = first.__class__, first.norm.__class__
    return nn.Sequential(first, *others)


def attention() -> nn.Module:
    def run(net, x):
        return (net.q(x) @ net.k(x).mT / 8**0.5).softmax(-1) @ net.v(x)

    return own("Attention", run, **{name: nn.Linear(8, 8) for name in "qkv"})


def framed(graph: Graph) -> list[tuple[int, str]]:
    """Each box, and for how many copies it stands."""

    def times(n) -> int:
        return max(n.count, *(g.count for g in (graph.group(n.group), *graph.ancestors(n.group))))

    shown = [n for n in graph.nodes if n.category is not C.IO]
    return list(zip(map(times, shown), boxes(graph), strict=True))


def test_a_norm_written_by_hand_shows_its_formula():
    net = four_blocks()
    assert framed(tg.draw(net, words()).graph) == [
        (4, "RMSNorm"),
        (4, "Linear | 8→8"),
        (4, "+"),
    ]
    traced = trace(net.eval(), (words(),), overrides={"RMSNorm": OPEN})
    check_figure(traced, simplify(traced, fold_layers=False, fold_time=False))
    assert framed(tg.draw(net, words(), overrides={"RMSNorm": OPEN}).graph) == [
        (4, "scale·x / √mean(x²)"),
        (4, "Linear | 8→8"),
        (4, "+"),
    ]


def test_one_of_several_copies_can_be_opened():
    """It no longer looks like the others, so it is drawn beside them."""
    graph = tg.draw(four_blocks(), words(), overrides={"1.norm": OPEN}).graph
    closed = ["RMSNorm", "Linear | 8→8", "+"]
    assert framed(graph) == [
        *((1, text) for text in closed),
        (1, "scale·x / √mean(x²)"),
        (1, "Linear | 8→8"),
        (1, "+"),
        *((2, text) for text in closed),
    ]


@pytest.mark.parametrize("registered", [False, True])
def test_an_attention_block_shows_its_layers(registered):
    """Its category still tells what it is, for the frame and where it is closed."""
    net = nn.Sequential(attention(), nn.LayerNorm(8))
    said = {"category": "attention"}
    if registered:
        tg.register_operation("Attention", **said)
        said = {}
    else:
        assert boxes(tg.draw(net, words(), overrides={"Attention": said}).graph)[0] == "Attention"
    marked = {"Attention": {**said, **OPEN}}
    graph = tg.draw(net, words(), overrides=marked).graph
    assert boxes(graph) == [
        "Linear | 8→8",
        "Linear | 8→8",
        "MatMul | ÷ 2.828, Softmax",
        "Linear | 8→8",
        "MatMul",
        "LayerNorm",
    ]
    (frame,) = [g for g in graph.groups if g.type_name == "Attention"]
    assert frame.category is C.ATTENTION
    for level in ("stages", "depth 1"):
        graph = tg.draw(net, words(), overrides=marked, level=level).graph
        assert boxes(graph) == ["Attention", "LayerNorm"]
        assert graph.nodes[1].category is C.ATTENTION


def test_a_category_of_ones_own_closes_a_module_and_leaf_opens_it():
    tg.register_category("message passing")
    tg.register_operation("Block", category="message passing")
    net = nn.Sequential(block(), nn.Linear(8, 4))
    assert boxes(tg.draw(net, words()).graph) == ["Block", "Linear | 8→4"]
    tg.register_operation("Block", leaf=False)
    opened = ["RMSNorm", "Linear | 8→8", "+", "Linear | 8→4"]
    assert boxes(tg.draw(net, words()).graph) == opened
    closed = {"Block": {"leaf": True}}
    assert boxes(tg.draw(net, words(), overrides=closed).graph) == ["Block", "Linear | 8→4"]


def test_modules_around_an_opened_one_are_open_too():
    """A module without a layer is one box, and what it has inside is hidden with it."""
    outer = own("Outer", lambda net, x: net.inner(x).cumsum(-1), inner=rms_norm("Inner"))
    net = nn.Sequential(nn.Linear(8, 8), outer)
    assert boxes(tg.draw(net, words()).graph) == ["Linear | 8→8", "Outer"]
    for name, shown in [
        ("Inner", ["scale·x / √mean(x²)", "cumsum"]),
        ("Outer", ["Inner", "cumsum"]),
    ]:
        graph = tg.draw(net, words(), overrides={name: OPEN}).graph
        assert boxes(graph) == ["Linear | 8→8", *shown]


# ------------------------------------------------------------------------------- cells

GATES = ["‖", "Conv 3×3 | 32", "Split", "Sigmoid", "×", "Sigmoid", "tanh", "×", "+"]
GATES += ["Sigmoid", "tanh", "×"]  # of a ConvLSTM cell


def frames() -> torch.Tensor:
    return torch.randn(1, 3, 1, 16, 16)


def test_an_opened_cell_is_folded_over_its_steps():
    """``view="auto"`` would draw a grid of cells, each one box."""
    net, opened = ConvLSTMForecaster(), {"ConvLSTMCell": OPEN}
    grid = tg.draw(net, frames()).graph
    assert any(ROLE in n.params for n in grid.nodes)
    graph = tg.draw(net, frames(), overrides=opened).graph
    assert not any(ROLE in n.params for n in graph.nodes)
    assert framed(graph) == [*((3, text) for text in 2 * GATES), (1, "Conv 1×1 | 1")]
    cells = [g for g in graph.groups if g.count > 1]
    assert [g.repeat for g in cells] == [RepeatKind.TIME] * 2
    asked = tg.draw(net, frames(), overrides=opened, view="unrolled").graph  # for the grid
    assert boxes(asked) == boxes(grid)


def lstm_like(layers: int, learned: bool) -> nn.Module:
    """Cells written by hand, called step after step for two states each."""

    def gates(net, x, state):
        h, c = state
        keep, take = net.a(torch.cat([x, h], dim=1)).chunk(2, dim=1)
        c = torch.sigmoid(keep) * c + torch.tanh(take)
        return torch.tanh(c), c

    first = own("Gated", gates, a=nn.Linear(16, 16))
    cells = nn.ModuleList([first, *(type(first)(gates, a=nn.Linear(16, 16)) for _ in range(1))])
    starts = nn.ParameterList(nn.Parameter(torch.zeros(2, 8)) for _ in range(4))

    def run(net, x):
        zero = x.new_zeros(2, 8)
        states = [
            (net.starts[2 * k], net.starts[2 * k + 1]) if learned else (zero, zero)
            for k in range(layers)
        ]
        for t in range(x.shape[1]):
            y = x[:, t]
            for k in range(layers):
                states[k] = net.cells[k](y, states[k])
                y = states[k][0]
        return y

    return Net(run, cells=cells, starts=starts)


@pytest.mark.parametrize("learned", [False, True], ids=["from zeros", "from weights"])
@pytest.mark.parametrize("layers", [1, 2])
def test_cells_with_two_states_fold_over_their_steps(layers, learned):
    """One state comes out at the end, and of the other nobody asks: also in the last step."""
    graph = tg.draw(lstm_like(layers, learned), words(), view="block").graph
    cell = ["‖", "Linear | 16→16", "Split", "Sigmoid", "×", "tanh", "+", "tanh"]
    assert framed(graph) == [(8, text) for text in layers * cell]


# ------------------------------------------------------------------------------- by hand


def test_a_graph_keeps_what_is_open():
    b = GraphBuilder("net")
    closed = b.group("attention", "Attention", category="attention")
    opened = b.group("other", "Attention", category="attention", open=True)
    last = b.input((2, 8))
    for group in (closed, opened):
        for _ in range(2):
            layer = b.node("Linear", category="linear", group=group, outputs=[(2, 8)])
            b.edge(last, layer)
            last = layer
    b.output(last)
    graph = b.build()
    assert [g.open for g in graph.groups] == [False, False, True]
    assert from_json(to_json(graph)) == graph
    assert '"open"' not in to_json(graph).replace('"open": true', "", 1)  # said only where it is
    assert boxes(tg.draw(graph, level="layers").graph) == ["Attention", "Linear", "Linear"]
