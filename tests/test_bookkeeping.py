"""What the layer level makes of all that is no layer: arithmetic in few boxes, which say what they
compute, and masks, indices and constants in none.

Two checks stand beside the examples. ``figure_checks.py`` compares the wires and boxes of a figure
with the whole trace, and ``formula_reader.py`` computes the outputs of a network from nothing but
the texts in its figure."""

from __future__ import annotations

import dataclasses
import math

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
from figure_checks import check_figure  # noqa: E402
from formula_reader import Unreadable, compute  # noqa: E402
from models import REFERENCE  # noqa: E402
from models.handwritten import HANDWRITTEN, Net  # noqa: E402
from random_arithmetic import Program  # noqa: E402
from random_choices import Choices  # noqa: E402
from torch import nn  # noqa: E402

from tensorgami.importers.torch import trace  # noqa: E402
from tensorgami.ir import Graph, Node  # noqa: E402
from tensorgami.layout.labels import Labeler  # noqa: E402
from tensorgami.transforms import simplify  # noqa: E402
from tensorgami.vocabulary import OpCategory as C  # noqa: E402


def says(node: Node) -> str:
    text = Labeler().describe(node)
    return " | ".join(filter(None, (text.label, text.detail)))


def boxes(graph: Graph) -> list[str]:
    """The texts of all boxes but the inputs and outputs."""
    return [says(n) for n in graph.nodes if n.category is not C.IO]


def drawn(net: nn.Module, *inputs) -> Graph:
    """The layer level, compared with the trace."""
    torch.manual_seed(1)
    graph = trace(net.eval(), inputs)
    check_figure(graph, simplify(graph, fold_layers=False, fold_time=False))
    return simplify(graph)


def words() -> torch.Tensor:
    return torch.randn(2, 8, 8)


def weight(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.ones(shape))


def own(name: str, run, **parts) -> nn.Module:
    """A module of the user's own: its class has this name, and its ``forward`` is ``run``."""
    return type(name, (Net,), {})(run, **parts)


# --------------------------------------------------------------------------- formulas


@pytest.mark.parametrize(
    ("run", "text"),
    [
        (lambda x: 1 - x, "1 − x"),
        (lambda x: 0.5 * x + 1, "0.5·x + 1"),
        (lambda x: x * x + x, "x² + x"),
        (lambda x: x + x, "x + x"),
        (lambda x: x.clamp(max=1) / 2, "min(x, 1) / 2"),
        (lambda x: 2**x - 1, "2^{x} − 1"),
        (lambda x: x / math.sqrt(64), "÷ 8"),
        (lambda x: x / torch.tensor(64.0).sqrt(), "÷ √64"),
        (lambda x: x / x.norm(dim=-1, keepdim=True), "x / norm(x)"),
        (lambda x: x * (x > 0), "x·(x > 0)"),
        (lambda x: x * torch.sigmoid(x), "x·sigmoid(x)"),
        (
            lambda x: (x - x.mean(-1, keepdim=True)) / (x.var(-1, keepdim=True) + 1e-5).sqrt(),
            "(x − mean(x)) / √(var(x) + 1e-5)",
        ),
        (lambda x: torch.cat([x.sin(), x.cos()], -1), "sin(x) ‖ cos(x)"),
        (lambda x: torch.cat([-x.chunk(2, -1)[1], x.chunk(2, -1)[0]], -1), "−x_{2} ‖ x_{1}"),
        (lambda x: x[:, 1:] - x[:, :-1], "− | x_{1} − x_{2}"),
        (lambda x: x + torch.eye(8), "+ eye"),
        # too long for a box: how many operations, and which functions
        (
            lambda x: (x.exp() / (1 + x**2) - 3 * x.sin() / (2 + x.abs())).sqrt() * x**3,
            "13 operations | exp, sin, abs, sqrt",
        ),
    ],
)
def test_arithmetic_on_one_tensor_is_one_box(run, text):
    assert boxes(drawn(Net(lambda net, x: run(x)), words())) == [text]


@pytest.mark.parametrize(
    ("run", "texts"),
    [
        # a reduction may read several tensors
        (lambda x, y: (x * y).sum(-1), ["sum(x·y)"]),
        (lambda x, y: ((y - x) ** 2).mean(), ["mean((y − x)²)"]),
        # a merge has a note only if the circle does not say it all
        (lambda x, y: y + x, ["+"]),
        (lambda x, y: x - y, ["−"]),
        (lambda x, y: y - x, ["− | y − x"]),
        (lambda x, y: y / x, ["÷ | y / x"]),
        (lambda x, y: 0.1 * y + x, ["+ | x + 0.1·y"]),
        (lambda x, y: torch.add(x, y, alpha=0.1), ["+ | x + 0.1·y"]),
        (lambda x, y: (x + 2 * y - x.exp()) / 6, ["exp", "+ | x + 2·y − z, ÷ 6"]),
        # where tensors meet in another way, the figure shows how
        (lambda x, y: x * torch.sigmoid(y), ["Sigmoid", "×"]),
        (lambda x, y: x * y + (1 - x) * y, ["×", "1 − x", "×", "+"]),
        # a table beside the data, or a scale with a name
        (lambda x, y: torch.cat([x, torch.zeros(2, 8, 1), y], -1), ["‖ | x ‖ 0 ‖ y"]),
        (lambda x, y: x * y * 0.5, ["× | × 0.5"]),
    ],
)
def test_where_tensors_meet(run, texts):
    assert boxes(drawn(Net(lambda net, x, y: run(x, y)), words(), words())) == texts


@pytest.mark.parametrize(
    ("run", "texts"),
    [
        # a slice or a transpose on the way
        (lambda x: x.exp()[:, 1:].sum(1) / 2, ["exp", "sum(x) / 2"]),
        (lambda x: x / x.norm(dim=-1, keepdim=True).mT, ["norm", "÷"]),
        # an operation with two results: a formula has only the first
        (lambda x: x.max(-1).values * 2 + 1, ["2·max(x) + 1"]),
        (lambda x: x.max(-1).indices * 2 + 1, ["max", "2·x + 1"]),
        (lambda x: x.max(-1).indices + 1, ["max", "+ 1"]),
        # a dropout, which is no arithmetic
        (lambda x: F.dropout(x / x.norm(dim=-1, keepdim=True), 0.1), ["x / norm(x) | Dropout"]),
        (lambda x: x / F.dropout(x.norm(dim=-1, keepdim=True), 0.1), ["norm | Dropout", "÷"]),
        # a result that goes elsewhere, too
        (lambda x: ((n := x.norm(dim=-1, keepdim=True)), x / n), ["norm", "÷"]),
    ],
)
def test_a_formula_hides_nothing_that_it_cannot_say(run, texts):
    net = Net(lambda net, x: run(x))
    graph = trace(net.eval(), words())
    check_figure(graph, simplify(graph, fold_layers=False, fold_time=False))
    assert boxes(simplify(graph)) == texts


def test_a_formula_does_not_reach_over_the_border_of_a_module():
    """It would stand for a part of what is inside."""
    head = own("Head", lambda net, x: (net.f(x) * x).sum(-1), f=nn.Linear(8, 8))
    figure = drawn(Net(lambda net, x: 1 / net.head(x), head=head), words())
    assert boxes(figure) == ["Linear | 8→8", "sum(x·y)", "1 / x"]


@pytest.mark.parametrize(
    ("run", "category"),
    [
        (lambda x: x / x.norm(dim=-1, keepdim=True), C.NORM),
        (lambda x: x * torch.sigmoid(x), C.ACTIVATION),
        (lambda x: torch.cat([x.sin(), x.cos()], -1), C.EMBEDDING),
        (lambda x: x.pow(2).mean(-1), C.OTHER),  # smaller than what comes in: no normalisation
        (lambda x: (x + 1) / 2, C.OTHER),
    ],
)
def test_arithmetic_has_the_colour_of_what_it_is(run, category):
    (box,) = drawn(Net(lambda net, x: run(x)), words()).nodes[1:-1]
    assert box.category is category


def test_what_is_made_of_weights_alone_is_a_weight():
    net = Net(lambda net, x: x @ (net.w.exp() / 2), w=weight(8, 8))
    figure = drawn(net, words())
    assert boxes(figure) == ["exp(w) / 2", "MatMul"] and figure.nodes[1].category is C.TENSOR
    net = Net(lambda net, x: x * (net.w**2).sum() + net.w.exp(), w=weight(8))
    assert boxes(drawn(net, words())) == ["sum(w²)·x + exp(w)"]


def test_what_a_layer_is_followed_by_is_a_part_of_it():
    """As its activation is. But what makes one formula with the arithmetic after it does not."""
    net = Net(lambda net, x: F.relu(net.a(x)) * net.scale + 1, a=nn.Linear(8, 8), scale=weight(8))
    assert boxes(drawn(net, words())) == ["Linear | 8→8, ReLU, × scale, + 1"]
    net = Net(lambda net, x: 1 / net.a(x).pow(2).mean(-1).sqrt(), a=nn.Linear(8, 8))
    assert boxes(drawn(net, words())) == ["Linear | 8→8", "1 / √mean(x²)"]


def test_a_box_with_a_caption_takes_in_nothing_that_it_could_not_tell():
    def run(net, x):
        return net.b(F.relu(net.a(x)[:, :, 2:-2, 2:-2]))

    net = Net(run, a=nn.Conv2d(3, 8, 3), b=nn.Conv2d(8, 3, 3))
    texts = boxes(drawn(net, torch.randn(1, 3, 16, 16)))
    assert texts == ["Conv 3×3 | 8", "Crop | → 10×10", "ReLU", "Conv 3×3 | 3"]


def test_the_older_tensor_comes_first_however_it_is_written():
    """So that x is the main stream, and what is scaled the branch."""

    def run(net, x):
        h = net.a(x)
        branch = net.b(h)
        return 0.1 * branch + h, branch - x

    figure = drawn(Net(run, a=nn.Linear(8, 8), b=nn.Linear(8, 8)), words())
    first, a, b, add, minus = figure.nodes[:5]
    assert [says(add), says(minus)] == ["+ | x + 0.1·y", "− | y − x"]
    assert [e.source for e in figure.in_edges(add.id)] == [a.id, b.id]
    assert [e.source for e in figure.in_edges(minus.id)] == [first.id, b.id]


def test_a_number_that_differs_between_the_copies_is_a_constant():
    def run(net, x):
        for i, layer in enumerate(net.layers):
            x = x + layer(x) / 2**i
        return x

    layers = nn.ModuleList(nn.Linear(8, 8) for _ in range(4))
    figure = drawn(Net(run, layers=layers), words())
    assert {g.count for g in figure.groups} == {1, 4}
    assert boxes(figure) == ["Linear | 8→8, ÷ c", "+"]


def test_copies_side_by_side_are_not_one_tensor_read_again():
    """One wire comes from the frame ×6, and brings what each of them made."""
    net = Net(lambda net, x: torch.stack([f(x) for f in net.heads]))
    net.heads = nn.ModuleList(nn.Sequential(nn.Linear(8, 4), nn.Linear(4, 2)) for _ in range(6))
    figure = drawn(net, words())
    assert boxes(figure) == ["Linear | 8→4", "Linear | 4→2", "‖"]
    assert {g.count for g in figure.groups} == {1, 6}


@pytest.mark.parametrize(
    ("step", "merge"),
    [
        (lambda net, x, h: 0.9 * h + net.f(x), "+ | 0.9·x + y"),
        (lambda net, x, h: net.f(x) - 0.9 * h, "− | y − 0.9·x"),
    ],
)
def test_the_state_of_a_loop_is_the_older_tensor(step, merge):
    """It comes from the step before. (The first one starts from zero, and is no other step for
    that.)"""

    def run(net, x):
        h = torch.zeros(2, 8)
        for t in range(x.size(1)):
            h = net.cell(x[:, t], h)
        return h

    figure = drawn(Net(run, cell=own("Leaky", step, f=nn.Linear(8, 8))), words())
    assert boxes(figure) == ["Linear | 8→8", merge]
    assert {g.count for g in figure.groups} == {1, 8}


# --------------------------------------------------------------------------- masks, constants


@pytest.mark.parametrize(
    ("run", "texts"),
    [
        # how a choice is made of indices and masks is no box
        (lambda net, x: x[torch.arange(2), (x[..., 0] > 0).sum(1) - 1], ["x > 0", "getitem"]),
        (lambda net, x: x.masked_fill(~(x > 0) | (x < 9), 0), ["x > 0", "x < 9", "masked_fill"]),
        (lambda net, x: net.table(x.argmax(-1) % 4 + 1), ["argmax", "Embedding | 8→8"]),
        (
            lambda net, x: F.scaled_dot_product_attention(x, x, x, (x > 0).float() * -1e9),
            ["x > 0", "Attention"],
        ),
        # but where the values go on, it is
        (lambda net, x: x.argmax(-1) + 1, ["argmax(x) + 1"]),
        (lambda net, x: net.a(x) * ~(x > 0), ["Linear | 8→8", "¬(x > 0)", "×"]),
        # what is made of numbers is a number
        (lambda net, x: x + torch.triu(torch.ones(8, 8)) * -1e9, ["+ c"]),
        (lambda net, x: x + torch.eye(8)[None], ["+ eye"]),
        (lambda net, x: x + torch.eye(9)[1:, :8], ["+ c"]),
        (lambda net, x: x + torch.eye(8)[[1, 0, 2, 3, 4, 5, 7, 6]], ["+ c"]),
        (lambda net, x: x + torch.eye(8)[torch.arange(8).flip(0)], ["+ c"]),
        (lambda net, x: x + torch.eye(9)[torch.ones(9, 9).triu(2).bool()][:8], ["+ c"]),
        (lambda net, x: net.a(x) @ torch.eye(8).flip(0), ["Linear | 8→8", "MatMul"]),
        # a table that is added to the data is drawn
        (lambda net, x: x + torch.arange(8.0).sin(), ["sin", "+"]),
        # nor is what nothing needs
        (lambda net, x: (x.isnan().any(), net.a(x))[1], ["Linear | 8→8"]),
        (lambda net, x: torch.cat([net.a(x)], 1), ["Linear | 8→8"]),
        (lambda net, x: net.a(x).to(torch.float64), ["Linear | 8→8"]),
    ],
)
def test_masks_indices_and_constants_are_no_boxes(run, texts):
    net = Net(run, a=nn.Linear(8, 8), table=nn.Embedding(8, 8))
    assert boxes(drawn(net, words())) == texts


@pytest.mark.parametrize(
    ("run", "texts"),
    [
        # the index is no box, but what is chosen from, or put somewhere, is
        (lambda net, i: (i + 1)[i > 3], ["+ 1", "masked_select"]),
        (lambda net, i: (i * 2).gather(1, i % 8), ["× 2", "gather"]),
        (lambda net, i: torch.where(i > 5, i - 5, i), ["− 5", "?"]),
        (lambda net, i: i.scatter(1, i % 8, i * 3), ["× 3", "scatter"]),
        (lambda net, i: torch.zeros_like(i).scatter(1, i, i * 3), ["× 3", "scatter"]),
        (lambda net, i: torch.where(i > 5, (i + 1).float(), 0.5), ["+ 1", "?"]),
        (lambda net, i: net.a((i + 1).float()), ["+ 1", "Linear | 8→8"]),
        (lambda net, i: net.a((i + 1).to(torch.float32)), ["+ 1", "Linear | 8→8"]),
        (lambda net, i: net.a((i > 3).float() * 2), ["2·(x > 3)", "Linear | 8→8"]),
        # unless that is an index as well
        (lambda net, i: net.table(torch.where(i > 5, i - 5, i)), ["Embedding | 8→8"]),
        # a table of the model that is read at an index is an embedding
        (lambda net, i: net.a(net.table.weight[i]), ["table.weight", "Linear | 8→8"]),
        (lambda net, i: net.rates[i + 1], ["rates"]),
        (lambda net, i: net.rates.gather(0, i[0] % 4), ["rates"]),
        # but not if it is the weight of a layer: that of one expert, for example
        (
            lambda net, i: F.linear(net.table(i), net.experts[(i[0, 1] + 1) % 4]),
            ["Embedding | 8→8", "Linear"],
        ),
        (lambda net, i: i[:, net.order], []),
    ],
)
def test_whole_numbers_may_be_data_as_well(run, texts):
    net = Net(run, a=nn.Linear(8, 8), table=nn.Embedding(8, 8), order=torch.arange(8).flip(0))
    net.register_buffer("rates", torch.rand(9))
    net.experts = weight(4, 8, 8)
    assert boxes(drawn(net, torch.arange(8).expand(2, 8))) == texts


@pytest.mark.parametrize(
    ("run", "texts"),
    [
        # as a slice, it has no box
        (lambda net, x: x[..., net.even], []),
        (lambda net, x: x[..., [3, 1]], []),
        (lambda net, x: x[..., ::2], []),
        (lambda net, x: x[:, torch.arange(8).flip(0)], []),
        (lambda net, x: x[:, torch.ones(8, 8).triu().bool()], []),
        # a formula tells one part from another
        (lambda net, x: x[..., net.even] - x[..., net.odd], ["− | x_{1} − x_{2}"]),
        (lambda net, x: x[..., net.even] - x[..., net.even], ["− | x − x"]),
        (lambda net, x: x - x[..., net.order], ["− | x − x_{1}"]),
        (lambda net, x: x[..., net.order > 3] * x[..., net.order < 4], ["× | x_{1}·x_{2}"]),
        (
            lambda net, x: (x[:, net.pairs[0]] - x[:, net.pairs[1]]).pow(2).sum(-1),
            ["sum((x_{1} − x_{2})²)"],
        ),
    ],
)
def test_what_the_model_always_picks_is_a_part_of_a_tensor(run, texts):
    net = Net(run)
    net.register_buffer("even", torch.arange(0, 8, 2))
    net.register_buffer("odd", torch.arange(1, 8, 2))
    net.register_buffer("order", torch.arange(8).flip(0))
    net.pairs = torch.triu_indices(8, 8, 1)
    assert boxes(drawn(net, words())) == texts


@pytest.mark.parametrize(
    ("run", "texts"),
    [
        # to a type that can hold every number, or for an index: nothing to see
        (lambda net, x: net.a(x.double().float().type_as(x)), ["Linear | 8→8"]),
        (lambda net, x: net.a((x > 0).long().float()), ["x > 0", "Linear | 8→8"]),
        (lambda net, x: net.table(x.long().abs() % 8), ["Embedding | 8→8"]),
        (lambda net, x: x.masked_fill(x.bool(), 0), ["masked_fill"]),
        # else it changes the numbers
        (lambda net, x: net.a(x.long().float()), ["trunc", "Linear | 8→8"]),
        (lambda net, x: net.a(x.to(torch.int).to(torch.float32)), ["trunc", "Linear | 8→8"]),
        (lambda net, x: (x * 255).long() / 255, ["trunc(255·x) / 255"]),
        (lambda net, x: net.a(x) * x.bool(), ["Linear | 8→8", "x ≠ 0", "×"]),
        # these change nothing at all
        (lambda net, x: net.a(+x.cpu().contiguous().requires_grad_()), ["Linear | 8→8"]),
        (lambda net, x: torch.atleast_3d(net.a(x)).squeeze_(0), ["Linear | 8→8"]),
    ],
)
def test_a_change_of_type_is_a_box_if_it_changes_the_numbers(run, texts):
    net = Net(run, a=nn.Linear(8, 8), table=nn.Embedding(8, 8))
    assert boxes(drawn(net, words())) == texts


# --------------------------------------------------------------------------- modules


@pytest.mark.parametrize(
    ("module", "category", "text"),
    [
        (own("Center", lambda net, x: x - x.mean(-1, keepdim=True)), C.MODULE, "Center"),
        (own("Shift", lambda net, x: x + net.w, w=weight(8)), C.MODULE, "Shift"),
        (own("MyNorm", lambda net, x: x / x.std(-1, keepdim=True)), C.NORM, "MyNorm"),
        (own("AvgPool", lambda net, x: x.mean(1, keepdim=True)), C.RESAMPLE, "AvgPool"),
        (own("Fourier", lambda net, x: torch.cat([x.sin(), x], -1)), C.EMBEDDING, "Fourier"),
        (own("Bend", lambda net, x: x.clamp(min=0) ** 2), C.ACTIVATION, "Bend"),
        # but not with a layer inside, nor if it is no more than an activation
        (
            own("Head", lambda net, x: net.f(x) * 2, f=nn.Linear(8, 4)),
            C.LINEAR,
            "Linear | 8→4, × 2",
        ),
        (own("Squash", lambda net, x: torch.tanh(x)), C.ACTIVATION, "tanh"),
    ],
)
def test_a_module_without_layers_is_a_layer(module, category, text):
    figure = drawn(Net(lambda net, x: net.own(x), own=module), words())
    (box,) = [n for n in figure.nodes if n.category is not C.IO]
    assert (says(box), box.category) == (text, category)


def test_a_module_that_picks_the_weights_of_a_layer_has_a_layer_inside():
    """So it stays open, unlike one that picks entries of the data."""
    choice = own("Experts", lambda net, x, i: F.linear(x, net.w[i[0]]).relu(), w=weight(4, 8, 8))
    net = Net(lambda net, x, i: net.own(x, i), own=choice)
    assert boxes(drawn(net, words(), torch.tensor([2, 1]))) == ["Linear | ReLU"]
    order = own("Reorder", lambda net, x: x[..., net.order] @ x.mT)
    order.register_buffer("order", torch.arange(8).flip(0))
    assert boxes(drawn(Net(lambda net, x: net.own(x), own=order), words())) == ["Reorder"]


def test_positions_added_in_a_module_are_drawn_as_a_sum():
    """The figure of a Transformer shows where they come in."""
    positions = own("Positions", lambda net, x: x + net.pe[: x.size(1)], pe=weight(20, 8))
    figure = drawn(Net(lambda net, x: net.own(x), own=positions), words())
    assert boxes(figure) == ["pe", "+"] and figure.nodes[1].category is C.TENSOR


def test_an_own_activation_joins_the_layer_before_it():
    swish = own("Swish", lambda net, x: x * torch.sigmoid(x))
    net = nn.Sequential(nn.Linear(8, 8), swish, nn.Linear(8, 4))
    assert boxes(drawn(net, words())) == ["Linear | 8→8, Swish", "Linear | 8→4"]


def test_a_module_that_makes_a_mask_does_not_show():
    """The wire to where it is used leads from the ids."""

    def mask(net, ids):
        later = torch.ones(ids.size(1), ids.size(1)).triu(1).bool()
        return (ids == 0)[:, None] | later

    def run(net, ids):
        x = net.embed(ids)
        return (x @ x.mT).masked_fill(net.mask(ids), -math.inf).softmax(-1)

    net = Net(run, embed=nn.Embedding(50, 8), mask=own("Mask", mask))
    figure = drawn(net, torch.randint(0, 50, (1, 6)))
    assert boxes(figure) == ["Embedding | 50→8", "MatMul", "masked_fill | Softmax"]
    assert {e.source for e in figure.in_edges(figure.nodes[3].id)} == {"n0", figure.nodes[2].id}


# --------------------------------------------------------------------------- whole networks

BLOCK = "LayerNorm; Attention; +; LayerNorm; Linear | 32→64, GELU; Linear | 64→32; +"
ODE = "Linear | 32→64, Tanh; Linear | 64→32; +"
SHOWN = {
    "causal_decoder": "Embedding | 50→32; Sinusoid; "
    f"{BLOCK.replace('LayerNorm', 'RMSNorm')}; Linear | 32→50",
    "padded_encoder": f"x = 0; Embedding | 50→32; {BLOCK}; "
    "sum(¬x·y) / max(sum(¬x), 1); Linear | 32→2",
    "last_word": "Embedding | 50→32; GRU | 32 hidden; getitem; Linear | 32→2",
    "rotary_attention": "Linear | 32→32; Linear | 32→32; Linear | 32→32; "
    "Rotary; ×; −x_{2} ‖ x_{1}; ×; +; Rotary; ×; −x_{2} ‖ x_{1}; ×; +; "
    "MatMul | ÷ 2.828, Softmax; MatMul; Flatten",
    "time_conditioned": "Conv 3×3 | 16; TimeEmbedding; Linear | 32→32, SiLU; Linear | 32→16; "
    "+ | SiLU; Conv 3×3 | 3",
    "preconditioned": "x² + 0.25; × 0.25; ÷ | y / x; √x; ÷; Conv 3×3 | 16, SiLU; Conv 3×3 | 3; "
    "× | × 0.5; √x; ÷; +",
    "excite_and_pool": "Conv 3×3 | 16, ReLU; mean; Linear | 16→4, ReLU; Linear | 4→16, Sigmoid; "
    "×; GeM; Linear | 16→10",
    "styled": "Conv 3×3 | 16; x / √(mean(x²) + 1e-8); (x − mean(x)) / std(x); std; ×; mean; +; "
    "Conv 3×3 | 3",
    "own_activations": "Linear | 32→32, x·sigmoid(x); Linear | 32→64, Swish; "
    "Linear | 64→32, × 30, sin; Linear | 32→4",
    "contrastive": "Linear | 32→16; Linear | 32→16; x / norm(x); exp(scale)·x / norm(x); MatMul",
    "cosine": "Linear | 32→16; Linear | 32→16; √sum(x²)·√sum(y²) + 1e-8; sum(x·y); ÷ | y / x",
    "layer_scaled": "LayerNorm; Linear | 32→32, GELU, × scales; +",
    "scaled_residual": "Linear | 32→32, ReLU, × 0.1; + | × 0.7071; Linear | 32→4",
    "runge_kutta": f"{ODE} | x + 0.05·y; {ODE} | x + 0.05·y; {ODE} | x + 0.1·y; "
    f"{ODE} | x + 2·y + 2·z + u, × 0.01667; +",
    "highway": "Linear | 32→32, Sigmoid; Linear | 32→32, ReLU; ×; 1 − x; ×; +",
    "vector_quantised": "Linear | 32→8; sum(x²); × 2; codes.weight; MatMul; sum(codes.weight²); "
    "+ | x − y + z; argmin; Embedding | 16→8; − | y − x; +; Linear | 8→32",
    "capsule": "Linear | 32→32; 8 operations | sum, sqrt; Linear | 32→4",
}


@pytest.mark.parametrize("name", HANDWRITTEN)
def test_networks_as_people_write_them(name):
    make, example = HANDWRITTEN[name]
    torch.manual_seed(0)
    inputs = example()
    assert boxes(drawn(make(), *(inputs if isinstance(inputs, tuple) else (inputs,)))) == (
        SHOWN[name].split("; ")
    )


@pytest.mark.parametrize("name", [*HANDWRITTEN, *REFERENCE])
def test_the_operator_level_hides_nothing(name):
    make, example = {**HANDWRITTEN, **REFERENCE}[name]
    torch.manual_seed(0)
    graph = trace(make().eval(), example())
    shown = simplify(graph, "operators")
    assert [n.id for n in shown.nodes] == [n.id for n in graph.nodes]
    if name == "highway":
        assert "1 − x" in boxes(shown)  # not ``rsub 1``


@pytest.mark.parametrize("name", REFERENCE)
def test_figures_of_the_reference_models_are_true(name):
    make, example = REFERENCE[name]
    graph = trace(make().eval(), example())
    check_figure(graph, simplify(graph, fold_layers=False, fold_time=False))


# --------------------------------------------------------------------------- random programs


@torch.no_grad()
def check_program(seed: int) -> bool:
    """Compare a program with its figure. False if a box says only how many operations it has."""
    program = Program(seed).eval()
    graph = trace(program, tuple(program.inputs))
    check_figure(graph, simplify(graph, fold_layers=False, fold_time=False))
    try:
        results = compute(simplify(graph), program, program.inputs)
    except Unreadable:
        return False
    for result, expected in zip(results, program(*program.inputs), strict=True):
        assert result.shape == expected.shape
        difference = (result - expected).abs().max()
        assert difference < 5e-3 * (1 + expected.abs().max()), f"off by {difference:.3g}"
    return True


@pytest.mark.parametrize("first", range(0, 1200, 100))
def test_a_figure_says_what_the_network_computes(first):
    readable = 0
    for seed in range(first, first + 100):
        try:
            readable += check_program(seed)
        except AssertionError as error:
            raise AssertionError(f"Program({seed}): {error}") from error
    assert readable >= 90


@pytest.mark.parametrize("first", range(0, 600, 100))
def test_no_data_is_taken_for_an_index(first):
    for seed in range(first, first + 100):
        program = Choices(seed).eval()
        graph = trace(program, tuple(program.inputs))
        try:
            check_figure(graph, simplify(graph, fold_layers=False, fold_time=False))
        except AssertionError as error:
            raise AssertionError(f"Choices({seed}): {error}") from error


def changed(graph: Graph, node_id: str, **fields) -> Graph:
    nodes = [dataclasses.replace(n, **fields) if n.id == node_id else n for n in graph.nodes]
    return dataclasses.replace(graph, nodes=tuple(nodes))


def test_the_checks_find_what_is_wrong():
    """One that never fails would prove nothing."""

    def run(net, x):
        h = net.a(x) * 0.5
        long = (h.exp() / (1 + h**2) - 3 * h.sin() / (2 + h.abs())).sqrt() * h**3
        return x + long

    net = Net(run, a=nn.Linear(8, 8))
    graph = trace(net.eval(), words())
    figure = simplify(graph)
    check_figure(graph, figure)
    linear, long, add = (n for n in figure.nodes if n.category is not C.IO)
    assert says(linear) == "Linear | 8→8, × 0.5" and says(long).startswith("13 operations")
    wrong = {
        "is wired to": dataclasses.replace(figure, edges=figure.edges[1:]),
        "tells of": changed(figure, linear.id, params={}),
        "stands for 13": changed(figure, long.id, label="12 operations"),
        "is hidden": dataclasses.replace(
            figure,
            nodes=tuple(n for n in figure.nodes if n is not linear),
            edges=tuple(
                dataclasses.replace(e, source="n0") if e.source == linear.id else e
                for e in figure.edges
                if e.target != linear.id
            ),
        ),
    }
    for message, other in wrong.items():
        with pytest.raises(AssertionError, match=message):
            check_figure(graph, other)
    net, x = Net(lambda net, x: x / 4 + net.a(x), a=nn.Linear(8, 8)), words()
    figure = simplify(trace(net.eval(), x))
    with torch.no_grad():
        (right,) = compute(figure, net, [x])
        assert torch.allclose(right, net(x), atol=1e-5)
        (add,) = (n for n in figure.nodes if n.category is C.MERGE)
        (off,) = compute(changed(figure, add.id, params={}), net, [x])  # without its note
        assert not torch.allclose(off, net(x), atol=1e-2)
