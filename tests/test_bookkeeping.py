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
from figure_texts import boxes, drawn, own, says, weight, words  # noqa: E402
from formula_reader import Unreadable, compute  # noqa: E402
from models.handwritten import HANDWRITTEN, Net  # noqa: E402
from random_arithmetic import Program  # noqa: E402
from random_choices import Choices  # noqa: E402
from torch import nn  # noqa: E402

from tensorgami.importers.torch import trace  # noqa: E402
from tensorgami.ir import Graph  # noqa: E402
from tensorgami.transforms import simplify  # noqa: E402
from tensorgami.vocabulary import OpCategory as C  # noqa: E402

# --------------------------------------------------------------------------- formulas


@pytest.mark.parametrize(
    ("run", "text"),
    [
        (lambda x: 1 - x, "1 − x"),
        (
            lambda x: (x - x.mean(-1, keepdim=True)) / (x.var(-1, keepdim=True) + 1e-5).sqrt(),
            "(x − mean(x)) / √(var(x) + 1e-5)",
        ),
        (lambda x: torch.cat([-x.chunk(2, -1)[1], x.chunk(2, -1)[0]], -1), "−x_{2} ‖ x_{1}"),
        (lambda x: F.pad(x, (1, 0)) - F.pad(x, (0, 1)), "−"),  # no formula tells them apart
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
        (lambda x, y: y - x, ["− | y − x"]),
        (lambda x, y: (x + 2 * y - x.exp()) / 6, ["exp", "+ | x + 2·y − z, ÷ 6"]),
        (lambda x, y: x * y + (1 - x) * y, ["×", "1 − x", "×", "+"]),
    ],
)
def test_where_tensors_meet(run, texts):
    assert boxes(drawn(Net(lambda net, x, y: run(x, y)), words(), words())) == texts


@pytest.mark.parametrize(
    ("run", "texts"),
    [
        (lambda x: x.max(-1).indices * 2 + 1, ["argmax", "2·x + 1"]),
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


# --------------------------------------------------------------------------- masks, constants


@pytest.mark.parametrize(
    ("run", "texts"),
    [
        # how a choice is made of indices and masks is no box
        (
            lambda net, x: x[torch.arange(2), (x[..., 0] > 0).sum(1) - 1],
            ["x > 0", "Select | by index"],
        ),
        (lambda net, x: net.a(x) * ~(x > 0), ["Linear | 8→8", "¬(x > 0)", "×"]),
        # or what has no numbers
        (lambda net, x: torch.cat([x[:, :0], net.a(x)], 1), ["Linear | 8→8"]),
    ],
)
def test_masks_indices_and_constants_are_no_boxes(run, texts):
    net = Net(run, a=nn.Linear(8, 8), table=nn.Embedding(8, 8))
    assert boxes(drawn(net, words())) == texts


@pytest.mark.parametrize(
    ("run", "texts"),
    [
        (lambda net, i: i.scatter(1, i % 8, i * 3), ["× 3", "Replace | by index"]),
        # unless that is an index as well
        (lambda net, i: net.table(torch.where(i > 5, i - 5, i)), ["Embedding | 8→8"]),
        # but not if it is the weight of a layer: that of one expert, for example
        (
            lambda net, i: F.linear(net.table(i), net.experts[(i[0, 1] + 1) % 4]),
            ["Embedding | 8→8", "Linear | 8→8"],
        ),
    ],
)
def test_whole_numbers_may_be_data_as_well(run, texts):
    net = Net(run, a=nn.Linear(8, 8), table=nn.Embedding(8, 8), order=torch.arange(8).flip(0))
    net.register_buffer("rates", torch.rand(9))
    net.experts = weight(4, 8, 8)
    assert boxes(drawn(net, torch.arange(8).expand(2, 8))) == texts


def test_what_the_model_always_picks_is_a_part_of_a_tensor():
    """As a slice is, which has no box."""
    i, j = torch.triu_indices(8, 8, 1)
    net = Net(lambda net, x: (x[:, i] - x[:, j]).pow(2).sum(-1))
    assert boxes(drawn(net, words())) == ["sum((x_{1} − x_{2})²)"]


def test_a_change_of_type_is_a_box_if_it_changes_the_numbers():
    net = Net(lambda net, x: net.a(x.long().float()), a=nn.Linear(8, 8))
    assert boxes(drawn(net, words())) == ["trunc", "Linear | 8→8"]
    net = Net(lambda net, x: net.a(x.double().float().type_as(x)), a=nn.Linear(8, 8))
    assert boxes(drawn(net, words())) == ["Linear | 8→8"]


# --------------------------------------------------------------------------- modules


@pytest.mark.parametrize(
    ("module", "category", "text"),
    [
        (own("MyNorm", lambda net, x: x / x.std(-1, keepdim=True)), C.NORM, "MyNorm"),
        # but not with a layer inside, nor if it is no more than an activation
        (
            own("Head", lambda net, x: net.f(x) * 2, f=nn.Linear(8, 4)),
            C.LINEAR,
            "Linear | 8→4, × 2",
        ),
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
    assert boxes(drawn(net, words(), torch.tensor([2, 1]))) == ["Linear | 8→8, ReLU"]
    order = own("Reorder", lambda net, x: x[..., net.order] @ x.mT)
    order.register_buffer("order", torch.arange(8).flip(0))
    assert boxes(drawn(Net(lambda net, x: net.own(x), own=order), words())) == ["Reorder"]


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
    assert boxes(figure) == ["Embedding | 50→8", "MatMul", "Mask | with −∞, Softmax"]
    assert {e.source for e in figure.in_edges(figure.nodes[3].id)} == {"n0", figure.nodes[2].id}


# --------------------------------------------------------------------------- whole networks

ODE = "Linear | 32→64, Tanh; Linear | 64→32; +"
SHOWN = {
    "excite_and_pool": "Conv 3×3 | 16, ReLU; Mean pooling; Linear | 16→4, ReLU; "
    "Linear | 4→16, Sigmoid; ×; GeM; Linear | 16→10",
    "styled": "Conv 3×3 | 16; x / √(mean(x²) + 1e-8); (x − mean(x)) / std(x); std; ×; mean; +; "
    "Conv 3×3 | 3",
    "own_activations": "Linear | 32→32, x·sigmoid(x); Linear | 32→64, Swish; "
    "Linear | 64→32, × 30, sin; Linear | 32→4",
    "cosine": "Linear | 32→16; Linear | 32→16; √sum(x²)·√sum(y²) + 1e-8; sum(x·y); ÷ | y / x",
    "runge_kutta": f"{ODE} | x + 0.05·y; {ODE} | x + 0.05·y; {ODE} | x + 0.1·y; "
    f"{ODE} | x + 2·y + 2·z + u, × 0.01667; +",
}


@pytest.mark.parametrize("name", SHOWN)
def test_networks_as_people_write_them(name):
    make, example = HANDWRITTEN[name]
    torch.manual_seed(0)
    inputs = example()
    assert boxes(drawn(make(), *(inputs if isinstance(inputs, tuple) else (inputs,)))) == (
        SHOWN[name].split("; ")
    )


def test_the_operator_level_hides_nothing():
    make, example = HANDWRITTEN["cosine"]
    graph = trace(make().eval(), example())
    shown = simplify(graph, "operators")
    assert [n.id for n in shown.nodes] == [n.id for n in graph.nodes]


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


def test_a_figure_says_what_the_network_computes():
    readable = 0
    for seed in range(100):
        try:
            readable += check_program(seed)
        except AssertionError as error:
            raise AssertionError(f"Program({seed}): {error}") from error
    assert readable >= 90


def test_no_data_is_taken_for_an_index():
    for seed in range(400, 500):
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
