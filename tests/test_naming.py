"""What the boxes of functions are called: what an operation does here, where its name in PyTorch is
one for programmers. And writing into a tensor part by part, which is putting the parts together."""

from __future__ import annotations

import itertools
import random

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
from figure_checks import check_figure  # noqa: E402
from figure_texts import boxes, drawn, own, weight, words  # noqa: E402
from models.handwritten import Net  # noqa: E402
from torch import nn  # noqa: E402

from tensorgami.importers.torch import trace  # noqa: E402
from tensorgami.ir import RUN, GraphBuilder  # noqa: E402
from tensorgami.transforms import simplify  # noqa: E402
from tensorgami.transforms.cleanup import RemoveConstants  # noqa: E402
from tensorgami.vocabulary import FOURIER, EdgeKind  # noqa: E402
from tensorgami.vocabulary import OpCategory as C  # noqa: E402

LINEAR = "Linear | 8→8"


def table() -> torch.Tensor:
    """Eight nodes with eight features."""
    return torch.randn(8, 8)


def where() -> torch.Tensor:
    return torch.tensor([3, 1, 1, 0, 7, 5, 6, 4])


def mask() -> torch.Tensor:
    return torch.rand(8, 8) > 0.5


def picture() -> torch.Tensor:
    return torch.randn(1, 3, 16, 16)


def network(run) -> Net:
    return Net(run, a=nn.Linear(8, 8), b=nn.Linear(8, 8), token=weight(8), scale=weight(1))


def put(x: torch.Tensor, where_, new) -> torch.Tensor:
    x[where_] = new
    return x


# --------------------------------------------------------------------------- pick, write, mask


@pytest.mark.parametrize(
    ("run", "inputs", "texts"),
    [
        (
            lambda n, x, i: torch.zeros(8, 8).scatter(1, i[:, None], 1) + n.a(x),
            (table, where),
            ["One-hot", LINEAR, "+"],
        ),
        (
            lambda n, x, m: torch.where(m, torch.zeros_like(x), n.a(x)),
            (table, mask),
            [LINEAR, "Mask | with 0"],
        ),
        (
            lambda n, x, m: torch.where(m, n.token, n.a(x)),
            (table, mask),
            [LINEAR, "Replace | by mask, with token"],
        ),
        # a list of places, and another number than 1
        (
            lambda n, x: n.b(put(n.a(x), [0, 2], n.token)),
            (table,),
            [LINEAR, "Replace | by index, with token", LINEAR],
        ),
        (
            lambda n, x, i: n.b(put(n.a(x), i != 0, n.token)),
            (table, where),
            [LINEAR, "Replace | by mask, with token", LINEAR],
        ),
    ],
)
def test_entries_are_selected_replaced_or_masked(run, inputs, texts):
    assert boxes(drawn(network(run), *(make() for make in inputs))) == texts


def added_to(x: torch.Tensor, where_, new) -> torch.Tensor:
    x[where_] += new
    return x


def added_and_read(net, x, i):
    out = net.a(x)
    before = out[i]
    out[i] = before + net.b(x)
    return net.b(out) + before


@pytest.mark.parametrize(
    ("run", "texts"),
    [
        (lambda n, x, i: added_to(n.a(x), i, n.b(x)), [LINEAR, LINEAR, "+ | by index"]),
        # only if that is all that happens to these rows
        (
            added_and_read,
            [LINEAR, "Select | by index", LINEAR, "+", "Replace | by index", LINEAR, "+"],
        ),
    ],
)
def test_rows_that_are_added_to_are_one_sum(run, texts):
    """``out[rows] += x`` is three operations to PyTorch: take, add, put back."""
    assert boxes(drawn(network(run), table(), where())) == texts


@pytest.mark.parametrize(
    ("run", "text", "category"),
    [
        (lambda h, i: torch.zeros(8, 8).index_add(0, i, h), "Aggregate | sum", C.RESAMPLE),
        (
            lambda h, i: h.index_reduce(0, i, h * 1.5, "amax", include_self=False),
            "Aggregate | max",
            C.RESAMPLE,
        ),
        (lambda h, i: h.index_add(0, i, h.relu()), "+ | by index", C.MERGE),
    ],
)
def test_what_goes_to_the_same_node_is_aggregated(run, text, category):
    """``index_add`` is how a graph network sums up what its edges bring."""
    graph = drawn(network(lambda n, x, i: run(n.a(x), i)), table(), where())
    box = graph.in_edges(graph.outputs[0].id)[0].source
    assert boxes(graph)[-1] == text and graph.node(box).category is category


def test_a_graph_network_says_what_it_does():
    def conv(net, x, edges):
        source, target = edges
        sent = net.message(torch.cat([x[source], x[target]], 1)).relu()
        got = torch.zeros_like(x).index_add(0, target, sent)
        degree = torch.bincount(target, minlength=len(x)).clamp(min=1)
        return net.update(torch.cat([x, got / degree[:, None]], 1))

    net = Net(conv, message=nn.Linear(16, 8), update=nn.Linear(16, 4))
    graph = drawn(net, table(), torch.stack([where(), where().flip(0)]))
    assert boxes(graph) == [
        "Select | by index",
        "Select | by index",
        "‖",
        "Linear | 16→8, ReLU",
        "Aggregate | sum",
        "Count | max(x, 1)",
        "÷",
        "‖",
        "Linear | 16→4",
    ]
    assert C.OTHER not in {n.category for n in graph.nodes}


# --------------------------------------------------------------------------- pooling


@pytest.mark.parametrize(
    ("run", "text"),
    [
        (lambda h: h.mean(1), "Mean pooling"),  # one number of each feature, for all words
        (lambda h: h.max(-1).indices, "argmax"),
        (lambda h: (h**2).mean(1), "mean(x²)"),  # what is averaged is no tensor of the figure
    ],
)
def test_reductions_that_leave_features_are_poolings(run, text):
    graph = drawn(network(lambda n, x: run(n.a(x))), words())
    assert boxes(graph) == [LINEAR, text]
    assert (graph.nodes[-2].category is C.RESAMPLE) == ("ooling" in text)


# --------------------------------------------------------------------------- the rest


@pytest.mark.parametrize(
    ("run", "make", "texts"),
    [
        (lambda n, x: F.interpolate(x, size=(4, 4)), picture, ["Downsample"]),
        (lambda n, x: F.pad(x, (1, 1, 1, 1), mode="reflect"), picture, ["Pad | reflect"]),
        (lambda n, x: torch.roll(x, (2, -2), (2, 3)), picture, ["Shift | 2, −2"]),
        (lambda n, x: x.repeat_interleave(2, 1), picture, ["Repeat each | ×2"]),
        (lambda n, x: torch.matrix_exp(n.a(x)), words, [LINEAR, "Matrix exp"]),
        (lambda n, x: x @ torch.empty(8, 8).normal_(0, 0.1), words, ["ε ~ N(0, 0.1²·I)", "MatMul"]),
        (lambda n, x: x + torch.empty(8).uniform_(-1, 1), words, ["U(−1, 1)", "+"]),
        (
            lambda n, x: torch.einsum("i,j->ij", n.a(x[0, 0]), x[0, 1]),
            words,
            [LINEAR, "Outer product"],
        ),
        (lambda n, x: torch.einsum("bij->bji", n.a(x)), words, [LINEAR, "einsum | bij->bji"]),
    ],
)
def test_functions_have_the_names_that_people_use(run, make, texts):
    assert boxes(drawn(network(run), make())) == texts


def test_fourier_transforms_have_a_category():
    graph = drawn(Net(lambda net, x: torch.fft.irfft2(x)), words())
    (box,) = (n for n in graph.nodes if n.category is not C.IO)
    assert boxes(graph) == ["Inverse FFT | 2D"] and box.category is FOURIER


def test_a_spectral_layer_has_no_other_operation():
    def spectral(net, x):
        modes = torch.fft.rfft2(x)
        kept = torch.zeros(1, 4, 16, 9, dtype=torch.cfloat)
        kept[:, :, :6, :6] = torch.einsum("bixy,ioxy->boxy", modes[:, :, :6, :6], net.low)
        kept[:, :, -6:, :6] = torch.einsum("bixy,ioxy->boxy", modes[:, :, -6:, :6], net.high)
        return torch.fft.irfft2(kept, s=(16, 16)) + net.skip(x)

    corner = (3, 4, 6, 6)
    low, high = (nn.Parameter(torch.randn(corner, dtype=torch.cfloat)) for _ in range(2))
    graph = drawn(Net(spectral, low=low, high=high, skip=nn.Conv2d(3, 4, 1)), picture())
    assert boxes(graph) == [
        "FFT | 2D",
        "Crop | → 6×6",  # the lowest frequencies
        "MatMul | low",
        "Crop | → 6×6",
        "MatMul | high",
        "‖",
        "Inverse FFT | 2D",
        "Conv 1×1 | 4",
        "+",
    ]


@pytest.mark.parametrize(
    ("run", "make", "text"),
    [
        (lambda n, x: F.conv_transpose2d(x, n.c, groups=3), picture, "ConvT 3×5 | 6, g3"),
        (lambda n, x: torch.addmm(n.b, x[0], n.t), words, "Linear | 8→4"),
        (lambda n, x: torch.addmm(x[1, :, :4], x[0], n.t), words, "addmm"),
        (lambda n, x: torch.embedding(n.m, x[0].long() % 4), words, "Embedding | 4→8"),
    ],
)  # fmt: skip
def test_layers_that_are_functions_have_the_sizes_of_their_weight(run, make, text):
    net = Net(
        run, w=weight(8, 3, 3, 5), c=weight(3, 2, 3, 5), m=weight(4, 8), t=weight(8, 4), b=weight(4)
    )
    assert boxes(drawn(net, make())) == [text]


def test_a_loop_goes_on_with_its_own_tensor_where_it_starts_from_a_constant():
    b = GraphBuilder()
    first = [b.node(start, category=C.TENSOR, outputs=[(8,)]) for start in ["linspace", "arange"]]
    box = b.node("sub", params={}, outputs=[(8,)])
    for constant in first:
        b.edge(constant, box)
    layer = b.node("Linear", category=C.LINEAR, outputs=[(8,)], module="layer")
    b.edge(box, layer)
    b.edge(layer, box, EdgeKind.STATE)
    b.output(layer)
    assert boxes(RemoveConstants().apply(b.build())) == ["linspace − x", "Linear"]


# --------------------------------------------------------------------------- put together


def test_parts_that_are_written_side_by_side_are_put_together():
    """TSM shifts some channels in time; older code fills an output part by part."""

    def shifted(net, x):
        out = torch.zeros_like(x)
        out[:, :-1, :2] = x[:, 1:, :2]
        out[:, 1:, 2:4] = x[:, :-1, 2:4]
        out[:, :, 4:] = x[:, :, 4:]
        return net.a(out)

    def every_other(net, x):
        out = torch.empty(2, 8, 16)
        out[..., ::2], out[..., 1::2] = net.a(x), net.b(x)
        return out.relu()

    def begins_with_a_token(net, x):
        out = torch.zeros(2, 9, 8)
        out[:, 0] = net.token
        out[:, 1:] = net.a(x)
        return out

    def ends_with_a_token(net, x):
        out = torch.zeros(2, 9, 8)
        out[:, -1] = net.token
        out[:, :-1] = net.a(x)
        return out.relu()

    def spelled_in_two_ways(net, x):
        out = torch.zeros(2, 8, 8)
        out[..., :4] = net.a(x)[..., :4]
        out[:, :, 4:] = net.b(x)[..., 4:]
        return out

    assert boxes(drawn(network(shifted), words())) == ["Crop | → 4", "‖", LINEAR]
    assert boxes(drawn(network(every_other), words())) == [LINEAR, LINEAR, "‖ | ReLU"]
    half = [LINEAR, "Crop | → 4"]
    assert boxes(drawn(network(spelled_in_two_ways), words())) == [*half, *half, "‖"]
    begun = drawn(network(begins_with_a_token), words())
    assert boxes(begun) == [LINEAR, "token ‖ x"] and begun.nodes[-2].params["weights"] == ("token",)
    ended = drawn(network(ends_with_a_token), words())
    assert boxes(ended) == [LINEAR, "relu(x ‖ token)"]
    assert ended.nodes[-2].params[RUN] == ("n2", "n4", "n5")  # both writes, and relu


def test_zeros_around_a_tensor_have_no_box():
    def padded(net, x):
        out = x.new_zeros(2, 12, 8)
        out[:, 2:10] = net.a(x)
        return net.b(out)

    def half_of_itself(net, x):
        h = net.a(x)
        out = torch.zeros(2, 8, 8)
        out[:, :4] = h[:, :4]
        return h + out

    def copied(net, x):
        h = net.a(x)
        out = torch.zeros(2, 8, 8)
        out[:] = h
        return h + out

    def first_word_twice(net, x):
        h = net.a(x[:, :1])
        out = torch.zeros(2, 8, 8)
        out[:, :1] = h
        return h + out

    assert boxes(drawn(network(padded), words())) == [LINEAR, LINEAR]
    # but the wire remembers them: this is not 2·x
    assert boxes(drawn(network(half_of_itself), words())) == [LINEAR, "+ | x + x_{1}"]
    assert boxes(drawn(network(first_word_twice), words())) == [LINEAR, "+"]
    assert boxes(drawn(network(copied), words())) == [LINEAR, "+ | x + x"]


def test_what_is_written_over_another_part_is_a_replacement():
    def over(net, x):
        out = torch.zeros(2, 8, 12)
        out[..., :8] = net.a(x)
        out[..., 4:] = net.b(x)
        return out.relu()

    def read_between(net, x):
        out = torch.zeros(2, 8, 16)
        out[..., :8] = net.a(x)
        out[..., 8:] = net.b(out[..., :8])
        return out.relu()

    def over_the_last(net, x):
        out = torch.zeros(2, 8, 8)
        out[:] = net.a(x)
        out[:, -1] = net.token
        return out

    def into_ones(net, x):
        out = torch.ones(2, 12, 8)
        out[:, 2:10] = net.a(x)
        return out

    def turned_between(net, x):
        out = torch.zeros(2, 8, 8)
        out[:, :4] = net.a(x)[:, :4]
        out = out.transpose(1, 2).contiguous()
        out[:, 4:] = net.b(x)[:, 4:]
        return out

    assert boxes(drawn(network(over), words())) == [LINEAR, LINEAR, "Replace | […, 4:], ReLU"]
    assert boxes(drawn(network(over_the_last), words())) == [
        *(LINEAR, "Replace | [:, -1], with token")
    ]
    assert boxes(drawn(network(into_ones), words())) == [LINEAR, "Replace | [:, 2:10]"]
    assert boxes(drawn(network(turned_between), words())) == [LINEAR, LINEAR, "Replace | [:, 4:]"]
    assert boxes(drawn(network(read_between), words())) == [
        *(LINEAR, "Crop | → 8", LINEAR, "Replace | […, 8:], ReLU")
    ]


def test_a_loop_may_write_its_state():
    """It starts from a constant, which has no wire: here the later passes know better."""

    def loop(net, x):
        h = torch.zeros(2, 8, 8)
        for _ in range(4):
            both = torch.zeros(2, 16, 8)
            both[:, :8], both[:, 8:] = h, x
            h = net.a(both)[:, :8]
        return h

    graph = simplify(trace(network(loop), words()))
    assert boxes(graph) == ["‖", LINEAR]
    kinds = {graph.node(e.source).op: e.kind for e in graph.in_edges(graph.nodes[1].id)}
    assert kinds == {"Linear": EdgeKind.STATE, "input": EdgeKind.DATA}


@pytest.mark.parametrize("seed", range(2))
def test_parts_stand_in_the_order_of_their_places(seed):
    """Whichever is written first. What is written over a part replaces it, and so does all that
    comes later."""
    rng = random.Random(seed)
    cuts = sorted(rng.sample(range(1, 24), rng.randint(1, 4)))
    places = [*zip([0, *cuts], [*cuts, 24], strict=True)]
    if rng.random() < 0.3:  # leave one out: zeros are no part
        places.remove(rng.choice(places))
    if rng.random() < 0.4:  # one begins earlier, maybe inside another one
        k = rng.randrange(len(places))
        places[k] = max(places[k][0] - 1, 0), places[k][1]
    rng.shuffle(places)
    axis = rng.choice((0, 1))

    def run(net, x):
        out = torch.zeros(24, 24)
        for k, (start, end) in enumerate(places):
            part = getattr(net, f"part{k}")(x)
            out[(slice(None),) * axis + (slice(start, end),)] = part if axis else part.T
        return out.tanh()

    net = Net(run, **{f"part{k}": nn.Linear(8, b - a) for k, (a, b) in enumerate(places)})
    traced = trace(net, torch.randn(24, 8))
    graph = simplify(traced, fold_layers=False)
    check_figure(traced, graph)

    parts, over = [*places], []
    while any(a < d and c < b for (a, b), (c, d) in itertools.combinations(parts, 2)):
        over.insert(0, parts.pop())
    layers = [f"Linear | 8→{b - a}" for a, b in places]
    texts = [*layers[: len(parts)], *(["‖"] if len(parts) > 1 else [])]
    for layer, (a, b) in zip(layers[len(parts) :], over, strict=True):
        texts += [layer, f"Replace | [{':, ' * axis}{a}:{b}]"]
    assert boxes(graph) == [*texts[:-1], f"{texts[-1]}{', ' if '|' in texts[-1] else ' | '}tanh"]
    for box in (n for n in graph.nodes if n.op == "cat"):
        order = [int(graph.node(e.source).module[4:]) for e in graph.in_edges(box.id)]
        assert [places[k] for k in order] == sorted(parts)


# --------------------------------------------------------------------------- custom layers


def test_a_custom_layer_has_the_colour_of_what_it_holds():
    aggregate = own("MeanAggregator", lambda net, x: x.softmax(1) @ x / x.sum(1, True))
    graph = drawn(Net(lambda net, x: net.own(x), own=aggregate), words())
    (box,) = (n for n in graph.nodes if n.category is not C.IO)
    assert (boxes(graph), box.category) == (["MeanAggregator"], C.RESAMPLE)
