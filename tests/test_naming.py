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

import tensorgami as tg  # noqa: E402
from tensorgami.importers.torch import trace  # noqa: E402
from tensorgami.ir import RUN, GraphBuilder  # noqa: E402
from tensorgami.ir.names import NAMES  # noqa: E402
from tensorgami.transforms import simplify  # noqa: E402
from tensorgami.transforms.cleanup import RemoveConstants  # noqa: E402
from tensorgami.vocabulary import FOURIER, EdgeKind  # noqa: E402
from tensorgami.vocabulary import OpCategory as C  # noqa: E402

LINEAR = "Linear | 8→8"
#: bias, stride, padding, dilation, transposed, output_padding, groups
AS_EXPORTED = (None, (1, 1), (1, 1), (1, 1), False, (0, 0), 1)
GRID = torch.linspace(0, 1, 8)
TRIANGLE = torch.ones(8, 8).tril().bool()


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
        (lambda n, x, i: n.a(x)[i], (table, where), [LINEAR, "Select | by index"]),
        (
            lambda n, x, i: n.a(x).gather(0, i[:, None]),
            (table, where),
            [LINEAR, "Select | by index"],
        ),
        (lambda n, x, m: n.a(x)[m], (table, mask), [LINEAR, "Select | by mask"]),
        (
            lambda n, x, i: n.b(put(n.a(x), i, x)),
            (table, where),
            [LINEAR, "Replace | by index", LINEAR],
        ),
        (
            lambda n, x: n.b(put(n.a(x), (slice(None), 0), n.token)),
            (words,),
            [LINEAR, "Replace | [:, 0], with token", LINEAR],
        ),
        (lambda n, x: put(n.a(x), (..., 0), 1), (words,), [LINEAR, "Replace | […, 0], with 1"]),
        (
            lambda n, x, i: put(torch.zeros(8, 8), i, n.a(x)).relu(),
            (table, where),
            [LINEAR, "Scatter | by index, ReLU"],
        ),
        (lambda n, x, i: F.one_hot(i, 8) + n.a(x), (table, where), ["One-hot", LINEAR, "+"]),
        (
            lambda n, x, i: torch.zeros(8, 8).scatter(1, i[:, None], 1) + n.a(x),
            (table, where),
            ["One-hot", LINEAR, "+"],
        ),
        (lambda n, x, m: put(n.a(x), m, 0), (table, mask), [LINEAR, "Mask | with 0"]),
        (
            lambda n, x, m: n.a(x).masked_fill(m, -torch.inf),
            (table, mask),
            [LINEAR, "Mask | with −∞"],
        ),
        (
            lambda n, x, m: n.a(x).masked_fill(m, torch.finfo(x.dtype).min),
            (table, mask),
            [LINEAR, "Mask | with −∞"],
        ),
        (lambda n, x, m: torch.where(m, n.a(x), 0.0), (table, mask), [LINEAR, "Mask | with 0"]),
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
        (lambda n, x, m: torch.where(m, n.b(x), n.a(x)), (table, mask), [LINEAR, LINEAR, "?"]),
        (lambda n, x: torch.where(TRIANGLE, n.b(x), n.a(x)), (table,), [LINEAR, LINEAR, "?"]),
        # a mask by what it is made of, and truth as a number, which counts
        (lambda n, x, i: n.a(x)[i != 0], (table, where), [LINEAR, "Select | by mask"]),
        (lambda n, x, i: n.a(x)[(i > 3).long()], (table, where), [LINEAR, "Select | by index"]),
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
        (
            lambda n, x, i: torch.zeros(8, 8).scatter(1, i[:, None], 0.5) + n.a(x),
            (table, where),
            ["Scatter | by index, with 0.5", LINEAR, "+"],
        ),
        (
            lambda n, x, i: n.a(x).index_fill(0, i, 3),
            (table, where),
            [LINEAR, "Replace | by index, with 3"],
        ),
        (
            lambda n, x: put(n.a(x), (slice(None), 0), torch.arange(8.0)),
            (table,),
            [LINEAR, "Replace | [:, 0], with arange"],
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


def added_from_others(net, x, i):
    out = net.a(x)
    out[i] = out[i.flip(0)] + net.b(x)
    return out


def added_from_the_next(net, x, i):
    out = net.a(x)
    out[:, 0] = out[:, 1] + net.b(x)[:, 0]
    return out


@pytest.mark.parametrize(
    ("run", "texts"),
    [
        (lambda n, x, i: added_to(n.a(x), i, n.b(x)), [LINEAR, LINEAR, "+ | by index"]),
        (
            lambda n, x, i: added_to(n.a(x), (slice(None), 0), n.b(x)[:, 0]),
            [LINEAR, LINEAR, "+ | by index"],
        ),
        # only if that is all that happens to these rows
        (
            added_and_read,
            [LINEAR, "Select | by index", LINEAR, "+", "Replace | by index", LINEAR, "+"],
        ),
        (added_from_others, [LINEAR, "Select | by index", LINEAR, "+", "Replace | by index"]),
        (added_from_the_next, [LINEAR, LINEAR, "+", "Replace | [:, 0]"]),
        (
            lambda n, x, i: added_to(n.a(x), i, 1),
            [LINEAR, "Select | by index, + 1", "Replace | by index"],
        ),
    ],
)
def test_rows_that_are_added_to_are_one_sum(run, texts):
    """``out[rows] += x`` is three operations to PyTorch: take, add, put back."""
    assert boxes(drawn(network(run), table(), where())) == texts


def test_rows_are_added_step_by_step_if_the_user_marked_a_step():
    net = network(lambda n, x, i: added_to(n.a(x), i, n.b(x)))
    graph = tg.draw(net, (table(), where()), overrides={"add": {"label": "update"}}).graph
    assert boxes(graph) == [*(LINEAR, LINEAR, "Select | by index", "update", "Replace | by index")]


@pytest.mark.parametrize(
    ("run", "text", "category"),
    [
        (lambda h, i: torch.zeros(8, 8).index_add(0, i, h), "Aggregate | sum", C.RESAMPLE),
        (
            lambda h, i: torch.zeros(8, 8).scatter_add(0, i[:, None].expand(-1, 8), h),
            "Aggregate | sum",
            C.RESAMPLE,
        ),
        *(
            (
                lambda h, i, how=how: torch.zeros(8, 8).scatter_reduce(
                    0, i[:, None].expand(-1, 8), h, how, include_self=False
                ),
                f"Aggregate | {name}",
                C.RESAMPLE,
            )
            for how, name in [
                ("amax", "max"),
                ("amin", "min"),
                ("mean", "mean"),
                ("prod", "product"),
            ]
        ),
        (
            lambda h, i: h.index_reduce(0, i, h * 1.5, "amax", include_self=False),
            "Aggregate | max",
            C.RESAMPLE,
        ),
        (lambda h, i: h.index_add(0, i, h.relu()), "+ | by index", C.MERGE),
        (
            lambda h, i: h.scatter_reduce(0, i[:, None].expand(-1, 8), h.relu(), "amax"),
            "Aggregate | max",
            C.RESAMPLE,
        ),
        *(
            (
                lambda h, i, alone=alone: h.scatter_reduce(
                    0, i[:, None].expand(-1, 8), h.relu(), "sum", include_self=not alone
                ),
                "Aggregate | sum" if alone else "+ | by index",
                C.RESAMPLE if alone else C.MERGE,
            )
            for alone in (False, True)
        ),
        (lambda h, i: torch.zeros(8).index_add(0, i, torch.ones(8)) * 2, "Count | × 2", C.RESAMPLE),
        (lambda h, i: torch.bincount(i, minlength=8), "Count", C.RESAMPLE),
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
        (lambda h: h.mean(1, keepdim=True), "Mean pooling"),
        (lambda h: h.max(1).values, "Max pooling"),
        (lambda h: h.amin(1), "Min pooling"),
        (lambda h: h.sum(1), "Sum pooling"),
        (lambda h: torch.cat([h.mean(1), h.amax(1)], -1), "Pooling | mean ‖ max"),
        (lambda h: torch.cat([h.mean(1), h.std(1)], -1), "Pooling | mean ‖ std"),
        (lambda h: h.argmax(-1), "argmax"),
        (lambda h: h.max(-1).indices, "argmax"),
        # no pooling: nothing is left, or only one number of each sample or word
        (lambda h: h.mean(), "mean"),
        (lambda h: h.mean((1, 2)), "mean"),
        (lambda h: h.sum(-1), "sum"),
        (lambda h: (h**2).mean(1), "mean(x²)"),  # what is averaged is no tensor of the figure
        (lambda h: h.cumsum(1), "cumsum"),
    ],
)
def test_reductions_that_leave_features_are_poolings(run, text):
    graph = drawn(network(lambda n, x: run(n.a(x))), words())
    assert boxes(graph) == [LINEAR, text]
    assert (graph.nodes[-2].category is C.RESAMPLE) == ("ooling" in text)


def test_the_mean_of_a_normalisation_is_no_pooling():
    """AdaIN takes mean and spread of the same tensor."""
    graph = drawn(
        network(lambda n, x: (n.b(x) - x.mean(1, keepdim=True)) / x.std(1, keepdim=True)), words()
    )
    assert not any("pooling" in text for text in boxes(graph))


def test_the_sum_of_whole_numbers_is_no_pooling():
    """It counts something."""
    net = network(lambda n, x, numbers: n.a(x) + numbers.sum(1, keepdim=True))
    numbers = torch.randint(0, 9, (2, 8, 8))
    assert boxes(drawn(net, words(), numbers)) == [LINEAR, "sum", "+"]


# --------------------------------------------------------------------------- the rest


@pytest.mark.parametrize(
    ("run", "make", "texts"),
    [
        (lambda n, x: F.max_pool2d(x, 2), picture, ["MaxPool 2×2"]),
        (lambda n, x: F.avg_pool2d(x, 3, 1, 1), picture, ["AvgPool 3×3 | s1"]),
        (lambda n, x: F.adaptive_avg_pool2d(x, (1, 1)), picture, ["AdaptiveAvgPool | → 1×1"]),
        (lambda n, x: F.interpolate(x, scale_factor=2), picture, ["Upsample"]),
        (lambda n, x: F.interpolate(x, size=(4, 4)), picture, ["Downsample"]),
        (lambda n, x: F.pad(x, (1, 1, 1, 1), mode="reflect"), picture, ["Pad | reflect"]),
        (lambda n, x: torch.roll(x, (2, -2), (2, 3)), picture, ["Shift | 2, −2"]),
        (lambda n, x: x.repeat(1, 2, 1, 1), picture, ["Repeat | 1×2×1×1"]),
        (lambda n, x: x.repeat_interleave(2, 1), picture, ["Repeat each | ×2"]),
        (
            lambda n, x: F.pixel_shuffle(x.repeat(1, 4, 1, 1), 2),
            picture,
            ["Repeat | 1×4×1×1", "PixelShuffle"],
        ),
        (
            lambda n, x: F.cosine_similarity(n.a(x), n.b(x)),
            words,
            [LINEAR, LINEAR, "Cosine similarity"],
        ),
        (lambda n, x: torch.cdist(n.a(x), n.b(x)), words, [LINEAR, LINEAR, "Distances"]),
        (lambda n, x: n.a(x).topk(2).values, words, [LINEAR, "Top-k | k = 2"]),
        (lambda n, x: n.a(x).sort(1).values, words, [LINEAR, "Sort"]),
        (lambda n, x: torch.matrix_exp(n.a(x)), words, [LINEAR, "Matrix exp"]),
        (lambda n, x: x @ torch.empty(8, 8).normal_(0, 0.1), words, ["ε ~ N(0, 0.1²·I)", "MatMul"]),
        (lambda n, x: x + torch.empty(8).uniform_(-1, 1), words, ["U(−1, 1)", "+"]),
        # einsum says which product it is, if it is a common one
        (
            lambda n, x: torch.einsum("bij,bkj->bik", n.a(x), n.b(x)),
            words,
            [LINEAR, LINEAR, "MatMul"],
        ),
        (lambda n, x: torch.einsum("bij,jk", x, n.a.weight), words, ["MatMul | a.weight"]),
        (
            lambda n, x: torch.einsum("bij,bij->bi", n.a(x), n.b(x)),
            words,
            [LINEAR, LINEAR, "Dot product"],
        ),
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


@pytest.mark.parametrize(
    ("run", "text"),
    [
        (torch.fft.rfft, "FFT"),
        (lambda x: torch.fft.fft(x, dim=1), "FFT | axis 1"),
        (torch.fft.rfft2, "FFT | 2D"),
        (lambda x: torch.fft.fftn(x, dim=(0, 1, 2)), "FFT | 3D"),
        (torch.fft.irfft2, "Inverse FFT | 2D"),
        (lambda x: torch.stft(x[0], 4, window=torch.hann_window(4), return_complex=True), "STFT"),
    ],
)
def test_fourier_transforms_have_a_category(run, text):
    graph = drawn(Net(lambda net, x: run(x)), words())
    (box,) = (n for n in graph.nodes if n.category is not C.IO)
    assert boxes(graph) == [text] and box.category is FOURIER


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
        (lambda n, x: F.conv2d(x, n.w, stride=2), picture, "Conv 3×5 | 8, s2"),
        (lambda n, x: torch.convolution(x, n.w, *AS_EXPORTED), picture, "Conv 3×5 | 8"),
        (lambda n, x: F.conv_transpose2d(x, n.c, groups=3), picture, "ConvT 3×5 | 6, g3"),
        (lambda n, x: F.linear(x, n.m).relu(), words, "Linear | 8→4, ReLU"),
        (lambda n, x: torch.addmm(n.b, x[0], n.t), words, "Linear | 8→4"),
        (lambda n, x: torch.addmm(x[1, :, :4], x[0], n.t), words, "addmm"),
        (lambda n, x: F.embedding(x[0].long() % 4, n.m), words, "Embedding | 4→8"),
        (lambda n, x: torch.embedding(n.m, x[0].long() % 4), words, "Embedding | 4→8"),
    ],
)  # fmt: skip
def test_layers_that_are_functions_have_the_sizes_of_their_weight(run, make, text):
    net = Net(
        run, w=weight(8, 3, 3, 5), c=weight(3, 2, 3, 5), m=weight(4, 8), t=weight(8, 4), b=weight(4)
    )
    assert boxes(drawn(net, make())) == [text]


@pytest.mark.parametrize(
    ("op", "params", "starts", "text"),
    [
        ("div", {"args": (2,)}, ["zeros"], "÷ 2"),
        ("mul", {}, ["linspace", "linspace"], "× linspace"),
        ("sub", {}, ["linspace", "arange"], "linspace − x"),  # what it goes on with comes next to
        ("mul", {}, ["linspace", "arange"], "× linspace"),  # what it starts from
    ],
)
def test_a_loop_goes_on_with_its_own_tensor_where_it_starts_from_a_constant(
    op, params, starts, text
):
    b = GraphBuilder()
    first = [b.node(start, category=C.TENSOR, outputs=[(8,)]) for start in starts]
    box = b.node(op, params=params, outputs=[(8,)])
    for constant in first:
        b.edge(constant, box)
    layer = b.node("Linear", category=C.LINEAR, outputs=[(8,)], module="layer")
    b.edge(box, layer)
    b.edge(layer, box, EdgeKind.STATE)
    b.output(layer)
    assert boxes(RemoveConstants().apply(b.build())) == [text, "Linear"]


def test_a_name_is_for_reading():
    for op, name in NAMES.items():
        assert name.strip() == name and "_" not in name and not op.endswith("_"), op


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


def test_writes_that_the_user_named_keep_their_boxes():
    def parts(net, x):
        out = torch.zeros(2, 16, 8)
        out[:, :8], out[:, 8:] = net.a(x), net.b(x)
        return out

    marked = {"setitem": {"label": "fill"}}
    graph = tg.draw(network(parts), words(), overrides=marked).graph
    assert boxes(graph) == [LINEAR, LINEAR, "fill | [:, :8]", "fill | [:, 8:]"]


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


def test_weights_written_into_zeros_are_written_one_by_one():
    """There is nothing for a wire to bring."""

    def table_of_weights(net, x):
        out = torch.zeros(2, 8)
        out[0], out[1:] = net.token, net.token
        return net.a(x) + out[:, None]

    assert boxes(drawn(network(table_of_weights), words())) == [
        *("Scatter | [0], with token", "Replace | [1:], with token", LINEAR, "+")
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


@pytest.mark.parametrize(
    ("starts_from_zeros", "texts"),
    [(True, ["Write | [:, 8:]"]), (False, ["Write | [:, :8]", "Write | [:, 8:]"])],
)
def test_what_a_loop_writes_of_its_own_is_just_written(starts_from_zeros, texts):
    """If not even the later passes tell what goes into what."""

    def loop(net, x):
        h, c = (torch.zeros(2, 8, 8),) * 2 if starts_from_zeros else (net.b(x), net.b(x.relu()))
        for _ in range(4):
            both = torch.zeros(2, 16, 8)
            both[:, :8], both[:, 8:] = h, c
            out = net.a(both)
            h = out[:, :8].tanh() + x
            c = (out[:, 8:] * h).sigmoid()
        return h

    graph = simplify(trace(network(loop), words()))
    assert [text for text in boxes(graph) if "[" in text] == texts


def test_a_loop_may_write_another_number_in_each_step():
    """It is a ``c``, also if the first one alone is another."""

    def loop(net, x):
        for number in (5.0, 6.0, 6.0):
            x = net.a(x)
            x[:, 0] = torch.tensor(number)
            x = net.b(x)
        return x

    graph = simplify(trace(network(loop), words()))
    assert boxes(graph) == [LINEAR, "Replace | [:, 0], with c", LINEAR]


def test_a_loop_may_aggregate_its_state():
    def loop(net, x, i):
        h = torch.zeros(8, 8)
        for _ in range(4):
            h = net.a(torch.zeros(8, 8).index_add(0, i, h) + x).relu()
        return h

    graph = simplify(trace(network(loop), (table(), where())))
    assert boxes(graph) == ["Aggregate | sum", "+", "Linear | 8→8, ReLU"]


@pytest.mark.parametrize("seed", range(60))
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


@pytest.mark.parametrize(
    ("name", "run", "text", "category"),
    [
        ("FNetTransform", lambda n, x: torch.fft.fft2(x).real / 8, None, FOURIER),
        ("FourierFeatures", lambda n, x: torch.cat([x.sin(), x.cos()], 1), None, C.EMBEDDING),
        ("GridEmbedding", lambda n, x: torch.cat([x, GRID.expand(2, 1, 8)], 1), None, C.EMBEDDING),
        ("MeanAggregator", lambda n, x: x.softmax(1) @ x / x.sum(1, True), None, C.RESAMPLE),
        ("Reduce", lambda n, x: x.mean(1), "Mean pooling", C.RESAMPLE),  # einops
        ("Lambda", lambda n, x: x * 2, "× 2", C.OTHER),  # a name that says nothing
    ],
)  # fmt: skip
def test_a_custom_layer_has_the_colour_of_what_it_holds(name, run, text, category):
    graph = drawn(Net(lambda net, x: net.own(x), own=own(name, run)), words())
    (box,) = (n for n in graph.nodes if n.category is not C.IO)
    assert (boxes(graph), box.category) == ([text or name], category)
