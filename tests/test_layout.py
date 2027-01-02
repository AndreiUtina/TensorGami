"""Layout engine and labels on hand-built graphs (no torch needed)."""

from __future__ import annotations

import dataclasses
from itertools import pairwise, product

import pytest
from ir_fixtures import ALL, convlstm, residual_cnn, transformer
from layout_checks import check_patches, check_scene, inside, routes

from tensorgami.ir import GraphBuilder, Node, RepeatKind, invocation_id
from tensorgami.ir.formula import FORMULA, INPUT, X
from tensorgami.layout import Direction, Labeler, LayeredLayout, LayoutOptions, layout
from tensorgami.render import render_svg
from tensorgami.scene import Box, Side
from tensorgami.style import Shape
from tensorgami.transforms import simplify
from tensorgami.vocabulary import FOURIER, EdgeKind
from tensorgami.vocabulary import OpCategory as C

NO_WRAP = LayoutOptions(wrap_width=None, wrap_height=None)
SCALED = "add", X, ("mul", (INPUT, 1), 0.1)


# --------------------------------------------------------------------------- labels


@pytest.mark.parametrize(
    ("node", "label", "detail"),
    [
        (
            Node(
                "n",
                "Conv2d",
                C.CONV,
                params={"kernel_size": (3, 3), "out_channels": 64, "stride": (2, 2)},
            ),
            "Conv 3×3",
            "64, s2",
        ),
        (
            Node(
                "n",
                "Conv1d",
                C.CONV,
                params={
                    "kernel_size": (3,),
                    "out_channels": 64,
                    "stride": (2,),
                    "dilation": (4,),
                    "groups": 8,
                },
            ),
            "Conv 3",
            "64, s2, d4, g8",
        ),
        (
            Node(
                "n",
                "Conv2d",
                C.CONV,
                params={"kernel_size": (3, 3), "out_channels": 8, "dilation": (1, 2)},
            ),
            "Conv 3×3",
            "8, d1×2",
        ),
        (
            Node(
                "n",
                "ConvTranspose2d",
                C.CONV,
                params={"kernel_size": (4, 4), "out_channels": 1, "stride": (1, 1)},
            ),
            "ConvT 4×4",
            "1",
        ),
        (
            Node(
                "n",
                "Linear",
                C.LINEAR,
                params={"in_features": 4096, "out_features": 10, "folded": ("relu", "Dropout")},
            ),
            "Linear",
            "4096→10, ReLU, Dropout",
        ),
        (
            Node("n", "MaxPool2d", C.RESAMPLE, params={"kernel_size": 2, "stride": 2}),
            "MaxPool 2×2",
            "",
        ),
        (
            Node("n", "AdaptiveAvgPool2d", C.RESAMPLE, params={"output_size": 1}),
            "AdaptiveAvgPool",
            "→ 1×1",
        ),
        (
            Node(
                "n",
                "LSTM",
                C.RECURRENT,
                params={"hidden_size": 32, "num_layers": 2, "bidirectional": True},
            ),
            "LSTM",
            "32 hidden, 2 layers, bidirectional",
        ),
        (
            Node("n", "MultiheadAttention", C.ATTENTION, params={"num_heads": 8}),
            "Multi-head attention",
            "8 heads",
        ),
        (Node("n", "add", C.MERGE, params={"folded": ("relu",)}), "+", "ReLU"),
        (Node("n", "cat", C.MERGE), "‖", ""),
        (Node("n", "mul", C.OTHER, params={"args": (0.5,), "folded": ("exp",)}), "× 0.5", "exp"),
        (Node("n", "sum", C.OTHER, params={"args": ((1, 2),)}), "sum", ""),  # its axes: not shown
        (Node("n", "randn_like", C.STOCHASTIC), "ε ~ N(0, I)", ""),
        (Node("n", "input", C.IO, label="image"), "image", ""),
        (Node("n", "Dropout", C.REGULARIZATION, params={"p": 0.5}), "Dropout", "p = 0.5"),
        (
            Node(
                "n", "Embedding", C.EMBEDDING, params={"num_embeddings": 100, "embedding_dim": 32}
            ),
            "Embedding",
            "100→32",
        ),
        (
            Node("n", "GRUCell", C.RECURRENT, params={"hidden_size": 8}, count=3),
            "GRUCell",
            "8 hidden, ×3 steps",
        ),
        (Node("n", "BatchNorm2d", C.NORM, params={"folded": ("ReLU",)}), "BatchNorm", "ReLU"),
        (Node("n", "rfft", FOURIER), "FFT", ""),
        (Node("n", "irfft2", FOURIER, params={"folded": ("gelu",)}), "Inverse FFT", "2D, GELU"),
        (Node("n", "fft", FOURIER, params={"dim": 1}), "FFT", "axis 1"),
        (Node("n", "fftn", FOURIER, params={"dim": (1, 2, 3)}), "FFT", "3D"),
        (Node("n", "sort", C.OTHER), "Sort", ""),
        (Node("n", "topk", C.OTHER, params={"k": 3}), "Top-k", "k = 3"),
        (Node("n", "repeat", C.RESHAPE, params={"args": (1, 2)}), "Repeat", "1×2"),
        (Node("n", "my_function_", C.OTHER), "my_function", ""),  # nobody knows better
        # arithmetic says what it computes, and what follows a layer is told in the same way
        (Node("n", "rsub", C.OTHER, params={"args": (1,)}), "1 − x", ""),
        (
            Node("n", "arithmetic", C.NORM, params={FORMULA: ("div", X, ("norm", X))}),
            "x / norm(x)",
            "",
        ),
        (
            Node("n", "add", C.MERGE, params={FORMULA: SCALED, "folded": ("relu",)}),
            "+",
            "x + 0.1·y, ReLU",
        ),
        (
            Node(
                "n",
                "Linear",
                C.LINEAR,
                params={"in_features": 8, "out_features": 2, "folded": (("mul", X, 0.5), "tanh")},
            ),
            "Linear",
            "8→2, × 0.5, tanh",
        ),
        # a label from overrides names the box; the computed detail stays
        (
            Node(
                "n", "Linear", C.LINEAR, label="head", params={"in_features": 8, "out_features": 2}
            ),
            "head",
            "8→2",
        ),
        (Node("n", "Conv2d", C.CONV, label="stem", params={"kernel_size": 3}), "stem", ""),
    ],
)
def test_node_labels(node, label, detail):
    text = Labeler().describe(node)
    assert (text.label, text.detail) == (label, detail)


def test_shapes_are_labelled_only_where_they_change():
    g = residual_cnn()
    labeler = Labeler()
    labelled = {(e.source, e.target): labeler.edge_label(g, e) for e in g.edges}
    assert labelled[("n0", "n1")] == "3×32×32"  # from the input
    assert labelled[("n6", "n7")] == "16×16×16"  # the pool halves the resolution
    assert labelled[("n7", "n8")] == "4096"  # flatten
    assert labelled[("n2", "n3")] == ""  # BatchNorm keeps the shape


# --------------------------------------------------------------------------- invariants


@pytest.mark.parametrize("make", ALL.values(), ids=ALL.keys())
@pytest.mark.parametrize("level", [0, 1, 2, 3])
@pytest.mark.parametrize("direction", list(Direction))
def test_layout_invariants(theme, make, level, direction):
    graph = simplify(make(), level)
    options = LayoutOptions(direction=direction, wrap_width=None, wrap_height=None)
    scene = LayeredLayout(options).layout(graph, theme)
    check_scene(scene, graph, theme, monotonic="x" if direction is Direction.LEFT_RIGHT else "y")


@pytest.mark.parametrize("make", ALL.values(), ids=ALL.keys())
def test_wrapped_layouts_keep_the_invariants(theme, make):
    graph = simplify(make(), 3)
    scene = LayeredLayout(LayoutOptions(wrap_width=400)).layout(graph, theme)
    check_scene(scene, graph, theme)


def test_layout_is_deterministic(theme):
    a = render_svg(layout(simplify(transformer(), 2), theme), theme)
    b = render_svg(layout(simplify(transformer(), 2), theme), theme)
    assert a == b


# --------------------------------------------------------------------------- features


def test_residual_skip_is_routed_around_the_block(theme):
    """The skip into a block's merge enters through a port and runs in its own lane."""
    b = GraphBuilder()
    x = b.input((1, 8))
    block = b.group("block", "ResidualBlock")
    prev = x
    chain = []
    for _ in range(3):
        n = b.node("Linear", category=C.LINEAR, group=block, outputs=[(1, 8)])
        b.edge(prev, n)
        prev = n
        chain.append(n)
    add = b.node("add", category=C.MERGE, group=block, outputs=[(1, 8)])
    b.edge(prev, add)
    b.edge(x, add)
    b.output(add)
    graph = b.build()
    scene = layout(graph, theme, NO_WRAP)
    check_scene(scene, graph, theme)  # in particular: the skip crosses no Linear box
    skip = next(
        path for edge, path in routes(scene, theme) if edge.source == x and edge.target == add
    )
    assert len(skip) > 2  # bent around the chain, not straight through it


def test_folded_recurrence_draws_state_loops_and_badges(theme):
    graph = simplify(convlstm(steps=3), 2)
    scene = layout(graph, theme)
    loops = [e for e in scene.edges if e.kind is EdgeKind.STATE and e.delay]
    assert len(loops) == 2  # h and c (the legend's sample state arrow has no delay marker)
    (frame,) = [g for g in scene.groups if g.id == "cell"]
    assert frame.badge == "×3 steps" and frame.title == ""


def test_what_is_narrower_than_the_badge_of_its_frame_stands_in_the_middle(origami):
    graph = simplify(convlstm(steps=3), 2)
    scene = layout(graph, origami)
    (frame,) = [g for g in scene.groups if g.id == "cell"]
    (cell,) = [n for n in scene.nodes if n.id == graph.members("cell")[0].id]
    assert cell.box.w + 2 * LayoutOptions().group_padding < frame.box.w
    assert cell.box.cx == pytest.approx(frame.box.cx)


def test_what_is_narrower_than_the_title_of_its_frame_starts_below_it(origami):
    b = GraphBuilder()
    block = b.group("block", "SqueezeAndExcitationBlock")
    pair = [b.node("Linear", category=C.LINEAR, group=block, outputs=[(1, 8)]) for _ in range(2)]
    b.chain([b.input((1, 8)), *pair])
    b.output(pair[-1])
    scene = layout(b.build(), origami)
    (frame,), boxes = scene.groups, [n.box for n in scene.nodes if n.id in pair]
    assert min(box.x for box in boxes) - frame.box.x == LayoutOptions().group_padding
    assert frame.box.right - max(box.right for box in boxes) > LayoutOptions().group_padding


def test_frames_titles_and_layer_badges(theme):
    scene = layout(simplify(transformer(layers=3), 2), theme)
    (frame,) = scene.groups
    assert (frame.title, frame.badge) == ("TransformerEncoderLayer", "×3")
    labels = {n.label for n in scene.nodes}
    assert {"tokens", "Multi-head attention", "LayerNorm", "encoded"} <= labels


def test_generic_containers_are_titled_by_attribute_name(theme):
    b = GraphBuilder()
    x = b.input((1, 4))
    g = b.group("features", "Sequential")
    first = b.node("Linear", category=C.LINEAR, group=g, outputs=[(1, 4)])
    second = b.node("ReLU", category=C.ACTIVATION, group=g, outputs=[(1, 4)])
    b.chain([x, first, second])
    b.output(second)
    scene = layout(b.build(), theme)
    assert [grp.title for grp in scene.groups] == ["features"]


def test_long_chains_wrap_into_rows(theme):
    b = GraphBuilder()
    prev = b.input((1, 8))
    for _ in range(14):
        n = b.node("Linear", category=C.LINEAR, outputs=[(1, 8)])
        b.edge(prev, n)
        prev = n
    b.output(prev)
    graph = b.build()
    wrapped = layout(graph, theme, LayoutOptions(wrap_width=900))
    flat = layout(graph, theme, NO_WRAP)

    def rows(scene):
        return {round(n.box.cy) for n in scene.nodes if not n.id.startswith("legend:")}

    assert len(rows(wrapped)) >= 2 and wrapped.width < flat.width
    assert len(rows(flat)) == 1
    check_scene(wrapped, graph, theme)


def _chain(length: int):
    b = GraphBuilder()
    prev = b.input((1, 8))
    for _ in range(length):
        n = b.node("Linear", category=C.LINEAR, outputs=[(1, 8)])
        b.edge(prev, n)
        prev = n
    b.output(prev)
    return b.build()


def test_a_tall_network_stands_in_columns(theme):
    """Top → bottom, a network taller than ``wrap_height`` wraps into columns side by side,
    like a newspaper's; ``wrap_height=None`` keeps one column."""
    graph = _chain(20)
    tall = layout(graph, theme, LayoutOptions(direction="TB", wrap_height=None))
    cols = layout(graph, theme, LayoutOptions(direction="TB", wrap_height=600))

    def columns(scene):
        return {round(n.box.cx) for n in scene.nodes if not n.id.startswith("legend:")}

    assert len(columns(tall)) == 1
    assert len(columns(cols)) >= 2 and cols.height < tall.height / 2
    check_scene(cols, graph, theme)


def test_a_short_last_row_is_centred_under_the_long_one(theme):
    """A long block fills the first row and the rest is short (AlexNet's classifier after its
    features): the wire comes back to the middle and the short row is centred under the long
    one, sharing the white space on both sides."""
    b = GraphBuilder()
    x = b.input((1, 8))
    block = b.group("block", "ResidualBlock")  # its skip makes it one unbreakable unit
    prev = x
    for _ in range(5):
        n = b.node("Linear", category=C.LINEAR, group=block, outputs=[(1, 8)])
        b.edge(prev, n)
        prev = n
    add = b.node("add", category=C.MERGE, group=block, outputs=[(1, 8)])
    b.edge(prev, add)
    b.edge(x, add)
    head = b.node("Linear", category=C.LINEAR, outputs=[(1, 4)])
    b.edge(add, head)
    b.output(head)
    graph = b.build()
    scene = layout(graph, theme, LayoutOptions(wrap_width=800, legend=False))
    boxes = {n.id: n.box for n in scene.nodes}
    (frame,) = [g.box for g in scene.groups]
    output = next(n.box for n in scene.nodes if n.category is C.IO and n.box.x > boxes[x].x)
    assert boxes[head].y > frame.bottom  # a second row: the head and the output
    first = (boxes[x].x + frame.right) / 2
    second = (boxes[head].x + output.right) / 2
    assert abs(first - second) < 1 and boxes[head].x > boxes[x].x + 100
    check_scene(scene, graph, theme)


def _in_rows(scene) -> list[list]:
    """The boxes of each row, from the top."""
    rows = []
    for node in sorted(scene.nodes, key=lambda n: n.box.y):
        if node.id.startswith("legend:"):
            continue
        if rows and node.box.y < max(n.box.bottom for n in rows[-1]):
            rows[-1].append(node)
        else:
            rows.append([node])
    return rows


@pytest.mark.parametrize("length", [7, 8, 12, 17, 21])
def test_no_row_holds_only_pills_and_circles(theme, length):
    """The input, which also goes to the last ``+``, and that ``+`` with the output: they would
    have a row of their own, but join their neighbours, which get a little longer."""
    b = GraphBuilder()
    x = b.input((1, 8))
    layers = [b.node("Linear", category=C.LINEAR, outputs=[(1, 8)]) for _ in range(length)]
    add = b.node("add", category=C.MERGE, outputs=[(1, 8)])
    b.chain([x, *layers, add])
    b.edge(x, add)
    b.output(add)
    graph = b.build()
    scene = layout(graph, theme, LayoutOptions(wrap_width=700))
    check_scene(scene, graph, theme)
    rows = _in_rows(scene)
    assert len(rows) >= 2 and all(C.LINEAR in {n.category for n in row} for row in rows)
    assert scene.width <= 1.25 * 700 + 2 * 16  # the margins


def _framed_chain(length: int, *, skip: bool = False):
    """input → a framed group of ``length`` layers (optionally with a skip from its input to
    a final ``+``, as in a residual block) → output."""
    b = GraphBuilder()
    x = b.input((1, 8))
    group = b.group("features", "Sequential")
    prev = x
    for _ in range(length):
        n = b.node("Linear", category=C.LINEAR, group=group, outputs=[(1, 8)])
        b.edge(prev, n)
        prev = n
    if skip:
        add = b.node("add", category=C.MERGE, group=group, outputs=[(1, 8)])
        b.edge(prev, add)
        b.edge(x, add)
        prev = add
    b.output(prev)
    return b.build()


def _rows(scene, ids) -> set[int]:
    return {round(n.box.cy) for n in scene.nodes if n.id in ids}


def test_a_frame_wider_than_the_page_wraps_inside(theme):
    graph = _framed_chain(14)
    layers = {n.id for n in graph.members("features")}
    flat = layout(graph, theme, NO_WRAP)
    wrapped = layout(graph, theme, LayoutOptions(wrap_width=900))
    assert len(_rows(flat, layers)) == 1
    assert len(_rows(wrapped, layers)) >= 2  # rows inside the frame
    (frame,) = wrapped.groups
    assert frame.box.w <= 900 < flat.width
    check_scene(wrapped, graph, theme)  # every layer inside the frame, no wire through a box


def test_frames_inside_frames_wrap_to_fit_the_outer_padding(theme):
    b = GraphBuilder()
    prev = b.input((1, 8))
    outer = b.group("model", "Model")
    inner = b.group("model.block", "Block", parent=outer)
    for _ in range(14):
        n = b.node("Linear", category=C.LINEAR, group=inner, outputs=[(1, 8)])
        b.edge(prev, n)
        prev = n
    head = b.node("Linear", category=C.LINEAR, group=outer, outputs=[(1, 8)])
    b.edge(prev, head)
    b.output(head)
    graph = b.build()
    scene = layout(graph, theme, LayoutOptions(wrap_width=900, legend=False))
    frames = {g.id: g.box for g in scene.groups}
    assert len(_rows(scene, {n.id for n in graph.members("model.block")})) >= 2
    assert frames["model.block"].w <= 900 - 2 * 14  # the outer frame's padding comes off
    assert scene.width <= 1.15 * 900 + 2 * 16
    check_scene(scene, graph, theme)


@pytest.mark.parametrize("wrap", [620, 640, 900])
def test_a_frame_keeps_to_the_length_of_a_row(theme, wrap):
    """Together with the pills beside it, the wires beside its own rows, and the ports of a
    tensor that enters it in the middle. The usual 15 % more are fine."""
    for length, entered in product((7, 11, 14, 17), (0, 3, 6)):
        b = GraphBuilder()
        x = b.input((1, 8))
        block = b.group("block", "Block")
        layers = [
            b.node("Linear", category=C.LINEAR, group=block, outputs=[(1, 8)])
            for _ in range(length)
        ]
        b.chain([x, *layers])
        if entered:
            b.edge(x, layers[entered])
        y = b.output(layers[-1])
        scene = layout(b.build(), theme, LayoutOptions(wrap_width=wrap, legend=False))
        boxes = {n.id: n.box for n in scene.nodes}
        (frame,) = [g.box for g in scene.groups]
        assert boxes[x].right < frame.x and frame.right < boxes[y].x
        assert scene.width - 2 * 16 <= 1.16 * wrap, (length, entered)


def test_rows_end_between_residual_blocks_that_fit_in_one(theme):
    """Inside a block its skip runs alongside every layer; after it a single tensor goes on."""
    b = GraphBuilder()
    last, blocks = b.input((1, 8)), []
    for _ in range(6):
        layers = [b.node("Linear", category=C.LINEAR, outputs=[(1, 8)]) for _ in range(3)]
        add = b.node("add", category=C.MERGE, outputs=[(1, 8)])
        b.chain([last, *layers, add])
        b.edge(last, add)
        blocks.append({*layers, add})
        last = add
    b.output(last)
    graph = b.build()
    scene = layout(graph, theme, LayoutOptions(wrap_width=900))
    check_scene(scene, graph, theme)
    rows = [{n.id for n in row} for row in _in_rows(scene)]
    assert len(rows) >= 3 and all(any(block <= row for row in rows) for block in blocks)


@pytest.mark.parametrize("direction", list(Direction))
def test_a_block_too_long_for_a_row_wraps_with_its_skip(theme, direction):
    """No place inside where a single tensor goes on: rows (or columns) end where it is best,
    and the skip goes round the others, on a track of its own."""
    graph = _framed_chain(14, skip=True)
    options = LayoutOptions(direction=direction, wrap_width=900, wrap_height=900)
    scene = layout(graph, theme, options)
    check_scene(scene, graph, theme)
    length = scene.width if direction is Direction.LEFT_RIGHT else scene.height
    assert length <= 1.25 * 900
    lines = {n.box.cy if direction is Direction.LEFT_RIGHT else n.box.cx for n in scene.nodes}
    assert len(lines) >= 3


def test_where_rows_end():
    from tensorgami.layout.layered import Room, _row_ends

    levels = list(range(9))  # an input, two residual blocks of three layers, two layers
    flight = {0: 1, 1: 2, 2: 2, 3: 1, 4: 2, 5: 2, 6: 1, 7: 1}
    sizes, gaps = dict.fromkeys(levels, 100.0), dict.fromkeys(levels, 50.0)

    def ends(wrap, flight=flight):
        return _row_ends(levels, flight, sizes, gaps, Room(wrap, 1.15 * wrap))

    assert ends(450) == [0, 3, 6, 7]  # a block fits in a row: only where one tensor goes on
    assert ends(250) == [0, 2, 3, 5, 6, 7]  # it does not: also inside, two layers and one
    many = {**dict.fromkeys(range(8), 4), 1: 2, 5: 2}  # one long stretch
    assert ends(600, many) == [1, 5]  # few rows, and few tensors that go on side by side
    del many[1]  # no row may end there
    assert ends(600, many) == [2, 5]


def test_wires_past_different_rows_share_a_track(theme):
    """A long skip goes round the rows it passes; the next one, further down, on the same line."""
    b = GraphBuilder()
    x = b.input((1, 8))
    layers = [b.node("Linear", category=C.LINEAR, outputs=[(1, 8)]) for _ in range(34)]
    b.chain([x, *layers])
    first, second = (layers[1], layers[15]), (layers[17], layers[32])
    b.edge(*first)
    b.edge(*second)
    b.output(layers[-1])
    graph = b.build()
    scene = layout(graph, theme, LayoutOptions(wrap_width=700))
    check_scene(scene, graph, theme)
    left = {
        (edge.source, edge.target): min(p.x for p in path) for edge, path in routes(scene, theme)
    }
    assert left[first] == left[second] < min(n.box.x for n in scene.nodes if n.id in layers)


def test_several_wires_between_rows_have_as_much_room_as_one(theme):
    """Room for a shape between the first of them and the boxes above."""
    b = GraphBuilder()
    x = b.input((1, 8))
    layers = [b.node("Linear", category=C.LINEAR, outputs=[(1, 8 + k)]) for k in range(12)]
    b.chain([x, *layers])
    b.edge(layers[1], layers[-1])  # beside the chain in every gap between two rows
    b.output(layers[-1])
    graph = b.build()
    scene = layout(graph, theme, LayoutOptions(wrap_width=700))
    check_scene(scene, graph, theme)
    corners = {p.y for _, path in routes(scene, theme) for p in path}
    wires = []
    for above, below in pairwise(_in_rows(scene)):
        bottom, top = max(n.box.bottom for n in above), min(n.box.y for n in below)
        between = [y for y in corners if bottom < y < top]
        assert min(between) - bottom == top - max(between) == pytest.approx(20)
        wires.append(len(between))
    assert set(wires) == {1, 2}


def test_a_pill_stays_beside_a_frame_that_nearly_fills_the_width():
    from tensorgami.layout.layered import _best_cuts

    # AlexNet, every operation: input, `features` wrapped to just under the width, avgpool,
    # flatten, `classifier`, output — the pills join the frames (15 % over at most)
    levels = [0, 1, 2, 3, 4, 5]
    sizes = {0: 64.0, 1: 1080.0, 2: 150.0, 3: 120.0, 4: 1000.0, 5: 72.0}
    gaps = dict.fromkeys(levels, 48.0)
    assert _best_cuts(levels, levels[:-1], sizes, gaps, 1100) == [1, 3]  # not [0, 1, 3, 4]


def _encoder_decoder():
    """Two inputs, an encoder of 3 layers and a decoder of 4 whose third layer also takes the
    encoder's output (the Transformer's cross-attention), each in a frame."""
    b = GraphBuilder("seq2seq", root_type="Seq2Seq")
    source, target = b.input((1, 8), label="source"), b.input((1, 8), label="target")
    encoder = b.group("encoder", "Encoder", module="encoder")
    decoder = b.group("decoder", "Decoder", module="decoder")
    prev = source
    for _ in range(3):
        n = b.node("Linear", category=C.LINEAR, group=encoder, outputs=[(1, 8)])
        b.edge(prev, n)
        prev = n
    memory, prev = prev, target
    for k in range(4):
        n = b.node(
            "MultiheadAttention" if k == 2 else "Linear",
            category=C.ATTENTION if k == 2 else C.LINEAR,
            group=decoder,
            outputs=[(1, 8)],
        )
        b.edge(prev, n)
        if k == 2:
            b.edge(memory, n)
        prev = n
    b.output(prev)
    return b.build()


@pytest.mark.parametrize("direction", list(Direction))
def test_an_encoder_and_its_decoder_stand_side_by_side(theme, direction):
    """The decoder takes the encoder's output partway along it: both stacks run in parallel,
    starting level, and the encoder's output enters the decoder from the side."""
    graph = _encoder_decoder()
    scene = layout(
        graph, theme, LayoutOptions(direction=direction, wrap_width=None, wrap_height=None)
    )
    frames = {g.id: g.box for g in scene.groups}
    enc, dec = frames["encoder"], frames["decoder"]
    if direction is Direction.TOP_BOTTOM:
        assert enc.right < dec.x and enc.y == dec.y  # beside it, from the same height
    else:
        assert enc.bottom < dec.y and enc.x == dec.x
    check_scene(scene, graph, theme)


def test_a_residual_skip_is_not_a_side_input(theme):
    from tensorgami.layout.labels import Labeler
    from tensorgami.layout.layered import _Run
    from tensorgami.render.text import HeuristicTextMeasurer

    for graph in (simplify(residual_cnn(), 2), _encoder_decoder()):
        run = _Run(graph, theme, LayoutOptions(), Labeler(), HeuristicTextMeasurer())
        sides = [graph.edges[i] for i in run.side_inputs]
        if graph.name == "seq2seq":
            (edge,) = sides
            assert graph.node(edge.target).op == "MultiheadAttention"
        else:
            assert sides == []  # the skip leaves from the block's own input


def test_top_bottom_direction_stacks_vertically(theme):
    graph = simplify(transformer(), 2)
    scene = layout(graph, theme, LayoutOptions(direction=Direction.TOP_BOTTOM))
    ys = [n.box.cy for n in scene.nodes if n.category is C.IO]
    assert ys[0] < ys[-1] and scene.height > scene.width / 2


def test_legend_is_optional(theme):
    graph = simplify(residual_cnn(), 2)
    with_legend = layout(graph, theme)
    without = layout(graph, theme, LayoutOptions(legend=False))
    assert without.height < with_legend.height
    assert not any(n.id.startswith("legend:") for n in without.nodes)


def test_custom_labeler_is_used(theme):
    class Upper(Labeler):
        def describe(self, node):
            text = super().describe(node)
            return dataclasses.replace(text, label=text.label.upper())

    scene = LayeredLayout(labeler=Upper()).layout(simplify(residual_cnn(), 2), theme)
    labels = {n.label for n in scene.nodes}
    assert "CONV 3×3" in labels and "Conv 3×3" not in labels


def test_containers_are_named_after_their_attribute_when_collapsed():
    text = Labeler().describe(
        Node("<features>", "Sequential", C.CONV, module="features", params={"collapsed": 8})
    )
    assert (text.label, text.detail) == ("features", "8 layers")


def test_wrapping_never_leaves_a_lone_pill_and_balances_rows():
    from tensorgami.layout.layered import _best_cuts

    levels = [0, 1, 2, 3, 4, 5]  # input, a wide block, 3 small layers, output
    sizes = {0: 90.0, 1: 1900.0, 2: 200.0, 3: 120.0, 4: 900.0, 5: 90.0}
    gaps = dict.fromkeys(levels, 48.0)
    assert _best_cuts(levels, levels[:-1], sizes, gaps, 1100) == [1]  # [input, block] | rest
    even = dict.fromkeys(levels, 300.0)
    assert _best_cuts(levels, levels[:-1], even, gaps, 1100) == [2]  # 3 + 3, not 4 + 2


def test_a_wide_block_sets_the_pace_only_up_to_a_limit():
    from tensorgami.layout.layered import _best_cuts

    levels, sizes = [0, 1, 2, 3], {0: 130.0, 1: 1250.0, 2: 300.0, 3: 300.0}
    gaps = dict.fromkeys(levels, 48.0)
    assert _best_cuts(levels, levels[:-1], sizes, gaps, 1100) == [1]  # beside the wide block
    assert _best_cuts(levels, levels[:-1], sizes, gaps, 1100, 1265) == [0, 1]


def test_no_wrap_when_it_barely_narrows_the_figure():
    """input → one frame wider than the page → output (e.g. a PatchGAN discriminator): a
    second row would only strand the input pill and save < 20 % of the width."""
    from tensorgami.layout.layered import _best_cuts

    levels = [0, 1, 2]
    sizes = {0: 64.0, 1: 1279.0, 2: 72.0}
    gaps = {0: 75.0, 1: 64.0, 2: 48.0}
    assert _best_cuts(levels, [0, 1], sizes, gaps, 1100) == []


def test_wrapping_cost_stays_bounded():
    import time

    from tensorgami.layout.layered import _best_cuts

    levels = list(range(200))
    started = time.perf_counter()
    _best_cuts(levels, levels[:-1], dict.fromkeys(levels, 100.0), dict.fromkeys(levels, 48.0), 1100)
    assert time.perf_counter() - started < 2.0  # exhaustive search would never finish


def test_style_layout_preferences_apply_unless_options_are_explicit(theme):
    graph = simplify(residual_cnn(), 2)
    roomy = dataclasses.replace(theme, layout={"rank_gap": 160, "wrap_width": None})
    plain = LayoutOptions.for_style(theme)
    assert plain == LayoutOptions()  # the default style keeps the defaults
    assert LayoutOptions.for_style(roomy).rank_gap == 160
    wide = LayeredLayout().layout(graph, roomy)
    narrow = LayeredLayout(LayoutOptions(wrap_width=None, wrap_height=None)).layout(
        graph, roomy
    )  # explicit wins
    assert wide.width > narrow.width
    vertical = dataclasses.replace(theme, layout={"direction": "TB"})
    assert LayoutOptions.for_style(vertical).direction is Direction.TOP_BOTTOM
    with pytest.raises(ValueError, match="unknown layout option"):
        LayoutOptions.for_style(dataclasses.replace(theme, layout={"rank_spacing": 3}))


# --------------------------------------------------------------------------- origami


@pytest.fixture(scope="module")
def origami():
    from tensorgami.style import load_style

    return load_style("origami")


@pytest.mark.parametrize("make", ALL.values(), ids=ALL.keys())
@pytest.mark.parametrize("direction", list(Direction))
def test_origami_layouts_keep_the_invariants(origami, make, direction):
    graph = simplify(make(), 2)
    options = LayoutOptions.for_style(
        origami, direction=direction, wrap_width=None, wrap_height=None
    )
    scene = LayeredLayout(options).layout(graph, origami)
    check_scene(scene, graph, origami, monotonic="x" if direction is Direction.LEFT_RIGHT else "y")


@pytest.mark.parametrize(("direction", "along"), [("LR", "h"), ("TB", "w")])
def test_folded_boxes_are_lengthened_by_their_fold(origami, direction, along):
    """Along the text: upright cards (left → right) grow in height, flat ones in width."""
    each = dataclasses.replace(
        origami, boxes=dataclasses.replace(origami.boxes, uniform_width=False)
    )
    conv_style = dataclasses.replace(each.node_style(C.CONV), shape=Shape.RECT)
    unfolded = dataclasses.replace(each, nodes={**each.nodes, C.CONV: conv_style})
    graph = simplify(residual_cnn(), 2)
    options = LayoutOptions.for_style(origami, direction=direction)
    conv = next(n.id for n in graph.nodes if n.op == "Conv2d")
    folded = next(n.box for n in layout(graph, each, options).nodes if n.id == conv)
    plain = next(n.box for n in layout(graph, unfolded, options).nodes if n.id == conv)
    assert getattr(folded, along) >= getattr(plain, along) + origami.metrics.fold_width - 8


@pytest.mark.parametrize("value", ["TB", "tb", Direction.TOP_BOTTOM])
def test_direction_accepts_strings(value):
    assert LayoutOptions(direction=value).direction is Direction.TOP_BOTTOM


@pytest.mark.parametrize(
    ("option", "error", "message"),
    [
        ({"direction": "XY"}, ValueError, "direction must be 'LR'"),
        ({"wrap_width": "wide"}, TypeError, "wrap_width: expected a number or None"),
        ({"rank_gap": None}, TypeError, "rank_gap: expected a number"),
        ({"legend": "no"}, TypeError, "legend: expected True or False"),
        ({"node_gap": True}, TypeError, "node_gap: expected a number"),
        ({"margin": -4}, ValueError, "margin: must be ≥ 0"),
    ],
)
def test_layout_options_are_checked(option, error, message):
    with pytest.raises(error, match=message):
        LayoutOptions(**option)


def test_layout_options_accept_numbers_and_none():
    options = LayoutOptions(
        rank_gap=60, node_gap=22.5, wrap_width=None, wrap_height=None, legend=False
    )
    assert (options.rank_gap, options.wrap_width, options.legend) == (60, None, False)


def test_flat_boxes_with_inline_text_and_uniform_width(theme):
    from tensorgami.style import BoxGeometry, TextLayout

    flat = dataclasses.replace(
        theme,
        boxes=BoxGeometry(
            text_lr=TextLayout.INLINE, text_tb=TextLayout.INLINE, height=26, uniform_width=True
        ),
    )
    graph = simplify(residual_cnn(), 2)
    scene = layout(graph, flat, NO_WRAP)
    check_scene(scene, graph, flat)
    boxes = [n for n in scene.nodes if n.category not in (C.IO, C.MERGE) and ":" not in n.id]
    assert len({n.box.w for n in boxes}) == 1  # one width
    assert {n.box.h for n in boxes} == {26}  # one line, whether or not there is a detail
    stacked = layout(simplify(residual_cnn(), 2), theme, NO_WRAP)
    assert {n.box.h for n in stacked.nodes if n.detail and n.category is C.CONV} == {46}


def _boxes(scene):
    return [n for n in scene.nodes if n.category not in (C.IO, C.MERGE) and ":" not in n.id]


@pytest.mark.parametrize(
    ("direction", "text", "widths"), [("TB", "inline", 1), ("LR", "stacked", None)]
)
def test_each_flow_direction_gets_its_own_arrangement(theme, direction, text, widths):
    from tensorgami.style import BoxGeometry, TextLayout

    styled = dataclasses.replace(
        theme,
        boxes=BoxGeometry(
            text_tb=TextLayout.INLINE, min_width=48, height=26, detail_height=40, uniform_width=True
        ),
    )
    graph = simplify(residual_cnn(), 2)
    scene = layout(
        graph, styled, LayoutOptions(direction=direction, wrap_width=None, wrap_height=None)
    )
    check_scene(scene, graph, styled)
    boxes = _boxes(scene)
    assert {n.text.value for n in boxes} == {text}  # recorded for the painter
    assert (len({n.box.w for n in boxes}) == 1) is (widths == 1)  # equal widths: one line only
    if text == "stacked":
        assert {n.box.h for n in boxes if n.detail} == {40}


def test_upright_boxes_and_labels_in_a_horizontal_flow(theme):
    from tensorgami.style import BoxGeometry, TextLayout

    upright = dataclasses.replace(
        theme, boxes=BoxGeometry(text_lr=TextLayout.ROTATED, height=26, uniform_width=True)
    )
    graph = simplify(residual_cnn(), 2)
    scene = layout(graph, upright, NO_WRAP)
    check_scene(scene, graph, upright)
    boxes = _boxes(scene)
    assert {n.box.w for n in boxes} == {26}  # thin along the flow
    assert len({n.box.h for n in boxes}) == 1 and boxes[0].box.h > 26  # one length, upright
    pills = [n for n in scene.nodes if n.category is C.IO and ":" not in n.id]
    assert all(p.text is TextLayout.INLINE and p.box.w > p.box.h for p in pills)  # level
    labelled = [e for e in scene.edges if e.label]
    assert labelled and all(e.label_upright for e in labelled)
    level = layout(graph, theme, NO_WRAP)
    assert scene.width < level.width  # the point of it: much narrower
    assert not any(e.label_upright for e in level.edges)


def test_no_second_row_just_for_a_lone_pill():
    """input → a block that fits the page → output: wrapping would save < 20 %."""
    from tensorgami.layout.layered import _best_cuts

    sizes = {0: 64.0, 1: 1000.0, 2: 72.0}
    gaps = {0: 48.0, 1: 48.0, 2: 48.0}
    assert _best_cuts([0, 1, 2], [0, 1], sizes, gaps, 1100) == []


# --------------------------------------------------------------------------- a track per tensor


def _turns(scene, theme, source) -> set[float]:
    """Where the wires of one box run up or down: the x of these stretches."""
    return {
        round(p.x, 1)
        for edge, path in routes(scene, theme)
        if edge.source == source
        for p, q in pairwise(path)
        if abs(p.y - q.y) > 1
    }


def test_two_tensors_never_share_a_line(theme):
    """x goes to both layers, y only to the first. On one line in the gap before them, y would
    seem to go to both."""
    b = GraphBuilder()
    x, y = b.input((1, 8), label="x"), b.input((1, 4), label="y")
    first, second = (b.node("Linear", category=C.LINEAR, outputs=[(1, 8)]) for _ in range(2))
    merge = b.node("cat", category=C.MERGE, outputs=[(1, 16)])
    for a, c in ((x, first), (y, first), (x, second), (first, merge), (second, merge)):
        b.edge(a, c)
    b.output(merge)
    graph = b.build()
    scene = layout(graph, theme, NO_WRAP)
    check_scene(scene, graph, theme)
    lines = {source: _turns(scene, theme, source) for source in (x, y, first, second)}
    assert len(lines[x]) == len(lines[y]) == 1 and lines[x] != lines[y]
    assert lines[first] == lines[second]  # these two end at one box, and go nowhere else


def test_the_gap_widens_for_its_tracks(theme):
    def gap(crossing: int) -> float:
        """Between two columns of ``crossing`` boxes, each wired to the opposite one."""
        b = GraphBuilder()
        x = b.input((1, 8))
        columns = [
            [b.node("Linear", category=C.LINEAR, outputs=[(1, 8)]) for _ in range(crossing)]
            for _ in range(2)
        ]
        merge = b.node("cat", category=C.MERGE, outputs=[(1, 8 * crossing)])
        for first, second in zip(columns[0], columns[1], strict=True):
            b.edge(x, first)
            b.edge(second, merge)
        for first in columns[0]:
            for second in columns[1]:
                b.edge(first, second)
        b.output(merge)
        graph = b.build()
        scene = layout(graph, theme, NO_WRAP)
        check_scene(scene, graph, theme)
        boxes = {n.id: n.box for n in scene.nodes}
        return boxes[columns[1][0]].x - boxes[columns[0][0]].right

    assert gap(2) < gap(6) < gap(9)


def test_a_shape_has_room_before_the_wires_that_cross_its_own(theme):
    """Those of the input and the layer share one track, which runs across the straight wire
    between the two merges."""
    b = GraphBuilder()
    x = b.input((1, 8, 8, 8))
    layer = b.node("Linear", category=C.LINEAR, outputs=[(1, 64, 8, 8)])
    first, second = (b.node("cat", category=C.MERGE, outputs=[(1, 64 * k)]) for k in (1, 2))
    for source, target in ((x, layer), *product((x, layer), (first, second)), (first, second)):
        b.edge(source, target)
    b.output(second)
    graph = b.build()
    scene = layout(graph, theme, dataclasses.replace(NO_WRAP, direction="TB"))
    check_scene(scene, graph, theme)
    check_patches(scene, theme)
    (shape,) = [e for e in scene.edges if e.source == first]
    assert shape.label == "64" and shape.label_at is not None


@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("direction", list(Direction))
def test_no_wire_runs_through_the_note_beside_a_circle(theme, direction, n):
    """Steps that each start from the input again: their skips pass the notes of the others."""
    b = GraphBuilder("Net")
    x = last = b.input((1, 8))
    for _ in range(n):
        layer = b.node("Linear", category=C.LINEAR, outputs=[(1, 8)])
        params = {FORMULA: SCALED, "folded": ("tanh",)}
        add = b.node("add", category=C.MERGE, outputs=[(1, 8)], params=params)
        for source, target in ((last, layer), (x, add), (layer, add)):
            b.edge(source, target)
        last = add
    b.output(last)
    graph = b.build()
    for wrap in (None, 500, 900):
        options = LayoutOptions(direction=direction, wrap_width=wrap, wrap_height=wrap)
        scene = layout(graph, theme, options)
        notes = [node.detail for node in scene.nodes if node.circle and node.detail]
        assert notes == ["x + 0.1·y, tanh"] * n
        check_scene(scene, graph, theme)


@pytest.mark.parametrize("direction", list(Direction))
def test_the_outputs_of_a_box_leave_it_side_by_side(theme, direction):
    b = GraphBuilder()
    x = b.input((1, 8))
    lstm = b.node("LSTM", category=C.RECURRENT, outputs=[(1, 8), (1, 4), (1, 2)])
    b.edge(x, lstm)
    for port in range(3):
        head = b.node("Linear", category=C.LINEAR, outputs=[(1, 4)])
        b.edge(lstm, head, source_port=port)
        b.output(head)
    graph = b.build()
    scene = layout(graph, theme, dataclasses.replace(NO_WRAP, direction=direction))
    check_scene(scene, graph, theme)
    port = {e.target: e.source_port for e in graph.edges}
    leaving = {port[e.target]: e.exit_at for e in scene.edges if e.source == lstm}
    assert [leaving[1] - leaving[0], leaving[2] - leaving[1]] == [8, 8]  # in their order
    if direction is Direction.TOP_BOTTOM:  # here the box is wide enough:
        assert leaving[0] == 0  # the first one stays in the middle, on the line of the box


def test_a_box_has_room_for_all_its_outputs(theme):
    b = GraphBuilder()
    x = b.input((1, 90))
    split = b.node("split", category=C.RESHAPE, outputs=[(1, 10)] * 9)
    b.edge(x, split)
    merge = b.node("cat", category=C.MERGE, outputs=[(1, 90)])
    for port in range(9):
        head = b.node("Linear", category=C.LINEAR, outputs=[(1, 10)])
        b.edge(split, head, source_port=port)
        b.edge(head, merge)
    b.output(merge)
    graph = b.build()
    scene = layout(graph, theme, NO_WRAP)
    check_scene(scene, graph, theme)
    box = next(n.box for n in scene.nodes if n.id == split)
    exits = sorted(e.exit_at for e in scene.edges if e.source == split)
    assert [q - p for p, q in pairwise(exits)] == [8] * 8
    assert -box.h / 2 < exits[0] and exits[-1] < box.h / 2


def test_outputs_that_go_to_the_same_places_share_a_line(theme):
    """The two final states of an LSTM, both into the decoder: one wire that names both."""
    b = GraphBuilder()
    x = b.input((1, 8))
    encoder = b.node("LSTM", category=C.RECURRENT, outputs=[(1, 8), (1, 4), (1, 2)])
    decoder = b.node("LSTM", category=C.RECURRENT, outputs=[(1, 8)])
    b.edge(x, encoder)
    for port in range(1, 3):
        b.edge(encoder, decoder, source_port=port)
    b.output(decoder)
    graph = b.build()
    scene = layout(graph, theme, NO_WRAP)
    check_scene(scene, graph, theme)
    states = [e for e in scene.edges if e.source == encoder]
    assert {e.exit_at for e in states} == {0.0} and [e.label for e in states] == ["4, 2", ""]


# --------------------------------------------------------------------------- feedback


def _refinement(steps: int = 3, layers: int = 1):
    """A hidden state and an estimate, both improved again and again by one module (RAFT)."""
    b = GraphBuilder("refine", root_type="Refinement")
    features = b.input((1, 8), label="features")
    state, estimate = (
        b.node("zeros", category=C.TENSOR, label=label, outputs=[(1, size)])
        for label, size in (("h0", 8), ("y0", 2))
    )
    names = [invocation_id("update", t) for t in range(steps)]
    for t, name in enumerate(names):
        group = b.group(name, "Update", module="update", call_index=t)

        def layer(op, category, size, *sources, group=group, t=t):
            n = b.node(op, category=category, group=group, call_index=t, outputs=[(1, size)])
            for source in sources:
                b.edge(source, n)
            return n

        mixed = layer("cat", C.MERGE, 18, features, state, estimate)
        for _ in range(layers):
            mixed = layer("Linear", C.LINEAR, 8, mixed)
        gate, candidate = (layer("Linear", C.LINEAR, 8, mixed) for _ in range(2))
        kept = layer("mul", C.MERGE, 8, gate, state)  # a box stands below: 1 - gate
        rest = layer("rsub", C.OTHER, 8, gate)
        state = layer("add", C.MERGE, 8, kept, layer("mul", C.MERGE, 8, rest, candidate))
        change = layer("Linear", C.LINEAR, 2, state)
        estimate = layer("add", C.MERGE, 2, estimate, change)
    b.output(estimate)
    b.repeat(names, RepeatKind.TIME, repeat_id="updates")
    return simplify(b.build(), 2)


@pytest.mark.parametrize("direction", list(Direction))
def test_what_a_loop_feeds_back_runs_past_its_layers(theme, direction):
    graph = _refinement()
    assert graph.group("update").count == 3
    scene = layout(graph, theme, dataclasses.replace(NO_WRAP, direction=direction))
    check_scene(scene, graph, theme)  # in particular: through no box, and each on its own line
    order = {n.id: i for i, n in enumerate(graph.nodes)}
    (frame,) = [g.box for g in scene.groups if g.id == "update"]
    back = [
        path
        for edge, path in routes(scene, theme)
        if edge.kind is EdgeKind.STATE and order.get(edge.source, 0) > order.get(edge.target, 99)
    ]
    assert len(back) == 3  # both to the start of the next pass, the state to its gate as well
    assert all(inside(Box(p.x, p.y, 0, 0), frame) for path in back for p in path)


def test_a_loop_too_long_for_the_page_wraps_with_its_feedback(theme):
    graph = _refinement(layers=9)
    scene = layout(graph, theme, LayoutOptions(wrap_width=700))
    linear = {n.id for n in graph.nodes if n.op == "Linear"}
    assert len(_rows(scene, linear)) >= 2
    check_scene(scene, graph, theme)


# --------------------------------------------------------------------------- beside the rows


def test_a_side_input_passes_the_rows_above_the_one_it_enters(theme):
    """The encoder's output into the last layer of a decoder that wraps: beside the rows
    before, not through them."""
    b = GraphBuilder("seq2seq", root_type="Seq2Seq")
    source, target = b.input((1, 8), label="source"), b.input((1, 8), label="target")
    encoder = b.group("encoder", "Encoder", module="encoder")
    decoder = b.group("decoder", "Decoder", module="decoder")
    layers = [
        b.node("Linear", category=C.LINEAR, group=group, outputs=[(1, 8)])
        for group in (encoder, encoder, *[decoder] * 10)
    ]
    b.chain([source, *layers[:2]])
    b.chain([target, *layers[2:]])
    b.edge(layers[1], layers[10])
    b.output(layers[-1])
    graph = b.build()
    scene = layout(graph, theme, LayoutOptions(wrap_width=700))
    check_scene(scene, graph, theme)
    rows = _rows(scene, set(layers[2:]))
    boxes = {n.id: n.box for n in scene.nodes}
    entered = boxes[layers[10]].cy
    assert len(rows) >= 2 and entered == max(rows)
    side = next(e for e in scene.edges if e.source == layers[1])
    assert side.entry is Side.TOP
    above = [box for k, box in boxes.items() if k in layers[2:] and box.cy < entered - 1]
    assert max(p.x for p in side.via) > max(box.right for box in above)


@pytest.mark.parametrize("direction", list(Direction))
def test_wires_keep_off_the_border_of_the_figure(theme, direction):
    """Also those that turn into the next row, beside the longest one."""
    graph = _framed_chain(24)
    options = LayoutOptions(direction=direction, wrap_width=700, wrap_height=700, legend=False)
    scene = layout(graph, theme, options)
    check_scene(scene, graph, theme)
    ends = [(p.x, p.y) for _, path in routes(scene, theme) for p in path]
    assert min(min(p) for p in ends) >= 8
    assert max(x for x, _ in ends) <= scene.width - 8
    assert max(y for _, y in ends) <= scene.height - 8
