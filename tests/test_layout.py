"""Layout engine and labels on hand-built graphs (no torch needed)."""

from __future__ import annotations

import dataclasses

import pytest
from ir_fixtures import ALL, convlstm, residual_cnn
from layout_checks import check_scene, routes

from tensorgami.ir import GraphBuilder, Node, RepeatKind, invocation_id
from tensorgami.ir.formula import X
from tensorgami.layout import Direction, Labeler, LayeredLayout, LayoutOptions, layout
from tensorgami.transforms import simplify
from tensorgami.vocabulary import EdgeKind
from tensorgami.vocabulary import OpCategory as C

NO_WRAP = LayoutOptions(wrap_width=None, wrap_height=None)


# --------------------------------------------------------------------------- labels


@pytest.mark.parametrize(
    ("node", "label", "detail"),
    [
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
        (Node("n", "sum", C.OTHER, params={"args": ((1, 2),)}), "sum", ""),  # its axes: not shown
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


@pytest.mark.parametrize("make", [ALL["residual_cnn"], ALL["vae"]])
@pytest.mark.parametrize("direction", list(Direction))
def test_layout_invariants(theme, make, direction):
    graph = simplify(make(), 2)
    options = LayoutOptions(direction=direction, wrap_width=None, wrap_height=None)
    scene = LayeredLayout(options).layout(graph, theme)
    check_scene(scene, graph, theme, monotonic="x" if direction is Direction.LEFT_RIGHT else "y")


def test_wrapped_layouts_keep_the_invariants(theme):
    graph = simplify(ALL["unet"](), 3)
    scene = LayeredLayout(LayoutOptions(wrap_width=400)).layout(graph, theme)
    check_scene(scene, graph, theme)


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


def _rows(scene, ids) -> set[int]:
    return {round(n.box.cy) for n in scene.nodes if n.id in ids}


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


def test_an_encoder_and_its_decoder_stand_side_by_side(theme):
    """The decoder takes the encoder's output partway along it: both stacks run in parallel,
    starting level, and the encoder's output enters the decoder from the side."""
    graph = _encoder_decoder()
    scene = layout(graph, theme, LayoutOptions(direction="TB", wrap_width=None, wrap_height=None))
    frames = {g.id: g.box for g in scene.groups}
    enc, dec = frames["encoder"], frames["decoder"]
    assert enc.right < dec.x and enc.y == dec.y  # beside it, from the same height
    check_scene(scene, graph, theme)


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


def test_origami_layouts_keep_the_invariants(origami):
    graph = simplify(ALL["transformer"](), 2)
    options = LayoutOptions.for_style(origami, direction="TB", wrap_width=None, wrap_height=None)
    scene = LayeredLayout(options).layout(graph, origami)
    check_scene(scene, graph, origami, monotonic="y")


@pytest.mark.parametrize(
    ("option", "error", "message"),
    [
        ({"wrap_width": "wide"}, TypeError, "wrap_width: expected a number or None"),
        ({"margin": -4}, ValueError, "margin: must be ≥ 0"),
    ],
)
def test_layout_options_are_checked(option, error, message):
    with pytest.raises(error, match=message):
        LayoutOptions(**option)


# --------------------------------------------------------------------------- a track per tensor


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


def test_a_loop_too_long_for_the_page_wraps_with_its_feedback(theme):
    graph = _refinement(layers=9)
    scene = layout(graph, theme, LayoutOptions(wrap_width=700))
    linear = {n.id for n in graph.nodes if n.op == "Linear"}
    assert len(_rows(scene, linear)) >= 2
    check_scene(scene, graph, theme)


# --------------------------------------------------------------------------- beside the rows
