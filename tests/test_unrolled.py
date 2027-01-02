"""The unrolled view: recurrence as a time × layer grid (step 11a; no torch needed)."""

from __future__ import annotations

import pytest
from ir_fixtures import convlstm, residual_cnn
from layout_checks import check_scene, routes

from tensorgami.ir import LAYER, ROLE, STEP, Graph, GraphBuilder
from tensorgami.layout import LayoutOptions, layout
from tensorgami.transforms import pipeline_for
from tensorgami.transforms.unroll import UnrollRecurrence
from tensorgami.views import get_view
from tensorgami.vocabulary import EdgeKind
from tensorgami.vocabulary import OpCategory as C


def fused_lstm(steps: int = 5, layers: int = 2) -> Graph:
    """``nn.LSTM(8, 32, num_layers, batch_first=True)`` traced as one call, then a head on
    the last layer's final hidden state (``h_n[-1]``)."""
    b = GraphBuilder("classifier", root_type="LSTMClassifier")
    x = b.input((1, steps, 8))
    params = {"hidden_size": 32, "num_layers": layers, "batch_first": True}
    final = (layers, 1, 32)
    lstm = b.node(
        "LSTM",
        category=C.RECURRENT,
        module="lstm",
        params=params,
        outputs=[(1, steps, 32), final, final],
    )
    b.edge(x, lstm)
    head = b.node("Linear", category=C.LINEAR, module="head", outputs=[(1, 4)])
    b.edge(lstm, head, source_port=1)
    b.output(head)
    return b.build()


def unrolled(graph: Graph, max_steps: int = 4) -> Graph:
    return UnrollRecurrence(max_steps).apply(pipeline_for(2, fold_time=False).apply(graph))


def grid_nodes(graph: Graph, role: str = "cell"):
    return [n for n in graph.nodes if n.params.get(ROLE) == role]


# --------------------------------------------------------------------------- transform


def test_a_fused_lstm_becomes_layers_times_steps_cells():
    g = unrolled(fused_lstm(steps=3, layers=2))
    cells = grid_nodes(g)
    assert len(cells) == 6
    assert {(n.params[LAYER], n.params[STEP]) for n in cells} == {
        (k, t) for k in range(2) for t in range(3)
    }
    assert {n.op for n in cells} == {"LSTMCell"} and cells[0].params["hidden_size"] == 32
    states = [e for e in g.edges if e.kind is EdgeKind.STATE]
    assert len(states) == 2 * 2 * 2  # h and c, 2 layers, 2 step transitions
    (head,) = [n for n in g.nodes if n.op == "Linear"]
    (into_head,) = g.in_edges(head.id)
    assert g.node(into_head.source).params[LAYER] == 1  # h_n[-1]: the top layer…
    assert g.node(into_head.source).params[STEP] == 2  # …at the last step


def test_long_sequences_keep_the_first_steps_and_the_last():
    g = unrolled(fused_lstm(steps=9), max_steps=4)
    assert sorted({n.params[STEP] for n in grid_nodes(g)}) == [0, 1, 2, 8]
    assert [n.label for n in grid_nodes(g, "in")] == ["x_{1}", "x_{2}", "x_{3}", "x_{9}"]
    bridges = [
        e for e in g.edges if e.kind is EdgeKind.STATE and g.node(e.target).params[STEP] == 8
    ]
    assert bridges and all(g.node(e.source).params[STEP] == 2 for e in bridges)


def test_max_steps_is_checked():
    with pytest.raises(ValueError, match="max_steps"):
        UnrollRecurrence(1)


# --------------------------------------------------------------------------- layout


def test_grid_layout_keeps_the_invariants(theme):
    g = unrolled(convlstm(steps=3))
    scene = layout(g, theme, LayoutOptions(wrap_width=None, wrap_height=None))
    check_scene(scene, g, theme)


def recurrent(op: str, *read: int) -> Graph:
    """One recurrent layer over three steps, and a head on each of the outputs that are read:
    the sequence (0) or a final state (1 and, of an LSTM, 2)."""
    b = GraphBuilder("m", root_type="M")
    x = b.input((1, 3, 8), label="x")
    params = {"hidden_size": 8, "num_layers": 1, "batch_first": True}
    outputs = [(1, 3, 8), (1, 1, 8), (1, 1, 8)][: 3 if op == "LSTM" else 2]
    rnn = b.node(op, category=C.RECURRENT, module="rnn", params=params, outputs=outputs)
    b.edge(x, rnn)
    for port in read:
        head = b.node("Linear", category=C.LINEAR, module=f"head{port}", outputs=[(1, 4)])
        b.edge(rnn, head, source_port=port)
        b.output(head)
    return b.build()


def test_what_every_step_gives_to_one_layer_joins_on_the_way(theme):
    g = unrolled(recurrent("GRU", 0))
    scene = layout(g, theme, LayoutOptions(wrap_width=None, wrap_height=None))
    check_scene(scene, g, theme)
    head = next(n.id for n in g.nodes if n.op == "Linear")
    into = [path for edge, path in routes(scene, theme) if edge.target == head]
    assert len(into) == 3 and len({path[0].x for path in into}) == 3  # one from every step
    assert len({path[-2].y for path in into}) == 1  # on one line into the layer


# --------------------------------------------------------------------------- views


def test_auto_unrolls_traced_loops_only():
    auto = get_view("auto")
    assert auto.choose(convlstm(steps=3)) is get_view("unrolled")
    assert auto.choose(fused_lstm()) is get_view("block")  # one call: the block view
    assert auto.choose(residual_cnn()) is get_view("block")
