"""IR model, builder and queries."""

from __future__ import annotations

import pytest
from ir_fixtures import convlstm, residual_cnn

from tensorgami.ir import (
    GraphBuilder,
    GraphError,
)
from tensorgami.vocabulary import OpCategory


def test_edges_get_shapes_and_ports_automatically():
    g = residual_cnn()
    add = next(n for n in g.nodes if n.op == "add")
    ins = g.in_edges(add.id)
    assert [e.target_port for e in ins] == [0, 1]
    assert all(e.shape == (1, 16, 32, 32) for e in ins)
    assert {p.op for p in g.predecessors(add.id)} == {"relu", "Conv2d"}


def test_state_flows_from_one_step_to_the_next():
    g = convlstm(steps=2)
    first_out = [n for n in g.members("cell") if n.op == "mul"][-1]  # h of step 0
    consumers = {n.group for n in g.successors(first_out.id)}
    assert "cell#1" in consumers


def test_lookups_fail_clearly():
    g = residual_cnn()
    with pytest.raises(KeyError, match="unknown node 'nope'"):
        g.node("nope")
    with pytest.raises(KeyError, match="unknown group"):
        g.group("nope")


def test_graph_is_immutable_and_hashable():
    g = residual_cnn()
    with pytest.raises(AttributeError):
        g.name = "x"  # type: ignore[misc]
    with pytest.raises(TypeError):
        g.nodes[1].params["kernel_size"] = 5  # type: ignore[index]
    assert hash(g) == hash(residual_cnn())
    assert len({*g.nodes}) == len(g.nodes)


def test_categories_in_first_appearance_order():
    assert residual_cnn().categories()[:3] == [OpCategory.IO, OpCategory.CONV, OpCategory.NORM]


def test_builder_rejects_bad_references():
    b = GraphBuilder()
    with pytest.raises(GraphError, match="unknown parent"):
        b.group("a.b", "Block", parent="a")
    b.group("a", "Block")
    with pytest.raises(GraphError, match="duplicate group"):
        b.group("a", "Block")
    n = b.node("relu", group="a")
    with pytest.raises(GraphError, match="duplicate node"):
        b.node("relu", node_id=n)
    with pytest.raises(GraphError, match="unknown group"):
        b.node("relu", group="zzz")
    with pytest.raises(GraphError, match="unknown node"):
        b.edge(n, "zzz")
