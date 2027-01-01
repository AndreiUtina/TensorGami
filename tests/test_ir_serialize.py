"""JSON round trips and schema handling."""

from __future__ import annotations

import json

import pytest
from ir_fixtures import ALL, convlstm, residual_cnn, transformer
from random_networks import looping_network

from tensorgami.ir import (
    SCHEMA_VERSION,
    GraphBuilder,
    GraphError,
    NumberType,
    from_dict,
    from_json,
    to_dict,
    to_json,
)
from tensorgami.ir.formula import FORMULA, INPUT
from tensorgami.transforms import simplify


@pytest.mark.parametrize("make", ALL.values(), ids=ALL.keys())
def test_round_trip_is_lossless(make):
    graph = make()
    assert from_json(to_json(graph)) == graph


@pytest.mark.parametrize(
    "graph", [convlstm(), transformer(), *(looping_network(seed)[0] for seed in range(12))]
)
def test_a_folded_graph_survives_the_round_trip(graph):
    """How many a block stands for, how they work together, what each held, and what the wires
    pass on their way. The kind of a loop is only written where there is one."""
    folded = simplify(graph)
    back = from_json(to_json(folded))
    assert back == folded
    assert [(g.count, g.repeat, g.folded) for g in back.groups] == [
        (g.count, g.repeat, g.folded) for g in folded.groups
    ]
    assert [e.through for e in back.edges] == [e.through for e in folded.edges]
    for group in to_dict(folded)["groups"]:
        assert ("repeat" in group) == ("folded" in group) == (group["count"] > 1)


def test_output_is_deterministic_and_versioned():
    text = to_json(residual_cnn())
    assert text == to_json(residual_cnn())
    data = json.loads(text)
    assert data["schema"] == "tensorgami.ir" and data["version"] == SCHEMA_VERSION
    conv = data["nodes"][1]
    assert conv["params"]["kernel_size"] == [3, 3]  # tuples become JSON lists
    assert from_dict(data).nodes[1].params["kernel_size"] == (3, 3)  # and back


def test_types_and_formulas_survive_the_round_trip():
    """What the numbers are is only written where they are not all decimals."""
    b = GraphBuilder("Net")
    x = b.input((1, 4))
    formula = ("mul", (INPUT, 0), ("gt", (INPUT, 0), 0.5))
    positive = b.node("gt", outputs=[(1, 4)], types=[NumberType.BOOL], params={FORMULA: formula})
    b.edge(x, positive)
    b.output(positive)
    graph = b.build()
    data = json.loads(to_json(graph))
    assert [n.get("types") for n in data["nodes"]] == [None, ["bool"], None]
    back = from_dict(data)
    assert back == graph and back.nodes[1].params[FORMULA] == formula
    assert back.nodes[1].type_of(0) is NumberType.BOOL
    assert back.nodes[0].type_of(0) is NumberType.FLOAT


def test_wrong_schema_or_version_is_rejected():
    data = to_dict(residual_cnn())
    with pytest.raises(GraphError, match="not a Tensorgami graph"):
        from_dict({**data, "schema": "other"})
    with pytest.raises(GraphError, match="unsupported graph version 99"):
        from_dict({**data, "version": 99})


def test_malformed_data_reports_the_problem():
    data = to_dict(residual_cnn())
    del data["nodes"][0]["op"]
    with pytest.raises(GraphError, match="malformed graph data: KeyError"):
        from_dict(data)
    data = to_dict(residual_cnn())
    data["nodes"][1]["category"] = "quantum"
    with pytest.raises(GraphError, match="malformed"):
        from_dict(data)
    with pytest.raises(GraphError, match="invalid JSON"):
        from_json("{not json")


def test_invalid_graph_is_rejected_on_load_unless_disabled():
    data = to_dict(residual_cnn())
    data["edges"].append({"source": "n1", "target": "ghost"})
    with pytest.raises(GraphError, match="ghost"):
        from_dict(data)
    assert len(from_dict(data, validate=False).edges) == len(data["edges"])


def test_bad_shape_values_are_rejected():
    data = to_dict(residual_cnn())
    data["nodes"][1]["outputs"] = [["a", 2]]
    with pytest.raises(GraphError, match="invalid shape"):
        from_dict(data)
