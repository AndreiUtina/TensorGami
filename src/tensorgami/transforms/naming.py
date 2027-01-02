"""Call an operation what it does here, where its name in PyTorch does not tell.

``x[index]`` is a ``getitem`` to Python, and ``zeros(n, d).index_add(0, target, x)`` is how a graph
network sums up what its edges bring to each node. A figure should say "Select, by index" and
"Aggregate, sum". The name of an operation alone is not enough for that: it takes the tensors that
come in. So this is the last step at the layer level, when all boxes are there.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import NamedTuple

from tensorgami.ir import DETAIL, KEPT, Edge, Graph, Node, NumberType, ParamValue, Shape
from tensorgami.ir.formula import (
    ADDS,
    FORMULA,
    OPERANDS,
    RELATIONS,
    WEIGHT,
    WRITES,
    Formula,
    X,
    written,
)
from tensorgami.ir.names import in_words, name_of
from tensorgami.transforms.base import numbers_in, ways
from tensorgami.transforms.cleanup import UNCHANGED, WHOLE, is_module
from tensorgami.transforms.writes import from_nothing, index_of, taken
from tensorgami.vocabulary import OpCategory

C = OpCategory


class Named(NamedTuple):
    """What a box says, and its category if that is another one than that of the function."""

    label: str
    detail: str = ""
    category: OpCategory | None = None


#: Reductions over the places of a feature map, or the tokens of a sequence, are poolings
POOLS = {"mean": "Mean", "max": "Max", "min": "Min", "sum": "Sum"}
#: and these may stand beside them: ``mean(x) ‖ std(x)``
BESIDE = POOLS.keys() | {"std", "var", "norm"}
SPREADS = (("std", X), ("var", X))
#: How ``scatter_reduce`` puts together what goes to one place
AGGREGATES = {"prod": "product", "amax": "max", "amin": "min"}
TRUE_OR_FALSE = (
    RELATIONS.keys()
    | {"logical_and", "logical_or", "logical_xor", "logical_not"}
    | {
        "bool",
        "isnan",
        "isinf",
        "isfinite",
        "all",
        "any",
    }
)


class NameOperations:
    """Names such as Select, Aggregate and Mean pooling for the boxes of functions (see the module).
    One that the user named keeps its name, and one that they gave a category keeps that. The
    second line tells the same as ever."""

    name = "name-operations"

    def apply(self, graph: Graph) -> Graph:
        nodes = []
        for n in graph.nodes:
            kept = KEPT in n.params
            other = is_module(n) or "collapsed" in n.params or n.is_input or n.is_output
            named = _named(graph, n) if not other and (kept or not n.label) else None
            if named is not None:
                params = {k: v for k, v in n.params.items() if k != FORMULA}
                params[DETAIL] = named.detail
                category = n.category if kept else named.category or n.category
                label = n.label or named.label
                n = dataclasses.replace(n, label=label, category=category, params=params)
            nodes.append(n)
        return dataclasses.replace(graph, nodes=tuple(nodes))


def _named(graph: Graph, node: Node) -> Named | None:
    op = node.op.rstrip("_")
    if op in NAMING:
        return NAMING[op](graph, node)
    if (found := _pooling(graph, node)) is not None:
        return found
    unnamed = FORMULA not in node.params and node.category not in (C.MERGE, C.TENSOR, C.STOCHASTIC)
    return Named(in_words(op)) if unnamed and "_" in op and not name_of(op) else None


# --------------------------------------------------------------------------- select, replace


def _is_mask(graph: Graph, edge: Edge) -> bool:
    """Do truth values come this way? The comparison that makes them may have no box of its own."""
    for step in reversed(ways(edge)[0]):
        if step[0] in TRUE_OR_FALSE:
            return True
        if step[0] not in UNCHANGED | {"getitem"} or step[0] in ("long", "int", "float"):
            return False
    return graph.node(edge.source).type_of(edge.source_port) is NumberType.BOOL


def _place(graph: Graph, node: Node, places: list[Edge | Formula]) -> str:
    """Where an operation takes something from a tensor, or puts it there. ``places``: the tensors
    that say so, as far as they are known."""
    if node.op.startswith("masked") or any(
        isinstance(at, Edge) and _is_mask(graph, at) for at in places
    ):
        return "by mask"
    index = index_of(node)
    numbers = node.op in ("getitem", "setitem") and "args" in node.params
    if not numbers or any(isinstance(at, tuple) for at in index):
        return "by index"
    return f"[{', '.join('…' if at == '...' else str(at) for at in index)}]"


def _select(graph: Graph, node: Node) -> Named:
    return Named("Select", _place(graph, node, (taken(graph, node) or [])[1:]))


def _replace(graph: Graph, node: Node) -> Named:
    """``x[where] = new``. Into zeros, it scatters the new ones."""
    tensors, new = taken(graph, node), node.params.get("value")
    if tensors and new is None:
        *tensors, new = tensors
    where = _place(graph, node, (tensors or [])[1:])
    if new is not None and not isinstance(new, Edge):
        where += f", with {written(new)}"
    if tensors is None:
        return Named("Write", where)
    if not from_nothing(graph, node):
        return Named("Replace", where)
    if new == 1 and node.op.startswith("scatter"):
        return Named("One-hot", "", C.EMBEDDING)
    return Named("Scatter", where)


def _mask(graph: Graph, node: Node) -> Named:
    value = node.params.get("value")
    lowest = isinstance(value, float) and value < -1e30  # the lowest number that there is
    return Named("Mask", f"with {'−∞' if lowest else written(value)}" if value is not None else "")


def _choice(graph: Graph, node: Node) -> Named | None:
    """``where(mask, x, 0)``. Only between two tensors of the figure it is a choice."""
    if sum(not _is_mask(graph, e) for e in graph.in_edges(node.id)) != 1:
        return None
    fixed = [value for value in node.params.get(OPERANDS, ()) if value is not None]
    weights = [(WEIGHT, name) for name in node.params.get("weights", ())]
    values = [*node.params.get("args", ()), *fixed, *weights]
    if len(values) != 1:
        return None
    if weights:
        return Named("Replace", f"by mask, with {written(values[0])}", C.RESHAPE)
    return Named("Mask", f"with {written(values[0])}", C.OTHER)


# --------------------------------------------------------------------------- aggregate


def _aggregate(graph: Graph, node: Node) -> Named:
    """``zeros.index_add(0, where, x)``: what goes to the same place is put together there. If ones
    go there, it counts them. ``total.index_add(0, where, x)`` adds to the tensors of before."""
    op, how = node.op.rstrip("_"), str(node.params.get("reduce", "sum"))
    adds = op in ADDS and how == "sum"
    tensors = taken(graph, node)
    if op == "bincount" or (adds and tensors and tensors[-1] == 1):
        return Named("Count", "", C.RESAMPLE)
    alone = from_nothing(graph, node) or node.params.get("include_self") is False
    if adds and tensors and not alone:
        return Named("+", "by index", C.MERGE)
    return Named("Aggregate", AGGREGATES.get(how, how), C.RESAMPLE)


# --------------------------------------------------------------------------- pooling


def _pooling(graph: Graph, node: Node) -> Named | None:
    """``x.mean((2, 3))``, ``x.max(1)``: one number of each feature is left for all the places."""
    kinds = _reductions(node)
    edges = graph.in_edges(node.id)
    if not kinds or len(edges) != 1 or "args" in node.params:
        return None
    (e,) = edges
    if graph.node(e.source).type_of(e.source_port) in WHOLE or len(node.output_shapes) < 1:
        return None
    if kinds in (("max",), ("min",)) and {x.source_port for x in graph.out_edges(node.id)} == {1}:
        return Named(f"arg{kinds[0]}")  # the places are read, and not the numbers
    beside = (graph.node(x.target).params.get(FORMULA) for x in graph.out_edges(e.source))
    if any(formula in SPREADS for formula in beside):
        return None  # mean and standard deviation, as for a normalisation
    if not _leaves_features(e.shape or (), node, kinds):
        return None
    if len(kinds) == 1:
        return Named(f"{POOLS[kinds[0]]} pooling", "", C.RESAMPLE)
    return Named("Pooling", " ‖ ".join(kinds), C.RESAMPLE)


def _reductions(node: Node) -> tuple[str, ...]:
    """The reductions that a box is made of, side by side, if it does nothing else."""
    formula: ParamValue = node.params.get(FORMULA)
    if formula is None and KEPT in node.params:
        formula = {"amax": "max", "amin": "min"}.get(node.op, node.op), X
    if not isinstance(formula, tuple):
        return ()
    parts = formula[1:] if formula[0] == "cat" else (formula,)
    if not all(isinstance(part, tuple) and part[1:] == (X,) for part in parts):
        return ()
    kinds = tuple(part[0] for part in parts)
    return kinds if POOLS.keys() & {*kinds} and BESIDE >= {*kinds} else ()


def _leaves_features(before: Shape, node: Node, kinds: tuple[str, ...]) -> bool:
    """Are there still features for each sample? A mean over all of a sample is just a number, and
    so is a sum over its features."""
    if len(kinds) > 1:  # side by side
        return numbers_in(node)[0] > len(kinds)
    after = node.output_shapes[0]
    same = zip(before, after, strict=False)
    left = sum(a == b for a, b in same) if len(after) == len(before) else len(after)
    dims = node.params.get("dim", node.params.get("axis", ()))
    dims = dims if isinstance(dims, tuple) else (dims,)
    of_features = -1 in dims or len(before) - 1 in dims
    if left < 2:
        return left == 1 and dims != () and not of_features
    return len(before) > 2 and not (kinds == ("sum",) and of_features and len(dims) == 1)


# --------------------------------------------------------------------------- layers


def _resized(graph: Graph, node: Node) -> Named | None:
    """``interpolate`` makes a feature map larger, or smaller."""
    edges = graph.in_edges(node.id)
    before, after = edges[0].shape if edges else None, node.output_shapes[0]
    if not before or len(before) != len(after) or None in (*before, *after):
        return None
    smaller = all(a <= b for a, b in zip(after[2:], before[2:], strict=True)) and before != after
    return Named("Downsample") if smaller else None


def _linear(graph: Graph, node: Node) -> Named | None:
    """``addmm(bias, x, weight)`` is a linear layer: GPT-2 has its own."""
    weights, edges = node.params.get("weights", ()), graph.in_edges(node.id)
    if len(weights) != 2 or len(edges) != 1 or not (shape := edges[0].shape):
        return None
    return Named("Linear", f"{shape[-1]}→{node.output_shapes[0][-1]}")


NAMING: dict[str, Callable[[Graph, Node], Named | None]] = {
    **dict.fromkeys(("getitem", "masked_select", "index_select", "gather", "take"), _select),
    "take_along_dim": _select,
    **dict.fromkeys(WRITES, _replace),
    "masked_fill": _mask,
    "where": _choice,
    **dict.fromkeys(("index_add", "index_reduce", "scatter_add", "scatter_reduce"), _aggregate),
    "segment_reduce": _aggregate,
    "bincount": _aggregate,
    "interpolate": _resized,
    "addmm": _linear,
}
