"""Transform protocol, pipelines, and shared graph-rewriting helpers.

Every transform is ``Graph → Graph`` and returns a new, validated graph; the input is never
modified (graphs are immutable).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import Protocol

from tensorgami.ir import (
    Edge,
    Graph,
    GraphValidator,
    Group,
    Node,
    NumberType,
    ParamValue,
    Repeat,
)
from tensorgami.ir.formula import OPERANDS
from tensorgami.vocabulary import EdgeKind, OpCategory


class GraphTransform(Protocol):
    name: str

    def apply(self, graph: Graph) -> Graph: ...


class Pipeline:
    """Applies transforms in order; is itself a transform, so pipelines nest."""

    name = "pipeline"

    def __init__(self, transforms: Sequence[GraphTransform]) -> None:
        self.transforms = list(transforms)

    def apply(self, graph: Graph) -> Graph:
        for transform in self.transforms:
            graph = transform.apply(graph)
        return graph

    def __repr__(self) -> str:
        return f"Pipeline([{', '.join(t.name for t in self.transforms)}])"


# --------------------------------------------------------------------------- helpers


def rebuild(
    graph: Graph,
    *,
    nodes: Iterable[Node] | None = None,
    edges: Iterable[Edge] | None = None,
    groups: Iterable[Group] | None = None,
    repeats: Iterable[Repeat] | None = None,
) -> Graph:
    """A new graph with some parts replaced; repeats pointing at removed groups are dropped
    and edges are normalised. Always validated: a transform bug fails loudly here."""
    groups = tuple(graph.groups if groups is None else groups)
    group_ids = {g.id for g in groups}
    repeats = tuple(graph.repeats if repeats is None else repeats)
    kept_repeats = []
    for r in repeats:
        alive = tuple(g for g in r.groups if g in group_ids)
        if len(alive) >= 2:
            kept_repeats.append(dataclasses.replace(r, groups=alive))
    new = dataclasses.replace(
        graph,
        nodes=tuple(graph.nodes if nodes is None else nodes),
        edges=tuple(normalize_edges(graph.edges if edges is None else edges)),
        groups=groups,
        repeats=tuple(kept_repeats),
    )
    return GraphValidator().ensure_valid(new)


#: In ``Edge.through``: what comes next is another way in which the same tensor is read
AND = ("and",)

Way = tuple[ParamValue, ...]  # what happens to a tensor between two boxes, step by step


def ways(edge: Edge) -> list[Way]:
    """The ways in which the target of an edge reads its tensor: ``x`` and its transpose."""
    found: list[list[ParamValue]] = [[]]
    for step in edge.through:
        if step == AND:
            found.append([])
        else:
            found[-1].append(step)
    return [tuple(way) for way in found]


def read_in(edge: Edge, found: Iterable[Way]) -> Edge:
    """The edge with other :func:`ways`, each of them once."""
    first, *others = dict.fromkeys(found)
    through = (*first, *(step for way in others for step in (AND, *way)))
    return dataclasses.replace(edge, through=through)


def normalize_edges(edges: Iterable[Edge]) -> list[Edge]:
    """Drop duplicates (same source port, target and kind) and number each target's input
    ports 0, 1, … in order."""
    unique: dict[tuple, Edge] = {}
    for e in edges:
        tensor = e.source, e.source_port, e.target, e.kind
        first = unique.setdefault(tensor, e)
        if e.through != first.through:
            unique[tensor] = read_in(first, [*ways(first), *ways(e)])
    next_port: dict[str, int] = {}
    out = []
    for e in unique.values():
        port = next_port.get(e.target, 0)
        next_port[e.target] = port + 1
        out.append(e if e.target_port == port else dataclasses.replace(e, target_port=port))
    return out


#: ``params`` key of the first ``+`` of a running total (``total = 0``, then ``total + x``), which
#: has a single input. It stays while loops are looked for, so that every pass has its ``+``.
FROM_ZERO = "from_zero"

#: ``params`` key of a box that stands for a chain, ``total + a + b + …``, whose terms are the
#: passes of a loop, and so takes them one by one
COLLECTS = "collects"

#: Arithmetic, where a whole number is a scale or a shift like any other: ``2**i * x``
ARITHMETIC = frozenset({"add", "sub", "mul", "div", "true_divide", "pow", "rsub", "rdiv", "rpow"})


def settings(node: Node) -> tuple:
    """The settings that tell two layers apart: kernel, dilation, axis, slice… Copies may still
    differ in what follows the depth, i.e. dropout rates and other decimal numbers (the scale of
    a residual), in the names of the weights they read, and in what the first of them begins
    with: a constant, where the others go on from the copy before."""
    if node.category is OpCategory.REGULARIZATION:
        return ()
    free = ("weights", "buffers", FROM_ZERO, OPERANDS)
    numbers = (float, int) if node.op.rstrip("_") in ARITHMETIC else (float,)
    return tuple((k, _without(numbers, v)) for k, v in sorted(node.params.items()) if k not in free)


def _without(numbers: tuple[type, ...], value: ParamValue) -> ParamValue:
    if isinstance(value, tuple):
        return tuple(_without(numbers, v) for v in value)
    return "number" if type(value) in numbers else value


def numbers_in(node: Node, port: int = 0) -> tuple[int, int]:
    """How many numbers an output has: the known sizes, multiplied, and how many are unknown."""
    shape = node.output_shapes[port] if port < len(node.output_shapes) else ()
    known = [size for size in shape if size is not None]
    return math.prod(known), len(shape) - len(known)


def data_inputs(graph: Graph, node_id: str) -> list[Edge]:
    return [e for e in graph.in_edges(node_id) if e.kind in (EdgeKind.DATA, EdgeKind.STOCHASTIC)]


def without_groups(graph: Graph, removed: set[str]) -> list[Group]:
    """Groups minus ``removed`` and all their descendants."""
    gone = set(removed)
    for gid in removed:
        gone.update(g.id for g in graph.descendants(gid))
    return [g for g in graph.groups if g.id not in gone]


def collapse(
    graph: Graph,
    units: Mapping[str, tuple[set[str], Callable[[list[tuple[str, int]]], Node]]],
    *,
    removed_groups: set[str] = frozenset(),
    back: Collection[Edge] = (),
) -> Graph:
    """Replace each unit (a set of node ids) by one summary node.

    ``units`` maps a key to ``(node ids, make_node)``; ``make_node`` receives the unit's
    distinct outgoing (node, port) pairs in order and returns the summary node, whose output
    port *k* stands for the *k*-th pair. Copies of one module number their outputs alike, also
    if only one of them has a certain tensor read outside. Edges inside a unit disappear, but for
    those in ``back``, which lead from the summary node to itself; edges crossing its border are
    re-attached to the summary node.
    """
    owner: dict[str, str] = {}
    for key, (members, _) in units.items():
        for node_id in members:
            owner[node_id] = key
    exits: dict[str, list[tuple[str, int]]] = {key: [] for key in units}
    for e in graph.edges:
        key = owner.get(e.source)
        if key is not None and (owner.get(e.target) != key or e in back):
            pair = (e.source, e.source_port)
            if pair not in exits[key]:
                exits[key].append(pair)
    inside: dict[str, list[str]] = {key: [] for key in units}
    for n in graph.nodes:
        if n.id in owner:
            inside[owner[n.id]].append(n.id)
    for copies in _copies(graph, units):
        if len({len(inside[key]) for key in copies}) == 1:
            pairs = [(inside[key].index(n), port) for key in copies for n, port in exits[key]]
            for key in copies:
                exits[key] = [(inside[key][place], port) for place, port in dict.fromkeys(pairs)]
    summaries = {key: make(exits[key]) for key, (_, make) in units.items()}

    nodes: list[Node] = []
    placed: set[str] = set()
    for n in graph.nodes:  # each summary takes the place of its unit's first node
        key = owner.get(n.id)
        if key is None:
            nodes.append(n)
        elif key not in placed:
            placed.add(key)
            nodes.append(summaries[key])
    for key, summary in summaries.items():  # units without nodes still get their summary
        if key not in placed:
            nodes.append(summary)

    edges: list[Edge] = []
    for e in graph.edges:
        src_key, tgt_key = owner.get(e.source), owner.get(e.target)
        if src_key is not None and src_key == tgt_key and e not in back:
            continue
        source, port = e.source, e.source_port
        if src_key is not None:
            source, port = summaries[src_key].id, exits[src_key].index((e.source, e.source_port))
        target = summaries[tgt_key].id if tgt_key is not None else e.target
        edges.append(dataclasses.replace(e, source=source, source_port=port, target=target))
    return rebuild(graph, nodes=nodes, edges=edges, groups=without_groups(graph, removed_groups))


def _copies(graph: Graph, units: Iterable[str]) -> list[list[str]]:
    """The groups among ``units`` that are copies of each other: they stand at the same place in
    the copies of a repeat."""
    kind = {key: key for key in units}  # group → the first of its copies
    for r in graph.repeats:
        inside = [
            [g.id for g in (graph.group(copy), *graph.descendants(copy)) if g.id in kind]
            for copy in r.groups
        ]
        if len({len(groups) for groups in inside}) == 1:
            for twins in zip(*inside, strict=True):
                same = {kind[key] for key in twins}
                kind |= {key: kind[twins[0]] for key, first in kind.items() if first in same}
    copies: dict[str, list[str]] = {}
    for key, first in kind.items():
        copies.setdefault(first, []).append(key)
    return [keys for keys in copies.values() if len(keys) > 1]


def exit_shapes(graph: Graph, exits: list[tuple[str, int]]) -> tuple:
    shapes = []
    for node_id, port in exits:
        outputs = graph.node(node_id).output_shapes
        shapes.append(outputs[port] if port < len(outputs) else ())
    return tuple(shapes)


def exit_types(graph: Graph, exits: list[tuple[str, int]]) -> tuple[NumberType, ...]:
    types = tuple(graph.node(node_id).type_of(port) for node_id, port in exits)
    return types if set(types) - {NumberType.FLOAT} else ()


def summary_node(
    graph: Graph,
    node_id: str,
    exits: list[tuple[str, int]],
    *,
    op: str,
    category: OpCategory,
    group: str,
    label: str = "",
    module: str = "",
    call_index: int = 0,
    size: int = 0,
) -> Node:
    return Node(
        node_id,
        op,
        category,
        label,
        group,
        call_index,
        {"collapsed": size} if size else {},
        exit_shapes(graph, exits),
        module,
        output_types=exit_types(graph, exits),
    )
