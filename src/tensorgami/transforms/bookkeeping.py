"""Hide the bookkeeping: what a network computes besides its layers.

A trace has all of it: how a mask is made, how tokens are picked, the arithmetic of a normalisation
that somebody wrote out. At the layer level a figure needs little of that, and never as boxes that
look like layers:

* a module of the user's own that holds no layer *is* a layer: one box with its name
  (:class:`CloseCustomLayers`);
* what is computed from constants alone is a constant, and gets no box
  (:class:`RemoveComputedConstants`);
* arithmetic on indices and masks says where, not what: the wire goes past it
  (:class:`RemoveIndexArithmetic`).

The arithmetic that is left becomes formulas (:mod:`tensorgami.transforms.arithmetic`). Copies of
one structure fold into one frame later, so all of them are treated alike here.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping
from functools import partial

from tensorgami.ir import LOOP, MODELS, ROOT, Edge, Graph, Group, Node, NumberType
from tensorgami.ir.formula import (
    CONSTANT,
    FUNCTIONS,
    JOINED,
    OPERANDS,
    REDUCTIONS,
    Formula,
    formula_of,
    is_arithmetic,
    leaves,
)
from tensorgami.transforms.arithmetic import CURVED
from tensorgami.transforms.base import (
    FROM_ZERO,
    collapse,
    numbers_in,
    rebuild,
    summary_node,
    ways,
)
from tensorgami.transforms.cleanup import (
    CONVERSIONS,
    LOOKUPS,
    WEIGHTS,
    WHOLE,
    computes,
    constants,
    is_module,
    is_trained,
    passed,
    with_constants,
)
from tensorgami.transforms.collapse import content_category
from tensorgami.vocabulary import CONTAINERS, EdgeKind, OpCategory

C = OpCategory
#: Operations that make a layer, if they have trained weights
LAYERS = frozenset({C.CONV, C.LINEAR, C.NORM, C.EMBEDDING})
#: These are always drawn: layers without weights, noise, a loss
SHOWN = frozenset({C.RECURRENT, C.ATTENTION, C.RESAMPLE, C.STOCHASTIC, C.LOSS, C.IO})
#: What a module of the user's own is by its name, where the importer does not know
NAMED = ((("posit", "fourier", "sinusoid", "rotary"), C.EMBEDDING), (("pool",), C.RESAMPLE))

#: Operations that take entries of their first tensor where the others say,
TAKES = LOOKUPS | {"masked_select", "masked_fill", "repeat_interleave"}
#: that put the last one there,
PUTS = frozenset(
    """setitem scatter scatter_add index_add index_copy index_put masked_scatter""".split()
)
#: and that read nothing but an index or a mask
READS = frozenset({"nonzero", "argwhere", "one_hot", "embedding"})
BOOL = NumberType.BOOL
#: Conversions to decimal numbers
DECIMAL = frozenset({"float", "double", "half", "bfloat16"})

Tensor = tuple[str, int]  # an operation and which of its outputs


def _op(node: Node) -> str:
    return node.op.rstrip("_")


def _twins(graph: Graph) -> list[tuple[str, ...]]:
    """Operations at the same place in copies that do the same."""
    found: list[tuple[str, ...]] = []
    for repeat in graph.repeats:
        copies = [graph.nodes_under(g) for g in repeat.groups]
        if len({tuple(n.op for n in copy) for copy in copies}) == 1:
            found += [tuple(n.id for n in place) for place in zip(*copies, strict=True)]
    return found


def _agreed(chosen: set[str], twins: Iterable[tuple[str, ...]]) -> set[str]:
    """Those of ``chosen`` whose twins are chosen, too."""
    while split := {n for same in twins if 0 < len(chosen & {*same}) < len(same) for n in same}:
        chosen = chosen - split
    return chosen


# --------------------------------------------------------------------------- custom layers


class CloseCustomLayers:
    """A module of the user's own that computes something, but holds no layer, becomes one box with
    its name: an ``RMSNorm``, a rotary embedding, an activation.

    It stays open if there is a better way to say what it does: if it only wraps an activation or
    a dropout, or if it is one ``+`` or ``‖`` of different tensors (positions added to the data).
    One that makes a mask or an index stays open, too, so that the next steps can hide it."""

    name = "close-custom-layers"

    def apply(self, graph: Graph) -> Graph:
        layered: set[str] = set()  # modules with layers inside
        computing: dict[str, list[Node]] = {}  # and those with arithmetic
        weights: set[str] = set()  # what is made of trained weights alone
        for n in graph.nodes:
            reads = graph.in_edges(n.id)
            if computes(n) and (is_trained(n) or reads) and all(e.source in weights for e in reads):
                weights.add(n.id)
            around = [n.group, *(g.id for g in graph.ancestors(n.group))]
            if self._is_layer(n, reads, weights):
                layered.update(around)
            elif n.category in (C.OTHER, C.MERGE, *LAYERS):
                for g in around:
                    computing.setdefault(g, []).append(n)
        own = {
            g.id
            for g in graph.groups
            if g.id in computing.keys() - layered
            and self._is_custom(graph, g)
            and self._needs_name(graph, g, computing[g.id])
        }
        units, removed = {}, set()
        for g in graph.groups:
            if g.id in own and own.isdisjoint(a.id for a in graph.ancestors(g.id)):
                members = {n.id for n in graph.nodes_under(g.id)}
                units[g.id] = members, partial(self._box, graph, g, members)
                removed |= {child.id for child in graph.children(g.id)}
        return collapse(graph, units, removed_groups=removed) if units else graph

    @staticmethod
    def _is_layer(node: Node, reads: list[Edge], weights: set[str]) -> bool:
        if is_module(node):  # any module that is one operation, but for these
            return node.category not in (C.ACTIVATION, C.REGULARIZATION, C.RESHAPE)
        of_weights = is_trained(node) or any(
            e.source in weights or any(WEIGHTS in step for step in e.through) for e in reads
        )
        return node.category in SHOWN or (node.category in LAYERS and of_weights)

    @staticmethod
    def _is_custom(graph: Graph, group: Group) -> bool:
        model = group.parent is None or (group.parent == ROOT and MODELS in graph.metadata)
        return not model and group.type_name not in CONTAINERS and group.type_name != LOOP

    @staticmethod
    def _needs_name(graph: Graph, group: Group, computing: list[Node]) -> bool:
        members = graph.nodes_under(group.id)
        ids = {n.id for n in members}
        gives = [
            n.type_of(e.source_port)
            for n in members
            for e in graph.out_edges(n.id)
            if e.target not in ids
        ]
        if gives and WHOLE.issuperset(gives):
            return False
        if len(computing) > 1 or computing[0].category is not C.MERGE:
            return True
        tables = sum(n.category is C.TENSOR and not graph.in_edges(n.id) for n in members)
        tensors = {(e.source, e.source_port) for e in _entries(graph, ids)}
        return len(graph.in_edges(computing[0].id)) != len(tensors) + tables

    @staticmethod
    def _box(graph: Graph, g: Group, members: set[str], exits: list[Tensor]) -> Node:
        name = g.type_name.lower()
        category = g.category or next(
            (category for words, category in NAMED if any(w in name for w in words)), None
        )
        if category is None and _is_activation(graph, members, exits):
            category = C.ACTIVATION
        return summary_node(
            graph,
            f"<{g.id}>",
            exits,
            op=g.type_name,
            category=category or content_category(graph, g.id),
            group=g.id,
            label=g.label,
            module=g.module,
            call_index=g.call_index,
            size=len(members),
        )


def _entries(graph: Graph, members: set[str]) -> list[Edge]:
    return [
        e
        for n in graph.nodes
        if n.id in members
        for e in graph.in_edges(n.id)
        if e.source not in members
    ]


def _is_activation(graph: Graph, members: set[str], exits: list[Tensor]) -> bool:
    """Does it change each number of one tensor on its own, and not just scale it?"""
    ends = {(e.source, e.source_port) for e in _entries(graph, members)}, set(exits)
    if any(len(end) != 1 for end in ends):
        return False
    before, after = (numbers_in(graph.node(node_id), port) for ((node_id, port),) in ends)
    if before != after:
        return False
    nodes = [n for n in map(graph.node, members) if n.category is not C.REGULARIZATION]
    mixes = REDUCTIONS | JOINED | {"cumsum", "cumprod", "argmax", "argmin"}
    alone = all(
        n.category is C.ACTIVATION
        or (is_arithmetic(n) and _op(n) not in mixes)
        or (n.category is C.TENSOR and not graph.in_edges(n.id))
        or _op(n) in ("where", "masked_fill")
        for n in nodes
    )
    bends = CURVED | {"where", "maximum", "minimum", "clip", "clamp_min", "clamp_max"}
    return alone and any(n.category is C.ACTIVATION or _op(n) in bends for n in nodes)


# --------------------------------------------------------------------------- constants


class RemoveComputedConstants:
    """What is computed from constants alone (:class:`~.cleanup.RemoveConstants`) is a constant as
    well: a causal mask, the frequencies of a sinusoid. What reads it keeps a note
    (:data:`~tensorgami.ir.formula.OPERANDS`), and a merge that is left with one tensor is plain
    arithmetic: ``+ eye``.

    A table that is added to the data or put beside it stays, as a source named by its functions
    (``sin, cos``), and so does a constant that the model returns."""

    name = "remove-computed-constants"

    def apply(self, graph: Graph) -> Graph:
        twins = _twins(graph)
        gone = self._constants(graph, twins)
        tables = {
            e.source
            for e in graph.edges
            if e.source in gone and e.target not in gone and self._stays(graph, e)
        }
        values: dict[str, Formula] = {}
        for n in graph.nodes:
            if n.id in gone - tables:
                values[n.id] = self._value(graph, n, values)
        single = _agreed({n.id for n in graph.nodes if self._is_left(graph, n, values)}, twins)
        if not (gone or single):
            return graph
        nodes = []
        for n in graph.nodes:
            if n.id in values:
                continue
            if n.id in tables:
                label = ", ".join(self._made_with(graph, n.id))
                n = dataclasses.replace(n, category=C.TENSOR, label=label, params={})
            else:
                n = with_constants(graph, n, values)
            nodes.append(dataclasses.replace(n, category=C.OTHER) if n.id in single else n)
        edges = [e for e in graph.edges if e.source not in values and e.target not in gone]
        return rebuild(graph, nodes=nodes, edges=edges)

    @staticmethod
    def _constants(graph: Graph, twins: list[tuple[str, ...]]) -> set[str]:
        """What is made of constants alone, in every copy."""
        only_here: set[str] = set()  # in one copy, but not in others
        while (found := constants(graph, only_here)) != (left := _agreed(found, twins)):
            only_here |= found - left
        return found

    @staticmethod
    def _is_left(graph: Graph, node: Node, values: Mapping[str, Formula]) -> bool:
        """Is it a merge with constants, and just one tensor?"""
        if node.category is not C.MERGE or node.id in values or FROM_ZERO in node.params:
            return False
        sources = [e.source for e in graph.in_edges(node.id)]
        noted = node.params.get(OPERANDS, (None,))
        fixed = not noted or any(value is not None for value in noted)
        others = sum(source not in values for source in sources)
        return others == 1 and (fixed or others < len(sources))

    def _stays(self, graph: Graph, edge: Edge) -> bool:
        reader = graph.node(edge.target)
        joins = reader.category is C.MERGE and _op(reader) in JOINED | {"add", "sub"}
        return reader.is_output or (joins and bool(self._made_with(graph, edge.source)))

    @staticmethod
    def _made_with(graph: Graph, node_id: str) -> tuple[str, ...]:
        """The functions that made a table, or the last ones on each way if there are several."""
        found: list[str] = []
        waiting, seen = [node_id], {node_id}
        while waiting:
            n = graph.node(waiting.pop())
            if _op(n) in FUNCTIONS:
                found.append(_op(n))
                continue
            sources = [e.source for e in graph.in_edges(n.id) if e.source not in seen]
            waiting += reversed(sources)
            seen.update(sources)
        return tuple(dict.fromkeys(found))

    @staticmethod
    def _value(graph: Graph, node: Node, values: dict[str, Formula]) -> Formula:
        """A number that was computed from numbers, such as ``√64``. Any other is just a
        constant."""
        brought = [values.get(e.source, (CONSTANT, "")) for e in graph.in_edges(node.id)]
        formula = formula_of(node, brought)
        numbers = [*leaves(formula)] if formula is not None else [None]
        plain = len(numbers) <= 2 and all(isinstance(x, (int, float)) for x in numbers)
        return formula if plain else (CONSTANT, "")


# --------------------------------------------------------------------------- indices and masks


class RemoveIndexArithmetic:
    """Bypass what works on indices and masks (whole numbers and truth values go in and come out,
    or decimals that a conversion cuts off) to choose the entries of another tensor, or for a layer:
    the wire leads from what they were made of to where they are used. If their values go on, they
    keep their box: ``x * mask``, ``(ids + 1)[mask]``."""

    name = "remove-index-arithmetic"

    def apply(self, graph: Graph) -> Graph:
        hidden = self._hidden(graph)
        if not hidden:
            return graph
        brought: dict[str, list[Edge]] = {}  # what a hidden operation reads, past other hidden ones
        edges: list[Edge] = []
        for n in graph.nodes:
            reads = [
                past
                for e in graph.in_edges(n.id)
                for past in (
                    [passed(before, e, graph.node(e.source)) for before in brought[e.source]]
                    if e.source in hidden
                    else [e]
                )
            ]
            if n.id in hidden:
                brought[n.id] = reads
            else:
                edges += reads
        return rebuild(graph, nodes=[n for n in graph.nodes if n.id not in hidden], edges=edges)

    @staticmethod
    def _hidden(graph: Graph) -> set[str]:
        masks: set[str] = set()  # also those written in decimals: 0 and −∞
        found: set[str] = set()
        for n in graph.nodes:
            reads, uses = graph.in_edges(n.id), graph.out_edges(n.id)
            if not reads or not computes(n) or n.params.get("weights"):
                continue
            if any(e.kind is not EdgeKind.DATA for e in (*reads, *uses)):
                continue
            takes = {
                BOOL if e.source in masks else graph.node(e.source).type_of(e.source_port)
                for e in reads
            }
            gives = {n.type_of(port) for port in range(len(n.output_shapes))}
            if takes == {BOOL} and _op(n) not in REDUCTIONS and is_arithmetic(n):
                masks.add(n.id)
            converts = _op(n) in CONVERSIONS.values()
            if n.id in masks or ((converts or takes <= WHOLE) and gives <= WHOLE):
                found.add(n.id)
        twins = _twins(graph)
        while True:
            hidden = set(found)
            for n in reversed(graph.nodes):
                if n.id in hidden:
                    uses = graph.out_edges(n.id)
                    many = len(graph.in_edges(n.id)) > 1 and len({e.target for e in uses}) > 1
                    if many or not all(e.target in hidden or _chooses(graph, e) for e in uses):
                        hidden.discard(n.id)
            hidden = _agreed(hidden, twins)
            if hidden == found:
                return found
            found = hidden


def _chooses(graph: Graph, edge: Edge) -> bool:
    """Does an index or a mask come this way: to choose something, or for a layer? Whole numbers may
    be data as well: what is chosen from, and what is put into another tensor."""
    reader, op = graph.node(edge.target), _op(graph.node(edge.target))
    steps = [step for way in ways(edge) for step in way]
    if any(WEIGHTS in step for step in steps):
        return True  # weight[i]
    decimal = any(step[0] in DECIMAL for step in steps)
    whole = graph.node(edge.source).type_of(edge.source_port) in WHOLE and not decimal
    brought = graph.in_edges(reader.id)
    place = brought.index(edge)
    if reader.category is C.ATTENTION:
        return whole or place > 0  # a mask may be written in decimals: 0 and −∞
    if not computes(reader):
        return whole and not reader.is_output
    if op in READS or (reader.category is C.EMBEDDING and op in LOOKUPS):
        return True
    if op in TAKES | PUTS and whole and reader.type_of(0) not in WHOLE:
        return True  # what is chosen from is no whole number
    if OPERANDS in reader.params or reader.params.get("weights"):
        return False  # its operands are not all here, so the place of one tells nothing
    if op == "where":
        return place == 0
    last = len(brought) - (op in PUTS and len(brought) > 2)
    return op in TAKES | PUTS and 0 < place < last
