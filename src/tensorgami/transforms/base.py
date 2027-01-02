"""Transform protocol, pipelines, and shared graph-rewriting helpers.

Every transform is ``Graph → Graph`` and returns a new, validated graph; the input is never
modified (graphs are immutable).
"""

from __future__ import annotations

import dataclasses
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Container, Iterable, Mapping, Sequence
from itertools import islice
from typing import Any, Protocol

from tensorgami.ir import (
    IDLE,
    Edge,
    Graph,
    GraphValidator,
    Group,
    Node,
    NumberType,
    ParamValue,
    Repeat,
    RepeatKind,
)
from tensorgami.ir.formula import (
    AGAIN,
    OPERANDS,
    WIRES,
    Formula,
    X,
    formula_of,
    operands,
    written,
)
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


#: In a step of ``Edge.through``: it works on a weight, such as ``weight[i]``
WEIGHTS = "weights"

#: A step of ``Edge.through``: of what a folded loop makes, one box takes that of this pass
PASS = "pass"


def is_trained(node: Node) -> bool:
    """Does it read weights, and not just buffers?"""
    return len(node.params.get("weights", ())) > len(node.params.get("buffers", ()))


def _step(node: Node, port: int) -> tuple:
    """An operation that is no box of its own any more, as the wire remembers it: what it does, and
    which of its results this is (``source, target = edges``)."""
    own = (WEIGHTS,) if is_trained(node) else ()
    if len(node.output_shapes) > 1:
        own = ("output", port), *own
    op = node.op.rstrip("_")
    if op in ("to", "type", "type_as") and node.type_of(0) is NumberType.FLOAT:
        return ("float",)
    return op, *settings(node), *own


def passed(before: Edge, after: Edge, node: Node | None = None) -> Edge:
    """The wire past an operation that gets no box: from where ``before`` comes to where ``after``
    leads. It remembers the ``node``, unless that one does nothing."""
    own = (_step(node, after.source_port),) if node else ()
    return dataclasses.replace(
        read_in(before, [(*way, *own, *on) for on in ways(after) for way in ways(before)]),
        target=after.target,
        target_port=after.target_port,
        kind=after.kind if after.kind is EdgeKind.STATE else before.kind,
    )


def arrows_back(graph: Graph) -> Callable[[Edge], bool]:
    """Tells the arrows back of loops that are folded from a state on its way to the next step."""
    place = {n.id: i for i, n in enumerate(graph.nodes)}
    return lambda e: e.kind is EdgeKind.STATE and place[e.source] >= place[e.target]


def in_one_pass(graph: Graph, edge: Edge) -> EdgeKind:
    """What an edge inside a pass, or into it from before the loop, is once that one stands for all
    passes. A state is what comes from the pass before. So what goes from one call of a layer to the
    next in the same pass is data, and so is what a state begins with, unless a loop around both
    hands it on."""
    starts = edge.kind is EdgeKind.STATE and not from_before(graph, edge)
    return EdgeKind.DATA if starts else edge.kind


def from_before(graph: Graph, edge: Edge) -> bool:
    """Is it what a pass of a loop that is folded takes from the pass before?"""
    return edge.kind is EdgeKind.STATE and bool(frames_around(graph, edge.source, edge.target))


def invocations(graph: Graph, node_id: str) -> dict[str, int]:
    """Module path → call index for every module invocation a node runs inside, including the
    node's own leaf module (a ConvLSTM gate in step 2 of layer 0: ``{"cells.0": 2, …}``)."""
    node = graph.node(node_id)
    chain: dict[str, int] = {}
    group = graph.group(node.group)
    for g in (group, *graph.ancestors(group.id)):
        if g.parent is not None and g.module:
            chain[g.module] = g.call_index
    if node.module:
        chain[node.module] = node.call_index
    return chain


def with_states(graph: Graph) -> set[str]:
    """The loops that are folded and hand on something by an arrow back: those of steps, and others
    where there is one."""
    leads_back = arrows_back(graph)
    steps = {g.id for g in graph.groups if g.count > 1 and g.repeat is RepeatKind.TIME}
    return steps.union(
        *(frames_around(graph, e.source, e.target) for e in graph.edges if leads_back(e))
    )


def still_states(graph: Graph, edges: Iterable[Edge]) -> list[Edge]:
    """The edges, where a state is what one pass of a loop hands to the next. If a pass does nothing
    to a tensor but pass it on, it comes from before the loop, and every pass takes the same; or it
    leaves the loop."""
    passes: dict[str, set[str]] = defaultdict(set)  # operation → the loops that it is in
    for repeat in graph.repeats:
        for group in repeat.groups if repeat.kind is RepeatKind.TIME else ():
            for n in graph.nodes_under(group):
                passes[n.id].add(repeat.id)

    def passed_on(e: Edge) -> bool:
        start, end = passes[e.source], passes[e.target]
        outside = bool(start | end) and not start & end
        return e.kind is EdgeKind.STATE and outside and not from_before(graph, e)

    return [dataclasses.replace(e, kind=EdgeKind.DATA) if passed_on(e) else e for e in edges]


def _tensor_into(edge: Edge) -> tuple:
    """What one wire in the figure stands for."""
    return edge.source, edge.source_port, edge.target, edge.kind


def normalize_edges(edges: Iterable[Edge]) -> list[Edge]:
    """Drop duplicates (same source port, target and kind) and number each target's input
    ports 0, 1, … in order."""
    unique: dict[tuple, Edge] = {}
    for e in edges:
        tensor = _tensor_into(e)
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


def origin(graph: Graph, edge: Edge) -> tuple[str, int]:
    """The box and its output that an edge comes from. A sum that adds nothing (:data:`FROM_ZERO`)
    will have no box: what is made by it comes from before it."""
    passed_by: set[str] = set()  # round a loop, it may come back to where it was
    while edge.source not in passed_by and FROM_ZERO in graph.node(edge.source).params:
        before = graph.in_edges(edge.source)
        if len(before) != 1:
            break
        passed_by.add(edge.source)
        (edge,) = before
    return edge.source, edge.source_port


def operand_at(graph: Graph, edge: Edge, later: Node | None = None) -> int:
    """The place of a tensor among the operands, where a constant has a place as well, but no edge:
    in ``0 − x`` the first edge brings the second operand. ``later``: for what comes from outside a
    loop, the same operation in the pass after the first. What begins as ``x + x/2`` may be
    ``h + x/2`` then, and x the second."""
    node, slot = graph.node(edge.target), edge.target_port
    edges = graph.in_edges(node.id)
    if later is not None and len(edges) == 1:
        reads = [(e.source, e.source_port) for e in graph.in_edges(later.id)]
        if len(reads) > 1 and (edge.source, edge.source_port) in reads:
            node, slot = later, reads.index((edge.source, edge.source_port))
    places = [i for i, value in enumerate(operands(node) or ()) if value is None]
    if node.id == edge.target:
        wanted = 1 if AGAIN in node.params else len(places)  # ``x + x`` has one wire
        if not places and later is not None:  # a layer takes as many as in the next pass
            wanted = len(graph.in_edges(later.id))
        brought = by_operand(graph, edges, wanted) or ()
        slot = next((i for i, several in enumerate(brought) if edge in several), slot)
    return places[slot] if slot < len(places) else slot


def by_operand(graph: Graph, edges: Sequence[Edge], wanted: int) -> list[tuple[Edge, ...]] | None:
    """The edges into a box that bring each of its operands: one, or more where a loop starts from
    a tensor made before it and goes on with its own, and so does a loop inside it. None if that
    gives another number than is ``wanted``."""
    if len(edges) == wanted:
        return [(e,) for e in edges]
    told = graph.node(edges[0].target).params.get(WIRES, ()) if edges else ()
    if (len(told), sum(told)) == (wanted, len(edges)):
        rest = iter(edges)
        return [tuple(islice(rest, n)) for n in told]

    def inside(e: Edge) -> int:
        """In how many loops are both of its ends? For a state, it is at least one."""
        return max(len(frames_around(graph, e.source, e.target)), e.kind is EdgeKind.STATE)

    found: list[tuple[Edge, ...]] = []
    for e in edges:
        if e.kind is EdgeKind.STATE and found and inside(found[-1][-1]) < inside(e):
            found[-1] += (e,)
        else:
            found.append((e,))
    return found if len(found) == wanted else None


def with_wires(graph: Graph, edges: Iterable[Edge], ranks: Iterable[Sequence[int]]) -> Graph:
    """A loop that was just folded, with a note (:data:`WIRES`) where :func:`by_operand` would take
    the wires into a box for others. ``ranks``: of each edge, first the operand that it brings."""
    brings: dict[tuple, int] = {}
    for e, (operand, *_) in zip(edges, ranks, strict=True):
        brings.setdefault(_tensor_into(e), operand)
    nodes = []
    for n in graph.nodes:
        into = graph.in_edges(n.id)
        wires = tuple(Counter(brings[_tensor_into(e)] for e in into).values())
        if 1 < len(wires) < len(into):
            found = by_operand(graph, into, len(wires)) or ()
            if tuple(map(len, found)) != wires:
                n = dataclasses.replace(n, params={**n.params, WIRES: wires})
        nodes.append(n)
    return graph if nodes == [*graph.nodes] else rebuild(graph, nodes=nodes)


def takes_again(graph: Graph, node: Node) -> bool:
    """Does it take one tensor several times, as ``x + x`` and ``x[1:] − x[:-1]`` do? A single wire
    out of a frame ×N may also bring what all the copies make, one into it or back a state that
    starts from nothing. So whoever folds the copies leaves a mark (:data:`AGAIN`), and in a frame
    only that counts."""
    edges = graph.in_edges(node.id)
    if AGAIN in node.params or len(edges) != 1:
        return AGAIN in node.params
    if (operands(node) or ()).count(None) < 2:
        return False
    (edge,) = edges
    framed = frames_of(graph, node) or frames_of(graph, graph.node(edge.source))
    return len(ways(edge)) > 1 or not framed


def frames_of(graph: Graph, node: Node) -> set[str]:
    """What is drawn once for several copies, of all that a box is in, and the box itself."""
    around = (graph.group(node.group), *graph.ancestors(node.group))
    return {x.id for x in (node, *around) if x.count > 1}


def frames_around(graph: Graph, *boxes: str) -> set[str]:
    """What is drawn once for several copies, and holds all these boxes."""
    return set.intersection(*(frames_of(graph, graph.node(box)) for box in boxes))


def slots_of(graph: Graph, node: Node, wanted: int) -> list[tuple[Edge, ...]] | None:
    """The edges that bring each operand of a box (:func:`by_operand`): all the same ones if it
    takes one tensor several times."""
    edges = graph.in_edges(node.id)
    if not takes_again(graph, node):
        return by_operand(graph, edges, wanted)
    return [slot for slot in by_operand(graph, edges, 1) or () for _ in range(wanted)] or None


def reads_again(graph: Graph, first: Node, others: Sequence[Node]) -> bool | None:
    """Does an operation take one tensor several times (:func:`takes_again`) in each of several
    passes? The ``first`` pass may have a constant there. None: no frame can stand for all, as the
    others do and the first adds up two. (But ``h + x`` is ``x + x`` at first, if h starts from
    x.)"""
    if not all(takes_again(graph, n) for n in others or [first]):
        return False
    noted = {*first.params.get(OPERANDS, ())}
    starts = not graph.in_edges(first.id) and len(noted) == 1 and None not in noted
    return True if starts or takes_again(graph, first) else None


def reordered(edges: Sequence[Edge], ranks: Sequence[Any]) -> list[Edge]:
    """The edges, with those into each box in the order of their ranks; duplicates come last."""
    into: dict[str, list[int]] = defaultdict(list)
    first: dict[tuple, int] = {}
    again = [first.setdefault(_tensor_into(e), i) != i for i, e in enumerate(edges)]
    for i, e in enumerate(edges):
        into[e.target].append(i)
    ordered = list(edges)
    for places in into.values():
        best = sorted(places, key=lambda i: (again[i], ranks[i]))
        for i, chosen in zip(places, best, strict=True):
            ordered[i] = edges[chosen]
    return ordered


def twins_in(
    graph: Graph, kinds: Container[RepeatKind] = frozenset(RepeatKind)
) -> list[tuple[str, ...]]:
    """Operations at the same place in copies that do the same, and the calls of a layer in a row
    (:func:`calls_in_a_row`). A copy that does something else, such as the last, is left out."""
    found: list[tuple[str, ...]] = []
    for repeat in graph.repeats:
        alike: dict[tuple[str, ...], list[list[Node]]] = defaultdict(list)
        for copy in repeat.groups if repeat.kind in kinds else ():
            nodes = graph.nodes_under(copy)
            alike[tuple(n.op for n in nodes)].append(nodes)
        for copies in alike.values():
            found += [tuple(n.id for n in place) for place in zip(*copies, strict=True)]
    return found + (calls_in_a_row(graph) if RepeatKind.TIME in kinds else [])


def calls_in_a_row(graph: Graph) -> list[tuple[str, ...]]:
    """Where a module calls one of its layers step after step, each time with what that gave before
    (a cell drawn as one node): these calls. A box that stands for several is none of them."""
    linked = {(e.source, e.target) for e in graph.edges if not from_before(graph, e)}
    rows: dict[tuple[str, str], list[list[str]]] = defaultdict(lambda: [[]])
    for n in graph.nodes:
        if n.module and n.count == 1:
            found = rows[n.group, n.module]
            if found[-1] and (found[-1][-1], n.id) not in linked:
                found.append([])
            found[-1].append(n.id)
    return [tuple(row) for found in rows.values() for row in found if len(row) > 1]


def agreed(chosen: set[str], twins: Iterable[tuple[str, ...]]) -> set[str]:
    """Those of ``chosen`` whose twins are chosen, too."""
    while split := {n for same in twins if 0 < len(chosen & {*same}) < len(same) for n in same}:
        chosen = chosen - split
    return chosen


#: ``params`` key of the first ``+`` of a running total (``total = 0``, then ``total + x``), which
#: has a single input. It stays while loops are looked for, so that every pass has its ``+``.
FROM_ZERO = "from_zero"

#: ``params`` key of a box that stands for a chain, ``total + a + b + …``, whose terms are the
#: passes of a loop, and so takes them one by one
COLLECTS = "collects"
#: What a merge may begin with, as it is written, without an effect: ``0 + x``, ``max(−∞, x)``
NEUTRAL = {"add": "0", "mul": "1", "maximum": "−∞", "minimum": "∞"}


def begun_with(node: Node, constants: Iterable[Formula]) -> Node:
    """A box that collects (:data:`COLLECTS`) and the constants in its chain, as steps that follow:
    ``1 + a + b`` is ``a + b`` and then ``+ 1``."""
    nothing = NEUTRAL.get(node.op.rstrip("_"))
    steps = [
        formula_of(dataclasses.replace(node, params={OPERANDS: (None, value)}), [X])
        for value in constants
        if nothing and written(value) != nothing
    ]
    if not steps:
        return node
    folded = *steps, *node.params.get("folded", ())
    return dataclasses.replace(node, params={**node.params, "folded": folded})


#: Arithmetic, where a whole number is a scale or a shift like any other: ``2**i * x``
ARITHMETIC = frozenset({"add", "sub", "mul", "div", "true_divide", "pow", "rsub", "rdiv", "rpow"})


def settings(node: Node) -> tuple:
    """The settings that tell two layers apart: kernel, dilation, axis, slice… Copies may still
    differ in what follows the depth, i.e. dropout rates and other decimal numbers (the scale of
    a residual), in the names of the weights they read, and in what the first of them begins
    with: a constant, where the others go on from the copy before (see :func:`reads_again`)."""
    if node.category is OpCategory.REGULARIZATION:
        return ()
    free = ("weights", "buffers", FROM_ZERO, IDLE, OPERANDS, AGAIN, WIRES)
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
