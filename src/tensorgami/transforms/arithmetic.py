"""Arithmetic in few boxes, each of which says what it computes.

A trace has every step: ``pow``, ``mean``, ``add``, ``rsqrt`` and ``mul`` for one normalisation.
:class:`JoinArithmetic` makes one box of such a run, with its formula
(:mod:`tensorgami.ir.formula`):

* what is computed from one tensor: ``x / √mean(x²)``;
* what several tensors are reduced to: ``sum(x·y)``;
* a sum of several: one ``+``, with a note if its terms are scaled (``x + 0.1·y``).

Where tensors meet in any other way, as in a gate, the figure shows how, and a ``+`` that ends a
residual connection never vanishes in a formula.

A formula calls its tensors x, y, z, … in the order in which the boxes ran that made them, however
the code has it. So in ``x + 0.1·y`` what is scaled is the newer one, the residual branch, and a
``−`` that takes the older tensor from the newer has the note ``y − x``.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import NamedTuple

from tensorgami.ir import CAPTION, RUN, Edge, Graph, Node, ParamValue
from tensorgami.ir.formula import (
    FORMULA,
    FUNCTIONS,
    INPUT,
    JOINED,
    LONGEST,
    PART,
    REDUCTIONS,
    WEIGHT,
    Formula,
    X,
    after,
    formula_of,
    function,
    is_arithmetic,
    is_plain_sum,
    leaves,
    length,
    names,
    operands,
    operations,
    reduces,
    renumbered,
    scales,
    tensors,
    weight_name,
)
from tensorgami.transforms.base import COLLECTS, FROM_ZERO, numbers_in, read_in, rebuild, ways
from tensorgami.transforms.cleanup import UNCHANGED, FoldIntoPrevious
from tensorgami.vocabulary import EdgeKind, OpCategory

C = OpCategory
#: The numbers and tensors in a formula, at most: beyond that nobody asks how it would look
LARGEST = 60
#: So many tensors may be reduced to one, and so many added by one ``+``
REDUCED, ADDED = 3, 6

COMMUTES = frozenset({"add", "mul", "maximum", "minimum", "max", "min", "eq", "ne"})
SPLITS = frozenset({"chunk", "split", "unbind"})
SLICES = frozenset({"getitem", "masked_select", "select", "narrow"})
#: What may happen to a tensor on its way without a word in the formula
UNSAID = UNCHANGED | {"pad"}
#: Functions of each number on its own: a run with one of these is an activation
CURVED = (FUNCTIONS - REDUCTIONS - {"cumsum", "cumprod", "argmax", "argmin"}) | {"clamp"}

Nodes = frozenset[str]
Slot = tuple[Edge, ...]  # what brings an operand
Tensor = tuple[tuple[str, int, EdgeKind], ...]  # source, port and kind of the edges of a slot


class _Run(NamedTuple):
    """Operations that become one box."""

    nodes: Nodes
    tensors: list[Tensor]  # what it reads, as numbered in the formula
    formula: Formula | None  # None: too long to write
    adds: bool = False


class WriteFormulas:
    """Every box of arithmetic says what it computes: ``1 − x`` rather than ``rsub 1``."""

    name = "write-formulas"

    def apply(self, graph: Graph) -> Graph:
        nodes, read = [], {}
        for n in graph.nodes:
            n, read[n.id] = _with_formula(graph, n)
            nodes.append(n)
        return _named(rebuild(graph, nodes=nodes), read) if any(read.values()) else graph


class JoinArithmetic:
    """One box for each run of arithmetic, with its formula (see the module). It comes after the
    layers have taken in what follows them (:class:`~.cleanup.FoldIntoPrevious`), and after the
    copies of a structure are folded, so that one run stands for all. What is one step then, such
    as ``× 0.5``, joins the box before it as well."""

    name = "join-arithmetic"

    def apply(self, graph: Graph) -> Graph:
        runs = _Finder(graph).runs()
        owner = {n: end for end, run in runs.items() for n in run.nodes}
        nodes, read = [], {}
        for n in graph.nodes:
            if owner.get(n.id, n.id) != n.id:
                continue
            if n.id in runs:
                n, read[n.id] = _box(graph, n, runs[n.id]), runs[n.id].tensors
            else:
                n, read[n.id] = _with_formula(graph, n)
            nodes.append(n)
        edges = [
            dataclasses.replace(e, target=owner.get(e.target, e.target))
            for e in graph.edges
            if e.kind is EdgeKind.STATE or owner.get(e.source, "") != owner.get(e.target)
        ]
        joined = rebuild(graph, nodes=nodes, edges=edges)
        fold = FoldIntoPrevious(across=(), joined=True)
        return fold.apply(_named(joined, read, fold.boxes(joined)))


def _with_formula(graph: Graph, node: Node) -> tuple[Node, list[Tensor]]:
    """The same box with its :data:`FORMULA`, if it is one of arithmetic, and the tensors that this
    reads."""
    known = is_arithmetic(node) and node.category in (C.OTHER, C.MERGE) and not node.label
    slots = _slots(graph, node) if known and FORMULA not in node.params else None
    read = _names(slots) if slots is not None else None
    formula = formula_of(node, [read[slot] for slot in slots]) if read is not None else None
    if formula is None:
        return node, []
    node = dataclasses.replace(node, params={**node.params, FORMULA: formula})
    return node, list(dict.fromkeys(map(_tensor, slots)))


def _named(
    graph: Graph, read: Mapping[str, list[Tensor]], into: Mapping[str, str] = MappingProxyType({})
) -> Graph:
    """The graph with the tensors in its formulas numbered by age, and the edges into these boxes in
    the same order. ``read``: the tensors that a box reads, as they are numbered now; ``into``: the
    boxes that will be a part of another one."""
    place = {n.id: i for i, n in enumerate(graph.nodes)}
    place |= {n: place[box] for n, box in into.items()}
    nodes = []
    rank: dict[str, dict[tuple, int]] = {}  # box → the number of what each of its edges brings
    for n in graph.nodes:
        if FORMULA in n.params and (tensors := read.get(n.id)):
            order = _oldest_first(tensors, place)
            params = {**n.params, FORMULA: renumbered(n.params[FORMULA], order)}
            if n.category is C.MERGE and _is_said_by_symbol(params[FORMULA]):
                del params[FORMULA]
            else:
                rank[n.id] = {end: k for k, i in enumerate(order) for end in tensors[i]}
            n = dataclasses.replace(n, params=params)
        nodes.append(n)
    edges = list(graph.edges)
    slots: dict[str, list[int]] = defaultdict(list)
    for i, e in enumerate(edges):
        if e.target in rank:
            slots[e.target].append(i)
    for places in slots.values():
        ordered = sorted((edges[i] for i in places), key=lambda e: rank[e.target][_end(e)])
        for i, e in zip(places, ordered, strict=True):
            edges[i] = e
    return rebuild(graph, nodes=nodes, edges=edges)


def _is_said_by_symbol(formula: Formula) -> bool:
    """Is it just what the symbol of a merge does to the tensors that come in? Of ``−`` and ``÷``
    only the usual order goes without saying, ``x − y``."""
    kind, *taken = formula
    if not all(isinstance(part, tuple) and part[0] == INPUT for part in taken):
        return False
    numbers = [k for _, k in taken]
    in_order = numbers == sorted(numbers) or kind not in ("sub", "div", "mod")
    return in_order and sorted(numbers) == [*range(len(numbers))]


# --------------------------------------------------------------------------- what an edge brings


def _slots(graph: Graph, node: Node) -> list[Slot] | None:
    """The edges that bring each operand: one, or two where a loop starts from one tensor and goes
    on with its own. None if the trace does not say which is which: the first pass of a loop may
    have read a constant where the others go on, and then the order of the edges means
    nothing."""
    edges = graph.in_edges(node.id)
    states = sum(e.kind is EdgeKind.STATE for e in edges)
    taken = (None,) if node.op in SPLITS and not node.module else operands(node)
    if taken is None or COLLECTS in node.params:
        return None
    wanted = taken.count(None)
    if len(edges) == 1 < wanted:  # all from one tensor
        return _read_again(graph, node, edges[0], wanted)
    if len(edges) == wanted:
        ordered = not states or wanted == 1
        alike = _op(node) in COMMUTES and "alpha" not in node.params
        return [(e,) for e in edges] if ordered or alike else None
    return [tuple(edges)] if (wanted, len(edges), states) == (1, 2, 1) else None


def _read_again(graph: Graph, node: Node, edge: Edge, times: int) -> list[Slot] | None:
    """The operands of ``x + x``, or of ``x[1:] − x[:-1]``. (But one edge may also bring what all
    the copies in a frame ×N make, and beside a sum that starts from zero there is no other.)"""
    source = graph.node(edge.source)
    around = {g.id for g in graph.ancestors(node.group)} | {node.group}
    beside = [graph.group(source.group), *graph.ancestors(source.group)]
    many = any(g.count > 1 and g.id not in around for g in beside)
    found = ways(edge)
    if len(found) == 1 and not many:
        found *= times
    if len(found) != times or edge.kind is EdgeKind.STATE or FROM_ZERO in node.params:
        return None
    return [(read_in(edge, [way]),) for way in found]


def _changes(edge: Edge) -> tuple[ParamValue, ...]:
    """What happens to a tensor on its way that a formula has to say: a slice, a transpose."""
    return tuple(step for step in edge.through if step[0] not in UNSAID)


def _end(edge: Edge) -> tuple[str, int, EdgeKind]:
    return edge.source, edge.source_port, edge.kind


def _tensor(slot: Slot) -> Tensor:
    """Which tensor an operand is."""
    return tuple(map(_end, slot))


def _names(slots: list[Slot]) -> dict[Slot, Formula] | None:
    """What a formula calls each operand: the k-th tensor, or a part of it if that is read in
    several slices. None if it is read in ways that no formula can say."""
    seen: dict[Tensor, list[tuple]] = {}  # each tensor → the ways it is read
    for slot in slots:
        found = seen.setdefault(_tensor(slot), [])
        if (way := tuple(map(_changes, slot))) not in found:
            found.append(way)
    names: dict[Slot, Formula] = {}
    for slot in slots:
        k, found = list(seen).index(_tensor(slot)), seen[_tensor(slot)]
        way = tuple(map(_changes, slot))
        slices = [w for w in found if any(step[0] in SLICES for steps in w for step in steps)]
        if len(found) == 1 or not any(way):
            names[slot] = INPUT, k
        elif way in slices:
            names[slot] = PART, k, slices.index(way)
        else:
            return None
    return names


def _oldest_first(tensors: Sequence[Tensor], place: Mapping[str, int]) -> list[int]:
    """The order in which these were made, given the ``place`` of each box. What a loop hands on is
    from the pass before."""

    def age(tensor: Tensor) -> tuple[bool, int, int]:
        return min((kind is not EdgeKind.STATE, place[n], port) for n, port, kind in tensor)

    return sorted(range(len(tensors)), key=lambda k: age(tensors[k]))


def _op(node: Node) -> str:
    return node.op.rstrip("_")


# --------------------------------------------------------------------------- which operations


class _Finder:
    """Looks for the runs in a graph, from its end to its start."""

    def __init__(self, graph: Graph) -> None:
        self.graph = graph
        self.place = {n.id: i for i, n in enumerate(graph.nodes)}
        self.slots: dict[str, list[Slot]] = {}
        self.alone: dict[str, Formula] = {}  # what each operation computes, but for its steps
        for n in graph.nodes:
            slots = _slots(graph, n) if n.op in SPLITS or is_arithmetic(n) else None
            if slots is None or n.label or n.count > 1 or FROM_ZERO in n.params:
                continue
            self.slots[n.id] = slots
            formula = formula_of(n, [(INPUT, k) for k in range(len(slots))])
            if formula is not None and n.category in (C.OTHER, C.MERGE, C.ACTIVATION):
                self.alone[n.id] = formula
        self.taken: set[str] = set()

    def runs(self) -> dict[str, _Run]:
        """The last operation of each run → the run."""
        found: dict[str, _Run] = {}
        for end in reversed(self.graph.nodes):
            if end.id in self.alone and end.id not in self.taken:
                run = self._function(end) or self._sum(end)
                if run is not None:
                    found[end.id] = run
                    self.taken |= run.nodes
        return found

    def _grown(self, end: Node, fits: Callable[[Node], bool]) -> Iterator[Nodes]:
        """Ever larger runs that end here: each has one more operation, whose result only those
        in the run need."""
        run, waiting = frozenset({end.id}), {end.id}
        yield run
        while waiting:
            last = max(waiting, key=self.place.__getitem__)
            waiting.discard(last)
            if self.graph.node(last).op in SPLITS:
                continue  # it splits a tensor that comes in
            for slot in reversed(self.slots.get(last, [])):
                n = self.graph.node(slot[0].source)
                if len(slot) > 1 or n.id in run or n.id in self.taken or n.group != end.group:
                    continue
                if fits(n) and all(
                    e.target in run
                    and e.kind is EdgeKind.DATA
                    and not _changes(e)
                    and (e.source_port == 0 or n.op in SPLITS)
                    for e in self.graph.out_edges(n.id)
                ):
                    run |= {n.id}
                    waiting.add(n.id)
                    yield run

    # ------------------------------------------------------------------ functions

    def _function(self, end: Node) -> _Run | None:
        """The longest run that computes something from one tensor, or reduces several, and has a
        formula to read. Else the longest that reads one tensor."""
        best: _Run | None = None
        long: _Run | None = None
        for nodes in self._grown(end, self._joins):
            tensors = self._tensors(nodes)
            if len(tensors) > 1 and not (len(tensors) <= REDUCED and self._reduces(nodes, end)):
                continue
            formula = self._formula(nodes, end)
            if formula is not None and length(formula) <= LONGEST:
                best = self._run(nodes, formula)
            elif len(tensors) <= 1:
                long = _Run(nodes, tensors, formula)
        if best is not None and (len(best.nodes) > 1 or not best.tensors):
            return best
        return long if long is not None and len(long.nodes) > 1 else None

    def _joins(self, n: Node) -> bool:
        """Can it be a part of a formula? A table that is added to the data, or put beside it, is
        drawn: the positions of a Transformer."""
        if _is_table(self.graph, n):
            readers = (self.graph.node(e.target) for e in self.graph.out_edges(n.id))
            return not any(_op(r) in JOINED | {"add", "sub"} for r in readers)
        if n.op in SPLITS:
            return n.id in self.slots
        return n.id in self.alone and not _with_steps(self.alone[n.id], n)[1]

    def _reduces(self, nodes: Nodes, end: Node) -> bool:
        """Is every tensor that comes in reduced? And is none of it a sum of two of them, which may
        be a residual connection?"""
        raw: set[str] = set()  # what still has all the numbers of a tensor that came in
        for n in self._ordered(nodes):
            read = [e for slot in self.slots.get(n.id, []) for e in slot]
            outside = [e for e in read if e.source not in nodes]
            if n.op in SPLITS or _op(n) in JOINED or (_op(n) == "add" and len(outside) > 1):
                return False
            if (outside or any(e.source in raw for e in read)) and not reduces(self.alone[n.id]):
                raw.add(n.id)
        return end.id not in raw

    # ------------------------------------------------------------------ sums

    def _sum(self, end: Node) -> _Run | None:
        """The longest sum of tensors, each of them once and with its scale."""
        if end.category is not C.MERGE or _op(end) not in ("add", "sub"):
            return None
        best: _Run | None = None
        for nodes in self._grown(end, self._adds):
            read, tensors = self._outside(nodes), self._tensors(nodes)
            if len(nodes) > 1 and len(tensors) == len(read) and 2 <= len(read) <= ADDED:
                formula = self._formula(nodes, end, steps=False)
                if formula is not None:
                    best = self._run(nodes, formula)._replace(adds=True)
        return best

    def _adds(self, n: Node) -> bool:
        """Is it a sum itself, or a tensor times a number?"""
        if n.id not in self.alone or "folded" in n.params:
            return False
        if n.category is C.MERGE:
            return _op(n) in ("add", "sub")
        formula = self.alone[n.id]
        return scales(formula) and not any(_is_weight(leaf) for leaf in leaves(formula))

    # ------------------------------------------------------------------ what a run computes

    def _ordered(self, nodes: Iterable[str]) -> list[Node]:
        return [self.graph.node(n) for n in sorted(nodes, key=self.place.__getitem__)]

    def _outside(self, nodes: Nodes) -> list[Slot]:
        """What brings the tensors that a run reads."""
        return [
            slot
            for n in self._ordered(nodes)
            for slot in self.slots.get(n.id, [])
            if slot[0].source not in nodes or slot[0].kind is EdgeKind.STATE
        ]

    def _tensors(self, nodes: Nodes) -> list[Tensor]:
        """The tensors that a run reads, each once."""
        return list(dict.fromkeys(map(_tensor, self._outside(nodes))))

    def _run(self, nodes: Nodes, formula: Formula) -> _Run:
        return _Run(nodes, self._tensors(nodes), formula)

    def _formula(self, nodes: Nodes, end: Node, *, steps: bool = True) -> Formula | None:
        """What a run computes, with the ``steps`` that are folded into its end. None if that
        cannot be written: it reads one tensor in two ways, or is far too long."""
        read = _names(self._outside(nodes))
        if read is None:
            return None
        made: dict[tuple[str, int], Formula] = {}
        for n in self._ordered(nodes):
            slots = self.slots.get(n.id, [])
            if n.op in SPLITS:
                kind, *tensor = read.get(slots[0], (PART,))  # no part of a part
                if kind != INPUT:
                    return None
                made |= {(n.id, i): (PART, *tensor, i) for i in range(len(n.output_shapes))}
                continue
            if n.id not in self.alone:  # a table
                formula: Formula | None = (WEIGHT, n.label)
            else:
                brought = [
                    read.get(slot) or made.get((slot[0].source, slot[0].source_port))
                    for slot in slots
                ]
                formula = formula_of(n, brought) if None not in brought else None
            if formula is None:
                return None
            if steps or n is not end:
                formula, _ = _with_steps(formula, n)
            if sum(1 for _ in leaves(formula)) > LARGEST:
                return None
            made[n.id, 0] = formula
        return made[end.id, 0]


def _is_table(graph: Graph, node: Node) -> bool:
    """Is it a tensor of the model, or a part of one, with a name?"""
    named = node.label != "" and node.label == weight_name(node)
    return node.category is C.TENSOR and named and not graph.in_edges(node.id)


def _is_weight(leaf: Formula) -> bool:
    return isinstance(leaf, tuple) and leaf[0] == WEIGHT


def _with_steps(formula: Formula, node: Node) -> tuple[Formula, tuple[ParamValue, ...]]:
    """The formula of a box with what is folded into it, and what no formula can say (a
    dropout)."""
    folded = node.params.get("folded", ())
    for i, done in enumerate(folded):
        if isinstance(done, str):
            name = function(done)
            if not name:
                return formula, folded[i:]
            done = name, (INPUT, 0)
        formula = after(done, formula)
    return formula, ()


# --------------------------------------------------------------------------- the box


def _box(graph: Graph, end: Node, run: _Run) -> Node:
    ids = tuple(n.id for n in graph.nodes if n.id in run.nodes)
    params: dict[str, ParamValue] = {RUN: ids}
    if run.formula is not None and not (run.adds and is_plain_sum(run.formula)):
        params[FORMULA] = run.formula
    folded = end.params.get("folded", ())
    if run.adds:
        if folded:
            params["folded"] = folded
        several = sum(graph.node(n).category is C.MERGE for n in ids) > 1
        return dataclasses.replace(end, op="add" if several else end.op, params=params)
    label = ""
    if run.formula is None or length(run.formula) > LONGEST:
        label, params[CAPTION] = _in_short([n for n in graph.nodes if n.id in run.nodes])
    elif left := _with_steps(X, end)[1]:
        params["folded"] = left
    if run.tensors:
        category = _category(graph, end, run)
    else:
        category = C.TENSOR
        weights = [w for n in ids for w in graph.node(n).params.get("weights", ())]
        if label and weights:
            label, params[CAPTION] = names(list(dict.fromkeys(weights))), label
    return dataclasses.replace(end, op="arithmetic", category=category, label=label, params=params)


def _in_short(nodes: Iterable[Node]) -> tuple[str, str]:
    """What a box says of a run that is too long to write: how many operations it has, those that
    are folded into others included, and which functions."""
    count, functions = 0, []
    for n in nodes:
        own = formula_of(n, [X] * (operands(n) or ()).count(None))
        steps = [own, *n.params.get("folded", ())]
        count += len(steps) - (n.category is C.TENSOR)
        for step in steps:
            if isinstance(step, str):
                functions.append(function(step) or step)
                continue
            done = [f[0] for f in operations(step) if len(f) == 2 or reduces(f)]
            functions += [name for name in reversed(done) if name in FUNCTIONS | {"sqrt", "abs"}]
    return f"{count} operations", ", ".join(dict.fromkeys(functions))


def _category(graph: Graph, end: Node, run: _Run) -> OpCategory:
    """An activation changes each number on its own; a normalisation divides by what all of them
    have in common. Sines and cosines side by side are how a number is embedded."""
    if run.formula is None:
        return C.OTHER
    done = list(operations(run.formula))
    before = {numbers_in(graph.node(node_id), port) for x in run.tensors for node_id, port, _ in x}
    same = before == {numbers_in(end)}
    if any(map(reduces, done)):
        divides = any(f[0] == "div" and any(map(reduces, operations(f[2]))) for f in done)
        return C.NORM if same and divides else C.OTHER
    if done and done[0][0] == "cat":
        waves = [isinstance(f, tuple) and f[0] in ("sin", "cos") for f in done[0][1:]]
        return C.EMBEDDING if any(waves) and all(waves[1:]) else C.OTHER
    halves = any(isinstance(leaf, tuple) and leaf[0] == PART for leaf in leaves(run.formula))
    bends = any(f[0] in CURVED and tensors(f) for f in done)
    return C.ACTIVATION if (same or halves) and bends else C.OTHER
