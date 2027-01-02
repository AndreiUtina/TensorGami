"""Loops written in ``forward``: the same boxes again and again, with no module around them.

A loop leaves its mark in the trace: a run of boxes and modules that repeats. How its passes are
wired says what kind of loop it is (:class:`~tensorgami.ir.RepeatKind`), and so how one of them
can stand for all:

* **side by side** (PARALLEL): no pass reads another, and one box takes the results of all: the
  experts of a mixture, the heads of an attention layer;
* **one after another** (LAYERS): each pass reads the one before, with weights of its own: a loop
  over module lists;
* **steps** (TIME): the same, with the same weights again: a solver, a decoder.

That the boxes are the same is only a sign of a loop, so the rules are stricter here than for
modules that repeat (:mod:`tensorgami.transforms.repeats`): the names of the modules have to
match, too, and folding has to be worth a frame.
"""

from __future__ import annotations

import dataclasses
import re
from collections import Counter, defaultdict
from collections.abc import (
    Callable,
    Container,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from itertools import pairwise

from tensorgami.ir import (
    LOOP,
    MODELS,
    ROOT,
    RUN,
    Edge,
    Graph,
    Group,
    Node,
    ParamValue,
    RepeatKind,
)
from tensorgami.ir.formula import ADDS, CONSTANT, JOINED, OPERANDS, WRITES, Formula
from tensorgami.transforms.base import (
    COLLECTS,
    FROM_ZERO,
    WEIGHTS,
    GraphTransform,
    Pipeline,
    arrows_back,
    begun_with,
    by_operand,
    frames_around,
    in_one_pass,
    operand_at,
    origin,
    rebuild,
    reordered,
    settings,
    with_wires,
)
from tensorgami.transforms.cleanup import FoldIntoPrevious, RemoveDeadEnds, constants, dead_ends
from tensorgami.transforms.repeats import (
    JOINS,
    does,
    folded_into,
    goes_straight_on,
    hides_in,
    name_for_all,
    results_of_all,
    rows_found,
    shaped,
    signature,
)
from tensorgami.transforms.writes import from_nothing, taken
from tensorgami.vocabulary import EdgeKind, OpCategory

#: A frame without a name has to save at least so many boxes: three equal layers in a row are
#: easier to read as three boxes.
WORTH = 4

#: How many boxes a search looks at in vain before it gives up. Equal boxes in an irregular wiring
#: could be cut into passes in very many ways; real networks need a few thousand.
PATIENCE = 50_000

#: Operations that take a part of a tensor: here each pass may take the next one
SLICES = frozenset({"getitem", "select", "narrow"})
#: Here each may ask for its own number: ``chosen == i``
ASKS = frozenset({"eq", "ne"})

Slot = tuple[int, int]  # a box, by its place in the pass, and which of its inputs
Output = tuple[int, int]  # a box, by its place in the pass, and which of its outputs


@dataclass(frozen=True)
class _Item:
    """A box, or a module with all it holds."""

    nodes: tuple[str, ...]
    does: Hashable  # equal for items that do the same
    boxes: int  # how many of its nodes the figure draws
    group: str = ""  # "" for a box

    def is_layer(self, graph: Graph) -> bool:
        """Is it a module that is one box?"""
        return not self.group and graph.node(self.nodes[0]).module != ""


@dataclass(frozen=True)
class _Loop:
    """Passes that one of them can stand for."""

    passes: Sequence[Sequence[_Item]]
    kind: RepeatKind
    states: frozenset[Slot] = frozenset()  # inputs drawn as a loop back, from the pass before
    joins: Mapping[str, str] = field(default_factory=dict)  # boxes that add up the results → one

    @property
    def saves(self) -> int:
        """How many boxes folding saves, less the arrows back that it adds."""
        boxes = sum(item.boxes for items in self.passes[1:] for item in items)
        if self.kind is RepeatKind.PARALLEL:  # steps can add up inside just as well
            boxes += len(self.joins) - len(set(self.joins.values()))
        return boxes - len(self.states)

    @property
    def is_module(self) -> bool:
        """Is a pass one module of several boxes? It has a frame and a name of its own."""
        first, *others = self.passes[0]
        return not others and first.group != "" and first.boxes > 1

    def like(self, other: _Loop) -> bool:
        """Do both do the same, equally often?"""
        mine, others = ([item.does for item in loop.passes[0]] for loop in (self, other))
        return (self.kind, self.saves) == (other.kind, other.saves) and mine == others


class FoldLoops:
    """Fold every loop into its first pass, marked ``count = N`` with its kind (``repeat``): on
    the module itself, if a pass is one, else on a frame without a name (type ``LOOP``).

    Loops inside a loop fold too. ``depth``: look only into modules above that depth, where those
    below are drawn closed. A stack of modules and a recurrence of single cells are left to
    :class:`~tensorgami.transforms.FoldRepeats` and to the unrolled view.

    It has to run before activations are folded into their layers: whether one could be may
    differ from the first pass to the next. ``then``: what else follows; only what that leaves
    counts as a box."""

    name = "fold-loops"

    def __init__(
        self,
        depth: int | None = None,
        *,
        layers: bool = True,
        time: bool = True,
        closed: Callable[[Group], bool] = lambda group: False,
        then: GraphTransform | None = None,
    ) -> None:
        self.depth = depth
        self.layers, self.time = layers, time
        self.closed = closed  # these modules are drawn as one box anyway
        self.then = then or Pipeline([RemoveDeadEnds(), FoldIntoPrevious()])

    def apply(self, graph: Graph) -> Graph:
        for folded in self.steps(graph):
            graph = folded
        return graph

    def steps(self, graph: Graph) -> Iterator[Graph]:
        """The graph after each loop that is folded, one by one."""
        models = MODELS in graph.metadata  # several models: each stays what it is
        waiting = [g.id for g in graph.children(ROOT)] if models else [ROOT]
        drawn, known = _drawn(graph, self.then), _Known(graph)
        while waiting:
            around, last = waiting.pop(), None
            while (loop := self._next(graph, known, around, last, drawn)) is not None:
                graph, last = _fold(graph, around, loop, steps=self.time), loop
                known = _Known(graph)
                yield graph
            for child in graph.children(around):
                depth = graph.depth(child.id) - models
                shown = self.depth is None or depth < self.depth or child.type_name == LOOP
                if shown and not self.closed(child):
                    waiting.append(child.id)

    def _next(
        self, graph: Graph, known: _Known, around: str, last: _Loop | None, drawn: frozenset[str]
    ) -> _Loop | None:
        """The loop to fold next: the one that saves the most boxes. If more are just like the
        last one, they go first: they may be parts of a loop whose passes look equal only when
        all of them are folded. Branches side by side go before all others: with their sum
        between them they look like a chain."""
        items = _items(graph, known, around, drawn)
        chains, fixed = _chains(graph, known, items), known.fixed
        apart = [item for item in items if not chains.keys() >= set(item.nodes)]
        found = [
            loop
            for order in ([items, apart] if chains else [items])
            for loop in _loops(graph, order, chains, fixed)
        ]
        by_branch = _loops(graph, _by_branch(graph, apart), chains, fixed)
        parallel = [loop for loop in (*found, *by_branch) if loop.kind is RepeatKind.PARALLEL]
        serial = [loop for loop in found if loop.kind is not RepeatKind.PARALLEL]
        for loops in (parallel, serial):
            left: set[str] = set()  # what belongs to loops that are not folded here
            ready: list[_Loop] = []
            for loop in sorted(loops, key=lambda x: -x.saves):  # of equal ones, the first
                nodes = {n for items in loop.passes for item in items for n in item.nodes}
                if left.isdisjoint(nodes) and _is_worth_a_frame(graph, loop):
                    wanted = self.time if loop.kind is RepeatKind.TIME else self.layers
                    if wanted and (loop.joins or not _is_repeat(graph, loop)):
                        ready.append(loop)
                    else:
                        left |= nodes
            if ready:
                return next((loop for loop in ready if last and loop.like(last)), ready[0])
        return None


def _is_worth_a_frame(graph: Graph, loop: _Loop) -> bool:
    """Is it easier to read folded? A recurrence of layers is, however short: they have a name. It
    is one that folds here if its results are added up one by one."""
    if loop.saves >= WORTH or loop.is_module:
        return True
    if loop.kind is not RepeatKind.TIME or not loop.joins:
        return False
    drawn = [item for item in loop.passes[0] if item.boxes]  # not what joins the box of a layer
    return (len(drawn) == 1 and drawn[0].is_layer(graph)) or _is_repeat(graph, loop)


def _is_repeat(graph: Graph, loop: _Loop) -> bool:
    """Is it a stack of modules or a recurrence of cells, with nothing between them? Those have
    rules, and a view, of their own. (A stack that needs an arrow back is a loop, too.)"""
    stacks = RepeatKind.LAYERS
    known = [set(r.groups) for r in graph.repeats if r.kind is not stacks or not loop.states]

    def called_again(a: _Item, b: _Item) -> bool:
        return any(
            e.target in b.nodes
            and (module := graph.node(n).module)
            and (e.kind is EdgeKind.STATE or graph.node(e.target).module == module)
            for n in a.nodes
            for e in graph.out_edges(n)
        )

    return all(
        any({a.group, b.group} <= copies for copies in known) or called_again(a, b)
        for one, following in pairwise(loop.passes)
        for a, b in zip(one, following, strict=True)
        if a.boxes
    )


# --------------------------------------------------------------------------- finding loops


def _drawn(graph: Graph, then: GraphTransform) -> frozenset[str]:
    """The operations that have a box in the end. For a module that is one box by then, that is
    the first in it. A sum, or a formula too long to be written, may well be the work of a loop:
    there it is every operation."""
    first: dict[str, str] = {}
    for n in graph.nodes:
        for group in (n.group, *(g.id for g in graph.ancestors(n.group))):
            first.setdefault(f"<{group}>", n.id)
    found: set[str] = set()
    for n in then.apply(graph).nodes:
        found.add(first.get(n.id, n.id))
        if n.category is OpCategory.MERGE or n.label:
            found.update(n.params.get(RUN, ()))
    return frozenset(found)


class _Known:
    """What the search has to know about a whole graph: found once, and not for each module."""

    def __init__(self, graph: Graph) -> None:
        self.place = {n.id: i for i, n in enumerate(graph.nodes)}
        self.rows = rows_found(graph)
        self.fixed = constants(graph)
        self.dead = dead_ends(graph)


def _items(graph: Graph, known: _Known, around: str, drawn: frozenset[str]) -> list[_Item]:
    """What a module holds, in the order it ran, but for the inputs and outputs of the figure."""
    place, found = known.place, known.rows

    def item(nodes: Sequence[Node], what: Hashable, module: str, group: str = "") -> _Item:
        # names that differ in more than a number (``mu``, ``logvar``) mean different things
        name = re.sub(r"\d+", "#", module)
        boxes = sum(n.id in drawn for n in nodes)
        return _Item(tuple(n.id for n in nodes), (what, name), boxes, group)

    items = [
        item([n], does(_without_number(n), found), n.module)
        for n in graph.members(around)
        if not (n.is_input or n.is_output)
    ]
    items += [
        item(nodes, signature(graph, g.id, found), g.module, g.id)
        for g in graph.children(around)
        if (nodes := graph.nodes_under(g.id))
    ]
    return sorted(items, key=lambda item: place[item.nodes[0]])


def _number(node: Node) -> tuple[int, ...]:
    args = node.params.get("args", ())
    asks = node.op in ASKS and all(type(value) is int for value in args)
    return tuple(args) if asks else ()


def _without_number(node: Node) -> Node:
    """``chosen == 0`` as it holds for every pass: ``chosen == c``."""
    if not _number(node):
        return node
    return dataclasses.replace(node, params={**node.params, "args": ((CONSTANT, ""),)})


def _chains(graph: Graph, known: _Known, items: list[_Item]) -> dict[str, str | None]:
    """Boxes that may stand between the passes of a loop → the last of them.

    ``a + b + c + …`` is one sum, though the trace has a ``+`` for each. If it adds up copies,
    one is drawn for all (:func:`_joins`). The same for a ``cat`` that grows, and for writes into
    one tensor, which put results together like ``stack``. None for what nothing needs: the check
    whether an expert got any tokens."""
    before, kinds = _running(graph, items), _kinds(graph, items)
    does = {n: (item.does, i) for item in items for i, n in enumerate(item.nodes)}
    chains: dict[str, str | None] = {}  # each from its end to its start
    passed_on = set(before.values())
    ends = [n for n in before if n not in passed_on]
    while ends:
        total: str | None = ends.pop()
        chain: list[str] = []
        terms: list[Edge] = []
        while total:
            chain.append(total)
            reads, total = graph.in_edges(total), before.get(total)
            if total and kinds[total] in {kinds.get(e.source) for e in terms}:
                ends.append(total)  # not the total so far, but the first of the sums it adds up
                total = None
            terms += [e for e in reads if e.source != total]
        same = Counter((does[e.source], e.source_port) for e in terms if e.source in does)
        if len(chain) > 1 and max(same.values(), default=0) > 1:
            chains |= dict.fromkeys(chain, chain[0])
    return chains | {n: None for n in known.dead if n not in chains}


def _kinds(graph: Graph, items: list[_Item]) -> dict[str, int]:
    """What each box does, as a number. Sums also differ by what they add up: ``a(x) + b(x)`` is
    the same in all passes, but not the total that it is added to."""
    numbers: dict[Hashable, int] = {}
    kinds: dict[str, int] = {}
    for item in items:
        for i, n in enumerate(item.nodes):
            terms: Hashable = None
            if not item.group and graph.node(n).op.rstrip("_") in JOINS | WRITES:
                added = Counter(kinds.get(e.source, e.source) for e in graph.in_edges(n))
                terms = frozenset(added.items())
            kinds[n] = numbers.setdefault((item.does, i, terms), len(numbers))
    return kinds


def _running(graph: Graph, items: list[_Item]) -> dict[str, str]:
    """Each ``+`` in a sum of several terms → the one before, whose result it takes further. If
    both of its inputs are sums, that is the longer one; equally long ones are terms."""
    before: dict[str, str] = {}
    length: dict[str, int] = {}  # of the sum so far
    for n in (graph.node(item.nodes[0]) for item in items if not item.group):
        op, reads = n.op.rstrip("_"), graph.in_edges(n.id)
        if op in WRITES:
            reads = reads[:1]  # the tensor that it writes into
        elif op not in JOINS or n.category is not OpCategory.MERGE:
            continue
        sums = {
            e.source: length[e.source]
            for e in reads
            if e.source in length
            and not e.through
            and len(graph.out_edges(e.source)) == 1
            and (m := graph.node(e.source)).op.rstrip("_") == op
            and (op in WRITES or settings(m) == settings(n))  # along the same axis
        }
        longest = max(sums.values(), default=0)
        length[n.id] = longest + 1
        found = [source for source, size in sums.items() if size == longest]
        if len(found) == 1 and not n.params.get(FROM_ZERO):
            before[n.id] = found[0]
    return before


def _by_branch(graph: Graph, items: list[_Item]) -> list[_Item]:
    """The same items, branch by branch, however they ran: ``[g(y) for y in [f(x) …]]`` does all
    the ``f`` first. What a single other item reads comes right before that one."""
    index = {n: i for i, item in enumerate(items) for n in item.nodes}
    before: dict[int, list[int]] = defaultdict(list)  # item → those only it reads
    for i, item in enumerate(items):
        readers = {index.get(e.target, -1) for n in item.nodes for e in graph.out_edges(n)}
        readers = {r for r in readers if r == -1 or r > i}  # but for the arrows of a folded loop
        before[readers.pop() if len(readers) == 1 else -1].append(i)
    branch: list[list[_Item]] = []
    for i, item in enumerate(items):
        branch.append([x for j in before[i] for x in branch[j]] + [item])
    ordered = [x for j in before[-1] for x in branch[j]]
    return ordered if ordered != items else []


def _runs(kinds: Sequence[int]) -> Iterator[tuple[int, int, int]]:
    """(start, period, length) of each stretch that repeats after ``period`` items."""
    for period in range(1, len(kinds) // 2 + 1):
        start = 0
        for i in range(len(kinds) - period + 1):
            if i < len(kinds) - period and kinds[i] == kinds[i + period]:
                continue
            if i - start >= period:
                yield start, period, i - start + period
            start = i + 1


def _loops(
    graph: Graph, items: list[_Item], chains: dict[str, str | None], fixed: Container[str]
) -> Iterator[_Loop]:
    """In each run, the most passes that one can stand for. ``fixed``: the constants."""
    numbers: dict[Hashable, int] = {}
    kinds = [numbers.setdefault(item.does, len(numbers)) for item in items]
    index = {n: i for i, item in enumerate(items) for n in item.nodes}
    whole: list[tuple[int, int, int]] = []  # runs that are one loop from end to end
    in_vain = 0
    for start, period, length in _runs(kinds):
        end = start + length
        if any(period % p == 0 and a <= start and end <= b for a, b, p in whole):
            continue  # the same loop again, two or more passes taken for one
        best: _Loop | None = None
        for first in _starts(graph, items, index, start, period, length):
            most = (end - first) // period
            if most <= (len(best.passes) if best else 1):
                break
            passes = [items[first + k * period : first + (k + 1) * period] for k in range(most)]
            found = _longest(graph, passes, chains, fixed, best)
            if found is best:
                in_vain += most * period
                if in_vain > PATIENCE:
                    break
            best = found
            if best and len(best.passes) == most:
                whole.append((start, end, period))
                break
        if best:
            yield best
        if in_vain > PATIENCE:
            return


def _starts(
    graph: Graph, items: list[_Item], index: dict[str, int], start: int, period: int, length: int
) -> list[int]:
    """Any item of a loop could begin its passes. Best is what gives the most whole passes, then
    a box rather than an activation, and few tensors to hand from each pass to the next."""
    end = start + length
    handed = [0] * (period + 1)  # by the first item: how many more than by the one before it
    for i in range(start, start + 2 * period):
        tensors: dict[tuple[str, int], int] = {}  # → the last item in the run that reads it
        for n in items[i].nodes:
            for e in graph.out_edges(n):
                if i < (reader := index.get(e.target, -1)) < end:
                    key = n, e.source_port
                    tensors[key] = max(reader, tensors.get(key, 0))
        for reader in tensors.values():  # handed on by passes that begin after i, up to there
            a = max(i + 1 - start - period, 0)
            b = min(reader + 1 - start - period, period)
            if a < b:
                handed[a] += 1
                handed[b] -= 1
    total, costs = 0, []
    for first in range(period):
        total += handed[first]
        costs.append(total)
    return sorted(
        range(start, start + period),
        key=lambda i: (
            -((end - i) // period),
            items[i + period].boxes == 0,  # in the first pass, the box before may take it in
            costs[i - start],
            i,
        ),
    )


def _longest(
    graph: Graph,
    passes: list[list[_Item]],
    chains: dict[str, str | None],
    fixed: Container[str],
    best: _Loop | None,
) -> _Loop | None:
    """The most passes in a row that one can stand for, if they are more than those of ``best``.
    Passes that fit still fit without the last one."""
    loop = _loop(graph, passes, chains, fixed)
    if loop is not None:
        return loop
    first, most = 0, len(best.passes) if best else 1
    while first + most < len(passes):
        loop = _loop(graph, passes[first : first + most + 1], chains, fixed)
        if loop is None:
            first += 1
        else:
            best, most = loop, most + 1
    return best


# --------------------------------------------------------------------------- one for all


def _loop(
    graph: Graph,
    passes: Sequence[Sequence[_Item]],
    chains: dict[str, str | None],
    fixed: Container[str],
) -> _Loop | None:
    """The loop these passes are; None if the drawing of one could not stand for all."""
    nodes = [[n for item in items for n in item.nodes] for items in passes]
    at = {n: (k, place) for k, ids in enumerate(nodes) for place, n in enumerate(ids)}
    reads = [[_reads(graph, n, at, nodes[1][at[n][1]]) for n in ids] for ids in nodes]
    leads_back, outer = arrows_back(graph), frames_around(graph, nodes[0][0], nodes[1][0])
    if any(read is None for ids in reads for slots in ids for read in slots):
        return None
    results = _results(graph, at, len(passes), chains, fixed)
    if results is None:
        return None

    # what each pass hands to the next → the inputs that read it, and what they read at first
    slots: dict[Output, set[Slot]] = defaultdict(set)
    begins: dict[Output, set[tuple | None]] = defaultdict(set)
    always: set[tuple] = set()  # the tensors from outside that every pass reads
    for place, twins in enumerate(zip(*reads, strict=True)):
        first, second, *_ = twins
        initial = _initial(first, second) if _alike(twins[1:]) else None
        if initial is None:
            return None
        rest = [slot for slot in range(len(first)) if slot not in initial]
        if len(first) < len(second):
            rest = list(range(len(first)))
        elif not _alike([[read[slot] for slot in rest] for read in twins]):
            return None  # what the first pass takes from outside, it has to take in turn as well
        always |= {first[slot][1:3] for slot in rest if first[slot][0] == "outside"}
        for slot, begin in initial.items():
            _, source, port, _, steps = second[slot]
            slots[source, port].add((place, slot))
            if begin is not None and begin[1] in fixed:  # the figure will not show it
                begin = None
            if begin is not None and begin[-1] == steps:  # what happens on the way is the same
                begin = begin[:-1]
            begins[source, port].add(begin)
    if not slots:
        joined = results.joined and results.alike
        return _Loop(passes, RepeatKind.PARALLEL, joins=results.joins) if joined else None

    # A frame shows what goes in at the start and comes out at the end. That says what goes from
    # pass to pass as well, if each such tensor has a start of its own, which no other pass reads
    # (as they do in ``h = f(h) + x``, where h starts from x), and comes out where one would look
    # for it: else it needs an arrow.
    starts = Counter(begin[1:3] for tensor in begins.values() for begin in tensor if begin)
    hidden = {
        output
        for output, tensor in begins.items()
        if len(tensor) > 1
        or (begin := next(iter(tensor))) is None
        or starts[begin[1:3]] > 1
        or begin[1:3] in always
        or output not in results.outputs
    }
    # an arrow to a box that nothing needs has no place in the figure, and neither has the box
    needed = {place for ids in nodes for place, n in enumerate(ids) if chains.get(n, n) is not None}
    lasting = {output for output, into in slots.items() if needed & {place for place, _ in into}}
    told = hidden & lasting
    if not goes_straight_on(graph, nodes[1], at, results.outputs - told, lasting - told):
        hidden = {*begins}
    own = _own_weights(graph, nodes)
    if own is None:
        return None
    if not any(own):
        shown = slots if hidden or results.joined else ()
        kind = RepeatKind.TIME
        states = [e for n in at for e in graph.in_edges(n) if e.source in at and leads_back(e)]
        if any(frames_around(graph, e.source, e.target) <= outer for e in states):
            return None  # each pass has its own state in a loop around this one
    elif results.joined == "one":  # it would look as if only the last one went there
        return None
    else:
        shown, kind = hidden, RepeatKind.LAYERS
    for source, port in shown:
        for place, slot in slots[source, port]:
            following = reads[1][place][slot + 1 : slot + 2]
            if [read[:3] for read in following] != [("inside", source, port)]:
                if hides_in(graph, nodes[0][source], nodes[0][place], outer):
                    return None
    return _Loop(
        passes,
        kind,
        frozenset(slot for output in shown for slot in slots[output]),
        results.joins,
    )


def _reads(
    graph: Graph, node_id: str, at: dict[str, tuple[int, int]], later: str
) -> list[tuple | None]:
    """What a box reads, input by input: from its own pass, from the one before, or from outside
    the loop. None: from any other pass, which no frame could show. ``later``: the same box in the
    second pass. In the first, a state may begin with a tensor and, if there is a loop around this
    one, with what that hands on: that is one input."""
    mine, _ = at[node_id]
    reads: list[tuple | None] = []
    edges, wanted = graph.in_edges(node_id), len(graph.in_edges(later))
    if mine == 0 and len(edges) > wanted:
        edges = [e for e, *_ in by_operand(graph, edges, wanted) or [(e,) for e in edges]]
    for e in edges:
        k, place = at.get(e.source, (None, -1))
        if k is None:
            reads.append(("outside", *origin(graph, e), e.kind, e.through))
        elif k in (mine, mine - 1):
            where = "inside" if k == mine else "before"
            reads.append((where, place, e.source_port, None, e.through))
        else:
            reads.append(None)
    if number := _number(graph.node(node_id)):  # as if it took entry i of 0, 1, 2, …
        reads.append(("outside", "", 0, None, (("getitem", *number),)))
    return reads


def _alike(twins: Sequence[list[tuple]]) -> bool:
    """Does a box read the same in all these passes? From outside each may take a slice of its
    own, one after another: the steps of a sequence, the weights of a gate."""
    if len({len(reads) for reads in twins}) != 1:
        return False
    for slot in zip(*twins, strict=True):
        if len(set(slot)) == 1:
            continue
        if len({(where, source, kind) for where, source, _, kind, _ in slot}) != 1:
            return False
        if slot[0][0] != "outside" or not _in_turn([(port, t) for _, _, port, _, t in slot]):
            return False
    return True


def _in_turn(slices: list[tuple[int, tuple[ParamValue, ...]]]) -> bool:
    """Parts of a tensor, one after another: 0:1, 1:2, 2:3, … Some may be left out: an expert
    without tokens does not run."""
    numbers: list[list[int]] = []

    def pattern(value: ParamValue) -> Hashable:
        if isinstance(value, tuple):
            return tuple(pattern(v) for v in value)
        if isinstance(value, int) and not isinstance(value, bool):
            numbers[-1].append(value)
            return "#"
        if isinstance(value, str):
            numbers[-1].extend(int(n) for n in re.findall(r"-?\d+", value))
            return re.sub(r"-?\d+", "#", value)
        return value

    patterns = set()
    for port, through in slices:
        numbers.append([port])
        patterns.add(tuple(pattern(s) if s[0] in SLICES else s for s in through))
    return len(patterns) == 1 and all(
        len({(b > a) - (b < a) for a, b in pairwise(column)}) <= 1  # up, down or the same
        for column in zip(*numbers, strict=True)
    )


def _initial(first: list[tuple], second: list[tuple]) -> dict[int, tuple | None] | None:
    """The inputs that read the pass before → what the first pass reads there, from outside the
    loop. All None if it has fewer inputs: then some of them start from nothing (zero). No result
    if the first pass reads anything else than the second."""
    fed = [slot for slot, read in enumerate(second) if read[0] == "before"]

    def fits(read: tuple, slot: int) -> bool:
        return read[0] == "outside" if slot in fed else _alike([[read], [second[slot]]])

    matched = {0}  # how many reads of the first pass may stand for the slots so far
    for slot in range(len(second)):
        there = {n + 1 for n in matched if n < len(first) and fits(first[n], slot)}
        matched = there | matched if slot in fed else there
    if len(first) not in matched:
        return None
    return {slot: first[slot] if len(first) == len(second) else None for slot in fed}


@dataclass(frozen=True)
class _Results:
    """Where what the passes make goes to."""

    outputs: frozenset[Output]  # all that is read outside the loop, from the last pass
    joined: str  # "one": one box takes that of every pass; "each": each has an output of its own
    alike: bool  # does the last pass feed only what the others do?
    joins: Mapping[str, str]  # the boxes that take them one by one → the last of these


def _results(
    graph: Graph,
    at: dict[str, tuple[int, int]],
    n: int,
    chains: dict[str, str | None],
    fixed: Container[str],
) -> _Results | None:
    """None if one pass feeds something that others do not. The last one may, but for a box that
    takes something of all: it would look as if it took this of all, too."""
    readers: dict[Output, list[set]] = defaultdict(lambda: [set() for _ in range(n)])
    for node_id, (k, place) in at.items():
        for e in graph.out_edges(node_id):
            target = chains.get(e.target, e.target)
            if e.target not in at and target is not None:
                own = graph.node(e.target).is_output
                readers[place, e.source_port][k].add(("" if own else target, e.through))
    joined, joins = "", set()
    of_all: set[str] = set()
    of_last: set[str] = set()
    for *earlier, last in readers.values():
        if any(read != earlier[0] for read in earlier) or not earlier[0] <= last:
            return None
        of_all |= {box for box, _ in earlier[0]}
        of_last |= {box for box, _ in last - earlier[0]}
        for box, _ in earlier[0]:
            if not box:
                joined = joined or "each"
                continue
            by_one = box in chains or graph.node(box).params.get(COLLECTS)
            op = graph.node(box).op.rstrip("_")
            if op not in JOINS and not (op in WRITES and by_one):
                return None
            joined = "one"
            if box in chains:
                joins.add(box)
    if of_all & of_last - {""}:
        return None
    one_for = _joins(graph, at, joins, chains, fixed)
    return None if one_for is None else _Results(frozenset(readers), joined, not of_last, one_for)


def _noted(graph: Graph, chain: Iterable[str]) -> list[Formula]:
    """The constants that the boxes of a chain take, besides the tensors that have a wire."""
    noted = [graph.node(n).params.get(OPERANDS, ()) for n in chain]
    return [value for values in noted for value in values if value is not None]


def _named_first(graph: Graph, chain: Sequence[str], fixed: Container[str]) -> bool:
    """Is there no constant among the tensors that a chain joins, or only in front of them all? Then
    the box can name it: ``0 ‖ x``."""
    found: list[bool] = []
    for n in reversed(chain):
        tensors = taken(graph, graph.node(n))
        if tensors is None and _noted(graph, [n]):
            return False
        edges = graph.in_edges(n) if tensors is None else tensors
        found += [not isinstance(x, Edge) or x.source in fixed for x in edges]
    return found == sorted(found, reverse=True)


def _joins(
    graph: Graph,
    at: Mapping[str, tuple],
    ends: Iterable[str],
    chains: Mapping[str, str | None],
    fixed: Container[str],
) -> dict[str, str] | None:
    """Of these chains, the boxes from the first that takes a result of the loop to the last → the
    last, which is drawn for them. What is added before or after has a box of its own, as in the
    code: in ``cat(h, cat(x, sin(x), cos(x), …))``, a loop makes what the inner one takes."""
    joins: dict[str, str] = {}
    for end in ends:
        # those outside the passes, from the last to the first
        chain = [n for n, last in chains.items() if last == end and n not in at]
        op = graph.node(end).op.rstrip("_")
        if op not in WRITES:  # a tensor half filled means nothing
            takes = [any(e.source in at for e in graph.in_edges(n)) for n in chain]
            chain = chain[takes.index(True) : len(chain) - takes[::-1].index(True)]
            # what is added more than once (x in x + f(x) + x + g(x)) would seem to be added once
            terms = {(e.source, e.source_port) for n in chain for e in graph.in_edges(n)}
            if len(terms) < sum(len(graph.in_edges(n)) for n in chain):
                return None
            if op in JOINED and not _named_first(graph, chain, fixed):
                return None
        joins |= dict.fromkeys(chain, chain[0])
    return joins


def _own_weights(graph: Graph, passes: Sequence[Sequence[str]]) -> list[set[tuple]] | None:
    """The modules and weights that each pass has for itself. None if some of the passes, but not
    all, have one in common: two layers that are called in turn, a, b, a, b, are no four."""

    def of(node_id: str) -> tuple:
        node = graph.node(node_id)
        picked = tuple(  # ``weight[i]``: the part it takes of one tensor with the weights of all
            (e.source, e.source_port, e.through)
            for e in graph.in_edges(node_id)
            if any(WEIGHTS in step for step in e.through)
        )
        return node.module, node.params.get("weights"), picked

    own: list[set[tuple]] = [set() for _ in passes]
    for twins in zip(*(map(of, nodes) for nodes in passes), strict=True):
        if len({*twins}) > 1:
            for found, weights in zip(own, twins, strict=True):
                found.add(weights)
    return own if len(set().union(*own)) == sum(map(len, own)) else None


# --------------------------------------------------------------------------- folding


def _fold(graph: Graph, around: str, loop: _Loop, *, steps: bool) -> Graph:
    """The first pass stands for all. What it takes from outside shows how the loop begins; what
    leaves any pass leaves the frame; and ``loop.states`` go back from its end to its start.
    ``steps``: does the figure fold steps? If not, a layer may have its own in each pass."""
    nodes = [[n for item in items for n in item.nodes] for items in loop.passes]
    at = {n: (k, place) for k, ids in enumerate(nodes) for place, n in enumerate(ids)}

    def now(node_id: str) -> str:
        return nodes[0][at[node_id][1]] if node_id in at else loop.joins.get(node_id, node_id)

    second = dict(zip(nodes[0], map(graph.node, nodes[1]), strict=True))
    edges: list[Edge] = []
    ranks: list[tuple[int, bool]] = []  # of each edge: its operand, and is it inside?
    took: dict[str, list[tuple[str, int]]] = defaultdict(list)  # a box → the tensors it takes
    for n in graph.nodes:
        k, place = at.get(n.id, (0, -1))
        for slot, e in enumerate(graph.in_edges(n.id)):
            source, target, kind = now(e.source), now(e.target), e.kind
            if k > 0:  # shown by the first pass, but for what goes from pass to pass
                before = at.get(e.source, (k, -1))[0] == 0
                if k > 1 or not before or (place, slot) not in loop.states:
                    continue
                kind = EdgeKind.STATE
            elif source == target and e.source != e.target:
                continue  # inside a chain
            elif n.id in at and (loop.states or steps or loop.kind is RepeatKind.TIME):
                kind = in_one_pass(graph, e)
            edges.append(dataclasses.replace(e, source=source, target=target, kind=kind))
            later = second.get(n.id) if e.source not in at else None
            operand = operand_at(graph, e, later) if n.id in at else slot
            ranks.append((operand, e.source in at and n.id in at))
            took[target].append((source, e.source_port))

    twins = {n: [graph.node(ids[place]) for ids in nodes[1:]] for place, n in enumerate(nodes[0])}
    for n, end in loop.joins.items():
        twins.setdefault(end, [])
        if n != end:
            twins[end].append(graph.node(n))
    gone = {n.id for others in twins.values() for n in others}
    cell = _one_cell(graph, loop)
    frame, groups = (around, graph.groups) if cell else _framed(graph, around, loop)
    inside = {n for item in loop.passes[0] if not item.group for n in item.nodes}
    # does each pass ask for numbers of its own? (some may be the same by chance)
    asks = any(
        len({_number(graph.node(n)) for n in boxes}) > 1 for boxes in zip(*nodes, strict=True)
    )
    kept = []
    for n in graph.nodes:
        if n.id in gone:
            continue
        asked = asks and n.id in at and n.params.get("args")
        filled = n.op.rstrip("_") in WRITES and _filled(graph, loop.joins, n.id)
        if filled and len(graph.in_edges(filled.id)) == 1:
            n = _put_together(n)
        shapes = n.output_shapes
        same = [_without_number(twin) if asked else twin for twin in twins.get(n.id, [])]
        n = folded_into(graph, _without_number(n) if asked else n, same)
        if n.id in loop.joins:  # the last one has the result of all
            params = {**n.params, COLLECTS: True}
            constants = _noted(graph, [m for m, end in loop.joins.items() if end == n.id])
            if filled and n.op == filled.op:  # and begins with the zeros of the first
                params[OPERANDS] = filled.params[OPERANDS]
            elif constants and not filled and n.op in JOINED:
                params[OPERANDS] = *constants, *(None for _ in took[n.id])
            n = begun_with(dataclasses.replace(n, output_shapes=shapes, params=params), constants)
        if n.id in inside:
            n = dataclasses.replace(n, group=frame, count=len(nodes) if n.id == cell else n.count)
        kept.append(n)
    repeats = _repeats_left(graph, loop)
    ordered = shaped(reordered(edges, ranks), kept)
    folded = with_wires(
        rebuild(graph, nodes=kept, edges=ordered, groups=groups, repeats=repeats), edges, ranks
    )
    reads: dict[str, set[int]] = defaultdict(set)  # a box outside → the passes that it reads
    for e in graph.edges:
        if e.source in at and e.target not in at:
            reads[now(e.target)].add(at[e.source][0])
    several = {n: {len(nodes)} for n, passes in reads.items() if len(passes) > 1}
    return results_of_all(folded, several, took, loop.kind)


def _one_cell(graph: Graph, loop: _Loop) -> str:
    """The module that is called step after step, if that is all a pass does and the module is one
    box: it needs no frame to say how often."""
    first, *others = loop.passes[0]
    alone = loop.kind is RepeatKind.TIME and not others and first.is_layer(graph)
    return first.nodes[0] if alone else ""


def _framed(graph: Graph, around: str, loop: _Loop) -> tuple[str, list[Group]]:
    """The frame of a pass, and all groups as they are then."""

    def modules(items: Sequence[_Item]) -> list[Group]:
        tops = [graph.group(item.group) for item in items if item.group]
        return [g for top in tops for g in (top, *graph.descendants(top.id))]

    first, *others = (modules(items) for items in loop.passes)
    twins = {g.id: list(copies) for g, *copies in zip(first, *others, strict=True)}
    gone = {g.id for groups in others for g in groups}
    tops = {item.group for item in loop.passes[0] if item.group}
    alone = len(loop.passes[0]) == 1 and bool(first) and first[0].count == 1
    folded = tuple(
        (*(n for item in items for n in item.nodes), *(g.id for g in modules(items)))
        for items in loop.passes
    )
    marks = {"count": len(loop.passes), "repeat": loop.kind, "folded": folded}
    frame = first[0].id if alone else f"{LOOP}:{loop.passes[0][0].nodes[0]}"
    while not alone and any(g.id == frame for g in graph.groups):  # a loop just around another
        frame += "+"
    groups: list[Group] = []
    for g in graph.groups:
        if g.id in gone:
            continue
        if g.id in twins:
            g = name_for_all(g, twins[g.id])
        if g.id in tops:
            g = dataclasses.replace(g, **marks if alone else {"parent": frame})
        groups.append(g)
        if g.id == around and not alone:
            groups.append(Group(frame, LOOP, around, **marks))
    return frame, groups


def _put_together(write: Node) -> Node:
    """``out[t] = x`` for each step, into zeros: that is ``stack``."""
    op = "add" if write.op.rstrip("_") in ADDS else "stack"
    params = {k: v for k, v in write.params.items() if k != OPERANDS}
    return dataclasses.replace(write, op=op, category=OpCategory.MERGE, params=params)


def _filled(graph: Graph, chains: Mapping[str, str], end: str) -> Node | None:
    """The first of the writes ``out[0] = …``, ``out[1] = …``, if they fill zeros."""
    writes = (graph.node(n) for n, last in chains.items() if last == end)
    return next((n for n in writes if from_nothing(graph, n)), None)


def _repeats_left(graph: Graph, loop: _Loop) -> list:
    """The repeats of the graph, as far as their copies still stand side by side: not those of
    passes that are gone, nor those outside the frame if it holds some."""
    first = {item.group for item in loop.passes[0] if item.group}
    later = {item.group for items in loop.passes[1:] for item in items if item.group}
    left = []
    for r in graph.repeats:
        copies = [g for g in r.groups if g not in later]
        if not first.isdisjoint(copies):
            copies = [g for g in copies if g in first]
        if len(copies) > 1:
            left.append(dataclasses.replace(r, groups=tuple(copies)))
    return left
