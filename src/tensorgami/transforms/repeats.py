"""Repeated structure: detect ×N layer stacks, and fold repeats into one counted copy.

A folded figure must stay true, which takes three rules: the copies do the same thing
(:func:`signature`), one frame can show how they are wired to the rest of the network
(:func:`_one_frame`), and the box that stays says only what holds for all of them
(:func:`for_all`).
"""

from __future__ import annotations

import dataclasses
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass
from itertools import groupby, pairwise
from types import MappingProxyType

from tensorgami.ir import DETAIL, Edge, Graph, Group, Node, Repeat, RepeatKind, Shape
from tensorgami.ir.formula import (
    AGAIN,
    JOINED,
    OPERANDS,
    WRITES,
    Formula,
    shared,
    weight_name,
)
from tensorgami.transforms.base import (
    FROM_ZERO,
    PASS,
    arrows_back,
    calls_in_a_row,
    frames_around,
    in_one_pass,
    operand_at,
    origin,
    reads_again,
    rebuild,
    reordered,
    settings,
    with_states,
    with_wires,
    without_groups,
)
from tensorgami.vocabulary import CONTAINERS, EdgeKind, OpCategory

#: Operations that find entries of a tensor: how many depends on its values
FINDS = frozenset({"nonzero", "argwhere", "masked_select", "unique"})

#: Merges that treat all their inputs alike, so that one wire from "×8" says it all. ``a - b`` or
#: ``q @ k`` have to show which is which.
JOINS = frozenset({"add", "mul", "maximum", "minimum", "cat", "concat", "concatenate"}) | {
    "stack",
    "hstack",
    "vstack",
    "dstack",
}

NOTHING: Mapping[str, int] = MappingProxyType({})


def signature(graph: Graph, group_id: str, found: Mapping[str, int] = NOTHING) -> tuple:
    """What a group does: its type and sub-groups, its operations (op, category, name, settings,
    shapes) in order, and their internal wiring. Equal signatures mean interchangeable copies.
    ``found``: see :func:`rows_found`."""
    nodes = graph.nodes_under(group_id)
    index = {n.id: i for i, n in enumerate(nodes)}
    wiring = tuple(  # in argument order: a − b is not b − a
        tuple(
            (index[e.source], e.source_port, e.kind, e.through)
            for e in graph.in_edges(n.id)
            if e.source in index
        )
        for n in nodes
    )
    groups = tuple(
        (g.type_name, _own_name(g), g.category, g.count, g.repeat)
        for g in (graph.group(group_id), *graph.descendants(group_id))
    )
    return groups, tuple(does(n, found) for n in nodes), wiring


def _own_name(group: Group) -> str:
    """Its label, but for a container's that only says where it is (:func:`name_for_all`)."""
    given = group.type_name in CONTAINERS and group.label == _place(group.module)
    return "" if given else group.label


def does(node: Node, found: Mapping[str, int] = NOTHING) -> tuple:
    """What a box does, with whichever weights: equal for copies. (A table named after its
    weight, such as ``layers.0.pos``, has no name of its own.)"""
    label = "" if node.label == weight_name(node) else node.label
    shapes = node.output_shapes
    if node.id in found:
        shapes = tuple(_one_row(shape, found[node.id]) for shape in shapes)
    return node.op, node.category, label, settings(node), shapes, node.count


def _one_row(shape: Shape, rows: int) -> Shape:
    at = shape.index(rows) if rows in shape else len(shape)
    return *shape[:at], *(1 for _ in shape[at : at + 1]), *shape[at + 1 :]


def rows_found(graph: Graph) -> dict[str, int]:
    """Boxes that work on something found in the input, such as the tokens sent to one expert of
    a mixture → how many rows that is. It depends on the input, so copies may differ in it."""
    rows: dict[str, int] = {}
    for n in graph.nodes:
        op, sizes = n.op.rstrip("_"), [size for shape in n.output_shapes for size in shape]
        if op in FINDS:
            known = sizes[:1]
        elif op in WRITES:  # the result is as large as the tensor that it writes into
            known = []
        else:
            known = [rows[e.source] for e in graph.in_edges(n.id) if e.source in rows]
        for size in known:
            if size in sizes:
                rows[n.id] = size
    return rows


def _connected(graph: Graph, a: str, b: str) -> bool:
    targets = {n.id for n in graph.nodes_under(b)}
    return any(e.target in targets for n in graph.nodes_under(a) for e in graph.out_edges(n.id))


class DetectLayerRepeats:
    """Consecutive sibling groups with identical structure, each feeding the next, form a
    LAYERS repeat (e.g. the 6 layers of a Transformer encoder)."""

    name = "detect-layer-repeats"

    def apply(self, graph: Graph) -> Graph:
        in_repeat = {g for r in graph.repeats for g in r.groups}
        repeats = list(graph.repeats)
        found = rows_found(graph)
        for parent in graph.groups:
            run: list[str] = []
            run_sig = None
            for child in [*graph.children(parent.id), None]:  # None flushes the last run
                alone = child is None or child.id in in_repeat
                sig = None if alone else signature(graph, child.id, found)
                extends = (
                    sig is not None and sig == run_sig and _connected(graph, run[-1], child.id)
                )
                if extends:
                    run.append(child.id)
                    continue
                if len(run) >= 2:
                    repeats.append(Repeat(f"layers:{run[0]}", RepeatKind.LAYERS, run))
                run, run_sig = ([child.id], sig) if sig is not None else ([], None)
        return rebuild(graph, repeats=repeats)


@dataclass(frozen=True)
class _Plan:
    """Copies to fold into the first: the nodes of each, place by place, and the groups that
    hold them (none for a leaf module called step after step)."""

    units: Sequence[list[str]]
    groups: Sequence[str] = ()

    def first(self) -> dict[str, str]:
        """Each node of a later copy → the node at the same place in the first."""
        kept, *others = self.units
        return {n: k for unit in others for k, n in zip(kept, unit, strict=True)}


def _places(plans: Iterable[_Plan]) -> dict[str, tuple[int, int]]:
    """Each node of a plan → (which plan, which of its copies)."""
    return {
        n: (index, copy)
        for index, plan in enumerate(plans)
        for copy, unit in enumerate(plan.units)
        for n in unit
    }


def _between_copies(place: Mapping[str, tuple[int, int]], edge: Edge) -> bool:
    """Does an edge lead from one copy to another of the same plan?"""
    a, b = place.get(edge.source), place.get(edge.target)
    return a is not None and b is not None and a[0] == b[0] and a[1] != b[1]


class FoldRepeats:
    """Keep the first copy of each repeat of the given kinds and mark it ``count = N``.

    * LAYERS: edges chaining copy *k* to copy *k+1* disappear (they are the stack itself), and
      so do those from outside into a later copy (the first shows them); edges out of any copy
      are re-attached to the first. Where one frame could not show this (a layer in the middle
      feeds another part of the network, or reads something of its own), a new frame begins.
    * TIME: edges between steps become ``state`` loops on the first step (folded recurrence),
      and per-step inputs/outputs are re-attached to it. Recurrent *leaf* modules (a cell drawn
      as one node per step) are folded the same way. Where other layers, which do not fold with
      it, take part in the loop, a cell stays as it is.

    Repeats inside a repeat fold too. The copy that stays keeps the settings all copies share.
    Copies whose structure differs (data-dependent branches, other steps inside) are left alone.
    """

    name = "fold-repeats"

    def __init__(self, kinds: Iterable[RepeatKind] = (RepeatKind.LAYERS, RepeatKind.TIME)) -> None:
        self.kinds = frozenset(kinds)

    def apply(self, graph: Graph) -> Graph:
        # one kind at a time, layers first: a node may sit in a layer copy *and* a time step
        for kind in (RepeatKind.LAYERS, RepeatKind.TIME):
            if kind in self.kinds:
                graph = self._fold_kind(graph, kind)
        return graph

    def _fold_kind(self, graph: Graph, kind: RepeatKind) -> Graph:
        """Outer repeats first: the copies they drop take their own repeats with them, and the
        next round folds what repeats inside the copy that stays."""
        layers = kind is RepeatKind.LAYERS
        tried: set[str] = set()
        while True:
            left = [r for r in graph.repeats if r.kind is kind and r.id not in tried]
            copies = {g for r in left for g in r.groups}
            outer = [r for r in left if copies.isdisjoint(_around(graph, r))]
            tried.update(r.id for r in outer)
            if layers:
                plans = _layer_plans(graph, outer)
            else:
                inside = {n.id for copy in copies for n in graph.nodes_under(copy)}
                rows = [ids for ids in calls_in_a_row(graph) if inside.isdisjoint(ids)]
                found = _time_plans(graph, outer) + [_Plan([[n] for n in ids]) for ids in rows]
                twins = {n: kept for plan in found for n, kept in plan.first().items()}
                plans = [run for plan in found for run in _loops_in(graph, plan, twins)]
                plans = _without_cycles(graph, plans)
            if plans:
                graph = self._fold(graph, kind, plans)
            if not outer:
                return graph

    def _fold(self, graph: Graph, kind: RepeatKind, plans: list[_Plan]) -> Graph:
        mapping: dict[str, str] = {}  # node of a later copy → equivalent node of the first
        copy_of = _places(plans)
        steps: dict[str, int] = {}  # kept node of a leaf module → count
        stacks: dict[str, Sequence[str]] = {}  # kept group → all it stands for
        for plan in plans:
            mapping |= plan.first()
            if plan.groups:
                stacks[plan.groups[0]] = plan.groups
            else:
                steps[plan.units[0][0]] = len(plan.units)
        twins: dict[str, list[Node]] = defaultdict(list)  # kept node → the same in other copies
        for node_id, kept in mapping.items():
            twins[kept].append(graph.node(node_id))

        edges, ranks = [], []  # in the order of the operands, and first what a loop begins with
        second = {ids[0]: graph.node(ids[1]) for p in plans for ids in zip(*p.units, strict=True)}
        takes: dict[str, set] = defaultdict(set)  # a box → the copies whose results it takes
        for e in graph.edges:
            if e.source in copy_of:
                takes[e.target].add(copy_of[e.source])
        for e in graph.edges:
            a, b = copy_of.get(e.source), copy_of.get(e.target)
            if kind is RepeatKind.LAYERS and b is not None and b[1] > 0 and a != b:
                continue  # into a later copy: the chain itself, or what the first copy shows
            edge_kind, goes_on = e.kind, _between_copies(copy_of, e)
            if goes_on:
                edge_kind = EdgeKind.STATE
            elif b is not None and (RepeatKind.TIME in self.kinds if a == b else b[1] == 0):
                edge_kind = in_one_pass(graph, e)
            source, target = mapping.get(e.source, e.source), mapping.get(e.target, e.target)
            if source == target and edge_kind is not EdgeKind.STATE:
                continue
            if a and not b and a[1] < len(plans[a[0]].units) - 1 and len(takes[e.target]) == 1:
                e = dataclasses.replace(e, through=(*e.through, (PASS, a[1])))
            edges.append(dataclasses.replace(e, source=source, target=target, kind=edge_kind))
            later = second.get(e.target) if a is None or b is None or a[0] != b[0] else None
            operand = operand_at(graph, e, later) if b else e.target_port
            inside = a is not None and b is not None and a[0] == b[0]
            ranks.append((operand, len(frames_around(graph, e.source, e.target)) + inside))
        nodes = [
            dataclasses.replace(folded_into(graph, n, twins[n.id]), count=steps.get(n.id, n.count))
            for n in graph.nodes
            if n.id not in mapping
        ]
        groups = [
            _stack(graph, stacks[g.id], kind) if g.id in stacks else g
            for g in without_groups(graph, {g for plan in plans for g in plan.groups[1:]})
        ]
        gone = {g for plan in plans for g in plan.groups}
        repeats = [r for r in graph.repeats if gone.isdisjoint(r.groups)]
        ordered = shaped(reordered(edges, ranks), nodes)
        folded = rebuild(graph, nodes=nodes, edges=ordered, groups=groups, repeats=repeats)
        folded = with_wires(folded, edges, ranks)
        several = {
            box: {len(plans[p].units) for p, n in Counter(p for p, _ in read).items() if n > 1}
            for box, read in takes.items()
            if box not in copy_of
        }
        took = {
            box: [(mapping.get(e.source, e.source), e.source_port) for e in graph.in_edges(box)]
            for box in several
        }
        return results_of_all(folded, several, took, kind)


def results_of_all(
    graph: Graph,
    several: Mapping[str, set[int]],
    took: Mapping[str, Sequence[tuple[str, int]]],
    kind: RepeatKind,
) -> Graph:
    """Loops that were just folded, with notes at the boxes that put together what all passes make.
    One wire brings that: ``0 ‖ h₁ ‖ h₂ ‖ …`` is ``0 ‖ h``. If something else comes in as well, it
    could be the last h alone, so "all 4 steps" has to say it. ``several``: the boxes that read more
    than one pass → of how many; ``took``: and the tensors that they took, one by one."""
    nodes = []
    for n in graph.nodes:
        steps, params = several.get(n.id), {**n.params}
        noted = params.get(OPERANDS, ()) if steps and n.op.rstrip("_") in JOINED else ()
        constants = any(value is not None for value in noted)
        if constants:
            params[OPERANDS] = _by_wire(noted, took[n.id])
        if steps and kind is RepeatKind.TIME:
            before = params.pop(DETAIL, None)  # of a loop around this one
            if constants or len(graph.in_edges(n.id)) > 1:
                one = len(steps) == 1 and not before
                params[DETAIL] = f"all {min(steps)} steps" if one else "all steps"
        nodes.append(dataclasses.replace(n, params=params) if steps else n)
    return rebuild(graph, nodes=nodes) if any(several.values()) else graph


def _by_wire(noted: tuple, tensors: Sequence[tuple[str, int]]) -> tuple:
    """The constants of a box in their places, and one place for each wire, though it may bring
    several ``tensors``: more places than wires, if a constant is between two that one brings."""
    if noted.count(None) != len(tensors):
        return noted
    left: dict[tuple, Formula | None] = {}
    brought, constants = iter(tensors), 0
    for value in noted:
        constants += value is not None
        left[constants, next(brought) if value is None else None] = value
    return tuple(left.values())


def _stack(graph: Graph, copies: Sequence[str], kind: RepeatKind) -> Group:
    """The first of these groups, standing for all."""
    first, *others = (graph.group(copy) for copy in copies)
    folded = tuple(
        tuple(x.id for x in (*graph.nodes_under(copy), graph.group(copy), *graph.descendants(copy)))
        for copy in copies
    )
    return dataclasses.replace(
        name_for_all(first, others), count=len(copies), repeat=kind, folded=folded
    )


def _around(graph: Graph, repeat: Repeat) -> list[str]:
    """The groups around a repeat (its copies share one parent)."""
    return [g.id for g in graph.ancestors(repeat.groups[0])]


def folded_into(graph: Graph, node: Node, twins: list[Node]) -> Node:
    """:func:`for_all`, and a mark (:data:`AGAIN`) for what is lost with the wires."""
    marks = {AGAIN: True} if reads_again(graph, node, twins) else {}
    if twins and not graph.in_edges(node.id) and all(FROM_ZERO in n.params for n in twins):
        marks = {FROM_ZERO: True}  # ``0 + h``, where h starts from 0 as well
    node = for_all(_going_on(node, twins), twins)
    return dataclasses.replace(node, params={**node.params, **marks}) if marks else node


def _going_on(first: Node, others: Sequence[Node]) -> Node:
    """The first pass with a tensor where all the others have one: it may start from a constant."""
    note, notes = first.params.get(OPERANDS), [n.params.get(OPERANDS) for n in others]
    if FROM_ZERO in first.params and notes and notes[0]:
        note = tuple(None if value is None else 0 for value in notes[0])
    if not notes or None in (note, *notes) or {*map(len, notes)} != {len(note)}:
        return first
    tensors = [{*values} == {None} for values in zip(*notes, strict=True)]
    note = tuple(None if t else value for t, value in zip(tensors, note, strict=True))
    return dataclasses.replace(first, params={**first.params, OPERANDS: note})


def for_all(node: Node, twins: list[Node]) -> Node:
    """The kept node as it holds for every copy. A dropout rate, a constant or a weight's path
    that is the first copy's alone would read as if all copies had it. A product with a constant
    is a merge, if it is one of two tensors in the steps that follow."""
    copies = (node, *twins)
    params = {
        k: v
        for k, v in node.params.items()
        if k == "collapsed"  # not a setting: it marks a module drawn as one box
        or all(t.params.get(k) == v for t in twins)
    } | shared(copies)
    label = node.label
    if label and all(n.label == weight_name(n) for n in copies):
        label = weight_name(dataclasses.replace(node, params=params))
    elif any(t.label != label for t in twins):
        label = ""
    elif not label and node.op in CONTAINERS:
        label = _place_for_all([n.module for n in copies])
    outputs = [n.output_shapes for n in copies]
    if len({tuple(map(len, shapes)) for shapes in outputs}) == 1:
        shapes = tuple(_size_for_all(copies) for copies in zip(*outputs, strict=True))
    else:
        shapes = node.output_shapes
    merges = any(t.category is OpCategory.MERGE for t in twins)
    category = OpCategory.MERGE if merges else node.category
    return dataclasses.replace(
        node, category=category, params=params, label=label, output_shapes=shapes
    )


def _size_for_all(copies: Sequence[Shape]) -> Shape:
    """Unknown where it differs: each expert has its own number of tokens."""
    return tuple(d[0] if len(set(d)) == 1 else None for d in zip(*copies, strict=True))


def shaped(edges: Iterable[Edge], nodes: Iterable[Node]) -> list[Edge]:
    """The edges with the shapes that their sources have now."""
    outputs = {n.id: n.output_shapes for n in nodes}
    return [
        dataclasses.replace(e, shape=outputs[e.source][e.source_port])
        if e.shape is not None and e.source_port < len(outputs[e.source])
        else e
        for e in edges
    ]


def name_for_all(group: Group, twins: list[Group]) -> Group:
    """The kept group, with a name that holds for every copy."""
    if group.label or group.type_name not in CONTAINERS:
        return group
    label = _place_for_all([g.module for g in (group, *twins)])
    return dataclasses.replace(group, label=label)


def _place_for_all(modules: list[str]) -> str:
    """A container is named by its place in the model. ``experts.0``, ``experts.1``, … are
    ``experts``; ``critic1`` and ``critic2`` are ``critic``."""
    alike = len({m.rpartition(".")[2] for m in modules}) == 1  # then it can stay as it is
    return "" if alike else _place(modules[0])


def _place(module: str) -> str:
    for part in reversed(module.split(".")):
        if name := re.sub(r"\d+", "", part).strip("_"):
            return name
    return ""


def _units(graph: Graph, repeat: Repeat) -> list[list[str]]:
    return [[n.id for n in graph.nodes_under(g)] for g in repeat.groups]


def _time_plans(graph: Graph, repeats: list[Repeat]) -> list[_Plan]:
    """The calls of each module, as far as those one after another do the same."""
    plans = []
    for r in repeats:
        units = _units(graph, r)
        for _, run in groupby(range(len(units)), key=lambda k: _ops(graph, units[k])):  # noqa: B023
            same = [*run]
            plans.append(_Plan([units[k] for k in same], [r.groups[k] for k in same]))
    return [plan for plan in plans if len(plan.units) > 1]


def _loops_in(graph: Graph, plan: _Plan, twins: Mapping[str, str]) -> list[_Plan]:
    """The longest runs of passes that one frame can stand for. ``twins``: see :func:`_is_loop`."""
    made_by = {n: k for k, unit in enumerate(plan.units) for n in unit}
    late = {  # they need what was made two passes ago or earlier: T[k+1] = 2·L·T[k] − T[k−1]
        k for n, k in made_by.items() for e in graph.in_edges(n) if made_by.get(e.source, k) < k - 1
    }

    def longest(start: int) -> int:
        end = min((k for k in late if k > start), default=len(plan.units))
        left = plan.units[start : start + 1 if start in late else end]
        lengths = range(2, len(left) + 1)
        return 1 + bisect_left(lengths, True, key=lambda n: not _is_loop(graph, left[:n], twins))

    found, start = [], 0
    while start < len(plan.units):
        stop = start + longest(start)
        if stop < len(plan.units) and longest(start + 1) > stop - start:
            stop = start + 1  # the first takes something else than all that follow
        if stop > start + 1:
            found.append(_Plan(plan.units[start:stop], plan.groups[start:stop]))
        start = stop
    return found


def _is_loop(graph: Graph, passes: Sequence[list[str]], twins: Mapping[str, str]) -> bool:
    """Can a frame with arrows back say what these passes take and give? What one takes, all take,
    though a module may take the steps of a sequence from as many boxes, one each; and what one
    gives, all give. But the first may begin with something else than what the others take from the
    pass before, and the last give more.

    ``twins`` leads from the boxes of other recurrences, which will be folded as well, to those
    that stay."""
    at = {n: (k, place) for k, ids in enumerate(passes) for place, n in enumerate(ids)}
    gives: dict[tuple[int, int], list[set]] = defaultdict(lambda: [set() for _ in passes])
    taken_by: dict[str, set[int]] = defaultdict(set)  # a box outside → the passes that it reads
    for n, (k, _) in at.items():
        for e in graph.out_edges(n):
            if e.target not in at:
                taken_by[e.target].add(k)
    leads_back, outer = arrows_back(graph), frames_around(graph, passes[0][0], passes[1][0])
    for place, ids in enumerate(zip(*passes, strict=True)):
        first, *others = map(graph.node, ids)
        if reads_again(graph, first, others) is None:  # ``h + h`` is not ``h + x``
            return False
        if not all(_same_steps(first, other) for other in others):
            return False
        takes: list[list[tuple]] = [[] for _ in ids]
        for k, n in enumerate(ids):
            for e in graph.in_edges(n):
                made, where = at.get(e.source, (None, 0))
                if made is None:
                    where = "back" if leads_back(e) else "outside"
                    takes[k].append((where, twins.get(e.source, e.source)))
                    continue
                if leads_back(e) and frames_around(graph, e.source, n) <= outer:  # round these
                    if (made, k) != (len(passes) - 1, 0):
                        return False
                    made = -1
                takes[k].append((made - k, where, e.source_port, e.through))
            for e in graph.out_edges(n):
                if e.target not in at:
                    target = graph.node(e.target)
                    kind = target.op, graph.group(target.group).type_name
                    if len(taken_by[e.target]) > 1:  # one wire for that of all: the same way
                        kind = e.target, e.through
                    gives[place, e.source_port][k].add(kind)
        if first.module:
            times = Counter(read for taken in takes for read in {*taken})
            own = {read for read, n in times.items() if read[0] == "outside" and n == 1}
            takes = [[("outside", "") if x in own else x for x in taken] for taken in takes]
        if any(taken != takes[1] for taken in takes[2:]) or not _goes_on(takes[0], takes[1]):
            return False
        for read, following in pairwise([*takes[1], ()]):
            if read[0] == -1 and following[:3] != (0, *read[1:3]):
                if hides_in(graph, passes[0][read[1]], ids[0], outer):
                    return False
    for box, read in taken_by.items():
        target = graph.node(box)
        if target.module or target.is_output:
            continue
        if len(read) > 1 and target.op.rstrip("_") not in JOINS:
            return False
    return not _in_a_row(graph, taken_by) and all(
        all(kinds == earlier[0] for kinds in earlier) and earlier[0] <= last
        for *earlier, last in gives.values()
    )


def _in_a_row(graph: Graph, taken_by: Mapping[str, set[int]]) -> bool:
    """Do boxes that take what different copies make hand on to each other? One wire brings that of
    all copies, so ``h₁ + h₂ + h₃`` would look like ``h + h + h``. ``taken_by``: these boxes → the
    copies. Not layers, which have names, nor what repeats itself, such as the other end of the long
    skips of a U-ViT."""
    repeated = {g for r in graph.repeats for g in r.groups}

    def is_alone(node: Node) -> bool:
        around = (node.group, *(g.id for g in graph.ancestors(node.group)))
        return not (node.module or node.is_output) and repeated.isdisjoint(around)

    return any(
        taken_by.get(e.target, read) - read
        for box, read in taken_by.items()
        if is_alone(graph.node(box))
        for e in graph.out_edges(box)
    )


def hides_in(graph: Graph, source: str, target: str, outer: set[str]) -> bool:
    """Would an arrow back between two boxes of a pass look like one of a loop inside of it? (In a
    stack, each layer may have a state of its own.) ``outer``: what is around all passes."""
    return bool(frames_around(graph, source, target) & with_states(graph) - outer)


def _goes_on(first: list[tuple], later: list[tuple]) -> bool:
    """Is what a box takes in the first pass what it takes in the later ones? Where these take
    something of the pass before, it begins: with a tensor or with nothing that is drawn, and, if
    there are loops around this one, with what they hand on."""
    found = {0}  # how many tensors of the first pass may stand for those of the others so far
    for read in later:
        if read[0] != -1:
            found = {n + 1 for n in found if first[n : n + 1] == [read]}
            continue
        found |= {n + 1 for n in found if n < len(first) and first[n][0] == "outside"}
        for n in range(min(found, default=0), len(first)):
            if n in found and (first[n] == read or first[n][0] == "back"):
                found.add(n + 1)
    return len(first) in found


def goes_straight_on(
    graph: Graph,
    ids: Sequence[str],
    at: Mapping[str, tuple[int, int]],
    leaving: Set[tuple[int, int]],
    states: Set[tuple[int, int]],
) -> bool:
    """Does a frame without an arrow back say which results of a pass go on to the next? If several
    boxes give what comes out, each tensor has to go in where it was made from: in
    ``h, g = a(g), b(h)`` they change places. And if some do not go on, the others have to be at the
    end: nothing else that comes out is made with them.

    ``leaving``: what comes out, as the place of a box in its pass and which of its outputs;
    ``states``: what goes on of it. ``ids``: the boxes of the second pass. ``at``: each box → its
    pass, and its place there."""
    made = {place: _made_from(graph, ids[place], at) for place, _ in leaving}
    if not states or len(made) < 2:
        return True
    inside = {x for x in made if any(x != y and x in boxes for y, (boxes, _) in made.items())}
    ends = {out for out in leaving if out[0] not in inside}
    return states in (leaving, ends) and all(out in made[out[0]][1] for out in states)


def _made_from(
    graph: Graph, node_id: str, at: Mapping[str, tuple[int, int]]
) -> tuple[set[int], set[tuple[int, int]]]:
    """What a box is made from: the boxes of its pass, and what these take of the one before."""
    mine, place = at[node_id]
    boxes, before, waiting = {place}, set(), [node_id]
    while waiting:
        for e in graph.in_edges(waiting.pop()):
            k, place = at.get(e.source, (None, -1))
            if k == mine - 1:
                before.add((place, e.source_port))
            elif k == mine and place not in boxes:
                boxes.add(place)
                waiting.append(e.source)
    return boxes, before


def _without_cycles(graph: Graph, plans: list[_Plan]) -> list[_Plan]:
    """The plans after which tensors still flow one way only, but for the state of a loop."""
    if _one_way(graph, plans):
        return plans
    kept: list[_Plan] = []
    for plan in plans:
        if _one_way(graph, [*kept, plan]):
            kept.append(plan)
    return kept


def _one_way(graph: Graph, plans: list[_Plan]) -> bool:
    place = _places(plans)
    kept = {n: k for plan in plans for n, k in plan.first().items()}
    readers: dict[str, list[str]] = defaultdict(list)
    waits_for: dict[str, int] = defaultdict(int)
    for e in graph.edges:
        source, target = kept.get(e.source, e.source), kept.get(e.target, e.target)
        if e.kind is EdgeKind.STATE or source == target or _between_copies(place, e):
            continue
        readers[source].append(target)
        waits_for[target] += 1
    ready = [n.id for n in graph.nodes if n.id not in kept and not waits_for[n.id]]
    done = 0
    while ready:
        done += 1
        for reader in readers[ready.pop()]:
            waits_for[reader] -= 1
            if not waits_for[reader]:
                ready.append(reader)
    return done == len(graph.nodes) - len(kept)


def _layer_plans(graph: Graph, repeats: list[Repeat]) -> list[_Plan]:
    """Each stack, in the longest runs one frame can stand for. A stack inside a time step is
    cut at the same copies in every step, so that the steps still match each other."""
    cuts: dict[tuple[str, ...], set[int]] = defaultdict(set)  # a stack's modules → its cuts
    while True:
        before = {stack: set(where) for stack, where in cuts.items()}
        plans: list[_Plan] = []
        first: dict[str, str] = {}
        for r in repeats:
            units = _units(graph, r)
            where = cuts[tuple(graph.group(g).module or g for g in r.groups)]
            start = 0
            while start < len(units):
                stop = min((c for c in where if c > start), default=len(units))
                stop = start + _longest_run(graph, units[start:stop], first)
                if stop - start > 1:
                    plans.append(_Plan(units[start:stop], r.groups[start:stop]))
                    first |= plans[-1].first()
                where.add(stop)
                start = stop
        if cuts == before:
            return plans


def _longest_run(graph: Graph, units: Sequence[list[str]], first: Mapping[str, str]) -> int:
    """How many of these copies, from the first on, one frame can stand for. A run that fits
    still fits without its last copy, so bisection finds the longest."""
    lengths = range(2, len(units) + 1)
    return 1 + bisect_left(lengths, True, key=lambda n: not _one_frame(graph, units[:n], first))


def _one_frame(graph: Graph, units: Sequence[list[str]], first: Mapping[str, str]) -> bool:
    """Can one frame ×N stand for these copies? It shows the inputs of the first copy and the
    outputs of the last, and says that each copy feeds the next. So:

    * the same steps follow in the boxes of every copy (:func:`_same_steps`), and if one takes a
      tensor twice, all do (:func:`reads_again`);
    * every copy has the same inputs; a later one takes each of them from the copy before it, or
      from where the first copy takes it (a mask goes to every layer; a conditioning layer of
      its own does not);
    * an output leaves from the last copy, or from every copy to a box of its own, all of one
      kind (an output for each, or the long skips of a U-ViT);
    * what goes from copy to copy goes in at the start, as a tensor of its own, and comes out at
      the end. In ``h = f(h) + x``, where h starts from x, that needs an arrow, and so a loop. So
      do two tensors that change places (:func:`goes_straight_on`).

    ``first`` holds the stacks folded so far, so that two stacks joined copy by copy count as
    joined once.
    """
    if len({tuple(_ops(graph, unit)) for unit in units}) > 1:
        return False
    for first_node, *others in (map(graph.node, ids) for ids in zip(*units, strict=True)):
        if not all(_same_steps(first_node, other) for other in others):
            return False
        if reads_again(graph, first_node, others) is None:
            return False
    at = {n: (copy, place) for copy, unit in enumerate(units) for place, n in enumerate(unit)}
    entering = [e for n in at for e in graph.in_edges(n) if e.source not in at]
    used_by: dict[tuple[str, int], set[int]] = defaultdict(set)  # output outside → copies
    for e in entering:
        used_by[origin(graph, e)].add(at[e.target][0])
    # per copy: input (place, port) → what it reads outside, or of the copy before
    outside: list[dict[tuple[int, int], tuple]] = [{} for _ in units]
    before: list[dict[tuple[int, int], tuple]] = [{} for _ in units]
    for e in entering:
        (copy, place), (source, port) = at[e.target], origin(graph, e)
        shared = len(used_by[source, port]) > 1  # else a slice for each: all alike
        outside[copy][place, e.target_port] = first.get(source, source), port if shared else "own"
    # (place, port) → per copy, what kinds of box read it outside
    leaving: dict[tuple[int, int], list[set]] = defaultdict(lambda: [set() for _ in units])
    readers: dict[tuple[str, int, int], int] = {}  # (outside box, place, port) → copy
    taken_by: dict[str, set[int]] = defaultdict(set)  # outside box → all copies that it reads
    for node_id, (copy, place) in at.items():
        for e in graph.out_edges(node_id):
            if e.target in at:
                reader, reader_place = at[e.target]
                if reader == copy + 1:
                    before[reader][reader_place, e.target_port] = place, e.source_port
                elif reader != copy:
                    return False
                continue
            target = graph.node(e.target)
            kind = target.op, graph.group(target.group).type_name
            leaving[place, e.source_port][copy].add(kind)
            taken_by[e.target].add(copy)
            if readers.setdefault((e.target, place, e.source_port), copy) != copy:
                return False
    starts: dict[tuple[int, int], set] = defaultdict(set)  # what goes on → what it begins with
    for slot, tensor in before[1].items():
        starts[tensor].add(outside[0].get(slot))
    begun = [start for tensor in starts.values() for start in tensor]
    if len({*begun}) < len(starts) or len(begun) > len(starts) or {*begun} & {*outside[1].values()}:
        return False
    if _in_a_row(graph, taken_by):
        return False
    last = {tensor for tensor, kinds in leaving.items() if kinds[-1]}
    if not goes_straight_on(graph, units[1], at, last, starts.keys()):
        return False
    return all(
        chain == before[1]
        and own.items() <= outside[0].items()
        and own.keys() | chain.keys() == outside[0].keys()
        for own, chain in zip(outside[1:], before[1:], strict=True)
    ) and all(
        all(kinds == earlier[0] for kinds in earlier) and earlier[0] <= last
        for *earlier, last in leaving.values()
    )


def _ops(graph: Graph, copy: Sequence[str]) -> list[tuple]:
    """The operations of a copy, how many tensors come out of each, and how often each is done in
    the loops inside that are folded."""
    return [
        (n.op, len(n.output_shapes), n.count, *(g.count for g in _groups_around(graph, n)))
        for n in map(graph.node, copy)
    ]


def _groups_around(graph: Graph, node: Node) -> tuple[Group, ...]:
    return graph.group(node.group), *graph.ancestors(node.group)


def _same_steps(box: Node, other: Node) -> bool:
    """Did both take in the same steps, such as ``× 0.5`` and ``× 0.1``? One box for both could not
    say what only one of them does."""
    steps = [n.params.get("folded") for n in (box, other)]
    return steps[0] == steps[1] or "folded" in shared((box, other))
