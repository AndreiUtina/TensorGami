"""Repeated structure: detect ×N layer stacks, and fold repeats into one counted copy.

A folded figure must stay true, which takes three rules: the copies do the same thing
(:func:`signature`), one frame can show how they are wired to the rest of the network
(:func:`_one_frame`), and the box that stays says only what holds for all of them
(:func:`_for_all`).
"""

from __future__ import annotations

import dataclasses
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from tensorgami.ir import Graph, Node, ParamValue, Repeat, RepeatKind
from tensorgami.transforms.base import rebuild, without_groups
from tensorgami.vocabulary import EdgeKind, OpCategory


def signature(graph: Graph, group_id: str) -> tuple:
    """What a group does: its type and sub-groups, its operations (op, category, name, settings,
    shapes) in order, and their internal wiring. Equal signatures mean interchangeable copies."""
    nodes = graph.nodes_under(group_id)
    index = {n.id: i for i, n in enumerate(nodes)}
    ops = tuple((n.op, n.category, n.label, _settings(n), n.output_shapes) for n in nodes)
    wiring = tuple(  # in argument order: a − b is not b − a
        tuple(
            (index[e.source], e.source_port, e.kind)
            for e in graph.in_edges(n.id)
            if e.source in index
        )
        for n in nodes
    )
    groups = (graph.group(group_id), *graph.descendants(group_id))
    return tuple((g.type_name, g.label, g.category) for g in groups), ops, wiring


def _settings(node: Node) -> tuple:
    """The settings that tell two layers apart: kernel, dilation, axis, slice… Copies may still
    differ in what follows the depth, i.e. dropout rates and other decimal numbers (the scale of
    a residual), and in the names of the weights they read."""
    if node.category is OpCategory.REGULARIZATION:
        return ()
    return tuple((k, _no_decimals(v)) for k, v in sorted(node.params.items()) if k != "weights")


def _no_decimals(value: ParamValue) -> ParamValue:
    if isinstance(value, tuple):
        return tuple(_no_decimals(v) for v in value)
    return "decimal" if isinstance(value, float) else value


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
        for parent in graph.groups:
            run: list[str] = []
            run_sig = None
            for child in [*graph.children(parent.id), None]:  # None flushes the last run
                sig = signature(graph, child.id) if child and child.id not in in_repeat else None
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


class FoldRepeats:
    """Keep the first copy of each repeat of the given kinds and mark it ``count = N``.

    * LAYERS: edges chaining copy *k* to copy *k+1* disappear (they are the stack itself), and
      so do those from outside into a later copy (the first shows them); edges out of any copy
      are re-attached to the first. Where one frame could not show this (a layer in the middle
      feeds another part of the network, or reads something of its own), a new frame begins.
    * TIME: edges between steps become ``state`` loops on the first step (folded recurrence),
      and per-step inputs/outputs are re-attached to it. Recurrent *leaf* modules (a cell drawn
      as one node per step) are folded the same way.

    Repeats inside a repeat fold too. The copy that stays keeps the settings all copies share.
    Copies whose structure differs (data-dependent branches) are left alone.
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
        leaves = [] if layers else _leaf_time_plans(graph)
        tried: set[str] = set()
        while True:
            left = [r for r in graph.repeats if r.kind is kind and r.id not in tried]
            copies = {g for r in left for g in r.groups}
            outer = [r for r in left if copies.isdisjoint(_around(graph, r))]
            tried.update(r.id for r in outer)
            plans = _layer_plans(graph, outer) if layers else _time_plans(graph, outer) + leaves
            leaves = []
            if plans:
                graph = self._fold(graph, kind, plans)
            if not outer:
                return graph

    def _fold(self, graph: Graph, kind: RepeatKind, plans: list[_Plan]) -> Graph:
        mapping: dict[str, str] = {}  # node of a later copy → equivalent node of the first
        copy_of: dict[str, tuple[int, int]] = {}  # node → (plan, copy)
        steps: dict[str, int] = {}  # kept node of a leaf module → count
        counts: dict[str, int] = {}  # kept group → count
        for index, plan in enumerate(plans):
            mapping |= plan.first()
            copy_of |= {n: (index, copy) for copy, unit in enumerate(plan.units) for n in unit}
            if plan.groups:
                counts[plan.groups[0]] = len(plan.units)
            else:
                steps[plan.units[0][0]] = len(plan.units)
        twins: dict[str, list[Node]] = defaultdict(list)  # kept node → the same in other copies
        for node_id, kept in mapping.items():
            twins[kept].append(graph.node(node_id))

        edges = []
        for e in graph.edges:
            a, b = copy_of.get(e.source), copy_of.get(e.target)
            between = a is not None and b is not None and a[0] == b[0] and a[1] != b[1]
            if kind is RepeatKind.LAYERS and b is not None and b[1] > 0 and a != b:
                continue  # into a later copy: the chain itself, or what the first copy shows
            edge_kind = EdgeKind.STATE if between else e.kind
            source, target = mapping.get(e.source, e.source), mapping.get(e.target, e.target)
            if source == target and edge_kind is not EdgeKind.STATE:
                continue
            edges.append(dataclasses.replace(e, source=source, target=target, kind=edge_kind))
        nodes = [
            dataclasses.replace(_for_all(n, twins[n.id]), count=steps.get(n.id, n.count))
            for n in graph.nodes
            if n.id not in mapping
        ]
        groups = [
            dataclasses.replace(g, count=counts.get(g.id, g.count))
            for g in without_groups(graph, {g for plan in plans for g in plan.groups[1:]})
        ]
        folded = {g for plan in plans for g in plan.groups}
        repeats = [r for r in graph.repeats if folded.isdisjoint(r.groups)]
        return rebuild(graph, nodes=nodes, edges=edges, groups=groups, repeats=repeats)


def _around(graph: Graph, repeat: Repeat) -> list[str]:
    """The groups around a repeat (its copies share one parent)."""
    return [g.id for g in graph.ancestors(repeat.groups[0])]


def _for_all(node: Node, twins: list[Node]) -> Node:
    """The kept node as it holds for every copy. A dropout rate, a constant or a weight's path
    that is the first copy's alone would read as if all copies had it."""
    params = {
        k: v
        for k, v in node.params.items()
        if k == "collapsed"  # not a setting: it marks a module drawn as one box
        or all(t.params.get(k) == v for t in twins)
    }
    label = node.label
    if any(t.label != label for t in twins):  # named after its weight: layers.0.pos → pos
        ends = {n.label.rpartition(".")[2] for n in (node, *twins)}
        label = ends.pop() if len(ends) == 1 else ""
    return dataclasses.replace(node, params=params, label=label)


def _units(graph: Graph, repeat: Repeat) -> list[list[str]]:
    return [[n.id for n in graph.nodes_under(g)] for g in repeat.groups]


def _time_plans(graph: Graph, repeats: list[Repeat]) -> list[_Plan]:
    plans = [_Plan(_units(graph, r), r.groups) for r in repeats]
    return [p for p in plans if all(_same_ops(graph, p.units[0], u) for u in p.units[1:])]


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

    * every copy has the same inputs; a later one takes each of them from the copy before it, or
      from where the first copy takes it (a mask goes to every layer; a conditioning layer of
      its own does not);
    * an output leaves from the last copy, or from every copy to a box of its own, all of one
      kind (an output for each, or the long skips of a U-ViT).

    ``first`` holds the stacks folded so far, so that two stacks joined copy by copy count as
    joined once.
    """
    if not all(_same_ops(graph, units[0], u) for u in units[1:]):
        return False
    at = {n: (copy, place) for copy, unit in enumerate(units) for place, n in enumerate(unit)}
    entering = [e for n in at for e in graph.in_edges(n) if e.source not in at]
    used_by: dict[tuple[str, int], set[int]] = defaultdict(set)  # output outside → copies
    for e in entering:
        used_by[e.source, e.source_port].add(at[e.target][0])
    # per copy: input (place, port) → what it reads outside, or of the copy before
    outside: list[dict[tuple[int, int], tuple]] = [{} for _ in units]
    before: list[dict[tuple[int, int], tuple]] = [{} for _ in units]
    for e in entering:
        copy, place = at[e.target]
        shared = len(used_by[e.source, e.source_port]) > 1  # else a slice for each: all alike
        port = e.source_port if shared else "own"
        outside[copy][place, e.target_port] = first.get(e.source, e.source), port
    # (place, port) → per copy, what kinds of box read it outside
    leaving: dict[tuple[int, int], list[set]] = defaultdict(lambda: [set() for _ in units])
    readers: dict[tuple[str, int, int], int] = {}  # (outside box, place, port) → copy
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
            if readers.setdefault((e.target, place, e.source_port), copy) != copy:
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


def _same_ops(graph: Graph, a: list[str], b: list[str]) -> bool:
    return len(a) == len(b) and all(
        graph.node(x).op == graph.node(y).op for x, y in zip(a, b, strict=True)
    )


def _leaf_time_plans(graph: Graph) -> list[_Plan]:
    """Leaf modules called once per step (a cell drawn as one node), linked by state edges.
    Nodes inside a TIME-repeated group are folded with their group, not again here."""
    covered = {
        n.id
        for r in graph.repeats
        if r.kind is RepeatKind.TIME
        for g in r.groups
        for n in graph.nodes_under(g)
    }
    calls: dict[str, list[str]] = defaultdict(list)
    for n in graph.nodes:
        if n.module and n.id not in covered:
            calls[n.module].append(n.id)
    plans = []
    for ids in calls.values():
        if len(ids) < 2:
            continue
        linked = all(
            any(e.target == b and e.kind is EdgeKind.STATE for e in graph.out_edges(a))
            for a, b in zip(ids, ids[1:], strict=False)
        )
        if linked:
            plans.append(_Plan([[i] for i in ids]))
    return plans
