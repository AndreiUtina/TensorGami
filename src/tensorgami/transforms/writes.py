"""Writes into a tensor: ``out[rows] += x``, ``out[:, :8] = x``.

Each of them makes a new ``out`` of the one before, so a trace has a chain of operations that say
little. What the figure shows is what ``out`` holds in the end:

* ``out[rows] += x`` is three operations: take the rows, add, put them back. They become one
  (:class:`JoinIndexedSums`);
* zeros that are filled part by part are these parts side by side, one ``‖``. If there is just one
  part, it is that one with zeros around it, like ``pad``: no box (:class:`JoinParts`).
"""

from __future__ import annotations

import dataclasses
from itertools import permutations
from typing import NamedTuple

from tensorgami.ir import KEPT, RUN, Edge, Graph, Node, ParamValue
from tensorgami.ir.formula import OPERANDS, Formula
from tensorgami.transforms.base import COLLECTS, passed, rebuild, settings
from tensorgami.vocabulary import EdgeKind, OpCategory

Area = tuple[range, ...]  # along each axis of a tensor


def taken(graph: Graph, node: Node) -> list[Edge | Formula] | None:
    """The tensors that an operation takes, in order: the edge that brings one, or the constant or
    weight that it is. None if the trace does not say. With several edges it does not where a loop
    goes on with its own tensor: the first pass may have read a constant there, without an edge."""
    edges, noted = graph.in_edges(node.id), node.params.get(OPERANDS)
    if any(e.kind is EdgeKind.STATE for e in edges) and (noted is None or len(edges) > 1):
        return None
    if noted is None:
        return None if node.params.get("weights") else [*edges]
    if noted.count(None) != len(edges):
        return None
    brought = iter(edges)
    return [next(brought) if value is None else value for value in noted]


def from_nothing(graph: Graph, node: Node) -> bool:
    """Does it write into zeros, and not into a tensor that holds something?"""
    tensors = taken(graph, node)
    return bool(tensors) and not isinstance(tensors[0], Edge) and tensors[0] == 0


def index_of(node: Node) -> tuple[ParamValue, ...]:
    """What ``x[…]`` takes along each axis, as in the code: ``(":", "4:", None)``."""
    given = node.params.get("args", ((),))[0]
    return given if isinstance(given, tuple) else (given,)


class JoinIndexedSums:
    """``out[rows] += x`` is three operations to PyTorch: take the rows, add, put them back. Make
    it one: ``index_add``."""

    name = "join-indexed-sums"

    def apply(self, graph: Graph) -> Graph:
        added: dict[str, Edge] = {}  # each such write → what it adds
        gone: set[str] = set()
        for n in graph.nodes:
            if n.op != "setitem" or len(graph.in_edges(n.id)) < 2:
                continue
            *place, new = graph.in_edges(n.id)
            total = graph.node(new.source)
            terms = graph.in_edges(total.id) if total.op.rstrip("_") == "add" else ()
            for term, other in permutations(terms, 2):
                rows = graph.node(term.source)
                one_use = all(len(graph.out_edges(x.id)) == 1 for x in (total, rows))
                named = any(KEPT in x.params for x in (n, total, rows))
                if one_use and not named and self._takes(graph, rows, n, place):
                    added[n.id] = dataclasses.replace(other, target=n.id)
                    gone |= {total.id, rows.id}
                    break
        if not added:
            return graph
        edges = [
            added[e.target] if e.target in added and e.source in gone else e
            for e in graph.edges
            if e.target not in gone
        ]
        nodes = [
            dataclasses.replace(n, op="index_add") if n.id in added else n
            for n in graph.nodes
            if n.id not in gone
        ]
        return rebuild(graph, nodes=nodes, edges=edges)

    @staticmethod
    def _takes(graph: Graph, rows: Node, write: Node, place: list[Edge]) -> bool:
        """Does an operation take just the rows that ``write`` puts back?"""
        return (
            rows.op in ("getitem", "masked_select")
            and [(e.source, e.source_port) for e in graph.in_edges(rows.id)]
            == [(e.source, e.source_port) for e in place]
            and (rows.params.get("recovered") or settings(rows) == settings(write))
        )


class _Part(NamedTuple):
    """What one write puts where: a tensor, or a weight of the model."""

    new: Edge | Formula
    area: Area


class JoinParts:
    """Zeros that are filled part by part (``out[:, :8] = a``, ``out[:, 8:] = b``) become a ``‖`` of
    the parts. One part with zeros around it gets no box, and the wire remembers them. This only
    holds if no write touches what another one wrote, and nothing reads the tensor in between."""

    name = "join-parts"

    def apply(self, graph: Graph) -> Graph:
        parts: dict[str, list[_Part]] = {}  # the last write so far → all that were put there
        runs: dict[str, tuple[str, ...]] = {}
        for n in graph.nodes:
            part = self._part(graph, n)
            if part is None:
                continue
            before = taken(graph, n)[0]
            if from_nothing(graph, n):
                parts[n.id], runs[n.id] = [part], (n.id,)
            elif isinstance(before, Edge) and before.source in parts:
                others = parts[before.source]
                alone = len(graph.out_edges(before.source)) == 1 and not before.through
                if alone and not any(_overlap(part.area, other.area) for other in others):
                    parts[n.id] = [*parts.pop(before.source), part]
                    runs[n.id] = (*runs[before.source], n.id)
        if not parts:
            return graph
        parts = {
            n: found for n, found in parts.items() if any(isinstance(p.new, Edge) for p in found)
        }
        padded = {n: found[0] for n, found in parts.items() if len(found) == 1}
        joined = {n: sorted(found, key=_start) for n, found in parts.items() if n not in padded}
        gone = {write for n in parts for write in runs[n]} - joined.keys()

        def past(e: Edge) -> Edge:
            while e.source in padded:
                write, part = graph.node(e.source), padded[e.source]
                full = all(len(axis) == size for axis, size in zip(part.area, *write.output_shapes))  # noqa: B905
                pad = dataclasses.replace(write, op="pad", params={"args": index_of(write)})
                e = passed(part.new, e, None if full else pad)
            return e

        edges = []
        for n in graph.nodes:
            if n.id in joined:
                brought = [part.new for part in joined[n.id] if isinstance(part.new, Edge)]
                edges += [past(dataclasses.replace(e, target=n.id)) for e in brought]
            elif n.id not in gone:
                edges += map(past, graph.in_edges(n.id))
        nodes = [
            self._side_by_side(graph, n, runs[n.id], joined[n.id]) if n.id in joined else n
            for n in graph.nodes
            if n.id not in gone
        ]
        return rebuild(graph, nodes=nodes, edges=edges)

    @staticmethod
    def _side_by_side(graph: Graph, last: Node, run: tuple[str, ...], parts: list[_Part]) -> Node:
        params: dict[str, ParamValue] = {RUN: run}
        params[OPERANDS] = tuple(None if isinstance(p.new, Edge) else p.new for p in parts)
        for kind in ("weights", "buffers"):
            if names := [name for n in run for name in graph.node(n).params.get(kind, ())]:
                params[kind] = tuple(dict.fromkeys(names))
        return dataclasses.replace(last, op="cat", category=OpCategory.MERGE, params=params)

    @staticmethod
    def _part(graph: Graph, node: Node) -> _Part | None:
        """What a write puts where, if the index is made of numbers alone."""
        if node.op != "setitem" or "args" not in node.params or len(node.output_shapes) != 1:
            return None
        if node.label or {KEPT, COLLECTS, "value"} & {*node.params}:
            return None
        tensors, area = taken(graph, node), _area(index_of(node), node.output_shapes[0])
        if tensors is None or len(tensors) != 2 or area is None:
            return None
        return _Part(tensors[1], area)


def _area(index: tuple[ParamValue, ...], shape: tuple[int | None, ...]) -> Area | None:
    """The places ``x[index]`` along each axis. None if the index has more in it than numbers and
    slices, or the size of an axis is unknown."""
    if index.count("...") == 1:
        at = index.index("...")
        index = (*index[:at], *[":"] * (len(shape) - len(index) + 1), *index[at + 1 :])
    index = (*index, *[":"] * (len(shape) - len(index)))
    if len(index) != len(shape) or None in shape:
        return None
    area = []
    for places, size in zip(index, shape, strict=True):
        if type(places) is int and -size <= places < size:
            area.append(range(size)[places : places + 1 or None])
        elif isinstance(places, str) and ":" in places:
            area.append(
                range(size)[slice(*(int(end) if end else None for end in places.split(":")))]
            )
        else:
            return None
    return tuple(area)


def _overlap(a: Area, b: Area) -> bool:
    return all(not {*one}.isdisjoint(other) for one, other in zip(a, b, strict=True))


def _start(part: _Part) -> tuple[int, ...]:
    return tuple(axis.start for axis in part.area)
