"""Remove or fold operations that add no information at the layer level (survey R5)."""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from collections.abc import Iterable

from tensorgami.ir import CAPTION, Edge, Graph, Node
from tensorgami.transforms.base import FROM_ZERO, rebuild, settings
from tensorgami.vocabulary import EdgeKind, OpCategory


def _names(text: str) -> frozenset[str]:
    return frozenset(text.split())


#: Pure data-layout operations: the tensor's values are unchanged, only its arrangement.
LAYOUT_OPS = _names("""view reshape contiguous permute transpose t T mT H mH unsqueeze squeeze
                       expand expand_as to float double half bfloat16 type clone detach view_as
                       reshape_as getitem masked_select data movedim swapaxes swapdims
                       Identity""")

#: Element-wise arithmetic with a constant (``0.5 * x``, ``x / scale``): folded at L2.
SCALAR_ARITHMETIC = _names("""mul div add sub neg pow true_divide floor_divide remainder sqrt
                              rsqrt abs square reciprocal clamp clip""")

#: Sources that only create placeholder values (zero initial states, outside constants).
CONSTANT_OPS = _names("""zeros ones full empty zeros_like ones_like full_like empty_like
                         new_zeros new_ones new_full new_empty new_tensor tensor as_tensor arange
                         linspace eye constant""")
ZEROS = _names("zeros zeros_like new_zeros")


#: In a step of ``Edge.through``: it works on a weight, such as ``weight[i]``
WEIGHTS = "weights"


def _step(node: Node) -> tuple:
    """An operation that is no box of its own any more, as the wire remembers it."""
    own = (WEIGHTS,) if node.params.get("weights") else ()
    return node.op.rstrip("_"), *settings(node), *own


def _single_data_input(graph: Graph, node: Node):
    edges = graph.in_edges(node.id)
    return edges[0] if len(edges) == 1 and edges[0].kind is EdgeKind.DATA else None


def _is_crop(before: tuple[int, ...], after: tuple[int, ...]) -> bool:
    """A slice that keeps the batch, the channels and the rank and only shortens the spatial
    sizes: a crop (U-Net's "copy and crop"). It changes what the next layer sees."""
    return (
        len(before) == len(after) >= 3
        and before[:2] == after[:2]
        and before != after
        and all(b <= a for a, b in zip(before[2:], after[2:], strict=True))
    )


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
            for taken in graph.in_edges(total.id) if total.op.rstrip("_") == "add" else ():
                rows = graph.node(taken.source)
                one_use = all(len(graph.out_edges(x.id)) == 1 for x in (total, rows))
                if one_use and self._takes(graph, rows, n, place):
                    others = [e for e in graph.in_edges(total.id) if e is not taken]
                    if len(others) == 1:
                        added[n.id] = dataclasses.replace(others[0], target=n.id)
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


class RemoveLayoutOps:
    """Bypass layout operations (``view``, ``permute``, ``getitem``…) that have one input and
    one output. A layout op without inputs that reads a buffer (``self.pe[:, :T]``) becomes a
    named tensor source (label ``pe``) instead. A ``getitem`` that crops a feature map stays,
    as a box named Crop with the size it crops to."""

    name = "remove-layout-ops"

    def __init__(self, ops: Iterable[str] = LAYOUT_OPS) -> None:
        self.ops = frozenset(ops)

    def apply(self, graph: Graph) -> Graph:
        resolve: dict[str, tuple[str, int, tuple]] = {}  # → its source, and what is between
        renamed: dict[str, Node] = {}
        for n in graph.nodes:  # execution order: a chain resolves front to back
            if n.op not in self.ops or len(n.output_shapes) != 1:
                continue
            edge = _single_data_input(graph, n)
            if edge is not None and n.op == "getitem" and self._crop(graph, edge, n):
                size = "×".join(str(d) for d in n.output_shapes[0][2:])
                params = {**n.params, CAPTION: f"→ {size}"}
                renamed[n.id] = dataclasses.replace(n, label="Crop", params=params)
            elif edge is not None:
                source, port, through = resolve.get(
                    edge.source, (edge.source, edge.source_port, ())
                )
                resolve[n.id] = source, port, (*through, *edge.through, _step(n))
            elif not graph.in_edges(n.id) and n.params.get("weights"):
                label = n.label or ", ".join(n.params["weights"])
                renamed[n.id] = dataclasses.replace(n, category=OpCategory.TENSOR, label=label)
        if not resolve and not renamed:
            return graph
        edges = []
        for e in graph.edges:
            if e.target in resolve:
                continue
            if e.source in resolve:
                source, port, through = resolve[e.source]
                outputs = graph.node(source).output_shapes
                shape = outputs[port] if port < len(outputs) else None
                e = dataclasses.replace(
                    e,
                    source=source,
                    source_port=port,
                    shape=shape,
                    through=(*through, *e.through),
                )
            edges.append(e)
        nodes = [renamed.get(n.id, n) for n in graph.nodes if n.id not in resolve]
        return rebuild(graph, nodes=nodes, edges=edges)

    @staticmethod
    def _crop(graph: Graph, edge, node: Node) -> bool:
        outputs = graph.node(edge.source).output_shapes
        if edge.source_port >= len(outputs) or not outputs[edge.source_port]:
            return False
        return _is_crop(tuple(outputs[edge.source_port]), tuple(node.output_shapes[0]))


class FoldIntoPrevious:
    """Fold activations, regularisation and constant arithmetic into the operation before
    them, when that operation feeds nothing else: ``Linear → ReLU → Dropout`` becomes one
    ``Linear`` node with ``params["folded"] == ("ReLU", "Dropout")``.

    Categories in ``across`` (activations, by default) may join a layer of another module: an
    activation that opens a module (pix2pix's ``LeakyReLU → Conv``) joins the layer before it,
    which then carries the activated tensor to every consumer, as the trace did; a ``Dropout``
    opening a classifier stays in its module unless regularisation is in ``across``."""

    name = "fold-into-previous"

    def __init__(
        self,
        categories: Iterable[OpCategory] = (OpCategory.ACTIVATION, OpCategory.REGULARIZATION),
        *,
        arithmetic: bool = True,
        across: Iterable[OpCategory] = (OpCategory.ACTIVATION,),
    ) -> None:
        self.categories = frozenset(categories)
        self.arithmetic = arithmetic
        self.across = frozenset(across)  # categories that may join a layer of another module

    def _foldable(self, graph: Graph, node: Node) -> bool:
        if len(node.output_shapes) != 1 or _single_data_input(graph, node) is None:
            return False
        if node.category in self.categories:
            return True
        arithmetic = self.arithmetic and node.category is OpCategory.OTHER
        return arithmetic and node.op.rstrip("_") in SCALAR_ARITHMETIC

    def boxes(self, graph: Graph) -> dict[str, str]:
        """Each operation that gets no box of its own → the box that names it."""
        consumers = {n.id: {e.target for e in graph.out_edges(n.id)} for n in graph.nodes}
        into: dict[str, str] = {}
        for n in graph.nodes:
            if not self._foldable(graph, n):
                continue
            source = _single_data_input(graph, n).source
            target = into.get(source, source)
            t = graph.node(target)
            if (
                t.category is OpCategory.IO
                or (t.group != n.group and n.category not in self.across)
                or len(t.output_shapes) != 1
                or consumers[target] != {n.id}
            ):
                continue
            into[n.id] = target
            consumers[target] = consumers[n.id]
        return into

    def apply(self, graph: Graph) -> Graph:
        into = self.boxes(graph)
        if not into:
            return graph
        folded: dict[str, list[str]] = defaultdict(list)
        for node_id, target in into.items():
            folded[target].append(graph.node(node_id).display_label)
        edges = []
        for e in graph.edges:
            if e.target in into:
                continue
            if e.source in into:
                source = into[e.source]
                e = dataclasses.replace(
                    e, source=source, source_port=0, shape=graph.node(source).output_shapes[0]
                )
            edges.append(e)
        nodes = []
        for n in graph.nodes:
            if n.id in into:
                continue
            if n.id in folded:
                previous = tuple(n.params.get("folded", ()))
                params = {**n.params, "folded": previous + tuple(folded[n.id])}
                n = dataclasses.replace(n, params=params)
            nodes.append(n)
        return rebuild(graph, nodes=nodes, edges=edges)


class RemoveConstants:
    """Drop placeholder sources such as zero initial states (``new_zeros``) and constants
    created outside the trace. Named buffers (positional encodings) are kept.

    A sum that has nothing but such a zero besides its input (``total = 0``, ``total + x``)
    adds nothing. It stays, marked :data:`FROM_ZERO`, until :class:`RemoveZeroSums`."""

    name = "remove-constants"

    def __init__(self, ops: Iterable[str] = CONSTANT_OPS) -> None:
        self.ops = frozenset(ops)

    def apply(self, graph: Graph) -> Graph:
        gone = {
            n.id
            for n in graph.nodes
            if n.category is OpCategory.TENSOR
            and n.op in self.ops
            and not graph.in_edges(n.id)
            and not n.params.get("weights")
        }
        nodes = [
            self._first_sum(n) if self._adds_nothing(graph, n, gone) else n
            for n in graph.nodes
            if n.id not in gone
        ]
        if not gone and nodes == list(graph.nodes):
            return graph
        return rebuild(graph, nodes=nodes, edges=[e for e in graph.edges if e.source not in gone])

    @staticmethod
    def _adds_nothing(graph: Graph, node: Node, gone: set[str]) -> bool:
        sources = [e.source for e in graph.in_edges(node.id)]
        others = [graph.node(s).op for s in sources if s in gone]
        if node.op.rstrip("_") != "add" or len(sources) != len(others) + 1:
            return False
        zero = node.params.get("args") == (0,) if not others else others[0] in ZEROS
        return zero and len(others) < 2

    @staticmethod
    def _first_sum(node: Node) -> Node:
        params = {k: v for k, v in node.params.items() if k != "args"}
        params[FROM_ZERO] = True
        return dataclasses.replace(node, category=OpCategory.MERGE, params=params)


class RemoveZeroSums:
    """Bypass the sums that add nothing (:data:`FROM_ZERO`), but for those in the first of several
    copies: in the next one the same sum adds what the first made."""

    name = "remove-zero-sums"

    def apply(self, graph: Graph) -> Graph:
        needed: set[str] = set()
        for r in graph.repeats:
            first, second = (graph.nodes_under(g) for g in r.groups[:2])
            if [n.op for n in first] == [n.op for n in second]:
                needed |= {
                    n.id
                    for n, twin in zip(first, second, strict=True)
                    if len(graph.in_edges(twin.id)) > 1
                }
        resolve: dict[str, Edge] = {}
        for n in graph.nodes:  # execution order: a chain resolves front to back
            edge = _single_data_input(graph, n)
            if n.params.get(FROM_ZERO) and edge is not None and n.id not in needed:
                resolve[n.id] = self._bypass(resolve, edge)
        if not resolve:
            return graph
        return rebuild(
            graph,
            nodes=[n for n in graph.nodes if n.id not in resolve],
            edges=[self._bypass(resolve, e) for e in graph.edges if e.target not in resolve],
        )

    @staticmethod
    def _bypass(resolve: dict[str, Edge], edge: Edge) -> Edge:
        if edge.source not in resolve:
            return edge
        before = resolve[edge.source]
        return dataclasses.replace(
            before,
            target=edge.target,
            target_port=edge.target_port,
            through=(*before.through, *edge.through),
        )


def dead_ends(graph: Graph) -> set[str]:
    """Operations whose result nothing needs: a check (``if index == last``), a mask made and not
    used. Not modules or others that apply weights, nor losses, which are an end; and none at all
    if the figure has no outputs, because the model returned something unknown."""
    if not any(n.is_output for n in graph.nodes):
        return set()
    dead: set[str] = set()
    for n in reversed(graph.nodes):
        read = any(e.target not in dead and e.target != n.id for e in graph.out_edges(n.id))
        end = n.category in (OpCategory.IO, OpCategory.LOSS) or n.module
        weighs = n.params.get("weights") and graph.in_edges(n.id)
        if not (read or end or weighs):
            dead.add(n.id)
    return dead


class RemoveDeadEnds:
    """Drop the operations whose result nothing needs (:func:`dead_ends`)."""

    name = "remove-dead-ends"

    def apply(self, graph: Graph) -> Graph:
        gone = dead_ends(graph)
        if not gone:
            return graph
        edges = [e for e in graph.edges if e.source not in gone and e.target not in gone]
        return rebuild(graph, nodes=[n for n in graph.nodes if n.id not in gone], edges=edges)


class PruneEmptyGroups:
    """Remove groups that contain no nodes and no non-empty sub-groups."""

    name = "prune-empty-groups"

    def apply(self, graph: Graph) -> Graph:
        occupied = {n.group for n in graph.nodes}
        keep = set()
        for g in graph.groups:
            if g.id in occupied:
                keep.add(g.id)
                keep.update(a.id for a in graph.ancestors(g.id))
        keep.add(graph.root.id)
        if len(keep) == len(graph.groups):
            return graph
        return rebuild(graph, groups=[g for g in graph.groups if g.id in keep])
