"""Which box of a figure shows which activation (roadmap step 14d).

:func:`resolve` finds, for each box of a drawn graph, the summary of what it outputs, among
those captured while the model ran (an :class:`ActivationStore` per model):

* a box that stands for one operation keeps its traced id; it shows the output of the last
  operation folded into it (a convolution with its ReLU shows the maps after the ReLU);
* a box of arithmetic (``x / √mean(x²)``) shows what its last operation puts out;
* a collapsed module (``<encoder>``) shows that module call's output;
* inside a block folded ×N, pass *k* shows the *k*-th copy's output (``layers.1``, or the
  second call of a recurrent cell); of copies side by side (experts), the first one's shows;
* an unrolled recurrence's per-step input x_t shows the slice that feeds that step's cell;
* with several models, ids carry the model's name.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from tensorgami.activations import Activation
from tensorgami.ir.model import ROLE, RUN, Graph, Group, Node, RepeatKind
from tensorgami.vocabulary import EdgeKind


@dataclass
class ActivationStore:
    """The summaries captured while one model ran: by traced node id (its first output) and
    by module call (group id: ``"encoder"``, ``"cell#2"``; ``""``: the whole model)."""

    graph: Graph
    nodes: dict[str, Activation] = field(default_factory=dict)
    groups: dict[str, Activation] = field(default_factory=dict)


def played(graph: Graph, node: Node) -> Group | None:
    """The block around a box that runs N times, one pass after another (the outermost, if there
    are several). Copies side by side run once, together."""
    around = [graph.group(node.group), *graph.ancestors(node.group)]
    again = [g for g in around if g.count > 1 and g.repeat is not RepeatKind.PARALLEL]
    return again[-1] if again else None


def resolve(
    stores: Mapping[str, ActivationStore], shown: Graph
) -> dict[str, tuple[Activation, ...]]:
    """For each box of the drawn graph ``shown``, what it outputs, once per pass (one, or N
    inside a block folded ×N). ``stores``: by model name, ``""`` for a single model."""
    resolver = _Resolver(stores, shown)
    out: dict[str, tuple[Activation, ...]] = {}
    for node in shown.nodes:
        found = resolver.activations(node.id)
        if found:
            out[node.id] = found
    return out


class _Resolver:
    def __init__(self, stores: Mapping[str, ActivationStore], shown: Graph) -> None:
        self.stores, self.shown = stores, shown
        #: model name → the trace ids drawn as boxes, in any pass
        self.drawn: dict[str, set[str]] = {}
        for node in shown.nodes:
            for one in (node.id, *node.params.get(RUN, ())):
                for node_id in self._passes(node, one):
                    if (local := self._local(node_id)) is not None:
                        self.drawn.setdefault(local[0], set()).add(local[1])

    def _local(self, node_id: str) -> tuple[str, str] | None:
        """(model name, the id in that model's trace) of a box."""
        if "" in self.stores:
            return "", node_id
        if node_id.startswith("<") and node_id.endswith(">"):
            name, _, rest = node_id[1:-1].partition(".")
            return name, f"<{rest}>"
        name, slash, rest = node_id.partition("/")
        return (name, rest) if slash else None

    def activations(self, node_id: str) -> tuple[Activation, ...]:
        node = self.shown.node(node_id)
        role = node.params.get(ROLE)
        if role in ("in", "out"):
            return self._step(node_id, role)
        found = [self._output(other) for other in self._passes(node, node_id)]
        if any(a is None for a in found):
            found = [found[0]] * len(found)
        return tuple(a for a in found if a is not None)

    def _passes(self, node: Node, name: str) -> list[str]:
        """An operation in a box, or the whole box, by ``name``, and what stands in its place in
        each later pass of the block around it."""
        block = played(self.shown, node)
        if block is not None and block.folded:
            first = block.folded[0]
            if name in first:
                return [ids[first.index(name)] for ids in block.folded]
            if name[1:-1] in first:  # a module drawn as one box since
                return [f"<{ids[first.index(name[1:-1])]}>" for ids in block.folded]
        return [name]

    def _output(self, node_id: str) -> Activation | None:
        """What a box of the trace, or a module drawn as one (``<encoder>``), puts out."""
        local = self._local(node_id)
        if local is None or local[0] not in self.stores:
            return None
        name, lid = local
        store = self.stores[name]
        if lid.startswith("<") and lid.endswith(">"):
            return store.groups.get(lid[1:-1])
        if lid not in {n.id for n in store.graph.nodes}:
            return None
        return store.nodes.get(_follow(store.graph, lid, self.drawn.get(name, set())))

    def _step(self, node_id: str, role: str) -> tuple[Activation, ...]:
        """A step's input x_t (or output h_t) in an unrolled recurrence: what feeds the cell
        call of that step from outside, with x_t's shape (what that call produces)."""
        if role == "out":
            (edge,) = self.shown.in_edges(node_id)[:1] or (None,)
            return self.activations(edge.source) if edge is not None else ()
        pill = self.shown.node(node_id)
        for edge in self.shown.out_edges(node_id):
            local = self._local(edge.target)
            if local is None or local[0] not in self.stores or not local[1].startswith("<"):
                continue
            store, gid = self.stores[local[0]], local[1][1:-1]
            inside = {n.id for n in store.graph.nodes_under(gid)}
            for n in store.graph.nodes_under(gid):
                for e in store.graph.in_edges(n.id):
                    source = store.graph.node(e.source)
                    if e.source not in inside and source.output_shapes[:1] == pill.output_shapes:
                        found = store.nodes.get(e.source)
                        if found is not None:
                            return (found,)
        return ()


def _follow(trace: Graph, node_id: str, shown: set[str]) -> str:
    """The operation whose output a box shows: the box's own, or the last of the operations
    of the same shape folded into it (the ReLU after a convolution, an eval-mode dropout)."""
    current = trace.node(node_id)
    while True:
        outs = [e for e in trace.out_edges(current.id) if e.kind is EdgeKind.DATA]
        if len(outs) != 1:
            return current.id
        following = trace.node(outs[0].target)
        ins = [e for e in trace.in_edges(following.id) if e.kind is EdgeKind.DATA]
        if (
            following.id in shown
            or following.is_output
            or following.group != current.group
            or following.output_shapes[:1] != current.output_shapes[:1]
            or len(ins) != 1
        ):
            return current.id
        current = following
