"""Encoder–decoder models with nested skips (U-Net, pix2pix) folded into a U (step 11b).

A U-Net's skips nest: the skip of encoder level 1 ends at the last merge, the skip of level 2
at the one before, and so on. Drawn along one line, the model is as long as all its layers;
folded, each level is one row (encoder on the left, decoder on the right, the skip a short
arrow across the middle) and the bottleneck sits in a row below, so the figure is about as
wide as one level.
"""

from __future__ import annotations

import dataclasses
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from itertools import pairwise

from tensorgami.ir import U_LEVEL, U_SIDE, USHAPE, Edge, Graph, Group, Node
from tensorgami.transforms.base import data_inputs, rebuild
from tensorgami.transforms.cleanup import PruneEmptyGroups
from tensorgami.vocabulary import EdgeKind, OpCategory


@dataclasses.dataclass(frozen=True)
class _Skip:
    """A tensor that goes on through other layers and meets what they made of it. On its own
    way there may be layers, too: a crop, a convolution."""

    fork: str  # the layer it leaves the encoder from
    source: str  # the last layer on its own way: the fork itself, if it has none
    merge: str
    at: tuple[int, int, int]  # where these three stand in the model


class FoldUShape:
    """Find at least ``min_levels`` skip connections nested inside each other (an encoder
    tensor reaching the merge of its decoder level) and move the encoder–decoder — every node
    of the group holding the outermost skip — into one group of type ``USHAPE``, each marked
    with its level and side (``U_LEVEL``, ``U_SIDE``): the layers before the outermost skip
    open the top encoder row, those after its merge close the top decoder row (U-Net's first
    convolutions and its 1 × 1 output layer).

    The modules inside lose their frames: the U shows the levels instead. Two kinds keep them:
    a block folded ×N, whose frame says so, and a module that is more than a chain of layers (a
    residual block). What is computed once and read on several levels, such as the time step of
    a diffusion model, stays outside, before the U.

    Residual networks (skips one after another, not nested) are untouched, and so are dense
    blocks, where every layer feeds all later ones.
    """

    name = "fold-u-shape"

    def __init__(self, min_levels: int = 3, max_levels: int | None = None) -> None:
        """``max_levels``: draw at most this many levels; a deeper U keeps its first
        ``max_levels - 1`` levels and the innermost one, bridged across the gap (the layout
        marks it with ⋮)."""
        self.min_levels = min_levels
        self.max_levels = max_levels

    def apply(self, graph: Graph) -> Graph:
        if any(g.type_name == USHAPE for g in graph.groups):
            return graph  # the graph of a figure
        index = {n.id: i for i, n in enumerate(graph.nodes)}
        skips = _nested_skips(graph, index)
        if len(skips) < self.min_levels:
            return graph
        _, sources, merges = zip(*(skip.at for skip in skips), strict=True)
        home = _common_group(graph, skips[0].source, skips[0].merge)
        under = {n.id for n in graph.nodes_under(home)}
        region = [n for n in graph.nodes if n.id in under and n.category is not OpCategory.IO]
        gid = f"{USHAPE}:{home or 'model'}"
        place = {n.id: _place(index[n.id], sources, merges) for n in region}
        for node in _shared(graph, place, skips[0].fork):
            del place[node]
        blocks = _blocks(graph, home, place, {skip.merge for skip in skips})
        in_block = {n.id: g for g in blocks for n in graph.nodes_under(g)}
        for g in blocks:  # whole, on the level where it begins
            members = [n.id for n in graph.nodes_under(g) if n.id in place]
            place |= dict.fromkeys(members, place[members[0]])
        hidden = self._hidden(len(skips))
        nodes = []
        for n in graph.nodes:
            if n.id in place:
                level, side = place[n.id]
                if level in hidden:
                    continue
                params = {**n.params, U_LEVEL: level, U_SIDE: side}
                group = n.group if n.id in in_block else gid
                n = dataclasses.replace(n, group=group, params=params)
            nodes.append(n)
        gone = {n for n, (level, _) in place.items() if level in hidden}
        edges = [e for e in graph.edges if e.source not in gone and e.target not in gone]
        if hidden:
            edges += _bridges(graph, place, hidden, skips)
        groups = [dataclasses.replace(g, parent=gid) if g.id in blocks else g for g in graph.groups]
        groups.append(Group(gid, USHAPE, parent=home))
        parent = {g.id: g.parent for g in groups}  # of copies, only some may have kept their frame
        repeats = [r for r in graph.repeats if len({parent[g] for g in r.groups}) == 1]
        graph = rebuild(graph, nodes=nodes, edges=edges, groups=groups, repeats=repeats)
        return PruneEmptyGroups().apply(graph)

    def _hidden(self, levels: int) -> set[int]:
        """The middle levels left out when the U is deeper than ``max_levels``."""
        if self.max_levels is None or levels <= self.max_levels:
            return set()
        return set(range(self.max_levels - 1, levels - 1))


def _bridges(graph: Graph, place: dict, hidden: set[int], skips: list[_Skip]) -> list[Edge]:
    """Across the hidden levels: the encoder hands on to the innermost level, which hands
    back up to the merge of the last level shown above the gap."""
    above, below = min(hidden) - 1, max(hidden) + 1
    order = {n.id: i for i, n in enumerate(graph.nodes)}

    def side(level: int, name: str) -> list[str]:
        return sorted((n for n, p in place.items() if p == (level, name)), key=order.get)

    down = Edge(skips[above].fork, side(below, "enc")[0])
    up = Edge(side(below, "dec")[-1], skips[above].merge)
    return [down, up]


def _nested_skips(graph: Graph, index: dict[str, int]) -> list[_Skip]:
    """The longest run of skips (source → merge) nested inside each other, outermost first:
    each leaves the encoder after the one before, and its merge leads back to that one's (the
    decoder). The shortcut of a block inside the U is no level."""
    leads = _descendants(graph, index)
    skips = _skips(graph, index, leads)
    while True:
        run = _longest_run(skips, leads)
        home = _common_group(graph, run[0].source, run[0].merge) if run else ""
        shortcuts = [skip for skip in run if _is_shortcut(graph, home, skip)]
        if not shortcuts:
            return run
        skips = [skip for skip in skips if skip not in shortcuts]


def _skips(graph: Graph, index: dict[str, int], leads: list[int]) -> list[_Skip]:
    """The skips that may be levels, in the order of their sources. They leave a layer (not a
    graph input) and stay inside one model. One that ends inside a block folded ×N is a
    residual of that block, not a level, and a layer that skips to three merges or more belongs
    to a dense block."""
    skips = {}
    for e in graph.edges:
        merge, source = graph.node(e.target), graph.node(e.source)
        if e.kind is not EdgeKind.DATA or merge.category is not OpCategory.MERGE:
            continue
        if source.is_input or _model(source.id) != _model(merge.id):
            continue
        if any(g.count > 1 for g in (graph.group(merge.group), *graph.ancestors(merge.group))):
            continue
        fork = _own_way(graph, source.id)[-1]
        at = index[fork], index[source.id], index[merge.id]
        others = {index[i.source] for i in data_inputs(graph, merge.id)} - {at[1]}
        if at[2] - at[1] >= 3 and any(leads[at[0]] >> other & 1 for other in others):
            skips[at] = _Skip(fork, source.id, merge.id, at)
    merges = Counter(skip.fork for skip in skips.values())
    return sorted((s for s in skips.values() if merges[s.fork] < 3), key=lambda s: s.at[1:])


def _own_way(graph: Graph, source: str) -> list[str]:
    """From the last layer of a skip back to where it forks: the layers that only it uses."""
    way = [source]
    while len({e.target for e in graph.out_edges(way[-1])}) == 1:
        inputs = {e.source for e in data_inputs(graph, way[-1])}
        if len(inputs) != 1 or graph.node(*inputs).is_input:
            break
        way += inputs
    return way


def _longest_run(skips: list[_Skip], leads: list[int]) -> list[_Skip]:
    """The longest run of skips nested inside each other, along one encoder path and one
    decoder path."""
    best = [1] * len(skips)
    previous = [-1] * len(skips)
    for j, inner in enumerate(skips):
        fork, source, merge = inner.at
        for i, outer in enumerate(skips[:j]):
            fork_before, source_before, merge_after = outer.at
            nested = source_before < source and merge < merge_after
            nested = nested and leads[fork_before] >> fork & 1 and leads[merge] >> merge_after & 1
            if nested and best[i] + 1 > best[j]:
                best[j], previous[j] = best[i] + 1, i
    run = []
    j = max(range(len(skips)), key=lambda k: best[k], default=-1)
    while j >= 0:
        run.append(skips[j])
        j = previous[j]
    return run[::-1]


def _is_shortcut(graph: Graph, home: str, skip: _Skip) -> bool:
    """Is a skip only the shortcut of a block inside the U, such as a residual block in the
    bottleneck? That block reads the forking tensor itself, and one way around the skip keeps
    its size, while a level of a U comes back from a smaller one."""
    block = graph.node(skip.merge).group
    inside = {n.id for n in graph.nodes_under(block)}
    own = {*_own_way(graph, skip.source), skip.merge}
    around = {e.target for e in graph.out_edges(skip.fork)} - own
    if block == home or not inside & {skip.fork, *around}:
        return False
    size = _size(graph.node(skip.fork))
    seen, ahead = set(), sorted(around)
    while ahead:
        node = ahead.pop()
        if node == skip.merge:
            return True
        if node not in seen and size and (_size(graph.node(node)) or 0) >= size:
            ahead += [e.target for e in graph.out_edges(node)]
        seen.add(node)
    return False


def _size(node: Node) -> int | None:
    """The size of a layer's output, channels aside; None if unknown."""
    if not node.output_shapes or None in node.output_shapes[0]:
        return None
    return math.prod(node.output_shapes[0][2:] or node.output_shapes[0][1:])


def _descendants(graph: Graph, index: dict[str, int]) -> list[int]:
    """For each node, all that it leads to (and itself), as bits numbered by position."""
    after = defaultdict(list)
    for e in graph.edges:
        if index[e.source] < index[e.target]:
            after[index[e.source]].append(index[e.target])
    leads = [0] * len(index)
    for i in reversed(range(len(index))):
        leads[i] = 1 << i
        for j in after[i]:
            leads[i] |= leads[j]
    return leads


def _shared(graph: Graph, place: dict[str, tuple[int, str]], outermost: str) -> set[str]:
    """What is read on several levels of the U but does not come from its encoder, with all
    that leads there: the time step of a diffusion model and its embedding."""
    index = {n.id: i for i, n in enumerate(graph.nodes)}
    encoder = _descendants(graph, index)[index[outermost]]
    readers = defaultdict(set)
    for e in graph.edges:
        if e.target in place:
            readers[e.source].add(e.target)
    shared: set[str] = set()
    for node in sorted(place, key=index.get, reverse=True):
        if encoder >> index[node] & 1:
            continue
        levels = {place[r][0] for r in readers[node]}
        if len(levels) > 1 or readers[node] & shared:
            shared.add(node)
    for g in graph.groups:  # a block folded ×N stays in one piece
        inside = {n.id for n in graph.nodes_under(g.id)}
        if g.count > 1 and not inside <= shared:
            shared -= inside
    return shared


def _blocks(graph: Graph, home: str, place: dict, merges: set[str]) -> list[str]:
    """The modules below ``home`` that keep their frame (the outermost, where they nest): those
    folded ×N, and those that lie on one level and are more than a chain of layers. One that
    holds the merge of its level is no unit: the skip ends inside it."""
    found: list[str] = []
    for g in graph.descendants(home):  # a group comes before those inside it
        if any(a.id in found for a in graph.ancestors(g.id)):
            continue
        nodes = {n.id for n in graph.nodes_under(g.id)}
        whole = nodes <= place.keys() and len({place[n] for n in nodes}) == 1
        apart = whole and not nodes & merges and not _is_chain(graph, g.id, place)
        if apart or (g.count > 1 and nodes & place.keys()):
            found.append(g.id)
    return found


def _is_chain(graph: Graph, group_id: str, place: dict) -> bool:
    """Do the layers and modules directly inside a group just follow one another? Not in a
    residual block: what enters at its first layer is read again further on."""
    holder = {n.id: n.id for n in graph.members(group_id)}  # node → the layer or module it is in
    for child in graph.children(group_id):
        holder |= {n.id: child.id for n in graph.nodes_under(child.id)}
    order = list(dict.fromkeys(holder[n.id] for n in graph.nodes_under(group_id)))
    links, entering = set(), []
    for e in graph.edges:
        a, b = holder.get(e.source), holder.get(e.target)
        if a and b and a != b:
            links.add((a, b))
        elif b and not a:
            entering.append(((e.source, e.source_port), b))
    if links != set(pairwise(order)):
        return False
    opening = [tensor for tensor, item in entering if item == order[0]]
    main = next((t for t in opening if t[0] in place), opening[0] if opening else None)
    return all(item == order[0] for tensor, item in entering if tensor == main)


def _model(node_id: str) -> str:
    """The model a node belongs to in a figure of several models (ids ``model/n3``)."""
    return node_id.partition("/")[0] if "/" in node_id else ""


def _common_group(graph: Graph, a: str, b: str) -> str:
    def chain(node_id: str) -> list[str]:
        gid = graph.node(node_id).group
        return [gid, *(g.id for g in graph.ancestors(gid))]

    other = set(chain(b))
    return next(gid for gid in chain(a) if gid in other)


def _place(i: int, sources: Sequence[int], merges: Sequence[int]) -> tuple[int, str]:
    """Level and side of the node at position ``i``: encoder level k runs up to its skip's
    source (level 0 from the start), decoder level k from its merge (level 0 to the end);
    between the innermost pair is the bottleneck."""
    for k, source in enumerate(sources):
        if i <= source:
            return k, "enc"
    if i < merges[-1]:
        return len(sources), "bottom"
    for k in range(len(merges) - 1, -1, -1):
        if k == 0 or i < merges[k - 1]:
            return k, "dec"
    return 0, "dec"
