"""Is a figure with a loop folded ×N true? Compares it with the graph before the fold, pass by
pass, and with the figure that draws every copy. Shares no code with what folds."""

from __future__ import annotations

import re
from collections import defaultdict
from itertools import pairwise

from tensorgami.ir import Graph, Group, Node, RepeatKind
from tensorgami.layout.labels import Labeler
from tensorgami.transforms import FoldLoops, pipeline_for, simplify
from tensorgami.vocabulary import EdgeKind, OpCategory

Reads = list[tuple]  # what a box reads, input by input: (where, which box, output, what kind, …)


def check_loops(traced: Graph) -> list[Group]:
    """Folds the loops of a network one by one, and checks each. Returns their frames, also for a
    layer that is called again and again, which needs none in the figure."""
    found = []
    graph = traced
    for transform in pipeline_for("layers").transforms:
        if isinstance(transform, FoldLoops):
            for before, after in pairwise([graph, *transform.steps(graph)]):
                found.append(_check(before, after))
        graph = transform.apply(graph)
    return found


def check_copies(traced: Graph) -> None:
    """Drawn in full, every copy of a layer or module in a frame is one box as well, and says the
    same. (Or more: an activation joins the last copy, if only that hands on nothing else.)"""
    shown, full = simplify(traced), simplify(traced, fold_layers=False, fold_time=False)
    says = {box.id: _says(box) for box in full.nodes}
    joins = {OpCategory.ACTIVATION, OpCategory.REGULARIZATION}
    for box in shown.nodes:
        for copy in _copies(shown, box) if box.module and box.category not in joins else ():
            assert copy in says, f"{copy} has no box, and {box.id} has one"
            assert says[copy].startswith(_says(box)), f"{copy}: {says[copy]}, not {_says(box)}"


def _copies(shown: Graph, box: Node) -> list[str]:
    """What a box stands for, in every pass of every frame around it, or of the closest."""
    closed, name = box.id.startswith("<"), box.id.strip("<>")
    for frame in (shown.group(box.group), *shown.ancestors(box.group)):
        first, *_ = frame.folded or ((),)
        if name in first:
            names = [ids[first.index(name)] for ids in frame.folded]
            return [f"<{name}>" if closed else name for name in names]
    return [box.id]


def _says(box: Node) -> str:
    """Its two lines, but for the numbers, and how often it runs."""
    text = Labeler().describe(box)
    steps = [step for step in text.detail.split(", ") if not step.endswith(" steps")]
    return re.sub(r"\d+", "#", f"{text.label}, {', '.join(steps)}")


def _frame(before: Graph, after: Graph) -> Group:
    """What stands for several passes after one more loop is folded."""
    known = {x.id: x.count for x in (*before.groups, *before.nodes)}
    (new,) = [x for x in (*after.groups, *after.nodes) if x.count > known.get(x.id, 1)]
    if isinstance(new, Group):
        return new
    calls = [n.id for n in before.nodes if n.module == new.module and not after.has_node(n.id)]
    folded = tuple((n,) for n in (new.id, *calls))
    return Group(new.id, new.op, new.group, count=new.count, repeat=RepeatKind.TIME, folded=folded)


def _check(before: Graph, after: Graph) -> Group:
    block = _frame(before, after)
    name = f"{block.id} ×{block.count} ({block.repeat})"
    passes = [[i for i in ids if before.has_node(i)] for ids in block.folded]
    at = {n: (k, place) for k, ids in enumerate(passes) for place, n in enumerate(ids)}
    assert len(passes) == block.count and len({len(ids) for ids in passes}) == 1, name
    assert len(at) == sum(map(len, passes)), f"{name}: a box in two passes"
    for twins in zip(*passes, strict=True):
        assert len({_what(before.node(n)) for n in twins}) == 1, f"{name}: {twins} differ"
    collected = _check_outside(before, after, passes, at, name)
    _check_parts(before, passes, at, name)

    # every later pass reads the same: its own boxes, those of the pass before, or the outside
    first, second, *others = [[_reads(before, n, at, name) for n in ids] for ids in passes]
    for reads in zip(second, *others, strict=True):
        assert all(_alike(reads[0], other) for other in reads), f"{name}: passes wired differently"
    handed: dict[tuple, dict[int, object]] = defaultdict(dict)  # → {reader: its start}
    always: set[tuple] = set()  # what a pass reads from outside, and all others as well
    for place, (start, later) in enumerate(zip(first, second, strict=True)):
        starts = _starts(start, later, f"{name}: box {place}")
        for read, begin in starts:
            handed[read[1:3]][place] = begin
        begun = [begin for _, begin in starts]
        always.update(read for read in start if read[0] == "outside" and read not in begun)

    if block.repeat is RepeatKind.PARALLEL:
        assert not handed, f"{name}: one reads another"
        return block
    same = all(_same_weights(before, twins) for twins in zip(*passes, strict=True))
    assert handed and same == (block.repeat is RepeatKind.TIME), f"{name}: another kind of loop"

    # what goes from pass to pass has an arrow, or goes in at the start and comes out at the end
    place = {n: i for i, n in enumerate(passes[0])}
    arrows = {
        (place[e.source], place[e.target])
        for e in after.edges
        if e.kind is EdgeKind.STATE and e.source in place and e.target in place
    }
    begins = {tensor: set(readers.values()) for tensor, readers in handed.items()}
    for (source, port), readers in handed.items():
        if all((source, reader) in arrows for reader in readers):
            continue
        assert not collected, f"{name}: as if only the last result of {source} was used"
        (begin, *more) = begins.pop((source, port))
        assert begin and not more, f"{name}: {source} starts in more than one way"
        assert all(begin not in other for other in begins.values()), f"{name}: one start for two"
        assert begin not in always, f"{name}: as if {source} took the place of {begin[1]} for all"
        begins[source, port] = {begin}
        out = before.out_edges(passes[-1][source])
        leaves = any(e.target not in at and e.source_port == port for e in out)
        assert leaves, f"{name}: nothing shows that {source} goes on to the next pass"
    return block


def _check_outside(
    before: Graph, after: Graph, passes: list[list[str]], at: dict[str, tuple], name: str
) -> bool:
    """The results of all passes go to the same kinds of boxes, and what takes any of the first
    takes the same of the last. One box may add them up in place of many: whatever it adds, it
    adds once, and none of the many came before the first result or after the last. Returns: does
    one box take the results of all?"""
    collected = False
    for twins in zip(*passes, strict=True):
        *earlier, last = (
            {
                (e.source_port, before.node(e.target).op)
                for e in before.out_edges(n)
                if e.target not in at
            }
            for n in twins
        )
        assert all(boxes == earlier[0] <= last for boxes in earlier), f"{name}: {twins} feed others"
        collected = collected or any(op != "output" for _, op in earlier[0])
    gone = {n.id for n in before.nodes} - {n.id for n in after.nodes} - at.keys()
    needed = {n.id for n in before.nodes if n.is_output}
    for n in reversed(before.nodes):
        if not needed.isdisjoint(e.target for e in before.out_edges(n.id)):
            needed.add(n.id)
    taken: dict[str, list[set]] = defaultdict(lambda: [set() for _ in passes])
    for n, (k, place) in at.items():
        for e in before.out_edges(n):
            box = e.target
            while box in gone & needed:  # another one stands for it
                box = before.out_edges(box)[0].target
            if box in needed - at.keys() and not before.node(box).is_output:
                taken[box][k].add((place, e.source_port))
    for box, (first, *_, last) in taken.items():
        assert not first or first == last, f"{name}: {box} takes more of the last pass"
    sums = [n for n in gone if before.node(n).op.rstrip("_") in ("add", "mul", "cat")]
    added = [
        (e.source, e.source_port)
        for n in sums
        for e in before.in_edges(n)
        if e.source not in at and e.source not in gone
    ]
    assert len(set(added)) == len(added), f"{name}: {added} is added more than once"
    for n in sums:
        first = not any(e.source in gone for e in before.in_edges(n))
        for box in [n] * first + [e.target for e in before.out_edges(n) if e.target not in gone]:
            takes = any(e.source in at for e in before.in_edges(box))
            assert takes, f"{name}: {box} has nothing to do with the loop"
    return collected


def _check_parts(before: Graph, passes: list[list[str]], at: dict[str, tuple], name: str) -> None:
    """Of a tensor from outside, all passes take the same, or each takes a part of its own."""
    for twins in zip(*passes, strict=True):
        inputs = [before.in_edges(n) for n in twins]
        for slot in zip(*inputs) if len({len(edges) for edges in inputs}) == 1 else ():  # noqa: B905
            if not any(e.source in at for e in slot):
                parts = {(e.source, e.source_port, e.through) for e in slot}
                assert len(parts) in (1, len(passes)), f"{name}: some of {twins} share a part"


def _starts(first: Reads, later: Reads, name: str) -> list[tuple[tuple, object]]:
    """The inputs of a box that read the pass before, each with what the first pass reads there:
    something from outside, or None (from zero, which is not drawn)."""
    fed = [read for read in later if read[0] == "before"]
    if len(first) == len(later):
        for start, read in zip(first, later, strict=True):
            begins = read in fed and start[0] == "outside"
            assert begins or _alike([start], [read]), f"{name}: {start}"
        return [(read, start) for start, read in zip(first, later, strict=True) if read in fed]
    rest = iter(later)
    assert all(
        any(_alike([read], [other]) for other in rest) or read[0] == "outside" for read in first
    ), f"{name} differs"
    assert len(first) >= len(later) - len(fed), f"{name} lacks an input"
    return [(read, None) for read in fed]


def _alike(reads: Reads, others: Reads) -> bool:
    """The same, though each pass may take a slice, or an output, of its own from outside."""
    return [read[:4] for read in reads] == [read[:4] for read in others]


def _what(node: Node) -> tuple:
    named = re.sub(r"\d+", "#", node.module)
    return node.op, node.category, named, len(node.output_shapes)


def _reads(graph: Graph, node_id: str, at: dict[str, tuple[int, int]], name: str) -> Reads:
    mine, _ = at[node_id]
    reads: Reads = []
    for e in graph.in_edges(node_id):
        k, place = at.get(e.source, (None, 0))
        assert k in (None, mine, mine - 1), f"{name}: pass {mine} reads pass {k}"
        if k is None:
            reads.append(("outside", e.source, None, e.kind, e.source_port))
        else:
            reads.append(("pass" if k == mine else "before", place, e.source_port, e.kind))
    return reads


def _same_weights(graph: Graph, twins: tuple[str, ...]) -> bool:
    nodes = [graph.node(n) for n in twins]
    return len({(n.module, str(n.params.get("weights"))) for n in nodes}) == 1
