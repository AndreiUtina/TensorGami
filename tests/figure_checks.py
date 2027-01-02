"""Is a figure true to the network, though it hides the bookkeeping? Compares its boxes and wires
with the whole trace, and shares no code with what simplifies one into the other."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from tensorgami.ir import RUN, Edge, Graph, Node, NumberType
from tensorgami.layout.labels import Labeler
from tensorgami.vocabulary import OpCategory as C

#: These only arrange numbers, or pick some
ARRANGING = frozenset(
    """view reshape contiguous permute transpose t T mT H mH unsqueeze squeeze expand expand_as
    broadcast_to broadcast_tensors clone detach view_as reshape_as getitem masked_select data
    movedim swapaxes swapdims Identity atleast_1d atleast_2d atleast_3d cpu cuda pin_memory
    requires_grad positive resolve_conj resolve_neg""".split()
)
#: These write the same numbers as another type, if that can hold them
CONVERTING = frozenset("to type type_as float double half bfloat16 int long short bool".split())
#: What these choose from comes first, then the index or the mask,
CHOOSING = frozenset(
    """getitem masked_select index_select gather take take_along_dim masked_fill
    repeat_interleave""".split()
)
#: then in these what goes there; and these take nothing else
FILLING = frozenset(
    """scatter scatter_add scatter_reduce index_add index_reduce index_copy index_put setitem
    masked_scatter""".split()
)
COUNTING = frozenset({"nonzero", "argwhere", "one_hot", "embedding", "bincount"})
LAYERS = frozenset(
    {C.CONV, C.LINEAR, C.NORM, C.ATTENTION, C.RECURRENT, C.EMBEDDING, C.RESAMPLE, C.LOSS}
)
WHOLE = {NumberType.INT, NumberType.BOOL}
_COUNT = re.compile(r"(\d+) operations")

Tensor = tuple[str, int]  # an operation of the trace, and which of its outputs


def check_figure(trace: Graph, shown: Graph) -> None:
    """``shown``: what the layer level makes of the ``trace`` before it folds copies."""
    fixed, idle = _constants(trace), _dead_ends(trace)
    owner: dict[str, str] = {}  # operation → the box that stands for it
    for box in shown.nodes:
        for n in _holds(trace, box):
            assert owner.setdefault(n, box.id) == box.id, f"{n} is in two boxes"
    closed = {n for n, box in owner.items() if box.startswith("<")}
    alive = {n: box for n, box in owner.items() if n not in closed & idle}
    owner = {n: box for n, box in alive.items() if n not in closed & fixed}
    _check_wires(shown, _reads(trace, owner, fixed), _reads(trace, alive))
    _check_hidden(trace, shown, owner, fixed, idle)
    _check_sums(trace, shown, owner)


def _holds(trace: Graph, box: Node) -> list[str]:
    """The operations that a box stands for, but for those that its second line names."""
    if box.id.startswith("<"):  # a closed module
        return [n.id for n in trace.nodes_under(box.id[1:-1])]
    if box.op == "index_add" and trace.node(box.id).op == "setitem":  # out[rows] += x
        total = trace.in_edges(box.id)[-1].source
        rows = [e.source for e in trace.in_edges(total) if trace.node(e.source).op in CHOOSING]
        return [box.id, total, rows[0]]
    return [*box.params.get(RUN, (box.id,))]


def _constants(trace: Graph) -> set[str]:
    """What is made of numbers alone: no input, noise or weight."""
    fixed: set[str] = set()
    for n in trace.nodes:
        weights, buffers = (n.params.get(key, ()) for key in ("weights", "buffers"))
        reads = len(weights) > len(buffers) or (buffers and not _whole(n))
        layer = n.module or n.op[:1].isupper()
        if not (reads or layer or n.category in (C.IO, C.STOCHASTIC)):
            if all(e.source in fixed for e in trace.in_edges(n.id)):
                fixed.add(n.id)
    return fixed


def _dead_ends(trace: Graph) -> set[str]:
    """What leads to no output, loss or layer."""
    idle: set[str] = set()
    for n in reversed(trace.nodes):
        reads = n.params.get("weights") and trace.in_edges(n.id)
        applies = reads and not _only_arranges(trace, n)
        ends = n.module or applies or n.category in (C.IO, C.LOSS)
        if not ends and all(e.target in idle for e in trace.out_edges(n.id)):
            idle.add(n.id)
    return idle


# --------------------------------------------------------------------------- wires


def _joined(trace: Graph, n: str) -> list[Edge]:
    """What comes in. ``cat`` makes nothing of a tensor without a number."""
    edges = trace.in_edges(n)
    full = [e for e in edges if trace.node(n).op != "cat" or 0 not in e.shape]
    return full or [*edges]


def _brings(trace: Graph, owner: dict[str, str]) -> dict[Tensor, set[Tensor]]:
    """What each tensor is made of: the closest ones that come out of a box."""
    found: dict[Tensor, set[Tensor]] = {}
    for n in trace.nodes:
        made = [_from_boxes(e, owner, found) for e in _joined(trace, n.id)]
        for port in range(max(len(n.output_shapes), 1)):
            alone = n.op == "broadcast_tensors"  # each of them stays what it is
            found[n.id, port] = made[port] if alone else set().union(*made)
    return found


def _from_boxes(e: Edge, owner: dict[str, str], brings: dict[Tensor, set[Tensor]]) -> set[Tensor]:
    tensor = e.source, e.source_port
    return {tensor} if e.source in owner else brings[tensor]


Reads = dict[str, dict[str, set[Tensor]]]  # box → the boxes that it reads, and which tensors


def _reads(trace: Graph, owner: dict[str, str], but: set[str] = frozenset()) -> Reads:
    brings = _brings(trace, owner)
    reads: Reads = defaultdict(lambda: defaultdict(set))
    for n, box in owner.items():
        for e in _joined(trace, n) if n not in but else ():
            for source, port in _from_boxes(e, owner, brings):
                if owner[source] != box:
                    reads[box][owner[source]].add((source, port))
    return reads


def _check_wires(shown: Graph, reads: Reads, may_read: Reads) -> None:
    """A wire leads from one box to another exactly if the network takes a tensor there, maybe past
    operations without a box. (It may also be a constant that a closed module makes: it is one in
    the first step of a recurrence, but not in the next.)"""
    for box in shown.nodes:
        wires: dict[str, set[int]] = defaultdict(set)
        for e in shown.in_edges(box.id):
            wires[e.source].add(e.source_port)
        needed, allowed = reads[box.id], may_read[box.id]
        name = f"{box.id} ({box.display_label})"
        assert needed.keys() <= wires.keys() <= allowed.keys(), (
            f"{name} is wired to {sorted(wires)}, and reads {sorted(needed)}"
        )
        for source, ports in wires.items():
            tensors = allowed[source]
            assert len(needed[source]) <= len(ports) <= len(tensors), (
                f"{name} reads {tensors} on {len(ports)} wires"
            )
            if not source.startswith("<"):  # the only results are those of its last operation
                assert tensors == {(source, port) for port in ports}, f"{name} reads {tensors}"


# --------------------------------------------------------------------------- what is hidden


def _check_hidden(
    trace: Graph, shown: Graph, owner: dict[str, str], fixed: set[str], idle: set[str]
) -> None:
    """Nothing vanishes without a reason."""
    used = _used(trace, owner)
    told: set[str] = set()
    for n in trace.nodes:
        if n.id in owner or n.id in fixed | idle:
            continue
        name = f"{n.id} ({n.display_label})"
        if _only_arranges(trace, n) or _adds_zero(trace, n) or _puts_zeros_around(trace, n):
            continue
        if _is_index(trace, n) or n.op.rstrip("_") in CONVERTING:
            if all(_chooses(trace, owner.get(e.target, ""), e) for e in used[n.id]):
                continue
        assert n.category not in LAYERS | {C.IO, C.STOCHASTIC}, f"{name} is hidden"
        told.add(n.id)
    _check_told(trace, shown, owner, told, fixed)


def _only_arranges(trace: Graph, n: Node) -> bool:
    op = n.op.rstrip("_")
    if op in CONVERTING:
        (e,) = trace.in_edges(n.id) or (None,)
        order = [NumberType.BOOL, NumberType.INT, NumberType.FLOAT, NumberType.COMPLEX]
        before = trace.node(e.source).type_of(e.source_port) if e else n.type_of(0)
        return order.index(before) <= order.index(n.type_of(0))
    if n.category is C.EMBEDDING:  # an entry of a table is data, unless it is a layer's weight
        readers = [
            (trace.node(e.target).op, trace.in_edges(e.target)[0]) for e in trace.out_edges(n.id)
        ]
        return all(op.startswith(("linear", "conv")) and e.source != n.id for op, e in readers)
    empty = len(trace.in_edges(n.id)) - len(_joined(trace, n.id))
    alone = n.params.get("operands") == (None,) * (1 + empty)  # ``cat([x])``
    return op in ARRANGING or op == "pad" or alone


def _used(trace: Graph, owner: dict[str, str]) -> dict[str, list[Edge]]:
    """Where the result of each operation comes into a box, or picks the weights of one: the last
    steps on all ways there."""
    ends = {*owner, *(n.id for n in trace.nodes if n.category is C.EMBEDDING)}
    found: dict[str, list[Edge]] = {}
    for n in reversed(trace.nodes):
        ways = ([e] if e.target in ends else found[e.target] for e in trace.out_edges(n.id))
        found[n.id] = list(dict.fromkeys(e for way in ways for e in way))
    return found


def _whole(n: Node) -> bool:
    return all(n.type_of(port) in WHOLE for port in range(len(n.output_shapes)))


def _adds_zero(trace: Graph, n: Node) -> bool:
    """``x + 0`` or ``x + torch.zeros(1)``, but not ``x + x``, which has one wire as well."""
    zeros = [e for e in trace.in_edges(n.id) if "zeros" in trace.node(e.source).op]
    return n.op.rstrip("_") == "add" and (n.params.get("args") == (0,) or len(zeros) == 1)


def _puts_zeros_around(trace: Graph, n: Node) -> bool:
    """``out[:, :8] = x`` where ``out`` holds nothing yet, and the code says where x goes."""
    edges = trace.in_edges(n.id)
    if n.op != "setitem" or len(edges) != 2 or "args" not in n.params or "value" in n.params:
        return False
    return re.search("zeros|empty", trace.node(edges[0].source).op) is not None


def _is_index(trace: Graph, n: Node) -> bool:
    """Does it work on whole numbers or masks alone? Some masks are written in decimals."""

    def mask(node: Node, port: int) -> bool:
        if node.type_of(port) in WHOLE:
            return True
        edges = trace.in_edges(node.id)
        known = ARRANGING | CONVERTING | {"masked_fill", "rsub", "mul", "sub"}
        made = node.op.rstrip("_") in known
        return made and bool(edges) and all(mask(trace.node(e.source), 0) for e in edges)

    return all(mask(trace.node(e.source), e.source_port) for e in trace.in_edges(n.id))


def _chooses(trace: Graph, box: str, e: Edge) -> bool:
    """Is it an index or a mask that comes here, and not data of whole numbers? (What a closed
    module does with it does not show.)"""
    reader, others = trace.node(e.target), trace.in_edges(e.target)
    op, first = reader.op.rstrip("_"), others[0] == e
    whole = trace.node(e.source).type_of(e.source_port) in WHOLE
    if reader.category is C.ATTENTION:
        return whole or not first
    if reader.module or reader.category is C.LOSS or box.startswith("<"):
        return whole
    if op in COUNTING or reader.category is C.EMBEDDING:
        return True
    if op == "where":
        return whole and first
    if whole and reader.type_of(0) not in WHOLE:
        return op in CHOOSING | FILLING
    middle = not first and (len(others) < 3 or others[-1] != e)
    return middle if op in FILLING else op in CHOOSING and not first


def _check_told(
    trace: Graph, shown: Graph, owner: dict[str, str], told: set[str], fixed: set[str]
) -> None:
    """Operations that change values, but have no box, are a part of the one before. This names
    them, or says how many it stands for, and all that leaves it has gone through the same."""
    brings = _brings(trace, owner)
    box_of = {n: {box} for n, box in owner.items()}
    box_of |= {n: {owner[source] for source, _ in brings[n, 0]} for n in told}
    last: dict[Tensor, set[Tensor]] = {}  # each tensor → what was made last of it, or of its parts
    leaves: dict[str, set[Tensor]] = defaultdict(set)  # box → the tensors that others read of it
    for n in trace.nodes:
        reads = [e for e in trace.in_edges(n.id) if e.source not in fixed]
        before = [last[e.source, e.source_port] for e in reads]
        for port in range(max(len(n.output_shapes), 1)):
            if n.id in box_of:
                last[n.id, port] = {(n.id, port)}
            else:  # it changes nothing, or is hidden
                alone = n.op == "broadcast_tensors"
                last[n.id, port] = before[port] if alone else set().union(*before)
        for made, port in set().union(*before) if n.id in owner else ():
            for box in box_of[made] - {owner[n.id]}:
                leaves[box].add((made, port))
    counts = {n.id: m[1] for n in shown.nodes if (m := _COUNT.search(_says(n)))}
    held = Counter(box for n, box in owner.items() if trace.node(n).category is not C.TENSOR)
    for n in map(trace.node, told):
        name = f"{n.id} ({n.display_label})"
        boxes = {owner[source] for source, _ in brings[n.id, 0]}
        if not boxes:  # a weight times another one: a part of what is made with it
            assert _next(trace, n.id) <= told, f"{name} is hidden"
            continue
        assert len(boxes) == 1, f"{name} is hidden between {boxes} and what comes next"
        (box,) = boxes
        held[box] += 1
        assert len(leaves[box]) <= 1, f"{leaves[box]} leave {box}, not only what {name} makes"
        if box in counts:
            continue
        params = shown.node(box).params
        folded = (*params.get("folded", ()), *([params["formula"]] if "formula" in params else ()))
        around = [trace.group(n.group), *trace.ancestors(n.group)]
        names = {n.op, n.display_label, *(g.display_label for g in around)}
        formula = any(isinstance(done, tuple) for done in folded)
        assert formula or not names.isdisjoint(folded), f"{box} tells of {folded}, not of {name}"
    for box, count in counts.items():
        assert int(count) == held[box], f"{box} stands for {held[box]} operations, not {count}"


def _says(box: Node) -> str:
    text = Labeler().describe(box)
    return f"{text.label}, {text.detail}"


def _next(trace: Graph, node_id: str) -> set[str]:
    """What reads a result, maybe rearranged."""
    readers = {trace.node(e.target) for e in trace.out_edges(node_id)}
    return {n.id for n in readers if not _only_arranges(trace, n)}.union(
        *(_next(trace, n.id) for n in readers if _only_arranges(trace, n))
    )


def _check_sums(trace: Graph, shown: Graph, owner: dict[str, str]) -> None:
    """A ``+`` of two tensors that come in is always drawn: it may end a residual connection."""
    brings = _brings(trace, owner)
    for box in shown.nodes:
        for n in box.params.get(RUN, ()) if box.op == "arithmetic" else ():
            if trace.node(n).op.rstrip("_") == "add":
                read = set().union(*(_from_boxes(e, owner, brings) for e in trace.in_edges(n)))
                outside = {tensor for tensor in read if owner[tensor[0]] != box.id}
                assert len(outside) < 2, f"{box.id} hides the sum {n} of {outside}"
