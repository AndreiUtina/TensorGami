"""Remove or fold operations that add no information at the layer level (survey R5)."""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from collections.abc import Container, Iterable, Mapping

from tensorgami.ir import (
    CAPTION,
    IDLE,
    KEPT,
    Edge,
    Graph,
    Node,
    NumberType,
    ParamValue,
)
from tensorgami.ir.formula import (
    AGAIN,
    CONSTANT,
    FORMULA,
    JOINED,
    OPERANDS,
    WRITES,
    Formula,
    X,
    formula_of,
    is_arithmetic,
    is_one_step,
    operands,
    weight_name,
)
from tensorgami.transforms.base import (
    FROM_ZERO,
    agreed,
    by_operand,
    frames_of,
    from_before,
    is_trained,
    numbers_in,
    passed,
    rebuild,
    slots_of,
    still_states,
    twins_in,
    ways,
)
from tensorgami.transforms.writes import index_of, taken
from tensorgami.vocabulary import EdgeKind, OpCategory


def _names(text: str) -> frozenset[str]:
    return frozenset(text.split())


#: They give back the numbers of a tensor in their order: in another shape, type or place
UNCHANGED = _names("""view view_as reshape reshape_as contiguous unsqueeze squeeze atleast_1d
                      atleast_2d atleast_3d expand expand_as broadcast_to broadcast_tensors to type
                      type_as float double half bfloat16 int long short char byte bool cfloat
                      cdouble chalf cpu cuda pin_memory clone detach data alias requires_grad
                      positive resolve_conj resolve_neg to_sparse to_sparse_coo to_sparse_csr
                      to_sparse_csc to_sparse_bsr to_sparse_bsc to_dense to_mkldnn coalesce
                      Identity""")
#: Pure data-layout operations: the tensor's values are unchanged, only its arrangement.
LAYOUT_OPS = UNCHANGED | _names("""permute transpose t T mT H mH movedim swapaxes swapdims getitem
                                   masked_select view_as_complex view_as_real""")
WHOLE = frozenset({NumberType.INT, NumberType.BOOL})
#: What a conversion does that cannot keep every number: 0.7 becomes 0, or 2 becomes true
CONVERSIONS = {NumberType.BOOL: "bool", NumberType.INT: "long", NumberType.FLOAT: "real"}
#: These take some of the entries of a tensor
PICKS = _names("getitem masked_select")
#: These read a table of the model at the places that come in
LOOKUPS = _names("getitem index_select gather take take_along_dim")
#: These take their data first, then their weights
LAYERS_AS_FUNCTIONS = _names("""linear conv1d conv2d conv3d conv_transpose1d conv_transpose2d
                                conv_transpose3d""")

#: Element-wise arithmetic with a constant (``0.5 * x``, ``x / scale``): folded at L2.
SCALAR_ARITHMETIC = _names("""mul div add sub neg pow true_divide floor_divide remainder sqrt
                              rsqrt abs square reciprocal clamp clip rsub rdiv rpow""")

#: Sources that only create placeholder values (zero initial states, outside constants).
CONSTANT_OPS = _names("""zeros ones full empty zeros_like ones_like full_like empty_like
                         new_zeros new_ones new_full new_empty new_tensor tensor as_tensor asarray
                         from_numpy frombuffer scalar_tensor arange range linspace logspace eye
                         tril_indices triu_indices fftfreq rfftfreq hann_window hamming_window
                         blackman_window bartlett_window kaiser_window constant""")
#: Nobody asks what is in an empty tensor
ZEROS = _names("""zeros zeros_like new_zeros empty empty_like new_empty empty_strided
                  empty_permuted new_empty_strided""")
ONES = _names("ones ones_like new_ones")
FILLED = _names("tensor as_tensor new_tensor full full_like new_full")  # with a number, if one
SHAPED = _names("""zeros_like ones_like full_like empty_like new_zeros new_ones new_full
                   new_empty""")  # like another tensor, but only in shape and type


def _single_data_input(graph: Graph, node: Node):
    edges = graph.in_edges(node.id)
    return edges[0] if len(edges) == 1 and edges[0].kind is EdgeKind.DATA else None


def _takes_part(graph: Graph, node: Node) -> bool:
    """Is it more than another shape, such as ``x[:, None]``?"""
    first, *others = graph.in_edges(node.id)
    same = numbers_in(graph.node(first.source), first.source_port) == numbers_in(node)
    return bool(others) or not same or not {None, ":", "..."}.issuperset(index_of(node))


def _is_crop(graph: Graph, edge: Edge, node: Node) -> bool:
    """A slice that keeps the batch, the channels and the rank and only shortens the spatial
    sizes: a crop (U-Net's "copy and crop"). It changes what the next layer sees. (``x[:, :, ::2]``
    is none, and neither is one that takes certain rows.)"""
    shapes = graph.node(edge.source).output_shapes
    before = tuple(shapes[edge.source_port]) if edge.source_port < len(shapes) else ()
    after = tuple(node.output_shapes[0])
    return (
        len(before) == len(after) >= 3
        and before[:2] == after[:2]
        and before != after
        and all(b <= a for a, b in zip(before[2:], after[2:], strict=True))
        and all(part == "..." or str(part).count(":") == 1 for part in index_of(node))
    )


def computes(node: Node) -> bool:
    """Is it an operation, and no module, input, output, noise or loss?"""
    shown = node.category in (OpCategory.STOCHASTIC, OpCategory.LOSS, OpCategory.IO)
    return not (is_module(node) or shown or "collapsed" in node.params)


def is_module(node: Node) -> bool:
    """In a graph that somebody built by hand, only the name tells: ``Linear``."""
    return bool(node.module) or (node.op[:1].isupper() and node.category is not OpCategory.RESHAPE)


def _is_fixed(node: Node) -> bool:
    """Does it depend on nothing but the constants that it takes? A buffer of whole numbers is one
    itself: ``position_ids``."""
    whole = WHOLE.issuperset(node.type_of(port) for port in range(len(node.output_shapes)))
    return not node.params.get("weights") or (whole and not is_trained(node))


def constants(graph: Graph, but: Container[str] = ()) -> set[str]:
    """What is made of constants alone, such as ``arange(4).flip(0)``, without weights."""
    found: set[str] = set()
    for n in graph.nodes:
        if n.id not in but and KEPT not in n.params and computes(n) and _is_fixed(n):
            if all(e.source in found for e in graph.in_edges(n.id)):
                found.add(n.id)
    return found


def _pads_with_zeros(node: Node) -> bool:
    """What most layers can do on their own."""
    if node.op != "pad" or node.module:
        return False
    zeros = node.params.get("mode", "constant") == "constant" and not node.params.get("value")
    widths = node.params.get("pad")
    return zeros and isinstance(widths, tuple) and all(type(w) is int and w >= 0 for w in widths)


def _without_empty(graph: Graph) -> Graph:
    """``cat([torch.empty(n, 0), x])``, the first of those that grow a tensor, is ``cat([x])``."""
    nodes, gone = [], set()
    for n in graph.nodes:
        joins = n.op in JOINED and not n.module and KEPT not in n.params
        edges = graph.in_edges(n.id) if joins else ()
        empty = [e for e in edges if 0 in (e.shape or ())]
        if 0 < len(empty) < len(edges):
            gone |= {(n.id, e.target_port) for e in empty}
            stays, noted = (e not in empty for e in edges), n.params.get(OPERANDS, ())
            noted = tuple(v for v in noted if v is not None or next(stays, True))
            n = dataclasses.replace(n, params={**n.params, OPERANDS: noted})
        nodes.append(n)
    if not gone:
        return graph
    left = [e for e in graph.edges if (e.target, e.target_port) not in gone]
    return rebuild(graph, nodes=nodes, edges=left)


def _joins_one(graph: Graph, node: Node) -> Edge | None:
    """The tensor in ``cat([x])``, which does nothing."""
    edges = graph.in_edges(node.id) if node.op in JOINED and not node.module else ()
    return edges[0] if len(edges) == len(node.params.get(OPERANDS, ())) == 1 else None


def _looks_up(graph: Graph, node: Node) -> bool:
    """``table[ids]``: an embedding that somebody wrote out. (``linear(x, weight[i])`` is another
    thing: a layer that may take the weights of one expert or of another.)"""
    if node.category is not OpCategory.EMBEDDING or node.op not in LOOKUPS or node.module:
        return False
    uses = graph.out_edges(node.id)
    layers = [e for e in uses if graph.node(e.target).op in LAYERS_AS_FUNCTIONS]
    of_a_layer = [e for e in layers if graph.in_edges(e.target)[0] != e]
    return not uses or len(of_a_layer) < len(uses)


def _picked(graph: Graph, node: Node, fixed: set[str]) -> tuple[list[Edge], tuple]:
    """The tensors that come in, but for an index that never changes, and what tells this one from
    others: ``x[:, self.order]``, ``x[torch.tril_indices(4, 4)]``."""
    edges = graph.in_edges(node.id)
    if node.op not in PICKS or not edges or any(e.source not in fixed for e in edges[1:]):
        return edges, ()
    index = (*node.params.get("weights", ()), *((e.source, e.source_port) for e in edges[1:]))
    return edges[:1], index


def _conversion(graph: Graph, edge: Edge, node: Node) -> str:
    """What a change of type does to the numbers (:data:`CONVERSIONS`), if anything."""
    if node.op.startswith("view_as_"):  # a complex number as two real ones
        return ""
    before, after = graph.node(edge.source).type_of(edge.source_port), node.type_of(0)
    types = [*NumberType]
    return CONVERSIONS[after] if types.index(after) < types.index(before) else ""


class RemoveLayoutOps:
    """Bypass layout operations (``view``, ``permute``, ``getitem``…), padding with zeros and the
    ``cat`` of a single tensor. The wire remembers them, and which of several entries that the model
    always picks it brings (``x[:, self.even]``, ``x[:, self.odd]``). Some stay, but look like what
    they are:

    * without inputs, one that reads a buffer (``self.pe[:, :T]``) is a tensor source, named
      ``pe``, and one that reads a table where the input says (``self.table[ids]``) has its name;
    * a ``getitem`` that crops a feature map is a box named Crop with the size it crops to;
    * a conversion that rounds is arithmetic (:data:`CONVERSIONS`)."""

    name = "remove-layout-ops"

    def __init__(self, ops: Iterable[str] = LAYOUT_OPS) -> None:
        self.ops = frozenset(ops)

    def apply(self, graph: Graph) -> Graph:
        graph = _without_empty(graph)
        fixed = constants(graph)
        brought: dict[tuple[str, int], Edge] = {}  # the output of such an operation ← its input
        renamed: dict[str, Node] = {}
        picks: dict[tuple[str, int], list[tuple]] = defaultdict(list)  # tensor → its fixed indices
        steps: dict[str, Node] = {}  # what picks → the same with the number of its index

        def past(e: Edge) -> Edge:
            before, n = brought.get((e.source, e.source_port)), graph.node(e.source)
            step = None if n.op in JOINED else steps.get(n.id, n)
            return passed(before, e, step) if before else e

        for n in graph.nodes:  # execution order: a chain resolves front to back
            if KEPT in n.params:
                continue
            if _looks_up(graph, n):
                renamed[n.id] = dataclasses.replace(n, label=n.label or weight_name(n))
                continue
            known, alone = n.op.rstrip("_") in self.ops, _joins_one(graph, n)
            if not known and not _pads_with_zeros(n) and alone is None:
                continue
            edges, index = _picked(graph, n, fixed) if alone is None else ([alone], ())
            if n.op in PICKS and edges and edges[0].source in fixed and _takes_part(graph, n):
                continue  # a part of ``eye`` is not ``eye``
            if not edges and n.params.get("weights") and len(n.output_shapes) == 1:
                label = n.label or weight_name(n)
                renamed[n.id] = dataclasses.replace(n, category=OpCategory.TENSOR, label=label)
            elif len(edges) != len(n.output_shapes):
                continue  # not one tensor in for each that comes out
            elif n.op == "getitem" and not index and _is_crop(graph, edges[0], n):
                size = "×".join(str(d) for d in n.output_shapes[0][2:])
                params = {**n.params, CAPTION: f"→ {size}"}
                renamed[n.id] = dataclasses.replace(n, label="Crop", params=params)
            elif known and (op := _conversion(graph, edges[0], n)):
                category = n.category if op == "real" else OpCategory.OTHER
                renamed[n.id] = dataclasses.replace(n, op=op, category=category, params={})
            else:
                brought |= {(n.id, port): past(e) for port, e in enumerate(edges)}
                if index:
                    known = picks[brought[n.id, 0].source, brought[n.id, 0].source_port]
                    known += [index] if index not in known else []
                    params = {**n.params, "pick": known.index(index)}
                    steps[n.id] = dataclasses.replace(n, params=params)
        if not brought and not renamed:
            return graph
        gone = {node_id for node_id, _ in brought}
        nodes = [renamed.get(n.id, n) for n in graph.nodes if n.id not in gone]
        edges = still_states(graph, (past(e) for e in graph.edges if e.target not in gone))
        return rebuild(graph, nodes=nodes, edges=edges)


class FoldIntoPrevious:
    """Fold activations, regularisation and constant arithmetic into the operation before
    them, when that operation feeds nothing else: ``Linear → ReLU → Dropout`` becomes one
    ``Linear`` node with ``params["folded"] == ("ReLU", "Dropout")``. Arithmetic is told by its
    formula: ``("mul", ("input", 0), 0.5)``. What makes one formula with the arithmetic around it
    is left to :class:`~tensorgami.transforms.arithmetic.JoinArithmetic`, unless that is done
    (``joined``).

    Categories in ``across`` (activations, by default) may join a layer of another module: an
    activation that opens a module (pix2pix's ``LeakyReLU → Conv``) joins the layer before it,
    which then carries the activated tensor to every consumer, as the trace did; a ``Dropout``
    opening a classifier stays in its module unless regularisation is in ``across``. But nothing
    joins a box that is drawn for more passes of a loop: what follows the loop is done once."""

    name = "fold-into-previous"

    def __init__(
        self,
        categories: Iterable[OpCategory] = (OpCategory.ACTIVATION, OpCategory.REGULARIZATION),
        *,
        arithmetic: bool = True,
        across: Iterable[OpCategory] = (OpCategory.ACTIVATION,),
        joined: bool = False,
    ) -> None:
        self.categories = frozenset(categories)
        self.arithmetic = arithmetic
        self.across = frozenset(across)  # categories that may join a layer of another module
        self.joined = joined

    def _foldable(self, graph: Graph, node: Node) -> bool:
        if len(node.output_shapes) != 1 or _single_data_input(graph, node) is None:
            return False
        if CAPTION in node.params:  # it needs two lines to say what it does
            return False
        if node.category in self.categories:
            return True
        if not self.arithmetic or node.category is not OpCategory.OTHER or KEPT in node.params:
            return False
        return node.op.rstrip("_") in SCALAR_ARITHMETIC or is_one_step(node.params.get(FORMULA))

    def _in_a_formula(self, graph: Graph) -> set[str]:
        """Operations that make one formula with what comes next: the ``x²`` of a mean square is
        no part of the layer before it."""
        found: set[str] = set()
        for n in () if self.joined else reversed(graph.nodes):
            readers = {e.target for e in graph.out_edges(n.id)}
            if len(readers) != 1 or n.category is not OpCategory.OTHER or not is_arithmetic(n):
                continue
            reader = graph.node(*readers)
            told = reader.category is OpCategory.OTHER and is_arithmetic(reader)
            if told and reader.group == n.group:
                if reader.id in found or not self._foldable(graph, reader):
                    found.add(n.id)
        return found

    def boxes(self, graph: Graph) -> dict[str, str]:
        """Each operation that gets no box of its own → the box that names it. Copies agree on what
        their boxes take in: if each block begins with its activation, the last layer in the last
        block has none after it, or another one, and so none of them takes it in."""
        apart, twins = self._in_a_formula(graph), twins_in(graph)
        while True:
            into = self._boxes(graph, apart)
            takes: dict[str, list[str]] = defaultdict(list)
            for node_id, box in into.items():
                takes[box].append(node_id)
            odd = {*into} - agreed({*into}, twins)
            for same in twins:
                if len({tuple(graph.node(n).op for n in takes.get(box, ())) for box in same}) > 1:
                    odd.update(n for box in same for n in takes.get(box, ()))
            if not odd:
                return into
            apart |= odd

    def _boxes(self, graph: Graph, apart: Container[str]) -> dict[str, str]:
        consumers = {n.id: {e.target for e in graph.out_edges(n.id)} for n in graph.nodes}
        into: dict[str, str] = {}
        for n in graph.nodes:
            if n.id in apart or not self._foldable(graph, n):
                continue
            source = _single_data_input(graph, n).source
            target = into.get(source, source)
            t = graph.node(target)
            if (
                t.category is OpCategory.IO
                or CAPTION in t.params  # its second line has no room for more
                or (not self.joined and is_arithmetic(n) and _begins_a_formula(t))
                or (t.group != n.group and n.category not in self.across)
                or frames_of(graph, t) != frames_of(graph, n)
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
            n = graph.node(node_id)
            folded[target] += [_told(n), *n.params.get("folded", ())]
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


def _begins_a_formula(node: Node) -> bool:
    """Is it arithmetic, or a tensor of the model? With an operation after it, one formula tells
    both."""
    if node.category is OpCategory.TENSOR:
        return bool(node.params.get("weights"))
    return node.category is OpCategory.OTHER and is_arithmetic(node)


def _told(node: Node) -> ParamValue:
    """What the box before it says of an operation: its formula, if it is arithmetic, or its
    name."""
    formula = node.params.get(FORMULA)
    if formula is None and node.category is OpCategory.OTHER:
        formula = formula_of(node, [X] * (operands(node) or ()).count(None))  # x + x
    return node.display_label if node.label or formula is None else formula


def constant(node: Node) -> Formula:
    """A constant that gets no box: its number, if it has one, else a word for it."""
    op, last = node.op, node.params.get("args", ("",))[-1]
    if op in ZEROS or op in ONES:
        return int(op in ONES)
    value = node.params.get("fill_value", last)
    if op in FILLED and isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    if op.endswith("_window"):
        return CONSTANT, "window"
    return CONSTANT, op if op in ("eye", "arange", "linspace", "fftfreq", "rfftfreq") else ""


def with_constants(graph: Graph, node: Node, values: Mapping[str, Formula]) -> Node:
    """An operation with a note (:data:`OPERANDS`) of the constants that it reads (the id of their
    node → their value), so that these can go. An empty note: the trace does not say which is
    which."""
    edges = graph.in_edges(node.id)
    reads = [values.get(e.source) for e in edges]
    if node.module or node.is_output or all(value is None for value in reads):
        return node
    known, noted = operands(node), ()
    if known is None and node.op.rstrip("_") in WRITES and (tensors := taken(graph, node)):
        known = tuple(None if isinstance(tensor, Edge) else tensor for tensor in tensors)
    if node.op == "where" and len(edges) == 3:
        known = (None,) * 3
    slots = (slots_of(graph, node, known.count(None)) if known else None) or []
    last = [slot[-1] for slot in slots]  # where a loop goes on with its own tensor, that counts
    if slots and not any(type(values.get(e.source)) is tuple and len(ways(e)) > 1 for e in last):
        brought = iter([values.get(e.source) for e in last])
        noted = tuple(next(brought) if value is None else value for value in known)
    return dataclasses.replace(node, params={**node.params, OPERANDS: noted})


class RemoveConstants:
    """Drop placeholder sources such as zero initial states (``new_zeros``) and constants
    created outside the trace. Named buffers (positional encodings) are kept. An operation that
    read one keeps a note of it (:data:`OPERANDS`).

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
            and KEPT not in n.params
            and not graph.in_edges(n.id)
            and (n.op in SHAPED or not n.params.get("weights"))
        }
        values = {n: constant(graph.node(n)) for n in gone}
        nodes = [
            self._first_sum(graph, n, gone)
            if self._adds_nothing(graph, n, gone)
            else with_constants(graph, n, values)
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
        if node.op.rstrip("_") != "add" or len(sources) != len(others) + 1 or KEPT in node.params:
            return False
        zero = node.params.get("args") == (0,) if not others else others[0] in ZEROS
        return zero and len(others) < 2 and node.params.get("alpha", 1) == 1

    @staticmethod
    def _first_sum(graph: Graph, node: Node, gone: set[str]) -> Node:
        reads = [0 if e.source in gone else None for e in graph.in_edges(node.id)]
        params = {k: v for k, v in node.params.items() if k != "args"}
        params |= {FROM_ZERO: True, OPERANDS: tuple(reads) if len(reads) > 1 else (None, 0)}
        return dataclasses.replace(node, category=OpCategory.MERGE, params=params)


class RemoveZeroSums:
    """Bypass the sums that add nothing (:data:`FROM_ZERO`), but for those in the first of several
    copies: in the next one the same sum adds what the first made. When the copies are ``folded``,
    what is still left goes, or says that it adds 0."""

    name = "remove-zero-sums"

    def __init__(self, *, folded: bool = False) -> None:
        self.folded = folded

    def apply(self, graph: Graph) -> Graph:
        alone = {
            n.id
            for n in graph.nodes
            if FROM_ZERO in n.params and by_operand(graph, graph.in_edges(n.id), 1)
        }
        if not self.folded:
            alone -= self._needed(graph)
        gone: set[str] = set()
        for n in map(graph.node, alone):
            edges, uses = graph.in_edges(n.id), graph.out_edges(n.id)
            # it may hand on, for the next pass, what comes from the one before: two passes ago
            waits = all(any(from_before(graph, e) for e in wires) for wires in (edges, uses))
            # and without it, what comes out of a loop would seem to pass by
            around = frames_of(graph, n)
            enters = (around - frames_of(graph, graph.node(e.source)) for e in edges)
            leaves = (around - frames_of(graph, graph.node(e.target)) for e in uses)
            passes_by = not set().union(*enters).isdisjoint(set().union(*leaves))
            if not (waits or passes_by or "folded" in n.params):
                gone.add(n.id)

        def past(e: Edge) -> list[Edge]:
            if e.source not in gone:
                return [e]
            return [passed(one, e) for before in graph.in_edges(e.source) for one in past(before)]

        while True:
            edges = [one for e in graph.edges if e.target not in gone for one in past(e)]
            wires: dict[str, list[tuple]] = defaultdict(list)
            for e in edges:
                wires[e.target].append((e.source, e.source_port, e.kind))
            # in ``0 + h − h``, if a start and an arrow back bring h, they cannot do it twice
            unclear = {box for box, read in wires.items() if 1 < len({*read}) < len(read)}
            stays = gone & {e.source for e in graph.edges if e.target in unclear}
            if not stays:
                break
            gone -= stays
        # in ``(0 + h) · h``, h comes once, and a frame may be between: see :func:`takes_again`
        again = {box for box, read in wires.items() if 1 == len({*read}) < len(read)}
        nodes = [n for n in graph.nodes if n.id not in gone]
        nodes = [_marked(n, AGAIN) if n.id in again and not n.module else n for n in nodes]
        if self.folded:
            nodes = [self._adds_zero(n) if n.id in alone else n for n in nodes]
        elif not gone:
            return graph
        return rebuild(graph, nodes=nodes, edges=still_states(graph, edges))

    @staticmethod
    def _adds_zero(node: Node) -> Node:
        params = {k: v for k, v in node.params.items() if k != FROM_ZERO} | {OPERANDS: (None, 0)}
        return dataclasses.replace(node, category=OpCategory.OTHER, params=params)

    @staticmethod
    def _needed(graph: Graph) -> set[str]:
        needed: set[str] = set()
        for r in graph.repeats:
            first, second = (graph.nodes_under(g) for g in r.groups[:2])
            if [n.op for n in first] == [n.op for n in second]:
                needed |= {
                    n.id
                    for n, twin in zip(first, second, strict=True)
                    if len(graph.in_edges(twin.id)) > 1
                }
        return needed


def _marked(node: Node, mark: str) -> Node:
    return dataclasses.replace(node, params={**node.params, mark: True})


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


def _without_wires(graph: Graph) -> set[str]:
    """Weights that were applied to a constant, and then not used."""
    return {
        n.id
        for n in graph.nodes
        if n.category is OpCategory.OTHER and not (n.module or KEPT in n.params)
        if not (graph.in_edges(n.id) or graph.out_edges(n.id))
    }


class RemoveDeadEnds:
    """Drop the operations whose result nothing needs (:func:`dead_ends`). If one of several copies
    needs it, as with the attention weights that only the last layer returns, it stays in all,
    marked :data:`IDLE` in the others. When the copies are ``folded``, what is still idle goes, if
    nothing that stays needs it."""

    name = "remove-dead-ends"

    def __init__(self, *, folded: bool = False) -> None:
        self.folded = folded

    def apply(self, graph: Graph) -> Graph:
        marked = {n.id for n in graph.nodes if IDLE in n.params}
        found = marked | _without_wires(graph) if self.folded else dead_ends(graph)
        twins = [] if self.folded else twins_in(graph)
        gone = agreed(found, twins)
        while needed := {e.source for e in graph.edges if e.target not in gone} & gone:
            gone = agreed(gone - needed, twins)
        idle = set() if self.folded else found - gone
        if not gone and idle == marked:
            return graph
        nodes = []
        for n in graph.nodes:
            if n.id in idle ^ marked:
                mark = {IDLE: True} if n.id in idle else {}
                params = {k: v for k, v in n.params.items() if k != IDLE} | mark
                n = dataclasses.replace(n, params=params)
            if n.id not in gone:
                nodes.append(n)
        edges = [e for e in graph.edges if e.source not in gone and e.target not in gone]
        return rebuild(graph, nodes=nodes, edges=edges)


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
