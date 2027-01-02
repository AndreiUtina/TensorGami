"""Display text for IR nodes and edges, following the style baseline (§5).

``Conv2d(kernel 3, out 64, stride 2) + ReLU`` → label ``"Conv 3×3"``, detail ``"64, s2, ReLU"``.
The :class:`Labeler` is a small rule table; views can replace it (open/closed). What operations are
called is in :mod:`tensorgami.ir.names`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from tensorgami.ir import CAPTION, DETAIL, Edge, Graph, Node, ParamValue, format_shape
from tensorgami.ir.formula import FORMULA, Formula, X, formula_of, names, step, written
from tensorgami.ir.names import name_of
from tensorgami.vocabulary import CONTAINERS, EdgeKind, OpCategory

TIMES = "×"


@dataclass(frozen=True)
class NodeText:
    label: str
    detail: str = ""


MERGE_SYMBOLS = {
    "add": "+",
    "sub": "−",
    "mul": TIMES,
    "div": "÷",
    "cat": "‖",
    "concat": "‖",
    "concatenate": "‖",
    "stack": "‖",
    "hstack": "‖",
    "vstack": "‖",
    "dstack": "‖",
    "column_stack": "‖",
    "index_add": "+",
    "scatter_add": "+",
    "maximum": "max",
    "minimum": "min",
    "where": "?",
}
NOISE = {
    "randn": "ε ~ N(0, I)",
    "randn_like": "ε ~ N(0, I)",
    "normal": "ε ~ N(μ, σ)",
    "rand": "U(0, 1)",
    "rand_like": "U(0, 1)",
    "randint": "Random integers",
    "randint_like": "Random integers",
    "random": "Random integers",
    "randperm": "Random order",
    "multinomial": "Sample",
    "bernoulli": "Bernoulli",
    "binomial": "Binomial",
    "poisson": "Poisson",
    "exponential": "Exponential",
    "geometric": "Geometric",
    "cauchy": "Cauchy",
    "log_normal": "Log-normal",
    "gumbel_softmax": "Gumbel softmax",
}
#: The Fourier transforms: inverse, of real or Hermitian data, over how many axes
FFT = re.compile(r"(i?)[rh]?fft(2|n|)")


def _num(value: ParamValue) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _square(value: ParamValue) -> str:
    """``(3, 3)`` → ``3×3``; ``3`` → ``3``; ``(1, 3)`` → ``1×3``."""
    if isinstance(value, tuple):
        return TIMES.join(_num(v) for v in value)
    return _num(value)


def _per_axis(value: ParamValue, op: str) -> ParamValue:
    """``MaxPool2d(kernel_size=2)`` → ``(2, 2)``: spell out one value per spatial axis."""
    dims = op[-2:]
    if isinstance(value, int) and not isinstance(value, bool) and dims in ("1d", "2d", "3d"):
        return (value,) * int(dims[0])
    return value


def _uniform(value: ParamValue) -> ParamValue:
    """``(2, 2)`` → ``2``: a tuple of equal values collapses to one."""
    if isinstance(value, tuple) and value and all(v == value[0] for v in value):
        return value[0]
    return value


def _formula(node: Node) -> Formula | None:
    """What a box of arithmetic computes, if that is known."""
    if FORMULA in node.params:
        return node.params[FORMULA]
    return formula_of(node, [X]) if node.category is OpCategory.OTHER else None


def pretty(op: str) -> str:
    """What an operation is called: in place (``index_add_``) or not makes no difference."""
    return name_of(op) or op.rstrip("_") or op


def _listed(value: ParamValue, between: str = ", ") -> str:
    values = value if isinstance(value, tuple) else () if value is None else (value,)
    return between.join(map(written, values))


def _repeated(params: Mapping[str, ParamValue]) -> str:
    args = params.get("args", ())
    return _listed(args[0] if len(args) == 1 else args, TIMES)


#: Functions → the setting that their second line tells
_SETTING: dict[str, Callable[[Mapping[str, ParamValue]], str]] = {
    "topk": lambda p: f"k = {_num(p['k'])}" if "k" in p else "",
    "roll": lambda p: _listed(p.get("shifts")),
    "pad": lambda p: "" if (mode := p.get("mode", "constant")) == "constant" else str(mode),
    "repeat": _repeated,
    "tile": _repeated,
    "repeat_interleave": lambda p: f"{TIMES}{_num(p['repeats'])}" if "repeats" in p else "",
}


def _product(equation: str) -> str:
    """What ``einsum`` computes: ``bhqd,bhkd->bhqk`` is a matrix product, of two tensors that share
    an axis which is summed up. If none of them has another one of its own, as in ``bi,bi->b``, it
    is a dot product, and if they share none at all, ``i,j->ij``, an outer one. Else an empty
    text."""
    taken, arrow, given = equation.replace(" ", "").partition("->")
    sides = [{*side} - {"."} for side in taken.split(",")]
    if len(sides) != 2:
        return ""
    a, b = sides
    left = {*given} if arrow else a ^ b
    if a.isdisjoint(b) and a | b <= left:
        return pretty("outer")
    if not (a & b) - left:
        return ""
    return pretty("matmul" if (a ^ b) & left else "dot")


class Labeler:
    """Turns IR nodes into (label, detail) and decides which edges show their shape."""

    def __init__(self) -> None:
        self._rules: list[tuple[Callable[[Node], bool], Callable[[Node], NodeText]]] = [
            (lambda n: n.category is OpCategory.IO, self._io),
            (lambda n: "collapsed" in n.params, self._collapsed),
            (lambda n: n.category is OpCategory.MERGE, self._merge),
            (lambda n: DETAIL in n.params or _formula(n) is not None, self._named),
            (lambda n: n.op.startswith("Conv") or pretty(n.op) in ("Conv", "ConvT"), self._conv),
            (lambda n: n.op in ("Linear", "LazyLinear", "linear"), self._linear),
            (
                lambda n: n.op in ("LSTM", "GRU", "RNN", "LSTMCell", "GRUCell", "RNNCell"),
                self._recurrent,
            ),
            (lambda n: pretty(n.op) == "Multi-head attention", self._attention),
            (lambda n: "output_size" in n.params, self._adaptive),
            (lambda n: "Pool" in n.op or "_pool" in n.op, self._pool),
            (lambda n: FFT.fullmatch(n.op) is not None, self._fourier),
            (lambda n: n.op == "einsum" or name_of(n.op) == "MatMul", self._matmul),
            (lambda n: pretty(n.op) in ("Embedding", "EmbeddingBag"), self._embedding),
            (lambda n: n.op.startswith("Dropout") or n.op == "AlphaDropout", self._dropout),
            (lambda n: n.category is OpCategory.STOCHASTIC, self._noise),
            (lambda n: n.op in _SETTING, self._with_setting),
        ]

    # ------------------------------------------------------------------ nodes

    def describe(self, node: Node) -> NodeText:
        for applies, describe in self._rules:
            if applies(node):
                text = describe(node)
                break
        else:
            text = NodeText(node.label or pretty(node.op), self._join(self._folded(node)))
        if node.label:  # set by the user (overrides) or a transform: it names the box
            text = NodeText(node.label, text.detail)
        if CAPTION in node.params:  # a transform's own second line (e.g. "forget")
            text = NodeText(text.label, str(node.params[CAPTION]))
        if node.count > 1:
            text = NodeText(text.label, self._join([text.detail, f"{TIMES}{node.count} steps"]))
        return text

    @staticmethod
    def _join(parts: list[str]) -> str:
        return ", ".join(p for p in parts if p)

    @staticmethod
    def _folded(node: Node) -> list[str]:
        """What follows a layer in its box: activations by name, arithmetic by its formula."""
        folded = node.params.get("folded", ())
        return [pretty(done) if isinstance(done, str) else step(done) for done in folded]

    def _io(self, n: Node) -> NodeText:
        return NodeText(n.label or n.op)

    def _collapsed(self, n: Node) -> NodeText:
        if not n.label and n.op in CONTAINERS and n.module:
            layers = n.params["collapsed"]
            return NodeText(n.module.rsplit(".", 1)[-1], f"{layers} layers" if layers > 1 else "")
        return NodeText(n.label or n.op, self._join(self._folded(n)))

    def _merge(self, n: Node) -> NodeText:
        formula = step(n.params[FORMULA]) if FORMULA in n.params else ""
        symbol = MERGE_SYMBOLS.get(n.op.rstrip("_"), n.op)
        return NodeText(symbol, self._join([formula, n.params.get(DETAIL, ""), *self._folded(n)]))

    def _named(self, n: Node) -> NodeText:
        label = step(formula) if (formula := _formula(n)) else pretty(n.op)
        return NodeText(label, self._join([n.params.get(DETAIL, ""), *self._folded(n)]))

    def _conv(self, n: Node) -> NodeText:
        p = n.params
        turned = "transpose" in n.op.lower() or p.get("transposed")
        base = "ConvT" if turned else "Conv"
        label = f"{base} {_square(p['kernel_size'])}" if "kernel_size" in p else base
        parts = [_num(p["out_channels"])] if "out_channels" in p else []
        stride = _uniform(p.get("stride", 1))
        if stride not in (1, None):
            parts.append(f"s{_square(stride)}")
        dilation = _uniform(p.get("dilation", 1))
        if dilation not in (1, None):
            parts.append(f"d{_square(dilation)}")
        if p.get("groups", 1) not in (1, None):
            parts.append(f"g{p['groups']}")
        return NodeText(label, self._join(parts + self._folded(n)))

    def _linear(self, n: Node) -> NodeText:
        p = n.params
        dims = f"{p['in_features']}→{p['out_features']}" if "out_features" in p else ""
        return NodeText("Linear", self._join([dims, *self._folded(n)]))

    def _recurrent(self, n: Node) -> NodeText:
        p = n.params
        parts = [f"{p['hidden_size']} hidden"] if "hidden_size" in p else []
        if p.get("num_layers", 1) not in (1, None):
            parts.append(f"{p['num_layers']} layers")
        if p.get("bidirectional"):
            parts.append("bidirectional")
        return NodeText(n.op, self._join(parts + self._folded(n)))

    def _attention(self, n: Node) -> NodeText:
        heads = n.params.get("num_heads")
        return NodeText(
            "Multi-head attention",
            self._join([f"{heads} heads" if heads else "", *self._folded(n)]),
        )

    def _pool(self, n: Node) -> NodeText:
        p = n.params
        kind = pretty(n.op)
        kernel = _uniform(p.get("kernel_size"))
        size = _per_axis(p.get("kernel_size"), n.op)
        label = f"{kind} {_square(size)}" if kernel is not None else kind
        stride = _uniform(p.get("stride"))
        parts = [f"s{_square(stride)}"] if stride not in (None, kernel) else []
        return NodeText(label, self._join(parts + self._folded(n)))

    def _adaptive(self, n: Node) -> NodeText:
        size = _per_axis(n.params.get("output_size"), n.op)
        detail = f"→ {_square(size)}" if size is not None else ""
        return NodeText(pretty(n.op), self._join([detail, *self._folded(n)]))

    def _fourier(self, n: Node) -> NodeText:
        inverse, axes = FFT.fullmatch(n.op).groups()
        over = n.params.get("dim")
        if axes == "n":
            over = over if isinstance(over, tuple) else n.params.get("s", n.output_shapes[0])
            detail = f"{len(over)}D"
        else:
            detail = "2D" if axes else "" if over in (None, -1) else f"axis {written(over)}"
        name = "Inverse FFT" if inverse else "FFT"
        return NodeText(name, self._join([detail, *self._folded(n)]))

    def _matmul(self, n: Node) -> NodeText:
        """With a weight of the model its name: there is no wire that brings it."""
        weights = names(n.params.get("weights", ()))
        if n.op != "einsum":
            return NodeText(pretty(n.op), self._join([weights, *self._folded(n)]))
        equation = str(n.params.get("args", ("",))[0])
        product = _product(equation)
        detail = [weights if product else equation, *self._folded(n)]
        return NodeText(product or n.op, self._join(detail))

    def _embedding(self, n: Node) -> NodeText:
        p = n.params
        dims = f"{p['num_embeddings']}→{p['embedding_dim']}" if "embedding_dim" in p else ""
        return NodeText(pretty(n.op), self._join([dims, *self._folded(n)]))

    def _dropout(self, n: Node) -> NodeText:
        p = n.params.get("p")
        return NodeText("Dropout", f"p = {_num(p)}" if p is not None else "")

    def _noise(self, n: Node) -> NodeText:
        op, p = n.op.rstrip("_"), n.params
        name = NOISE.get(op, pretty(op))
        if n.op == "normal_":
            mean, std = written(p.get("mean", 0)), p.get("std", 1)
            name = f"ε ~ N({mean}, {'I' if std == 1 else f'{written(std)}²·I'})"
        elif n.op == "uniform_":
            name = f"U({written(p.get('from', 0))}, {written(p.get('to', 1))})"
        return NodeText(n.label or name)

    def _with_setting(self, n: Node) -> NodeText:
        return NodeText(pretty(n.op), self._join([_SETTING[n.op](n.params), *self._folded(n)]))

    # ------------------------------------------------------------------ edges

    def edge_label(self, graph: Graph, edge: Edge) -> str:
        """The tensor shape, but only where it changes: on edges leaving a graph input, and
        on edges whose shape differs from what their source received."""
        if edge.kind is not EdgeKind.DATA or edge.shape is None:
            return ""
        source = graph.node(edge.source)
        if not source.is_input:
            inputs = [e.shape for e in graph.in_edges(source.id) if e.kind is EdgeKind.DATA]
            if not inputs or edge.shape in inputs:
                return ""
        text = format_shape(edge.shape)
        return "" if text == "?" else text  # one size that differs from copy to copy
