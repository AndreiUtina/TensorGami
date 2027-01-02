"""What arithmetic computes, as a formula: ``x / √sum(x²)`` for ``pow``, ``sum``, ``sqrt``, ``div``.

A formula is a number, one of the :data:`LEAVES`, or an operation with its operands, in nested
tuples: ``("div", x, ("sqrt", ("sum", ("pow", x, 2))))``, where ``x`` is ``("input", 0)``. So it
fits into ``Node.params`` and into JSON. :func:`formula_of` reads it from an operation,
:func:`common` finds what holds for all copies, and :func:`written` writes it.

Where a trace does not say enough there is none: a formula is right, or it is not there. (It may
be brief: ``sum(x)`` does not say along which axis.)
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import TypeAlias

from tensorgami.ir.model import IDLE, Node, ParamValue

Formula: TypeAlias = ParamValue

#: ``params`` key of a box of arithmetic: what it computes
FORMULA = "formula"
#: ``params`` key of an operation, some of whose operands no edge brings and its settings do not
#: tell: all of them, in order. None is one that an edge brings; the others are formulas.
OPERANDS = "operands"
#: ``params`` key of an operation in a loop that takes one tensor several times, as ``x + x`` does,
#: though that comes by two wires: from the start of the loop, and from the pass before.
AGAIN = "again"
#: ``params`` key of an operation in a loop: how many wires bring each of its operands, if their
#: order does not tell. One that goes on from pass to pass has an arrow back, and may have a start.
WIRES = "wires"

INPUT = "input"  # ("input", k): the tensor that comes in k-th
PART = "part"  # ("part", k, i): the i-th part of it, after a split
WEIGHT = "weight"  # ("weight", "layers.0.scale")
CONSTANT = "constant"  # ("constant", "eye"): made in ``forward``; "" if no name or number fits
LEAVES = frozenset({INPUT, PART, WEIGHT, CONSTANT})
X: Formula = (INPUT, 0)
#: What a formula in a box may be long, in characters: a longer one is no help. This is room for a
#: normalisation, (x − mean(x)) / √(var(x) + 1e-5)
LONGEST = 32


def _names(text: str) -> frozenset[str]:
    return frozenset(text.split())


#: These put tensors together
JOINED = _names("cat concat concatenate stack hstack vstack dstack column_stack")
#: These write into the first of their tensors what the last one brings, where the others say
WRITES = _names("""setitem index_put index_copy index_add index_reduce index_fill put scatter
                   scatter_add scatter_reduce masked_scatter""")
#: and these add it to what is there (the last one can do more)
ADDS = _names("index_add scatter_add scatter_reduce")
#: These give the same whichever of their tensors comes first
COMMUTES = _names("add mul maximum minimum max min eq ne")
#: These make one number of many
REDUCTIONS = _names("""sum mean std var prod max min amax amin norm logsumexp median all any nansum
                       nanmean count_nonzero""")
#: These take one tensor, and are written ``name(x)``
FUNCTIONS = REDUCTIONS | _names(
    """exp log log1p expm1 log2 log10 sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh
    sinc sigmoid logit erf erfc erfinv lgamma digamma sign round floor ceil trunc frac cumsum
    cumprod logcumsumexp argmax argmin argsort angle conj relu relu6 leaky_relu elu selu celu gelu
    silu mish softplus softmax log_softmax softmin logsigmoid softsign softshrink hardshrink
    tanhshrink hardtanh hardswish hardsigmoid glu inv pinv det logdet trace diag isnan isinf
    isfinite"""
)
#: Each number that these give depends on many of the tensor, not just on the one in its place
MIXING = REDUCTIONS | _names("""cumsum cumprod logcumsumexp argmax argmin argsort inv pinv det
                                logdet trace diag""")
#: Of one tensor as well. ``long`` cuts off what comes after the point, and ``bool`` asks if it is 0
_OTHERS = _names("neg abs sqrt rsqrt square reciprocal exp2 logical_not long bool")
_CLAMPS = _names("clamp clip clamp_min clamp_max")
RELATIONS = {"eq": "=", "ne": "≠", "gt": ">", "ge": "≥", "lt": "<", "le": "≤"}
_LOGIC = {"logical_and": "and", "logical_or": "or", "logical_xor": "xor"}
#: These take two operands. ``rsub`` and the like take them in turned order.
_BINARY = {op: op for op in ("add", "sub", "mul", "div", "pow", *RELATIONS)} | {
    "true_divide": "div",
    "remainder": "mod",
    "maximum": "max",
    "minimum": "min",
    "rsub": "sub",
    "rdiv": "div",
    "rpow": "pow",
    "rremainder": "mod",
    **_LOGIC,
}
_DIVIDED = {"floor_divide": "div", "rfloor_divide": "rdiv"}  # and rounded down
#: These take three: x + y·z, x + y / z, and x + z·(y − x)
TERNARY = _names("addcmul addcdiv lerp")
_KNOWN = JOINED | FUNCTIONS | _OTHERS | _CLAMPS | _BINARY.keys() | _DIVIDED.keys() | TERNARY
#: Activations that are modules: they have no settings that change more than a detail
_MODULES = {
    "ReLU": "relu",
    "ELU": "elu",
    "GELU": "gelu",
    "SiLU": "silu",
    "Sigmoid": "sigmoid",
    "Softmax": "softmax",
    "Softplus": "softplus",
    "Tanh": "tanh",
}
_SETTINGS = _names("args weights buffers inplace alpha rounding_mode folded")
_SETTINGS |= {OPERANDS, AGAIN, WIRES, FORMULA, IDLE}


# --------------------------------------------------------------------------- from an operation


def _name(node: Node) -> str:
    return _MODULES.get(node.op, "") if node.module else node.op.rstrip("_")


def is_arithmetic(node: Node) -> bool:
    """Is it an operation that a formula can tell?"""
    return _name(node) in _KNOWN and "collapsed" not in node.params


def function(label: str) -> str:
    """The function that a folded activation is (``ReLU``, ``relu``), or ``""``."""
    name = _MODULES.get(label, label.rstrip("_"))
    return name if name in FUNCTIONS else ""


def operands(node: Node) -> tuple[Formula | None, ...] | None:
    """What an operation takes, in order: None for a tensor that an edge brings, else a number, a
    constant or a weight. No result if the trace does not say."""
    name = _name(node)
    noted = node.params.get(OPERANDS)
    if noted is not None or name not in _KNOWN or name in JOINED:  # of any number of tensors
        return noted
    named = node.params.get("weights", ())
    weights = tuple((WEIGHT, weight) if weight else (CONSTANT, "") for weight in named)
    if name in _BINARY or name in _DIVIDED:
        numbers = node.params.get("args", ())
        if not (node.params.keys() <= _SETTINGS and all(map(is_value, numbers))):
            return None
        others = (*weights, *numbers)  # with both there is no tensor, and ``1 − w`` is ``rsub``
        return (*(None,) * (2 - len(others)), *others) if len(others) <= 2 else None
    if name in TERNARY:
        last = node.params.get("weight", *node.params.get("args", ()) or (None,))
        return None if weights else (None, None, last)
    return weights or (None,)


def formula_of(node: Node, inputs: Sequence[Formula]) -> Formula | None:
    """What an operation computes from ``inputs``, which its edges bring in this order."""
    name, taken = _name(node), operands(node)
    if name not in _KNOWN or taken is None or taken.count(None) != len(inputs):
        return None
    brought = iter(inputs)
    terms = [next(brought) if value is None else value for value in taken]
    if name in JOINED:
        return ("cat", *terms) if len(terms) > 1 else None
    if name in TERNARY:
        return _of_three(node, name, *terms)
    if len(terms) == 1 and name not in _DIVIDED:
        return _of_one(node, name, terms[0])
    return _of_two(node, name, *terms) if len(terms) == 2 else None


def _of_one(node: Node, name: str, a: Formula) -> Formula | None:
    if name in _CLAMPS:
        return _clamped(node, name, a)
    if name == "norm":
        order = node.params.get("p", node.params.get("ord", 2))
        return ("norm", a) if order in (2, "fro") or not is_value(order) else ("norm", a, order)
    simple: dict[str, Formula] = {
        "amax": ("max", a),
        "amin": ("min", a),
        "neg": ("neg", a),
        "abs": ("abs", a),
        "sqrt": ("sqrt", a),
        "rsqrt": ("div", 1, ("sqrt", a)),
        "square": ("pow", a, 2),
        "reciprocal": ("div", 1, a),
        "exp2": ("pow", 2, a),
        "logical_not": ("not", a),
        "long": ("trunc", a),
        "bool": ("ne", a, 0),
    }
    return simple.get(name) or ((name, a) if name in FUNCTIONS else None)


def _clamped(node: Node, name: str, a: Formula) -> Formula | None:
    given = [*node.params.get("args", ()), None, None]
    if name == "clamp_max":
        given.insert(0, None)
    least, most = (node.params.get(end, value) for end, value in zip(("min", "max"), given[:2]))  # noqa: B905
    if least is None and most is None:
        return None  # the ends are tensors
    if most is None:
        return "max", a, least
    return ("min", a, most) if least is None else ("clamp", a, least, most)


def _of_two(node: Node, name: str, a: Formula, b: Formula) -> Formula | None:
    if name in ("max", "min"):
        return name, a, b
    if name in _DIVIDED:
        name, rounded = _DIVIDED[name], "floor"
    else:
        rounded = node.params.get("rounding_mode")
    if name not in _BINARY:
        return None
    if name[0] == "r" and name != "remainder":
        a, b = b, a
    if (times := node.params.get("alpha", 1)) != 1:  # a + alpha·b
        b = "mul", times, b
    found = _BINARY[name], a, b
    return (rounded, found) if rounded else found


def _of_three(node: Node, name: str, a: Formula, b: Formula, c: Formula) -> Formula:
    if name == "lerp":
        return "add", a, ("mul", c, ("sub", b, a))
    added: Formula = ("mul" if name == "addcmul" else "div", b, c)
    times = node.params.get("value", 1)
    return "add", a, added if times == 1 else ("mul", times, added)


# --------------------------------------------------------------------------- formulas as they are


def is_value(f: Formula) -> bool:
    """A number, or a constant that stands for one."""
    number = isinstance(f, (int, float)) and not isinstance(f, bool)
    return number or (isinstance(f, tuple) and f[:1] == (CONSTANT,))


def _operation(f: Formula) -> bool:
    return isinstance(f, tuple) and bool(f) and f[0] not in LEAVES


def leaves(f: Formula) -> Iterator[Formula]:
    """The numbers, tensors, weights and constants in a formula, in order."""
    if _operation(f):
        for part in f[1:]:
            yield from leaves(part)
    else:
        yield f


def tensors(f: Formula) -> list[int]:
    """Which inputs a formula has."""
    return sorted({leaf[1] for leaf in leaves(f) if _is_tensor(leaf)})


def _is_tensor(f: Formula) -> bool:
    return isinstance(f, tuple) and f[:1] in ((INPUT,), (PART,))


def operations(f: Formula) -> Iterator[tuple[Formula, ...]]:
    """The operations in a formula with their operands, from the outermost in."""
    if _operation(f):
        yield f
        for part in f[1:]:
            yield from operations(part)


def reduces(f: Formula) -> bool:
    """Does its last operation make one number of many?"""
    return _operation(f) and f[0] in REDUCTIONS and (len(f) == 2 or f[0] == "norm")


def scales(f: Formula) -> bool:
    """Is it a tensor times something, and no more?"""
    return _operation(f) and (f[0] == "neg" or step(f)[0] in "×÷")


def is_one_step(f: Formula) -> bool:
    """Does it only scale its tensor, or add something to it?"""
    return _operation(f) and step(f)[:2] in ("× ", "÷ ", "+ ", "− ")


def is_plain_sum(f: Formula) -> bool:
    """Are its tensors just added up?"""
    alone = all(isinstance(leaf, tuple) and leaf[0] == INPUT for leaf in leaves(f))
    return alone and all(done[0] == "add" for done in operations(f))


def renumbered(f: Formula, order: Sequence[int]) -> Formula:
    """The formula for the same inputs in another order: the ``order[0]``-th is the first now."""
    if _is_tensor(f):
        return f[0], order.index(f[1]), *f[2:]
    return (f[0], *(renumbered(part, order) for part in f[1:])) if _operation(f) else f


def after(done: Formula, f: Formula) -> Formula:
    """What ``done``, a function of one tensor, makes of ``f``."""
    if done == X:
        return f
    return (done[0], *(after(part, f) for part in done[1:])) if _operation(done) else done


def common(formulas: Sequence[Formula]) -> Formula | None:
    """The formula that holds for all of these: numbers that differ become a constant ``c``, and
    weights are called what all their names have in common. None if they compute different
    things."""
    first = formulas[0]
    if all(f == first for f in formulas):
        return first
    if all(map(is_value, formulas)):
        return CONSTANT, ""
    if not all(isinstance(f, tuple) and f and f[0] == first[0] for f in formulas):
        return None
    if first[0] == WEIGHT:
        name = common_name([f[1] for f in formulas])
        return (WEIGHT, name) if name else (CONSTANT, "")
    if first[0] in LEAVES or len({len(f) for f in formulas}) > 1:
        return None
    parts = [common(twins) for twins in zip(*(f[1:] for f in formulas), strict=True)]
    return None if None in parts else (first[0], *parts)


def common_name(weights: Sequence[str]) -> str:
    """``layers.0.scale``, ``layers.1.scale`` → ``layers.scale``; ``a.scale``, ``b.scale`` →
    ``scale``."""
    same: list[str] = []
    for ends in zip(*(reversed(name.split(".")) for name in weights)):  # noqa: B905
        if len(set(ends)) == 1:
            same.append(ends[0])
        elif not all(map(str.isdigit, ends)):
            break
    return ".".join(reversed(same))


def shared(copies: Sequence[Node]) -> dict[str, ParamValue]:
    """The settings in which copies of an operation differ, as they hold for all of them: a common
    name for a weight, a constant for a number, and formulas of these. What no formula can tell
    is left out."""
    names = ("weights", "buffers")
    numbers = ("args", "alpha", "min", "max") if is_arithmetic(copies[0]) else ()
    found: dict[str, ParamValue] = {}
    for key in (*names, "folded", OPERANDS, *numbers):
        rows = [n.params.get(key, ()) for n in copies]
        if one := not all(isinstance(row, tuple) for row in rows):  # alpha=0.1
            rows = [(row,) for row in rows]
        if len(set(rows)) == 1 or len(set(map(len, rows))) > 1:
            continue
        twins = list(zip(*rows, strict=True))
        same = [common_name(twin) if key in names else common(twin) for twin in twins]
        if key == OPERANDS:  # what no edge brings is a constant, however it is made
            same = [
                (CONSTANT, "") if x is None and None not in twin else x
                for x, twin in zip(same, twins, strict=True)
            ]
        if all(x is not None or {*twin} == {None} for x, twin in zip(same, twins, strict=True)):
            found[key] = same[0] if one else tuple(same)
    return found


def weight_name(node: Node) -> str:
    """What the box of a tensor of the model is called: ``pos`` for ``layers.0.pos``. In
    ``table[index]`` that is the table."""
    weights = node.params.get("weights", ())
    return names(weights[:1] if node.op == "getitem" else weights)


def names(weights: Sequence[str]) -> str:
    """What several tensors of a model are called in a figure."""
    return ", ".join(map(short_name, weights))


def short_name(weight: str) -> str:
    """What a weight is called in its module: ``layers.0.scale`` → ``scale``. One of a list
    keeps its number (``scales[0]``), and the weight of a layer the name of that layer
    (``codes.weight``)."""
    *path, last = weight.split(".")
    if path and last.isdigit():
        return f"{path[-1]}[{last}]"
    layer = path and last in ("weight", "bias") and not path[-1].isdigit()
    return f"{path[-1]}.{last}" if layer else last


# --------------------------------------------------------------------------- in writing


class _Binds(IntEnum):
    """How firmly a term holds together. Inside a firmer one it needs brackets."""

    RELATION = 0  # x = 0, x ‖ y
    SUM = 1  # x + y, −x
    PRODUCT = 2  # x·y, x / y
    POWER = 3  # x², √x
    ATOM = 4  # x, 0.5, sum(x)


@dataclass(frozen=True)
class _Text:
    text: str
    binds: _Binds = _Binds.ATOM

    def inside(self, binds: _Binds) -> str:
        return self.text if self.binds >= binds else f"({self.text})"


_TENSORS = "xyzuvw"
_SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def written(f: Formula) -> str:
    """The formula in the notation of a paper. Its tensors are called x, y, z, … as they are
    numbered, and the parts of one x_{1}, x_{2}, … (the markup of labels). A sum or a product of
    tensors begins with x."""
    return _write(f).text


def step(f: Formula) -> str:
    """The formula as one step of several: ``× 0.5``, ``+ bias`` or ``mean``, if it does just that
    to its tensor."""
    if _operation(f):
        if f[0] in FUNCTIONS and f[1:] == (X,):
            return f[0]
        if f[0] in ("mul", "div"):
            minus, above, below = _factors(f)
            rest = [a for a in above if a != X]
            if len(rest) == len(above) - 1 and not any(map(tensors, (*rest, *below))):
                if rest:
                    product = _write(_product(minus, rest, below))
                    return "× " + (product.text if minus else product.inside(_Binds.PRODUCT))
                if below and not minus:
                    return "÷ " + _write(_product(False, below, [])).inside(_Binds.POWER)
        if f[0] in ("add", "sub") and (False, X) in (terms := _terms(f)):
            terms.remove((False, X))
            if not any(tensors(term) for _, term in terms):
                return _signed([(False, ""), *terms]).strip()
    return written(f)


def length(f: Formula) -> int:
    """How many characters a box has to show."""
    return len(re.sub(r"[_^]\{([^{}]*)\}", r"\1", step(f)))


def _first(f: Formula) -> float:
    """The number of the first tensor in it; without one it comes after all the others."""
    return min(tensors(f), default=math.inf)


def _write(f: Formula) -> _Text:
    if not isinstance(f, tuple):
        return _number(f)
    kind, *parts = f
    if kind in (INPUT, PART):
        name = _TENSORS[parts[0]] if parts[0] < len(_TENSORS) else "…"
        return _Text(name if kind == INPUT else f"{name}_{{{parts[1] + 1}}}")
    if kind == WEIGHT:
        return _Text(short_name(parts[0]))
    if kind == CONSTANT:
        return _Text(parts[0] or "c")
    if kind in ("mul", "div", "neg"):
        return _write_product(f)
    if kind in ("add", "sub"):
        return _Text(_signed(_terms(f)), _Binds.SUM)
    if kind == "pow":
        return _write_power(*parts)
    if kind == "sqrt":
        return _Text("√" + _write(parts[0]).inside(_Binds.ATOM), _Binds.POWER)
    if kind == "abs":
        return _Text(f"|{_write(parts[0]).text}|")
    if kind == "not":
        return _Text("¬" + _write(parts[0]).inside(_Binds.ATOM), _Binds.POWER)
    if kind == "norm" and len(parts) == 2:
        return _Text(f"norm_{{{_write(parts[1]).text}}}({_write(parts[0]).text})")
    between = {"cat": "‖", "mod": "mod", **RELATIONS, **{name: name for name in _LOGIC.values()}}
    if kind in between:
        sides = [_write(part).inside(_Binds.SUM) for part in parts]
        return _Text(f" {between[kind]} ".join(sides), _Binds.RELATION)
    if kind in ("max", "min"):
        parts.sort(key=_first)
    return _Text(f"{kind}({', '.join(_write(part).text for part in parts)})")


def _number(value: Formula) -> _Text:
    if not isinstance(value, float) or value in (float("inf"), float("-inf")):
        text = str(value).replace("inf", "∞")
    elif value == round(value) and abs(value) < 1e6:
        text = str(round(value))
    else:  # 0.7071, 1e-6
        text = re.sub(r"e([+-])0*", lambda e: "e" + e[1].strip("+"), f"{value:.4g}")
    return _Text(text) if text[0] != "-" else _Text("−" + text[1:], _Binds.SUM)


def _terms(f: Formula, minus: bool = False) -> list[tuple[bool, Formula]]:
    """A sum as its terms, each with its sign (True: minus). A plus comes first, if there is
    one."""
    if _operation(f) and f[0] in ("add", "sub"):
        found = _terms(f[1], minus) + _terms(f[2], minus != (f[0] == "sub"))
        if all(_is_scaled(term) for _, term in found):
            found.sort(key=lambda term: _first(term[1]))
        first = next((i for i, (negative, _) in enumerate(found) if not negative), 0)
        return [found[first], *found[:first], *found[first + 1 :]]
    if _operation(f) and f[0] in ("neg", "mul", "div"):
        negative, above, below = _factors(f)
        return [(minus != negative, _product(False, above, below))]
    if is_value(f) and not isinstance(f, tuple) and f < 0:
        return [(not minus, -f)]
    return [(minus, f)]


def _is_scaled(f: Formula) -> bool:
    """Is it a tensor, or one times numbers and weights?"""
    _, above, below = _factors(f)
    computed = [factor for factor in (*above, *below) if _is_tensor(factor) or _operation(factor)]
    return len(computed) == 1 and _is_tensor(computed[0]) and computed[0] in above


def _signed(terms: Sequence[tuple[bool, Formula]]) -> str:
    """Terms as a sum. (The first may be empty: what the others are added to.)"""
    text = ""
    for i, (minus, term) in enumerate(terms):
        between = (" − " if minus else " + ") if i else "−" if minus else ""
        text += between + (_write(term).inside(_Binds.PRODUCT) if term != "" else "")
    return text


def _factors(f: Formula) -> tuple[bool, list[Formula], list[Formula]]:
    """A product as its sign (True: minus), its factors, and those that it is divided by."""
    if _operation(f) and f[0] == "neg":
        minus, above, below = _factors(f[1])
        return not minus, above, below
    if _operation(f) and f[0] in ("mul", "div"):
        (minus, above, below), (other, more, under) = _factors(f[1]), _factors(f[2])
        if f[0] == "div":
            more, under = under, more
        return minus != other, above + more, below + under
    if is_value(f) and not isinstance(f, tuple) and f < 0:
        return True, [-f], []
    return False, [f], []


def _product(minus: bool, above: Sequence[Formula], below: Sequence[Formula]) -> Formula:
    """The formula with these factors."""

    def times(factors: Sequence[Formula]) -> Formula:
        found: Formula = 1
        for factor in factors:
            found = factor if found == 1 else ("mul", found, factor)
        return found

    found = times(above)
    if below:
        found = "div", found, times(below)
    return ("neg", found) if minus else found


def _write_product(f: Formula) -> _Text:
    minus, above, below = _factors(f)
    top, bottom = _multiplied(above), _multiplied(below)
    text = "·".join(t.inside(_Binds.POWER) for t in top) or "1"
    if bottom:
        under = "·".join(t.inside(_Binds.POWER) for t in bottom)
        text += f" / {under}" if len(bottom) == 1 else f" / ({under})"
    if minus:
        return _Text("−" + text, _Binds.SUM)
    return top[0] if len(top) == 1 and not bottom else _Text(text, _Binds.PRODUCT)


def _multiplied(factors: Sequence[Formula]) -> list[_Text]:
    """Factors as they are written: numbers first (as one), then weights, then the rest, and a
    power for one that comes more than once."""
    number: Formula = 1
    others: list[Formula] = []
    for factor in factors:
        if isinstance(factor, (int, float)):
            number *= factor
        else:
            others.append(factor)
    others.sort(key=lambda f: (f[0] != CONSTANT, _first(f) if tensors(f) else -1))
    texts = [] if number == 1 else [_number(number)]
    for factor in dict.fromkeys(others):
        times = others.count(factor)
        texts.append(_write(factor) if times == 1 else _write_power(factor, times))
    return texts


def _write_power(a: Formula, b: Formula) -> _Text:
    if b in (0.5, -0.5):
        root: Formula = ("sqrt", a)
        return _write(root if b > 0 else ("div", 1, root))
    if b == -1:
        return _write(("div", 1, a))
    if b == 1:
        return _write(a)
    base, power = _write(a).inside(_Binds.ATOM), _write(b)
    if isinstance(b, (int, float)) and b == round(b) and b > 0:
        return _Text(base + str(round(b)).translate(_SUPERSCRIPT), _Binds.POWER)
    if "{" in power.text:  # an exponent cannot have an index or an exponent of its own
        return _Text(f"{base}^{power.inside(_Binds.ATOM)}", _Binds.POWER)
    return _Text(f"{base}^{{{power.text}}}", _Binds.POWER)
