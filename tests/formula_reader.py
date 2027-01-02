"""Reads what the boxes of a figure say, and computes it: a second statement of the notation of
formulas (style baseline §5), which shares no code with what writes them.

``value("x + 0.1·y", x=…, y=…)`` works with numbers and with tensors."""

from __future__ import annotations

import functools
import re
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F

from tensorgami.ir import Graph, Node
from tensorgami.layout.labels import Labeler
from tensorgami.vocabulary import OpCategory

_TOKEN = re.compile(
    r"""\s*(?:
      (?P<number>\d+(?:\.\d+)?(?:e-?\d+)?)
    | (?P<part>[xyzuvw])_\{(?P<index>\d+)\}
    | (?P<norm>norm)_\{
    | (?P<name>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*(?:\[\d+\])?)
    | (?P<power>[⁰¹²³⁴⁵⁶⁷⁸⁹]+)
    | (?P<sign>\^\{|.)
    )""",
    re.VERBOSE,
)
_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_WORDS = ("mod", "and", "or", "xor")
_RELATIONS = {
    "=": lambda a, b: a == b,
    "≠": lambda a, b: a != b,
    ">": lambda a, b: a > b,
    "≥": lambda a, b: a >= b,
    "<": lambda a, b: a < b,
    "≤": lambda a, b: a <= b,
    "mod": lambda a, b: a % b,
    "and": torch.logical_and,
    "or": torch.logical_or,
    "xor": torch.logical_xor,
}


class Unreadable(Exception):
    """A box does not say what it computes, but for instance how many operations it stands for."""


def _of_all(f) -> Any:
    """Of a tensor: a constant does not say how many numbers it stands for."""

    def along(x):
        if not isinstance(x, torch.Tensor):
            raise Unreadable("a function of a constant")
        return f(x)

    return along


def _over_all(reduce) -> Any:
    """Along the last axis, which stays with size 1."""
    return _of_all(lambda x: reduce(x, dim=-1, keepdim=True))


def _largest(x, *others):
    return torch.maximum(*map(_tensor, (x, *others))) if others else _over_all(torch.amax)(x)


def _smallest(x, *others):
    return torch.minimum(*map(_tensor, (x, *others))) if others else _over_all(torch.amin)(x)


def _tensor(x) -> torch.Tensor:
    return x if isinstance(x, torch.Tensor) else torch.tensor(float(x))


_FUNCTIONS = {
    "sum": _over_all(torch.sum),
    "mean": _over_all(torch.mean),
    "std": _over_all(torch.std),
    "var": _over_all(torch.var),
    "max": _largest,
    "min": _smallest,
    "norm": _over_all(torch.linalg.vector_norm),
    "logsumexp": _over_all(torch.logsumexp),
    "softmax": _of_all(lambda x: torch.softmax(x, -1)),
}


def function(name: str) -> Any:
    """The function that a figure calls ``ReLU``, ``tanh``, ``mean``…"""
    name = name.lower()
    if name in _FUNCTIONS:
        return _FUNCTIONS[name]
    f = getattr(F if name in ("gelu", "silu", "elu", "softplus") else torch, name)
    return lambda x, *others: f(_tensor(x), *others)


class _Reader:
    """A recursive descent: a relation of sums of products of powers of atoms."""

    def __init__(self, text: str, names: Mapping[str, Any]) -> None:
        self.tokens = [m for m in _TOKEN.finditer(text) if m[0].strip()]
        self.names = names

    def _is(self, *signs: str) -> bool:
        return bool(self.tokens) and self.tokens[0][0].strip() in signs

    def _take(self, *signs: str) -> str:
        assert self._is(*signs), f"{signs} expected, not {[t[0] for t in self.tokens[:3]]}"
        return self.tokens.pop(0)[0].strip()

    def whole(self) -> Any:
        found = self.relation()
        assert not self.tokens, f"what is {[t[0] for t in self.tokens]}?"
        return found

    def relation(self) -> Any:
        found = self.sum()
        while self._is("‖", *_RELATIONS):
            sign = self._take("‖", *_RELATIONS)
            other = self.sum()
            joined = sign == "‖"
            found = torch.cat([found, other], -1) if joined else _RELATIONS[sign](found, other)
        return found

    def sum(self) -> Any:
        found = 0 - self.product() if self._is("−") and self._take("−") else self.product()
        while self._is("+", "−"):
            sign = self._take("+", "−")
            term = self.product()
            found = found + term if sign == "+" else found - term
        return found

    def product(self) -> Any:
        found = self.power()
        while self._is("·"):
            self._take("·")
            found = found * self.power()
        if self._is("/"):
            self._take("/")
            found = found / self.power()
        return found

    def power(self) -> Any:
        if self._is("√"):
            self._take("√")
            return _tensor(self.atom()) ** 0.5
        if self._is("¬"):
            self._take("¬")
            return torch.logical_not(self.atom())
        base = self.atom()
        if self.tokens and self.tokens[0]["power"]:
            return base ** int(self.tokens.pop(0)["power"].translate(_DIGITS))
        if self._is("^{"):
            self._take("^{")
            exponent = self.relation()
            self._take("}")
            return _tensor(base) ** exponent
        if self._is("^"):
            self._take("^")
            return _tensor(base) ** self.atom()
        return base

    def atom(self) -> Any:
        if self._is("("):
            self._take("(")
            found = self.relation()
            self._take(")")
            return found
        if self._is("|"):
            self._take("|")
            found = self.relation()
            self._take("|")
            return abs(found)
        token = self.tokens.pop(0)
        if token["number"]:
            return float(token["number"])
        if token["part"]:
            return self.names[f"{token['part']}{token['index']}"]
        if token["norm"]:  # norm_{1}(x)
            order = self.relation()
            self._take("}")
            (x,) = self._arguments()
            return torch.linalg.vector_norm(x, order, -1, keepdim=True)
        assert token["name"], f"what is {token[0]!r}?"
        if not self._is("("):
            return self.names[token["name"]]
        return function(token["name"])(*self._arguments())

    def _arguments(self) -> list:
        self._take("(")
        found = [self.relation()]
        while self._is(","):
            self._take(",")
            found.append(self.relation())
        self._take(")")
        return found


def value(text: str, **names: Any) -> Any:
    """What a formula gives for these tensors and weights."""
    return _Reader(text, names).whole()


def after_step(text: str, x: Any, names: Mapping[str, Any]) -> Any:
    """What a step makes of a tensor: ``× 0.5``, ``+ bias``, ``ReLU``, ``x²``. ``names``: of the
    weights."""
    if re.match(r"[×÷+−] ", text):
        sign, other = {"×": "·", "÷": " / "}.get(text[0], f" {text[0]} "), text[2:]
        text = f"x{sign}({other})" if other[0] == "−" else f"x{sign}{other}"
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", text) and text != "x":
        return function(text)(x)
    return value(text, **names, **named([x]))


def parts(detail: str) -> list[str]:
    """The second line of a box, split at its commas, but for those in brackets."""
    found, depth = [""], 0
    for sign in detail:
        depth += (sign == "(") - (sign == ")")
        if sign == "," and not depth:
            found.append("")
        else:
            found[-1] += sign
    return [part.strip() for part in found if part.strip()]


def tensors(graph: Graph, node: Node, values: Mapping[tuple[str, int], Any]) -> list:
    """What comes in to a box: x, y, z… in the order in which the boxes ran that made it."""
    place = {n.id: i for i, n in enumerate(graph.nodes)}
    ends = {(e.source, e.source_port) for e in graph.in_edges(node.id)}
    return [values[end] for end in sorted(ends, key=lambda end: (place[end[0]], end[1]))]


def named(given: Sequence[Any]) -> dict[str, Any]:
    """The names that a formula has for them, and for their halves."""
    names = dict(zip("xyzuvw", given, strict=False))
    halves = {
        f"{name}{k + 1}": half
        for name, x in names.items()
        if isinstance(x, torch.Tensor) and x.dim() and x.shape[-1] % 2 == 0
        for k, half in enumerate(x.chunk(2, -1))
    }
    return names | halves


_SYMBOLS = {
    "+": lambda *xs: sum(xs[1:], xs[0]),
    "×": lambda *xs: functools.reduce(torch.mul, xs),
    "−": lambda x, y: x - y,
    "÷": lambda x, y: x / y,
    "max": lambda *xs: functools.reduce(torch.maximum, xs),
    "min": lambda *xs: functools.reduce(torch.minimum, xs),
}


def compute(shown: Graph, net: torch.nn.Module, inputs: Sequence[torch.Tensor]) -> list:
    """The outputs of a network, computed from nothing but what the boxes of its figure say, and
    its weights."""
    weights = dict(net.named_parameters()) | dict(net.named_buffers())
    values: dict[tuple[str, int], Any] = {}
    outputs, given = [], iter(inputs)
    for n in shown.nodes:
        came = tensors(shown, n, values)
        if n.is_input:
            values[n.id, 0] = next(given)
        elif n.is_output:
            outputs.append(*came)
        elif n.op in ("chunk", "split"):
            values |= {(n.id, k): half for k, half in enumerate(came[0].chunk(2, -1))}
        else:
            wires = [values[e.source, e.source_port] for e in shown.in_edges(n.id)]
            layer = net.get_submodule(n.module) if n.module else None
            values[n.id, 0] = run(n, came, wires, layer, weights)
    return outputs


def run(n: Node, came: list, wires: list, layer: torch.nn.Module | None, weights: Mapping) -> Any:
    """What a box makes of the tensors that come in: ``came``, from the oldest to the newest, or
    ``wires``, in their order, as layers and ``‖`` do not say which is which. ``layer``: the one
    that the box stands for. (Only the size at its wire says how large ``sum(x) + 0`` is.)"""
    text = Labeler().describe(n)
    label = text.label
    how_often = r"×\d+( steps)?|all( \d+)? steps"
    steps = [step for step in parts(text.detail) if not re.fullmatch(how_often, step)]
    _check_readable(label, text.detail, came, layer is not None, weights)
    names = named(came)
    joined = steps[0] if steps and label == "‖" else label
    terms = joined.split(" ‖ ")  # a number alone, and not the 2 in ``x + 2 ‖ y``
    if len(terms) > 1 and any(re.fullmatch(r"[\d.]+( / [\d.]+)?", term) for term in terms):
        found, steps = _beside(joined, n.output_shapes[0], names), steps[label == "‖" :]
    elif layer:  # its second line begins with its size
        found, steps = layer(*wires), steps[1:]
    elif n.category is OpCategory.MERGE and came and not re.search(r"\b[xyz]", label):
        if len(came) == 1:  # with a tensor of the model: "÷ scale", or "+" and a note
            bare = label in {*_SYMBOLS, "‖"}
            assert steps or not bare, f"{label} of one tensor"
            found = after_step(steps.pop(0) if bare else label, came[0], weights)
        elif steps and re.search(r"\b[yz]", steps[0]):  # a note
            found = value(steps.pop(0), **names, **weights)
        elif label == "‖":  # no figure tells what comes first
            found = torch.cat(wires, -1)
        else:
            found = _SYMBOLS[label](*came)
    elif len(came) == 1:
        found = after_step(label, came[0], weights)
    else:
        found = value(label, **names, **weights)
    for step in steps:
        found = after_step(step, found, weights)
    found, size = _tensor(found), n.output_shapes[0]
    return found.expand(size) if re.search(r"[+−] 0(?![.\d])", label) else found


def _beside(text: str, size: Sequence[int], names: Mapping[str, Any]) -> torch.Tensor:
    """``0 ‖ x``. Only the size at the wire behind it says how many zeros there are."""
    terms = [value(term, **names) for term in text.split(" ‖ ")]
    wide = size[-1] - sum(x.shape[-1] for x in terms if isinstance(x, torch.Tensor))
    if wide <= 0 or sum(not isinstance(x, torch.Tensor) for x in terms) > 1:
        raise Unreadable("how large is a constant?")
    fills = (torch.full((*size[:-1], wide), x) if isinstance(x, float) else x for x in terms)
    return torch.cat([*fills], -1)


def _check_readable(label: str, detail: str, came: list, is_layer: bool, weights: Mapping) -> None:
    """Some constants have no number in a figure, and none says how large a zero is."""
    said = f"{label} {detail}"
    if re.search(r"\d+ operations", said):
        raise Unreadable(label)
    if re.search(r"(?<![A-Za-z])c(?![A-Za-z(])", said):
        raise Unreadable("a constant")
    if re.search(r"([a-z]{3}\(|/ )0(?![.\d])", said):
        raise Unreadable("a function of zeros")
    if not came and (is_layer or (re.fullmatch(r"[A-Za-z_, ]+", label) and label not in weights)):
        raise Unreadable("a function of a constant")
