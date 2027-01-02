"""What the user says about the parts of a model: what an operation is, what it is called, and
whether a module is one box.

    tg.register_operation("scatter_add", category="message passing")  # in every figure
    tg.draw(model, x, overrides={                                     # in this one
        "encoder.layers.0": {"label": "first layer"},        # a module, by its path
        "ConvLSTMCell": {"category": "recurrent"},           # or by its class
        "fft.rfft2": {"label": "to frequencies"},            # a function of the framework
        "Swish": {"leaf": True},                             # one box: do not look inside
    })

An entry of ``overrides`` wins over a registered one, a path over a class, a class over those that
it inherits from. What has a name or a category from here is drawn, also if it is bookkeeping
otherwise.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import FunctionType
from typing import Any

from tensorgami.importers.base import ImporterError
from tensorgami.vocabulary import OpCategory

_KEYS = ("category", "label", "leaf")


@dataclass(frozen=True)
class Override:
    category: OpCategory | None = None
    label: str | None = None
    leaf: bool | None = None

    def __post_init__(self) -> None:
        if self.category is not None:
            object.__setattr__(self, "category", OpCategory(self.category))
        if self.label is not None and not isinstance(self.label, str):
            raise ValueError(f"'label' must be a string; got {self.label!r}")
        if self.leaf is not None and not isinstance(self.leaf, bool):
            raise ValueError(f"'leaf' must be True or False; got {self.leaf!r}")

    def merged(self, other: Override) -> Override:
        """``other`` wins where it sets a value."""
        return Override(
            other.category if other.category is not None else self.category,
            other.label if other.label is not None else self.label,
            other.leaf if other.leaf is not None else self.leaf,
        )


_REGISTERED: dict[str, Override] = {}
#: The packages whose functions a trace has by name
_SEEN = ("torch", "torchvision")


def register_operation(
    operation: str | type | Callable,
    *,
    category: str | None = None,
    label: str | None = None,
    leaf: bool | None = None,
) -> None:
    """Tell Tensorgami about an operation, for every figure from now on::

        tg.register_operation("scatter_add", category="message passing", label="Aggregate")
        tg.register_operation(GraphConv, category="message passing", leaf=True)

    Args:
        operation: a module class, or its name; or a function of the framework, or its name:
            ``torch.fft.rfft2``, ``"fft.rfft2"``, ``"rfft2"``.
        category: one that Tensorgami has (``"conv"``, ``"attention"``, …), or one of your own
            (:func:`tensorgami.register_category`).
        label: what its box is called.
        leaf: True: draw a module as one box, without looking inside. False: show what is inside,
            also of one that would be one box, such as a recurrent cell.

    ``overrides`` says the same for one figure, and wins over this. Registering an operation again
    adds to what was said, or changes it."""
    name = _name(operation)
    try:
        said = Override(category, label, leaf)
    except ValueError as exc:
        raise ValueError(f"register_operation({name!r}): {exc}") from None
    if said == Override():
        raise ValueError(f"register_operation({name!r}): give a category=, label= or leaf=")
    _REGISTERED[name] = _REGISTERED.get(name, Override()).merged(said)


def _name(operation: Any) -> str:
    if isinstance(operation, str) and operation:
        return operation
    name = getattr(operation, "__name__", None)
    if type(operation).__name__ == "ScriptFunction":  # compiled by TorchScript
        name = operation.name
    if not isinstance(name, str):
        raise ValueError(
            f"expected a module class, a function of the framework or the name of one; got "
            f"{operation!r}"
        )
    if isinstance(operation, FunctionType) and operation.__module__.split(".")[0] not in _SEEN:
        raise ValueError(
            f"{name} is a Python function of your own: Tensorgami sees what it calls, not the "
            "function itself. Make it an nn.Module, and give that class"
        )
    return name


def _parsed(key: Any, value: Mapping[str, Any]) -> Override:
    if not isinstance(value, Mapping):
        raise ImporterError(f"overrides[{key!r}] must be a dict, e.g. {{'label': '...'}}")
    if unknown := set(value) - {*_KEYS}:
        raise ImporterError(
            f"overrides[{key!r}] has unknown keys {sorted(unknown)}; allowed: {sorted(_KEYS)}"
        )
    try:
        return Override(**value)
    except ValueError as exc:
        raise ImporterError(f"overrides[{key!r}]: {exc}") from None


class Overrides:
    """All that holds for a model, once its modules are known (:meth:`within`)."""

    def __init__(self, raw: Mapping[Any, Mapping[str, Any]] | None = None) -> None:
        try:
            self._own = {_name(key): _parsed(key, value) for key, value in (raw or {}).items()}
        except ValueError as exc:
            raise ImporterError(f"overrides: {exc}") from None
        self._modules: frozenset[str] = frozenset()
        self._canonical: Callable[[str], str] = str
        self._functions: dict[str, Override] = {}
        self._called: set[str] = set()

    def within(
        self, paths: Iterable[str], classes: Iterable[str], canonical: Callable[[str], str]
    ) -> Overrides:
        """The same for one model, with these modules. A key that is the path or the class of one
        means the module. Any other is a function of the framework, and ``canonical`` tells its
        name: ``torch.fft.rfft2`` → ``rfft2``."""
        found = Overrides()
        found._own, found._canonical = self._own, canonical
        classes = frozenset(classes)
        found._modules = classes.union(paths)
        for entries, modules in ((_REGISTERED, classes), (self._own, found._modules)):
            for key, said in entries.items():
                if key not in modules:
                    known = found._functions.get(name := canonical(key), Override())
                    found._functions[name] = known.merged(said)
        return found

    def lookup(self, path: str, mro_names: Iterable[str]) -> Override:
        """What is said about a module."""
        result = Override()
        for entries in (_REGISTERED, self._own):
            for name in reversed(tuple(mro_names)):  # most specific class applied last
                result = result.merged(entries.get(name, Override()))
        return result.merged(self._own.get(path, Override()))

    def function(self, *names: str) -> Override:
        """What is said about a function, which may have several names."""
        self._called.update(names)
        found = (self._functions[name] for name in names if name in self._functions)
        return next(found, Override())

    def unused(self) -> dict[str, str]:
        """The keys of ``overrides`` that meant nothing in this model → what they may have been
        meant to be (or "")."""
        known = sorted(self._modules | self._called)
        return {
            key: next(iter(difflib.get_close_matches(key, known, n=1)), "")
            for key in self._own
            if key not in self._modules and self._canonical(key) not in self._called
        }
