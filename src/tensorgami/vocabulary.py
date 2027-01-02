"""Semantic vocabulary shared by every layer of Tensorgami (IR, scene, style, renderers).

These enums say *what* something is, never how it looks; the mapping to visuals lives in a
:class:`~tensorgami.style.theme.Theme`. The categories are open: :func:`add_category` adds one
(ADR-0009).
"""

from __future__ import annotations

import difflib
from enum import StrEnum

#: Modules that do nothing but hold others. Their place in the model is all the name they have.
CONTAINERS = frozenset({"Sequential", "ModuleList", "ModuleDict"})


class OpCategory(StrEnum):
    """Category of a diagram node; one fill colour per category (survey R3).

    Those that are registered are no constants here, but else like the others: ``OpCategory(name)``
    always gives the same object, and raises a ValueError for a name that nobody registered."""

    # data and structure (neutral colours)
    IO = "io"  # model input / output data
    TENSOR = "tensor"  # named intermediate tensor or state (mu, sigma, h_t, context, ...)
    MODULE = "module"  # composite block shown collapsed (encoder, stage, ResNet-18, ...)
    MERGE = "merge"  # add, concatenate, multiply, ... (drawn as a symbol circle)
    RESHAPE = "reshape"  # flatten, reshape, permute, split, ...
    REGULARIZATION = "regularization"  # dropout, drop-path, ...
    OTHER = "other"  # anything not covered
    # operations (one hue each)
    CONV = "conv"
    LINEAR = "linear"
    RECURRENT = "recurrent"
    ATTENTION = "attention"
    NORM = "norm"
    ACTIVATION = "activation"
    RESAMPLE = "resample"  # pooling, up-sampling, interpolation
    EMBEDDING = "embedding"  # token / positional embeddings
    STOCHASTIC = "stochastic"  # sampling nodes and noise sources
    LOSS = "loss"

    @classmethod
    def _missing_(cls, value: object) -> OpCategory:
        if value in _REGISTERED:
            return _REGISTERED[value]
        names = [c.value for c in known_categories()]
        close = difflib.get_close_matches(str(value), names, n=1)
        known = (
            f"did you mean {close[0]!r}?" if close else f"the known ones are {', '.join(names)}."
        )
        raise ValueError(
            f"unknown category {value!r}: {known} To add one of your own: "
            f"tg.register_category({str(value)!r}, color='#...')"
        )


#: The categories that were added, by name
_REGISTERED: dict[object, OpCategory] = {}


def add_category(name: str) -> OpCategory:
    """The category ``name`` besides those of :class:`OpCategory`; the same one every time. (To
    give it a look as well: :func:`tensorgami.style.register_category`.)"""
    if not isinstance(name, str) or not name.strip() or not name.isprintable():
        raise ValueError(f"a category needs a name, e.g. 'message passing'; got {name!r}")
    if name != name.strip():
        raise ValueError(f"the name of a category begins and ends with a letter; got {name!r}")
    if name in {c.value for c in OpCategory}:
        raise ValueError(
            f"{name!r} is one of Tensorgami's own categories, whose look belongs to the style: "
            "choose another name, or change the colours with palette= or a style of your own"
        )
    if name not in _REGISTERED:
        category = str.__new__(OpCategory, name)
        category._name_ = category._value_ = name
        _REGISTERED[name] = category
    return _REGISTERED[name]


def registered_categories() -> tuple[OpCategory, ...]:
    """Those that were added, the first one first."""
    return tuple(_REGISTERED.values())


def known_categories() -> tuple[OpCategory, ...]:
    return (*OpCategory, *_REGISTERED.values())


def is_registered(category: OpCategory | None) -> bool:
    """Was it added, and is none of Tensorgami's own 17?"""
    return category in _REGISTERED


#: Fourier transforms. Tensorgami adds this one itself, by the way that is open to everybody.
FOURIER = add_category("fourier")


class EdgeKind(StrEnum):
    """Meaning of an edge; one line style per kind (survey R3, Marshall guideline B)."""

    DATA = "data"  # forward information flow, including skip connections
    STATE = "state"  # recurrent state passed between time steps
    STOCHASTIC = "stochastic"  # noise injection / sampling
    TRAINING = "training"  # loss, gradient and other training-only signals
    TIED = "tied"  # weight sharing between nodes (undirected)
