"""Tensorgami: draw the architecture and information flow of ML models."""

from __future__ import annotations

from importlib import import_module

__version__ = "0.2.0"


#: Where the public names live. They load when they are first used.
_PLACES = {
    **dict.fromkeys(("Figure", "Input", "Loss", "Note", "draw"), "tensorgami.api"),
    "register_category": "tensorgami.style",
    "register_operation": "tensorgami.importers",
}


def __getattr__(name: str):
    """Lazy top-level API, so ``import tensorgami`` stays light: matplotlib loads when a
    figure is made, torch when a model is drawn."""
    if name in _PLACES:
        return getattr(import_module(_PLACES[name]), name)
    raise AttributeError(f"module 'tensorgami' has no attribute {name!r}")


def __dir__() -> list[str]:  # tab completion lists the lazy names too
    return sorted({*globals(), *__all__})


__all__ = [
    "Figure",
    "Input",
    "Loss",
    "Note",
    "__version__",
    "draw",
    "register_category",
    "register_operation",
]
