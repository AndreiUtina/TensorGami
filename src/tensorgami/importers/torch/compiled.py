"""Compiled models: what ``torch.jit`` and ``torch.compile`` made of a module.

TorchScript runs outside of Python, where no hook and no function mode sees it. That a compiled
module or function is called is all that there is to record (:func:`watched`). ``torch.compile``
keeps the module as it was written beside the compiled one, and that is the one to run
(:func:`as_written`).
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn

from tensorgami.importers.torch.catalog import module_category
from tensorgami.vocabulary import OpCategory as C

#: Who calls a compiled function: (run, args, kwargs, name, module) → what it returns
Caller = Callable[[Callable, tuple, dict, str, nn.Module | None], Any]
WRAPPED = "_orig_mod"  # where torch.compile keeps the module
#: What a closed module is about, if it has any of these
MAIN = (C.ATTENTION, C.RECURRENT, C.CONV, C.LINEAR, C.EMBEDDING)


def is_script(module: nn.Module) -> bool:
    return isinstance(module, torch.jit.ScriptModule)


def class_names(obj: object) -> tuple[str, ...]:
    """The classes of a module, the most specific one first. TorchScript remembers only the name
    of the first."""
    kind = type(obj)
    if isinstance(obj, torch.jit.ScriptModule):
        name = getattr(obj, "original_name", "") or kind.__name__
        kind = getattr(nn, name, None)
        if not isinstance(kind, type):
            return (name,)
    return tuple(cls.__name__ for cls in kind.__mro__)


def category_inside(module: nn.Module) -> C:
    """What most of the layers in a module are that is drawn as one box."""
    kinds = Counter(module_category(class_names(m)) for m in module.modules())
    return max((c for c in MAIN if kinds[c]), key=kinds.__getitem__, default=C.MODULE)


def plain_path(path: str) -> str:
    """The path of a module or a weight without what ``torch.compile`` puts in between."""
    return ".".join(part for part in path.split(".") if part != WRAPPED)


@contextmanager
def watched(model: nn.Module, called: Caller) -> Iterator[None]:
    """Hand every call into TorchScript to ``called``, those of this thread."""
    modules = {}  # by the method that Python calls
    for module in model.modules():
        if is_script(module) and hasattr(module, "forward"):
            method = module.forward
            modules[id(method)] = method, module
    thread = threading.get_ident()

    def instead(original: Callable, name_of: Callable[[Any], str]) -> Callable:
        def call(self: Any, *args: Any, **kwargs: Any) -> Any:
            def run(*args: Any, **kwargs: Any) -> Any:
                return original(self, *args, **kwargs)

            if threading.get_ident() != thread:
                return run(*args, **kwargs)
            _, module = modules.get(id(self), (None, None))
            name = class_names(module)[0] if module is not None else name_of(self)
            return called(run, args, kwargs, name, module)

        return call

    def owner_of(method: Any) -> str:
        """One that the model does not list among its modules."""
        return method.owner._type().name() if method.name == "forward" else method.name

    method, function = torch._C.ScriptMethod, torch._C.ScriptFunction
    originals = method.__call__, function.__call__
    method.__call__ = instead(originals[0], owner_of)
    function.__call__ = instead(originals[1], lambda f: f.name)
    try:
        yield
    finally:
        method.__call__, function.__call__ = originals


@contextmanager
def as_written(model: nn.Module) -> Iterator[None]:
    """Undo ``torch.compile`` for a while: run the modules as they are written."""
    compiled = "_compiled_call_impl"  # by module.compile()
    undo: list[tuple[dict, str, Any]] = []
    for module in model.modules():
        own = vars(module)
        if WRAPPED in own.get("_modules", {}) and "forward" in own:
            undo.append((own, "forward", own["forward"]))
            own["forward"] = getattr(module, WRAPPED).__call__
        if own.get(compiled) is not None:
            undo.append((own, compiled, own[compiled]))
            own[compiled] = None
    try:
        yield
    finally:
        for own, name, value in undo:
            own[name] = value


def unwrapped(model: nn.Module) -> nn.Module:
    """The model itself, if ``torch.compile`` wrapped it."""
    while isinstance(inner := getattr(model, WRAPPED, None), nn.Module):
        model = inner
    return model
