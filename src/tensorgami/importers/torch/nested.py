"""The tensors in what a model reads and returns: tuples, dictionaries, data classes, objects."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Iterator, Mapping
from types import ModuleType
from typing import Any

import torch
from torch import nn
from torch.distributions import Distribution

Entries = list[tuple[str, Any]]  # what something holds, by name ("": it only has a place)
DEEPEST = 10  # so many things inside one another are searched for tensors


def _entries(obj: Any) -> Entries:
    """What a tuple, a list, a dictionary or a record holds. A record has named fields: a named
    tuple, a data class, or a distribution with its parameters."""
    if isinstance(obj, Mapping):
        return [(str(key), value) for key, value in obj.items()]
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return list(zip(obj._fields, obj, strict=True))
    if isinstance(obj, (tuple, list)):
        return [("", value) for value in obj]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return [(f.name, getattr(obj, f.name, None)) for f in dataclasses.fields(obj)]
    return _attributes(obj) if isinstance(obj, Distribution) else []


def _attributes(obj: Any) -> Entries:
    """The attributes of any other object. The private ones count if no other has a tensor: that
    is where a graph of PyTorch Geometric keeps its data."""
    if isinstance(obj, (nn.Module, type, ModuleType)):
        return []
    own = list(getattr(obj, "__dict__", {}).items())
    public = [(name, value) for name, value in own if not name.startswith("_")]
    return public if any(True for _ in iter_tensors(dict(public))) else own


def _nested(obj: Any, seen: dict[int, Any] | None = None, deep: int = 0) -> torch.Tensor | list:
    """The tensors as they are nested: a tensor, or a list of what holds some, each with its name
    and place. ``seen``: look into objects of any class, too, but not into these again; they may
    refer to each other."""
    if isinstance(obj, torch.Tensor):
        return obj
    entries = _entries(obj)
    if not entries and seen is not None and id(obj) not in seen:
        seen[id(obj)] = obj
        entries = _attributes(obj)
    if deep == DEEPEST:
        return []
    found = [
        (name, place, _nested(value, seen, deep + 1)) for place, (name, value) in enumerate(entries)
    ]
    return [entry for entry in found if isinstance(entry[2], torch.Tensor) or entry[2]]


def iter_tensors(obj: Any) -> Iterator[torch.Tensor]:
    """The tensors in nested tuples, lists, dictionaries and records, in order."""
    return (tensor for _, tensor in labelled(obj, ""))


def labelled(obj: Any, prefix: str, *, objects: bool = False) -> Iterator[tuple[str, torch.Tensor]]:
    """(label, tensor) pairs: ``input`` for a single tensor, ``input 0``, ``input 1`` for a tuple,
    else the name of the keyword argument, the key or the field. ``objects``: look into objects of
    any class, too."""
    return _named(_nested(obj, {} if objects else None), prefix)


def _named(nested: torch.Tensor | list, prefix: str) -> Iterator[tuple[str, torch.Tensor]]:
    if isinstance(nested, torch.Tensor):
        yield prefix, nested
        return
    for name, place, inside in nested:
        alone = len(nested) == 1 and isinstance(inside, torch.Tensor)
        yield from _named(inside, name or (prefix if alone else f"{prefix} {place}"))


def to_device(obj: Any, device: torch.device | None) -> Any:
    """The same with all its tensors on ``device``; what was given stays as it is."""
    if device is None or isinstance(obj, nn.Module):
        return obj
    if isinstance(obj, torch.Tensor):
        return obj if obj.device == device else obj.to(device)
    if callable(getattr(obj, "to", None)):  # a packed sequence, a batch of a library
        return obj.to(device)
    if isinstance(obj, Mapping):
        return {key: to_device(value, device) for key, value in obj.items()}
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*(to_device(value, device) for value in obj))
    if isinstance(obj, (tuple, list)):
        return type(obj)([to_device(value, device) for value in obj])
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        moved = copy.copy(obj)
        for name, value in _entries(obj):
            object.__setattr__(moved, name, to_device(value, device))
        return moved
    return obj
