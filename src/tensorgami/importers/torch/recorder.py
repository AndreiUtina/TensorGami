"""Records one forward pass: module invocations (hooks) and tensor operations
(``TorchFunctionMode``). Recording only; turning records into a graph is ``convert.py``."""

from __future__ import annotations

import numbers
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn
from torch.overrides import TorchFunctionMode

from tensorgami.activations import Activation
from tensorgami.importers.torch.capture import activation
from tensorgami.importers.torch.catalog import (
    LIKE_ANOTHER,
    ORDERED,
    base_op,
    normalize_op_name,
)
from tensorgami.importers.torch.nested import iter_tensors
from tensorgami.ir import ROOT, invocation_id

LeafPolicy = Callable[[nn.Module, str], bool]
_SCALARS = (numbers.Real, str)  # also the numbers of NumPy


def mro_names(obj: object) -> tuple[str, ...]:
    return tuple(cls.__name__ for cls in type(obj).__mro__)


@dataclass
class GroupRecord:
    id: str
    type_name: str
    parent: str
    module: str
    call_index: int
    mro: tuple[str, ...]


@dataclass
class OpRecord:
    op: str
    is_module: bool
    group: str
    module: str  # path of the leaf module ("" for functional ops)
    call_index: int
    inputs: list[torch.Tensor]  # data inputs, parameters and buffers excluded
    outputs: list[torch.Tensor]
    weights: tuple[str, ...] = ()  # names of parameters/buffers read by a functional op
    buffers: tuple[str, ...] = ()  # those of them that are not trained
    tensors: tuple[str | None, ...] = ()  # all it reads, in order: a weight's name, or data
    scalars: dict[str, Any] = field(default_factory=dict)
    mro: tuple[str, ...] = ()
    module_obj: nn.Module | None = None
    summary: Activation | None = None  # the first output as it was produced (``capture``)


@dataclass
class _Frame:
    module: nn.Module
    kind: str  # "group" | "leaf" | "inner" (inside a leaf: not recorded)
    group: str = ROOT
    call_index: int = 0
    given: dict[int, int] = field(default_factory=dict)  # a leaf's inputs, see _versions


class Recorder:
    """Install with ``with recorder:``; run the model inside ``recorder.mode()``."""

    def __init__(self, model: nn.Module, is_leaf: LeafPolicy, *, capture: bool = False) -> None:
        self.model = model
        self._is_leaf = is_leaf
        self._capture = capture
        self.calls: dict[str, Activation] = {}  # module call → its output's summary (capture)
        self._paths: dict[int, str] = {}
        for path, module in model.named_modules():
            self._paths.setdefault(id(module), path)
        self._weights: dict[int, str] = {}
        for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
            self._weights.setdefault(id(tensor), name)
        self._buffers = {name for name, _ in model.named_buffers()}
        self._calls: Counter[int] = Counter()
        self._stack: list[_Frame] = []
        self._handles: list[Any] = []
        self.groups: list[GroupRecord] = []
        self.ops: list[OpRecord] = []

    # ------------------------------------------------------------------ hooks

    def __enter__(self) -> Recorder:
        for module in self.model.modules():
            self._handles.append(module.register_forward_pre_hook(self._pre, with_kwargs=True))
            self._handles.append(
                module.register_forward_hook(self._post, with_kwargs=True, always_call=True)
            )
        return self

    def __exit__(self, *exc: object) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def mode(self) -> TorchFunctionMode:
        return _FunctionMode(self)

    @property
    def _inside_leaf(self) -> bool:
        return any(f.kind in ("leaf", "inner") for f in self._stack)

    @property
    def _group(self) -> str:
        for frame in reversed(self._stack):
            if frame.kind == "group":
                return frame.group
        return ROOT

    def _pre(self, module: nn.Module, args: tuple, kwargs: dict) -> None:
        if self._inside_leaf:
            self._stack.append(_Frame(module, "inner"))
            return
        call = self._calls[id(module)]
        self._calls[id(module)] += 1
        path = self._paths.get(id(module), "")
        if self._is_leaf(module, path):
            given = _versions((args, kwargs))
            self._stack.append(_Frame(module, "leaf", self._group, call, given))
            return
        if module is self.model and call == 0:
            group_id = ROOT
        else:
            group_id = invocation_id(path or type(module).__name__, call)
            self.groups.append(
                GroupRecord(
                    group_id, type(module).__name__, self._group, path, call, mro_names(module)
                )
            )
        self._stack.append(_Frame(module, "group", group_id, call))

    def _post(self, module: nn.Module, args: tuple, kwargs: dict, output: Any) -> Any:
        """Record the call. What it returns (if anything) replaces the module's output."""
        output = _apart(output, self._stack[-1].given)
        frame = self._stack.pop()
        if frame.kind == "group" and self._capture and output is not None:
            first = next(iter_tensors(output), None)
            summary = activation(first) if first is not None else None
            if summary is not None:
                self.calls[frame.group] = summary
        if frame.kind != "leaf" or output is None:  # output is None when forward raised
            return None
        path = self._paths.get(id(module), "")
        outputs = list(iter_tensors(output))
        self.ops.append(
            OpRecord(
                op=type(module).__name__,
                is_module=True,
                group=frame.group,
                module=path,
                call_index=frame.call_index,
                inputs=self._data_tensors((args, kwargs)),
                outputs=outputs,
                mro=mro_names(module),
                module_obj=module,
                summary=self._summary(outputs),
            )
        )
        return output

    # ------------------------------------------------------------------ functions

    def on_function(self, func: Any, args: tuple, kwargs: dict, output: Any) -> None:
        if self._inside_leaf:
            return
        name = _exact(_function_name(func), args, kwargs)
        outputs = list(iter_tensors(output))
        if name == "setitem" and args and isinstance(args[0], torch.Tensor):
            outputs = [args[0]]  # x[...] = y mutates x: x now depends on y
        if not outputs:
            return
        everything = list(iter_tensors((args, kwargs)))
        if base_op(name) in LIKE_ANOTHER:
            everything = everything[:1]
        tensors = tuple(self._weights.get(id(t)) for t in everything)
        weights = tuple(dict.fromkeys(weight for weight in tensors if weight))
        weight_first = len(tensors) == 2 and tensors[0] and not tensors[1]
        if name in ORDERED and (weight_first or _number_first(args)):
            name = "r" + name  # scale / x is rdiv(x, scale), and pow(2, x) is rpow(x, 2)
        self.ops.append(
            OpRecord(
                op=name,
                is_module=False,
                group=self._group,
                module="",
                call_index=0,
                inputs=[t for t in everything if id(t) not in self._weights],
                outputs=outputs,
                weights=weights,
                buffers=tuple(weight for weight in weights if weight in self._buffers),
                tensors=tensors,
                scalars=_scalars(args, kwargs),
                summary=self._summary(outputs),
            )
        )

    def _summary(self, outputs: list[torch.Tensor]) -> Activation | None:
        return activation(outputs[0]) if self._capture and outputs else None

    def _data_tensors(self, obj: Any) -> list[torch.Tensor]:
        return [t for t in iter_tensors(obj) if id(t) not in self._weights]


class _FunctionMode(TorchFunctionMode):
    def __init__(self, recorder: Recorder) -> None:
        super().__init__()
        self._recorder = recorder

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        given = _versions((args, kwargs))
        output = _apart(func(*args, **kwargs), given)
        self._recorder.on_function(func, args, kwargs, output)
        return output


def _versions(obj: Any) -> dict[int, int]:
    """Each tensor in ``obj`` → how many times it was changed in place so far."""
    return {id(t): t._version for t in iter_tensors(obj) if not t.is_inference()}


def _apart(output: Any, given: dict[int, int]) -> Any:
    """What changes nothing (dropout in eval mode) gives back the very tensor it was ``given``.
    Later reads of that tensor and of the result would look the same, so the result becomes a
    view of it. Changed in place, it stays: then both really are the new tensor."""
    if isinstance(output, torch.Tensor) and given.get(id(output), -1) == output._version:
        return output.view_as(output)
    return output


def _function_name(func: Any) -> str:
    name = getattr(func, "__name__", "") or type(func).__name__
    if name == "__get__":  # properties such as .T or .mT arrive as descriptor getters
        name = getattr(getattr(func, "__self__", None), "__name__", "attribute")
    return normalize_op_name(name)


def _number_first(args: tuple) -> bool:
    return len(args) > 1 and isinstance(args[0], _SCALARS) and isinstance(args[1], torch.Tensor)


def _exact(name: str, args: tuple, kwargs: dict) -> str:
    """What a call does, where its name does not say it. ``x[mask]`` picks entries, as
    ``masked_select`` does, and ``where(mask)`` finds them, as ``nonzero`` does: how many depends
    on the values, not so for ``x[index]`` and ``where(mask, a, b)``. ``x * x`` has one operand,
    and the only end of ``x.clamp(None, 1)`` is the upper one."""
    if name == "getitem" and any(t.dtype is torch.bool for t in iter_tensors(args[1:])):
        return "masked_select"
    if name == "where" and len(args) + len(kwargs) == 1:
        return "nonzero"
    in_place = "_" if name.endswith("_") else ""
    if name in ("mul", "mul_") and len(args) == 2 and args[0] is args[1]:
        return "square" + in_place
    if name.rstrip("_") in ("clamp", "clip") and len(args) > 2 and args[1] is None:
        return "clamp_max" + in_place
    return name


def _scalars(args: tuple, kwargs: dict) -> dict[str, Any]:
    """Plain Python settings of a functional call: ``dim=1``, ``p=0.1``, split sizes, axes
    (``permute((0, 2, 1))``), an index (``x[:, 4:]``; ``x[4:]`` as ``x[(4:,)]``)…"""
    out: dict[str, Any] = {}
    positional = [(a,) if isinstance(a, slice) else a for a in args if _is_setting(a)]
    if positional:
        out["args"] = tuple(positional)
    for key, value in kwargs.items():
        if _is_setting(value):
            out[key] = value
    return out


def _is_setting(value: Any) -> bool:
    """A number, a name, a slice, or a tuple or list of these; not data."""
    if isinstance(value, slice):
        value = (value.start, value.stop, value.step)
    if isinstance(value, (tuple, list)):
        return all(v is None or v is Ellipsis or _is_setting(v) for v in value)
    return isinstance(value, _SCALARS)
