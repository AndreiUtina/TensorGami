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
    FUNCTION_PARAMS,
    LIKE_ANOTHER,
    ORDERED,
    base_op,
    normalize_op_name,
)
from tensorgami.importers.torch.compiled import (
    WRAPPED,
    class_names,
    is_script,
    plain_path,
)
from tensorgami.importers.torch.nested import iter_tensors
from tensorgami.ir import ROOT, invocation_id

LeafPolicy = Callable[[nn.Module, str], bool]
_SCALARS = (numbers.Real, str)  # also the numbers of NumPy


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
    called: str = ""  # a function's name in the code, where ``op`` is more exact
    compiled: bool = False  # by TorchScript: nobody can look inside


@dataclass
class _Frame:
    kind: str  # "group" | "leaf" | "inner" (inside a leaf: not recorded)
    group: str = ROOT
    call_index: int = 0
    given: dict[int, int] = field(default_factory=dict)  # a leaf's inputs, see _versions


class Recorder:
    """Install with ``with recorder:``; run the model inside ``recorder.mode()``, and
    :func:`~.compiled.watched` for TorchScript."""

    def __init__(self, model: nn.Module, is_leaf: LeafPolicy, *, capture: bool = False) -> None:
        self.model = model
        self._is_leaf = is_leaf
        self._capture = capture
        self.calls: dict[str, Activation] = {}  # module call → its output's summary (capture)
        self._paths: dict[int, str] = {}
        for path, module in model.named_modules():
            self._paths.setdefault(id(module), plain_path(path))
        self._weights: dict[int, str] = {}
        for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
            self._weights.setdefault(id(tensor), plain_path(name))
        self._buffers = {plain_path(name) for name, _ in model.named_buffers()}
        self._calls: Counter[int] = Counter()
        self._stack: list[_Frame] = []
        self._handles: list[Any] = []
        self.groups: list[GroupRecord] = []
        self.ops: list[OpRecord] = []

    # ------------------------------------------------------------------ hooks

    def __enter__(self) -> Recorder:
        for module in self.model.modules():
            if is_script(module):  # it takes no hooks
                continue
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
            self._stack.append(_Frame("inner"))
            return
        if hasattr(module, WRAPPED):  # by torch.compile: nobody wrote a module like this
            self._stack.append(_Frame("group", self._group))
            return
        call = self._calls[id(module)]
        self._calls[id(module)] += 1
        path = self._paths.get(id(module), "")
        if self._is_leaf(module, path):
            self._stack.append(_Frame("leaf", self._group, call, _versions((args, kwargs))))
            return
        if module is self.model and call == 0:
            group_id = ROOT
        else:
            group_id = invocation_id(path or type(module).__name__, call)
            self.groups.append(
                GroupRecord(
                    group_id, type(module).__name__, self._group, path, call, class_names(module)
                )
            )
        self._stack.append(_Frame("group", group_id, call))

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
        self._add_module(module, frame, args, kwargs, output)
        return output

    def _add_module(
        self, module: nn.Module, frame: _Frame, args: tuple, kwargs: dict, output: Any
    ) -> None:
        names, outputs = class_names(module), list(iter_tensors(output))
        self.ops.append(
            OpRecord(
                op=names[0],
                is_module=True,
                group=frame.group,
                module=self._paths.get(id(module), ""),
                call_index=frame.call_index,
                inputs=self._data_tensors((args, kwargs)),
                outputs=outputs,
                mro=names,
                module_obj=module,
                summary=self._summary(outputs),
                compiled=is_script(module),
            )
        )

    def on_script(
        self, run: Callable, args: tuple, kwargs: dict, name: str, module: nn.Module | None
    ) -> Any:
        """A call into TorchScript (:func:`~.compiled.watched`), of a ``module`` of the model or of
        a function."""
        if self._inside_leaf:
            return run(*args, **kwargs)
        call = self._calls[id(module)] if module is not None else 0
        frame = _Frame("leaf", self._group, call, _versions((args, kwargs)))
        self._stack.append(frame)
        try:
            output = _apart(run(*args, **kwargs), frame.given)
        finally:
            self._stack.pop()
        if module is not None:
            self._calls[id(module)] += 1
            self._add_module(module, frame, args, kwargs, output)
        else:
            self._add_function(name, name, args, kwargs, output, compiled=True)
        return output

    # ------------------------------------------------------------------ functions

    def on_function(self, func: Any, args: tuple, kwargs: dict, output: Any) -> None:
        if self._inside_leaf:
            return
        called = _function_name(func)
        self._add_function(called, _exact(called, args, kwargs), args, kwargs, output)

    def _add_function(
        self,
        called: str,
        name: str,
        args: tuple,
        kwargs: dict,
        output: Any,
        *,
        compiled: bool = False,
    ) -> None:
        outputs = list(iter_tensors(output))
        if called == "setitem" and len(args) == 3 and isinstance(args[0], torch.Tensor):
            outputs = [args[0]]  # x[...] = y mutates x: x now depends on y
            args, kwargs = args[:2], {"value": args[2]}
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
                scalars=_scalars(name, args, kwargs),
                summary=self._summary(outputs),
                called=base_op(called),
                compiled=compiled,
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
    on the values, not so for ``x[index]`` and ``where(mask, a, b)``. ``x[mask] = 0`` is what
    ``masked_fill_`` does. ``x * x`` has one operand, and the only end of ``x.clamp(None, 1)`` is
    the upper one. ``x.zero_()`` takes nothing of ``x`` but the shape."""
    if name == "zero_":
        return "zeros_like"
    if name in ("fill_", "constant_") and not any(True for _ in iter_tensors((args[1:], kwargs))):
        return "full_like"
    if name == "getitem" and any(t.dtype is torch.bool for t in iter_tensors(args[1:])):
        return "masked_select"
    if name == "setitem" and len(args) == 3 and isinstance(args[2], _SCALARS):
        if isinstance(args[1], torch.Tensor) and args[1].dtype is torch.bool:
            return "masked_fill_"
    if name == "where" and len(args) + len(kwargs) == 1:
        return "nonzero"
    in_place = "_" if name.endswith("_") else ""
    if name in ("mul", "mul_") and len(args) == 2 and args[0] is args[1]:
        return "square" + in_place
    if name.rstrip("_") in ("clamp", "clip") and len(args) > 2 and args[1] is None:
        return "clamp_max" + in_place
    return name


def _scalars(name: str, args: tuple, kwargs: dict) -> dict[str, Any]:
    """Plain Python settings of a functional call: ``dim=1``, ``p=0.1``, split sizes, axes
    (``permute((0, 2, 1))``), an index (``x[:, 4:]``; ``x[4:]`` as ``x[(4:,)]``)… Those that the
    catalogue knows by name have that, however the code gives them."""
    names = FUNCTION_PARAMS.get(name) or FUNCTION_PARAMS.get(base_op(name))
    if names and args and isinstance(args[0], torch.Tensor):
        first, *others = args
        if name == "embedding" and first.is_floating_point():  # torch.embedding(weight, index)
            others = [first]
        args, kwargs = (), dict(zip(names, others, strict=False)) | kwargs
    out: dict[str, Any] = _sizes(name, kwargs)
    rows = name in ("getitem", "setitem")  # x[[0, 2]] is not x[0, 2]
    positional = [
        (a,) if isinstance(a, slice) or (rows and isinstance(a, list)) else a
        for a in args
        if _is_setting(a)
    ]
    if positional:
        out["args"] = tuple(positional)
    for key, value in kwargs.items():
        if _is_setting(value):
            out[key] = value
    return out


def _sizes(name: str, settings: dict) -> dict[str, Any]:
    """The sizes of a layer that is called as a function, by the names that its module has for
    them. They are those of its weight: ``conv2d(x, weight)``."""
    weight = settings.get("weight")
    if not isinstance(weight, torch.Tensor) or weight.dim() < 2:
        return {}
    first, second, *kernel = weight.shape
    if name == "linear":
        return {"in_features": second, "out_features": first}
    if name in ("embedding", "embedding_bag"):
        return {"num_embeddings": first, "embedding_dim": second}
    if kernel and name.startswith("conv"):
        turned = "transpose" in name or settings.get("transposed") is True
        channels = second * settings.get("groups", 1) if turned else first
        return {"out_channels": channels, "kernel_size": tuple(kernel)}
    return {}


def _is_setting(value: Any) -> bool:
    """A number, a name, a slice, or a tuple or list of these; not data."""
    if isinstance(value, slice):
        value = (value.start, value.stop, value.step)
    if isinstance(value, (tuple, list)):
        return all(v is None or v is Ellipsis or _is_setting(v) for v in value)
    return isinstance(value, _SCALARS)
