"""The PyTorch importer: ``trace(model, example_input) → ir.Graph`` (ADR-0003)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, NamedTuple

import torch
from torch import nn

from tensorgami.importers.base import ImporterError
from tensorgami.importers.overrides import Overrides
from tensorgami.importers.report import TraceReport, warn
from tensorgami.importers.torch.catalog import LEAF_MODULES, SHAPE_ONLY, canonical
from tensorgami.importers.torch.compiled import (
    as_written,
    class_names,
    plain_path,
    unwrapped,
    watched,
)
from tensorgami.importers.torch.convert import GraphConverter, call_store, storage_key
from tensorgami.importers.torch.isolation import isolated, model_device
from tensorgami.importers.torch.nested import labelled, to_device
from tensorgami.importers.torch.recorder import Recorder
from tensorgami.ir import Graph
from tensorgami.ir.activations import ActivationStore


class Trace(NamedTuple):
    graph: Graph
    activations: ActivationStore | None
    report: TraceReport


class TorchImporter:
    """Captures a ``torch.nn.Module`` by running it once on an example input.

    ``overrides`` sets category, label or leaf-ness per module path, class name or function (see
    :mod:`~tensorgami.importers.overrides`); ``leaf_types`` adds module classes that are drawn as
    single operations without tracing their internals.
    """

    def __init__(
        self,
        *,
        overrides: Mapping[str, Mapping[str, Any]] | None = None,
        leaf_types: tuple[type[nn.Module], ...] = (),
    ) -> None:
        self._overrides = Overrides(overrides)
        self._leaf_types = tuple(leaf_types)

    def import_model(self, model: nn.Module, example_input: Any) -> Graph:
        graph, _, report = self.run(model, example_input)
        warn(report)
        return graph

    def import_with_activations(
        self, model: nn.Module, example_input: Any
    ) -> tuple[Graph, ActivationStore]:
        """The graph, and what every operation and module call produced on the example
        input (summaries: see :mod:`tensorgami.activations`)."""
        graph, store, report = self.run(model, example_input, activations=True)
        assert store is not None
        warn(report)
        return graph, store

    def run(self, model: nn.Module, example_input: Any, *, activations: bool = False) -> Trace:
        """All of it, and without a warning: what there is to say is in the report."""
        if isinstance(model, type) and issubclass(model, nn.Module):
            raise ImporterError(
                f"got the class {model.__name__}, not a model: create it first, "
                f"e.g. {model.__name__}(), and pass that"
            )
        if type(model).__name__ == "ExportedProgram":  # of torch.export
            model = model.module()
        if not isinstance(model, nn.Module):
            raise ImporterError(f"expected a torch.nn.Module, got {type(model).__name__}")
        model = unwrapped(model)
        example_input = to_device(example_input, model_device(model))
        overrides = self._overrides.within(
            paths=[plain_path(path) for path, _ in model.named_modules()],
            classes=[cls for m in model.modules() for cls in class_names(m)],
            canonical=canonical,
        )

        def is_leaf(module: nn.Module, path: str) -> bool:
            return self._is_leaf(overrides, module, path)

        recorder = Recorder(model, is_leaf, capture=activations)
        try:
            with (
                isolated(model),
                as_written(model),
                watched(model, recorder.on_script),
                recorder,
                recorder.mode(),
            ):
                output = _call(model, example_input)
        except Exception as exc:  # noqa: BLE001 - re-raised with an explanation
            raise ImporterError(_explain(model, example_input, exc)) from exc

        converter = GraphConverter(overrides, activations=activations)
        graph, report = converter.convert(
            recorder,
            _inputs(example_input, recorder),
            _outputs(output),
            classes=class_names(model),
            metadata={"framework": "torch", "torch_version": torch.__version__},
        )
        store = call_store(graph, converter, recorder) if activations else None
        return Trace(graph, store, report)

    def _is_leaf(self, overrides: Overrides, module: nn.Module, path: str) -> bool:
        names = class_names(module)
        override = overrides.lookup(path, names)
        if override.leaf is not None:
            return override.leaf
        if self._leaf_types and isinstance(module, self._leaf_types):
            return True
        return any(name in LEAF_MODULES for name in names)


def trace(
    model: nn.Module,
    example_input: Any,
    *,
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
    leaf_types: tuple[type[nn.Module], ...] = (),
) -> Graph:
    """Capture ``model`` as an IR graph by running it once on ``example_input``.

    ``example_input`` is a tensor, a tuple of positional arguments, or a dict of keyword
    arguments; tensors are moved to the model's device. The model, its training flags and the
    caller's random state are left untouched.
    """
    return TorchImporter(overrides=overrides, leaf_types=leaf_types).import_model(
        model, example_input
    )


# --------------------------------------------------------------------------- helpers

_SHAPE_ERROR = re.compile(r"\b\d+-?d\b|dimension|shape|size mismatch|mat1 and mat2")
_CHANNELS = re.compile(r"to have (\d+) channels, but got (\d+) channels")


def _call(model: nn.Module, example_input: Any) -> Any:
    if isinstance(example_input, Mapping):
        return model(**example_input)
    if isinstance(example_input, tuple):
        return model(*example_input)
    return model(example_input)


def _inputs(example_input: Any, recorder: Recorder) -> list[tuple[str, torch.Tensor]]:
    """The tensors that go in, by name. Of those in an object (a graph with its nodes and edges)
    only what the model reads."""
    given = {id(t) for _, t in labelled(example_input, "input")}
    read = {
        storage_key(t) or id(t)
        for op in recorder.ops
        if op.is_module or op.op not in SHAPE_ONLY
        for t in op.inputs
    }
    return [
        (label, t)
        for label, t in labelled(example_input, "input", objects=True)
        if id(t) in given or (storage_key(t) or id(t)) in read
    ]


def _outputs(output: Any) -> list[tuple[str, torch.Tensor]]:
    """The tensors that come out, by name. Objects count if there is nothing else: beside its
    result a model may return its cache."""
    return list(labelled(output, "output")) or list(labelled(output, "output", objects=True))


def _shapes(obj: Any) -> str:
    shapes = [f"{label} {tuple(t.shape)}" for label, t in labelled(obj, "input", objects=True)]
    return ", ".join(shapes) or "no tensors"


def _explain(model: nn.Module, example_input: Any, exc: Exception) -> str:
    text = f"{type(exc).__name__}: {exc}".strip()
    lines = [
        f"running {class_names(model)[0]} on the example input failed:",
        f"  {text.splitlines()[0] if text else type(exc).__name__}",
        f"  example input: {_shapes(example_input)}",
    ]
    lower = text.lower()
    if channels := _CHANNELS.search(lower):
        expected, got = channels.groups()
        lines.append(
            f"  hint: a layer expects {expected} input channels but gets {got}: check the "
            "channel dimension (dim 1). A model that takes several images stacked along the "
            "channels needs them concatenated, e.g. torch.cat([a, b], 1)"
        )
    elif _SHAPE_ERROR.search(lower):
        lines.append(
            "  hint: check the input shape; a missing batch dimension is the most "
            "common cause, e.g. pass x.unsqueeze(0)"
        )
    if "long" in lower or ("int" in lower and "index" in lower):
        lines.append("  hint: the model may expect integer token ids: use torch.long tensors")
    if "same device" in lower:
        lines.append("  hint: move the example input to the model's device")
    if isinstance(example_input, list):
        lines.append("  note: a list is passed as one argument; use a tuple for several")
    return "\n".join(lines)
