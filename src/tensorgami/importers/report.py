"""What somebody should know about a trace besides the graph."""

from __future__ import annotations

import dataclasses
import sys
import warnings
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from tensorgami.importers.base import UnclassifiedOpWarning
from tensorgami.ir import Graph
from tensorgami.vocabulary import OpCategory


@dataclass
class TraceReport:
    """Of a trace, or of several (:meth:`of`): the names of operations."""

    unknown: Counter[str] = field(default_factory=Counter)  # functions nobody told us about
    unknown_modules: Counter[str] = field(default_factory=Counter)
    fused: set[str] = field(default_factory=set)
    compiled: set[str] = field(default_factory=set)
    unused: dict[str, str] = field(default_factory=dict)  # overrides → what was meant, perhaps

    @classmethod
    def of(cls, reports: Iterable[TraceReport]) -> TraceReport:
        """One report on several models, which share ``overrides``."""
        reports = list(reports)
        unused = [r.unused for r in reports]
        everywhere = [key for key in (unused or [{}])[0] if all(key in found for found in unused)]
        return cls(
            sum((r.unknown for r in reports), Counter()),
            sum((r.unknown_modules for r in reports), Counter()),
            set().union(*(r.fused for r in reports)),
            set().union(*(r.compiled for r in reports)),
            {key: next(filter(None, (u[key] for u in unused)), "") for key in everywhere},
        )

    def in_figure(self, graph: Graph) -> TraceReport:
        """Only what a figure shows: nobody needs to know about the others."""
        drawn = Counter(n.op for n in graph.nodes)
        grey = Counter(n.op for n in graph.nodes if n.category is OpCategory.OTHER and not n.label)
        return dataclasses.replace(
            self,
            unknown=Counter({op: grey[op] for op in self.unknown if grey[op]}),
            unknown_modules=Counter({op: grey[op] for op in self.unknown_modules if grey[op]}),
            fused={op for op in self.fused if drawn[op]},
            compiled={op for op in self.compiled if drawn[op]},
        )

    def messages(self) -> list[str]:
        found = []
        if unknown := self.unknown + self.unknown_modules:
            listed = ", ".join(f"{op} ×{n}" for op, n in sorted(unknown.items()))
            name = min(unknown)
            found.append(
                f"{len(unknown)} operation type(s) are not in Tensorgami's catalogue and are drawn "
                f"as 'other': {listed}. Tell it what they are, for every figure: "
                f"tg.register_operation({name!r}, category='...'), or for this one: "
                f"overrides={{{name!r}: {{'category': '...'}}}}"
            )
        if self.fused:
            found.append(
                f"fused operation(s) {sorted(self.fused)} hide the structure inside them "
                "(e.g. the Transformer fast path); the figure shows them as single boxes."
            )
        if self.compiled:
            found.append(
                f"compiled by TorchScript: {', '.join(sorted(self.compiled))}. That hides what is "
                "inside, so each is one box. To see the layers, draw the model as it was before "
                "torch.jit.script or torch.jit.trace."
            )
        for key, meant in self.unused.items():
            hint = f"; did you mean {meant!r}?" if meant else ""
            found.append(
                f"overrides[{key!r}] has no effect: the model has no module of this path or class, "
                f"and calls no such function{hint}"
            )
        return found


_PACKAGE = str(Path(__file__).parents[1])  # src/tensorgami


def _user_stacklevel() -> int:
    """The ``stacklevel`` that points a warning from :func:`warn` at the first frame outside
    Tensorgami: the user's ``tg.draw(...)`` or ``trace(...)`` line."""
    level, frame = 1, sys._getframe(1)  # stacklevel 1 is the caller of warnings.warn: warn
    while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE):
        level, frame = level + 1, frame.f_back
    return level


def warn(report: TraceReport) -> None:
    stacklevel = _user_stacklevel()
    for message in report.messages():
        warnings.warn(UnclassifiedOpWarning(message), stacklevel=stacklevel)
