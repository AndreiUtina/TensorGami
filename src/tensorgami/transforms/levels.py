"""Level-of-detail presets (style baseline §7): one pipeline per level."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum

from tensorgami.ir import LOOP, MODELS, Graph, RepeatKind
from tensorgami.transforms.arithmetic import JoinArithmetic, WriteFormulas
from tensorgami.transforms.base import Pipeline
from tensorgami.transforms.bookkeeping import (
    CloseCustomLayers,
    RemoveComputedConstants,
    RemoveIndexArithmetic,
)
from tensorgami.transforms.cleanup import (
    FoldIntoPrevious,
    PruneEmptyGroups,
    RemoveConstants,
    RemoveDeadEnds,
    RemoveLayoutOps,
    RemoveZeroSums,
)
from tensorgami.transforms.collapse import CollapseCells, CollapseGroups, CollapseToSystem
from tensorgami.transforms.loops import FoldLoops
from tensorgami.transforms.naming import NameOperations
from tensorgami.transforms.recurrence import DetectRecurrence
from tensorgami.transforms.repeats import DetectLayerRepeats, FoldRepeats
from tensorgami.transforms.writes import JoinIndexedSums, JoinParts


class Level(IntEnum):
    SYSTEM = 0  # input → model → output
    STAGES = 1  # the model's direct sub-modules
    LAYERS = 2  # every layer; activations folded, arithmetic as formulas, repeats ×N (default)
    OPERATORS = 3  # everything the trace recorded
    CELLS = 4  # operators (a cell's gates are drawn by view="cell")

    @classmethod
    def parse(cls, value: int | str | Depth) -> Level | Depth:
        """A level from its number (``2``) or name (``"layers"``, ``"depth 3"``), with a helpful
        error."""
        if isinstance(value, str) and (depth := re.fullmatch(r"depth (\d+)", value.lower())):
            value = Depth(int(depth[1]))
        if isinstance(value, Depth):
            return cls(value.modules) if value.modules <= cls.STAGES else value
        try:
            if isinstance(value, bool):  # True is an int, but never a level
                raise ValueError
            if isinstance(value, str):
                return cls(int(value)) if value.isdigit() else cls[value.upper()]
            return cls(value)
        except (KeyError, ValueError, TypeError):
            choices = ", ".join(f"{level.value} {level.name.lower()}" for level in cls)
            raise ValueError(
                f"level must be one of {choices}, 'depth 2', 'depth 3', … (modules that deep as "
                f"one box) or, in tg.draw, 'auto'; got {value!r}"
            ) from None


@dataclass(frozen=True)
class Depth:
    """A level between ``STAGES`` and ``LAYERS``: every module this deep in the model is one box
    (1: the stages); where the model is not that deep, its layers show."""

    modules: int

    @property
    def name(self) -> str:
        return f"depth {self.modules}"


def details(graph: Graph) -> list[Level | Depth]:
    """The levels for ``level="auto"``, from the most detail to the least: every layer, then the
    modules closed, innermost first, down to the stages. A level that shows no less than the
    one before is left out, and so is the whole model as one box, which says nothing about it
    (unless there are several models)."""
    layers = simplify(graph)
    several = MODELS in graph.metadata
    around, least = (1, 0) if several else (0, 1)  # depths are counted inside each model
    modules = [g.id for g in layers.groups if g.type_name != LOOP]
    deepest = max(layers.depth(module) for module in modules) - around
    found: list[Level | Depth] = [Level.LAYERS]
    boxes = len(layers.nodes)
    for depth in reversed(range(least, deepest + 1)):
        level = Level.parse(Depth(depth))
        left = len(simplify(graph, level).nodes)
        if left < boxes:
            found.append(level)
            boxes = left
    return found


def pipeline_for(
    level: int | str | Depth | None = Level.LAYERS,
    *,
    fold_layers: bool = True,
    fold_time: bool = True,
) -> Pipeline:
    """The transforms for a level (None: none, the graph is drawn as it was built).
    ``fold_layers``: draw ×N stacks once; ``fold_time``: draw a recurrent cell once with a state
    loop (False keeps time steps unrolled)."""
    if level is None:
        return Pipeline([])
    level = Level.parse(level)
    if level is Level.SYSTEM:
        return Pipeline([CollapseToSystem()])
    detect = [DetectRecurrence(), DetectLayerRepeats()]
    if level in (Level.OPERATORS, Level.CELLS):
        return Pipeline([*detect, WriteFormulas()])
    tidy = [
        RemoveZeroSums(),
        RemoveDeadEnds(),
        CloseCustomLayers(),
        RemoveComputedConstants(),
        RemoveIndexArithmetic(),
        FoldIntoPrevious(),
        CollapseCells(),
        PruneEmptyGroups(),
    ]
    depth = None if level is Level.LAYERS else getattr(level, "modules", 1)
    loops = FoldLoops(
        depth,
        layers=fold_layers,
        time=fold_time,
        closed=CollapseCells().closes,
        then=Pipeline([*tidy, JoinArithmetic()]),
    )
    tidy = [
        JoinIndexedSums(),
        RemoveLayoutOps(),
        RemoveConstants(),
        *([loops] if fold_layers or fold_time else []),
        JoinParts(),
        *tidy,
    ]
    last = [
        RemoveDeadEnds(folded=True),
        RemoveZeroSums(folded=True),
        RemoveComputedConstants(folded=True),
        JoinArithmetic(),
        NameOperations(),
    ]
    layers = [RepeatKind.LAYERS] if fold_layers else []
    time = [RepeatKind.TIME] if fold_time else []
    if level is Level.LAYERS:
        fold = [FoldRepeats(layers + time)] if layers + time else []
        return Pipeline([*detect, *tidy, *fold, *last])
    # a stage says how many layers it holds: count them before its equal layers fold into one
    once = [FoldRepeats(time)] if time else []
    stages = [CollapseGroups(depth), *([FoldRepeats(layers)] if layers else [])]
    return Pipeline([*detect, *tidy, *once, *stages, PruneEmptyGroups(), *last])


def simplify(
    graph: Graph,
    level: int | str | Depth | None = Level.LAYERS,
    *,
    fold_layers: bool = True,
    fold_time: bool = True,
) -> Graph:
    """Reduce a full trace to the requested level of detail."""
    return pipeline_for(level, fold_layers=fold_layers, fold_time=fold_time).apply(graph)
