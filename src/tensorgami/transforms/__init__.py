"""Graph transforms: from a full trace to the chosen level of detail (roadmap step 7).

Each transform is a small ``Graph → Graph`` object; :func:`simplify` applies the preset
pipeline for a level, and :class:`Pipeline` composes custom ones.
"""

from __future__ import annotations

from tensorgami.transforms.arithmetic import JoinArithmetic, WriteFormulas
from tensorgami.transforms.base import GraphTransform, Pipeline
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
from tensorgami.transforms.levels import Depth, Level, details, pipeline_for, simplify
from tensorgami.transforms.loops import FoldLoops
from tensorgami.transforms.naming import NameOperations
from tensorgami.transforms.recurrence import DetectRecurrence
from tensorgami.transforms.repeats import DetectLayerRepeats, FoldRepeats
from tensorgami.transforms.writes import JoinIndexedSums, JoinParts

__all__ = [
    "CloseCustomLayers",
    "CollapseCells",
    "CollapseGroups",
    "CollapseToSystem",
    "Depth",
    "DetectLayerRepeats",
    "DetectRecurrence",
    "FoldIntoPrevious",
    "FoldLoops",
    "FoldRepeats",
    "GraphTransform",
    "JoinArithmetic",
    "JoinIndexedSums",
    "JoinParts",
    "Level",
    "NameOperations",
    "Pipeline",
    "PruneEmptyGroups",
    "RemoveComputedConstants",
    "RemoveConstants",
    "RemoveDeadEnds",
    "RemoveIndexArithmetic",
    "RemoveLayoutOps",
    "RemoveZeroSums",
    "WriteFormulas",
    "details",
    "pipeline_for",
    "simplify",
]
