"""The block, unrolled, volume and cell views, and the automatic choice of a view."""

from __future__ import annotations

import dataclasses

from tensorgami.ir import LOOP, Graph, RepeatKind
from tensorgami.layout import Direction, LayoutOptions, layout
from tensorgami.scene import Scene
from tensorgami.style import Theme
from tensorgami.transforms import (
    Depth,
    DetectRecurrence,
    FoldIntoPrevious,
    Level,
    Pipeline,
    pipeline_for,
    simplify,
)
from tensorgami.transforms.cells import cell_figure
from tensorgami.transforms.unroll import UnrollRecurrence
from tensorgami.transforms.ushape import FoldUShape
from tensorgami.transforms.volume import MarkVolumes
from tensorgami.views.base import View
from tensorgami.vocabulary import OpCategory

#: a U this much longer than a row (of the usual length, at least) is harder to read than rows
U_MOST = 1.8


def _draw_u(shown: Graph, theme: Theme, options: LayoutOptions) -> tuple[Graph, Scene]:
    """With nested encoder–decoder skips (U-Net) folded into a U, if ``options`` say so. The
    levels of a U stay on one line each, so one with very long levels is drawn in rows instead,
    unless ``options.u_levels`` asks for the U."""
    if options.u_shape:
        folded = FoldUShape(max_levels=options.u_levels).apply(shown)
        if folded is not shown:
            scene = layout(folded, theme, options)
            if options.direction is Direction.LEFT_RIGHT:
                length, row, usual = scene.width, options.wrap_width, LayoutOptions.wrap_width
            else:
                length, row, usual = scene.height, options.wrap_height, LayoutOptions.wrap_height
            if options.u_levels or row is None or length <= U_MOST * max(row, usual):
                return folded, scene
    return shown, layout(shown, theme, options)


class BlockView:
    """Boxes and wires: one box per stage, layer or operation (by level) in a layered layout.
    Fits every model family; recurrent cells are drawn once with a state loop, and nested
    encoder–decoder skips (U-Net) fold into a U unless ``options.u_shape`` is off."""

    name = "block"

    def draw(
        self, graph: Graph, theme: Theme, *, level: Level | Depth | None, options: LayoutOptions
    ) -> tuple[Graph, Scene]:
        return _draw_u(simplify(graph, level), theme, options)


class UnrolledView:
    """Recurrence unrolled over time: every recurrent cell drawn once per step, as a time ×
    layer grid with per-step inputs x_t (fused ``nn.LSTM``/``GRU``/``RNN`` modules too). A
    sequence longer than ``max_steps`` shows its first steps, "⋯" and the last one."""

    name = "unrolled"

    def __init__(self, max_steps: int = 4) -> None:
        self.max_steps = max_steps

    def draw(
        self, graph: Graph, theme: Theme, *, level: Level | Depth | None, options: LayoutOptions
    ) -> tuple[Graph, Scene]:
        steps = [pipeline_for(level, fold_time=False), UnrollRecurrence(self.max_steps)]
        shown = Pipeline(steps).apply(graph)
        return shown, layout(shown, theme, options)


class VolumeView:
    """CNN layers as tensor volumes, as in the AlexNet and LeNet figures: every image tensor a
    box of C × H × W (the input image too), flat vectors thin bars, each named with its shape
    below. Normalisation, activations and dropout fold into the layer before them. Always
    drawn left → right, without shapes on the wires (the volumes carry them)."""

    name = "volume"

    def draw(
        self, graph: Graph, theme: Theme, *, level: Level | Depth | None, options: LayoutOptions
    ) -> tuple[Graph, Scene]:
        layer_parts = (OpCategory.ACTIVATION, OpCategory.REGULARIZATION, OpCategory.NORM)
        # a volume is a layer's output
        fold = FoldIntoPrevious(layer_parts, across=layer_parts, joined=True)
        folds = [fold] if level is not None else []
        shown = Pipeline([pipeline_for(level), *folds, MarkVolumes()]).apply(graph)
        options = dataclasses.replace(
            options, direction=Direction.LEFT_RIGHT, shapes_on_edges=False
        )
        return _draw_u(shown, theme, options)  # its volumes descend and climb, as in the paper


class CellView:
    """A model's recurrent cells drawn as their gates, one framed cell per distinct cell: the
    classic LSTM figure (cell state along the top, the four gates, the hidden state along the
    bottom) for fused ``nn.LSTM``/``LSTMCell`` and for custom cells recognised as LSTMs (e.g.
    ConvLSTM, whose gates are a convolution); the textbook gates of GRU and RNN cells; the traced
    operations of any other cell. ``level`` does not apply; always left → right."""

    name = "cell"

    def draw(
        self, graph: Graph, theme: Theme, *, level: Level | Depth | None, options: LayoutOptions
    ) -> tuple[Graph, Scene]:
        shown = cell_figure(graph)
        if shown is None and level is None:  # the figure of a cell, drawn once more
            shown = graph
        if shown is None:
            raise ValueError(
                f"{graph.name} has no recurrent cell to draw: view='cell' shows LSTM, GRU and "
                "RNN cells (PyTorch's or your own); use view='block' or 'auto'"
            )
        options = dataclasses.replace(
            options, direction=Direction.LEFT_RIGHT, shapes_on_edges=False
        )
        return shown, layout(shown, theme, options)


class AutoView:
    """Picks the view that suits the captured graph, then draws with it (ADR-0007): the
    unrolled view when a module was called step after step with state passed between the
    calls (a recurrent loop), the block view otherwise. A loop that does more in each step
    than call such modules has no place in a time × layer grid: the block view folds it."""

    name = "auto"

    def __init__(self, block: View, unrolled: View) -> None:
        self._block, self._unrolled = block, unrolled

    def choose(self, graph: Graph, level: Level | Depth | None = Level.LAYERS) -> View:
        if level is None:  # as it was built: a figure that is unrolled says so itself
            return self._block
        repeats = DetectRecurrence().apply(graph).repeats
        steps = [graph.group(r.groups[0]) for r in repeats if r.kind is RepeatKind.TIME]
        if not steps or any(step.open for step in steps):  # in the grid, each is one box
            return self._block
        frames = [g.repeat for g in simplify(graph, level).groups if g.type_name == LOOP]
        return self._block if RepeatKind.TIME in frames else self._unrolled

    def draw(
        self, graph: Graph, theme: Theme, *, level: Level | Depth | None, options: LayoutOptions
    ) -> tuple[Graph, Scene]:
        view = self.choose(graph, level)
        return view.draw(graph, theme, level=level, options=options)
