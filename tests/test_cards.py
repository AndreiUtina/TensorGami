"""Copies side by side: one card, with the edges of the others peeking out behind it (no torch
needed)."""

from __future__ import annotations

import dataclasses
from itertools import pairwise, product

import pytest
from layout_checks import check_scene, inside, routes

from tensorgami.ir import LOOP, ROOT, Graph, GraphBuilder, RepeatKind
from tensorgami.layout import Direction, LayoutOptions, layout
from tensorgami.render import Paint, SvgCanvas, render_svg
from tensorgami.render.cards import STEP, beside_card, paint_cards, reach
from tensorgami.scene import Box, Node, Point, Scene
from tensorgami.style import Color, Theme, load_theme
from tensorgami.vocabulary import EdgeKind
from tensorgami.vocabulary import OpCategory as C

PARALLEL, TIME = RepeatKind.PARALLEL, RepeatKind.TIME
BOTH_WAYS = tuple(product(("default", "origami"), Direction))


def folded(n: int, boxes: int, *around: tuple[str, int, RepeatKind | None], **last) -> Graph:
    """So many boxes in a row that stand for ``n`` copies side by side, inside other modules or
    loops, each given as (type, count, kind of loop), from the outside in."""
    b = GraphBuilder("folded", root_type="Net")
    x = b.input((1, 32), label="x")
    group, counts = ROOT, {}
    for k, (type_name, count, kind) in enumerate([*around, (LOOP, n, PARALLEL)]):
        group = b.group(f"g{k}", type_name, parent=group, module="")
        counts[group] = {"count": count, "repeat": kind}
    layers = [
        b.node("Linear", category=C.LINEAR, group=group, outputs=[(1, 32 * k + 16)])
        for k in range(boxes)
    ]
    end = b.node("cat", category=C.MERGE, outputs=[(1, 128)])
    b.chain([x, *layers, end])
    b.output(end)
    graph = b.build()
    groups = (dataclasses.replace(g, **counts.get(g.id, {})) for g in graph.groups)
    return dataclasses.replace(graph, groups=tuple(groups))


def sound(graph: Graph, style: str, direction: Direction) -> tuple[Scene, Theme]:
    """The figure without a legend, after all checks of the layout (cards and badges, too)."""
    theme = load_theme(style)
    options = LayoutOptions(direction=direction, wrap_width=None, wrap_height=None, legend=False)
    scene = layout(graph, theme, options)
    check_scene(scene, graph, theme)
    return scene, theme


def pile(scene: Scene) -> Node:
    (node,) = [n for n in scene.nodes if n.copies > 1]
    return node


@pytest.mark.parametrize(("n", "behind"), [(2, 1), (3, 2), (8, 2), (128, 2)])
def test_a_box_stands_for_its_copies_without_a_frame(theme, n, behind):
    scene = layout(folded(n, 1), theme)
    assert scene.groups == () and pile(scene).copies == n
    assert reach(n) == behind * STEP
    assert f"×{n}" in render_svg(scene, theme)


def test_a_frame_stands_for_copies_of_several_boxes(theme):
    scene = layout(folded(4, 3), theme)
    (frame,) = scene.groups
    assert (frame.copies, frame.badge) == (4, "×4")
    assert all(n.copies == 1 for n in scene.nodes)
    one_by_one = dataclasses.replace(folded(4, 3).group("g0"), repeat=RepeatKind.LAYERS)
    graph = dataclasses.replace(folded(4, 3), groups=(folded(4, 3).group(ROOT), one_by_one))
    (frame,) = layout(graph, theme).groups
    assert (frame.copies, frame.badge) == (1, "×4")  # no cards: they do not work side by side


@pytest.mark.parametrize(("style", "direction"), BOTH_WAYS)
@pytest.mark.parametrize("n", [2, 5])
def test_a_wire_enters_the_first_card_and_leaves_the_last(n, style, direction):
    graph = folded(n, 1)
    scene, theme = sound(graph, style, direction)
    box = pile(scene).box
    (linear,) = [node.id for node in graph.nodes if node.op == "Linear"]
    ((_, into),) = [(e, p) for e, p in routes(scene, theme) if e.target == linear]
    ((edge, out),) = [(e, p) for e, p in routes(scene, theme) if e.source == linear]
    middle = Point((out[0].x + out[-1].x) / 2, (out[0].y + out[-1].y) / 2)
    if direction is Direction.LEFT_RIGHT:
        assert (into[-1].x, out[0].x) == pytest.approx((box.x, box.right + reach(n)), abs=1)
        assert edge.label_at.x == pytest.approx(middle.x, abs=1)  # of what shows of the wire
    else:
        assert (into[-1].y, out[0].y) == pytest.approx((box.y, box.bottom + reach(n)), abs=1)
        assert edge.label_at.y == pytest.approx(middle.y, abs=1)


MIXTURE = ("MixtureOfManyExperts", 1, None)  # its title is wider than the box in it
STEPS = (LOOP, 12, TIME)  # a frame without a title, but with a badge
AROUND = {
    "a title above": [MIXTURE],
    "a badge above": [STEPS],
    "both above": [("Mixture", 12, RepeatKind.LAYERS)],
    "badge in badge": [STEPS, (LOOP, 4, RepeatKind.LAYERS)],
    "cards in cards": [(LOOP, 3, PARALLEL)],
}


@pytest.mark.parametrize(("style", "direction"), BOTH_WAYS)
@pytest.mark.parametrize("around", AROUND.values(), ids=AROUND)
@pytest.mark.parametrize("boxes", [1, 2])
def test_badges_keep_off_titles_frames_and_each_other(around, boxes, style, direction):
    scene, _ = sound(folded(128, boxes, *around), style, direction)
    assert sum(n.copies == 128 for n in (*scene.nodes, *scene.groups)) == 1


@pytest.mark.parametrize(("style", "direction"), BOTH_WAYS)
def test_a_state_goes_around_the_cards(style, direction):
    """Three cells side by side that each keep a state from step to step."""
    graph = folded(3, 1, STEPS)
    (cell,) = [n.id for n in graph.nodes if n.op == "Linear"]
    edges = [*graph.edges, dataclasses.replace(graph.edges[0], source=cell, kind=EdgeKind.STATE)]
    scene, theme = sound(dataclasses.replace(graph, edges=tuple(edges)), style, direction)
    ((_, path),) = [(e, p) for e, p in routes(scene, theme) if e.kind is EdgeKind.STATE]
    for cards in beside_card(pile(scene).box, 3):
        assert not any(inside(Box(p.x, p.y, 0, 0), cards.inflate(-1)) for p in path)


@pytest.mark.parametrize("copies", [2, 3])
@pytest.mark.parametrize("radius", [0.0, 2.0, 6.0, 14.0, 20.0])
def test_a_card_is_painted_only_where_it_shows(copies, radius):
    """What fills the cards behind must not shine through a translucent card in front."""

    class Recorder(SvgCanvas):
        fills, lines = [], []

        def polygon(self, points, paint):
            self.fills.append(points)

        def polyline(self, points, paint):
            self.lines.append(points)

    canvas, box = Recorder(200, 200), Box(20, 20, 100, 40)
    canvas.fills, canvas.lines = [], []
    paint_cards(canvas, box, copies, Paint(Color(0, 0, 0), Color(0, 0, 0), 1.0), radius)
    assert len(canvas.fills) == len(canvas.lines) == copies - 1
    cards = [Box(box.x + k * STEP, box.y + k * STEP, box.w, box.h) for k in range(copies)]
    for k, line in zip(range(copies - 1, 0, -1), canvas.lines, strict=True):
        for p, q in pairwise(line):
            middle = Point((p.x + q.x) / 2, (p.y + q.y) / 2)
            assert _depth(middle, cards[k], radius) == pytest.approx(0, abs=0.2)  # on its outline
            assert all(_depth(middle, card, radius) < 0.2 for card in cards[:k])  # and visible
    for k, fill in zip(range(copies - 1, 0, -1), canvas.fills, strict=True):
        for p in fill:
            assert _depth(p, cards[k], radius) > -0.2 and _depth(p, cards[k - 1], radius) < 0.2


def _depth(p: Point, box: Box, radius: float) -> float:
    """How far inside a box with round corners a point is (negative: outside)."""
    dx = abs(p.x - box.cx) - (box.w / 2 - radius)
    dy = abs(p.y - box.cy) - (box.h / 2 - radius)
    beyond = (max(dx, 0) ** 2 + max(dy, 0) ** 2) ** 0.5
    return radius - (beyond + min(max(dx, dy), 0))


def test_one_box_has_no_cards(theme):
    assert reach(1) == 0 and beside_card(Box(0, 0, 10, 10), 1) == []
    assert reach(2) == STEP
