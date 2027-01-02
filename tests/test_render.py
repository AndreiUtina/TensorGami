from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from tensorgami.render import (
    Paint,
    PainterRegistry,
    SvgCanvas,
    add_legend,
    build_legend,
    default_painters,
    parse_markup,
    plain_text,
    render_svg,
)
from tensorgami.render.edges import EdgeRouter
from tensorgami.render.text import Run, Script
from tensorgami.scene import Box, Edge, Group, Node, Note, Point, Scene, Side
from tensorgami.style import Color, Shape, TextRole
from tensorgami.vocabulary import EdgeKind, OpCategory


def parse(svg: str) -> ET.Element:
    return ET.fromstring(svg)


# --------------------------------------------------------------------------- text


def test_markup_parses_braced_scripts_only():
    assert parse_markup("x_{t-1}") == [Run("x"), Run("t-1", Script.SUB)]
    assert parse_markup("h^{2}+b") == [Run("h"), Run("2", Script.SUPER), Run("+b")]
    assert parse_markup("batch_norm") == [Run("batch_norm")]
    assert plain_text("W_{q} x^{T}") == "Wq xT"


# --------------------------------------------------------------------------- svg canvas


def test_svg_canvas_rejects_unbalanced_groups():
    canvas = SvgCanvas(10, 10)
    with pytest.raises(RuntimeError):
        canvas.end_group()
    canvas.begin_group("g")
    with pytest.raises(RuntimeError):
        canvas.to_svg()


# --------------------------------------------------------------------------- painters


def test_every_shape_has_a_painter_with_anchors_on_its_outline(theme):
    node = Node(
        "n", Box(100, 100, 80, 40), OpCategory.CONV, "label", "detail", shape=Shape.TRAPEZOID_WIDEN
    )
    painter = default_painters().for_node(node, theme)
    anchors = {side: painter.anchor(node, side, theme) for side in Side}
    assert anchors[Side.LEFT].x < anchors[Side.RIGHT].x
    assert anchors[Side.TOP].y < anchors[Side.BOTTOM].y
    canvas = SvgCanvas(300, 300)
    painter.paint(canvas, node, theme)
    assert parse(canvas.to_svg()).iter()  # paints something well-formed


def test_registry_is_open_for_new_shapes(theme):
    class Dummy:
        def paint(self, canvas, node, theme):
            canvas.rect(node.box, Paint(Color(1, 2, 3)))

        def anchor(self, node, side, theme):
            return node.box.anchor(side)

    registry = PainterRegistry()
    node = Node("n", Box(0, 0, 10, 10), OpCategory.CONV)
    with pytest.raises(LookupError):
        registry.for_node(node, theme)
    registry.register(Shape.RECT, Dummy())
    assert isinstance(registry.for_node(node, theme), Dummy)


# --------------------------------------------------------------------------- routing


def _pair_scene(dy: float = 0, **edge_kwargs) -> tuple[Scene, Edge]:
    scene = Scene(400, 300).add(
        Node("a", Box(0, 100, 50, 20), OpCategory.CONV),
        Node("b", Box(200, 100 + dy, 50, 20), OpCategory.CONV),
    )
    edge = Edge("a", "b", **edge_kwargs)
    scene.add(edge)
    return scene, edge


def test_misaligned_nodes_get_orthogonal_elbows(theme):
    scene, edge = _pair_scene(dy=80)
    path = EdgeRouter(scene, theme, default_painters()).route(edge)
    assert path[0] == Point(50, 110) and path[-1] == Point(200, 190)
    for a, b in zip(path, path[1:], strict=False):
        assert a.x == b.x or a.y == b.y  # every segment is horizontal or vertical


# --------------------------------------------------------------------------- scene renderer


def _demo_scene() -> Scene:
    scene = Scene(500, 220, title="demo")
    scene.add(
        Group("blk", Box(90, 20, 260, 110), "Residual block", "×2"),
        Node("x", Box.centered(40, 75, 60, 30), OpCategory.IO, "x"),
        Node("c", Box.centered(160, 75, 90, 44), OpCategory.CONV, "Conv 3×3", "64"),
        Node("m", Box.centered(300, 75, 22, 22), OpCategory.MERGE, "+"),
        Node("z", Box.centered(430, 75, 60, 30), OpCategory.STOCHASTIC, "z_{t}"),
        Edge("x", "c", label="3×32×32"),
        Edge("c", "m"),
        Edge("m", "z", EdgeKind.STATE, delay=True),
        Edge("x", "m", exit=Side.BOTTOM, entry=Side.BOTTOM, via=(Point(40, 120), Point(300, 120))),
        Note(Point(250, 200), "time →"),
    )
    return scene


def test_render_is_deterministic(theme):
    assert render_svg(_demo_scene(), theme) == render_svg(_demo_scene(), theme)


# --------------------------------------------------------------------------- legend


def test_legend_lists_used_categories_and_edge_kinds(theme):
    scene = _demo_scene()
    box = add_legend(scene, theme, Point(10, 150), columns=2)
    names = {n.text for n in scene.notes if n.role is TextRole.LEGEND}
    assert names == {
        theme.node_style(c).name
        for c in (OpCategory.IO, OpCategory.CONV, OpCategory.MERGE, OpCategory.STOCHASTIC)
    } | {theme.edge_style(EdgeKind.DATA).name, theme.edge_style(EdgeKind.STATE).name}
    assert box.x == 10 and box.w > 0 and box.h > 0
    render_svg(scene, theme)  # legend items are ordinary scene items


def test_legend_columns_trade_height_for_width(theme):
    cats = list(OpCategory)
    one = build_legend(theme, cats, columns=1)
    three = build_legend(theme, cats, columns=3)
    assert three.box.h < one.box.h and three.box.w > one.box.w
    assert build_legend(theme, []).items == ()
    four = build_legend(theme, cats[:4], columns=3)  # 2 rows → only 2 columns used
    two = build_legend(theme, cats[:4], columns=2)
    assert four.box.w == two.box.w
    with pytest.raises(ValueError):
        build_legend(theme, cats, columns=0)


# --------------------------------------------------------------------------- style capabilities


@pytest.fixture(scope="module")
def origami():
    from tensorgami.style import load_style

    return load_style("origami")
