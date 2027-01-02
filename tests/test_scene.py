from __future__ import annotations

import pytest

from tensorgami.scene import Box, Edge, Group, Node, Note, Point, Scene, SceneError
from tensorgami.vocabulary import OpCategory


def test_box_rejects_negative_size():
    with pytest.raises(ValueError):
        Box(0, 0, -1, 5)


def _node(node_id: str, x: float = 0) -> Node:
    return Node(node_id, Box(x, 0, 50, 20), OpCategory.CONV, node_id)


def test_scene_rejects_duplicates_and_dangling_edges():
    scene = Scene(200, 100).add(_node("a"))
    with pytest.raises(SceneError, match="duplicate node"):
        scene.add(_node("a"))
    with pytest.raises(SceneError, match="unknown node 'zz'"):
        scene.add(Edge("a", "zz"))
    with pytest.raises(SceneError):
        scene.node("missing")
    with pytest.raises(SceneError):
        scene.add("not an item")  # type: ignore[arg-type]


def test_iteration_yields_paint_order():
    scene = Scene(100, 100).add(
        _node("a"), Note(Point(1, 1), "n"), Group("g", Box(0, 0, 90, 90)), Edge(Point(0, 0), "a")
    )
    kinds = [type(item).__name__ for item in scene]
    assert kinds == ["Group", "Edge", "Node", "Note"]
