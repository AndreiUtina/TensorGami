"""Geometric invariants every layout must satisfy (shared by the layout tests)."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Sequence
from itertools import combinations

from tensorgami.ir import Graph
from tensorgami.layout.label_places import Stretch, stretches
from tensorgami.render import default_painters
from tensorgami.render.edges import EdgeRouter
from tensorgami.render.groups import caption_boxes
from tensorgami.render.text import HeuristicTextMeasurer
from tensorgami.scene import Box, Edge, Node, Point, Scene
from tensorgami.style import TextRole, Theme

EPS = 0.5
APART = 3.0  # lines closer than this look like one
BORDER = 8.0  # between any wire and the edge of the figure

Wires = list[tuple[Edge, list[Point]]]
Line = tuple[*Stretch, int]  # a straight part of a wire, and the wire's place in the list


def overlap(a: Box, b: Box, pad: float = 0.0) -> bool:
    return (
        a.x < b.right - pad
        and b.x < a.right - pad
        and a.y < b.bottom - pad
        and b.y < a.bottom - pad
    )


def inside(inner: Box, outer: Box) -> bool:
    return (
        inner.x >= outer.x - EPS
        and inner.y >= outer.y - EPS
        and inner.right <= outer.right + EPS
        and inner.bottom <= outer.bottom + EPS
    )


def routes(scene: Scene, theme: Theme) -> list[tuple]:
    router = EdgeRouter(scene, theme, default_painters())
    return [(edge, router.route(edge)) for edge in scene.edges]


def wires(scene: Scene, theme: Theme) -> Wires:
    """The edges of the figure itself, without the samples in its legend."""
    return [
        (edge, path)
        for edge, path in routes(scene, theme)
        if not (isinstance(edge.source, str) and edge.source.startswith("legend:"))
    ]


def without_common_end(p: Sequence[Point], q: Sequence[Point]) -> tuple[list, list]:
    """Two wires without the stretch on which they run together into one target."""
    p, q = list(p), list(q)
    while len(p) > 1 and len(q) > 1 and _distance(p[-1], q[-1]) < 0.01:
        (a, end), (b, _) = p[-2:], q[-2:]
        long, other = _distance(a, end), _distance(b, end)
        same_way = _distance(_toward(end, a, 1.0), _toward(end, b, 1.0)) < 0.1  # or nearly so
        if not same_way:
            break
        run = min(long, other)
        for path, at, length in ((p, a, long), (q, b, other)):
            path[-1] = _toward(end, at, run)
            if length <= run + 0.01:
                path.pop()
    return p, q


def _distance(a: Point, b: Point) -> float:
    return abs(a.x - b.x) + abs(a.y - b.y)


def _toward(a: Point, b: Point, by: float) -> Point:
    t = by / max(_distance(a, b), 1e-9)
    return Point(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)


def _on_one_line(p: Sequence[Point], q: Sequence[Point]) -> str:
    """Where two wires run on one line, if they do."""
    others = list(stretches(q))
    for level, line, low, high in stretches(p):
        for other_level, other, start, end in others:
            if level == other_level and abs(line - other) < APART:
                together = min(high, end) - max(low, start)
                if together > 2:
                    return f"for {together:.0f} px at {'y' if level else 'x'} = {line:.0f}"
    return ""


def _lines(found: Wires) -> list[Line]:
    """The straight parts of all wires, sorted by direction and line."""
    return sorted((*s, i) for i, (_, path) in enumerate(found) for s in stretches(path))


def check_tracks(found: Wires, lines: list[Line], graph: Graph) -> None:
    """Every tensor has lines of its own: the wires of two never run on one line, unless they
    end at the same place and join on the way there."""
    ports: dict[tuple, set[int]] = defaultdict(set)
    for e in graph.edges:
        ports[e.source, e.target].add(e.source_port)
    carries = [  # what each wire carries
        (edge.source, frozenset(ports[edge.source, edge.target]))
        if isinstance(edge.source, str)
        else i
        for i, (edge, _) in enumerate(found)
    ]
    pairs = set()
    for n, (level, line, low, high, i) in enumerate(lines):
        for other_level, other, start, end, j in lines[n + 1 :]:
            if other_level != level or other - line >= APART:
                break
            if min(high, end) - max(low, start) > 2 and carries[i] != carries[j]:
                pairs.add((min(i, j), max(i, j)))
    for i, j in sorted(pairs):
        (a, p), (b, q) = found[i], found[j]
        if a.source == b.source and (
            ports[a.source, a.target] & ports[b.source, b.target]
            or not isinstance(a.target, str)  # one loss and all that it trains
        ):
            continue
        if isinstance(a.target, str) and a.target == b.target:
            p, q = without_common_end(p, q)
        where = _on_one_line(p, q)
        assert not where, f"{a.source}→{a.target} and {b.source}→{b.target} share a line {where}"


def check_clear_of_boxes(found: Wires, lines: list[Line], nodes: dict[str, Node]) -> None:
    """No wire passes through a box, nor back through one that it joins."""
    for edge, path in found:
        for nid in {edge.source, edge.target} & nodes.keys():
            box = nodes[nid].box.inflate(-1)
            for level, line, low, high in list(stretches(path))[1:-1]:
                way = Box(low, line, high - low, 0) if level else Box(line, low, 0, high - low)
                assert not overlap(way, box), f"{edge.source}→{edge.target} runs through {nid}"
    for nid, node in nodes.items():
        box = node.box.inflate(-1)
        for level, (low, high), (start, end) in (
            (True, (box.y, box.bottom), (box.x, box.right)),
            (False, (box.x, box.right), (box.y, box.bottom)),
        ):
            first = bisect_right(lines, (level, low, math.inf))
            for _, _, a, b, i in lines[first : bisect_left(lines, (level, high))]:
                edge = found[i][0]
                ends = {edge.source, edge.target} if isinstance(edge.source, str) else {nid}
                assert nid in ends or not (a < end and b > start), (
                    f"edge {edge.source}→{edge.target} crosses node {nid}"
                )


def _shapes(theme: Theme, found: Wires) -> list[tuple[Edge, Box]]:
    """The wires that a tensor shape is written beside, each with the box of that text."""
    font, measurer = theme.font(TextRole.ANNOTATION), HeuristicTextMeasurer()
    shapes = []
    for edge, _ in found:
        if edge.label and edge.label_at:
            size = (measurer.width(edge.label, font), font.size * 1.2)
            w, h = size[::-1] if edge.label_upright else size
            shapes.append((edge, Box.centered(edge.label_at.x, edge.label_at.y, w, h)))
    return shapes


def check_labels(scene: Scene, theme: Theme, found: Wires) -> None:
    """No tensor shape covers a box, a frame's title or another shape, or leaves the page."""
    labels = [(edge.label, box) for edge, box in _shapes(theme, found)]
    page = Box(0, 0, scene.width, scene.height)
    measurer = HeuristicTextMeasurer()
    captions = [box for g in scene.groups for box in caption_boxes(g, theme, measurer)]
    for text, box in labels:
        assert inside(box, page), f"the shape {text} leaves the page"
        for n in scene.nodes:
            assert not overlap(box, n.box, pad=1), f"the shape {text} covers the box {n.id}"
        for caption in captions:
            assert not overlap(box, caption, pad=1), f"the shape {text} covers a title"
    for (text, box), (other, other_box) in combinations(labels, 2):
        assert not overlap(box, other_box, pad=1), f"the shapes {text} and {other} overlap"


def check_patches(scene: Scene, theme: Theme) -> None:
    """The patch behind a tensor shape hides no edge of a box and no wire of another tensor. (It
    may have to where they are dense, so this is no part of :func:`check_scene`.)"""
    found = wires(scene, theme)
    lines = _lines(found)
    for edge, text in _shapes(theme, found):
        patch = text.inflate(theme.metrics.label_halo)
        for n in scene.nodes:
            assert not overlap(patch, n.box, pad=0.5), f"{edge.label} hides an edge of {n.id}"
        for level, (low, high), (start, end) in (
            (True, (patch.y, patch.bottom), (patch.x, patch.right)),
            (False, (patch.x, patch.right), (patch.y, patch.bottom)),
        ):
            first = bisect_right(lines, (level, low, math.inf))
            for _, _, a, b, i in lines[first : bisect_left(lines, (level, high))]:
                other = found[i][0]
                assert other.source == edge.source or not (a < end and b > start), (
                    f"{edge.label} hides a part of {other.source}→{other.target}"
                )


def check_scene(scene: Scene, graph: Graph, theme: Theme, *, monotonic: str | None = None):
    """Assert the layout invariants; ``monotonic`` ('x' or 'y') checks the flow direction of
    forward edges when rows are not wrapped."""
    nodes = {n.id: n for n in scene.nodes if not n.id.startswith("legend:")}
    assert set(nodes) == {n.id for n in graph.nodes}
    boxes = [n.box for n in nodes.values()]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert not overlap(a, b), f"overlapping boxes {a} {b}"

    frames = {g.id: g.box for g in scene.groups}
    for node in graph.nodes:
        chain = [node.group, *(a.id for a in graph.ancestors(node.group))]
        for gid in chain:
            if gid in frames:
                assert inside(nodes[node.id].box, frames[gid]), f"{node.id} outside frame {gid}"
    for gid, frame in frames.items():
        members = {n.id for n in graph.nodes_under(gid)}
        for nid, n in nodes.items():
            if nid not in members:
                assert not overlap(n.box, frame, pad=1), f"{nid} cuts frame {gid}"

    for x, y in ((scene.width, scene.height),):
        assert all(b.right <= x + EPS and b.bottom <= y + EPS for b in boxes)

    loops = sum(e.source == e.target for e in graph.edges)
    assert len(scene.edges) >= len(graph.edges) - loops  # legend adds sample edges
    found = wires(scene, theme)
    lines = _lines(found)
    check_clear_of_boxes(found, lines, nodes)
    check_tracks(found, lines, graph)
    check_labels(scene, theme, found)
    for edge, path in found:
        low = min(min(p.x, p.y, scene.width - p.x, scene.height - p.y) for p in path)
        assert low > BORDER - EPS, f"{edge.source}→{edge.target} runs {low:.1f} px from the border"
    for edge, path in routes(scene, theme):
        for a, b in zip(path, path[1:], strict=False):
            aslant = min(abs(a.x - b.x), abs(a.y - b.y))
            assert aslant < EPS + 0.01, f"diagonal segment {a}→{b}"
        last = abs(path[-1].x - path[-2].x) + abs(path[-1].y - path[-2].y)
        assert last > EPS, f"edge {edge.source}→{edge.target} ends with a zero-length segment"
        if monotonic and isinstance(edge.source, str):  # not loops and legend samples
            coords = [getattr(p, monotonic) for p in path]
            assert all(q >= p - EPS for p, q in zip(coords, coords[1:], strict=False)), (
                f"edge {edge.source}→{edge.target} runs backwards: {coords}"
            )
