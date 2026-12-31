"""The dashed arrows from a loss to the models or modules it trains (``params[TRAINS]``), drawn
around a finished figure.

Into the model right beside the loss (the nearest thing on its left) an arrow goes *over the
top*: out of the loss's side, up past what stands above it, along above the frame and down into
it — a short counterclockwise loop (GAN loss → discriminator). Into any other it goes
*underneath*: down to a lane of its own under the figure, along it, and up into the frame from
below. Where something stands in the way it leaves the loss, or enters the frame, by the side
instead, through the nearest gap. So no arrow passes through a box or another model's frame, or
runs along a wire.
"""

from __future__ import annotations

import dataclasses
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

from tensorgami.ir import TRAINS, Graph
from tensorgami.layout.label_places import Stretch, alone, stretches
from tensorgami.layout.tracks import CLEAR
from tensorgami.render.text import TextMeasurer
from tensorgami.scene import Box, Edge, Group, Point, Side
from tensorgami.style import Font
from tensorgami.vocabulary import EdgeKind

LANE = 10.0  # between the lanes under the figure
UNDER = 20.0  # from the figure to the first of them: a name fits in between
ASIDE = 14.0  # from a box to an arrow running beside it


@dataclass(frozen=True)
class _Room:
    """What an arrow keeps clear of: how far from every box, and from the wires that run its
    way; and how far apart the places are at which this is tried."""

    pad: float = 8.0
    apart: float = CLEAR
    step: float = 8.0


ENOUGH, TIGHT = _Room(), _Room(4.0, 4.0, 4.0)


def training_arrows(
    graph: Graph,
    boxes: Mapping[str, Box],
    frames: Sequence[Group],
    wires: Sequence[Stretch],
    bottom: float,
    font: Font,
    measurer: TextMeasurer,
) -> list[Edge]:
    """The arrows of all losses in a figure that ends at ``bottom``. Where several losses train
    one model, each arrow is named."""
    return _Arrows(graph, boxes, frames, wires, bottom, font, measurer).draw()


class _Arrows:
    def __init__(
        self,
        graph: Graph,
        boxes: Mapping[str, Box],
        frames: Sequence[Group],
        wires: Sequence[Stretch],
        bottom: float,
        font: Font,
        measurer: TextMeasurer,
    ) -> None:
        self.graph, self.boxes, self.bottom = graph, boxes, bottom
        self.font, self.measurer = font, measurer
        self.frames = {f.id: f.box for f in frames}
        self.wires = wires
        self.arrows: list[Edge] = []
        self.lanes = self.overs = 0  # used so far

    def draw(self) -> list[Edge]:
        trains = [(n, gid) for n in self.graph.nodes for gid in n.params.get(TRAINS, ())]
        losses = Counter(gid for _, gid in trains)
        for node, gid in trains:
            target = self.frames.get(gid) or self._bounds(gid)
            if target is None:
                continue
            source = self.boxes[node.id]
            enclosing = {gid, *(g.id for g in self.graph.ancestors(gid))}
            others = [box for f, box in self.frames.items() if f not in enclosing]
            taken = [s for a in self.arrows if a.source != node.id for s in self._stretches(a)]
            way = _Way([*self.boxes.values(), *others], [*self.wires, *taken])
            label = node.label if losses[gid] > 1 else ""  # which loss is which
            arrow = self._over_the_top(node.id, source, target, way, label)
            self.arrows.append(arrow or self._underneath(node.id, source, target, way, label))
        return self._spread_labels()

    def _bounds(self, group_id: str) -> Box | None:
        """The box around a group's nodes (a group without a frame)."""
        under = [self.boxes[n.id] for n in self.graph.nodes_under(group_id) if n.id in self.boxes]
        return Box.union(under) if under else None

    def _stretches(self, arrow: Edge) -> Iterator[Stretch]:
        start = self.boxes[arrow.source].anchor(arrow.exit)
        return stretches([start, *arrow.via, arrow.target])

    # ------------------------------------------------------------------ routes

    def _over_the_top(
        self, loss: str, source: Box, target: Box, way: _Way, label: str
    ) -> Edge | None:
        """Out of the loss's right side, up past everything above it, left above the target
        and down into its top — or ``None`` unless the target is the nearest thing on the
        loss's left (no other model or box in between) and the way is clear."""
        if source.x < target.right:
            return None
        if any(b.x >= target.right - 1 and b.right <= source.x + 1 for b in way.boxes):
            return None  # it would jump over another model: the route underneath reads better
        out = source.right + ASIDE + 8 * self.overs
        enter = target.right - 24 - 10 * self.overs
        spanned = [b for b in way.boxes if b.right > enter - 12 and b.x < out + 12]
        top = min([target.y, *(b.y for b in spanned if b.bottom > target.y - 1)])
        top -= ASIDE + 8 * self.overs
        via = (Point(out, source.cy), Point(out, top), Point(enter, top))
        if top < 8 or not way.clear(*via, Point(enter, target.y), room=_Room(pad=2.0)):
            return None
        self.overs += 1
        at = Point(enter + 6 + self._width(label) / 2, top - self.font.size)
        return self._edge(loss, Side.RIGHT, via, Point(enter, target.y), label, at)

    def _underneath(self, loss: str, source: Box, target: Box, way: _Way, label: str) -> Edge:
        """Down to the next lane under the figure, along it and up into the target."""
        lane = self.bottom + UNDER + LANE * self.lanes
        self.lanes += 1
        side, down = self._down(source, lane, way)
        *up, end = self._up(target, lane, way)
        if end.y == target.bottom:  # rising into it: beside the arrow head
            at = Point(end.x + 6 + self._width(label) / 2, end.y + UNDER / 2)
        else:
            beyond = 6 + self._width(label) / 2
            at = Point(end.x + (beyond if end.x > target.cx else -beyond), end.y - self.font.size)
        return self._edge(loss, side, (*down, *up), end, label, at)

    def _down(self, source: Box, lane: float, way: _Way) -> tuple[Side, list[Point]]:
        """From the loss to its lane: straight down, or past what stands below it: out of its
        right side into the nearest gap, or through the space below it."""
        start, right = source.anchor(Side.BOTTOM), source.anchor(Side.RIGHT)
        straight = [Point(start.x, lane)]
        if way.clear(start, *straight):
            return Side.BOTTOM, straight
        for room, distance in self._gaps():
            for x in (right.x + distance, source.x - distance):
                if not way.clear(Point(x, source.bottom + 10), Point(x, lane), room=room):
                    continue
                out = [Point(x, right.y), Point(x, lane)]
                if x > right.x and way.clear(right, *out, room=room):
                    return Side.RIGHT, out
                for k in range(4):
                    y = source.bottom + 10 + room.step * k
                    out = [Point(start.x, y), Point(x, y), Point(x, lane)]
                    if way.clear(start, *out, room=room):
                        return Side.BOTTOM, out
        return Side.BOTTOM, straight

    def _up(self, target: Box, lane: float, way: _Way) -> list[Point]:
        """From a lane into the target: from below, nearest its middle, or into its left or
        right side, from the nearest gap beside it."""
        ends = [a.target.x for a in self.arrows]
        for room in (ENOUGH, TIGHT):
            for x in _from_the_middle(target.cx, target.w / 2 - 12, room.step):
                up = [Point(x, lane), Point(x, target.bottom)]
                if all(abs(x - other) >= LANE for other in ends) and way.clear(*up, room=room):
                    return up
        for room, distance in self._gaps():
            for side, x in (target.x, target.x - distance), (target.right, target.right + distance):
                if way.clear(Point(x, lane), Point(x, target.bottom), room=room):
                    for y in _from_the_middle(target.cy, target.h / 2 - 8, room.step):
                        up = [Point(x, lane), Point(x, y), Point(side, y)]
                        if way.clear(*up, room=room):
                            return up
        x = min(box.x for box in self.boxes.values()) - ASIDE  # no way is clear: on the left
        return [Point(x, lane), Point(x, target.cy), Point(target.x, target.cy)]

    def _gaps(self) -> Iterator[tuple[_Room, float]]:
        """How far beside a box to look for a gap, up to past everything: for one with enough
        room, and then for any."""
        width = Box.union([*self.boxes.values(), *self.frames.values()]).w + 2 * ASIDE
        for room in (ENOUGH, TIGHT):
            for k in range(int(width // room.step) + 1):
                yield room, room.pad + 6 + room.step * k

    # ------------------------------------------------------------------ labels

    def _width(self, text: str) -> float:
        return self.measurer.width(text, self.font)

    @staticmethod
    def _edge(
        loss: str, side: Side, via: Sequence[Point], end: Point, label: str, at: Point
    ) -> Edge:
        return Edge(
            loss,
            end,
            EdgeKind.TRAINING,
            side,
            via=tuple(via),
            label=label,
            label_at=at if label else None,
        )

    def _spread_labels(self) -> list[Edge]:
        """Labels of arrows rising into the same box side by side: the leftmost labelled on
        its left, the others on their right, each a line lower, so no two overlap. The first
        line fits between the box and the lanes underneath."""
        by_end: dict[float, list[int]] = defaultdict(list)
        for i, a in enumerate(self.arrows):
            if a.label:
                by_end[round(a.target.y, 1)].append(i)
        spread, size = list(self.arrows), self.font.size
        for indices in by_end.values():
            indices.sort(key=lambda i: spread[i].target.x)
            for k, i in enumerate(indices):
                a = spread[i]
                dx = 6 + self._width(a.label) / 2
                dx = -dx if k == 0 and len(indices) > 1 else dx
                dy = UNDER / 2 + (size + 4) * max(k - 1, 0)
                spread[i] = dataclasses.replace(a, label_at=a.target.offset(dx, dy))
        return spread


class _Way:
    """What an arrow has to keep clear of: boxes, other models' frames, and wires."""

    def __init__(self, boxes: list[Box], wires: list[Stretch]) -> None:
        self.boxes, self._wires = boxes, wires

    def clear(self, *points: Point, room: _Room = ENOUGH) -> bool:
        """Is there room for an arrow along these points?"""
        return all(
            alone(a, b, self._wires, room.apart)
            and not any(_crosses(a, b, box, room.pad) for box in self.boxes)
            for a, b in pairwise(points)
        )


def _crosses(a: Point, b: Point, box: Box, pad: float) -> bool:
    """Does an axis-aligned segment pass through a box, or beside it within ``pad``? To start or
    end at its border is not to pass."""
    if abs(a.x - b.x) < 0.5:
        low, high = sorted((a.y, b.y))
        return box.x - pad < a.x < box.right + pad and low < box.bottom - 1 and high > box.y + 1
    low, high = sorted((a.x, b.x))
    return box.y - pad < a.y < box.bottom + pad and low < box.right - 1 and high > box.x + 1


def _from_the_middle(middle: float, reach: float, step: float) -> Iterator[float]:
    """Places on both sides of the middle, the nearest first."""
    for k in range(int(max(reach, 0.0) // step) + 1):
        yield middle - step * k
        yield middle + step * k
