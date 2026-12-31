"""Where the tensor shapes stand: beside the wires they belong to.

The usual place is above the first level stretch of a wire that is long enough (in a top →
bottom figure: right of the first upright one). If a box, another text, the wire of another
tensor or the border of a frame is in the way there, the shape moves along its wire, to the wire's
other side or on to its next stretch. If it has to, it interrupts a border or a wire; but it never
covers a box or a text. Where nothing else is left, the shape is left out. The names of training
arrows find their places in the same way.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Hashable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import pairwise

from tensorgami.scene import Box, Point

CELL = 128.0  # boxes are looked up in a grid of such squares
#: what it costs to cover a box or text, to cut another tensor's wire or its own, or a border
COVERS, CUTS, TOUCHES, CROSSES = 100.0, 10.0, 2.0, 1.0
CLEAR = 4.0  # between a shape and the ends of the stretch it stands on
LINE = 1.2  # the height of a line of text, in font sizes
MOST = 16  # places tried on one side of a stretch

FRAME = object()  # what the lines of a frame's border carry

Stretch = tuple[bool, float, float, float]  # level?, the line it is on, from, to


def stretches(path: Sequence[Point]) -> Iterator[Stretch]:
    """The straight parts of a wire."""
    for a, b in pairwise(path):
        if abs(a.y - b.y) < abs(a.x - b.x):
            yield True, a.y, min(a.x, b.x), max(a.x, b.x)
        else:
            yield False, a.x, min(a.y, b.y), max(a.y, b.y)


def alone(a: Point, b: Point, wires: Iterable[Stretch], apart: float) -> bool:
    """Would a line from ``a`` to ``b`` keep ``apart`` from the wires that run its way?"""
    ((level, line, low, high),) = stretches((a, b))
    return not any(
        way == level and abs(other - line) < apart and start < high and end > low
        for way, other, start, end in wires
    )


def _meet(a: Box, b: Box) -> bool:
    return a.x < b.right and b.x < a.right and a.y < b.bottom and b.y < a.bottom


class Surroundings:
    """What is already in a figure of the given size: boxes, texts, frames, and wires by tensor.
    Behind each text is a patch, ``patch`` px larger on every side, that hides what is there."""

    def __init__(self, page: Box, patch: float = 0.0) -> None:
        self._page, self._patch = page, patch
        self._cells: dict[tuple[int, int], list[Box]] = defaultdict(list)
        #: wires as straight stretches: (line, from, to, tensor), sorted when first needed
        self._level: list[tuple[float, float, float, Hashable]] = []
        self._upright: list[tuple[float, float, float, Hashable]] = []
        self._sorted = True

    def add(self, *boxes: Box) -> None:
        for box in boxes:
            for cell in self._cells_of(box):
                self._cells[cell].append(box)

    def add_wire(self, path: Sequence[Point], tensor: Hashable) -> None:
        for level, line, start, end in stretches(path):
            (self._level if level else self._upright).append((line, start, end, tensor))
        self._sorted = False

    def add_frame(self, box: Box) -> None:
        a, c = Point(box.x, box.y), Point(box.right, box.bottom)
        self.add_wire((a, Point(c.x, a.y), c, Point(a.x, c.y), a), FRAME)

    def add_cards(self, box: Box, out: float) -> None:
        """The edge of the last card behind a frame, ``out`` px to the right and below."""
        a, c = Point(box.x + out, box.bottom + out), Point(box.right + out, box.y + out)
        self.add_wire((a, Point(c.x, a.y), c), FRAME)

    @staticmethod
    def _cells_of(box: Box) -> Iterator[tuple[int, int]]:
        for i in range(int(box.x // CELL), int(box.right // CELL) + 1):
            for j in range(int(box.y // CELL), int(box.bottom // CELL) + 1):
                yield i, j

    def _lines(self, level: bool, low: float, high: float) -> Iterator[tuple]:
        """The level or upright stretches on lines between ``low`` and ``high``."""
        if not self._sorted:
            self._level.sort(key=lambda s: s[:3])
            self._upright.sort(key=lambda s: s[:3])
            self._sorted = True
        lines = self._level if level else self._upright
        first = bisect_right(lines, low, key=lambda s: s[0])
        yield from lines[first : bisect_left(lines, high, key=lambda s: s[0])]

    def parts(self, stretch: Stretch, tensor: Hashable) -> list[tuple[float, float]]:
        """A stretch of a wire of ``tensor`` from end to end, and the parts it falls into where
        it enters or leaves a frame or another wire of the tensor branches off."""
        level, line, low, high = stretch
        cuts = [
            at
            for at, start, end, of in self._lines(not level, low, high)
            if (of is FRAME or of == tensor) and start <= line <= end
        ]
        parts = [(low, high)]
        return parts + list(pairwise((low, *cuts, high))) if cuts else parts

    def _through(self, box: Box) -> Iterator[Hashable]:
        """What the wires and borders that pass through a box carry."""
        for level, (low, high), (start, end) in (
            (True, (box.y, box.bottom), (box.x, box.right)),
            (False, (box.x, box.right), (box.y, box.bottom)),
        ):
            for _, a, b, of in self._lines(level, low, high):
                if a < end and b > start:
                    yield of

    def conflicts(self, box: Box, tensor: Hashable) -> tuple[int, int, int, int]:
        """How many boxes and texts a label of ``tensor`` would cover there (the edge of the
        page counts as one), and how many lines it would cut: wires of other tensors, its own
        wires, borders of frames. Its patch must not hide the wire of another tensor either, and
        where it hides the edge of a box, that counts as a border."""
        page = self._page
        outside = (
            box.x < page.x or box.y < page.y or box.right > page.right or box.bottom > page.bottom
        )
        text, patch = box.inflate(-1.0), box.inflate(self._patch)  # to touch is not to cover
        near = {b for cell in self._cells_of(patch) for b in self._cells.get(cell, ())}
        covered = sum(_meet(b, text) for b in near)
        edges = sum(_meet(b, patch) for b in near) - covered
        others = sum(of is not FRAME and of != tensor for of in self._through(patch))
        cut = list(self._through(text))
        return covered + outside, others, cut.count(tensor), cut.count(FRAME) + edges


@dataclass(frozen=True)
class Label:
    """A text to write beside a wire, and what the wire carries (it may touch that one)."""

    text: str
    path: Sequence[Point]
    width: float
    tensor: Hashable
    at: Point | None = None  # its usual place, if not the one of the style


@dataclass(frozen=True)
class LabelStyle:
    """How shapes are written: the font size, level or ``upright`` (reading bottom → top), and
    whether the figure runs left → right (``lr``)."""

    size: float
    upright: bool
    lr: bool

    def box(self, at: Point, width: float, upright: bool) -> Box:
        height = self.size * LINE
        return Box.centered(at.x, at.y, *((height, width) if upright else (width, height)))

    def usual(self, label: Label) -> tuple[Point, bool]:
        """Where a label's centre goes if nothing is in the way, and whether it is upright."""
        if label.at is not None:
            return label.at, False
        size, width, segments = self.size, label.width, list(pairwise(label.path))
        if self.lr and all(abs(a.x - b.x) < 0.5 for a, b in segments):  # an upright wire
            a, b = max(segments, key=lambda s: abs(s[1].y - s[0].y))
            return Point(a.x + 6 + width / 2, (a.y + b.y) / 2), False  # level, beside it
        if self.lr:
            along = size if self.upright else width  # the label's extent along x
            flat = [(a, b) for a, b in segments if abs(a.y - b.y) < 0.5] or segments
            fitting = [s for s in flat if abs(s[1].x - s[0].x) >= along + 2 * CLEAR]
            a, b = (fitting or sorted(flat, key=lambda s: -abs(s[1].x - s[0].x)))[0]
            if self.upright:  # standing on the line
                return Point((a.x + b.x) / 2, a.y - 4 - width / 2), True
            return Point((a.x + b.x) / 2, a.y - size / 2 - 4), False
        if all(abs(a.y - b.y) < 0.5 for a, b in segments):  # a level wire across the flow
            a, b = max(segments, key=lambda s: abs(s[1].x - s[0].x))
            return Point((a.x + b.x) / 2, a.y - size / 2 - 4), False  # above it
        rising = [(a, b) for a, b in segments if abs(a.x - b.x) < 0.5] or segments
        fitting = [s for s in rising if abs(s[1].y - s[0].y) >= size + 2 * CLEAR]
        a, b = (fitting or sorted(rising, key=lambda s: -abs(s[1].y - s[0].y)))[0]
        return Point(a.x + 6 + width / 2, (a.y + b.y) / 2), False

    def others(self, label: Label, around: Surroundings) -> Iterator[tuple[float, Point]]:
        """All other places along a wire, each with a cost: the lower, the closer to the usual. On
        a stretch hardly longer than the label, only its middle."""
        level_half = self.size / 2 if self.upright else label.width / 2  # half its extent along x
        upright_half = label.width / 2 if self.upright else self.size / 2  # and along y
        for k, stretch in enumerate(stretches(label.path)):
            level, line, *_ = stretch
            half = level_half if level else upright_half
            across = (
                4 + (upright_half if level else level_half) + (0 if level or self.upright else 2)
            )
            usual, other = (-across, across) if level else (across, -across)
            cost = 0.5 * k + (0.0 if level == self.lr else 0.5)
            for start, end in around.parts(stretch, label.tensor):
                if end - start < 2 * half:
                    continue
                middle = (start + end) / 2
                clear = min(CLEAR, middle - start - half)
                low, high = start + half + clear, end - half - clear
                count = min(int((high - low) / (2 * (half + CLEAR))), MOST) + 1
                along = [middle, *(low + i * (high - low) / count for i in range(count + 1))]
                for off, extra in ((usual, 0.0), (other, 0.25)):
                    for at in along:
                        far = 0.3 * abs(at - middle) / max(high - low, 1.0) + 1 - clear / CLEAR
                        spot = Point(at, line + off) if level else Point(line + off, at)
                        yield cost + extra + far, spot


def place_labels(
    labels: Sequence[Label], style: LabelStyle, around: Surroundings
) -> list[tuple[Point, bool] | None]:
    """A place for each label, as centre and whether it stands upright; ``None`` for one that
    would cover something everywhere. Those that can have their usual place get it first."""
    places: list[tuple[Point, bool] | None] = [None] * len(labels)
    left = []
    for i, label in enumerate(labels):
        at, upright = style.usual(label)
        box = style.box(at, label.width, upright)
        if any(around.conflicts(box, label.tensor)):
            left.append(i)
        else:
            places[i] = at, upright
            around.add(box)
    for i in left:
        label = labels[i]
        spots = [(0.0, *style.usual(label))]
        spots += [(cost, at, style.upright) for cost, at in style.others(label, around)]
        best, lowest = None, COVERS
        for cost, at, upright in sorted(spots, key=lambda spot: spot[0]):
            if cost >= lowest:
                break
            conflicts = around.conflicts(style.box(at, label.width, upright), label.tensor)
            costs = (COVERS, CUTS, TOUCHES, CROSSES)
            cost += sum(n * c for n, c in zip(conflicts, costs, strict=True))
            if cost < lowest:
                best, lowest = (at, upright), cost
        if best is not None:
            places[i] = best
            around.add(style.box(best[0], label.width, best[1]))
    return places
