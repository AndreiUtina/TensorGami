"""Tracks: in the gap between two columns, a line of its own for every tensor that turns there.

Wires run along the flow at the height of the boxes they join, and change height in the gaps
between the columns. If all of them turned in the middle of the gap, two tensors would share a
line, and a reader could not tell which end belongs to which. So each gets a track:

* a tensor that goes to several places turns once, on one track (a trunk with branches);
* tensors that all end at one box join on one track (a bus into the box);
* the order of the tracks keeps horizontal parts apart, then crosses as few wires as possible;
* where no order can do that (two wires changing places), one of them changes tracks half-way.

The same holds between two rows of boxes: "height" is then the position along the row. A wire
that turns in one such channel after the other, e.g. into the next row, has a *course*
(:class:`Courses`): layouts say which channels each edge takes and where these lie.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from itertools import pairwise

TRACK = 8.0  # between neighbouring tracks
CLEAR = 6.0  # ends closer than this would look like one line
STRAIGHT = 0.5  # a smaller change of height is none
ABOVE, BELOW = -math.inf, math.inf  # where a wire leaves a gap for the one between two rows
ROW = 1e6  # times its number, a row in a channel beside several rows: "heights" never drawn

Channel = tuple[str, Hashable]  # ("row", …): between two rows; any other: a gap along a row
Sides = tuple[str, str]  # on which sides of a channel a wire comes in and goes out
ACROSS: Sides = ("before", "after")  # to the next column, or down to the next row
BACK: Sides = ("before", "before")  # out on the side where it came in
UP: Sides = ("after", "before")  # to the row above
OVER: Sides = ("after", "after")  # from a row, along above it, and down into it again


@dataclass(frozen=True)
class Turn:
    """One tensor in a gap: the heights where it comes in from the column before and goes out
    to the column after, and any further ones its track has to ``reach`` (a border, say)."""

    before: tuple[float, ...] = ()
    after: tuple[float, ...] = ()
    reach: tuple[float, ...] = ()

    @property
    def span(self) -> tuple[float, float]:
        heights = (*self.before, *self.after, *self.reach)
        return min(heights), max(heights)


@dataclass(frozen=True)
class Tracks:
    """The tracks of one gap, numbered from the column before."""

    count: int = 0
    of: Mapping[Hashable, int] = field(default_factory=dict)  # tensor → its track
    #: a tensor that changes tracks half-way → (the height where it does, its second track)
    crossover: Mapping[Hashable, tuple[float, int]] = field(default_factory=dict)
    spans: tuple[tuple[float, float], ...] = ()  # the heights covered by each line

    @property
    def width(self) -> float:
        """From the first track to the last."""
        return TRACK * max(self.count - 1, 0)

    def moved(self, by: float) -> Tracks:
        """The same tracks after everything around the gap moved ``by`` in height."""
        return Tracks(
            self.count,
            self.of,
            {key: (height + by, track) for key, (height, track) in self.crossover.items()},
            tuple((low + by, high + by) for low, high in self.spans),
        )

    def crossed(self, low: float, high: float) -> bool:
        """Does any track pass between these heights?"""
        return any(a < high and b > low for a, b in self.spans)

    def turn(
        self, key: Hashable, start: float, end: float, sides: Sides = ACROSS
    ) -> list[tuple[int, float]]:
        """The corners of a tensor going from height ``start`` to ``end``: (track, height)."""
        if abs(end - start) < STRAIGHT:
            return []
        height, second = self.crossover.get(key, (0.0, self.of[key]))
        first, last = (  # beyond the gap's own heights: with the second half
            self.of[key] if side == "before" and not math.isinf(at) else second
            for side, at in zip(sides, (start, end), strict=True)
        )
        if first == last:
            return [(first, start), (first, end)]
        return [(first, start), (first, height), (last, height), (last, end)]


@dataclass(eq=False)
class _Line:
    """What occupies one track: a tensor, or a bus of several that end at one place."""

    keys: list[Hashable]
    before: set[float]
    after: set[float]
    reach: set[float]
    part: int = 0  # 1 and 2: the two halves of a tensor that changes tracks
    track: int = 0

    @property
    def low(self) -> float:
        return min(self.before | self.after | self.reach)

    @property
    def high(self) -> float:
        return max(self.before | self.after | self.reach)

    def precedes(self, other: _Line) -> bool:
        """It has to: where it comes in, the other goes out, and in the reverse order both
        would run on one line between the two tracks."""
        if self.keys is other.keys:  # the two halves of one tensor
            return self.part < other.part
        if self.part == 2 or other.part == 1:  # they meet at a height no other wire uses
            return False
        return any(abs(a - b) < CLEAR for a in self.before for b in other.after)

    def meets(self, other: _Line) -> bool:
        return self.low < other.high + CLEAR and other.low < self.high + CLEAR

    def crossings(self, other: _Line) -> int:
        """Wires crossed when this line stands before the other."""
        return sum(other.low < a < other.high for a in self.after) + sum(
            self.low < b < self.high for b in other.before
        )


def assign(turns: Mapping[Hashable, Turn]) -> Tracks:
    """A track for each tensor that changes height in the gap (``turns``, in drawing order)."""
    lines: list[_Line] = []
    buses: dict[float, _Line] = {}  # where several tensors end → the line they share
    for key, turn in turns.items():
        low, high = turn.span
        if high - low < STRAIGHT:
            continue
        only = len(turn.before) == len(turn.after) == 1 and not turn.reach  # and goes nowhere else
        end = round(turn.after[0], 1) if only else None
        if end in buses:
            buses[end].keys.append(key)
            buses[end].before |= set(turn.before)
            continue
        line = _Line([key], set(turn.before), set(turn.after), set(turn.reach))
        lines.append(line)
        if end is not None:
            buses[end] = line
    if not lines:
        return Tracks()
    if len(lines) > 1:
        occupied = {h for t in turns.values() for h in (*t.before, *t.after)}
        while cycle := _cycle(lines):
            lines = _split(lines, max(cycle, key=lambda line: line.high - line.low), occupied)
        lines = _ordered(lines)
    for i, line in enumerate(lines):
        line.track = max(
            (o.track + 1 for o in lines[:i] if o.meets(line) or o.precedes(line)), default=0
        )
    of, crossover = {}, {}
    for line in lines:
        for key in line.keys:
            if line.part != 2:
                of[key] = line.track
            else:
                crossover[key] = (next(iter(line.before)), line.track)
    return Tracks(
        max(line.track for line in lines) + 1,
        of,
        crossover,
        tuple((line.low, line.high) for line in lines),
    )


def _cycle(lines: list[_Line]) -> list[_Line]:
    """Lines that would each have to stand before the next, round in a circle."""
    after = {id(a): [b for b in lines if b is not a and a.precedes(b)] for a in lines}
    waiting = {id(a): 0 for a in lines}
    for following in after.values():
        for b in following:
            waiting[id(b)] += 1
    ready = [a for a in lines if not waiting[id(a)]]
    placed = set()
    while ready:
        a = ready.pop()
        placed.add(id(a))
        for b in after[id(a)]:
            waiting[id(b)] -= 1
            if not waiting[id(b)]:
                ready.append(b)
    left = [a for a in lines if id(a) not in placed]
    if not left:
        return []
    # every line left has another one left before it: go back until one comes up twice
    path, seen = [left[0]], {}
    while id(path[-1]) not in seen:
        seen[id(path[-1])] = len(path) - 1
        path.append(next(a for a in left if a is not path[-1] and a.precedes(path[-1])))
    return path[seen[id(path[-1])] : -1]


def _split(lines: list[_Line], line: _Line, occupied: set[float]) -> list[_Line]:
    """The line in two halves on tracks of their own, joined at a height no wire uses: where
    there is room between the others, within the line's own span if possible."""

    def quality(slot: tuple[float, float]) -> tuple[float, ...]:
        middle, room = sum(slot) / 2, slot[1] - slot[0]
        beyond = max(line.low - middle, middle - line.high, 0.0)
        return min(room, 2 * CLEAR), -beyond, room, -middle

    heights = sorted(occupied)
    slots = pairwise([heights[0] - 2 * CLEAR, *heights, heights[-1] + 2 * CLEAR])
    height = sum(max(slots, key=quality)) / 2
    occupied.add(height)
    first = _Line(line.keys, line.before, {height}, set(), part=1)
    second = _Line(line.keys, {height}, line.after, line.reach, part=2)
    at = next(i for i, other in enumerate(lines) if other is line)
    return [*lines[:at], first, second, *lines[at + 1 :]]


def _ordered(lines: list[_Line]) -> list[_Line]:
    """Every line after those that must precede it; otherwise the order with few crossings:
    greedily the line that crosses least when it comes next, then swapping neighbours."""
    n = len(lines)
    must = [[a is not b and a.precedes(b) for b in lines] for a in lines]
    cost = [[0 if a is b else a.crossings(b) for b in lines] for a in lines]
    score = [sum(cost[i][j] - cost[j][i] for j in range(n)) for i in range(n)]
    waiting = [sum(must[j][i] for j in range(n)) for i in range(n)]
    left, order = list(range(n)), []
    while left:
        i = min((k for k in left if not waiting[k]), key=lambda k: (score[k], k))
        left.remove(i)
        order.append(i)
        for j in left:
            score[j] -= cost[j][i] - cost[i][j]
            waiting[j] -= must[i][j]
    better = True
    while better:
        better = False
        for k in range(n - 1):
            i, j = order[k], order[k + 1]
            if not must[i][j] and cost[j][i] < cost[i][j]:
                order[k], order[k + 1] = j, i
                better = True
    return [lines[i] for i in order]


@dataclass(frozen=True)
class Step:
    """One turn on the course of an edge: the channel where it turns, and where it comes in and
    goes out. In a gap along a row these are heights, or ``ABOVE`` and ``BELOW`` the row; on the
    way past several rows, the first one and the one after the last (times ``ROW``); between two
    rows, positions along them (``None``: at its track in the gap before or after)."""

    channel: Channel
    start: float | None = None
    end: float | None = None
    sides: Sides = ACROSS


class Courses:
    """The courses of the edges of one block, and the tracks their tensors take.

    The layout sets ``steps`` and calls :meth:`turn_in_gaps`; knowing how many tracks each gap
    has, it places the columns and sets ``first``, where the first track of each gap runs. Then
    the same for the channels between the rows, with :meth:`turn_in_rows`."""

    def __init__(self, tensor: Callable[[int], Hashable]) -> None:
        self._tensor = tensor  # of an edge
        self.steps: Mapping[int, list[Step]] = {}  # edge → its course
        self.first: dict[Channel, float] = {}
        self._tracks: dict[Channel, Tracks] = {}

    def tracks(self, *channel: Hashable) -> Tracks:
        return self._tracks.get(channel, _NONE)

    def move(self, channel: Channel, by: float) -> None:
        """What the channel joins has moved, and with it the places where its wires turn."""
        self._tracks[channel] = self.tracks(*channel).moved(by)

    def turn_in_gaps(self, bounds: Callable[[Channel], tuple[float, float]]) -> None:
        """Assign the tracks in the gaps along the rows. ``bounds``: the heights a wire has to
        pass to leave the row, above and below."""
        turns: dict[Channel, dict] = defaultdict(dict)
        for index, steps in self.steps.items():
            for step in steps:
                if step.channel[0] == "row":
                    continue
                before, after, reach = turns[step.channel].setdefault(
                    self._tensor(index), (set(), set(), set())
                )
                above, below = bounds(step.channel)
                for height, side in zip((step.start, step.end), step.sides, strict=True):
                    if math.isinf(height):
                        reach.add(above if height == ABOVE else below)
                    else:
                        (before if side == "before" else after).add(height)
        self._assign(turns)

    def turn_in_rows(self) -> None:
        """Assign the tracks in the channels between the rows."""
        turns: dict[Channel, dict] = defaultdict(dict)
        for index, steps in self.steps.items():
            for n, step in enumerate(steps):
                if step.channel[0] == "row":
                    before, after = turns[step.channel].setdefault(
                        self._tensor(index), (set(), set())
                    )
                    for at, side in zip(self._ends(index, n), step.sides, strict=True):
                        (before if side == "before" else after).add(at)
        self._assign(turns)

    def _assign(self, turns: Mapping[Channel, dict]) -> None:
        for channel, of in turns.items():
            self._tracks[channel] = assign(
                {tensor: Turn(*(tuple(sorted(s)) for s in sides)) for tensor, sides in of.items()}
            )

    def _ends(self, index: int, n: int) -> tuple[float, float]:
        """Where along the flow an edge comes into its ``n``-th channel, one between two rows,
        and leaves it."""
        steps = self.steps[index]
        start, end = steps[n].start, steps[n].end
        if start is None:
            start = self._corners(index, n - 1)[-1][0]
        if end is None:
            end = self._corners(index, n + 1)[0][0]
        return start, end

    def _corners(self, index: int, n: int) -> list[tuple[float, float]]:
        """The corners of an edge in its ``n``-th channel, as (flow, cross)."""
        step = self.steps[index][n]
        tracks, first = self.tracks(*step.channel), self.first[step.channel]
        row = step.channel[0] == "row"
        start, end = self._ends(index, n) if row else (step.start, step.end)
        turn = tracks.turn(self._tensor(index), start, end, step.sides)
        at = [(first + TRACK * track, place) for track, place in turn]
        return [(place, line) for line, place in at] if row else at

    def corners(self, index: int) -> list[tuple[float, float]]:
        """All corners of an edge, as (flow, cross)."""
        course = (
            corner for n in range(len(self.steps[index])) for corner in self._corners(index, n)
        )
        return [(flow, cross) for flow, cross in course if abs(cross) < ROW]


_NONE = Tracks()
