"""The U layout for encoder–decoder models with nested skips (U-Net, pix2pix; step 11b).

A ``u-shape`` group becomes one block: a row per level, its encoder layers on the left
(right-aligned against the middle) and its decoder layers on the right (left-aligned from
the middle), so each skip is a short arrow across the middle; the bottleneck sits in a row of
its own below, centred. Encoder rows hand on downwards, decoder rows upwards, through the
space between the rows. The block is entered at the first encoder layer and left from the last
decoder layer, both on the top row, so the rest of the model continues on the same line. A
module with a frame stands in its row as one unit, entered and left at its ends. What enters
elsewhere, like the time step of a diffusion model, comes in on the left, goes down beside the
rows and along them to each of its readers. In a top → bottom figure the rows become columns.

Wires turn in channels (:mod:`tensorgami.layout.tracks`): the gap after a unit, ``("gap",
unit)``, or before the first one of a row, ``("start", row)``; the space above a row,
``("row", row)``; and the two sides of the block, ``("side", "enc")`` and ``("side", "dec")``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import pairwise

from tensorgami.ir import U_LEVEL, U_SIDE, USHAPE, VOLUME
from tensorgami.layout.layered import BLOCK_LAYOUTS, FC, SLACK, Room, Tensor, _Block, _Route, _Run
from tensorgami.layout.tracks import (
    ABOVE,
    ACROSS,
    BACK,
    BELOW,
    OVER,
    TRACK,
    UP,
    Channel,
    Courses,
    Step,
)
from tensorgami.style import TextRole

BUS = 8.0  # between the outermost wires above or below the rows and these
TURN = 10.0  # beside a unit: where its wires turn towards another row
LEAST = 0.3  # of the length of a row: the room each frame in it gets at least


class _UShape:
    def __init__(self, run: _Run, group_id: str) -> None:
        self.run = run
        # the units of the rows: boxes, and modules with a frame, each laid out inside it
        modules = {f"g:{c.id}": c for c in run.g.children(group_id)}
        self.unit = {n.id: n.id for n in run.g.members(group_id)}  # node → the unit holding it
        for key in modules:
            self.unit |= {n.id: key for n in run.g.nodes_under(key[2:])}
        sides: dict[int, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for node in sorted(self.unit, key=run.exec.get):
            unit, params = self.unit[node], run.g.node(node).params
            if all(unit not in units for units in sides[params[U_LEVEL]].values()):
                sides[params[U_LEVEL]][params[U_SIDE]].append(unit)
        self.levels = sorted(sides)
        self.rows = [sides[level] for level in self.levels]  # drawn rows; levels may be left out
        self.where = {
            unit: (k, side)
            for k, row in enumerate(self.rows)
            for side, units in row.items()
            for unit in units
        }
        self.lines = [[*row["enc"], *row["bottom"], *row["dec"]] for row in self.rows]
        self.size = {u: run.node_fc(u) for u in self.unit.values() if u not in modules}
        room = self._room(run.rooms[group_id])
        self.frames = {key: run.child(module, room) for key, module in modules.items()}
        self.size |= {key: (it.flow_size, it.cross_size) for key, it in self.frames.items()}
        self.gap_before: dict[str, Channel] = {}
        for k, units in enumerate(self.lines):
            self.gap_before[units[0]] = ("start", k)
            self.gap_before |= {b: ("gap", a) for a, b in pairwise(units)}
        self.flow = dict.fromkeys(self.size, 0.0)
        self.line = [0.0] * len(self.rows)  # the centre line of each row
        self.length = 0.0

    def _room(self, around: Room) -> Room:
        """The room for each frame: an equal share of what the boxes leave free in their row, so
        the U keeps to its own room. All frames get the same, so that equal ones look alike."""
        shapes: dict[tuple[str, str], list[str]] = defaultdict(list)
        for i, text in self.run.labels.items():
            shapes[self._ends(i)].append(text)
        shares = [around.wrap]
        for units in self.lines:
            boxes = [self.size[unit][0] for unit in units if unit in self.size]
            if frames := len(units) - len(boxes):
                gaps = [self.run.gap_beside(shapes[pair]) for pair in pairwise(units)]
                shares.append((around.wrap - sum(boxes) - sum(gaps)) / frames)
        share = max(min(shares), LEAST * around.wrap)
        return Room(share, SLACK * share)

    def solve(self) -> _Block:
        self._sort_edges()
        self.courses = Courses(self.run.tensor)
        self._set_courses()
        self._spread_exits()
        self._set_courses()  # with the places where the wires leave their boxes
        self.courses.turn_in_gaps(self._beyond)
        self._place_flow()
        self._set_courses()  # with the places along the flow
        self.courses.turn_in_rows()
        self._place_rows()
        self._set_courses()  # with the heights, too
        return self._compose()

    def _sort_edges(self) -> None:
        self.entering, self.leaving, self.internal = [], [], []
        for i, e in enumerate(self.run.g.edges):
            a, b = self.unit.get(e.source), self.unit.get(e.target)
            if a and b and a != b:
                self.internal.append(i)
            elif b and not a:
                self.entering.append(i)
            elif a and not b:
                self.leaving.append(i)
        self.direct = self._direct_in()  # straight in at the first unit of the top row, or …
        self.direct |= {i for i in self.leaving if self._ends(i)[0] == self.lines[0][-1]}

    def _direct_in(self) -> set[int]:
        """Of the tensors that enter the first unit at the same place, one goes straight there:
        the image rather than the time step, which has other places to go to."""
        tensor, direct = self.run.tensor, {}
        others = Counter(tensor(i) for i in self.entering)
        first = [i for i in self.entering if self._ends(i)[1] == self.lines[0][0]]
        for i in sorted(first, key=lambda i: others[tensor(i)]):
            direct.setdefault(self._height(i, out=False), tensor(i))
        return {i for i in first if direct[self._height(i, out=False)] == tensor(i)}

    # ------------------------------------------------------------------ units

    def _ends(self, index: int) -> tuple[str, str]:
        e = self.run.g.edges[index]
        return self.unit.get(e.source, ""), self.unit.get(e.target, "")

    def _is_volume(self, unit: str) -> bool:
        return unit not in self.frames and VOLUME in self.run.g.node(unit).params

    def _axis(self, unit: str) -> float:
        """How far below its top a frame meets the line of its row: at the wire that comes in
        from the unit before."""
        it = self.frames[unit]
        paths = it.block.in_paths
        if main := [path for i, path in paths.items() if self._ends(i)[0]] or list(paths.values()):
            return it.inner[1] + main[0][0][1]
        ends = [path[-1][1] for path in it.block.out_paths.values()]
        return it.inner[1] + (ends[0] if ends else it.block.cross / 2)

    def _extent(self, unit: str) -> tuple[float, float]:
        """How far a unit reaches above and below the line of its row."""
        if unit in self.frames:
            above = self._axis(unit)
            return above, self.size[unit][1] - above
        if self._is_volume(unit):
            return self.run.volume_extent(unit)
        return self.size[unit][1] / 2, self.size[unit][1] / 2

    def _cx(self, unit: str) -> float:
        return self.flow[unit] + self.size[unit][0] / 2

    def _height(self, index: int, *, out: bool) -> float:
        """The height at which an edge leaves (enters) its unit along the flow: a box's middle,
        or where its path crosses the frame."""
        unit = self._ends(index)[0 if out else 1]
        line = self.line[self.where[unit][0]]
        if unit not in self.frames:
            return line + (self.run.exits.get(index, 0.0) if out else 0.0)
        it = self.frames[unit]
        paths = it.block.out_paths if out else it.block.in_paths
        return line + it.inner[1] + paths[index][-1 if out else 0][1] - self._axis(unit)

    # ------------------------------------------------------------------ courses

    def _spread_exits(self) -> None:
        """Where other wires use the same side of a box, a tensor leaves it beside the middle,
        toward the place it goes to. The middle is for what comes in there, or goes straight on
        to the next unit, or else for the first output."""
        run, order = self.run, {}
        for units in self.rows:  # how far to the right a unit stands, roughly
            order |= {unit: k - len(units["enc"]) for k, unit in enumerate(units["enc"])}
            order |= {unit: k + 1 for k, unit in enumerate(units["dec"])}
        entered = {(self._ends(i)[1], sides[1]) for i, sides in self.sides.items()}
        outputs: dict[tuple[str, str], dict[Tensor, float]] = defaultdict(dict)
        for i in [*self.internal, *self.leaving]:
            (a, b), side = self._ends(i), self.sides[i][0]
            if a in self.frames:
                continue
            toward = order.get(b, 0) - order.get(a, 0) if b else len(order)  # out: to the right
            if side == "flow_end":  # straight on, or (from a volume) down beside it
                toward = 0 if i in self.direct or self.gap_before.get(b) == ("gap", a) else 1
            outputs[a, side][run.tensor(i)] = toward
        exits: dict[tuple[str, Tensor], float] = {}
        for (unit, side), to in outputs.items():
            tensors: list[Tensor | None] = sorted(to, key=lambda t: (to[t], t[1]))
            if taken := (unit, side) in entered:
                tensors.insert(sum(at < 0 for at in to.values()), None)
                main = tensors.index(None)
            else:
                main = tensors.index(min(tensors, key=lambda t: (to[t] != 0, t[1])))
            places = run.side_by_side(unit, side, len(tensors), main, fixed=taken)
            exits |= {(side, t): at for t, at in zip(tensors, places, strict=True)}
        run.exits |= {
            i: exits[self.sides[i][0], run.tensor(i)]
            for i in [*self.internal, *self.leaving]
            if self._ends(i)[0] not in self.frames
        }

    def _set_courses(self) -> None:
        """The courses of all edges between the units as these stand now, and the sides by
        which they leave and enter their boxes."""
        self.sides: dict[int, tuple[str, str]] = dict.fromkeys(
            self.direct, ("flow_end", "flow_start")
        )
        steps = {i: self._between(i) for i in self.internal}
        # where each tensor comes in: at the height of the first unit, or into a channel
        self.straight: dict[Tensor, float] = {}
        self.highest: dict[Tensor, Channel] = {}
        for i in self.entering:
            if i in self.direct:
                self.straight[self.run.tensor(i)] = self._height(i, out=False)
            else:
                channel = self._channel(i)
                self.highest[self.run.tensor(i)] = min(
                    channel, self.highest.get(self.run.tensor(i), channel)
                )
        steps |= {i: self._enter(i) for i in self.entering if i not in self.direct}
        steps |= {i: self._leave(i) for i in self.leaving if i not in self.direct}
        self.courses.steps = steps

    def _out(self, index: int, to: float) -> tuple[list[Step], float | None, str]:
        """From an edge's unit to the space above or below its row: from a box by its own top or
        bottom, from a frame (or a volume, whose name is written below) at the end, turning
        beside it. The steps, the place along the flow, and the side of the box."""
        unit = self._ends(index)[0]
        if unit in self.frames or (to == BELOW and self._is_volume(unit)):
            return [Step(("gap", unit), self._height(index, out=True), to)], None, "flow_end"
        at = self._cx(unit) + self.run.exits.get(index, 0.0)
        return [], at, "cross_before" if to == ABOVE else "cross_after"

    def _in(self, index: int, origin: float) -> tuple[list[Step], float | None, str]:
        """The same, from above or below the row into an edge's unit."""
        unit = self._ends(index)[1]
        if unit in self.frames:
            step = Step(self.gap_before[unit], origin, self._height(index, out=False))
            return [step], None, "flow_start"
        return [], self._cx(unit), "cross_before" if origin == ABOVE else "cross_after"

    def _between(self, index: int) -> list[Step]:
        """The course of an edge between two units."""
        a, b = self._ends(index)
        (i, _), (j, side) = self.where[a], self.where[b]
        if self.gap_before[b] == ("gap", a):  # along the row (a skip crosses the middle)
            self.sides[index] = ("flow_end", "flow_start")
            return [Step(("gap", a), *(self._height(index, out=out) for out in (True, False)))]
        to, origin = (BELOW if j > i else ABOVE), (ABOVE if j >= i else BELOW)
        first, start, exit_side = self._out(index, to)
        last, end, entry_side = self._in(index, origin)
        self.sides[index] = (exit_side, entry_side)
        above, below = (i + 1 if to == BELOW else i), (j if origin == ABOVE else j + 1)
        if above == below:  # to the next row, back up one, or over what stands in between
            sides = OVER if i == j else ACROSS if j > i else UP
            return [*first, Step(("row", above), start, end, sides), *last]
        across = ACROSS if below > above else UP
        beside = Step(("side", "dec" if side == "dec" else "enc"), *_through(across))
        return [
            *first,
            Step(("row", above), start, None, across),
            beside,
            Step(("row", below), None, end, across),
            *last,
        ]

    def _channel(self, index: int) -> Channel:
        """Between which rows an edge from outside comes to its unit: above it, but into a
        frame from below if it enters in the lower part."""
        unit = self._ends(index)[1]
        k = self.where[unit][0]
        below = unit in self.frames and self._height(index, out=False) > self.line[k] + 0.5
        return ("row", k + 1 if below else k)

    def _enter(self, index: int) -> list[Step]:
        """The course of an edge from outside: in on the left, where its tensor first comes to
        a row, down beside the rows, and along them to its unit."""
        channel, tensor = self._channel(index), self.run.tensor(index)
        above = channel[1] == self.where[self._ends(index)[1]][0]
        last, end, side = self._in(index, ABOVE if above else BELOW)
        self.sides[index] = ("", side)
        into = ACROSS if above else BACK
        if tensor in self.straight:  # it also goes straight into the first unit
            to = BELOW if channel[1] else ABOVE
            down = [Step(("side", "enc"), self.straight[tensor], to)]
            into = into if channel[1] else OVER
        elif self.highest[tensor] == channel:
            return [Step(channel, 0.0, end, into), *last]
        else:
            down = [Step(self.highest[tensor], 0.0, None), Step(("side", "enc"), ABOVE, BELOW)]
        return [*down, Step(channel, None, end, into), *last]

    def _leave(self, index: int) -> list[Step]:
        """The course of an edge to outside: along the space above its row, out on the right."""
        first, start, side = self._out(index, ABOVE)
        self.sides[index] = (side, "")
        return [*first, Step(("row", self.where[self._ends(index)[0]][0]), start, self.length, UP)]

    def _beyond(self, channel: Channel) -> tuple[float, float]:
        """The heights at which a wire in a gap has left its row, above and below."""
        name, at = channel
        if name == "side":
            return -1e5, 1e5
        above, below = self._reach(at if name == "start" else self.where[at][0])
        return -above - TRACK, below + TRACK

    def _reach(self, row: int) -> tuple[float, float]:
        """How far a row extends above and below its line: each unit's own reach, so the names
        of volumes pack tightly."""
        extents = [self._extent(unit) for unit in self.lines[row]]
        return max(above for above, _ in extents), max(below for _, below in extents)

    # ------------------------------------------------------------------ flow axis

    def _gap(self, a: str, b: str) -> float:
        """Space between two neighbours along the flow: room for the shape written there and for
        the wires that turn there."""
        run, tracks = self.run, self.courses.tracks("gap", a)
        gap, lead = max(run.opts.rank_gap, 24.0), TURN
        size = run.theme.font(TextRole.ANNOTATION).size
        line = self.line[self.where[a][0]]
        for i in self.internal:
            if self._ends(i) == (a, b) and i in run.labels:
                along = size if run.upright_labels else run.label_width(run.labels[i])
                gap = max(gap, along + 16)
                if tracks.crossed(line - size - 6, line):  # the shape before all that cross it
                    lead = max(lead, along + 16)
        if tracks.count > 1:
            gap = max(gap, lead + tracks.width + run.theme.metrics.arrow_length + 4)
        self.lead[a] = lead
        return gap

    def _segment(self, units: list[str]) -> tuple[list[float], float]:
        """Offsets of the units of one segment from its start, and its length."""
        offsets, at = [], 0.0
        for unit, following in zip(units, [*units[1:], None], strict=True):
            offsets.append(at)
            at += self.size[unit][0] + (self._gap(unit, following) if following else 0.0)
        return offsets, at

    def _place_flow(self) -> None:
        tracks, first = self.courses.tracks, self.courses.first
        self.lead = dict.fromkeys(self.size, TURN)
        segments = {
            (k, side): self._segment(units)
            for k, row in enumerate(self.rows)
            for side, units in row.items()
            if units
        }
        left = max(length for (_, side), (_, length) in segments.items() if side == "enc")
        middle = max(self.run.opts.rank_gap, 32.0)
        for row in self.rows:
            if row["enc"] and row["dec"]:  # room for the skip's shape
                middle = max(middle, self._gap(row["enc"][-1], row["dec"][0]))
        centre = left + middle / 2
        for (k, side), (offsets, length) in segments.items():
            start = {"enc": left - length, "dec": left + middle, "bottom": centre - length / 2}
            for unit, offset in zip(self.rows[k][side], offsets, strict=True):
                self.flow[unit] = start[side] + offset

        def beside(channel: Channel) -> float:
            """Room at the end of a row for the wires turning there."""
            return TURN + 4 + tracks(*channel).width if tracks(*channel).count else 0.0

        trunks = tracks("side", "enc")  # on the left of all rows
        room = BUS + trunks.width + TURN if trunks.count else 0.0
        shift = room - min(
            self.flow[units[0]] - beside(("start", k)) for k, units in enumerate(self.lines)
        )
        for unit in self.flow:
            self.flow[unit] += shift
        self.length = max(
            self.flow[units[-1]] + self.size[units[-1]][0] + beside(("gap", units[-1]))
            for units in self.lines
        )
        first["side", "enc"], first["side", "dec"] = BUS / 2, self.length + BUS / 2
        if (right := tracks("side", "dec")).count:
            self.length += BUS + right.width
        for k, units in enumerate(self.lines):
            first["start", k] = self.flow[units[0]] - TURN - tracks("start", k).width
            for a, b in zip(units, [*units[1:], None], strict=True):
                end = self.flow[a] + self.size[a][0]
                lead = 4.0 if self._is_volume(a) else self.lead[a]
                if b and self.where[a][1] == self.where[b][1] and not self._is_volume(a):
                    lead = max(lead, (self.flow[b] - end - tracks("gap", a).width) / 2)
                first["gap", a] = end + lead

    # ------------------------------------------------------------------ cross axis

    def _place_rows(self) -> None:
        run, courses = self.run, self.courses
        volumes = any(self._is_volume(unit) for unit in self.size)
        # volumes carry their name below and need no room for wire labels: tighter rows
        row_gap = 18.0 if volumes else max(run.opts.node_gap + 18, 34.0)

        def outer(k: int) -> float:
            """Room above the first row or below the last for the wires there."""
            tracks = courses.tracks("row", k)
            return 2 * BUS + tracks.width if tracks.count else 0.0

        self.top, self.bottom = [], []
        cross = outer(0)
        courses.first["row", 0] = BUS
        for k in range(len(self.rows)):
            above, below = self._reach(k)
            self.top.append(cross)
            self.line[k] = cross + above
            self.bottom.append(cross + above + below)
            for channel in [("start", k), *(("gap", unit) for unit in self.lines[k])]:
                courses.move(channel, self.line[k])
            width = courses.tracks("row", k + 1).width
            gap = row_gap + max(width - TRACK, 0.0) + (30.0 if self._elided(k) else 0.0)
            last = k + 1 == len(self.rows)
            courses.first["row", k + 1] = self.bottom[k] + (BUS if last else (gap - width) / 2)
            cross = self.bottom[k] + (outer(k + 1) if last else gap)
        self.cross = cross

    def _elided(self, k: int) -> bool:
        """Are levels left out after this row (``u_levels``)?"""
        return k + 1 < len(self.levels) and self.levels[k + 1] - self.levels[k] > 1

    # ------------------------------------------------------------------ result

    def _compose(self) -> _Block:
        block = _Block(self.length, self.cross)
        into: dict[int, list[FC]] = {}  # edge → its path inside a frame, from the border
        out: dict[int, list[FC]] = {}  # … to the border
        for unit, (k, _) in self.where.items():
            if unit not in self.frames:
                block.nodes[unit] = (self.flow[unit], self.line[k] - self.size[unit][1] / 2)
                continue
            it, top = self.frames[unit], self.line[k] - self._axis(unit)
            inner = it.block.shifted(self.flow[unit] + it.inner[0], top + it.inner[1])
            block.embed(inner)
            if self.run.framed(self.run.g.group(unit[2:])):
                block.frames[unit[2:]] = (self.flow[unit], top, *self.size[unit])
            into |= inner.in_paths
            out |= inner.out_paths
        for k in range(len(self.rows)):
            if self._elided(k):  # ⋮ on both sides of the U
                for side in ("enc", "dec"):
                    if near := self.rows[k][side] or self.rows[k + 1][side]:
                        x = sum(self._cx(unit) for unit in near) / len(near)
                        block.notes.append(((x, self.bottom[k] + 14), "⋮"))
        corners = self.courses.corners
        for i in self.internal:
            points = [*out.get(i, []), *corners(i), *into.get(i, [])]
            block.routes.append(_Route(i, points, *self.sides[i]))
        for i in self.entering:
            if i in self.direct:
                path, start = [], self._height(i, out=False)
            else:
                path = corners(i)
                start = self.straight.get(self.run.tensor(i), path[0][1])
            block.in_paths[i] = [(0.0, start), *path, *into.get(i, [])]
            if i not in into:
                block.sides[i] = (None, self.sides[i][1])
        for i in self.leaving:
            path = [] if i in self.direct else corners(i)
            end = self._height(i, out=True) if i in self.direct else path[-1][1]
            block.out_paths[i] = [*out.get(i, []), *path, (self.length, end)]
            if i not in out:
                block.sides[i] = (self.sides[i][0], None)
        return block


def _through(sides: tuple[str, str]) -> tuple[float, float]:
    """A way past whole rows, down or up."""
    return (ABOVE, BELOW) if sides == ACROSS else (BELOW, ABOVE)


BLOCK_LAYOUTS[USHAPE] = _UShape
