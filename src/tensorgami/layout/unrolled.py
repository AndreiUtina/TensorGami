"""The unrolled view's layout: every ``unrolled`` group becomes a time × layer grid.

Time steps run along the flow (left → right), the first layer sits at the bottom with the
per-step inputs x_t below it, and per-step outputs h_t sit above the top layer: the classic
unrolled RNN figure. State passes from step to step along each row; data climbs each column.
The rest of the model is laid out around the grid by the layered engine, which treats the grid
as one block (top → bottom figures get the grid turned with them).

Tensors from outside come in along the space below the grid, and results leave along the space
above it, each on a track of its own (:mod:`tensorgami.layout.tracks`).
"""

from __future__ import annotations

from collections import defaultdict
from itertools import pairwise

from tensorgami.ir import LAYER, ROLE, STEP, UNROLLED
from tensorgami.layout.layered import BLOCK_LAYOUTS, FC, Tensor, _Block, _Route, _Run
from tensorgami.layout.tracks import ABOVE, BACK, BELOW, OVER, Courses, Step

BUS = 18.0  # height of the space below (above) the grid for one track
ELIDED = 36.0  # extra width of a gap that hides time steps ("⋯")


class _Grid:
    """One grid, computed left → right with the first layer at the bottom; in a top → bottom
    figure the cross axis is mirrored, so the first layer sits on the left."""

    def __init__(self, run: _Run, group_id: str) -> None:
        self.run, self.gid = run, group_id
        nodes = run.g.members(group_id)
        self.ids = {n.id for n in nodes}
        self._label_layers()
        self.top = top = max(
            (n.params[LAYER] for n in nodes if n.params.get(ROLE) == "cell"), default=0
        )
        level = {"in": -1, "out": top + 1}  # row of the per-step tensors
        self.place = {  # node → (row level: -1 inputs, 0… layers, top + 1 outputs; column)
            n.id: (level.get(n.params.get(ROLE), n.params.get(LAYER, 0)), n.params[STEP])
            for n in nodes
        }
        self.steps = sorted({t for _, t in self.place.values()})
        self.column = {t: j for j, t in enumerate(self.steps)}
        self.levels = sorted({lvl for lvl, _ in self.place.values()}, reverse=True)  # top first

    def _label_layers(self) -> None:
        """Inside the grid, a shape is shown only between layers, once, at the first step."""
        run = self.run
        for i, e in enumerate(run.g.edges):
            if e.source in self.ids and e.target in self.ids:
                run.labels.pop(i, None)
                a, b = run.g.node(e.source).params, run.g.node(e.target).params
                cells = a.get(ROLE) == b.get(ROLE) == "cell"
                if cells and a[STEP] == b[STEP] == 0 and a[LAYER] != b[LAYER]:
                    text = run.labeler.edge_label(run.g, e) if run.opts.shapes_on_edges else ""
                    if text:
                        run.labels[i] = text

    # ------------------------------------------------------------------ geometry

    def solve(self) -> _Block:
        run, courses = self.run, Courses(self.run.tensor)
        self.courses, self.size = courses, {n: run.node_fc(n) for n in self.ids}
        self.width, self.last = max(fs for fs, _ in self.size.values()), len(self.steps) - 1
        self.x, self.y = [0.0] * len(self.steps), dict.fromkeys(self.levels, 0.0)
        self.flow = self.cross = 0.0
        self._sort_edges()
        self._share_buses()
        self._spread_exits()
        self._stack_rows()
        wires = [*self.entering, *self.internal, *self.leaving]
        courses.steps = {i: course for i in wires if (course := self._course(i))}
        courses.turn_in_gaps(lambda _: (-BUS, self.cross + BUS))
        self._place_columns()
        courses.steps = {i: self._course(i) for i in courses.steps}  # with their places
        courses.turn_in_rows()
        self._add_buses()
        courses.steps = {i: self._course(i) for i in courses.steps}  # with the rows' places, too
        block = self._compose()
        if run.lr:
            return block
        for i in self.leaving:
            if self._out_side(i) == "flow_end":
                run.exits[i] = -run.exits[i]
        return _mirror(block, self.size)

    def _sort_edges(self) -> None:
        self.entering, self.leaving, self.internal = [], [], []
        for i, e in enumerate(self.run.g.edges):
            if e.source == e.target:
                continue
            a, b = e.source in self.ids, e.target in self.ids
            if a and b:
                self.internal.append(i)
            elif b:
                self.entering.append(i)
            elif a:
                self.leaving.append(i)

    def _stack_rows(self) -> None:
        """The rows of the grid, the last layer first."""
        run = self.run
        self.row_h = defaultdict(float)
        for n, (lvl, _) in self.place.items():
            self.row_h[lvl] = max(self.row_h[lvl], self.size[n][1])
        gap = max(run.opts.node_gap + 10, 28.0)
        if not run.lr:  # layers side by side: a shape between them needs its width
            between = [run.labels[i] for i in self._layer_labels()]
            gap = max([gap, *(run.label_width(text) + 16 for text in between)])
        at = 0.0
        for lvl in self.levels:
            self.y[lvl] = at
            at += self.row_h[lvl] + gap
        self.cross = at - gap

    def _place_columns(self) -> None:
        """The columns, each with the gap after it: the mark of hidden steps, then the tracks."""
        self.hidden = [ELIDED if b - a > 1 else 0.0 for a, b in pairwise(self.steps)] + [0.0]
        least, at = max(self.run.opts.rank_gap, 32.0), 0.0
        for j in range(len(self.steps)):
            tracks = self.courses.tracks("gap", j)
            gap = max(least, 28.0 + tracks.width) if j < self.last else 24.0
            self.x[j], self.flow = at, at + self.width
            start = self.flow + self.hidden[j]
            self.courses.first["gap", j] = start + (gap - tracks.width) / 2
            at = start + gap

    def _add_buses(self) -> None:
        """Room for the tracks above the grid and below it."""
        courses, grid = self.courses, self.cross
        above, below = courses.tracks("row", 0), courses.tracks("row", 1)
        top = BUS + above.width if above.count else 0.0
        for lvl in self.levels:
            self.y[lvl] += top
        for j in range(len(self.steps)):
            courses.move(("gap", j), top)
        courses.first |= {("row", 0): BUS / 2, ("row", 1): top + grid + BUS / 2}
        self.cross = top + grid + (BUS + below.width if below.count else 0.0)

    def _compose(self) -> _Block:
        block = _Block(self.flow, self.cross)
        for n, (lvl, t) in self.place.items():
            fs, cs = self.size[n]
            block.nodes[n] = (self._cx(t) - fs / 2, self._cy(lvl) - cs / 2)
        for i in self.internal:
            block.routes.append(self._internal(i))
        for i in self.entering:
            self._enter(i, block)
        for i in self.leaving:
            self._leave(i, block)
        for j, hidden in enumerate(self.hidden):
            if hidden:
                mid = (self.x[j] + self.width + self.x[j + 1]) / 2
                for lvl in self.levels:
                    shift = 9 if 0 <= lvl <= self.top else 0  # clear of the state wire
                    block.notes.append(((mid, self._cy(lvl) - shift), "⋯"))
        return block

    def _layer_labels(self) -> list[int]:
        """Edges between layers that carry a shape label."""
        return [
            i
            for i, e in enumerate(self.run.g.edges)
            if i in self.run.labels and e.source in self.ids and e.target in self.ids
        ]

    def _cx(self, step: int) -> float:
        return self.x[self.column[step]] + self.width / 2

    def _cy(self, level: int) -> float:
        return self.y[level] + self.row_h[level] / 2

    # ------------------------------------------------------------------ edges

    def _share_buses(self) -> None:
        """Results that go to the same place outside, such as the output of every step to the
        layer that stacks them, leave on one line, as one tensor."""
        targets = defaultdict(set)
        for i in self.leaving:
            targets[self.run.tensor(i)].add(self.run.g.edges[i].target)
        buses: dict[frozenset[str], tuple[str, int]] = {}
        for tensor, ends in targets.items():
            self.run.joined[tensor] = buses.setdefault(frozenset(ends), tensor)

    def _spread_exits(self) -> None:
        """The results of a cell that leave the grid, h and c of the last step, say, do so side
        by side. The middle is for the wire to a neighbour, or else for the first of them."""
        run, tensor = self.run, self.run.tensor
        straight: dict[tuple[str, str], Tensor | None] = {}  # what takes the middle of a side
        for i in self.internal:
            e, route = run.g.edges[i], self._internal(i)
            straight.setdefault((e.source, route.exit), tensor(i))
            straight.setdefault((e.target, route.entry), None)
        outputs: dict[tuple[str, str], set[Tensor]] = defaultdict(set)
        for i in self.leaving:
            outputs[run.g.edges[i].source, self._out_side(i)].add(tensor(i))
        exits: dict[tuple[str, Tensor], float] = {}
        for (node, side), results in outputs.items():
            order: list[Tensor | None] = sorted(results)
            if taken := (node, side) in straight:
                middle = straight[node, side]
                order = [middle, *(t for t in order if t != middle)]
            places = run.side_by_side(node, side, len(order), 0, fixed=taken)
            exits |= {(side, t): at for t, at in zip(order, places, strict=True)}
        run.exits |= {i: exits[self._out_side(i), tensor(i)] for i in self.leaving}

    def _out_side(self, index: int) -> str:
        """The side of its cell on which a result leaves the grid."""
        up = self._is_top(self.run.g.edges[index].source) and not self._direct_out(index)
        return "cross_before" if up else "flow_end"

    def _course(self, index: int) -> list[Step]:
        """The channels in which an edge turns: the gap after column ``j``, ``("gap", j)``, the
        space above the grid, ``("row", 0)``, and below it, ``("row", 1)``."""
        e = self.run.g.edges[index]
        if e.source not in self.ids:
            if self._direct_in(index):
                return []
            lvl, t = self.place[e.target]
            if self._is(e.target, "in"):  # along the space below, up into x_t
                return [Step(("row", 1), 0.0, self._cx(t), BACK)]
            gap = ("gap", self.column[t] - 1)  # …, up the gap before its column, in from the left
            return [Step(("row", 1), 0.0, None, BACK), Step(gap, BELOW, self._cy(lvl))]
        lvl, t = self.place[e.source]
        if e.target not in self.ids:
            if self._direct_out(index):
                return []
            at = self.run.exits.get(index, 0.0)
            if self._is_top(e.source):  # up from h_t or the last layer, along the space above
                return [Step(("row", 0), self._cx(t) + at, self.flow, OVER)]
            gap = ("gap", self.column[t])  # out to the right, up the gap after its column, …
            return [Step(gap, self._cy(lvl) + at, ABOVE), Step(("row", 0), None, self.flow, OVER)]
        below, after = self.place[e.target]
        if lvl == below or t == after:
            return []  # straight along a row or a column
        return [Step(("gap", self.column[t]), self._cy(lvl), self._cy(below))]

    def _internal(self, index: int) -> _Route:
        e = self.run.g.edges[index]
        (la, ta), (lb, tb) = self.place[e.source], self.place[e.target]
        if la == lb:  # along a row: state, forwards or backwards in time
            sides = ("flow_end", "flow_start") if ta < tb else ("flow_start", "flow_end")
            return _Route(index, [], *sides)
        if ta == tb:  # up (or down) a column: data between layers
            sides = ("cross_before", "cross_after") if la < lb else ("cross_after", "cross_before")
            return _Route(index, [], *sides)
        return _Route(index, self.courses.corners(index), "flow_end", "flow_start")

    def _is(self, node_id: str, role: str) -> bool:
        return self.run.g.node(node_id).params.get(ROLE) == role

    def _is_top(self, node_id: str) -> bool:
        """Is there nothing above it in its column?"""
        lvl, t = self.place[node_id]
        return not any(step == t and other > lvl for other, step in self.place.values())

    def _direct_in(self, index: int) -> bool:
        """Enters straight from the left: a cell of the first column."""
        target = self.run.g.edges[index].target
        lvl, t = self.place[target]
        return lvl >= 0 and self.column[t] == 0 and not self._is(target, "in")

    def _direct_out(self, index: int) -> bool:
        """Leaves straight to the right: a cell of the last column."""
        source = self.run.g.edges[index].source
        return self.column[self.place[source][1]] == self.last and not self._is(source, "out")

    def _enter(self, index: int, block: _Block) -> None:
        target = self.run.g.edges[index].target
        if self._direct_in(index):
            block.in_paths[index] = [(0.0, self._cy(self.place[target][0]))]
            return
        block.in_paths[index] = self.courses.corners(index)
        if self._is(target, "in"):
            block.sides[index] = (None, "cross_after")

    def _leave(self, index: int, block: _Block) -> None:
        source = self.run.g.edges[index].source
        if self._direct_out(index):
            height = self._cy(self.place[source][0]) + self.run.exits[index]
            block.out_paths[index] = [(block.flow, height)]
            return
        block.out_paths[index] = self.courses.corners(index)
        if self._is_top(source):
            block.sides[index] = ("cross_before", None)


def _mirror(block: _Block, size: dict[str, FC]) -> _Block:
    """Flip the cross axis (top → bottom figures: the first layer on the left)."""
    total = block.cross

    def flip(points: list[FC]) -> list[FC]:
        return [(f, total - c) for f, c in points]

    swap = {"cross_before": "cross_after", "cross_after": "cross_before"}
    return _Block(
        block.flow,
        block.cross,
        {n: (f, total - c - size[n][1]) for n, (f, c) in block.nodes.items()},  # box corners
        {},
        [
            _Route(r.edge, flip(r.points), swap.get(r.exit, r.exit), swap.get(r.entry, r.entry))
            for r in block.routes
        ],
        {i: flip(p) for i, p in block.in_paths.items()},
        {i: flip(p) for i, p in block.out_paths.items()},
        {i: (swap.get(a, a), swap.get(b, b)) for i, (a, b) in block.sides.items()},
        [((f, total - c), text) for (f, c), text in block.notes],
    )


BLOCK_LAYOUTS[UNROLLED] = _Grid
