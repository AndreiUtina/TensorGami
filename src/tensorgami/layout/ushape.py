"""The U layout for encoder–decoder models with nested skips (U-Net, pix2pix; step 11b).

A ``u-shape`` group becomes one block: a row per level, its encoder layers on the left
(right-aligned against the middle) and its decoder layers on the right (left-aligned from
the middle), so each skip is a short arrow across the middle; the bottleneck sits in a row of
its own below, centred. Encoder rows hand on downwards, decoder rows upwards, through the
gaps between the rows. The block is entered at the first encoder layer and left from the last
decoder layer, both on the top row, so the rest of the model continues on the same line. A block
folded ×N stands in its row as one framed unit, entered and left at its ends. In a top → bottom
figure the rows become columns.
"""

from __future__ import annotations

from collections import defaultdict

from tensorgami.ir import U_LEVEL, U_SIDE, USHAPE, VOLUME
from tensorgami.layout.layered import BLOCK_LAYOUTS, FC, _Block, _Route, _Run
from tensorgami.style import TextRole

BUS = 16.0  # distance of the bus for unusual entries / exits above the top row
TURN = 10.0  # beside a framed block: where its wires turn towards another row


class _UShape:
    def __init__(self, run: _Run, group_id: str) -> None:
        self.run = run
        # the units of the rows: boxes, and blocks folded ×N, each laid out inside its frame
        self.frames = {f"g:{c.id}": run.child(c) for c in run.g.children(group_id)}
        self.unit = {n.id: n.id for n in run.g.members(group_id)}  # node → the unit holding it
        for key in self.frames:
            self.unit |= {n.id: key for n in run.g.nodes_under(key[2:])}
        self.size = {u: run.node_fc(u) for u in self.unit.values() if u not in self.frames}
        self.size |= {key: (it.flow_size, it.cross_size) for key, it in self.frames.items()}
        self.rows: dict[int, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        self.where: dict[str, tuple[int, str]] = {}
        for node in sorted(self.unit, key=run.exec.get):
            unit, params = self.unit[node], run.g.node(node).params
            if unit not in self.where:
                level, side = params[U_LEVEL], params[U_SIDE]
                self.rows[level][side].append(unit)
                self.where[unit] = (level, side)
        self.levels = sorted(self.rows)

    # ------------------------------------------------------------------ geometry

    def _gap(self, a: str, b: str) -> float:
        """Space between two neighbours along the flow: room for the shape label between."""
        run = self.run
        gap = max(run.opts.rank_gap, 24.0)
        for i, e in enumerate(run.g.edges):
            if self.unit.get(e.source) == a and self.unit.get(e.target) == b and i in run.labels:
                font = run.theme.font(TextRole.ANNOTATION).size
                along = font if run.upright_labels else run.label_width(run.labels[i])
                gap = max(gap, along + 16)
        return gap

    def _segment(self, ids: list[str]) -> tuple[list[float], float]:
        """Offsets of the units of one segment from its start, and its length."""
        offsets, at = [], 0.0
        for k, n in enumerate(ids):
            offsets.append(at)
            at += self.size[n][0]
            if k + 1 < len(ids):
                at += self._gap(n, ids[k + 1])
        return offsets, at

    def solve(self) -> _Block:
        run, size, unit = self.run, self.size, self.unit
        segments = {
            (level, side): self._segment(ids)
            for level, sides in self.rows.items()
            for side, ids in sides.items()
        }
        left = max((segments[k][1] for k in segments if k[1] == "enc"), default=0.0)
        middle = max(run.opts.rank_gap, 32.0)
        for e_index, e in enumerate(run.g.edges):  # a skip's shape needs the middle's width
            if e.source in unit and e.target in unit and e_index in run.labels:
                a, b = unit[e.source], unit[e.target]
                if self.where[a][1] == "enc" and self.where[b][1] == "dec":
                    middle = max(middle, self._gap(a, b))
        centre = left + middle / 2

        flow: dict[str, float] = {}
        for (level, side), (offsets, length) in segments.items():
            start = {"enc": left - length, "dec": left + middle, "bottom": centre - length / 2}
            for n, offset in zip(self.rows[level][side], offsets, strict=True):
                flow[n] = start[side] + offset
        margin = TURN + 4 if self.frames else 0.0  # a frame's wires may turn outside the rows
        shift = margin - min(flow.values())  # a long bottleneck may stick out on the left
        for n in flow:
            flow[n] += shift

        entering, leaving, internal = [], [], []
        for i, e in enumerate(run.g.edges):
            a, b = unit.get(e.source), unit.get(e.target)
            if a and b and a != b:
                internal.append(i)
            elif b and not a:
                entering.append(i)
            elif a and not b:
                leaving.append(i)
        first = self.rows[self.levels[0]]["enc"][:1]
        last = self.rows[self.levels[0]]["dec"][-1:]
        bus = any(unit[run.g.edges[i].target] not in first for i in entering) or any(
            unit[run.g.edges[i].source] not in last for i in leaving
        )

        volumes = any(VOLUME in run.g.node(n).params for n in unit)
        # volumes carry their name below and need no room for wire labels: tighter rows
        row_gap = 18.0 if volumes else max(run.opts.node_gap + 18, 34.0)
        self.top, self.bottom, self.line, cross = {}, {}, {}, BUS if bus else 0.0
        for k, level in enumerate(self.levels):
            ids = [n for row in self.rows[level].values() for n in row]
            above = max(self._extent(n)[0] for n in ids)  # each node's own reach, so a
            below = max(self._extent(n)[1] for n in ids)  # volume's labels pack tightly
            self.top[level], self.line[level] = cross, cross + above
            self.bottom[level] = cross + above + below
            elided = k + 1 < len(self.levels) and self.levels[k + 1] - level > 1
            cross = self.bottom[level] + row_gap + (30.0 if elided else 0.0)
        total_flow = max(flow[n] + size[n][0] for n in flow) + margin

        block = _Block(total_flow, self.bottom[self.levels[-1]])
        self.flow = flow
        self.into: dict[int, list[FC]] = {}  # edge → its path inside a frame, from the border
        self.out: dict[int, list[FC]] = {}  # … to the border
        for n, (level, _) in self.where.items():
            if n not in self.frames:
                block.nodes[n] = (flow[n], self._cy(level) - size[n][1] / 2)
                continue
            it, top = self.frames[n], self._cy(level) - self._extent(n)[0]
            inner = it.block.shifted(flow[n] + it.inner[0], top + it.inner[1])
            block.embed(inner)
            block.frames[n[2:]] = (flow[n], top, *size[n])
            self.into |= inner.in_paths
            self.out |= inner.out_paths
        for upper, lower in zip(self.levels, self.levels[1:], strict=False):
            if lower - upper > 1:  # levels left out (u_levels): ⋮ on both sides of the U
                y = self.bottom[upper] + 14
                for side in ("enc", "dec"):
                    near = self.rows[upper].get(side) or self.rows[lower].get(side) or []
                    if near:
                        x = sum(self._cx(n) for n in near) / len(near)
                        block.notes.append(((x, y), "⋮"))
        for i in internal:
            route = self._internal(i)
            route.points = [*self.out.get(i, []), *route.points, *self.into.get(i, [])]
            block.routes.append(route)
        for i in entering:
            if unit[run.g.edges[i].target] in first:
                path = [(0.0, self._level(i, out=False))]
            else:  # along the bus above the top row, then down into it
                turn, side = self._turn(i, BUS / 2, "cross_before", out=False)
                path = [(0.0, BUS / 2), *turn]
                block.sides[i] = (None, side)
            block.in_paths[i] = path + self.into.get(i, [])
        for i in leaving:
            if unit[run.g.edges[i].source] in last:
                path = [(total_flow, self._level(i, out=True))]
            else:
                turn, side = self._turn(i, BUS / 2, "cross_before", out=True)
                path = [*turn, (total_flow, BUS / 2)]
                block.sides[i] = (side, None)
            block.out_paths[i] = self.out.get(i, []) + path
        return block

    def _extent(self, unit: str) -> tuple[float, float]:
        """How far a unit reaches above and below its row's centre line. A frame is placed so
        that the wire into its first layer runs on that line."""
        if unit in self.frames:
            it = self.frames[unit]
            paths = [*it.block.in_paths.values(), *it.block.out_paths.values()]
            above = it.inner[1] + (paths[0][0][1] if paths else it.block.cross / 2)
            return above, it.cross_size - above
        if VOLUME in self.run.g.node(unit).params:
            return self.run.volume_extent(unit)
        half = self.size[unit][1] / 2
        return half, half

    def _cy(self, level: int) -> float:
        return self.line[level]

    def _gap_y(self, upper: int, lower: int) -> float:
        """The middle of the gap between two drawn rows."""
        return (self.bottom[upper] + self.top[lower]) / 2

    def _cx(self, unit: str) -> float:
        return self.flow[unit] + self.size[unit][0] / 2

    # ------------------------------------------------------------------ edges

    def _level(self, index: int, *, out: bool) -> float:
        """The height at which an edge leaves (enters) its unit along the flow: a box's middle,
        or where its path crosses the frame."""
        inside = self.out if out else self.into
        if index in inside:
            return inside[index][-1 if out else 0][1]
        e = self.run.g.edges[index]
        return self._cy(self.where[self.unit[e.source if out else e.target]][0])

    def _turn(self, index: int, y: float, side: str, *, out: bool) -> tuple[list[FC], str]:
        """From an edge's unit to the height ``y`` between two rows (``out``), or back, and the
        side of the box it leaves (enters) by: a box's own ``side``; a frame is left at its end
        and entered at its start, and the wire turns beside it."""
        e = self.run.g.edges[index]
        unit = self.unit[e.source if out else e.target]
        if unit not in self.frames:
            return [(self._cx(unit), y)], side
        level = self._level(index, out=out)
        if out:
            x = self.flow[unit] + self.size[unit][0] + TURN
            return [(x, level), (x, y)], "flow_end"
        x = self.flow[unit] - TURN
        return [(x, y), (x, level)], "flow_start"

    def _between(self, index: int, y: float, leave: str, enter: str) -> _Route:
        """Out of one row, along the height ``y``, into the next."""
        start, exit_side = self._turn(index, y, leave, out=True)
        end, entry_side = self._turn(index, y, enter, out=False)
        return _Route(index, start + end, exit_side, entry_side)

    def _internal(self, index: int) -> _Route:
        """An edge between two units of the U (without its paths inside their frames)."""
        e = self.run.g.edges[index]
        source, target = self.unit[e.source], self.unit[e.target]
        (la, sa), (lb, sb) = self.where[source], self.where[target]
        row_a, row_b = self.rows[la][sa], self.rows[lb][sb]
        ra, rb = self.levels.index(la), self.levels.index(lb)  # drawn rows (levels may be left out)
        start, end = self._level(index, out=True), self._level(index, out=False)
        beside = self.flow[source] + self.size[source][0]
        if la == lb:
            a, b = row_a.index(source) if sa == sb else -1, row_b.index(target)
            neighbours = sa == sb and b == a + 1
            skip = sa == "enc" and sb == "dec" and source == row_a[-1] and b == 0
            if neighbours or skip:  # along the row (a skip crosses the middle)
                x = (beside + self.flow[target]) / 2
                step = [(x, start), (x, end)] if abs(start - end) >= 0.5 else []
                return _Route(index, step, "flow_end", "flow_start")
            above = self.top[la] - 8  # anything else in a row: over the top
            return self._between(index, above, "cross_before", "cross_before")
        if rb == ra + 1:  # handing on to the next row down
            y = self._gap_y(la, lb) - 3
            if source not in self.frames and VOLUME in self.run.g.node(source).params:
                x = beside + 4  # its name and shape sit below: out of the side
                points, side = self._turn(index, y, "cross_before", out=False)
                return _Route(index, [(x, start), (x, y), *points], "flow_end", side)
            return self._between(index, y, "cross_after", "cross_before")
        if rb == ra - 1:  # handing back up a row
            y = self._gap_y(lb, la) + 3
            return self._between(index, y, "cross_before", "cross_after")
        x = beside + 10  # rare: down the side
        return _Route(index, [(x, start), (x, end)], "flow_end", "flow_start")


BLOCK_LAYOUTS[USHAPE] = _UShape
