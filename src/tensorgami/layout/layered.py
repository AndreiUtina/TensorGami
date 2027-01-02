"""Recursive layered (Sugiyama-style) layout: IR graph → positioned :class:`Scene`.

Each module group is laid out on its own and becomes one rectangular block in its parent, so
frames never overlap other boxes. Inside a block:

1. **ranks** along the flow (longest path over forward edges; pure sources are pulled next
   to their first consumer);
2. **ports**: an edge entering the block at a node that is not in its first rank (e.g. a
   residual skip into the block's ``+``) enters through a port on the border; likewise for an
   edge leaving from inside (a U-Net skip). Once a border has one, every tensor crossing it does;
3. **lanes**: a tensor passing several ranks gets a slot in each, so it runs *around* the boxes
   (into another row of a wrapped block, it runs between the rows instead);
4. **order** within each rank by barycentre sweeps (fewer crossings), ties by execution order;
5. **cross coordinates** aligning each box with the boxes that feed it (straight chains);
6. **tracks**: in the gap between two ranks, and between two rows of a wrapped block, a line of
   its own for every tensor that turns there (:mod:`tensorgami.layout.tracks`);
7. **flow coordinates**, with gaps wide enough for the tracks and the tensor shapes.

A block longer than the room it has wraps into rows. Steps 3 to 6 then run twice: on one row, to
see where rows can end, and on the rows chosen.

Once all wires are drawn, each shape gets its place beside its wire
(:mod:`tensorgami.layout.label_places`).

Everything is computed in (flow, cross) coordinates; ``direction`` maps them to (x, y).
Deterministic: ties are always broken by execution order.
"""

from __future__ import annotations

import dataclasses
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import pairwise, takewhile

from tensorgami.ir import LOOP, MODELS, ROOT, VOLUME, Graph, Group, RepeatKind
from tensorgami.ir import Node as GraphNode
from tensorgami.layout.base import Direction, LayoutOptions
from tensorgami.layout.label_places import (
    Label,
    LabelStyle,
    Surroundings,
    place_labels,
    stretches,
)
from tensorgami.layout.labels import Labeler, NodeText
from tensorgami.layout.tracks import (
    ABOVE,
    BACK,
    BELOW,
    OVER,
    ROW,
    TRACK,
    UP,
    Channel,
    Courses,
    Step,
    Turn,
    assign,
)
from tensorgami.layout.training import LANE, training_arrows
from tensorgami.layout.volume import volume_geometry, volume_label
from tensorgami.render.cards import badge_box, beside_card, off_cards, pile_badge, reach
from tensorgami.render.groups import caption_boxes
from tensorgami.render.legend import add_legend, build_legend
from tensorgami.render.text import HeuristicTextMeasurer, TextMeasurer
from tensorgami.scene import Box, Edge, Node, Note, Point, Scene, Side, TextAnchor, shifted
from tensorgami.scene import Group as SceneGroup
from tensorgami.style import Shape, TextLayout, TextRole, Theme
from tensorgami.vocabulary import CONTAINERS, EdgeKind, OpCategory

GRID = 8.0
CIRCLE = 24.0  # how wide a merge circle is
DUMMY_CROSS = 6.0
PORT_GAP = 20.0
TURN = 14.0  # beside a row: from its last box to the first wire that turns into the next one
BORDER = 12.0  # between the wires beside the rows and the edge of the figure or frame
SLACK = 1.15  # a row may be this much longer than asked for, where that saves another one
COMPANY = 0.3  # of a row, at most, a frame leaves to the pills and circles next to it
JOIN = 1.25  # a row may be this much longer where a pill would otherwise stand alone
FAR = 1e5  # beyond everything

#: group type → layout of such a group as one block (e.g. the unrolled view's time × layer
#: grid); registered by the modules that define them, framed only if the class says so
BLOCK_LAYOUTS: dict[str, type] = {}

#: too small for a row of their own, like every circle: input and output pills, merges
SMALL = frozenset({OpCategory.IO, OpCategory.MERGE})

FC = tuple[float, float]  # (flow, cross)
Tensor = tuple[str, int]  # the node it comes from, and which of its outputs it is


def _ceil(value: float, step: float = GRID) -> float:
    return math.ceil(value / step) * step


def _shift(points: list[FC], df: float, dc: float) -> list[FC]:
    return [(f + df, c + dc) for f, c in points]


@dataclass(frozen=True)
class Room:
    """How far a group's content may run along the flow: beyond ``wrap`` it wraps into rows (left
    → right) or columns (top → bottom); where a little more saves another row, up to ``most``."""

    wrap: float = math.inf
    most: float = math.inf

    def less(self, by: float) -> Room:
        return Room(self.wrap - by, self.most - by)

    def beside(self, other: float) -> Room:
        """The room next to something else in the same row."""
        most = self.most - other
        return Room(min(self.wrap, most), most)


@dataclass
class _Route:
    edge: int  # index into graph.edges
    points: list[FC]
    exit: str  # "flow_end" | "flow_start" | "cross_after" | "cross_before"
    entry: str


@dataclass
class _Block:
    flow: float
    cross: float
    nodes: dict[str, FC] = field(default_factory=dict)  # node → box top-left
    frames: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)
    routes: list[_Route] = field(default_factory=list)  # edges complete inside the block
    in_paths: dict[int, list[FC]] = field(default_factory=dict)  # border → target
    out_paths: dict[int, list[FC]] = field(default_factory=dict)  # source → border
    # sides an edge leaves its source / enters its target by, when not the flow sides
    # (e.g. a grid's per-step input enters its cell from below): edge → (exit, entry)
    sides: dict[int, tuple[str | None, str | None]] = field(default_factory=dict)
    notes: list[tuple[FC, str]] = field(default_factory=list)  # free text, e.g. "⋯"

    def shifted(self, df: float, dc: float) -> _Block:
        return _Block(
            self.flow,
            self.cross,
            {k: (f + df, c + dc) for k, (f, c) in self.nodes.items()},
            {k: (f + df, c + dc, fs, cs) for k, (f, c, fs, cs) in self.frames.items()},
            [_Route(r.edge, _shift(r.points, df, dc), r.exit, r.entry) for r in self.routes],
            {e: _shift(p, df, dc) for e, p in self.in_paths.items()},
            {e: _shift(p, df, dc) for e, p in self.out_paths.items()},
            dict(self.sides),
            [((f + df, c + dc), text) for (f, c), text in self.notes],
        )

    def embed(self, inner: _Block) -> None:
        """Take in a block that lies inside this one. Its border paths stay with the caller,
        who completes them."""
        self.nodes.update(inner.nodes)
        self.frames.update(inner.frames)
        self.routes += inner.routes
        self.sides.update(inner.sides)
        self.notes += inner.notes


@dataclass
class _Item:
    key: str
    order: float
    flow_size: float
    cross_size: float
    node: str | None = None
    block: _Block | None = None
    inner: FC = (0.0, 0.0)  # offset of the content (node box or block) inside the item
    dummy: bool = False  # lane slot or port: no visible content
    port: bool = False
    rank: int = 0
    flow: float = 0.0
    cross: float = 0.0


class LayeredLayout:
    """The general layout engine (ADR-0004)."""

    def __init__(
        self,
        options: LayoutOptions | None = None,
        labeler: Labeler | None = None,
        measurer: TextMeasurer | None = None,
    ) -> None:
        self.options = options  # None: the style's [layout] preferences over the defaults
        self.labeler = labeler or Labeler()
        self.measurer = measurer or HeuristicTextMeasurer()

    def layout(self, graph: Graph, theme: Theme) -> Scene:
        options = self.options or LayoutOptions.for_style(theme)
        return _Run(graph, theme, options, self.labeler, self.measurer).scene()


class _Run:
    """State of one layout computation."""

    def __init__(
        self,
        graph: Graph,
        theme: Theme,
        opts: LayoutOptions,
        labeler: Labeler,
        measurer: TextMeasurer,
    ) -> None:
        self.g, self.theme, self.opts = graph, theme, opts
        self.labeler, self.measurer = labeler, measurer
        self.lr = opts.direction is Direction.LEFT_RIGHT
        self.boxes = theme.boxes
        self.text = theme.boxes.text(vertical=not self.lr)  # the arrangement in this flow
        self.exec = {n.id: i for i, n in enumerate(graph.nodes)}
        #: tensors drawn on one line with another → that one (the first of them)
        self.joined = self._same_ends()
        self.outputs = Counter(node for node, _ in set(self.joined.values()))
        self.exits: dict[int, float] = {}  # edge → how far from the middle of its side it leaves
        self.texts: dict[str, NodeText] = {n.id: self._describe(n) for n in graph.nodes}
        self.sizes = self._uniform({n.id: self._node_size(n.id) for n in graph.nodes})
        self.loops: dict[str, list[int]] = defaultdict(list)
        for i, e in enumerate(graph.edges):
            if e.source == e.target:
                self.loops[e.source].append(i)
        self.labels = self._edge_labels() if opts.shapes_on_edges else {}
        self.chain = {
            n.id: [n.group, *(a.id for a in graph.ancestors(n.group))] for n in graph.nodes
        }
        #: a box that stands for copies side by side → how many
        self.piles = {graph.members(g.id)[0].id: g.count for g in graph.groups if self.piled(g)}
        self.side_inputs = self._side_inputs()
        for index in self.side_inputs:  # its wire runs between two frames: no room for a label
            self.labels.pop(index, None)
        length = opts.wrap_width if self.lr else opts.wrap_height
        #: group → the room for its content, given by the layout around it
        self.rooms = {ROOT: Room() if length is None else Room(length, SLACK * length)}

    def _same_ends(self) -> dict[Tensor, Tensor]:
        """Several outputs of one node that all go to the same places run on one line."""
        ends: dict[Tensor, set] = defaultdict(set)
        for e in self.g.edges:
            if e.source != e.target:
                ends[e.source, e.source_port].add((e.target, e.kind))
        first: dict[tuple, Tensor] = {}
        return {
            tensor: first.setdefault((tensor[0], frozenset(ends[tensor])), tensor)
            for tensor in sorted(ends)
        }

    def _side_inputs(self) -> set[int]:
        """Edges into a module *partway along it* from a branch independent of the module's
        main input, e.g. the Transformer's encoder output into each decoder layer's second
        attention. Such a module may stand beside that branch (both stacks in parallel, as in
        the paper's figure) and the edge enters it from the side, level with its target.

        Not a side input: an edge into where the module begins, one from a pure source (an
        input or a buffer, placed next to its consumer anyway), one from a loose tensor rather
        than another module (a generated image the discriminator judges), and one from
        upstream of the module's main input (a residual skip leaves from the block's own
        input)."""
        g = self.g
        preds: dict[str, set[str]] = defaultdict(set)
        data = []
        for i, e in enumerate(g.edges):
            if e.kind is EdgeKind.DATA and e.source != e.target:
                preds[e.target].add(e.source)
                data.append(i)
        upstream: dict[str, set[str]] = {}

        def ancestors(node: str) -> set[str]:
            if node not in upstream:
                seen, stack = set(), [node]
                while stack:
                    for p in preds[stack.pop()]:
                        if p not in seen:
                            seen.add(p)
                            stack.append(p)
                upstream[node] = seen
            return upstream[node]

        side = set()
        for i in data:
            s, t = g.edges[i].source, g.edges[i].target
            if not preds[s]:
                continue
            outside = set(self.chain[s])
            holder = next(
                (gid for gid in reversed(self.chain[t]) if gid != ROOT and gid not in outside),
                None,
            )
            if holder is None:
                continue
            parent = g.group(holder).parent
            if not any(gid != ROOT and g.group(gid).parent == parent for gid in self.chain[s]):
                continue  # two stacks side by side: the source too comes out of a module
            path = [*self.chain[t][: self.chain[t].index(holder) + 1], parent]
            if any(g.group(gid).type_name in BLOCK_LAYOUTS for gid in path):
                continue  # a block layout of its own (U, grid, cell) places its entries
            inside = {n.id for n in g.nodes_under(holder)}
            if not preds[t] & inside:
                continue  # it enters where the module begins
            mains = {  # what enters where the module begins
                p for n in inside if not preds[n] & inside for p in preds[n] if p not in inside
            }
            if mains and not any(s == m or s in ancestors(m) for m in mains):
                side.add(i)
        return side

    # ------------------------------------------------------------------ geometry helpers

    def fc(self, w: float, h: float) -> FC:
        return (w, h) if self.lr else (h, w)

    def xy(self, f: float, c: float) -> tuple[float, float]:
        return (f, c) if self.lr else (c, f)

    def _describe(self, node: GraphNode) -> NodeText:
        """What a box says. A tensor volume is named, and shows its shape below. A circle of a
        category that somebody added shows that one's symbol, with the operation's name beside
        it."""
        text, style = self.labeler.describe(node), self.theme.node_style(node.category)
        if VOLUME in node.params:
            return NodeText(text.label, volume_label(node.params[VOLUME]))
        if style.shape is Shape.CIRCLE and style.symbol:
            return NodeText(style.symbol, ", ".join(filter(None, (text.label, text.detail))))
        return text

    def _shape(self, node_id: str) -> Shape:
        return self.theme.node_style(self.g.node(node_id).category).shape

    def text_of(self, node_id: str) -> TextLayout:
        """How the node's text is arranged: the flow's arrangement, except that data pills
        never turn upright (they stay level, on one line)."""
        if self.text is TextLayout.ROTATED and self._shape(node_id) is Shape.PILL:
            return TextLayout.INLINE
        return self.text

    def _node_size(self, node_id: str) -> tuple[float, float]:
        w, h = self._text_size(node_id)
        places = TRACK * (self.outputs[node_id] - 1) + 12  # for its outputs, side by side
        return (w, max(h, places)) if self.lr else (max(w, places), h)

    def side_by_side(
        self, node_id: str, side: str, count: int, main: int, *, fixed: bool = False
    ) -> list[float]:
        """Places for several wires on one side of a box, as distances from its middle: there
        the ``main`` one, the others on lines of their own beside it. Where this side is too
        short for that, they stand evenly around the middle (unless the main one is ``fixed``
        there), and closer together."""
        if self._shape(node_id) is Shape.CIRCLE:
            reach = 5.0  # further out its outline curves away
        elif VOLUME in self.g.node(node_id).params:
            width, height, *_ = self._volume_geometry(node_id)
            reach = height / 2 - 3 if side.startswith("flow") else width / 2
        else:
            along, across = self.node_fc(node_id)
            reach = (across if side.startswith("flow") else along) / 2 - 6
        middle: float = main
        if not fixed and TRACK * max(main, count - 1 - main) > reach:
            middle = (count - 1) / 2
        furthest = max(middle, count - 1 - middle)
        apart = min(TRACK, reach / furthest) if furthest else 0.0
        return [apart * (i - middle) for i in range(count)]

    def _text_size(self, node_id: str) -> tuple[float, float]:
        node = self.g.node(node_id)
        text = self.texts[node_id]
        shape = self._shape(node_id)
        if VOLUME in node.params:
            return self._volume_size(node, text)
        if shape is Shape.CIRCLE:  # a note (e.g. a folded ReLU) sits above the circle, or
            if not text.detail:  # beside it in a top → bottom flow, where wires come from above
                return CIRCLE, CIRCLE
            note = self.measurer.width(text.detail, self.theme.font(TextRole.DETAIL))
            if self.lr:  # it may reach over the arrows, but not to the lines that turn there
                return max(CIRCLE, _ceil(note - 16)), 2 * CIRCLE
            return _ceil(CIRCLE + 2 * (note + 6)), CIRCLE
        boxes, arrangement = self.boxes, self.text_of(node_id)
        label_w = self.measurer.width(text.label, self.theme.node_font(node.category))
        detail_w = (
            self.measurer.width(text.detail, self.theme.font(TextRole.DETAIL))
            if text.detail
            else 0.0
        )
        if arrangement.single_line:  # label, gap, detail
            text_w = label_w + (boxes.gap + detail_w if text.detail else 0.0)
            thickness = boxes.height
        else:
            text_w = max(label_w, detail_w)
            thickness = boxes.detail_height if text.detail else boxes.height
        length = _ceil(text_w + boxes.padding)
        if shape is Shape.FOLDED:  # the folded strip is extra; text stays on the flat face
            length = _ceil(length + self.theme.metrics.fold_width)
        if shape is Shape.RECT and self.theme.node_style(node.category).texture is not None:
            length = _ceil(length + self.theme.metrics.texture_strip)  # the engraved strip
        if shape is Shape.PILL:
            return max(length, 64.0), thickness - 4
        length = max(length, boxes.min_width)
        if arrangement is TextLayout.ROTATED:  # upright: thin along x, long along y
            return thickness, length
        return length, thickness

    def _volume_geometry(self, node_id: str) -> tuple[float, float, float, float]:
        """(face width, face height, oblique depth, its horizontal part) of a volume."""
        fw, fh, depth = volume_geometry(self.g.node(node_id).params[VOLUME])
        return fw, fh, depth, depth * math.cos(math.radians(self.theme.metrics.cuboid_angle))

    def volume_extent(self, node_id: str) -> tuple[float, float]:
        """How far a volume reaches above and below its centre line: the oblique top above,
        the name and shape below (its footprint reserves the larger of the two both ways)."""
        fw, fh, depth, _ = self._volume_geometry(node_id)
        node = self.g.node(node_id)
        dy = depth * math.sin(math.radians(self.theme.metrics.cuboid_angle))
        below = 6 + self.theme.node_font(node.category).size * 1.15
        if self.texts[node_id].detail:
            below += self.theme.metrics.line_gap + self.theme.font(TextRole.DETAIL).size * 1.15
        return fh / 2 + dy, fh / 2 + below

    def _volume_size(self, node: GraphNode, text: NodeText) -> tuple[float, float]:
        """A volume's footprint: its face in the middle, with room for the oblique depth on
        both sides and above, and for the name and shape below (as much above), so wires
        meet the face level from the sides and straight from above or below."""
        fw, fh, depth, dx = self._volume_geometry(node.id)
        dy = depth * math.sin(math.radians(self.theme.metrics.cuboid_angle))
        label_font = self.theme.node_font(node.category)
        detail_font = self.theme.font(TextRole.DETAIL)
        below = 6 + label_font.size * 1.15
        widths = [self.measurer.width(text.label, label_font)]
        if text.detail:
            below += self.theme.metrics.line_gap + detail_font.size * 1.15
            widths.append(self.measurer.width(text.detail, detail_font))
        return _ceil(max(fw + 2 * dx, *widths) + 8), _ceil(fh + 2 * max(dy, below))

    def _uniform(self, sizes: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
        """With ``uniform_width``, single-line boxes all take the longest one's length (pills
        and circles keep theirs): a column (or row of upright boxes) reads like a table."""
        if not (self.boxes.uniform_width and self.text.single_line):
            return sizes
        boxes = [
            i
            for i in sizes
            if self._shape(i) not in (Shape.CIRCLE, Shape.PILL)
            and VOLUME not in self.g.node(i).params
        ]
        if not boxes:
            return sizes
        axis = 1 if self.text is TextLayout.ROTATED else 0  # the length runs along y upright
        longest = max(sizes[i][axis] for i in boxes)
        return {
            i: (size[:axis] + (longest,) + size[axis + 1 :]) if i in boxes else size
            for i, size in sizes.items()
        }

    def loop_pads(self, node_id: str) -> FC:
        """Space for state self-loops: above the node (LR) or to its right (TB)."""
        n = len(self.loops.get(node_id, ()))
        pad = self.opts.loop_clearance + 10 * (n - 1) + 6 if n else 0.0
        return (pad, 0.0) if self.lr else (0.0, pad)  # (cross before, cross after)

    def _edge_labels(self) -> dict[int, str]:
        """The shape of each tensor on the first edge that takes it on (of tensors on one line,
        all their shapes)."""
        first: dict[Tensor, int] = {}
        texts: dict[Tensor, dict[str, None]] = defaultdict(dict)
        for i, e in enumerate(self.g.edges):
            if e.source != e.target and (text := self.labeler.edge_label(self.g, e)):
                first.setdefault(self.tensor(i), i)
                texts[self.tensor(i)][text] = None
        return {first[tensor]: ", ".join(shapes) for tensor, shapes in texts.items()}

    def label_width(self, text: str) -> float:
        return self.measurer.width(text, self.theme.font(TextRole.ANNOTATION))

    def tensor(self, index: int) -> Tensor:
        """The tensor an edge carries (the first of them, where several share one line)."""
        e = self.g.edges[index]
        return self.joined.get((e.source, e.source_port), (e.source, e.source_port))

    def node_fc(self, node_id: str) -> FC:
        return self.fc(*self.sizes[node_id])

    # ------------------------------------------------------------------ frames

    def framed(self, group: Group) -> bool:
        """Frame a group unless it is a lone collapsed node (count 1), a pass-through
        container holding exactly one sub-group, or laid out by a block layout."""
        if group.type_name in BLOCK_LAYOUTS:  # framed only if the block layout asks for it
            return getattr(BLOCK_LAYOUTS[group.type_name], "framed", False)
        if group.parent == ROOT and group.id in self.g.metadata.get(MODELS, "").split(","):
            return True  # one of several models: always framed and named
        nodes = self.g.members(group.id)
        children = self.g.children(group.id)
        if group.count > 1:
            return not self.piled(group)
        if not children and len(nodes) <= 1:
            return False
        return nodes != () or len(children) > 1 or children[0].type_name == LOOP

    def piled(self, group: Group) -> bool:
        """Copies side by side of a single box are drawn as a pile of that box, without a frame
        around it (where its shape is that of a card)."""
        nodes = self.g.members(group.id)
        return (
            group.count > 1
            and group.repeat is RepeatKind.PARALLEL
            and len(nodes) == 1
            and not self.g.children(group.id)
            and self._shape(nodes[0].id) in (Shape.RECT, Shape.FOLDED)
            and VOLUME not in nodes[0].params
        )

    def title(self, group: Group) -> str:
        """The name on a frame; none where it would say nothing new: around a single box, which
        carries the name itself, or the same as the frame around it."""
        if len(self.g.members(group.id)) <= 1 and not self.g.children(group.id):
            return ""
        name = self._name(group)
        above = next((g for g in self.g.ancestors(group.id) if self.framed(g)), None)
        return "" if above is not None and name == self._name(above) else name

    @staticmethod
    def _name(group: Group) -> str:
        if group.label or group.type_name == LOOP:
            return group.label
        if group.type_name in CONTAINERS and group.module:
            return group.module.rsplit(".", 1)[-1]
        return group.type_name

    @staticmethod
    def badge(group: Group) -> str:
        """``×6``: so many layers, or so many side by side; ``×6 steps``: the same one again."""
        if group.count == 1:
            return ""
        return f"×{group.count}" + (" steps" if group.repeat is RepeatKind.TIME else "")

    @staticmethod
    def copies(group: Group) -> int:
        """How many work side by side."""
        return group.count if group.repeat is RepeatKind.PARALLEL else 1

    def _pads(self, group: Group) -> tuple[float, float, float, float, float]:
        """The room for a group's frame, or for the cards behind a pile: (flow before, flow
        after, cross before, cross after), and the least width of all."""
        behind, badge = reach(self.copies(group)), self.badge(group)
        if self.piled(group):
            pill = badge_box(badge, Point(0.0, 0.0), self.theme, self.measurer)
            top, bottom, left = pill.h / 2, behind, 0.0
            right, min_w = max(behind, pill.w / 2), 0.0
        elif self.framed(group):
            title, pad = self.title(group), self.opts.group_padding
            top = pad + (self.opts.title_height if title else 0)
            if badge and not title:  # more if the frame just inside has a badge as well
                top += 10 if any(self.badge(g) for g in self.g.children(group.id)) else 6
            left, right, bottom = pad, pad + behind, pad + behind
            title_w = self.measurer.width(title, self.theme.font(TextRole.GROUP_TITLE))
            badge_w = badge_box(badge, Point(0.0, 0.0), self.theme, self.measurer).w if badge else 0
            min_w = title_w + badge_w + 2 * pad + 24 + behind
        else:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        if self.lr:
            return left, right, top, bottom, min_w
        return top, bottom, left, right, min_w

    # ------------------------------------------------------------------ recursion

    def lift(self, node_id: str, group_id: str) -> str | None:
        """The item of ``group_id``'s level containing ``node_id`` (None if outside)."""
        if self.g.node(node_id).group == group_id:
            return node_id
        for gid in self.chain[node_id]:
            if gid != ROOT and self.g.group(gid).parent == group_id:
                return f"g:{gid}"
        return None

    def layout_group(self, group_id: str) -> _Block:
        special = BLOCK_LAYOUTS.get(self.g.group(group_id).type_name) if group_id != ROOT else None
        return (special or _Level)(self, group_id).solve()

    def first(self, group: Group) -> float:
        """When a group first runs: its place in the execution order."""
        return min((self.exec[n.id] for n in self.g.nodes_under(group.id)), default=1e9)

    def child(self, group: Group, room: Room) -> _Item:
        """A group inside another: laid out on its own in the room it has there, with its frame."""
        fb, fa, cb, ca, min_w = self._pads(group)
        self.rooms[group.id] = room.less(fb + fa)
        block = self.layout_group(group.id)
        lower = self._into_title(group, block, fb, cb)
        fb, cb = (fb, cb + lower) if self.lr else (fb + lower, cb)
        flow_size, cross_size = fb + block.flow + fa, cb + block.cross + ca
        spare = max(min_w - (flow_size if self.lr else cross_size), 0.0)
        ahead = 0.0 if self.title(group) else spare / 2  # below a title: in line with it
        if self.lr:
            flow_size, fb = flow_size + spare, fb + ahead
        else:
            cross_size, cb = cross_size + spare, cb + ahead
        key, order = f"g:{group.id}", self.first(group)
        return _Item(key, order, flow_size, cross_size, block=block, inner=(fb, cb))

    def _into_title(self, group: Group, block: _Block, fb: float, cb: float) -> float:
        """How far the badges of frames inside a frame reach into its title."""
        if not self.framed(group):
            return 0.0
        named = SceneGroup(group.id, Box(0.0, 0.0, 0.0, 0.0), self.title(group))
        frames = [
            self.frame(g, (fb + f, cb + c, fs, cs)) for g, (f, c, fs, cs) in block.frames.items()
        ]
        into = 0.0
        for title in caption_boxes(named, self.theme, self.measurer):
            for frame in frames:
                if frame.badge:
                    pill = caption_boxes(frame, self.theme, self.measurer)[-1]
                    if pill.x < title.right + 4 and title.x < pill.right + 4:
                        into = max(into, title.bottom + 1 - pill.y)
        return into

    def frame(self, group_id: str, place: tuple[float, float, float, float]) -> SceneGroup:
        """A frame at its place (flow, cross and their sizes), its cards included."""
        group = self.g.group(group_id)
        (x, y), (w, h) = self.xy(*place[:2]), self.xy(*place[2:])
        copies = self.copies(group)
        box = Box(x, y, w - reach(copies), h - reach(copies))
        return SceneGroup(group_id, box, self.title(group), self.badge(group), copies)

    def gap_beside(self, labels: list[str]) -> float:
        """The gap that wires with these shapes need at least, tracks aside."""
        size = self.theme.font(TextRole.ANNOTATION).size
        gap = self.opts.rank_gap
        if labels:
            along = self.lr and not self.upright_labels
            widest = max(self.label_width(text) for text in labels) if along else size
            gap = max(gap, widest + 16)
        return gap

    # ------------------------------------------------------------------ scene

    def scene(self) -> Scene:
        block = self.layout_group(ROOT)
        m = self.opts.margin
        width, height = self.xy(block.flow, block.cross)
        scene_nodes: list[Node] = []
        boxes: dict[str, Box] = {}
        for node in self.g.nodes:
            x, y = self.xy(*block.nodes[node.id])
            w, h = self.sizes[node.id]
            box = Box(m + x, m + y, w, h)
            text = self.texts[node.id]
            if VOLUME in node.params:  # the front face, in the middle of the footprint
                fw, fh, depth, dx = self._volume_geometry(node.id)
                face = Box(box.cx - fw / 2, box.cy - fh / 2, fw, fh)
                boxes[node.id] = face
                scene_nodes.append(
                    Node(
                        node.id,
                        face,
                        node.category,
                        text.label,
                        text.detail,
                        shape=Shape.CUBOID,
                        depth=depth,
                    )
                )
                continue
            boxes[node.id] = box
            scene_nodes.append(
                Node(
                    node.id,
                    box,
                    node.category,
                    text.label,
                    text.detail,
                    text=self.text_of(node.id),
                    copies=self.piles.get(node.id, 1),
                    circle=CIRCLE if self._shape(node.id) is Shape.CIRCLE else None,
                )
            )

        frames = []
        outer_first = sorted(block.frames.items(), key=lambda kv: len(self.g.ancestors(kv[0])))
        for gid, (f, c, fs, cs) in outer_first:  # painted in order: inner frames on top
            frames.append(self.frame(gid, (m + f, m + c, fs, cs)))

        edges = [self._route_edge(r, boxes, m) for r in block.routes]
        loops = [
            edge
            for n, indices in self.loops.items()
            for edge in self._loop_edges(indices, boxes[n], reach(self.piles.get(n, 1)))
        ]
        scene_nodes = self._place_notes(scene_nodes, edges)

        notes = []
        for (f, c), text in block.notes:
            x, y = self.xy(f, c)
            notes.append(Note(Point(m + x, m + y), text, TextAnchor.MIDDLE, TextRole.LABEL))
        wires = [s for e in (*edges, *loops) for s in stretches(self._path(e, boxes))]
        font = self.theme.font(TextRole.ANNOTATION)
        training = training_arrows(self.g, boxes, frames, wires, m + height, font, self.measurer)
        if training:  # some run underneath
            height = max(height, max(p.y for e in training for p in e.via) + LANE - m)
        beside = [p.x for e in training for p in e.via]  # they may run past the figure's sides
        before = max(BORDER - min(beside, default=BORDER), 0.0)
        width = before + max(width + 2 * m, max(beside, default=0.0) + BORDER)
        page = Box(-before, 0.0, width, height + 2 * m)
        around = self._surroundings(page, scene_nodes, frames, notes)
        carried = [self.tensor(r.edge) for r in block.routes]
        for edge, tensor in zip(edges, carried, strict=True):
            around.add_wire(self._path(edge, boxes), tensor)
        for k, edge in enumerate((*loops, *training)):
            around.add_wire(self._path(edge, boxes), k if edge in loops else edge.source)
        names = {  # from the arrow head backwards
            k: Label(
                e.label,
                self._path(e, boxes)[::-1],
                self.label_width(e.label),
                e.source,
                e.label_at,
            )
            for k, e in enumerate(training)
            if e.label
        }
        training = self._write(names, training, LabelStyle(font.size, False, self.lr), around)
        shapes = {
            k: Label(text, self._path(edges[k], boxes), self.label_width(text), carried[k])
            for k, r in enumerate(block.routes)
            if (text := self.labels.get(r.edge))
        }
        style = LabelStyle(font.size, self.upright_labels, self.lr)
        edges = self._write(shapes, edges, style, around)
        scene = Scene(page.w, page.h, title=self.g.name)
        items = (*frames, *scene_nodes, *edges, *loops, *training, *notes)
        scene.add(*(shifted(item, before, 0.0) for item in items) if before else items)
        if self.opts.legend:
            self._add_legend(scene, m + height + 20)
        return scene

    def _place_notes(self, nodes: list[Node], edges: list[Edge]) -> list[Node]:
        """A merge circle's note goes on a side no wire uses: above or below in a figure that
        reads from left to right, else right or left (the layout sized the box for that)."""
        used: dict[str, set[Side]] = defaultdict(set)
        for e in edges:
            if isinstance(e.source, str) and e.exit:
                used[e.source].add(e.exit)
            if isinstance(e.target, str) and e.entry:
                used[e.target].add(e.entry)
        placed = []
        for n in nodes:
            if n.circle and n.detail:
                options = (Side.TOP, Side.BOTTOM) if self.lr else (Side.RIGHT, Side.LEFT)
                free = [s for s in options if s not in used[n.id]]
                n = dataclasses.replace(n, note_side=(free or options)[0])
            placed.append(n)
        return placed

    def _sides(self, name: str) -> Side:
        if self.lr:
            table = {
                "flow_end": Side.RIGHT,
                "flow_start": Side.LEFT,
                "cross_after": Side.BOTTOM,
                "cross_before": Side.TOP,
            }
        else:
            table = {
                "flow_end": Side.BOTTOM,
                "flow_start": Side.TOP,
                "cross_after": Side.RIGHT,
                "cross_before": Side.LEFT,
            }
        return table[name]

    def _route_edge(self, route: _Route, boxes: dict[str, Box], m: float) -> Edge:
        e = self.g.edges[route.edge]
        edge = Edge(
            e.source,
            e.target,
            EdgeKind(e.kind),
            self._sides(route.exit),
            self._sides(route.entry),
            tuple(Point(m + x, m + y) for x, y in (self.xy(f, c) for f, c in route.points)),
            exit_at=self.exits.get(route.edge, 0.0),
        )
        return dataclasses.replace(edge, via=tuple(_simplify(self._path(edge, boxes))[1:-1]))

    @property
    def upright_labels(self) -> bool:
        """Beside upright boxes (rotated text, left → right) the tensor shapes stand upright
        too, so a gap between two boxes needs one line of text, not a whole label."""
        return self.lr and self.text is TextLayout.ROTATED

    def _surroundings(
        self, page: Box, nodes: list[Node], frames: list[SceneGroup], notes: list[Note]
    ) -> Surroundings:
        """All that a text beside a wire must not cover."""
        around = Surroundings(page, self.theme.metrics.label_halo)
        around.add(*(Box.centered(note.at.x, note.at.y, 16, 12) for note in notes))
        for frame in frames:
            around.add(*caption_boxes(frame, self.theme, self.measurer))
            around.add_frame(frame.box)
            if frame.copies > 1:
                around.add(*beside_card(frame.box, frame.copies))
                around.add_cards(frame.box, reach(frame.copies))
        for node in nodes:
            around.add(node.box, *beside_card(node.box, node.copies))
            if node.copies > 1:
                around.add(pile_badge(node, self.theme, self.measurer))
            if VOLUME in self.g.node(node.id).params:
                around.add(*self._beside_face(node.id, node.box))
        return around

    @staticmethod
    def _write(
        labels: dict[int, Label], edges: list[Edge], style: LabelStyle, around: Surroundings
    ) -> list[Edge]:
        """The edges with their labels (by position), each where there is room for it."""
        written = list(edges)
        places = place_labels(list(labels.values()), style, around)
        for (k, label), spot in zip(labels.items(), places, strict=True):
            if spot is not None:
                at, upright = spot
                written[k] = dataclasses.replace(
                    edges[k], label=label.text, label_at=at, label_upright=upright
                )
        return written

    def _path(self, edge: Edge, boxes: dict[str, Box]) -> list[Point]:
        """The corners of a routed edge, from box to box."""
        start, end = edge.source, edge.target
        if isinstance(start, str):
            at = boxes[start].anchor(edge.exit, edge.exit_at)
            start = off_cards(at, edge.exit, self.piles.get(start, 1))
        if isinstance(end, str):
            end = off_cards(boxes[end].anchor(edge.entry), edge.entry, self.piles.get(end, 1))
        return [start, *edge.via, end]

    def _beside_face(self, node_id: str, face: Box) -> tuple[Box, Box]:
        """What belongs to a volume besides its front face: the face at its back, and the name
        and shape written below."""
        above, below = (extent - face.h / 2 for extent in self.volume_extent(node_id))
        _, _, _, dx = self._volume_geometry(node_id)
        text, category = self.texts[node_id], self.g.node(node_id).category
        width = max(
            self.measurer.width(text.label, self.theme.node_font(category)),
            self.measurer.width(text.detail, self.theme.font(TextRole.DETAIL)),
        )
        return (
            Box(face.x + dx, face.y - above, face.w, face.h),
            Box(face.cx - width / 2, face.bottom + 6, width, below - 6),
        )

    def _loop_edges(self, indices: list[int], box: Box, behind: float) -> list[Edge]:
        """The state loops of a node, off the cards ``behind`` it."""
        edges, right = [], box.right + behind
        for k, index in enumerate(indices):
            lift = self.opts.loop_clearance + 10 * k
            span = 10 + 7 * k
            if self.lr:
                start, end = Point(box.cx + span, box.y), Point(box.cx - span, box.y)
                via = (Point(start.x, box.y - lift), Point(end.x, box.y - lift))
            else:
                start, end = Point(right, box.cy - span), Point(right, box.cy + span)
                via = (Point(right + lift, start.y), Point(right + lift, end.y))
            kind = EdgeKind(self.g.edges[index].kind)
            edges.append(Edge(start, end, kind, via=via, delay=kind is EdgeKind.STATE))
        return edges

    def _add_legend(self, scene: Scene, top: float) -> None:
        m = self.opts.margin
        categories, kinds = scene.categories(), scene.edge_kinds()
        room = self.opts.legend_width
        if room is None:
            room = max(scene.width - 2 * m, 560)
        for columns in (4, 3, 2, 1):
            legend = build_legend(
                self.theme, categories, kinds, Point(m, top), columns, self.measurer
            )
            if legend.box.w <= room or columns == 1:
                break
        scene.width = max(scene.width, legend.box.right + m)
        scene.height = legend.box.bottom + m
        add_legend(scene, self.theme, Point(m, top), columns, text=self.text)


def _simplify(points: list[Point]) -> list[Point]:
    """Drop repeated and collinear middle points."""
    out: list[Point] = []
    for p in points:
        if out and abs(out[-1].x - p.x) < 0.01 and abs(out[-1].y - p.y) < 0.01:
            continue
        if len(out) >= 2:
            a, b = out[-2], out[-1]
            if (abs(a.x - b.x) < 0.01 and abs(b.x - p.x) < 0.01) or (
                abs(a.y - b.y) < 0.01 and abs(b.y - p.y) < 0.01
            ):
                out[-1] = p
                continue
        out.append(p)
    return out


def _row_ends(
    levels: list[int], flight: dict[int, int], sizes: dict, gaps: dict, room: Room
) -> list[int]:
    """The ranks after which a row may end: those where a single tensor goes on; and in a
    stretch between two of these that is too long for a row even so, the best places inside it,
    which leave few rows, few tensors going on side by side, and no row half empty.

    ``flight``: how many tensors go on after each rank (left out: no row can end there)."""
    start, flow = [], 0.0
    for r in levels:
        start.append(flow)
        flow += sizes[r] + gaps[r]
    limit = max(room.wrap, min(SLACK * max(sizes[r] for r in levels), room.most), 1.0)
    ends: list[int] = []
    first = 0  # of the stretch
    for n, r in enumerate(levels):
        if r != levels[-1] and flight.get(r, 2) > 1:
            continue
        best = {first - 1: (0.0, 0)}  # where a row ends → (cost up to there, where the last did)
        for j in range(first, n + 1):
            if j < n and levels[j] not in flight:
                continue
            others = flight[levels[j]] - 1 if j < n else 0
            for i in range(j, first - 1, -1):  # a row from i to j
                length = start[j] + sizes[levels[j]] - start[i]
                if length > limit and i < j and j in best:
                    break
                if i - 1 in best:
                    empty = 1 - min(length / limit, 1.0) if j < n else 0.0
                    cost = best[i - 1][0] + 3 + others + 2 * empty**2
                    best[j] = min(best.get(j, (math.inf, 0)), (cost, i - 1))
        end = n
        while end >= first:
            ends.append(levels[end])
            end = best[end][1]
        first = n + 1
    return sorted(ends)[:-1]


def _best_cuts(
    levels: list[int],
    cuts: list[int],
    sizes: dict,
    gaps: dict,
    width: float,
    most: float = math.inf,
) -> list[int]:
    """Row breaks (after the given ranks) for wrapping: the fewest rows whose widest row is
    no wider than ``width`` (or than the widest unbreakable block + 15 %, when that block is
    nearly as wide or wider, but at ``most`` so wide), balanced so that the widest row is as
    narrow as possible.

    The legal cuts split the ranks into unbreakable units; greedy packing finds the fewest
    rows, then a small dynamic programme balances them (O(units² × rows))."""
    start, end, flow = {}, {}, 0.0
    for i, r in enumerate(levels):
        start[r] = flow
        flow += sizes[r]
        end[r] = flow
        flow += gaps[r] if i < len(levels) - 1 else 0
    units: list[tuple[int, int]] = []  # (first rank, last rank)
    first = levels[0]
    for i, r in enumerate(levels):
        if r in cuts or i == len(levels) - 1:
            units.append((first, r))
            if i < len(levels) - 1:
                first = levels[i + 1]

    def span(i: int, j: int) -> float:  # width of a row holding units i..j
        return end[units[j][1]] - start[units[i][0]]

    widest_unit = max(span(i, i) for i in range(len(units)))
    # a block (nearly) as wide as ``width`` sets the pace — e.g. a frame that wrapped itself
    # to fit: 15 % slack beats a row holding a lone pill
    limit = max(width, min(widest_unit * SLACK, most))
    rows, i = 0, 0
    while i < len(units):  # greedy: as many units per row as fit → fewest rows
        j = i
        while j + 1 < len(units) and span(i, j + 1) <= limit + 0.5:
            j += 1
        rows, i = rows + 1, j + 1

    n = len(units)
    inf = float("inf")
    best = [[inf] * (rows + 1) for _ in range(n + 1)]  # best[j][k]: units[:j] in k rows
    back = [[0] * (rows + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    for k in range(1, rows + 1):
        for j in range(1, n + 1):
            for i in range(k - 1, j):
                value = max(best[i][k - 1], span(i, j - 1))
                if value < best[j][k] - 1e-9:
                    best[j][k], back[j][k] = value, i
    total = span(0, n - 1)
    if best[n][rows] > 0.8 * total and total <= most:
        return []  # a second row that saves < 20 % of the width would only strand small items
    breaks, j = [], n
    for k in range(rows, 0, -1):
        i = back[j][k]
        if i > 0:
            breaks.append(units[i - 1][1])
        j = i
    return sorted(breaks)


@dataclass
class _Net:
    """One tensor among the items of a level: the item (or port) it comes from, the edges that
    take it to others, and its lane past the ranks in between: one, however many they are."""

    source: str
    ends: list[tuple[int, str]] = field(default_factory=list)  # (edge, item)
    lane: dict[int, str] = field(default_factory=dict)  # rank → its slot there


class _Level:
    """Layout of the items directly inside one group.

    Every edge takes its course through channels, where each tensor has a track of its own
    (:mod:`tensorgami.layout.tracks`): the gap after a rank, ``("gap", rank)`` (after the last
    one of a row, the gutter beside it), the gutter before a row, ``("start", row)``, the space
    below a row, ``("row", row)``, and the ways past whole rows, beside all of them:
    ``("past", "before")``, and ``("past", "after")`` for what comes in from the side."""

    def __init__(self, run: _Run, group_id: str) -> None:
        self.run, self.gid, self.room = run, group_id, run.rooms[group_id]
        self.items: dict[str, _Item] = {}
        self.groups = {f"g:{child.id}": child for child in run.g.children(group_id)}
        for key, group in self.groups.items():  # laid out once it is known what is beside it
            self.items[key] = _Item(key, run.first(group), 0.0, 0.0)
        for node in run.g.members(group_id):
            fs, cs = run.node_fc(node.id)
            before, after = run.loop_pads(node.id)
            self.items[node.id] = _Item(
                node.id,
                run.exec[node.id],
                fs,
                before + cs + after,
                node=node.id,
                inner=(0.0, before),
            )
        self.forward: list[tuple[int, str, str]] = []  # (edge, source item, target item)
        self.back: list[tuple[int, str, str]] = []  # feedback, such as the state of a loop
        self.entering: list[tuple[int, str]] = []  # (edge, target item): source is outside
        self.leaving: list[tuple[int, str]] = []  # (edge, source item): target is outside
        for i, e in enumerate(run.g.edges):
            if e.source == e.target:
                continue
            a, b = run.lift(e.source, group_id), run.lift(e.target, group_id)
            if a is None and b is not None:
                self.entering.append((i, b))
            elif b is None and a is not None:
                self.leaving.append((i, a))
            elif a is not None and a != b:
                later = self.items[a].order < self.items[b].order
                (self.forward if later else self.back).append((i, a, b))
        self.fed_back = {i for i, _, _ in self.back}

    # ------------------------------------------------------------------ pipeline

    def solve(self) -> _Block:
        if not self.items:
            return _Block(0.0, 0.0)
        self._rank()
        self._add_ports()
        self._lay_out_groups()
        self._arrange([sorted({it.rank for it in self.items.values()})])
        rows = self._rows()
        if len(rows) > 1:
            self._arrange(rows)
        self._place_flow()
        self._place_rows()
        return self._compose()

    def _arrange(self, rows: list[list[int]]) -> None:
        """Everything but the places along the flow, for these rows of ranks."""
        self.rows = rows
        self.row_of = {r: k for k, row in enumerate(rows) for r in row}
        self._add_lanes()
        self._order()
        self._spread_exits()
        self._add_side_channels()
        self._place_cross()
        self._take_courses()

    def _side(self, index: int, item_key: str) -> bool:
        """Does the edge enter this item from the side? (Where it only leaves a module, to a
        port, it is a wire like any other.)"""
        side = index in self.run.side_inputs and index not in self.fed_back
        return side and not self.items[item_key].dummy

    def _rank(self) -> None:
        preds: dict[str, dict[str, int]] = defaultdict(dict)  # item → predecessor → min. step
        succs = defaultdict(set)
        for index, a, b in self.forward:
            step = 0 if self._side(index, b) else 1  # fed from the side: beside its source
            preds[b][a] = max(preds[b].get(a, 0), step)
            succs[a].add(b)
        ordered = sorted(self.items.values(), key=lambda it: it.order)
        for it in ordered:
            it.rank = max(
                (self.items[p].rank + step for p, step in preds[it.key].items()), default=0
            )
        for it in ordered:  # pull pure sources next to their first consumer
            if not preds[it.key] and succs[it.key]:
                it.rank = max(0, min(self.items[s].rank for s in succs[it.key]) - 1)

    def _add_ports(self) -> None:
        """A border port for each outside tensor that reaches *past* the first rank (or for
        each inside tensor leaving from *before* the last rank). Once a border has one, every
        tensor crossing it gets one, so no two cross it at the same height."""
        self.port_of: dict[int, str] = {}  # edge → port item key
        last = max(it.rank for it in self.items.values())
        entering: dict[Tensor, list[tuple[int, str]]] = defaultdict(list)
        for index, b in self.entering:
            if not self._side(index, b):
                entering[self.run.tensor(index)].append((index, b))
        leaving: dict[Tensor, list[tuple[int, str]]] = defaultdict(list)
        for index, a in self.leaving:
            leaving[self.run.tensor(index)].append((index, a))
        if any(self.items[b].rank > 0 for edges in entering.values() for _, b in edges):
            for it in self.items.values():
                it.rank += 1
            last += 1
            for n, edges in enumerate(entering.values()):
                self._add_port(f"pi:{n}", -1 + n * 1e-3, 0, edges)
        if any(self.items[a].rank < last for edges in leaving.values() for _, a in edges):
            for n, edges in enumerate(leaving.values()):
                self._add_port(f"po:{n}", 1e9 + n, last + 1, edges)

    def _add_port(self, key: str, order: float, rank: int, edges: list[tuple[int, str]]) -> None:
        self.items[key] = _Item(key, order, 0.0, DUMMY_CROSS, dummy=True, port=True, rank=rank)
        self.port_of |= dict.fromkeys((index for index, _ in edges), key)

    def _lay_out_groups(self) -> None:
        """The groups inside, each in the room it has here."""
        boxes = {it.rank for it in self.items.values() if not self._is_small(it)}
        room = self._between_gutters() if len(boxes) > 1 else self.room
        for key, group in self.groups.items():
            rank = self.items[key].rank
            item = self.run.child(group, room.beside(self._companions(rank)))
            item.rank = rank
            self.items[key] = item

    def _companions(self, rank: int) -> float:
        """What a group shares its row with, along the flow: what follows it and is too small
        for a row of its own, and the same before it if the level begins with that. Nothing, if
        this would take too much of the row."""
        ranks: dict[int, list[_Item]] = defaultdict(list)
        for it in self.items.values():
            ranks[it.rank].append(it)
        shapes: dict[int, list[str]] = defaultdict(list)
        for index, a, _ in self.forward:
            if index in self.run.labels:
                shapes[self.items[a].rank].append(self.run.labels[index])

        def small(r: int) -> bool:
            return all(self._is_small(it) for it in ranks[r])

        def taken(r: int, gap: int) -> float:
            ports = any(all(it.port for it in ranks[side]) for side in (gap, gap + 1))
            size = max(it.flow_size for it in ranks[r])
            return size + (PORT_GAP if ports else self.run.gap_beside(shapes[gap]))

        after = takewhile(small, range(rank + 1, len(ranks)))
        before = list(takewhile(small, range(rank - 1, -1, -1)))
        if before and before[-1] > 0:  # it can stand with the boxes that come before it
            before = []
        company = sum(taken(r, r - 1) for r in after) + sum(taken(r, r) for r in before)
        return company if company <= COMPANY * self.room.most else 0.0

    def _is_small(self, item: _Item) -> bool:
        if item.node is None:
            return item.dummy
        circle = self.run._shape(item.node) is Shape.CIRCLE
        return circle or self.run.g.node(item.node).category in SMALL

    def _pairs(self) -> list[tuple[int, str, str]]:
        """Every link routed at this level: internal edges and port connections."""
        pairs = list(self.forward)
        pairs += [(i, self.port_of[i], b) for i, b in self.entering if i in self.port_of]
        pairs += [(i, a, self.port_of[i]) for i, a in self.leaving if i in self.port_of]
        return pairs

    def _add_lanes(self) -> None:
        """A slot for each tensor in every rank it passes on the way to others in its row."""
        self.items = {k: it for k, it in self.items.items() if it.port or not it.dummy}
        self.nets: dict[Tensor, _Net] = {}
        for index, a, b in self._pairs():
            self.nets.setdefault(self.run.tensor(index), _Net(a)).ends.append((index, b))
        for (node, port), net in self.nets.items():
            source = self.items[net.source]
            far = max(
                (b for _, b in net.ends if self._rows_down(net.source, b) == 0),
                key=lambda b: self.items[b].rank,
                default=net.source,
            )
            for r in range(source.rank + 1, self.items[far].rank):
                key = net.lane[r] = f"d:{net.source}>{far}:{node}:{port}:{r}"
                self.items[key] = _Item(
                    key, source.order + 0.5, 0.0, DUMMY_CROSS, dummy=True, rank=r
                )

    def _wire(self, index: int) -> tuple:
        """What has a line of its own: a tensor, and, apart from it, the same fed back."""
        tensor = self.run.tensor(index)
        return (*tensor, "back") if index in self.fed_back else tensor

    def _rows_down(self, a: str, b: str) -> int:
        """How many rows below ``a`` stands ``b``?"""
        return self.row_of[self.items[b].rank] - self.row_of[self.items[a].rank]

    def _path(self, index: int, a: str, b: str) -> list[str]:
        """The items an edge passes from ``a`` to ``b``: one per rank along a row, none on the
        way to another row."""
        if self._rows_down(a, b):
            return [a, b]
        lane = self.nets[self.run.tensor(index)].lane
        return [a, *(lane[r] for r in range(self.items[a].rank + 1, self.items[b].rank)), b]

    def _order(self) -> None:
        ranks: dict[int, list[str]] = defaultdict(list)
        for it in sorted(self.items.values(), key=lambda it: (it.order, it.key)):
            ranks[it.rank].append(it.key)
        # item → its neighbours → where on them the wires end (0: at the top, 1: the bottom)
        up: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        down: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for index, a, b in self._pairs():
            for x, y in pairwise(self._path(index, a, b)):
                up[y][x].append(self._offset(x, index, "out") / self.items[x].cross_size)
                down[x][y].append(self._offset(y, index, "in") / self.items[y].cross_size)
        # the source of a side input stands before the module it feeds (on the side its
        # wire enters), in every sweep, so the ranks around follow that order
        beside = [
            (a, b)
            for index, a, b in self.forward
            if self._side(index, b) and self.items[a].rank == self.items[b].rank
        ]

        def keep_beside(keys: list[str]) -> None:
            for a, b in beside:
                if a in keys and keys.index(a) > keys.index(b):
                    keys.remove(a)
                    keys.insert(keys.index(b), a)

        for keys in ranks.values():
            keep_beside(keys)
        self.beside = {k for pair in beside for k in pair}  # start level, as parallel stacks
        pos = {k: i for keys in ranks.values() for i, k in enumerate(keys)}
        levels = sorted(ranks)
        for sweep in range(4):
            sequence = levels[1:] if sweep % 2 == 0 else list(reversed(levels[:-1]))
            neighbours = up if sweep % 2 == 0 else down
            for r in sequence:
                keys = ranks[r]

                def place(k: str, nb=neighbours) -> tuple[float, float]:
                    """The middle of its neighbours, then of its places on them: two inputs of
                    one module stand in the order in which it takes them."""
                    if not (linked := nb.get(k)):
                        return pos[k], 0.0
                    ends = [sum(places) / len(places) for places in linked.values()]
                    return sum(pos[x] for x in linked) / len(linked), sum(ends) / len(ends)

                keys.sort(key=lambda k: (*place(k), pos[k]))
                keep_beside(keys)
                for i, k in enumerate(keys):
                    pos[k] = i
        self.ranks = ranks
        self.rank_size = {r: max(self.items[k].flow_size for k in ranks[r]) for r in levels}

    def _spread_exits(self) -> None:
        """Several tensors leave one box side by side, in the order of the places they go to;
        the first output stays in the middle, on the line of the box (if there is room)."""
        run, items = self.run, self.items
        place = {k: i for keys in self.ranks.values() for i, k in enumerate(keys)}
        below = len(items)  # more than any place: what goes down to another row leaves last
        links = [
            (
                index,
                a,
                "flow_end",
                below * self._rows_down(a, b) + place[self._path(index, a, b)[1]],
            )
            for index, a, b in self._pairs()
        ]
        links += [
            (index, a, "flow_end", place[a])
            for index, a in self.leaving
            if index not in self.port_of
        ]
        links += [  # what is fed back: the furthest leaves last
            (index, a, self._back_sides(a, b)[0], len(items) - items[b].rank)
            for index, a, b in self.back
        ]
        outputs: dict[tuple[str, str], dict] = defaultdict(lambda: defaultdict(list))
        for index, a, side, to in links:
            if items[a].node:
                outputs[a, side][self._wire(index)].append(to)
        entered = {b for _, a, b in self.back if self._back_sides(a, b)[1] == "cross_after"}
        exits: dict[tuple, float] = {}
        for (a, side), to in outputs.items():
            order = sorted(to, key=lambda t: (len(t), min(to[t]), sum(to[t]) / len(to[t]), t[1]))
            main = order.index(min(order, key=lambda t: (len(t), t[1])))
            if taken := side == "cross_after" and a in entered:  # there it comes from the right
                main = len(order)
            count = len(order) + taken
            places = run.side_by_side(items[a].node, side, count, main, fixed=taken)
            exits |= {(side, wire): at for wire, at in zip(order, places, strict=False)}
        run.exits |= {
            index: exits[side, self._wire(index)] for index, a, side, _ in links if items[a].node
        }

    # ------------------------------------------------------------------ side inputs

    def _indent(self, item_key: str) -> float:
        """How far into its rank an item starts: centred, unless it is one of two parallel
        stacks, which start level."""
        it = self.items[item_key]
        return 0.0 if item_key in self.beside else (self.rank_size[it.rank] - it.flow_size) / 2

    def _side_entry(self, item_key: str, edge: int) -> float:
        """How far along an item a side input enters it: at the middle of a node, or where its
        path goes on inside a module."""
        it = self.items[item_key]
        if it.node is not None:
            return it.inner[0] + self.run.node_fc(it.node)[0] / 2
        return it.inner[0] + it.block.in_paths[edge][0][0]

    def _clear_above(self, item_key: str, edge: int) -> bool:
        """Can a side input come down to an item without touching what stands above it?"""
        keys = self.ranks[self.items[item_key].rank]
        at = self._indent(item_key) + self._side_entry(item_key, edge)
        return not any(
            self._indent(k) - TRACK < at < self._indent(k) + self.items[k].flow_size + TRACK
            for k in keys[: keys.index(item_key)]
            if not self.items[k].dummy
        )

    def _add_side_channels(self) -> None:
        """A side input that cannot come straight down runs to its target just above it, each
        tensor on a track of its own (the first is the upper one)."""
        turns: dict[str, dict[Tensor, tuple[set, set]]] = defaultdict(dict)
        for index, a, b in self._side_links():
            if a is None and self._clear_above(b, index):
                continue
            beside = a is not None and self.items[a].rank == self.items[b].rank
            after, reach = turns[b].setdefault(self.run.tensor(index), (set(), set()))
            after.add(self._side_entry(b, index))
            reach.add(FAR if beside else -FAR)  # from the gap after its rank, or before it
        self.side_channels = {
            b: assign({t: Turn((), *(tuple(sorted(s)) for s in ends)) for t, ends in of.items()})
            for b, of in turns.items()
        }

    def _side_links(self) -> list[tuple[int, str | None, str]]:
        """The side inputs of this level (source ``None``: one from outside)."""
        inside = [(i, a, b) for i, a, b in self.forward if self._side(i, b)]
        return inside + [(i, None, b) for i, b in self.entering if self._side(i, b)]

    def _room_above(self, item_key: str) -> float:
        """What the side inputs above an item need beyond the usual gap."""
        channels = self.side_channels.get(item_key)
        return channels.width if channels else 0.0

    def _top(self, item_key: str) -> float:
        """The upper edge of an item, side inputs above it included."""
        room = self._room_above(item_key) + self.run.opts.node_gap / 2
        return self.items[item_key].cross - (room if item_key in self.side_channels else 0.0)

    # ------------------------------------------------------------------ cross axis

    def _offset(self, item_key: str, edge: int, side: str) -> float:
        """Cross-axis position, from the top of the item, where ``edge`` leaves (``out``) or
        enters (``in``) it."""
        it = self.items[item_key]
        if it.dummy:
            return it.cross_size / 2
        if it.node is not None:
            exit_at = self.run.exits.get(edge, 0.0) if side == "out" else 0.0
            return it.inner[1] + self.run.node_fc(it.node)[1] / 2 + exit_at
        paths = it.block.out_paths if side == "out" else it.block.in_paths
        if edge not in paths:
            return it.cross_size / 2
        return it.inner[1] + paths[edge][-1 if side == "out" else 0][1]

    def _constraints(self) -> tuple[dict, dict]:
        """For each item: (neighbour, own offset, neighbour offset) along every link."""
        ups, downs = defaultdict(list), defaultdict(list)
        for index, a, b in self._pairs():
            if self._side(index, b) or self._rows_down(a, b):
                continue
            for x, y in pairwise(self._path(index, a, b)):
                off_x = self._offset(x, index, "out")
                off_y = self._offset(y, index, "in")
                ups[y].append((x, off_y, off_x))
                downs[x].append((y, off_x, off_y))
        return ups, downs

    def _place_cross(self) -> None:
        ups, downs = self._constraints()
        gap = self.run.opts.node_gap

        def place(keys: list[str], use_successors: bool) -> None:
            prev_end = None
            for k in keys:
                it = self.items[k]
                links = ups[k] or (downs[k] if use_successors else [])
                wanted = None
                if links:
                    wanted = sum(self.items[n].cross + n_off - own for n, own, n_off in links)
                    wanted /= len(links)
                spacing = gap / 2 if it.dummy else gap + self._room_above(k)
                if prev_end is None:
                    top = wanted if wanted is not None else 0.0
                else:
                    floor = prev_end + spacing
                    top = floor if wanted is None else max(wanted, floor)
                it.cross = top
                prev_end = top + it.cross_size

        for second in (False, True):
            for r in sorted(self.ranks):
                place(self.ranks[r], use_successors=second)
        low = min(self._top(k) for k in self.items)
        for it in self.items.values():
            it.cross -= low

    def _exit_cross(self, item_key: str, edge: int) -> float:
        return self.items[item_key].cross + self._offset(item_key, edge, "out")

    def _entry_cross(self, item_key: str, edge: int) -> float:
        """The height at which an edge comes to an item; a side input runs just above it."""
        it = self.items[item_key]
        if self._side(edge, item_key):
            channels = self.side_channels[item_key]
            lower = channels.width - TRACK * channels.of[self.run.tensor(edge)]
            return it.cross - self.run.opts.node_gap / 2 - lower
        return it.cross + self._offset(item_key, edge, "in")

    # ------------------------------------------------------------------ rows

    def _rows(self) -> list[list[int]]:
        """Split the level into balanced rows when it is longer than its room (``wrap_width``
        less the frames around it): a frame too wide for the page wraps inside, and its rows
        read like lines of text. Top → bottom, the same with ``wrap_height``: a tall network
        stands in columns side by side, like a newspaper's.

        A row ends where a single tensor goes on, so a residual block, with its skip alongside,
        stays whole while it fits in a row. A longer one ends wherever it is best, and all the
        tensors in flight there go on side by side."""
        levels = sorted(self.ranks)
        if math.isinf(self.room.wrap) or len(levels) < 2:
            return [levels]
        sizes, gaps = self.rank_size, {r: self._gap(r) for r in levels}
        if sum(sizes.values()) + sum(gaps[r] for r in levels[:-1]) <= self.room.wrap:
            return [levels]
        room = self._between_gutters()
        ends = _row_ends(levels, self._in_flight(), sizes, gaps, room)
        chosen = _best_cuts(levels, ends, sizes, gaps, room.wrap, room.most)
        rows = [[levels[0]]]
        for before, r in pairwise(levels):
            if before in chosen:
                rows.append([])
            rows[-1].append(r)
        return self._join_small_rows(rows, gaps, JOIN * room.wrap)

    def _between_gutters(self) -> Room:
        """The room for rows: wrapped inside a frame, they get a gutter on both sides."""
        return self.room if self.gid == ROOT else self.room.less(2 * self._gutter())

    def _in_flight(self) -> dict[int, int]:
        """How many tensors go on after each rank where a row can end: not next to the ports,
        which would then have a row of their own."""
        ports = {r for r, keys in self.ranks.items() if all(self.items[k].port for k in keys)}
        flight = dict.fromkeys((r for r in self.ranks if not {r, r + 1} & ports), 0)
        for net in self.nets.values():
            last = max(self.items[b].rank for _, b in net.ends)
            for r in range(self.items[net.source].rank, last):
                if r in flight:
                    flight[r] += 1
        return flight

    def _join_small_rows(
        self, rows: list[list[int]], gaps: dict[int, float], most: float
    ) -> list[list[int]]:
        """A row holding nothing but pills and merge circles joins its neighbour, unless this
        gets longer than ``most``: a lone ``output`` on a line of its own, with a wire across the
        page to reach it, reads worse than a slightly longer row."""

        def small(row: list[int]) -> bool:
            return all(self._is_small(self.items[k]) for r in row for k in self.ranks[r])

        joined: list[list[int]] = []
        for row in rows:
            if joined and (small(row) or small(joined[-1])):
                both = joined[-1] + row
                length = sum(self.rank_size[r] for r in both) + sum(gaps[r] for r in both[:-1])
                if length <= most:
                    joined[-1] = both
                    continue
            joined.append(row)
        return joined

    # ------------------------------------------------------------------ courses

    def _take_courses(self) -> None:
        """Set the course of every edge and the tracks of every gap along the rows (those
        between the rows depend on where these end up)."""
        self.bounds = [self._bounds(row) for row in self.rows]
        self.lead: dict[int, float] = {}  # from a rank to the first track after it, at least
        self.courses = Courses(self._wire)
        self._set_courses()
        self.courses.turn_in_gaps(self._beyond)

    def _bounds(self, row: list[int]) -> tuple[float, float]:
        """The cross extent of a row."""
        keys = [k for r in row for k in self.ranks[r]]
        ends = (self.items[k].cross + self.items[k].cross_size for k in keys)
        return min(self._top(k) for k in keys), max(ends)

    def _beyond(self, channel: Channel) -> tuple[float, float]:
        """The heights at which a wire in a gap has left its row, above and below."""
        name, at = channel
        if name == "past":
            return -FAR, FAR
        low, high = self.bounds[self.row_of[at] if name == "gap" else at]
        return low - TRACK, high + TRACK

    def _set_courses(self) -> None:
        """The courses of all edges between the items as these stand now."""
        links = [*self._pairs(), *(link for link in self._side_links() if link[1] is None)]
        self.courses.steps = {index: self._course(index, a, b) for index, a, b in links}
        self.courses.steps |= {index: self._back_course(index, a, b) for index, a, b in self.back}

    def _course(self, index: int, a: str | None, b: str) -> list[Step]:
        """The course of an edge from ``a`` (``None``: a side input, from the border above) to
        ``b``. Along its row it goes from lane to lane. Into another row: down the gap after
        ``a``, along the space between the rows, round any others in between, and down the gap
        before ``b``."""
        there = self.row_of[self.items[b].rank]
        if a is None:
            if there == 0:
                return self._down_to(b, index, [])
            # beside the rows above, beyond the wires that turn into the next one
            around = [Step(("past", "after"), ABOVE, BELOW), Step(("row", there - 1))]
            return self._down_to(b, index, around)
        source, height = self.items[a], self._exit_cross(a, index)
        if source.rank == self.items[b].rank:  # from beside it: out, and back above it
            return [Step(("gap", source.rank), height, self._entry_cross(b, index), BACK)]
        here, steps = self.row_of[source.rank], []
        if here == there:
            for r, k in enumerate(self._path(index, a, b)[1:], source.rank):
                end = self._entry_cross(k, index)
                steps.append(Step(("gap", r), height, end))
                height = end
            return steps
        steps = [Step(("gap", source.rank), height, BELOW), Step(("row", here))]
        if there > here + 1:  # past the rows in between
            around = Step(("past", "before"), (here + 1) * ROW, there * ROW, OVER)
            steps += [around, Step(("row", there - 1))]
        return self._down_to(b, index, steps)

    def _down_to(self, b: str, index: int, steps: list[Step]) -> list[Step]:
        """A course that comes to ``b`` from above its row: straight down to it as a side input,
        if nothing is in the way, or by the gap before it."""
        if self._side(index, b) and self._clear_above(b, index):
            if steps:
                steps[-1] = dataclasses.replace(steps[-1], end=self._side_level(b, index))
            return steps
        return [*steps, Step(self._gap_before(b), ABOVE, self._entry_cross(b, index))]

    def _gap_before(self, item_key: str) -> Channel:
        rank = self.items[item_key].rank
        row = self.row_of[rank]
        return ("start", row) if rank == self.rows[row][0] else ("gap", rank - 1)

    def _back_sides(self, a: str, b: str) -> tuple[str, str]:
        """The sides by which feedback leaves and enters: below, unless a box stands there."""
        if self.items[a].rank < self.items[b].rank:  # drawn earlier than what it goes back to
            return "flow_end", "flow_start"

        def open_below(key: str) -> bool:
            keys = self.ranks[self.items[key].rank]
            below = keys[keys.index(key) + 1 :]
            return self.items[key].node is not None and all(self.items[k].dummy for k in below)

        return (
            "cross_after" if open_below(a) else "flow_end",
            "cross_after" if open_below(b) else "flow_start",
        )

    def _back_course(self, index: int, a: str, b: str) -> list[Step]:
        """The course of an edge back to an earlier item: along the space below its row, and
        up the gutter where its target is in a row above."""
        source, target = self.items[a], self.items[b]
        here, there = self.row_of[source.rank], self.row_of[target.rank]
        if here < there:
            return self._course(index, a, b)
        (exit_side, entry_side), start, end = self._back_sides(a, b), None, None
        steps, last = [], []
        if exit_side == "flow_end":
            steps = [Step(("gap", source.rank), self._exit_cross(a, index), BELOW)]
        else:
            start = source.flow + source.flow_size / 2 + self.run.exits.get(index, 0.0)
        if entry_side == "flow_start":
            last = [Step(self._gap_before(b), BELOW, self._entry_cross(b, index))]
        else:
            end = target.flow + target.flow_size / 2
        steps.append(Step(("row", here), start, None, BACK))
        for k in range(here, there, -1):
            steps += [Step(("start", k), BELOW, ABOVE), Step(("row", k - 1), None, None, UP)]
        steps[-1] = dataclasses.replace(steps[-1], end=end)
        return steps + last

    def _way(self, index: int, b: str) -> list[FC]:
        """The corners of an edge on its course to ``b``."""
        points, steps = self.courses.corners(index), self.courses.steps[index]
        if self._side(index, b) and steps and steps[-1].channel[0] != "row":
            points.append((self._side_level(b, index), self._entry_cross(b, index)))
        return points

    def _side_level(self, b: str, index: int) -> float:
        """Where along the flow a side input enters ``b``."""
        return self.items[b].flow + self._side_entry(b, index)

    # ------------------------------------------------------------------ flow axis

    def _gutter(self) -> float:
        """Beside wrapped rows, for the wires turning into the next one: with the margin or
        the frame's padding around it, they stay clear of the border."""
        opts = self.run.opts
        around = opts.margin if self.gid == ROOT else opts.group_padding
        return max(TURN + BORDER - around, 0.0)

    def _gap(self, r: int) -> float:
        """The gap after rank ``r``: room for the shapes written there and for its tracks."""
        run, tracks = self.run, self.courses.tracks("gap", r)
        lead = arrow = run.theme.metrics.arrow_length + 4
        crowded = tracks.count > 1
        self.lead[r] = lead if crowded else 0.0
        for keys in (self.ranks.get(r), self.ranks.get(r + 1)):
            if keys and all(self.items[k].port for k in keys):
                return PORT_GAP + tracks.width
        gap = run.opts.rank_gap
        size = run.theme.font(TextRole.ANNOTATION).size
        for index, a, b in self._pairs():
            label = run.labels.get(index)
            if not label or self.items[a].rank != r or self._rows_down(a, b):
                continue  # on the way to another row, there is room between the two
            start = self._exit_cross(a, index)
            straight = (
                self.items[b].rank == r + 1 and abs(start - self._entry_cross(b, index)) < 0.5
            )
            if run.lr:
                need = (size if run.upright_labels else run.label_width(label)) + 16
                gap = max(gap, need if straight else 2 * need)  # bent: on one half of the gap
                beside = (start - size - 6, start)
            else:
                need = size + 8
                gap = max(gap, size + 18)
                beside = (start, start + run.label_width(label) + 6)
            crossed = straight and tracks.crossed(*beside)
            crowded = crowded or crossed
            if not straight:  # on the way to its track, or before all that cross it
                need -= TRACK * tracks.of.get(self.run.tensor(index), 0)
            if not straight or crossed:
                lead = max(lead, need)
        if crowded:
            self.lead[r] = lead
            gap = max(gap, lead + tracks.width + arrow)
        return gap

    def _place_flow(self) -> None:
        """The ranks of each row one after the other; a row shorter than the longest is centred
        under it, so the wire from the row before comes back to the middle and the white space
        is shared on both sides."""
        tracks, first = self.courses.tracks, self.courses.first
        starts = [tracks("start", k) for k in range(len(self.rows))]
        before = max((self._gutter() + t.width for t in starts if t.count), default=0.0)
        past = tracks("past", "before")
        if past.count:  # outside all that turns into a row
            before = max(before, self._gutter()) + TRACK + past.width
        self.rank_span: dict[int, tuple[float, float]] = {}
        gaps: dict[int, float] = {}
        ends = []
        for row in self.rows:
            flow = before
            for r in row:
                self.rank_span[r], gaps[r] = (flow, flow + self.rank_size[r]), self._gap(r)
                flow = self.rank_span[r][1] + gaps[r]
            ends.append(self.rank_span[row[-1]][1])
        longest = max(ends)
        for n, (row, end) in enumerate(zip(self.rows, ends, strict=True)):
            shift = (longest - end) / 2 if longest - end >= 1 else 0.0
            for r in row:
                start, stop = self.rank_span[r]
                self.rank_span[r] = (start + shift, stop + shift)
                for k in self.ranks[r]:
                    self.items[k].flow = start + shift + self._indent(k)
                lead = max((gaps[r] - tracks("gap", r).width) / 2, self.lead[r])
                first["gap", r] = stop + shift + (TURN if r == row[-1] else lead)
            first["start", n] = self.rank_span[row[0]][0] - TURN - starts[n].width
        innermost = min(first["start", n] for n in range(len(self.rows)))
        first["past", "before"] = innermost - TRACK - past.width
        # beside the rows: the wires turning into the next one, then the side inputs going past
        turning = [tracks("gap", row[-1]) for row in self.rows]
        outer = max((t.width + TRACK for t in turning if t.count), default=0.0)
        first["past", "after"] = longest + TURN + outer
        outer += TRACK * tracks("past", "after").count
        self.length = longest + (self._gutter() + outer - TRACK if outer else 0.0)

    # ------------------------------------------------------------------ rows, one below another

    def _place_rows(self) -> None:
        """Each row below the one before, with a track in between for every tensor that goes
        on there."""
        courses, cross = self.courses, 0.0
        self._set_courses()  # with the places along the flow
        courses.turn_in_rows()
        for k, row in enumerate(self.rows):
            low, high = self.bounds[k]
            shift = cross - low
            for r in row:
                courses.move(("gap", r), shift)
                for key in self.ranks[r]:
                    self.items[key].cross += shift
            courses.move(("start", k), shift)
            width = courses.tracks("row", k).width
            gap = self._row_gap(k) + width
            if k + 1 == len(self.rows):  # only feedback runs below the last row
                gap = BORDER + width + BORDER if courses.tracks("row", k).count else 0.0
            courses.first["row", k] = high + shift + (gap - width) / 2
            cross = high + shift + gap
        self.cross = cross
        self._set_courses()  # with the heights, too

    def _row_gap(self, k: int) -> float:
        """Space after a row. Between columns (top → bottom) the wire into the next column runs
        up the middle of the gap with its shape beside it: room for that label."""
        gap = self.run.opts.row_gap
        for index, a, b in () if self.run.lr else self.forward:
            label = self.run.labels.get(index)
            if label and self.row_of[self.items[a].rank] == k < self.row_of[self.items[b].rank]:
                gap = max(gap, 2 * (self.run.label_width(label) + 10))
        return gap

    # ------------------------------------------------------------------ result

    def _compose(self) -> _Block:
        run = self.run
        block = _Block(self.length, self.cross)
        child_in: dict[int, list[FC]] = {}
        child_out: dict[int, list[FC]] = {}
        for it in self.items.values():
            if it.dummy:
                continue
            if it.node is not None:
                block.nodes[it.node] = (it.flow + it.inner[0], it.cross + it.inner[1])
                continue
            inner = it.block.shifted(it.flow + it.inner[0], it.cross + it.inner[1])
            block.embed(inner)
            child_in.update(inner.in_paths)
            child_out.update(inner.out_paths)
            group_id = it.key[2:]
            if run.framed(run.g.group(group_id)):
                block.frames[group_id] = (it.flow, it.cross, it.flow_size, it.cross_size)

        for index, a, b in [*self.forward, *self.back]:
            points = child_out.get(index, []) + self._way(index, b) + child_in.get(index, [])
            exit_side, entry_side = ("flow_end", "flow_start")
            if index in self.fed_back:
                exit_side, entry_side = self._back_sides(a, b)
            elif self._side(index, b):
                entry_side = "cross_before"
            inner = block.sides.get(index, (None, None))
            block.routes.append(
                _Route(index, points, inner[0] or exit_side, inner[1] or entry_side)
            )

        for index, b in self.entering:
            if index in self.port_of:
                port = self.items[self.port_of[index]]
                head = [(port.flow, port.cross + port.cross_size / 2), *self._way(index, b)]
            elif self._side(index, b):  # in through the side border
                way = self._way(index, b)
                head = [(way[0][0] if way else self._side_level(b, index), 0.0), *way]
                if index not in child_in:
                    block.sides[index] = (block.sides.get(index, (None, None))[0], "cross_before")
            else:
                head = [(0.0, self._entry_cross(b, index))]
            block.in_paths[index] = head + child_in.get(index, [])
        for index, a in self.leaving:
            if index in self.port_of:
                port = self.items[self.port_of[index]]
                tail = [*self._way(index, port.key), (port.flow, port.cross + port.cross_size / 2)]
            else:
                tail = [(block.flow, self._exit_cross(a, index))]
            block.out_paths[index] = child_out.get(index, []) + tail
        return block
