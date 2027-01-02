"""Computes what a figure with loops shows, as ``formula_reader.py`` does for one without: a frame
×N runs N times, and goes on as its arrows back say. A second statement of how loops are drawn,
which shares no code with what folds them.

Some things a figure leaves open. Does a wire into a frame bring the same to every pass, or only
what a state begins with? :func:`readings` gives all ways to read it, and a figure is true if one of
them gives what the network computes. Nor does it show a state that begins with a constant: that is
zero, or another one that the network computes.

It may not leave open what goes from pass to pass. Without an arrow, that is what comes out at the
end of a frame, and it goes in again where it came from (:func:`_goes_straight_on`)."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain, combinations, islice, product
from types import MappingProxyType
from typing import Any

import torch
from formula_reader import Unreadable, parts, run
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from tensorgami.ir import Edge, Graph, Node, RepeatKind
from tensorgami.layout.labels import Labeler
from tensorgami.vocabulary import EdgeKind

End = tuple[str, int]  # a box, and which of its outputs
Arrow = tuple[str, End]  # to which box an arrow back leads, and from where
Passes = tuple[int, ...]  # of the frames around a box, from the outermost in
#: They take any number of tensors
PUTS_TOGETHER = {"add", "mul", "maximum", "minimum", "cat", "stack"}
#: So many ways to read a figure are tried
TRIED = 2000


@dataclass(frozen=True)
class Reading:
    """One way to read a figure."""

    #: Wires into a frame (which, from where, to which box) that bring only what its first pass
    #: takes → what the others take there. No arrow says so: it goes in at the start, and comes out.
    goes_on: Mapping[tuple[str, End, str], End]
    #: Arrows back into a box that the wire before them does not begin
    apart: frozenset[Arrow]
    #: Of those that no wire begins, the ones that begin with something that the same box takes from
    #: outside in any case → that. The others begin with a constant.
    given: Mapping[Arrow, End]
    #: If as many boxes of one kind, or outputs, take what comes out of a frame as it has passes, is
    #: there one for each (1), or the other way round, from the last pass to the first (-1)?
    each: int
    #: If each pass has its own weights, a box that takes in the first step of the next pass. All
    #: that comes after it in the frame belongs to that one as well.
    late: str
    #: Does a loop inside another go on, in the next pass of that one, where it was?
    through: bool


class _Constants(TorchDispatchMode):
    """Collects what a network computes from nothing but numbers."""

    def __init__(self, given: Sequence[torch.Tensor]) -> None:
        super().__init__()
        self.data = {id(x) for x in given}  # the inputs, the weights and what is made of them
        self.all = [*given]  # as long as they are kept, no other has the same id
        self.found: list[torch.Tensor] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        made = func(*args, **(kwargs or {}))
        tensors = [x for x in tree_leaves(made) if isinstance(x, torch.Tensor)]
        self.all += tensors
        if any(id(x) in self.data for x in tree_leaves((args, kwargs))):
            self.data.update(map(id, tensors))
        else:
            self.found += tensors
        return made


def _starts(found: Sequence[torch.Tensor], like: torch.Tensor) -> list[torch.Tensor]:
    """The constants that a state may begin with, each once, and zero first."""
    starts = [torch.zeros_like(like)]
    for x in found:
        fits = x.dtype == like.dtype and x.shape in (like.shape, like.shape[-1:])
        if fits and not any(torch.equal(x.expand_as(like), other) for other in starts):
            starts.append(x.expand_as(like))
    return starts


def is_true(shown: Graph, net: nn.Module, inputs: Sequence) -> bool:
    """Is there a way to read the figure that gives the outputs of the network? What its passes run,
    in turn, is ``net.bodies``; or they all use its own layers."""
    with _Constants([*inputs, *net.parameters(), *net.buffers()]) as constants:
        expected = net(*inputs)
    if isinstance(expected, torch.Tensor):
        expected = (expected,)
    several, repeated = len(getattr(net, "bodies", ())) > 1, False
    states = sorted({_end(e) for e in shown.edges if e.kind is EdgeKind.STATE})
    starts = product(_starts(constants.found, inputs[0]), repeat=len(states))
    ways = ((begins, way) for begins in starts for way in readings(shown, several))
    for begins, reading in islice(ways, TRIED):
        run = _Run(shown, reading, net, inputs, dict(zip(states, begins, strict=True)))
        try:
            if all(map(_is_close, run.outputs(), expected)):
                return True
        except (AssertionError, IndexError, KeyError, RuntimeError, TypeError):
            continue  # no way to read it
        finally:
            repeated |= run.repeated
    if repeated:
        raise Unreadable("a tensor that is repeated along an axis")
    if next(ways, None):
        raise Unreadable("too many ways to read it")
    return False


def _is_close(found: torch.Tensor, expected: torch.Tensor) -> bool:
    """A figure rounds its numbers."""
    difference = (found.expand_as(expected).double() - expected).abs().max()
    return bool(difference < 5e-3 * (1 + expected.abs().max()))


def _end(edge: Edge) -> End:
    return edge.source, edge.source_port


def _frames(shown: Graph) -> dict[str, list[str]]:
    """Each box → the frames ×N around it, from the outermost in, and itself, if it is ×N."""
    found = {}
    for n in shown.nodes:
        groups = [*reversed(shown.ancestors(n.group)), shown.group(n.group)]
        found[n.id] = [x.id for x in (*groups, n) if x.count > 1]
    return found


def _shared(around: Mapping[str, list[str]], e: Edge) -> list[str]:
    """The frames that both ends of a wire are in."""
    ends = zip(around[e.source], around[e.target], strict=False)
    return [a for a, b in ends if a == b]


def _readers_alike(shown: Graph, edge: Edge) -> list[str]:
    """The boxes of the same kind that one end of a wire leads to."""
    readers = [e.target for e in shown.out_edges(edge.source) if _end(e) == _end(edge)]
    return [x for x in readers if shown.node(x).op == shown.node(edge.target).op]


def _some_of(items: Sequence) -> Iterator[tuple]:
    """None of them, all, or any others."""
    yield ()
    if items:
        yield tuple(items)
    yield from chain.from_iterable(combinations(items, k) for k in range(1, len(items)))


def _operands(
    shown: Graph, around: Mapping[str, list[str]], n: Node, apart: Collection[Arrow]
) -> list[list[Edge]]:
    """The wires into a box that bring one tensor each: an arrow back goes with what the state
    begins with, and with that of a loop around it."""
    found: list[list[Edge]] = []
    for e in shown.in_edges(n.id):
        depth = len(_shared(around, e)) if e.kind is EdgeKind.STATE else 0
        begun = depth and found and len(_shared(around, found[-1][-1])) < depth
        if begun and (n.id, _end(e)) not in apart:
            found[-1].append(e)  # first the one, then the other
        else:
            found.append([e])
    return found


def _may_begin(shown: Graph, around: Mapping[str, list[str]], e: Edge) -> list[End | None]:
    """What an arrow back without a start may begin with: a constant (None), or any tensor that the
    box takes from outside the loop."""
    frame = ("", *_shared(around, e))[-1]
    outside = [_end(x) for x in shown.in_edges(e.target) if frame not in around[x.source]]
    return [None, *outside]


def _named(shown: Graph, n: Node) -> int:
    """How many tensors the text of a box names, x, y, z…, or 0 if it has none to tell."""
    text = Labeler().describe(n)
    formula = re.search(r"\bx\b", text.label) is not None  # in a second line, x may be of a step
    said = text.label if formula else ", ".join(parts(text.detail)[:1])
    names = [name for name in "xyzuvw" if re.search(rf"\b{name}\b", said)]
    return len(names) if formula or len(names) > 1 else 0


def _leads_to(shown: Graph, inside: Collection[str]) -> dict[str, set[str]]:
    """Each box of a frame → those in it that are made with what it makes, and itself."""
    found: dict[str, set[str]] = {}
    for n in reversed(shown.nodes):
        if n.id in inside:
            after = [e.target for e in shown.out_edges(n.id) if e.kind is not EdgeKind.STATE]
            found[n.id] = {n.id}.union(*(found.get(x, set()) for x in after))
    return found


def _goes_straight_on(
    leads: Mapping[str, set[str]], leaving: set[End], goes_on: Mapping[tuple[str, End, str], End]
) -> bool:
    """Would anybody read a frame like this? ``leaving``: what comes out and has no arrow back;
    ``goes_on``: what is said to go in again. If several tensors come out, each goes in where it was
    made from. If some do not go in again, the others are at the end: nothing else that comes out is
    made with them."""
    if not goes_on or len({box for box, _ in leaving}) < 2:
        return True
    ends = {x for x in leaving if not any(y[0] in leads[x[0]] for y in leaving if y[0] != x[0])}
    into: dict[End, set[str]] = defaultdict(set)
    for (_, _, box), out in goes_on.items():
        into[out] |= leads[box]
    return {*into} in (leaving, ends) and all(out[0] in found for out, found in into.items())


def readings(shown: Graph, several: bool = False) -> Iterator[Reading]:
    """``several``: each pass may have its own weights."""
    around = _frames(shown)
    boxes: dict[str, list[str]] = defaultdict(list)
    for n, frames in around.items():
        for frame in frames:
            boxes[frame].append(n)
    options: list[list[dict]] = []  # for each frame, what goes on with which of its wires
    arrows: list[Arrow] = []
    for frame, inside in boxes.items():
        into = [e for n in inside for e in shown.in_edges(n)]
        outside = [e for e in into if e.source not in inside]
        states = [e for e in into if e.kind is EdgeKind.STATE]
        back = [e for e in states if _shared(around, e)[-1:] == [frame]]
        leaving = {_end(e) for n in inside for e in shown.out_edges(n) if e.target not in inside}
        leaving -= {*map(_end, back)}
        ways: list[list[dict]] = []  # for each tensor that comes out
        for out in sorted(leaving):
            ways.append([{}])
            for start in sorted({*map(_end, outside)}):
                wires = [e for e in outside if _end(e) == start]
                ways[-1].append({(frame, start, e.target): out for e in wires})
        leads = _leads_to(shown, inside)
        together = [{k: x for way in chosen for k, x in way.items()} for chosen in product(*ways)]
        inner = {*map(_end, states)}  # an arrow of a loop inside may say it for this one, too
        options.append(
            [
                way
                for way in together
                if _goes_straight_on(leads, leaving - (inner - {*way.values()}), way)
            ]
        )
        begun = {e.target for e in outside}
        arrows += [(e.target, _end(e)) for e in back if e.target in begun]
    known = [*arrows]
    told: set[Arrow] = set()  # the boxes that name their tensors say which arrows are apart
    for n in {target for target, _ in arrows}:
        mine = {arrow for arrow in arrows if arrow[0] == n}
        for some in _some_of(sorted(mine)):
            if len(_operands(shown, around, shown.node(n), some)) == _named(shown, shown.node(n)):
                told.update(some)
                arrows = [arrow for arrow in arrows if arrow not in mine]
                break
    layers = {g.id for g in shown.groups if g.count > 1 and g.repeat is RepeatKind.LAYERS}
    late = [n for n, frames in around.items() if several and not layers.isdisjoint(frames)]
    nested = any(len(frames) > 1 for frames in around.values())
    counts = {shown.group(x).count if shown.has_group(x) else shown.node(x).count for x in boxes}
    alike = {len(_readers_alike(shown, e)) for e in shown.edges}
    each = (0, 1, -1) if counts & alike - {1} else (0,)
    answers = [each, ("", *late), (False, True)[: 1 + nested]]
    begun = {target for target, _ in known}
    for more in _some_of(list(dict.fromkeys(arrows))):
        apart = {*told, *more}
        operands = [x for n in begun for x in _operands(shown, around, shown.node(n), apart)]
        alone = [e for e, *_ in operands if e.kind is EdgeKind.STATE]
        for begins in product(*(_may_begin(shown, around, e) for e in alone)):
            given = {(e.target, _end(e)): x for e, x in zip(alone, begins, strict=True) if x}
            for chosen in product(*options):
                goes_on = {wire: out for option in chosen for wire, out in option.items()}
                for answer in product(*answers):
                    yield Reading(goes_on, frozenset(apart), given, *answer)


class _Run:
    """Runs a figure as one reading has it."""

    def __init__(
        self,
        shown: Graph,
        reading: Reading,
        net: nn.Module,
        inputs: Sequence,
        begins: Mapping[End, torch.Tensor] = MappingProxyType({}),
    ) -> None:
        """``begins``: what states begin with that no wire starts, if it is not zero."""
        self.shown, self.reading = shown, reading
        self.net, self.inputs, self.begins = net, inputs, begins
        self.bodies: Sequence[nn.Module] = getattr(net, "bodies", [net])
        self.place = {n.id: i for i, n in enumerate(shown.nodes)}
        self.around = _frames(shown)
        self.made: dict[End, list[tuple[Passes, torch.Tensor]]] = defaultdict(list)
        self.repeated = False  # is a tensor repeated along an axis? No figure says so

    def outputs(self) -> list[torch.Tensor]:
        for n, given in zip(self.shown.inputs, self.inputs, strict=True):
            self.made[n.id, 0].append(((), given))
        self._run([n for n in self.shown.nodes if not (n.is_input or n.is_output)], ())
        return [self._output(n) for n in self.shown.outputs]

    def _output(self, n: Node) -> torch.Tensor:
        (e,) = self.shown.in_edges(n.id)
        return self._last_or_own(e, ())

    def _run(self, boxes: list[Node], passes: Passes) -> None:
        """Runs boxes in their order, and those in one frame again and again."""
        while boxes:
            frames = self.around[boxes[0].id][len(passes) :]
            if not frames:
                n, *boxes = boxes
                for port, tensor in enumerate(self._box(n, passes)):
                    self.made[n.id, port].append((passes, tensor))
                continue
            inside = [n for n in boxes if frames[0] in self.around[n.id]]
            boxes = [n for n in boxes if frames[0] not in self.around[n.id]]
            for k in range(self._count(frames[0])):
                self._run(inside, (*passes, k))

    def _count(self, frame: str) -> int:
        if self.shown.has_node(frame):
            return self.shown.node(frame).count
        group = self.shown.group(frame)
        if group.repeat is RepeatKind.PARALLEL or (self._layers(frame) and len(self.bodies) == 1):
            raise Unreadable("which of several layers?")
        return group.count

    def _layers(self, frame: str) -> bool:
        """Does each pass have its own weights?"""
        return self.shown.has_group(frame) and self.shown.group(frame).repeat is RepeatKind.LAYERS

    def _box(self, n: Node, passes: Passes) -> Sequence[torch.Tensor]:
        wires = self._wires(n, passes)
        came = [tensor for _, tensor in sorted(wires, key=lambda wire: wire[0])]
        text = Labeler().describe(n)
        said = f"{text.label} {text.detail}"
        every = re.search(r"\ball( \d+)? steps", text.detail)
        if every or (n.op in PUTS_TOGETHER and len(wires) == 1 and not n.params.get("formula")):
            # one wire brings what all the passes make
            brought = [self._all_of(e, passes) for e in self.shown.in_edges(n.id)]
            if every and every[1]:
                assert {1, int(every[1])} >= {len(made) for made in brought}, "how many steps?"
            if re.search(r"\w ‖ \w", said):  # so that is the x in ``0 ‖ x``
                brought = [[torch.cat(made, -1)] for made in brought]
            came = [x for made in brought for x in made]
            wires = [(k, x) for k, x in enumerate(came)]
        if n.module and passes and 1 < len(wires) == self._count(self.around[n.id][-1]):
            if all(e.kind is not EdgeKind.STATE for e in self.shown.in_edges(n.id)):
                wires = [wires[passes[-1]]]  # each call takes one of them
        if n.op in ("chunk", "split"):
            if not came:
                raise Unreadable("a part of a constant")
            return came[0].chunk(2, -1)
        late = self.reading.late  # does the next pass begin in this box, or before it?
        begun = late and {*self.around[n.id]} >= {*self.around[late]}
        behind = begun and self.place[n.id] > self.place[late]
        body, weights = self._body(n, passes, later=bool(behind))
        if n.id == late:
            _, weights = self._body(n, passes, later=1)
        layer = None
        if n.module:
            name = re.sub(r"^(bodies\.\d+|after)\.?", "", n.module)
            called = (self.net if name == n.module else body).get_submodule(name)

            def layer(*tensors: torch.Tensor) -> torch.Tensor:
                return called(*(x.expand_as(self.inputs[0]) for x in tensors))

        found = run(n, came, [tensor for _, tensor in wires], layer, weights)
        self.repeated |= found.shape != n.output_shapes[0]
        return [found]

    def _body(self, n: Node, passes: Passes, later: int = 0) -> tuple[nn.Module, dict[str, Any]]:
        """What this pass runs, and its weights. The boxes of a frame name those of its first."""
        if len({*re.findall(r"bodies\.(\d+)", f"{n.module} {n.params}")}) > 1:
            raise Unreadable("which of several weights?")
        frames = self.around[n.id]
        named = [x for x in self.shown.nodes if frames and frames[0] in self.around[x.id]]
        paths = [path for x in (n, *named) for path in (x.module, *x.params.get("weights", ()))]
        paths += [self.shown.group(x.group).module for x in (n, *named)]
        found = [int(m[1]) for path in paths if (m := re.match(r"bodies\.(\d+)", path))]
        if any(path.split(".")[0] == "after" for path in paths):
            body = self.net.after
        elif not found and len(self.bodies) > 1 and "weight" in repr(n.params):
            raise Unreadable("which of several weights?")
        else:
            ran = sum(k for frame, k in zip(frames, passes, strict=True) if self._layers(frame))
            body = self.bodies[((found or [0])[0] + ran + later) % len(self.bodies)]
        weights = chain(body.named_parameters(), body.named_buffers())
        return body, {name.removeprefix("inner."): weight for name, weight in weights}

    def _shared(self, e: Edge) -> int:
        return len(_shared(self.around, e))

    def _wires(self, n: Node, passes: Passes) -> list[tuple[tuple, torch.Tensor]]:
        """What comes in, and how old it is for the figure: what an arrow back brings is oldest."""
        found = []
        for wires in _operands(self.shown, self.around, n, self.reading.apart):
            states = [e.kind is not EdgeKind.STATE for e in wires]
            age = min(zip(states, (self.place[e.source] for e in wires), strict=True))
            brought = (self._tensor(e, passes) for e in reversed(wires))
            tensor = next((x for x in brought if x is not None), None)
            found.append((age, self._begins(wires[0], passes) if tensor is None else tensor))
        return found

    def _latest(self, end: End, passes: Passes) -> torch.Tensor:
        """The last that a box made in these passes of the frames around it."""
        made = [x for then, x in self.made[end] if then[: len(passes)] == passes]
        return made[-1]

    def _last_or_own(self, e: Edge, passes: Passes) -> torch.Tensor:
        """What a wire out of a frame brings: the last, or one for each box of a kind."""
        made = [x for then, x in self.made[_end(e)] if then[: len(passes)] == passes]
        alike = _readers_alike(self.shown, e)
        if self.reading.each and len(alike) == len(made):
            return made[:: self.reading.each][alike.index(e.target)]
        return made[-1]

    def _going_on(self, e: Edge, passes: Passes) -> torch.Tensor | None:
        """What a wire into a frame stands for after its first pass, if that is another tensor."""
        for depth in range(len(passes), self._shared(e), -1):  # from the innermost frame out
            frame, k = self.around[e.target][depth - 1], passes[depth - 1]
            if k and (later := self.reading.goes_on.get((frame, _end(e), e.target))):
                return self._latest(later, (*passes[: depth - 1], k - 1))
        return None

    def _all_of(self, e: Edge, passes: Passes) -> list[torch.Tensor]:
        """What a wire brings to a box that puts together what all passes make."""
        if ("and",) in e.through:
            raise Unreadable("one tensor, read in two ways")
        if (later := self._going_on(e, passes)) is not None:
            return [later]
        shared = self._shared(e)
        return [x for then, x in self.made[_end(e)] if then[:shared] == passes[:shared]]

    def _tensor(self, e: Edge, passes: Passes) -> torch.Tensor | None:
        """What a wire brings: for an arrow back, nothing in the first pass."""
        shared = self._shared(e)
        if (later := self._going_on(e, passes)) is not None:
            return later
        if e.kind is not EdgeKind.STATE or not shared:
            return self._last_or_own(e, passes[:shared])
        for depth in range(shared, 0 if self.reading.through else shared - 1, -1):
            if k := passes[depth - 1]:
                return self._latest(_end(e), (*passes[: depth - 1], k - 1))
        return None

    def _begins(self, e: Edge, passes: Passes) -> torch.Tensor:
        """What a state begins with that no wire starts: a constant, or what the box takes from
        outside in any case."""
        begin, found = self.reading.given.get((e.target, _end(e))), None
        for x in self.shown.in_edges(e.target):
            if _end(x) == begin:
                found = self._tensor(x, passes)
        constant = self.begins.get(_end(e), torch.zeros_like(self.inputs[0]))
        return constant if found is None else found
