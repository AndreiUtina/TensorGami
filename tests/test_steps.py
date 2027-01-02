"""A layer that is called step after step, and what becomes of its results: a sum, a stack, the last
of them. A figure says it once, and how often. It has to hold for every step, and for the network:
``drawn`` computes the outputs from nothing but the figure (``loop_reader.py``)."""

from __future__ import annotations

import re

import pytest

torch = pytest.importorskip("torch")
from figure_texts import own, says  # noqa: E402
from loop_reader import is_true  # noqa: E402
from models.handwritten import Net  # noqa: E402
from torch import nn  # noqa: E402

from tensorgami.importers.torch import trace  # noqa: E402
from tensorgami.ir import Graph  # noqa: E402
from tensorgami.transforms import simplify  # noqa: E402
from tensorgami.vocabulary import EdgeKind  # noqa: E402
from tensorgami.vocabulary import OpCategory as C  # noqa: E402

LAYER, CELL = "Linear | 4→4", "GRUCell | 4 hidden"


def drawn(run, **parts) -> Graph:
    """The figure of a network whose ``forward`` is ``run``, with layers ``a`` and ``b``, a cell and
    ``parts``."""
    torch.manual_seed(1)
    layers = {"a": nn.Linear(4, 4), "b": nn.Linear(4, 4), "cell": nn.GRUCell(4, 4)}
    net, x = Net(run, **(layers | parts)).eval(), torch.randn(3, 4)
    with torch.no_grad():
        graph = simplify(trace(net, (x,)))
        assert is_true(graph, net, [x])
    return graph


def times(graph: Graph, node) -> int:
    around = (graph.group(node.group), *graph.ancestors(node.group))
    return max(node.count, *(g.count for g in around))


def figure(graph: Graph) -> list[tuple[int, str]]:
    """How often each box runs, and what it says."""
    return [(times(graph, n), says(n)) for n in graph.nodes if n.category is not C.IO]


def arrows(graph: Graph) -> set[tuple[str, str]]:
    """The arrows back from one step to the next."""
    found = [e for e in graph.edges if e.kind is EdgeKind.STATE]
    return {(says(graph.node(e.source)), says(graph.node(e.target))) for e in found}


# ------------------------------------------------------------------------------- calls


CALLS = {
    "the last is plain": (
        lambda net, x: net.a(net.a(net.a(x).relu()).relu()),
        [(2, f"{LAYER}, ReLU, ×2 steps"), (1, LAYER)],
    ),
    "a scale after the last": (
        lambda net, x: 2 * net.a(net.a(x)) - x,
        [(2, f"{LAYER}, ×2 steps"), (1, "− | 2·y − x")],
    ),
    "the first takes something else": (
        lambda net, x: net.cell(x, net.cell(x, net.cell(net.a(x), x))),
        [(1, LAYER), (1, CELL), (2, f"{CELL}, ×2 steps")],
    ),
}


@pytest.mark.parametrize("name", CALLS)
def test_what_one_call_does_is_not_said_of_others(name):
    run, shown = CALLS[name]
    assert figure(drawn(run)) == shown


def ahead(net, x):
    """A loop, and the last layers of its passes do not have the activation that follows it."""
    for _ in range(3):
        x = net.b(net.a(x).relu())
    return x


AFTER = {
    "activation": (lambda net, x: ahead(net, x).sigmoid(), ["Sigmoid"]),
}


@pytest.mark.parametrize("name", AFTER)
def test_what_follows_a_loop_is_not_in_it(name):
    run, after = AFTER[name]
    assert figure(drawn(run, c=nn.Linear(4, 4))) == [
        (3, f"{LAYER}, ReLU"),
        (3, LAYER),
        *((1, text) for text in after),
    ]


# ------------------------------------------------------------------------------- results


def one_by_one(join, start):
    """``start``, and then the results one by one."""

    def end(found, x):
        total = start(x)
        for h in found:
            total = join(total, h)
        return total

    return end


def written(found, x):
    out = torch.zeros(3, len(found), 4)
    for t, h in enumerate(found):
        out[:, t] = h
    return out.view(3, -1)


cat = lambda a, b: torch.cat([a, b], -1)  # noqa: E731
RESULTS = {
    "sum": (lambda found, x: sum(found), "+"),
    "a growing cat": (one_by_one(cat, lambda x: torch.empty(3, 0)), "‖"),
    "writes": (written, "‖"),
    # what it begins with is in the figure, if it changes the result
    "sum, from 1": (one_by_one(torch.add, torch.ones_like), "+ | + 1"),
    "sum, from 2·1": (one_by_one(torch.add, lambda x: 2 * torch.ones_like(x)), "+ | + 2"),
    # and if something else comes in, one wire brings that and another those of all steps
    "sum, from x": (one_by_one(torch.add, lambda x: x), "+ | all {} steps"),
}
STEPS = {
    "layer": (lambda net, x, h: net.a(h), LAYER + ", ×{} steps"),
    "layer and activation": (lambda net, x, h: net.a(h).tanh(), None),
}


@pytest.mark.parametrize(
    ("name", "step", "n"),
    [
        *((name, "layer", 2) for name in RESULTS),
        ("sum", "layer and activation", 3),
    ],
)
def test_the_results_of_all_steps_go_into_one_box(name, step, n):
    """However they are put together, and however few they are."""
    (end, joined), (call, layer) = RESULTS[name], STEPS[step]

    def forward(net, x):
        h, found = x, []
        for _ in range(n):
            h = call(net, x, h)
            found.append(h)
        return end(found, x)

    graph = drawn(forward)
    (count, first), (once, last) = figure(graph)
    assert (count, once, last) == (n, 1, joined.format(n))
    assert first.startswith(layer.format(n) if layer else f"{LAYER}, tanh")


def test_a_box_that_takes_just_the_last_result_has_no_note():
    """``x + h`` and ``x + h₁ + h₂ + h₃`` have the same wires."""

    def forward(net, x):
        h = x
        for _ in range(3):
            h = net.a(h)
        return x + h

    assert figure(drawn(forward)) == [(3, f"{LAYER}, ×3 steps"), (1, "+")]


def grows(begin):
    def joined(net, x, hs):
        out = begin()
        for h in hs:
            out = torch.cat([out, h], -1)
        return out

    return joined


#: What is put beside the results of all steps → what the box says
BESIDE = {
    "a tensor, too": (
        lambda net, x, hs: [torch.zeros(3, 2), x, *hs],
        "‖ | 0 ‖ x ‖ y, all 5 steps",
    ),
    "a tensor that grows": (grows(lambda: torch.zeros(3, 2)), "0 ‖ x | all 5 steps"),
}


@pytest.mark.parametrize("name", BESIDE)
def test_a_constant_beside_the_results_has_its_place(name):
    """Such as the zeros that a loop begins with, if they are in the list of its states. Without
    a word of them, the box would have more numbers than it is given."""
    beside, shown = BESIDE[name]

    def forward(net, x):
        hs = [x]
        for _ in range(5):
            hs.append(net.a(hs[-1]).tanh())
        found = beside(net, x, hs[1:])
        return found if isinstance(found, torch.Tensor) else torch.cat(found, -1)

    (count, _), (once, last) = figure(drawn(forward))
    assert (count, once, last) == (5, 1, shown)


@pytest.mark.parametrize(
    ("mark", "said"), [(lambda: torch.ones(3, 1), "1"), (lambda: torch.ones(3, 1) / 2, "1 / 2")]
)
def test_a_constant_between_the_results_is_drawn_where_it_is(mark, said):
    """A mark between two steps. In one box for all, it would seem to be there once."""

    def forward(net, x):
        h, out = x, x
        for _ in range(4):
            h = net.a(h).tanh()
            out = torch.cat([out, mark(), h], -1)
        return out

    assert [text for _, text in figure(drawn(forward)) if "‖" in text] == [
        f"‖ | x ‖ {said} ‖ y"
    ] * 4


def test_what_a_box_cannot_say_has_the_name_of_the_function():
    """In a list, such marks leave no box for each step. ``x ‖ 1`` would have one of them."""

    def forward(net, x):
        h, found = x, []
        for _ in range(4):
            h = net.a(h).tanh()
            found += [h, torch.ones(3, 1)]
        return torch.cat(found, -1)

    graph = simplify(trace(Net(forward, a=nn.Linear(4, 4)).eval(), (torch.randn(3, 4),)))
    assert figure(graph) == [(4, f"{LAYER}, tanh, ×4 steps"), (1, "cat | all 4 steps")]


@pytest.mark.parametrize(
    ("begin", "shown", "grows"),
    [(lambda x: [], "‖", False), (lambda x: [torch.zeros(3, 2)], "0 ‖ x | all steps", True)],
    ids=["nothing else", "from zeros"],
)
def test_a_box_takes_the_results_of_a_loop_in_a_loop(begin, shown, grows):
    """All twelve, and not "all 4 steps"."""

    def forward(net, x):
        h, found = x, begin(x)
        for _ in range(3):
            for _ in range(4):
                h = net.a(h).tanh()
                found.append(h)
                if grows:
                    found = [torch.cat(found, -1)]
            h = net.b(h)
        return torch.cat(found, -1)

    assert [text for _, text in figure(drawn(forward)) if "‖" in text] == [shown]


def test_each_step_of_a_loop_sums_up_the_loop_inside():
    """The sum begins with what the outer loop hands on, and takes the four results of its own."""

    def forward(net, x):
        h = x
        for _ in range(3):
            found = [h]
            for _ in range(4):
                h = net.a(h).tanh()
                found.append(h)
            h = net.b(sum(found))
        return h

    layer, total, last = figure(drawn(forward))
    assert (layer[0], total, last) == (4, (3, "+ | all 4 steps"), (3, LAYER))


def steps(step, x, n):
    """What it makes of x, of that, and so on."""
    found = [x]
    for _ in range(n):
        found.append(step(found[-1]))
    return found[1:]


def one_ahead(net, x):
    """Each step says what the next one will be, in a second call of the cell."""
    h, found = x, []
    for _ in range(4):
        h = net.cell(x, h)
        found.append(net.cell(x, h))
    return torch.cat(found, -1)


def in_two_parts(net, x):
    found = steps(net.a, x, 10)
    return torch.cat(found[:3], -1), torch.cat(found[3:], -1)


IN_PART = {
    "one step ahead": (one_ahead, [(4, CELL), (4, CELL), (1, "‖")]),
    "in two parts": (in_two_parts, [(3, LAYER), (7, LAYER), (1, "‖"), (1, "‖")]),
    "all but the first": (
        lambda net, x: torch.cat(steps(net.a, x, 5)[1:], -1),
        [(1, LAYER), (4, LAYER), (1, "‖")],
    ),
    "of two loops": (
        lambda net, x: torch.cat([*steps(net.a, x, 4), *steps(net.b, x, 3)], -1),
        [(4, LAYER), (3, LAYER), (1, "‖ | all steps")],
    ),
}


@pytest.mark.parametrize("name", IN_PART)
def test_a_box_takes_the_results_of_all_steps_in_its_frame(name):
    """One wire brings them, so the frame ends where a box does not take the next."""
    run, shown = IN_PART[name]
    said = [(count, re.sub(r", ×\d+ steps", "", text)) for count, text in figure(drawn(run))]
    assert said == shown


def test_results_that_go_into_one_total_after_another_are_drawn_in_full():
    """A wire each from ``×3 steps`` would look like one tensor that is added three times."""

    def forward(net, x):
        h, total = x, x
        for _ in range(3):
            h = net.a(h)
            total = (total + h).tanh()
        return total

    assert figure(drawn(forward)) == [(1, LAYER), (1, "+ | tanh")] * 3


def test_what_branches_make_needs_no_note():
    """They are drawn one behind the other: nobody takes them for one that is called again."""

    def forward(net, x):
        return torch.cat([x, *(b(a(x).relu()).tanh() for a, b in zip(net.m, net.n))], -1)  # noqa: B905

    m, n = (nn.ModuleList(nn.Linear(4, 4) for _ in range(4)) for _ in "mn")
    graph = simplify(trace(Net(forward, m=m, n=n).eval(), (torch.randn(3, 4),)))
    assert figure(graph) == [(4, f"{LAYER}, ReLU"), (4, f"{LAYER}, tanh"), (1, "‖")]


def test_results_that_a_box_treats_differently_have_a_wire_each():
    """One wire from ``×2 steps`` would bring both, and the box could not say which is which."""
    for end in (lambda a, b: b - a, lambda a, b: a.unsqueeze(1) + b.unsqueeze(2)):
        net = Net(lambda net, x, end=end: end(h := net.a(x), net.a(h)), a=nn.Linear(4, 4))
        graph = simplify(trace(net.eval(), (torch.randn(3, 4),)))
        assert figure(graph)[:2] == [(1, LAYER), (1, LAYER)]
        assert len(graph.in_edges(graph.nodes[3].id)) == 2


# ------------------------------------------------------------------------------- loops in loops


def inner(n):
    """A module that calls its cell ``n`` times."""

    def forward(net, x, h, n=n):
        for _ in range(n):
            h = net.cell(x, h)
        return net.out(h)

    return lambda: own("Inner", forward, cell=nn.GRUCell(4, 4), out=nn.Linear(4, 4))


def test_a_loop_in_a_module_that_is_called_again():
    """Each arrow back belongs to one of the two loops."""

    def forward(net, x):
        h = x
        for _ in range(3):
            h = net.body(x, h)
        return h

    graph = drawn(forward, body=inner(4)())
    cell = f"{CELL}, ×4 steps"
    assert figure(graph) == [(4, cell), (3, LAYER)]
    assert arrows(graph) == {(cell, cell), (LAYER, cell)}


def test_loops_of_different_length_are_not_one():
    def forward(net, x):
        h = x
        for n in (2, 3, 3):
            h = net.inner(x, h, n)
        return h

    graph = drawn(forward, inner=inner(0)())
    assert figure(graph) == [
        (2, f"{CELL}, ×2 steps"),
        (1, LAYER),
        (3, f"{CELL}, ×3 steps"),
        (2, LAYER),
    ]


def test_a_loop_in_a_loop():
    """The state of the inner one begins with a tensor, and later with what the outer one hands on.
    That is one input, and no reason to draw the first step apart."""

    def forward(net, x):
        h = x
        for _ in range(3):
            for _ in range(4):
                h = net.a(h) + x
            h = net.out(h)
        return h

    graph = drawn(forward, out=nn.Linear(4, 4))
    assert figure(graph) == [(4, LAYER), (4, "+"), (3, LAYER)]


RELU = f"{LAYER}, ReLU"
TWO_STATES = {
    "one with the other": (lambda a, b, h, g: (a(h).relu(), b(g) + h), set()),
    "they change places": (lambda a, b, h, g: (a(g).relu(), b(h)), {(RELU, LAYER), (LAYER, RELU)}),
}


@pytest.mark.parametrize("name", TWO_STATES)
def test_two_states_go_in_where_they_were_made_from(name):
    """Or there are arrows. Without, ``h, g = a(g), b(h)`` would look like ``h, g = a(h), b(g)``."""
    step, back = TWO_STATES[name]

    def forward(net, x):
        h, g = x, x.sigmoid()
        for _ in range(4):
            h, g = step(net.a, net.b, h, g)
        return torch.cat([h, g], -1)

    net = Net(forward, a=nn.Linear(4, 4), b=nn.Linear(4, 4)).eval()
    graph = simplify(trace(net, (torch.randn(3, 4),)))
    assert [(4, RELU), (4, LAYER)] == [shown for shown in figure(graph) if LAYER in shown[1]]
    assert arrows(graph) == back


LAST = {
    # what comes out of a frame at its end goes on, if no arrow says something else
    "before the end": (lambda a, b, h: (b(y := a(h).relu()), y), set()),
    "behind it": (lambda a, b, h: (h := a(h).relu(), b(h)), {(RELU, RELU)}),
}


@pytest.mark.parametrize("name", LAST)
def test_what_else_comes_out_is_not_taken_for_the_state(name):
    step, back = LAST[name]

    def forward(net, x):
        h = x
        for _ in range(6):
            h, y = step(net.a, net.b, h)
        return h, y

    net = Net(forward, a=nn.Linear(4, 4), b=nn.Linear(4, 4)).eval()
    graph = simplify(trace(net, (torch.randn(3, 4),)))
    assert figure(graph) == [(6, RELU), (6, LAYER)]
    assert arrows(graph) == back


@pytest.mark.parametrize("plain", [False, True], ids=["in a module", "plain"])
def test_from_one_call_to_the_next_in_a_pass_is_no_state(plain):
    """Each of three blocks calls its layer twice. In green, that would say that one block hands
    something to the next. Where the steps are drawn one by one, green is right."""

    def block(net, x):
        h = net.a(x)
        return net.a(h) - h

    def forward(net, x):
        for body in net.bodies:
            x = block(body, x) if plain else body(x)
        return x

    bodies = nn.ModuleList(own("Body", block, a=nn.Linear(4, 4)) for _ in range(3))
    graph = drawn(forward, bodies=bodies)
    assert figure(graph) == [(3, LAYER), (3, LAYER), (3, "− | y − x")]
    assert arrows(graph) == set()
    traced = trace(Net(forward, bodies=bodies).eval(), (torch.randn(3, 4),))
    assert arrows(simplify(traced, fold_time=False)) == {(LAYER, LAYER)}


# ------------------------------------------------------------------- nothing, and for nothing


def test_what_a_step_adds_to_zero_has_no_box():
    """In the first step both are zero, and no step has a ``+ 0``."""

    def forward(net, x):
        h, zero = torch.zeros(3, 4), torch.zeros(3, 4)
        for _ in range(4):
            h = net.a(zero + h) * x
        return h

    assert figure(drawn(forward)) == [(4, LAYER), (4, "×")]


class Score(nn.Module):
    """A layer, and a score that only the one after the last block takes."""

    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(4, 4)

    def forward(self, h, before):
        h = self.a(h)
        return h, h * before, h.tanh()


def scored(net, x):
    h, before = x, x.sigmoid()
    for body in net.bodies:
        h, score, before = body(h, before)
    return h, score


def test_a_score_that_only_the_last_block_gives_is_drawn_once():
    """In the others nothing needs it. One frame stands for all of them, and it has a start."""
    bodies = nn.ModuleList(Score() for _ in range(4))
    traced = trace(Net(scored, bodies=bodies).eval(), (torch.randn(3, 4),))
    full = figure(simplify(traced, fold_layers=False))
    assert [text for _, text in full if text != LAYER] == ["tanh", "×"]
    graph = simplify(traced)
    assert figure(graph) == [(1, "Sigmoid"), (4, LAYER), (4, "×"), (4, "tanh")]
    assert arrows(graph) == {("tanh", "×"), (LAYER, LAYER)}
    again = drawn(scored, bodies=nn.ModuleList([Score()] * 4))
    assert figure(again) == figure(graph)


def test_a_total_that_begins_with_zero_has_no_zero_in_the_figure():
    class Total(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(4, 4)

        def forward(self, h, total):
            h = self.a(h)
            return h, total + h

    def forward(net, x):
        h, total = x, 0
        for body in net.bodies:
            h, total = body(h, total)
        return h * total

    net = Net(forward, bodies=nn.ModuleList([Total()] * 3)).eval()
    traced = trace(net, (torch.randn(3, 4),))
    assert figure(simplify(traced)) == [(3, LAYER), (3, "+"), (1, "×")]
    sums = [text for _, text in figure(simplify(traced, fold_time=False)) if text != LAYER]
    assert sums == ["+", "+", "×"]
