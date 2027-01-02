"""What a frame ×N says must hold for every pass: also for the first, which may begin with nothing
but zeros, and the last, which may give more than the others. ``loop_reader.py`` computes the
outputs of a loop from nothing but its figure, and compares them with what the network gives."""

from __future__ import annotations

import dataclasses

import pytest

torch = pytest.importorskip("torch")
from figure_texts import boxes, says  # noqa: E402
from formula_reader import Unreadable  # noqa: E402
from loop_reader import is_true  # noqa: E402
from models.handwritten import Net  # noqa: E402
from random_arithmetic import Loop  # noqa: E402
from torch import nn  # noqa: E402

from tensorgami.importers.torch import trace  # noqa: E402
from tensorgami.ir import Graph  # noqa: E402
from tensorgami.transforms import simplify  # noqa: E402
from tensorgami.vocabulary import EdgeKind  # noqa: E402
from tensorgami.vocabulary import OpCategory as C  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::tensorgami.importers.UnclassifiedOpWarning")

STARTS = {
    "zeros": lambda x: torch.zeros(3, 4),
    "a part of zeros": lambda x: torch.zeros(2, 3, 4)[1],
    "computed zeros": lambda x: torch.zeros(3, 4) * 2,
    "the input": lambda x: x,
}


class Step(nn.Module):
    """One pass: ``h = run(step, h, x)``, with two layers to use."""

    def __init__(self, run) -> None:
        super().__init__()
        self.run, self.a, self.b = run, nn.Linear(4, 4), nn.Linear(4, 4)

    def forward(self, h, x):
        return self.run(self, h, x)


def loop(run, start="zeros", *, times: int = 3, own: bool = False, plain: bool = False) -> Net:
    """``own``: every pass has layers of its own. ``plain``: no module encloses a pass."""

    def forward(net, x):
        h = STARTS[start](x)
        for k in range(times):
            body = net.bodies[k % len(net.bodies)]
            h = run(body, h, x) if plain else body(h, x)
        return h

    return Net(forward, bodies=nn.ModuleList(Step(run) for _ in range(times if own else 1)))


def drawn(net: nn.Module, *inputs, overrides=None) -> Graph:
    """The layer level. It says what the network computes, as far as that can be read."""
    torch.manual_seed(1)
    with torch.no_grad():
        inputs = inputs or (torch.randn(3, 4),)
        shown = simplify(trace(net.eval(), inputs, overrides=overrides))
        assert is_true(shown, net, inputs)
    return shown


def count(graph: Graph, node) -> int:
    around = (graph.group(node.group), *graph.ancestors(node.group))
    return max(node.count, *(g.count for g in around))


def passes(graph: Graph) -> tuple[int, list[str]]:
    """How many passes the one frame stands for, and what it says. Nothing is beside it."""
    shown = [n for n in graph.nodes if n.category is not C.IO]
    (times,) = {count(graph, n) for n in shown}
    return times, [says(n) for n in shown]


def arrows(graph: Graph) -> list[tuple[str, str]]:
    """The arrows back from one pass to the next."""
    found = [e for e in graph.edges if e.kind is EdgeKind.STATE]
    return [(graph.node(e.source).op, graph.node(e.target).op) for e in found]


OWN = pytest.mark.parametrize("own", [False, True], ids=["the same layers", "layers of its own"])

# ------------------------------------------------------------------------------- a pass

#: What a state begins with, what a pass does, what the frame says, and where the arrow leads
PASSES = {
    # the state is taken twice, in the first pass too
    "h + h": (
        "zeros",
        lambda s, h, x: (s.a(h + h) + x).tanh(),
        "x + x; Linear | 4→4; + | tanh",
        "add",
    ),
    "h + h, from the input": (
        "the input",
        lambda s, h, x: (s.a(h + h) + x).tanh(),
        "x + x; Linear | 4→4; + | tanh",
        "add",
    ),
    "y + sum([y])": (
        "zeros",
        lambda s, h, x: (y := s.a(h) * x) + (torch.zeros(1) + y),
        "Linear | 4→4; ×; + | x + x",
        "Linear",
    ),
    # the first pass adds to zeros, which are not drawn: the frame says what the others do
    "0.5·h + x": ("zeros", lambda s, h, x: s.a(0.5 * h + x), "+ | 0.5·x + y; Linear | 4→4", "add"),
    "h + 3·x": (
        "zeros",
        lambda s, h, x: s.a(torch.add(h, x, alpha=3)),
        "+ | x + 3·y; Linear | 4→4",
        "add",
    ),
    "max(x, h)": (
        "zeros",
        lambda s, h, x: s.b(torch.maximum(s.a(x), h)),
        "Linear | 4→4; max; Linear | 4→4",
        "maximum",
    ),
    "10 − h": (
        "zeros",
        lambda s, h, x: s.a(10 - h) * s.b(x),
        "10 − x; Linear | 4→4; Linear | 4→4; ×",
        "rsub",
    ),
    # the state begins with the input, and the first pass takes that twice
    "h + 0.5·x": (
        "the input",
        lambda s, h, x: s.a(h + 0.5 * x),
        "+ | x + 0.5·y; Linear | 4→4",
        "add",
    ),
    "2·h − x": ("the input", lambda s, h, x: s.a(2 * h - x), "− | 2·x − y; Linear | 4→4", "sub"),
    # a new shape is no operation, also on the way to the next pass
    "view(h)": (
        "zeros",
        lambda s, h, x: s.a(h.view(4, 3).reshape(3, 4) + x),
        "+; Linear | 4→4",
        "add",
    ),
    "h − 3·view(h)": (
        "the input",
        lambda s, h, x: s.a(x) + (h - 3 * h.view(4, 3).reshape(3, 4)).tanh(),
        "Linear | 4→4; tanh(x − 3·x); +",
        "arithmetic",
    ),
    "a(h)·b(h)": (
        "zeros",
        lambda s, h, x: s.a(h) * s.b(h) + x,
        "Linear | 4→4; Linear | 4→4; ×; +",
        "Linear",
    ),
}


@OWN
@pytest.mark.parametrize("name", PASSES)
def test_a_frame_says_what_all_passes_do(name, own):
    start, run, shown, back = PASSES[name]
    graph = drawn(loop(run, start, own=own))
    assert passes(graph) == (3, shown.split("; "))
    assert {to for _, to in arrows(graph)} == {back}


DIFFERENCES = {
    "x − h": (lambda s, h, x: (s.a(x) - h).tanh(), "− | y − x, tanh"),
    "h − x": (lambda s, h, x: (h - s.a(x)).tanh(), "− | tanh"),
}


@OWN
@pytest.mark.parametrize("start", STARTS)
@pytest.mark.parametrize("plain", [False, True], ids=["module", "plain code"])
@pytest.mark.parametrize("name", DIFFERENCES)
def test_a_state_is_the_oldest_tensor_of_a_difference(name, plain, start, own):
    run, minus = DIFFERENCES[name]
    graph = drawn(loop(run, start, times=5, own=own, plain=plain))
    shown = [n for n in graph.nodes if count(graph, n) > 1]
    assert [says(n) for n in shown] == ["Linear | 4→4", minus]


def test_the_input_twice_is_no_state():
    """The first pass is ``x + x``, the others ``h + x``: no frame can say both."""
    graph = drawn(loop(lambda s, h, x: s.a(h + x), "the input", times=5, own=True))
    assert [(count(graph, n), says(n)) for n in graph.nodes if n.category is not C.IO] == [
        (1, "x + x"),
        (1, "Linear | 4→4"),
        (4, "+"),
        (4, "Linear | 4→4"),
    ]


# ------------------------------------------------------------------------------- blocks


def stack_of(block, *, own: bool, last=lambda x: x) -> Net:
    """A layer, four blocks, and another layer."""

    def forward(net, x):
        x = net.stem(x)
        for k in range(4):
            x = net.bodies[k % len(net.bodies)](x, x)
        return net.head(last(x))

    blocks = nn.ModuleList(Step(block) for _ in range(4 if own else 1))
    return Net(forward, stem=nn.Linear(4, 4), bodies=blocks, head=nn.Linear(4, 4))


@OWN
def test_blocks_that_begin_with_their_activation_show_it(own):
    """It would go into the box before, but that is another one for the first block."""
    graph = drawn(stack_of(lambda s, x, _: s.a(x.relu()), own=own))
    assert [(count(graph, n), says(n)) for n in graph.nodes if n.category is not C.IO] == [
        (1, "Linear | 4→4"),
        (4, "ReLU"),
        (4, "Linear | 4→4"),
        (1, "Linear | 4→4"),
    ]
    graph = drawn(stack_of(lambda s, x, _: s.b(s.a(x.relu()).tanh()), own=own))
    assert [says(n) for n in graph.nodes if count(graph, n) == 4] == [
        "ReLU",
        "Linear | 4→4, tanh",
        "Linear | 4→4",
    ]


def test_an_activation_between_all_blocks_goes_with_the_one_before():
    """What follows every block is the same: an activation."""
    graph = drawn(stack_of(lambda s, x, _: s.a(x.relu()), own=True, last=torch.relu))
    assert [(count(graph, n), says(n)) for n in graph.nodes if n.category is not C.IO] == [
        (1, "Linear | 4→4, ReLU"),
        (4, "Linear | 4→4, ReLU"),
        (1, "Linear | 4→4"),
    ]


# ------------------------------------------------------------------------------- two passes ago


def chebyshev(net, x):
    """Chebyshev polynomials of a layer: T₂ = 2·a(T₁) − T₀, and so on."""
    (step,) = net.bodies
    now, before = step.a(x), x
    for _ in range(4):
        now, before = step(now, before)
    return now


def momentum(net, x):
    now, before = x, x
    for step in net.bodies:
        now, before = step(now, before)
    return now


@pytest.mark.parametrize(
    ("forward", "step", "times", "first", "later"),
    [
        (
            chebyshev,
            lambda s, now, before: (2 * s.a(now) - before, now),
            1,
            "Linear | 4→4; Linear | 4→4, × 2; − | y − x",
            "Linear | 4→4, × 2; − | y − x",
        ),
        (
            momentum,
            lambda s, now, before: (now + 0.9 * (now - before) + s.a(now), now),
            4,
            "x − x; Linear | 4→4; + | x + 0.9·y + z",
            "− | y − x, × 0.9; Linear | 4→4; +",
        ),
    ],
    ids=["chebyshev", "momentum"],
)
def test_what_looks_back_two_passes_is_drawn_in_full(forward, step, times, first, later):
    """An arrow back leads to the next pass, and to no other."""
    graph = drawn(Net(forward, bodies=nn.ModuleList(Step(step) for _ in range(times))))
    assert boxes(graph) == first.split("; ") + 3 * later.split("; ")
    assert all(count(graph, n) == 1 for n in graph.nodes)


@OWN
def test_the_result_of_the_second_last_pass_is_in_the_figure(own):
    """The last pass is beside the frame: what comes out of a frame is from its last pass."""

    def forward(net, x):
        h = before = torch.zeros(3, 4)
        for k in range(4):
            before, h = h, net.bodies[k % len(net.bodies)](h, x)
        return before, h

    steps = nn.ModuleList(Step(lambda s, h, x: (s.a(h) + x).tanh()) for _ in range(4 if own else 1))
    graph = drawn(Net(forward, bodies=steps))
    assert [(count(graph, n), says(n)) for n in graph.nodes if n.category is not C.IO] == [
        (3, "Linear | 4→4"),
        (3, "+ | tanh"),
        (1, "Linear | 4→4"),
        (1, "+ | tanh"),
    ]


@pytest.mark.parametrize("plain", [False, True], ids=["module", "plain code"])
@OWN
def test_what_only_the_last_pass_is_asked_for_is_in_the_frame(own, plain):
    """Every pass computes it. What comes out of a frame is from its last pass."""

    def forward(net, x):
        h = x
        for k in range(4):
            body = net.bodies[k % len(net.bodies)]
            h, extra = run(body, h, x) if plain else body(h, x)
        return h, extra

    def run(s, h, _):
        return s.a(h).tanh(), s.b(h).sigmoid() * 2

    steps = nn.ModuleList(Step(run) for _ in range(4 if own else 1))
    graph = drawn(Net(forward, bodies=steps))
    assert passes(graph) == (4, ["Linear | 4→4, tanh", "Linear | 4→4, Sigmoid, × 2"])


def test_a_box_behind_a_loop_takes_the_results_of_all_passes():
    """One wire brings them, but they are not one tensor many times."""

    def forward(net, x):
        h, found = torch.zeros(3, 4), []
        for _ in range(4):
            h = net.a(h) + x
            found.append(h)
        return net.b(torch.stack(found))

    net = Net(forward, a=nn.Linear(4, 4), b=nn.Linear(4, 4))
    graph = simplify(trace(net.eval(), (torch.randn(3, 4),)))
    assert boxes(graph) == ["Linear | 4→4", "+", "‖", "Linear | 4→4"]


# ------------------------------------------------------------------------------- random loops

#: Of the loops made up at random, some whose figure was wrong once, or would be if a rule were lost
WRONG_ONCE = (
    *(1001, 1157, 1761, 1849, 1888, 1902, 2209, 2219, 2222, 2225, 2324, 2354, 2440, 2593, 2594),
    *(2750, 3021, 3062, 3263, 3539, 4256, 4452, 4526, 5076, 5607, 5876, 5909, 7127, 7196, 8598),
    *(9263, 10240, 10254, 10965, 12673, 13052, 13829, 13892, 13895, 13966, 14275, 15570, 16738),
    *(17376, 17553, 19436, 20167, 20783, 23930, 23995, 24722, 25553, 27452, 34401, 40953, 42593),
    *(43374, 43708, 48590, 49845, 51793),
)
#: And some that take a constant without saying which
NOT_TOLD = (6271, 16362, 24921)


@torch.no_grad()
def check_loop(seed: int) -> bool:
    """Compares a loop with its figure. False if a box does not say what it computes."""
    net = Loop(seed).eval()
    opened = {"Program": {"leaf": False}}  # a pass may be without a layer: it would be one box
    shown = simplify(trace(net, tuple(net.inputs), overrides=opened))
    try:
        assert is_true(shown, net, net.inputs), f"Loop({seed}) is not what its figure says"
    except Unreadable:
        return False
    return True


@pytest.mark.parametrize("first", range(0, 1000, 100))
def test_a_figure_says_what_a_loop_computes(first):
    assert sum(map(check_loop, range(first, first + 100))) >= 65


@pytest.mark.parametrize("seed", [*WRONG_ONCE, *NOT_TOLD])
def test_what_was_wrong_once_is_right(seed):
    assert check_loop(seed) or seed in NOT_TOLD


def test_the_reader_finds_what_is_wrong():
    """One that never fails would prove nothing."""
    net, x = loop(lambda s, h, x: (s.a(x) - 0.5 * h).tanh(), times=4), torch.randn(3, 4)
    graph = drawn(net, x)
    linear, minus = (n for n in graph.nodes if n.category is not C.IO)
    assert says(minus) == "− | y − 0.5·x, tanh"

    def changed(node, **fields) -> Graph:
        nodes = [dataclasses.replace(n, **fields) if n is node else n for n in graph.nodes]
        return dataclasses.replace(graph, nodes=tuple(nodes))

    def repeated(times: int) -> Graph:
        groups = [dataclasses.replace(g, count=times if g.count > 1 else 1) for g in graph.groups]
        return dataclasses.replace(graph, groups=tuple(groups))

    wrong = {
        "no arrow back": dataclasses.replace(
            graph, edges=tuple(e for e in graph.edges if e.kind is not EdgeKind.STATE)
        ),
        "a pass more": repeated(5),
        "no note": changed(minus, params={}),
        "another activation": changed(minus, params={**minus.params, "folded": ("sigmoid",)}),
    }
    with torch.no_grad():
        assert is_true(graph, net, [x])
        for name, other in wrong.items():
            assert not is_true(other, net, [x]), name
