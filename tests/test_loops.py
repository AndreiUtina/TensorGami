"""Loops in ``forward``: what repeats is drawn once, ×N, though no module encloses it. The
networks are written the ways people write them, and what one pass shows of each is compared
with all of them (``fold_checks.py``)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
from fold_checks import check_loops  # noqa: E402
from layout_checks import check_scene  # noqa: E402
from models.handwritten import Net  # noqa: E402
from torch import nn  # noqa: E402

import tensorgami as tg  # noqa: E402
from tensorgami.importers.torch import trace  # noqa: E402
from tensorgami.ir import LOOP, UNROLLED, Graph, RepeatKind  # noqa: E402
from tensorgami.layout.labels import Labeler  # noqa: E402
from tensorgami.style import available_styles  # noqa: E402
from tensorgami.transforms import simplify  # noqa: E402
from tensorgami.vocabulary import EdgeKind  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::tensorgami.importers.UnclassifiedOpWarning")

LAYERS, TIME, PARALLEL = RepeatKind.LAYERS, RepeatKind.TIME, RepeatKind.PARALLEL


def copies(n: int, make, *args) -> nn.ModuleList:
    return nn.ModuleList(make(*args) for _ in range(n))


def linear(n: int, size: int = 8) -> nn.ModuleList:
    return copies(n, nn.Linear, size, size)


def drawn(net: nn.Module, *inputs, **options) -> Graph:
    torch.manual_seed(1)
    graph = trace(net.eval(), inputs)
    check_loops(graph)
    return simplify(graph, **options)


def folds(graph: Graph) -> list[tuple[int, RepeatKind, list[str]]]:
    """(N, what kind of loop, the boxes inside) for everything drawn once for N."""
    return [
        (g.count, g.repeat, [n.op for n in graph.nodes_under(g.id)])
        for g in graph.groups
        if g.count > 1
    ]


def states(graph: Graph) -> list[tuple[str, str]]:
    """The arrows back from one pass to the next."""
    return [
        (graph.node(e.source).op, graph.node(e.target).op)
        for e in graph.edges
        if e.kind is EdgeKind.STATE
    ]


# --------------------------------------------------------------------------- side by side


def expert() -> nn.Module:
    return nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 8))


def mixture(run, **more: nn.Module) -> Net:
    return Net(run, gate=nn.Linear(8, 4), experts=copies(4, expert), **more)


def in_one_expression(net, x):
    weights = net.gate(x).softmax(-1)
    return sum(weights[:, i : i + 1] * expert(x) for i, expert in enumerate(net.experts))


def into_a_tensor_of_zeros(net, x):
    weights, total = net.gate(x).softmax(-1), torch.zeros_like(x)
    for i, expert in enumerate(net.experts):
        total += weights[:, i].unsqueeze(-1) * expert(x)
    return total


def test_a_mixture_of_experts_shows_one_expert():
    g = drawn(mixture(into_a_tensor_of_zeros), torch.randn(2, 8))
    assert folds(g) == [(4, PARALLEL, ["Linear", "Linear", "mul"])]
    around = ["input", "Linear", "add", "output"]  # one sum for all
    assert [n.op.rstrip("_") for n in g.nodes if not n.group] == around and not states(g)


def by_index(net, x):  # Mistral's reference code
    weights, chosen = torch.topk(net.gate(x), 2)
    weights, out = weights.softmax(-1), torch.zeros_like(x)
    for i, expert in enumerate(net.experts):
        rows, nth = torch.where(chosen == i)
        out[rows] += weights[rows, nth, None] * expert(x[rows])
    return out


def by_mask(net, x):
    weights = net.gate(x).softmax(-1)
    chosen, out = weights.argmax(-1), torch.zeros_like(x)
    for i, expert in enumerate(net.experts):
        out[chosen == i] = expert(x[chosen == i])
    return out * weights.amax(-1, keepdim=True)


def test_each_expert_may_get_tokens_of_its_own():
    """How many depends on the input: here also all of them, or none."""
    x = {"different": torch.randn(12, 8), "alike": torch.ones(12, 8), "one": torch.randn(1, 8)}
    g = drawn(mixture(by_mask), x["different"])
    ((n, kind, inside),) = folds(g)
    assert (n, kind, inside.count("Linear")) == (4, PARALLEL, 2)
    assert not states(g) and len(g.nodes) <= 14


def first_all_of_one_kind(net, x):
    found = [F.relu(conv(x)) for conv in net.convs]
    found = [F.max_pool1d(h, h.size(-1)).squeeze(-1) for h in found]
    return torch.cat(found, 1)


def test_branches_fold_in_whichever_order_they_ran():
    net = Net(first_all_of_one_kind, convs=copies(4, nn.Conv1d, 16, 8, 3))
    g = drawn(net, torch.randn(1, 16, 12))
    assert folds(g) == [(4, PARALLEL, ["Conv1d", "max_pool1d"])]


def round_by_round(net, x):  # every token goes to two experts, one after the other
    chosen, out = net.gate(x).topk(2).indices, torch.zeros_like(x)
    for nth in range(2):
        for i, expert in enumerate(net.experts):
            mask = chosen[:, nth] == i
            if mask.any():
                out[mask] += expert(x[mask])
    return out


def routed(run, choices: list[tuple[int, int]]) -> tuple[Net, torch.Tensor]:
    """A mixture of eight experts, and tokens that choose these two each."""
    gate, tokens = nn.Linear(8, 8), torch.zeros(len(choices), 8)
    with torch.no_grad():
        gate.weight.copy_(torch.eye(8))
        gate.bias.zero_()
    for token, (first, second) in zip(tokens, choices, strict=True):
        token[first], token[second] = 2.0, 1.0
    return Net(run, gate=gate, experts=copies(8, expert)), tokens


def test_a_mixture_may_run_in_rounds():
    """No frame mixes the experts of two rounds."""
    g = drawn(*routed(round_by_round, [(3, 0), (5, 2), (5, 6)]))
    frames = [(n, kind) for n, kind, _ in folds(g)]
    assert sorted(frames) == [(n, PARALLEL) for n in [3]]
    assert [n.op for n in g.nodes].count("index_add") == 1


def sums_onto_a_layer(net, x):
    total = net.gate(x)
    for expert in net.experts:
        total = total + (x + expert(x))
    return total


def test_a_total_of_sums_takes_in_every_one():
    """The first is added to what is no total yet: it must not be left out of the ×4."""
    net = Net(sums_onto_a_layer, gate=nn.Linear(8, 8), experts=copies(4, expert))
    assert [(n, kind) for n, kind, _ in folds(drawn(net, torch.randn(2, 8)))] == [(4, PARALLEL)]


def two_sums_in_each(net, x):
    total, parts = net.gate(x), x.chunk(4, -1)
    for a, b in net.pairs:
        total = total + sum(a(part) for part in parts) * sum(b(part) for part in parts)
    return total


def test_a_total_of_sums_of_equal_layers_takes_in_every_one():
    """Those inside fold first, and in all passes: else some of these would not look equal."""
    pairs = copies(5, lambda: nn.ModuleList(nn.Linear(2, 8) for _ in range(2)))
    net = Net(two_sums_in_each, gate=nn.Linear(8, 8), experts=copies(5, expert), pairs=pairs)
    g = drawn(net, torch.randn(1, 8))
    assert [(n, kind) for n, kind, _ in folds(g)] == [
        (5, PARALLEL),
        *[(2, PARALLEL), (4, PARALLEL)],
    ]


def name(node):
    return Labeler().describe(node).label if node.op == "arithmetic" else node.op


def heads(net, x):
    return net.out(torch.cat([head(x) for head in net.heads], -1))


# --------------------------------------------------------------------------- one after another


def operator(net, x):  # the Fourier neural operator
    x = net.lift(x)
    for spectral, pointwise in zip(net.spectral, net.pointwise, strict=True):
        x = F.gelu(spectral(x) + pointwise(x))
    return net.project(x)


CHAINS = {
    "two lists": (
        Net(
            operator,
            lift=nn.Linear(2, 8),
            spectral=linear(4),
            pointwise=linear(4),
            project=nn.Linear(8, 1),
        ),
        [torch.randn(1, 2)],
        (4, LAYERS, ["Linear", "Linear", "add"]),
    ),
}


@pytest.mark.parametrize(("net", "inputs", "expected"), CHAINS.values(), ids=CHAINS)
def test_a_loop_over_lists_of_layers_folds(net, inputs, expected):
    g = drawn(net, *inputs)
    assert folds(g) == [expected] and not states(g)


def initial_residual(net, x):  # GCNII: each layer adds what the first one read
    h = x
    for layer, norm in zip(net.layers, net.norms, strict=True):
        h = torch.relu(norm(layer(h))) + x
    return net.out(h)


INITIAL = Net(
    initial_residual,
    layers=linear(4),
    norms=copies(4, nn.LayerNorm, 8),
    out=nn.Linear(8, 2),
)


class Step(nn.Module):
    """A layer that adds what it is told to: its own input, or that of the first one."""

    def __init__(self) -> None:
        super().__init__()
        self.layer, self.norm = nn.Linear(8, 8), nn.LayerNorm(8)

    def forward(self, h, x=None):
        return torch.relu(self.norm(self.layer(h))) + (h if x is None else x)


class Steps(nn.Module):
    """A loop inside a module, with arrows of its own."""

    def __init__(self) -> None:
        super().__init__()
        self.steps = copies(4, Step)

    def forward(self, x):
        h = x
        for step in self.steps:
            h = step(h, x)
        return h


def test_a_module_without_layers_keeps_its_arrow_to_the_next_pass():
    """Here ``h`` and ``skip`` begin with a tensor each, and are one from then on. The module is a
    ``+`` of two tensors, or one box with its name."""

    class Mix(nn.Module):
        def forward(self, a, b):
            return torch.tanh(a) * b + b

    class Add(nn.Module):
        def forward(self, a, b):
            return a + b

    def run(net, h, skip):
        for layer, join in zip(net.layers, net.joins, strict=True):
            h = skip = join(layer(h), skip)
        return h

    for kind, box in ((Mix, "Mix"), (Add, "add")):
        net = Net(run, layers=copies(6, lambda: nn.Linear(8, 8)), joins=copies(6, kind))
        g = drawn(net, torch.randn(1, 8), torch.randn(1, 8))
        assert folds(g) == [(6, LAYERS, ["Linear", box])]
        assert sorted(states(g)) == [(box, "Linear"), (box, box)]


def test_a_closed_module_hides_the_loops_inside_it():
    class Reader(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cell = Cell()

        def forward(self, x):
            h = x.new_zeros(x.size(0), 8)
            for t in range(x.size(1)):
                h = self.cell(x[:, t], h)
            return h

    net = Net(lambda net, x: net.steps(net.read(x)), read=Reader(), steps=Steps())
    for options in ({}, {"fold_layers": False}, {"fold_time": False}):  # folded or not
        g = drawn(net, torch.randn(1, 5, 8), level="stages", **options)
        assert [n.op for n in g.nodes] == ["input", "Reader", "Steps", "output"]
        assert not states(g)


# --------------------------------------------------------------------------- the same one again


def solver(net, x):
    for _ in range(4):
        x = x + 0.1 * net.out(torch.tanh(net.field(x)))
    return x


def decoder(net, h):
    word, words = torch.zeros(h.size(0), dtype=torch.long), []
    for _ in range(6):
        h = net.cell(net.embed(word), h)
        scores = net.out(h)
        word = scores.argmax(-1)
        words.append(scores)
    return torch.stack(words, 1)


STEPS = {
    "a solver": (
        Net(solver, field=nn.Linear(8, 32), out=nn.Linear(32, 8)),
        torch.randn(1, 8),
        (4, TIME, ["Linear", "Linear", "add"]),
        [],  # x goes in, x comes out
    ),
    "a decoder": (
        Net(decoder, embed=nn.Embedding(20, 8), cell=nn.GRUCell(8, 8), out=nn.Linear(8, 20)),
        torch.randn(1, 8),
        (6, TIME, ["Embedding", "GRUCell", "Linear", "argmax"]),
        [("GRUCell", "GRUCell"), ("argmax", "Embedding")],
    ),
}


@pytest.mark.parametrize(("net", "x", "expected", "back"), STEPS.values(), ids=STEPS)
def test_a_loop_that_calls_the_same_layers_again_folds(net, x, expected, back):
    g = drawn(net, x)
    assert folds(g) == [expected] and sorted(states(g)) == back


def a_total_of_two_things(net, x):
    total, found = net.start(x), []
    for _ in range(5):
        x = torch.tanh(net.field(x))
        total = total + x  # one in each step
        found.append(net.out(x))
    for y in found:  # and the others afterwards
        total = total + y
    return total


def test_a_total_that_goes_on_after_the_loop_is_one_box():
    net = Net(a_total_of_two_things, start=nn.Linear(8, 8), field=nn.Linear(8, 8), out=expert())
    g = drawn(net, torch.randn(1, 8))
    ((n, kind, inside),) = folds(g)
    assert (n, kind, inside) == (5, TIME, ["Linear", "Linear", "Linear"])
    (total,) = [n.id for n in g.nodes if n.op == "add"]
    assert len({e.source for e in g.in_edges(total)}) == 3  # the start, x and y


def layers_in_steps(net, x):
    hidden, found = [torch.zeros(x.size(0), 8) for _ in net.cells], []
    for t in range(x.size(1)):
        y = x[:, t]
        for i, (cell, norm) in enumerate(zip(net.cells, net.norms, strict=True)):
            y = hidden[i] = cell(norm(y), hidden[i])
        found.append(net.out(y))
    return torch.stack(found, 1)


def heads_in_steps(net, x):
    for _ in range(5):
        x = x + torch.cat([out(F.gelu(into(net.norm(x)))) for into, out in net.heads], -1)
    return x


def test_loops_inside_loops_fold_too():
    cells = Net(
        layers_in_steps,
        cells=copies(3, nn.GRUCell, 8, 8),
        norms=copies(3, nn.LayerNorm, 8),
        out=nn.Linear(8, 4),
    )
    g = drawn(cells, torch.randn(1, 4, 8))
    assert [(n, kind) for n, kind, _ in folds(g)] == [(4, TIME), (3, LAYERS)]
    assert [n.op for n in g.nodes][1:4] == ["LayerNorm", "GRUCell", "Linear"]

    head = [nn.Linear(8, 4), nn.Linear(4, 2)]
    heads = Net(heads_in_steps, norm=nn.LayerNorm(8), heads=copies(4, nn.ModuleList, head))
    g = drawn(heads, torch.randn(1, 8))
    assert [(n, kind) for n, kind, _ in folds(g)] == [(5, TIME), (4, PARALLEL)]


# --------------------------------------------------------------------------- what must not fold


def another_shift_in_each_step(net, x):  # each reads the one before, in its own way
    h, y = torch.zeros(x.size(0), 8), x
    for t in range(4):
        h = net.cell(y.roll(t + 1, -1), h)
        y = net.out(h)
    return y


def attention(net, x):
    return torch.softmax(net.q(x) @ net.k(x).transpose(1, 2), -1) @ net.v(x)


def mean_and_variance(net, x):
    return net.mu(x), net.logvar(x)


def one_step_does_more(net, x):
    for i in range(4):
        y = net.out(torch.tanh(net.field(x)))
        x = x + (net.extra(y) if i == 2 else y)
    return x


APART = {
    "query, key and value": Net(attention, q=nn.Linear(8, 8), k=nn.Linear(8, 8), v=nn.Linear(8, 8)),
    "other names, other meanings": Net(
        mean_and_variance, mu=nn.Linear(8, 4), logvar=nn.Linear(8, 4)
    ),
    "one step does more": Net(
        one_step_does_more, field=nn.Linear(8, 32), out=nn.Linear(32, 8), extra=nn.Linear(8, 8)
    ),
}


def test_steps_that_differ_do_not_become_one_box():
    net = Net(another_shift_in_each_step, cell=nn.GRUCell(8, 8), out=nn.Linear(8, 8))
    g = drawn(net, torch.randn(2, 8))
    cells = [n.count for n in g.nodes if n.op == "GRUCell"]
    assert folds(g) == [] and cells == [1, 1, 1, 1]


@pytest.mark.parametrize("net", APART.values(), ids=APART)
def test_what_one_frame_could_not_show_is_drawn_in_full(net):
    g = drawn(net, torch.randn(1, 6, 8))
    assert folds(g) == [], [n.op for n in g.nodes]


# --------------------------------------------------------------------------- the view


class Cell(nn.Module):
    """A recurrent cell of one's own: drawn once per step, in a grid of time × layers."""

    def __init__(self) -> None:
        super().__init__()
        self.read, self.keep = nn.Linear(8, 8), nn.Linear(8, 8)

    def forward(self, x, h):
        return torch.tanh(self.read(x) + self.keep(h))


def plain_cell(net, x):
    h = x.new_zeros(x.size(0), 8)
    for t in range(x.size(1)):
        h = net.cell(x[:, t], h)
    return net.out(h)


def a_word_in_each_step(net, x):
    h, words = x.new_zeros(x.size(0), 8), []
    for t in range(x.size(1)):
        h = net.cell(x[:, t], h)
        words.append(net.out(h))
    return torch.stack(words, 1)


def test_the_automatic_view_folds_steps_that_do_more_than_call_a_cell():
    """A grid of time × layers has a place for cells, not for what a decoder does around them."""

    def kinds(net, x, **options) -> set[str]:
        return {g.type_name for g in tg.draw(net, x, **options).graph.groups if g.id}

    layers = {"embed": nn.Embedding(20, 8), "cell": Cell(), "out": nn.Linear(8, 20)}
    x = torch.randn(1, 5, 8)
    assert UNROLLED in kinds(Net(plain_cell, **layers), x)
    for run, start in ((a_word_in_each_step, x), (decoder, x[:, 0])):
        net = Net(run, **layers)
        assert LOOP in kinds(net, start) and UNROLLED not in kinds(net, start)
        assert UNROLLED in kinds(net, start, view="unrolled")


# --------------------------------------------------------------------------- all together


def blocks_and_norms(net, x):
    for block, norm in zip(net.blocks, net.norms, strict=True):
        x = norm(x + block(x))
    return x


def feed_forward() -> nn.Module:
    return nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 8))


BLOCKS = Net(blocks_and_norms, blocks=copies(4, feed_forward), norms=copies(4, nn.LayerNorm, 8))


def test_each_kind_of_folding_can_be_switched_off():
    x = torch.randn(1, 8)
    solver, start, once, _ = STEPS["a solver"]
    for net, inputs, kinds in (
        (BLOCKS, x, {"fold_layers"}),
        (mixture(in_one_expression), x, {"fold_layers"}),
        (solver, start, {"fold_time"}),
    ):
        for option in ("fold_layers", "fold_time"):
            assert (folds(drawn(net, inputs, **{option: False})) == []) == (option in kinds)
    assert folds(drawn(solver, start, fold_layers=False)) == [once]


def test_a_copy_that_the_user_named_stays_apart():
    net, x = mixture(in_one_expression), torch.randn(1, 8)
    named = trace(net, x, overrides={"experts.3": {"label": "the last one"}})
    ((n, kind, _),) = folds(simplify(named))
    assert (n, kind) == (3, PARALLEL)
    assert "the last one" in {g.label for g in simplify(named).groups}


@pytest.mark.parametrize("style", available_styles())
def test_loops_are_drawn_soundly_in_every_style(style):
    net, x = {"default": (BLOCKS, (1, 8)), "etching": (INITIAL, (1, 8))}.get(
        style, (mixture(by_index), (12, 8))
    )
    fig = tg.draw(net.eval(), torch.randn(x), style=style)
    assert any(g.count > 1 for g in fig.graph.groups)
    check_scene(fig.scene, fig.graph, fig.style)
