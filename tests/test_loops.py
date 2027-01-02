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


def as_a_running_total(net, x):
    weights, total = net.gate(x).softmax(-1), 0
    for i, expert in enumerate(net.experts):
        total = total + weights[:, i : i + 1] * expert(x)
    return total


def into_a_tensor_of_zeros(net, x):
    weights, total = net.gate(x).softmax(-1), torch.zeros_like(x)
    for i, expert in enumerate(net.experts):
        total += weights[:, i].unsqueeze(-1) * expert(x)
    return total


@pytest.mark.parametrize("run", [in_one_expression, as_a_running_total, into_a_tensor_of_zeros])
def test_a_mixture_of_experts_shows_one_expert(run):
    g = drawn(mixture(run), torch.randn(2, 8))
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


def by_index_add(net, x):  # Mixtral, as it was in transformers for a long time
    weights, chosen = torch.topk(net.gate(x).softmax(-1), 2)
    chosen, out = F.one_hot(chosen, 4).permute(2, 1, 0), torch.zeros_like(x)
    for i in range(4):
        nth, rows = torch.where(chosen[i])
        found = net.experts[i](x[None, rows].reshape(-1, 8)) * weights[rows, nth, None]
        out.index_add_(0, rows, found)
    return out


def with_every_token(net, x):
    chosen, out = net.gate(x).argmax(-1), 0
    for i, expert in enumerate(net.experts):
        out = out + expert(x) * (chosen == i).unsqueeze(-1)
    return out


SPARSE = [by_index, by_mask, by_index_add, with_every_token]


@pytest.mark.parametrize("run", SPARSE)
@pytest.mark.parametrize("tokens", ["different", "alike", "one"])
def test_each_expert_may_get_tokens_of_its_own(run, tokens):
    """How many depends on the input: here also all of them, or none."""
    x = {"different": torch.randn(12, 8), "alike": torch.ones(12, 8), "one": torch.randn(1, 8)}
    g = drawn(mixture(run), x[tokens])
    ((n, kind, inside),) = folds(g)
    assert (n, kind, inside.count("Linear")) == (4, PARALLEL, 2)
    assert not states(g) and len(g.nodes) <= 14


def test_a_size_that_differs_between_copies_is_unknown():
    g = drawn(mixture(by_index_add), torch.randn(12, 8))
    (loop,) = [group for group in g.groups if group.count > 1]
    shapes = {n.op: n.output_shapes for n in g.nodes_under(loop.id)}
    assert shapes["Linear"] == ((None, 8),)  # each expert gets a number of tokens of its own
    assert shapes["mul"] == ((None, 8),) and shapes["getitem"] == ((None, 1),)
    assert {e.shape for e in g.out_edges(g.inputs[0].id)} == {(12, 8)}


def only_those_with_tokens(net, x):  # makeMoE
    chosen, out = net.gate(x).argmax(-1), torch.zeros_like(x)
    for i, expert in enumerate(net.experts):
        mask = chosen == i
        if mask.any():
            out[mask] += expert(x[mask])
    return out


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


@pytest.mark.parametrize("used", [(0, 2, 3), (5, 6, 7), (1, 2, 3, 5, 7)])
def test_an_expert_that_does_not_run_does_not_show(used):
    """Nor does the question whether it has to; and it is no gap between the others."""
    g = drawn(*routed(only_those_with_tokens, [(i, 0 if i else 1) for i in (*used, *used[:1])]))
    assert folds(g) == [(len(used), PARALLEL, ["masked_select", "Linear", "Linear"])]
    assert not {"eq", "any"} & {n.op for n in g.nodes}


@pytest.mark.parametrize(
    ("choices", "expected"),
    [
        ([(0, 1), (1, 2), (2, 3), (3, 0)], [2, 4]),  # two rounds of four experts
        ([(1, 0), (3, 1), (3, 4), (4, 0)], [2, 3]),  # of three: 1, 3, 4 and then 0, 1, 4
        ([(3, 0), (5, 2), (5, 6)], [3]),  # one of three, and one of two: not worth a frame
    ],
)
def test_a_mixture_may_run_in_rounds(choices, expected):
    """No frame mixes the experts of two rounds."""
    g = drawn(*routed(round_by_round, choices))
    frames = [(n, kind) for n, kind, _ in folds(g)]
    assert sorted(frames) == [(n, PARALLEL) for n in expected]
    assert [n.op for n in g.nodes].count("index_add") == 1


def test_layers_with_a_mixture_inside_fold_whatever_goes_where():
    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm, self.moe = nn.LayerNorm(8), mixture(by_index)

        def forward(self, x):
            return x + self.moe(self.norm(x))

    g = drawn(nn.Sequential(*(Block() for _ in range(3))), torch.randn(12, 8))
    assert [(n, kind) for n, kind, _ in folds(g)] == [(3, LAYERS), (4, PARALLEL)]


def residual_experts(net, x):
    return sum(x + expert(x) for expert in net.experts)


def experts_onto_x(net, x):
    total = x
    for expert in net.experts:
        total = total + expert(x)
    return total


def sums_put_together(net, x):
    gate = net.gate(x)
    return torch.cat([expert(x) + x + gate for expert in net.experts], -1)


@pytest.mark.parametrize(
    ("run", "inside", "end", "reads"),
    [
        (residual_experts, ["add"], "add", ["add"]),  # Σ (x + e(x)): each adds x
        (experts_onto_x, [], "add", ["input", "Linear"]),  # x + Σ e(x): x is added once
        (sums_put_together, ["add"], "cat", ["add"]),
    ],
)
def test_what_a_branch_adds_up_is_not_the_sum_of_all(run, inside, end, reads):
    net = Net(run, gate=nn.Linear(8, 8), experts=copies(4, expert))
    g = drawn(net, torch.randn(2, 8))
    assert folds(g) == [(4, PARALLEL, ["Linear", "Linear", *inside])]
    (last,) = [n for n in g.nodes if n.op == end and not n.group]
    assert [g.node(e.source).op for e in g.in_edges(last.id)] == reads


def sums_onto_a_layer(net, x):
    total = net.gate(x)
    for expert in net.experts:
        total = total + (x + expert(x))
    return total


def longer_sums_onto_a_short_one(net, x):
    gate = net.gate(x)
    total = x + gate
    for expert in net.experts:
        total = total + (expert(x) + x + gate)
    return total


def a_list_onto_a_layer(net, x):
    return sum([expert(x) + x for expert in net.experts], net.gate(x))


@pytest.mark.parametrize(
    "run", [sums_onto_a_layer, longer_sums_onto_a_short_one, a_list_onto_a_layer]
)
def test_a_total_of_sums_takes_in_every_one(run):
    """The first is added to what is no total yet: it must not be left out of the ×4."""
    net = Net(run, gate=nn.Linear(8, 8), experts=copies(4, expert))
    assert [(n, kind) for n, kind, _ in folds(drawn(net, torch.randn(2, 8)))] == [(4, PARALLEL)]


def test_a_total_of_single_layers_is_a_pile_of_them():
    """Simpler than a frame ×4 around a layer and a ``+`` with an arrow back."""

    def run(net, x):
        total = 0
        for layer in net.layers:
            total = total + torch.relu(layer(x))
        return net.out(total)

    g = drawn(Net(run, layers=linear(4), out=nn.Linear(8, 2)), torch.randn(1, 8))
    assert folds(g) == [(4, PARALLEL, ["Linear"])] and not states(g)


def the_same_layer_twice(net, x):
    total = net.gate(x)
    for expert in net.experts:
        total = total + (expert(x[:, :4].repeat(1, 2)) + expert(x[:, 4:].repeat(1, 2)))
    return total


def two_sums_in_each(net, x):
    total, parts = net.gate(x), x.chunk(4, -1)
    for a, b in net.pairs:
        total = total + sum(a(part) for part in parts) * sum(b(part) for part in parts)
    return total


@pytest.mark.parametrize(
    ("run", "inside"),
    [(the_same_layer_twice, []), (two_sums_in_each, [(2, PARALLEL), (4, PARALLEL)])],
)
def test_a_total_of_sums_of_equal_layers_takes_in_every_one(run, inside):
    """Those inside fold first, and in all passes: else some of these would not look equal."""
    pairs = copies(5, lambda: nn.ModuleList(nn.Linear(2, 8) for _ in range(2)))
    net = Net(run, gate=nn.Linear(8, 8), experts=copies(5, expert), pairs=pairs)
    g = drawn(net, torch.randn(1, 8))
    assert [(n, kind) for n, kind, _ in folds(g)] == [(5, PARALLEL), *inside]


def encoded(net, x):  # a radiance field: what a layer makes, and the place in sines and cosines
    waves = [wave(2**i * x) for i in range(4) for wave in (torch.sin, torch.cos)]
    return torch.cat([net.gate(x), torch.cat([x, *waves], -1)], -1)


def name(node):
    return Labeler().describe(node).label if node.op == "arithmetic" else node.op


def between_other_things(net, x):
    total = x + net.gate(x)
    for expert in net.experts:
        total = total + expert(x)
    return total + net.out(x)


@pytest.mark.parametrize(
    ("run", "sums"),
    [
        (encoded, [["input", "sin(c·x)", "cos(c·x)"], ["Linear", "cat"]]),
        (between_other_things, [["input", "Linear"], ["add", "Linear"], ["add", "Linear"]]),
        (lambda net, x: experts_onto_x(net, x) + x, [["input", "Linear"], ["add", "input"]]),
    ],
    ids=["encoded", "between other things", "x twice"],
)
def test_what_is_added_before_or_after_a_loop_has_a_box_of_its_own(run, sums):
    net = Net(run, gate=nn.Linear(8, 8), experts=copies(4, expert), out=nn.Linear(8, 8))
    g = drawn(net, torch.randn(1, 8))
    assert [(n, kind) for n, kind, _ in folds(g)] == [(4, PARALLEL)]
    boxes = [n.id for n in g.nodes if n.op in ("add", "cat")]
    assert [[name(g.node(e.source)) for e in g.in_edges(n)] for n in boxes] == sums


def row_by_row(net, x):
    out = torch.zeros(6, 8)
    out[0] = x
    for i, expert in enumerate(net.experts):
        out[i + 1] = expert(x)
    out[5] = net.gate(x)
    return out


def test_a_tensor_filled_step_by_step_is_one_box():
    net = Net(row_by_row, gate=nn.Linear(8, 8), experts=copies(4, expert))
    g = drawn(net, torch.randn(8))
    assert [(n, kind) for n, kind, _ in folds(g)] == [(4, PARALLEL)]
    (filled,) = [n for n in g.nodes if n.op == "stack"]  # half of it would mean nothing
    assert [g.node(e.source).op for e in g.in_edges(filled.id)] == ["input", "Linear", "Linear"]


def heads(net, x):
    return net.out(torch.cat([head(x) for head in net.heads], -1))


def test_equal_layers_side_by_side_are_one_pile():
    net = Net(heads, heads=copies(8, nn.Linear, 32, 4), out=nn.Linear(32, 32))
    fig = tg.draw(net, torch.randn(1, 32))
    assert folds(fig.graph) == [(8, PARALLEL, ["Linear"])]
    assert [n.copies for n in fig.scene.nodes if n.label == "Linear"] == [8, 1]
    assert fig.scene.groups == ()  # the pile says it all


def first_all_of_one_kind(net, x):
    found = [F.relu(conv(x)) for conv in net.convs]
    found = [F.max_pool1d(h, h.size(-1)).squeeze(-1) for h in found]
    return torch.cat(found, 1)


def test_branches_fold_in_whichever_order_they_ran():
    net = Net(first_all_of_one_kind, convs=copies(4, nn.Conv1d, 16, 8, 3))
    g = drawn(net, torch.randn(1, 16, 12))
    assert folds(g) == [(4, PARALLEL, ["Conv1d", "max_pool1d"])]


def an_output_for_each(net, x):
    found = [head(torch.relu(body(x))) for body, head in zip(net.bodies, net.heads, strict=True)]
    return tuple(found)


def test_branches_may_each_have_an_output():
    net = Net(an_output_for_each, bodies=linear(3), heads=linear(3))
    g = drawn(net, torch.randn(1, 8))
    assert folds(g) == [(3, PARALLEL, ["Linear", "Linear"])] and len(g.outputs) == 3


# --------------------------------------------------------------------------- one after another


def operator(net, x):  # the Fourier neural operator
    x = net.lift(x)
    for spectral, pointwise in zip(net.spectral, net.pointwise, strict=True):
        x = F.gelu(spectral(x) + pointwise(x))
    return net.project(x)


def pre_norm(net, x):
    for norm, layer in zip(net.norms, net.layers, strict=True):
        x = x + layer(norm(x))
    return x


def own_weights(net, x):
    for weight in net.weights:
        x = torch.tanh(x @ weight) + x
    return x


def conditioned(net, x, condition):
    for layer, scale in zip(net.layers, net.scales, strict=True):
        x = torch.relu(layer(x)) * scale(condition)
    return x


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
    "a residual": (
        Net(pre_norm, norms=copies(4, nn.LayerNorm, 8), layers=linear(4)),
        [torch.randn(1, 8)],
        (4, LAYERS, ["LayerNorm", "Linear", "add"]),
    ),
    "plain parameters": (
        Net(
            own_weights,
            weights=nn.ParameterList(nn.Parameter(torch.randn(8, 8)) for _ in range(5)),
        ),
        [torch.randn(1, 8)],
        (5, LAYERS, ["matmul", "add"]),
    ),
    "a condition for all": (
        Net(conditioned, layers=linear(4), scales=copies(4, nn.Linear, 3, 8)),
        [torch.randn(1, 8), torch.randn(1, 3)],
        (4, LAYERS, ["Linear", "Linear", "mul"]),
    ),
}


@pytest.mark.parametrize(("net", "inputs", "expected"), CHAINS.values(), ids=CHAINS)
def test_a_loop_over_lists_of_layers_folds(net, inputs, expected):
    g = drawn(net, *inputs)
    assert folds(g) == [expected] and not states(g)


def no_norm_at_the_end(net, x):
    for i, layer in enumerate(net.layers):
        x = layer(x)
        if i < len(net.norms):
            x = torch.relu(net.norms[i](x))
    return x


def test_a_last_layer_that_differs_stands_behind_the_frame():
    net = Net(no_norm_at_the_end, layers=linear(5), norms=copies(4, nn.LayerNorm, 8))
    g = drawn(net, torch.randn(1, 8))
    assert folds(g) == [(4, LAYERS, ["Linear", "LayerNorm"])]
    assert [n.op for n in g.nodes] == ["input", "Linear", "LayerNorm", "Linear", "output"]


def test_a_stack_that_also_adds_up_shows_how():
    """WaveNet: the frame shows ``x`` going in and the sum coming out, so what goes from layer to
    layer needs its arrows. Without the first sum (0 + …) there would be no box to add in."""

    class Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.filter, self.residual, self.skip = (nn.Linear(8, 8) for _ in range(3))

        def forward(self, x, total):
            h = torch.tanh(self.filter(x))
            return x + self.residual(h), total + self.skip(h)

    def stack(net, x):
        total = 0
        for layer in net.layers:
            x, total = layer(x, total)
        return net.out(total)

    g = drawn(Net(stack, layers=copies(4, Layer), out=nn.Linear(8, 2)), torch.randn(1, 8))
    assert folds(g) == [(4, LAYERS, ["Linear", "Linear", "add", "Linear", "add"])]
    assert sorted(states(g)) == [("add", "Linear"), ("add", "add"), ("add", "add")]


def initial_residual(net, x):  # GCNII: each layer adds what the first one read
    h = x
    for layer, norm in zip(net.layers, net.norms, strict=True):
        h = torch.relu(norm(layer(h))) + x
    return net.out(h)


def propagation(net, x):  # APPNP: the same with one layer, again and again
    h = x
    for _ in range(4):
        h = net.norm(net.step(h)) + 0.1 * x
    return net.out(h)


INITIAL = Net(
    initial_residual,
    layers=linear(4),
    norms=copies(4, nn.LayerNorm, 8),
    out=nn.Linear(8, 2),
)
AGAIN = Net(propagation, step=nn.Linear(8, 8), norm=nn.LayerNorm(8), out=nn.Linear(8, 2))


@pytest.mark.parametrize(("net", "kind"), [(INITIAL, LAYERS), (AGAIN, TIME)])
def test_a_start_that_every_pass_reads_needs_an_arrow(net, kind):
    """One wire goes in for both. Without the arrow it would look like a residual: x + f(x)."""
    g = drawn(net, torch.randn(1, 8))
    assert [(n, found) for n, found, _ in folds(g)] == [(4, kind)]
    assert states(g) == [("add", "Linear")]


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


def test_a_closed_module_keeps_its_arrow_to_the_next_pass():
    def residual(net, x):
        for step in net.steps:
            x = step(x)
        return net.out(x)

    x, out = torch.randn(1, 8), nn.Linear(8, 2)
    again = Net(lambda net, x: net.out(Steps.forward(net, x)), steps=copies(4, Step), out=out)
    for net, arrows in ((again, 1), (Net(residual, steps=copies(4, Step), out=out), 0)):
        g = drawn(net, x, level="stages")
        assert folds(g) == [(4, LAYERS, ["Step"])]
        assert states(g) == [("Step", "Step")] * arrows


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


def recurrence(net, x):
    h = torch.zeros(x.size(0), 8)
    for t in range(x.size(1)):
        h = torch.tanh(net.read(x[:, t]) + net.keep(h))
    return h


def decoder(net, h):
    word, words = torch.zeros(h.size(0), dtype=torch.long), []
    for _ in range(6):
        h = net.cell(net.embed(word), h)
        scores = net.out(h)
        word = scores.argmax(-1)
        words.append(scores)
    return torch.stack(words, 1)


def normed_cell(net, x):
    h, states = x.new_zeros(x.size(0), 8), torch.zeros(x.size(1), x.size(0), 8)
    for t in range(x.size(1)):
        h = net.norm(net.cell(x[:, t], h))
        states[t] = h
    return states


def growing(net, x):
    h, states = torch.zeros(x.size(0), 8), torch.zeros(x.size(0), 0, 8)
    for t in range(x.size(1)):
        h = net.norm(net.cell(x[:, t], h))
        states = torch.cat([states, h[:, None]], 1)
    return states


STEPS = {
    "a solver": (
        Net(solver, field=nn.Linear(8, 32), out=nn.Linear(32, 8)),
        torch.randn(1, 8),
        (4, TIME, ["Linear", "Linear", "add"]),
        [],  # x goes in, x comes out
    ),
    "a recurrence": (
        Net(recurrence, read=nn.Linear(4, 8), keep=nn.Linear(8, 8)),
        torch.randn(1, 5, 4),
        (5, TIME, ["Linear", "Linear", "add"]),
        [("add", "Linear")],  # it starts from zeros, which are not drawn
    ),
    "a decoder": (
        Net(decoder, embed=nn.Embedding(20, 8), cell=nn.GRUCell(8, 8), out=nn.Linear(8, 20)),
        torch.randn(1, 8),
        (6, TIME, ["Embedding", "GRUCell", "Linear", "argmax"]),
        [("GRUCell", "GRUCell"), ("argmax", "Embedding")],
    ),
    "results in a tensor": (
        Net(normed_cell, cell=nn.GRUCell(4, 8), norm=nn.LayerNorm(8)),
        torch.randn(1, 5, 4),
        (5, TIME, ["GRUCell", "LayerNorm"]),
        [("LayerNorm", "GRUCell")],
    ),
    "results that grow": (
        Net(growing, cell=nn.GRUCell(4, 8), norm=nn.LayerNorm(8)),
        torch.randn(1, 5, 4),
        (5, TIME, ["GRUCell", "LayerNorm"]),
        [("LayerNorm", "GRUCell")],
    ),
}


@pytest.mark.parametrize(("net", "x", "expected", "back"), STEPS.values(), ids=STEPS)
def test_a_loop_that_calls_the_same_layers_again_folds(net, x, expected, back):
    g = drawn(net, x)
    assert folds(g) == [expected] and sorted(states(g)) == back


def test_results_put_together_step_by_step_are_one_box():
    """``out[t] = h``, or a ``cat`` with all before: as good as one ``stack`` at the end."""
    net, x, _, _ = STEPS["results in a tensor"]
    g = drawn(net, x)
    assert [n.op for n in g.nodes] == ["input", "GRUCell", "LayerNorm", "stack", "output"]
    assert g.outputs and g.in_edges(g.outputs[0].id)[0].shape == (5, 1, 8)
    net, x, _, _ = STEPS["results that grow"]
    g = drawn(net, x)
    assert [n.op for n in g.nodes] == ["input", "GRUCell", "LayerNorm", "cat", "output"]
    assert g.in_edges(g.outputs[0].id)[0].shape == (1, 5, 8)  # that of the last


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


def two_things(net, x):  # gradient descent with momentum
    speed = net.start(x)
    for _ in range(5):
        speed = 0.9 * speed + net.out(torch.tanh(net.field(x)))
        x = x + speed
    return x


def test_what_does_not_come_out_needs_an_arrow():
    net = Net(two_things, start=nn.Linear(8, 8), field=nn.Linear(8, 32), out=nn.Linear(32, 8))
    g = drawn(net, torch.randn(1, 8))
    ((n, kind, _),) = folds(g)
    assert (n, kind) == (5, TIME) and len(states(g)) >= 2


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


def every_result_at_the_end(net, x):  # jumping knowledge
    found = []
    for layer, norm in zip(net.layers, net.norms, strict=True):
        x = torch.relu(norm(layer(x)))
        found.append(x)
    return net.out(torch.cat(found, -1))


def every_output_and_the_last_state(net, x):  # as if each state went there, too
    found = []
    for _ in range(4):
        x = torch.tanh(net.field(x))
        found.append(torch.relu(net.out(x)))
    return torch.cat([x, *found], -1)


def skips_from_half_to_half(net, x):
    kept = []
    for down, norm in zip(net.layers[:3], net.norms[:3], strict=True):
        x = norm(x + down(x))
        kept.append(x)
    for up, norm in zip(net.layers[3:], net.norms[3:], strict=True):
        x = norm(kept.pop() * up(x))
    return x


def attention(net, x):
    return torch.softmax(net.q(x) @ net.k(x).transpose(1, 2), -1) @ net.v(x)


def mean_and_variance(net, x):
    return net.mu(x), net.logvar(x)


def a_difference(net, x):
    first, second = (b(torch.relu(a(x))) for a, b in zip(net.a, net.b, strict=True))
    return net.out(first - second)


def three_in_a_row(net, x):
    for layer in net.layers:
        x = layer(x)
    return x


def checked(net, x):
    for layer in net.layers:
        assert not torch.isnan(x).any()  # two more operations, but no boxes
        x = layer(x)
    return x


def one_step_does_more(net, x):
    for i in range(4):
        y = net.out(torch.tanh(net.field(x)))
        x = x + (net.extra(y) if i == 2 else y)
    return x


APART = {
    "every result at the end": Net(
        every_result_at_the_end,
        layers=linear(4),
        norms=copies(4, nn.LayerNorm, 8),
        out=nn.Linear(32, 2),
    ),
    "every output and the last state": Net(
        every_output_and_the_last_state, field=nn.Linear(8, 8), out=nn.Linear(8, 8)
    ),
    "skips from half to half": Net(
        skips_from_half_to_half, layers=linear(6), norms=copies(6, nn.LayerNorm, 8)
    ),
    "query, key and value": Net(attention, q=nn.Linear(8, 8), k=nn.Linear(8, 8), v=nn.Linear(8, 8)),
    "other names, other meanings": Net(
        mean_and_variance, mu=nn.Linear(8, 4), logvar=nn.Linear(8, 4)
    ),
    "this minus that": Net(a_difference, a=linear(2), b=linear(2), out=nn.Linear(8, 2)),
    "other dilations": Net(
        pre_norm,
        norms=copies(4, nn.BatchNorm1d, 6),
        layers=nn.ModuleList(nn.Conv1d(6, 6, 3, padding=d, dilation=d) for d in (1, 2, 4, 8)),
    ),
    "one step does more": Net(
        one_step_does_more, field=nn.Linear(8, 32), out=nn.Linear(32, 8), extra=nn.Linear(8, 8)
    ),
    "not worth a frame": Net(three_in_a_row, layers=linear(3)),
    "nor with checks between them": Net(checked, layers=linear(3)),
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


@pytest.mark.parametrize("steps", [4, 9, 30])
def test_what_goes_with_a_hidden_step_is_hidden_too(steps):
    """The unrolled view leaves out the steps in the middle, and the layers that read them."""
    net = Net(a_word_in_each_step, cell=Cell(), out=nn.Linear(8, 20))
    fig = tg.draw(net, torch.randn(1, steps, 8), view="unrolled")
    ops = [n.op for n in fig.graph.nodes]
    assert ops.count("Linear") == ops.count("Cell") == 4
    for n in fig.graph.nodes:  # nothing hangs in the air
        assert fig.graph.in_edges(n.id) or n.is_input
        assert fig.graph.out_edges(n.id) or n.is_output
    check_scene(fig.scene, fig.graph, fig.style)


# --------------------------------------------------------------------------- all together


def blocks_and_norms(net, x):
    for block, norm in zip(net.blocks, net.norms, strict=True):
        x = norm(x + block(x))
    return x


def feed_forward() -> nn.Module:
    return nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 8))


BLOCKS = Net(blocks_and_norms, blocks=copies(4, feed_forward), norms=copies(4, nn.LayerNorm, 8))


@pytest.mark.parametrize(
    ("level", "inside"),
    [
        ("stages", ["Sequential", "add", "LayerNorm"]),
        ("depth 1", ["Sequential", "add", "LayerNorm"]),  # the frame of a loop is no module
        ("depth 2", ["Linear", "Linear", "add", "LayerNorm"]),
        ("layers", ["Linear", "Linear", "add", "LayerNorm"]),
    ],
)
def test_loops_fold_at_every_level_that_leaves_things_out(level, inside):
    x = torch.randn(1, 8)
    assert folds(drawn(BLOCKS, x, level=level)) == [(4, LAYERS, inside)]
    assert folds(drawn(BLOCKS, x, level="operators")) == []  # where everything traced is drawn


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


def test_a_frame_has_the_name_that_all_copies_share():
    class Expert(nn.Sequential):
        pass

    def titles(make) -> list[str]:
        net = Net(experts_onto_x, experts=copies(4, make))
        return [g.title for g in tg.draw(net, torch.randn(1, 8)).scene.groups]

    assert titles(feed_forward) == ["experts"]  # not "0", the first one's own name
    assert titles(lambda: Expert(*feed_forward())) == ["Expert"]
    solver, x, _, _ = STEPS["a solver"]
    assert [g.title for g in tg.draw(solver, x).scene.groups] == [""]  # a loop has no name


EXAMPLES = {
    **{key: (net, inputs) for key, (net, inputs, _) in CHAINS.items()},
    **{key: (net, [x]) for key, (net, x, _, _) in STEPS.items()},
    **{f"mixture {run.__name__}": (mixture(run), [torch.randn(12, 8)]) for run in SPARSE},
    "blocks and norms": (BLOCKS, [torch.randn(1, 8)]),
    "an initial residual": (INITIAL, [torch.randn(1, 8)]),
    "the same step again": (AGAIN, [torch.randn(1, 8)]),
    "heads": (
        Net(heads, heads=copies(8, nn.Linear, 32, 4), out=nn.Linear(32, 32)),
        [torch.randn(1, 32)],
    ),
}


@pytest.mark.parametrize("style", available_styles())
@pytest.mark.parametrize(("net", "inputs"), EXAMPLES.values(), ids=EXAMPLES)
def test_loops_are_drawn_soundly_in_every_style(net, inputs, style):
    fig = tg.draw(net.eval(), tuple(inputs), style=style)
    assert any(g.count > 1 for g in fig.graph.groups)
    check_scene(fig.scene, fig.graph, fig.style)
