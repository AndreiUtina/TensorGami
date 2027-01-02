"""PyTorch importer (ADR-0003) on the reference models and on targeted edge cases."""

from __future__ import annotations

import importlib
import subprocess
import sys
import warnings

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from models import REFERENCE  # noqa: E402
from models.convlstm import ConvLSTMCell, ConvLSTMForecaster  # noqa: E402
from models.handwritten import Moments, Net, Prediction, Result, Returns  # noqa: E402

from tensorgami.importers import ImporterError, UnclassifiedOpWarning  # noqa: E402
from tensorgami.importers.torch import TorchImporter, catalog, trace  # noqa: E402
from tensorgami.importers.torch.nested import labelled  # noqa: E402
from tensorgami.ir import GraphValidator, NumberType, from_json, to_json  # noqa: E402
from tensorgami.ir.formula import OPERANDS, WEIGHT  # noqa: E402
from tensorgami.vocabulary import EdgeKind, OpCategory  # noqa: E402


def run(name: str, **options):
    make, example = REFERENCE[name]
    model = make()
    return model, trace(model, example(), **options)


def ops(graph, op: str):
    return [n for n in graph.nodes if n.op == op]


# --------------------------------------------------------------------------- all families


@pytest.mark.parametrize("name", REFERENCE)
def test_reference_models_trace_cleanly(name):
    make, example = REFERENCE[name]
    x = example()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnclassifiedOpWarning)  # every op is catalogued
        graph = trace(make(), x)
    assert GraphValidator().validate(graph) == []
    assert len(graph.inputs) == (len(x) if isinstance(x, tuple) else 1)
    assert graph.outputs
    assert graph.metadata["framework"] == "torch"
    assert graph.name == type(make()).__name__


@pytest.mark.parametrize("name", REFERENCE)
def test_tracing_leaves_the_model_untouched(name):
    make, example = REFERENCE[name]
    model = make()
    model.train()
    for module in list(model.modules())[1::2]:  # a mix of train and eval submodules
        module.eval()
    flags = [m.training for m in model.modules()]
    state = {k: v.clone() for k, v in model.state_dict().items()}
    x = example()  # created first: building it consumes random numbers itself
    rng = torch.get_rng_state()

    trace(model, x)

    assert [m.training for m in model.modules()] == flags
    assert all(torch.equal(state[k], v) for k, v in model.state_dict().items())
    assert torch.equal(torch.get_rng_state(), rng)  # e.g. the VAE's randn_like
    hooks = sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())
    assert hooks == 0


def test_tracing_is_deterministic():
    assert to_json(run("cnn")[1]) == to_json(run("cnn")[1])


# --------------------------------------------------------------------------- per family


def test_cnn_residual_merges_and_groups():
    _, g = run("cnn")
    assert [grp.id for grp in g.groups] == [
        "",
        "stem",
        "blocks",
        "blocks.0",
        "blocks.1",
        "classifier",
    ]
    for block in ("blocks.0", "blocks.1"):
        (add,) = [n for n in g.members(block) if n.op == "add"]
        assert add.category is OpCategory.MERGE
        sources = {p.module for p in g.predecessors(add.id)}
        assert f"{block}.bn2" in sources and len(sources) == 2  # skip path + main path
    conv = ops(g, "Conv2d")[0]
    assert conv.params["kernel_size"] == (3, 3) and conv.params["out_channels"] == 16


def test_lstm_and_its_last_hidden_state():
    _, g = run("lstm")
    (lstm,) = ops(g, "LSTM")
    assert lstm.category is OpCategory.RECURRENT
    assert lstm.params["hidden_size"] == 32 and lstm.params["num_layers"] == 2
    (view,) = ops(g, "getitem")  # h[-1]: traced, or recovered where torch 2.2 hides it
    (edge,) = g.in_edges(view.id)
    assert edge.source == lstm.id and edge.source_port == 1  # h, not the sequence output
    assert view.output_shapes == ((1, 32),)


class _HiddenView(nn.Module):
    """Indexes a tensor where tracing cannot see it, as torch 2.2 hides ``h[-1]``."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 8)
        self.out = nn.Linear(8, 2)

    def forward(self, x):
        y = self.fc(x)
        with torch._C.DisableTorchFunction():
            first = y[0]
        return self.out(first)


def test_a_view_hidden_from_tracing_is_recovered_from_its_storage():
    g = trace(_HiddenView(), torch.randn(3, 4))
    (view,) = ops(g, "getitem")
    assert view.params["recovered"] is True
    (edge,) = g.in_edges(view.id)
    assert g.node(edge.source).module == "fc"
    assert view.output_shapes == ((8,),)
    assert [g.node(e.target).module for e in g.out_edges(view.id)] == ["out"]


def test_cgan_generator_has_two_inputs_merged_with_the_condition():
    _, g = run("cgan_generator")
    assert [n.label for n in g.inputs] == ["input 0", "input 1"]
    (cat,) = ops(g, "cat")
    sources = {p.op for p in g.predecessors(cat.id)}
    assert sources == {"input", "Embedding"}
    assert ops(g, "ConvTranspose2d")[0].category is OpCategory.CONV


def test_vae_sampling_is_a_source_and_outputs_are_labelled():
    _, g = run("vae")
    (noise,) = ops(g, "randn_like")
    assert noise.category is OpCategory.STOCHASTIC
    assert g.in_edges(noise.id) == ()
    assert [e.kind for e in g.out_edges(noise.id)] == [EdgeKind.STOCHASTIC]
    scale = ops(g, "mul")[0]  # 0.5 * logvar: arithmetic with a number, not a merge
    assert scale.category is OpCategory.OTHER
    assert [n.label for n in g.outputs] == ["output 0", "output 1", "output 2"]


def test_convlstm_steps_become_separate_invocations():
    _, g = run("convlstm")
    ids = [grp.id for grp in g.groups[1:]]
    assert ids == ["cells.0", "cells.1", "cells.0#1", "cells.1#1", "cells.0#2", "cells.1#2"]
    assert all(g.group(i).category is OpCategory.RECURRENT for i in ids)  # from the class name
    convs = [n for n in ops(g, "Conv2d") if n.module == "cells.0.gates"]
    assert [n.call_index for n in convs] == [0, 1, 2]
    crossing = [
        e
        for e in g.edges
        if g.node(e.source).group == "cells.0" and g.node(e.target).group == "cells.0#1"
    ]
    assert crossing  # hidden/cell state flows from step 0 to step 1
    assert all(g.in_edges(n.id) == () for n in ops(g, "new_zeros"))  # initial states


def test_transformer_layers_attention_and_buffer_source():
    _, g = run("transformer")
    assert {"encoder.layers.0", "encoder.layers.1"} <= {grp.id for grp in g.groups}
    attention = ops(g, "MultiheadAttention")
    assert len(attention) == 2 and attention[0].params["num_heads"] == 4
    assert len(g.in_edges(attention[0].id)) == 1  # self-attention (x, x, x): one edge
    positions = ops(g, "getitem")[0]
    assert positions.params["weights"] == ("pe",) and g.in_edges(positions.id) == ()
    assert not any(n.op.startswith("_transformer") for n in g.nodes)  # no fused fast path


# --------------------------------------------------------------------------- options


def test_overrides_by_class_name_and_path():
    model = ConvLSTMForecaster()
    g = trace(
        model,
        torch.randn(1, 2, 1, 8, 8),
        overrides={
            "ConvLSTMCell": {"label": "ConvLSTM cell"},
            "cells.1": {"category": "other", "label": "upper cell"},
            "head": {"label": "1×1 conv"},
        },
    )
    assert g.group("cells.0").label == "ConvLSTM cell"
    assert g.group("cells.1#1").label == "upper cell"  # path wins over class name
    assert g.group("cells.1").category is OpCategory.OTHER
    assert ops(g, "Conv2d")[-1].label == "1×1 conv"


@pytest.mark.parametrize("option", ["override", "leaf_types"])
def test_custom_module_as_single_operation(option):
    model = ConvLSTMForecaster()
    kwargs = (
        {"overrides": {"ConvLSTMCell": {"leaf": True}}}
        if option == "override"
        else {"leaf_types": (ConvLSTMCell,)}
    )
    g = trace(model, torch.randn(1, 3, 1, 8, 8), **kwargs)
    cells = ops(g, "ConvLSTMCell")
    assert len(cells) == 6 and len(g.groups) == 1  # 2 layers × 3 steps, no inner groups
    assert all(c.category is OpCategory.RECURRENT for c in cells)
    assert [c.call_index for c in cells if c.module == "cells.0"] == [0, 1, 2]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"x": {"colour": "red"}}, "unknown keys"),
        ({"x": {"category": "quantum"}}, "unknown category"),
        ({"x": {"leaf": "yes"}}, "True or False"),
        ({"x": "conv"}, "must be a dict"),
    ],
)
def test_invalid_overrides_are_explained(overrides, message):
    with pytest.raises(ImporterError, match=message):
        TorchImporter(overrides=overrides)


def test_keyword_inputs_use_their_names():
    class Scaled(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 2)

        def forward(self, x, scale):
            return self.fc(x) * scale

    g = trace(Scaled(), {"x": torch.randn(1, 4), "scale": torch.randn(1, 2)})
    assert [n.label for n in g.inputs] == ["x", "scale"]
    assert ops(g, "mul")[0].category is OpCategory.MERGE  # two tensors: a merge


@pytest.mark.parametrize(
    ("pack", "names"),
    [
        (lambda a, b: (a, b), ["output 0", "output 1"]),
        (lambda a, b: [a, None], ["output"]),
        (lambda a, b: {"logits": a, "hidden": [b]}, ["logits", "hidden"]),
        (Result, ["logits", "hidden"]),  # a data class, as in transformers
        (Moments, ["mean", "variance"]),  # a named tuple
        (torch.distributions.Normal, ["loc", "scale"]),
        (lambda a, b: Prediction(logits=a, name="x", _cache=b), ["logits"]),
        (lambda a, b: Prediction(_store={"x": a, "y": b}), ["x", "y"]),
        (lambda a, b: (a, Prediction(cache=b)), ["output"]),  # a result, and something else
    ],
)
@pytest.mark.filterwarnings("error::tensorgami.importers.UnclassifiedOpWarning")
def test_outputs_are_found_in_any_container(pack, names):
    graph = trace(Returns(pack), torch.randn(2, 32))
    assert [n.label for n in graph.outputs] == names
    assert all(graph.in_edges(n.id) for n in graph.outputs)


def test_of_an_object_that_goes_in_only_what_is_read_is_an_input():
    """A graph brings its labels along, too."""
    data = Prediction(x=torch.randn(4, 8), edges=torch.tensor([[0, 1], [2, 3]]), y=torch.ones(4))
    net = Net(lambda net, data: net.a(data.x)[data.edges[0]], a=nn.Linear(8, 8))
    graph = trace(net, data)
    assert [n.label for n in graph.inputs] == ["x", "edges"]


def test_objects_that_refer_to_each_other_are_searched_once():
    web = [Prediction() for _ in range(200)]
    for thing in web:
        thing.others = web
    web[7].logits = torch.ones(2)
    assert [name for name, _ in labelled(web, "output", objects=True)] == ["logits"]


def test_the_order_of_the_operands_is_kept():
    """``1 - x`` is not ``x - 1``, and ``2 ** x`` no square."""

    def run(net, x):
        by_numbers = 1 - x, x - 1, 2 / x, 2**x, torch.pow(2, x), 7 // x, 1 + x
        return *by_numbers, net.w - x, x - net.w, net.w * x, x * x, x.clamp(None, 1)

    graph = trace(Net(run, w=nn.Parameter(torch.ones(3))), torch.rand(2, 3) + 1)
    found = [(n.op, *n.params.get("args", ()), *n.params.get("weights", ())) for n in graph.nodes]
    assert found[1:-12] == [
        ("rsub", 1),
        ("sub", 1),
        ("rdiv", 2),
        ("rpow", 2),
        ("rpow", 2),
        ("rfloor_divide", 7),
        ("add", 1),
        ("rsub", "w"),
        ("sub", "w"),
        ("mul", "w"),
        ("square",),
        ("clamp_max", 1),
    ]


def test_weights_put_beside_a_tensor_keep_their_place():
    """And a buffer, which is not trained, is told from a weight."""

    def run(net, x):
        return torch.cat([net.token, x, net.table]), torch.maximum(x, net.token)

    net = Net(run, token=nn.Parameter(torch.ones(1, 3)))
    net.register_buffer("table", torch.ones(1, 3))
    graph = trace(net, torch.randn(1, 3))
    (cat,) = ops(graph, "cat")
    assert cat.params[OPERANDS] == ((WEIGHT, "token"), None, (WEIGHT, "table"))
    assert cat.params["weights"] == ("token", "table") and cat.params["buffers"] == ("table",)
    assert "buffers" not in ops(graph, "maximum")[0].params


def test_a_tensor_that_is_only_a_pattern_is_not_read():
    """``x.expand_as(y)`` takes the shape of ``y``, but none of its numbers."""
    net = Net(lambda net, x, y: (x.expand_as(y), x.type_as(y), x.reshape_as(x)))
    graph = trace(net, (torch.randn(1, 3), torch.randn(4, 3)))
    x = graph.inputs[0].id
    reads = {n.op: [e.source for e in graph.in_edges(n.id)] for n in graph.nodes[2:-3]}
    assert reads == {"expand_as": [x], "type_as": [x], "reshape_as": [x]}


def test_a_table_read_at_an_index_is_an_embedding():
    """But a tensor whose entries a buffer puts in another order is not."""

    def run(net, x, ids):
        return net.table[ids], net.table.gather(0, ids), net.table[:2], x[net.order]

    net = Net(run, table=nn.Parameter(torch.ones(4)))
    net.register_buffer("order", torch.tensor([1, 0]))
    graph = trace(net, (torch.randn(2), torch.tensor([3, 1])))
    assert [(n.op, n.category) for n in graph.nodes[2:-4]] == [
        ("getitem", OpCategory.EMBEDDING),
        ("gather", OpCategory.EMBEDDING),
        ("getitem", OpCategory.RESHAPE),
        ("getitem", OpCategory.RESHAPE),
    ]


def test_a_trace_knows_what_the_numbers_are():
    """So that a figure can tell a mask or an index from data."""
    net = Net(lambda net, x, ids: (x > 0, x.max(-1), x.double() + ids, torch.fft.fft(x)))
    graph = trace(net, (torch.randn(2, 3), torch.ones(3, dtype=torch.long)))
    made = [n for n in graph.nodes if not n.is_output]
    assert [(n.op, [str(n.type_of(k)) for k in range(len(n.output_shapes))]) for n in made] == [
        ("input", ["float"]),
        ("input", ["int"]),
        ("gt", ["bool"]),
        ("max", ["float", "int"]),
        ("double", ["float"]),
        ("add", ["float"]),
        ("fft", ["complex"]),
    ]
    assert graph.inputs[0].output_types == ()  # decimals: nothing to say
    back = from_json(to_json(graph))
    assert back == graph and back.inputs[1].type_of(0) is NumberType.INT


def test_bare_leaf_module_and_in_place_ops():
    g = trace(nn.Conv2d(3, 4, 3), torch.randn(1, 3, 8, 8))
    assert [n.op for n in g.nodes] == ["input", "Conv2d", "output"]

    class InPlace(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = nn.Linear(4, 4), nn.Linear(4, 4)
            self.act = nn.ReLU(inplace=True)

        def forward(self, x):
            y = self.a(x)
            y += self.b(x)
            return self.act(y)

    g = trace(InPlace(), torch.randn(1, 4))
    (add,) = ops(g, "add_")
    assert {p.module for p in g.predecessors(add.id)} == {"a", "b"}
    assert g.predecessors(ops(g, "ReLU")[0].id) == (add,)


def test_functions_with_two_meanings_are_told_apart():
    """How many entries a mask picks depends on its values, but not what an index picks."""

    class Picks(nn.Module):
        def forward(self, x):
            mask = x[:, 0] > 0
            picked, taken = x[mask], x[torch.tensor([0, 2])]
            found = torch.where(mask)[0]
            chosen = torch.where(mask, 1.0, -1.0)
            return picked, taken, found, chosen, x[None, mask], mask.nonzero()

    with warnings.catch_warnings():
        warnings.simplefilter("error", UnclassifiedOpWarning)
        graph = trace(Picks(), torch.randn(4, 3))
    end = {n.label: graph.predecessors(n.id)[0].op for n in graph.outputs}
    assert list(end.values()) == [
        "masked_select",
        "getitem",
        "nonzero",
        "where",
        "masked_select",
        "nonzero",
    ]


def test_what_changes_nothing_is_still_a_step_of_its_own():
    """Dropout in eval mode returns the very tensor that goes in. What reads its result later
    is not what reads its input."""

    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc, self.drop, self.same = nn.Linear(4, 4), nn.Dropout(0.5), nn.Identity()

        def forward(self, x):
            h = self.fc(x)
            return h * self.drop(h) + self.same(h) + nn.functional.dropout(h, training=False)

    graph = trace(Residual().eval(), torch.randn(2, 4))
    (mul,), (first, second) = ops(graph, "mul"), ops(graph, "add")
    assert [n.op for n in graph.predecessors(mul.id)] == ["Linear", "Dropout"]
    assert [n.op for n in graph.predecessors(first.id)] == ["mul", "Identity"]
    assert [n.op for n in graph.predecessors(second.id)] == ["add", "dropout"]


def test_a_tensor_changed_in_place_is_the_new_one_for_all():
    class InPlace(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc, self.act = nn.Linear(4, 4), nn.ReLU(inplace=True)

        def forward(self, x):
            h = self.fc(x)
            self.act(h)  # what it returns is not used, but h is changed
            h.add_(1)
            return h * 2

    graph = trace(InPlace().eval(), torch.randn(2, 4))
    (mul,) = ops(graph, "mul")
    (add,) = graph.predecessors(mul.id)
    assert add.op == "add_" and [n.op for n in graph.predecessors(add.id)] == ["ReLU"]


def test_untraced_output_view_and_outside_constant():
    class Odd(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 3)
            self.scale = torch.full((3,), 2.0)  # plain attribute, not a buffer

        def forward(self, x):
            return (self.fc(x) * self.scale)[0]  # integer index on the result

    g = trace(Odd(), torch.randn(2, 4))
    (const,) = ops(g, "constant")
    assert const.category is OpCategory.TENSOR and g.in_edges(const.id) == ()
    (view,) = ops(g, "getitem")
    assert g.successors(view.id)[0].op == "output"
    assert view.output_shapes == ((3,),)


def test_axes_sizes_and_slices_are_recorded_but_not_data():
    """What tells x[:, :4] from x[:, 4:], or attention over rows from attention over columns."""

    class Indexing(nn.Module):
        def forward(self, x):
            index = x.argmax(1)[0]
            return x[:, 4:], x[1:], x[..., 0], x[:, ::2, None], x.permute((0, 2, 1)), x[:, index]

    graph = trace(Indexing(), torch.randn(2, 8, 4))
    recorded = [n.params.get("args") for n in graph.nodes if n.op in ("getitem", "permute")]
    assert recorded == [
        (0,),  # argmax(1)[0]
        ((":", "4:"),),
        (("1:",),),
        (("...", 0),),
        ((":", "::2", None),),
        ((0, 2, 1),),
        None,  # an index computed from the data is no setting
    ]
    assert from_json(to_json(graph)) == graph


def test_unknown_operations_warn_but_do_not_fail(monkeypatch):
    monkeypatch.delitem(catalog.FUNCTION_CATEGORY, "rfft")
    net = Net(lambda net, x: torch.fft.rfft(x).abs() + torch.fft.rfft(x).real)
    with pytest.warns(UnclassifiedOpWarning, match=r"rfft ×2.*tg.register_operation\('rfft'"):
        g = trace(net, torch.randn(1, 8))
    assert [n.category for n in ops(g, "rfft")] == [OpCategory.OTHER] * 2


def test_model_errors_are_explained_and_cleaned_up():
    model, (_, example) = REFERENCE["cnn"][0](), REFERENCE["cnn"]
    model.train()
    with pytest.raises(ImporterError) as info:
        trace(model, torch.randn(3, 32, 32))  # missing batch dimension
    text = str(info.value)
    assert "SmallCNN" in text and "(3, 32, 32)" in text and "batch dimension" in text
    assert "expected 4D input" in str(info.value.__cause__)  # original error kept as cause
    assert model.training
    assert sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules()) == 0
    trace(model, example())  # still usable afterwards


def test_channel_mismatch_is_explained():
    """E.g. a pix2pix discriminator, which sees two images stacked along the channels."""
    model = nn.Sequential(nn.Conv2d(6, 8, 3), nn.ReLU())
    with pytest.raises(ImporterError) as info:
        trace(model, torch.randn(1, 3, 16, 16))
    text = str(info.value)
    assert "expects 6 input channels but gets 3" in text and "torch.cat([a, b], 1)" in text
    assert "batch dimension" not in text  # the specific hint replaces the generic one


def test_rejects_non_modules():
    with pytest.raises(ImporterError, match="torch.nn.Module"):
        trace(lambda x: x, torch.randn(1))  # type: ignore[arg-type]


def test_summary_lists_operations():
    text = run("lstm")[1].summary()
    assert text.splitlines()[0] == "LSTMClassifier: 5 nodes, 4 edges, 1 groups"
    assert "LSTM" in text and "1×5×32 (+2)" in text


def test_core_package_does_not_import_torch():
    """ADR-0006: only tensorgami.importers.torch may load torch."""
    code = (
        "import sys, tensorgami, tensorgami.ir, tensorgami.importers, tensorgami.render; "
        "print('torch' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"


def test_meta_device_model_traces_without_real_computation():
    """Verify that models on the meta device trace cleanly with regular example inputs (NFR5)."""
    make_cnn, example = REFERENCE["cnn"]
    model = make_cnn().to("meta")
    graph = trace(model, example())
    assert graph.nodes
    assert ops(graph, "Conv2d")


def test_meta_device_multi_input_model():
    """Verify that multi-input models on the meta device trace with tuple inputs."""
    make_g, example_g = REFERENCE["cgan_generator"]
    model = make_g().to("meta")
    graph = trace(model, example_g())
    assert [n.label for n in graph.inputs] == ["input 0", "input 1"]


# --------------------------------------------------------------------------- the catalogue


@pytest.mark.parametrize("space", ["fft", "linalg", "special", "nn.functional"])
def test_the_catalogue_knows_the_functions_of_pytorch(space):
    """All that a trace can see, in whichever version this is."""
    functions = importlib.import_module(f"torch.{space}")
    prefix = "" if space == "nn.functional" else f"{space}_"
    seen = torch.overrides.get_testing_overrides()
    found = [name for name, f in vars(functions).items() if callable(f) and f in seen]
    names = [name for name in found if not name.startswith("_")]
    unknown = [
        name
        for name in names
        if not catalog.function_category(catalog.canonical(prefix + name), 1)[1]
    ]
    assert len(names) > 15 and not [n for n in unknown if "has_torch_function" not in n]


def test_the_catalogue_knows_the_modules_of_pytorch():
    unknown = {
        name
        for name, cls in vars(nn).items()
        if isinstance(cls, type)
        and issubclass(cls, nn.Module)
        and not name.startswith("Lazy")  # they become the others when they run
        and catalog.module_category([c.__name__ for c in cls.__mro__]) is None
    }
    made_of_others = {"Module", "Container", "Sequential", "ModuleList", "ModuleDict"}
    made_of_others |= {"ParameterList", "ParameterDict", "DataParallel", "RNNBase", "RNNCellBase"}
    assert {name for name in unknown - made_of_others if "Transformer" not in name} == set()


@pytest.mark.parametrize(
    ("spelling", "name"),
    [
        ("fft.rfft2", "rfft2"),
        ("torch.fft.rfft2", "rfft2"),
        ("fft_rfft2", "rfft2"),
        ("linalg_svd", "svd"),
        ("special_expit", "sigmoid"),
        ("torch.nn.functional.relu", "relu"),
        ("relu_", "relu"),  # in place makes no difference
        ("mm", "mm"),
    ],
)
def test_functions_have_one_name(spelling, name):
    assert catalog.canonical(spelling) == name
