"""PyTorch importer (ADR-0003) on the reference models and on targeted edge cases."""

from __future__ import annotations

import importlib
import warnings

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from models import REFERENCE  # noqa: E402
from models.convlstm import ConvLSTMCell, ConvLSTMForecaster  # noqa: E402
from models.handwritten import Net, Prediction, Result, Returns  # noqa: E402

from tensorgami.importers import ImporterError, UnclassifiedOpWarning  # noqa: E402
from tensorgami.importers.torch import TorchImporter, catalog, trace  # noqa: E402
from tensorgami.importers.torch.nested import labelled  # noqa: E402
from tensorgami.vocabulary import EdgeKind, OpCategory  # noqa: E402


def run(name: str, **options):
    make, example = REFERENCE[name]
    model = make()
    return model, trace(model, example(), **options)


def ops(graph, op: str):
    return [n for n in graph.nodes if n.op == op]


# --------------------------------------------------------------------------- all families


def test_tracing_leaves_the_model_untouched():
    make, example = REFERENCE["cnn"]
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


# --------------------------------------------------------------------------- per family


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


def test_vae_sampling_is_a_source_and_outputs_are_labelled():
    _, g = run("vae")
    (noise,) = ops(g, "randn_like")
    assert noise.category is OpCategory.STOCHASTIC
    assert g.in_edges(noise.id) == ()
    assert [e.kind for e in g.out_edges(noise.id)] == [EdgeKind.STOCHASTIC]
    scale = ops(g, "mul")[0]  # 0.5 * logvar: arithmetic with a number, not a merge
    assert scale.category is OpCategory.OTHER
    assert [n.label for n in g.outputs] == ["output 0", "output 1", "output 2"]


# --------------------------------------------------------------------------- options


def test_custom_module_as_single_operation():
    g = trace(ConvLSTMForecaster(), torch.randn(1, 3, 1, 8, 8), leaf_types=(ConvLSTMCell,))
    cells = ops(g, "ConvLSTMCell")
    assert len(cells) == 6 and len(g.groups) == 1  # 2 layers × 3 steps, no inner groups
    assert all(c.category is OpCategory.RECURRENT for c in cells)
    assert [c.call_index for c in cells if c.module == "cells.0"] == [0, 1, 2]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"x": {"colour": "red"}}, "unknown keys"),
        ({"x": {"leaf": "yes"}}, "True or False"),
        ({"x": "conv"}, "must be a dict"),
    ],
)
def test_invalid_overrides_are_explained(overrides, message):
    with pytest.raises(ImporterError, match=message):
        TorchImporter(overrides=overrides)


@pytest.mark.parametrize(
    ("pack", "names"),
    [
        (lambda a, b: (a, b), ["output 0", "output 1"]),
        (Result, ["logits", "hidden"]),  # a data class, as in transformers
    ],
)
@pytest.mark.filterwarnings("error::tensorgami.importers.UnclassifiedOpWarning")
def test_outputs_are_found_in_any_container(pack, names):
    graph = trace(Returns(pack), torch.randn(2, 32))
    assert [n.label for n in graph.outputs] == names
    assert all(graph.in_edges(n.id) for n in graph.outputs)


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


def test_channel_mismatch_is_explained():
    """E.g. a pix2pix discriminator, which sees two images stacked along the channels."""
    model = nn.Sequential(nn.Conv2d(6, 8, 3), nn.ReLU())
    with pytest.raises(ImporterError) as info:
        trace(model, torch.randn(1, 3, 16, 16))
    text = str(info.value)
    assert "expects 6 input channels but gets 3" in text and "torch.cat([a, b], 1)" in text
    assert "batch dimension" not in text  # the specific hint replaces the generic one


def test_summary_lists_operations():
    text = run("lstm")[1].summary()
    assert text.splitlines()[0] == "LSTMClassifier: 5 nodes, 4 edges, 1 groups"
    assert "LSTM" in text and "1×5×32 (+2)" in text


def test_meta_device_model_traces_without_real_computation():
    """Verify that models on the meta device trace cleanly with regular example inputs (NFR5)."""
    make_cnn, example = REFERENCE["cnn"]
    model = make_cnn().to("meta")
    graph = trace(model, example())
    assert graph.nodes
    assert ops(graph, "Conv2d")


# --------------------------------------------------------------------------- the catalogue


def test_the_catalogue_knows_the_functions_of_pytorch():
    """All that a trace can see, in whichever version this is."""
    seen = torch.overrides.get_testing_overrides()
    for space, prefix in {"nn.functional": "", "fft": "fft_", "linalg": "linalg_"}.items():
        functions = vars(importlib.import_module(f"torch.{space}"))
        names = [n for n, f in functions.items() if callable(f) and f in seen and n[0] != "_"]
        known = {n: catalog.function_category(catalog.canonical(prefix + n), 1)[1] for n in names}
        unknown = [n for n in names if not known[n] and "has_torch_function" not in n]
        assert len(names) > 15 and not unknown
