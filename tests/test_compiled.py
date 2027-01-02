"""Models that TorchScript, ``torch.compile`` or ``torch.export`` made of others."""

from __future__ import annotations

import io
import threading
import warnings

import pytest

torch = pytest.importorskip("torch")
from figure_texts import boxes, words  # noqa: E402
from torch import nn  # noqa: E402

import tensorgami as tg  # noqa: E402
from tensorgami.importers import ImporterError, UnclassifiedOpWarning  # noqa: E402
from tensorgami.importers.torch import trace  # noqa: E402
from tensorgami.importers.torch.compiled import as_written  # noqa: E402
from tensorgami.vocabulary import OpCategory as C  # noqa: E402

pytestmark = [
    pytest.mark.filterwarnings("ignore::DeprecationWarning"),  # of torch.jit
    pytest.mark.filterwarnings("ignore::tensorgami.importers.UnclassifiedOpWarning"),
]


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm, self.wide, self.back = nn.LayerNorm(8), nn.Linear(8, 16), nn.Linear(16, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.back(torch.relu(self.wide(self.norm(x))))


class Model(nn.Module):
    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder, self.head = encoder, nn.Linear(8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x)).mean(1)


AS_WRITTEN = [
    "LayerNorm",
    "Linear | 8→16, ReLU",
    "Linear | 16→8",
    "+",
    "Linear | 8→2",
    "Mean pooling",
]


def loaded(module: nn.Module) -> nn.Module:
    """From a file: nothing but TorchScript is left of it."""
    file = io.BytesIO()
    torch.jit.save(torch.jit.script(module), file)
    file.seek(0)
    return torch.jit.load(file)


SCRIPTED = {
    "script": torch.jit.script,
    "trace": lambda module: torch.jit.trace(module, words()),
    "load": loaded,
}


@pytest.mark.parametrize("compiled", SCRIPTED.values(), ids=SCRIPTED)
def test_a_part_in_torchscript_is_one_box(compiled):
    net = Model(compiled(Encoder().eval()))
    with pytest.warns(
        UnclassifiedOpWarning, match="TorchScript: Encoder.*draw the model as it was"
    ):
        graph = tg.draw(net, words()).graph
    assert boxes(graph) == ["Encoder", "Linear | 8→2", "Mean pooling"]
    encoder = graph.nodes[1]
    assert encoder.category is C.LINEAR and encoder.module == "encoder"
    assert encoder.output_shapes == ((2, 8, 8),)


def test_a_frozen_part_keeps_its_mode():
    """It has no training flag any more, and can be neither switched nor restored."""
    frozen = torch.jit.freeze(torch.jit.script(Encoder().eval()))
    net = Model(frozen).train()
    with pytest.warns(UnclassifiedOpWarning, match="TorchScript"):
        graph = tg.draw(net, words()).graph
    assert len(boxes(graph)) == 3 and net.training and net.head.training


def test_a_whole_model_in_torchscript_is_one_box():
    script = torch.jit.script(Model(Encoder()).eval())
    with pytest.warns(UnclassifiedOpWarning, match="compiled by TorchScript: Model"):
        fig = tg.draw(script, words())
    assert boxes(fig.graph) == ["Model"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        named = {"Model": {"label": "the model", "category": "attention"}}
        graph = tg.draw(Model(Encoder()), words(), overrides=named, level=0).graph
    assert boxes(graph) == ["the model"]


def test_functions_in_torchscript_are_boxes_as_well():
    @torch.jit.script
    def gated(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x) * torch.sigmoid(y)

    class Gated(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a, self.b = nn.Linear(8, 8), nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return gated(self.a(x), self.b(x))

    with pytest.warns(UnclassifiedOpWarning, match=r"gated ×1.*register_operation\('gated'"):
        graph = tg.draw(Gated(), words()).graph
    assert boxes(graph) == ["Linear | 8→8", "Linear | 8→8", "gated"]
    assert len(graph.in_edges(graph.nodes[3].id)) == 2
    tg.register_operation(gated, category="activation", label="GLU")
    with pytest.warns(UnclassifiedOpWarning) as seen:
        graph = tg.draw(Gated(), words()).graph
    assert boxes(graph)[-1] == "GLU" and graph.nodes[3].category is C.ACTIVATION
    assert ["TorchScript" in str(w.message) for w in seen] == [True]


def test_a_compiled_module_may_be_hidden_in_the_model():
    """In a list, say, where ``modules()`` does not find it. And it may have other methods."""

    class Coder(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 1

        @torch.jit.export
        def decode(self, x: torch.Tensor) -> torch.Tensor:
            return x - 1

    parts = [torch.jit.script(Coder()), torch.jit.script(Encoder())]

    class Hiding(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return parts[0].decode(parts[1](parts[0](x)))

    with pytest.warns(UnclassifiedOpWarning, match="TorchScript: Coder, Encoder, decode"):
        graph = tg.draw(Hiding(), words()).graph
    assert boxes(graph) == ["Coder", "Encoder", "decode"]


def test_what_another_thread_computes_meanwhile_is_not_in_the_figure():
    other, given = torch.jit.script(Encoder().eval()), words()

    class Busy(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            thread = threading.Thread(target=other, args=(given,))
            thread.start()
            thread.join()
            return other(x).relu()

    with pytest.warns(UnclassifiedOpWarning, match="TorchScript"):
        graph = trace(Busy(), words())
    assert [n.op for n in graph.nodes] == ["input", "Encoder", "relu", "output"]


def test_activations_of_a_part_in_torchscript():
    net = Model(torch.jit.script(Encoder().eval()))
    with pytest.warns(UnclassifiedOpWarning):
        fig = tg.draw(net, words(), activations=True)
    assert fig.activations


def test_calls_into_torchscript_are_as_before():
    """Also if the model fails."""
    from torch._C import ScriptFunction, ScriptMethod

    calls = ScriptMethod.__call__, ScriptFunction.__call__
    net = Model(torch.jit.script(Encoder()))
    with pytest.warns(UnclassifiedOpWarning):
        trace(net, words())
    assert (ScriptMethod.__call__, ScriptFunction.__call__) == calls
    with pytest.raises(ImporterError):
        trace(net, torch.randn(2, 8, 5))
    assert (ScriptMethod.__call__, ScriptFunction.__call__) == calls


# --------------------------------------------------------------------------- torch.compile


@pytest.mark.parametrize("whole", [True, False])
@pytest.mark.parametrize("in_place", [True, False])
def test_torch_compile_changes_nothing_in_a_figure(whole, in_place):
    net = Model(Encoder())
    part = net if whole else net.encoder
    if in_place:
        part.compile(backend="eager")
    elif whole:
        net = torch.compile(net, backend="eager")
    else:
        net.encoder = torch.compile(net.encoder, backend="eager")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fig = tg.draw(net, words(), overrides={"encoder.wide": {"label": "wide"}})
    assert boxes(fig.graph) == [*AS_WRITTEN[:1], "wide | 8→16, ReLU", *AS_WRITTEN[2:]]
    assert {(g.module, g.type_name) for g in fig.graph.groups} == {
        *(("", "Model"), ("encoder", "Encoder"))
    }
    with as_written(net):  # where nothing of it runs
        assert all(module._compiled_call_impl is None for module in net.modules())
    if in_place:
        assert part._compiled_call_impl is not None  # it stays compiled
    else:
        compiled = net if whole else net.encoder
        assert "forward" in vars(compiled) and compiled._orig_mod is not None


def test_weights_of_a_compiled_module_have_their_own_names():
    class Scaled(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.ones(8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.scale

    net = nn.Sequential(nn.Linear(8, 8), torch.compile(Scaled(), backend="eager"))
    scaled = trace(net, words()).nodes[-2]
    assert scaled.params["weights"] == ("1.scale",)


# --------------------------------------------------------------------------- torch.export


def test_an_exported_program_is_drawn_layer_by_layer():
    """It has functions in place of modules, with the same sizes."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        program = torch.export.export(Model(Encoder()).eval(), (words(),))
    for model in (program, program.module()):
        graph = tg.draw(model, words()).graph
        assert boxes(graph) == AS_WRITTEN
        assert [n.category for n in graph.nodes[1:4]] == [C.NORM, C.LINEAR, C.LINEAR]
