"""Models that TorchScript, ``torch.compile`` or ``torch.export`` made of others."""

from __future__ import annotations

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


def test_a_frozen_part_keeps_its_mode():
    """It has no training flag any more, and can be neither switched nor restored."""
    frozen = torch.jit.freeze(torch.jit.script(Encoder().eval()))
    net = Model(frozen).train()
    with pytest.warns(UnclassifiedOpWarning, match="TorchScript"):
        graph = tg.draw(net, words()).graph
    assert len(boxes(graph)) == 3 and net.training and net.head.training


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


def test_torch_compile_changes_nothing_in_a_figure():
    net = Model(Encoder())
    net.encoder.compile(backend="eager")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fig = tg.draw(net, words(), overrides={"encoder.wide": {"label": "wide"}})
    assert boxes(fig.graph) == [*AS_WRITTEN[:1], "wide | 8→16, ReLU", *AS_WRITTEN[2:]]
    assert {(g.module, g.type_name) for g in fig.graph.groups} == {
        *(("", "Model"), ("encoder", "Encoder"))
    }
    with as_written(net):  # where nothing of it runs
        assert all(module._compiled_call_impl is None for module in net.modules())
    assert net.encoder._compiled_call_impl is not None  # it stays compiled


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
