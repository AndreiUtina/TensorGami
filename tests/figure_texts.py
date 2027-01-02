"""What the boxes of a figure say, for tests that compare it with what a small network does."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from figure_checks import check_figure
from models.handwritten import Net
from torch import nn

from tensorgami.importers.torch import trace
from tensorgami.ir import Graph, Node
from tensorgami.layout.labels import Labeler
from tensorgami.transforms import simplify
from tensorgami.vocabulary import OpCategory as C


def says(node: Node) -> str:
    text = Labeler().describe(node)
    return " | ".join(filter(None, (text.label, text.detail)))


def boxes(graph: Graph) -> list[str]:
    """The texts of all boxes but the inputs and outputs."""
    return [says(n) for n in graph.nodes if n.category is not C.IO]


def drawn(net: nn.Module, *inputs: Any) -> Graph:
    """The layer level, compared with the trace."""
    torch.manual_seed(1)
    graph = trace(net.eval(), inputs)
    check_figure(graph, simplify(graph, fold_layers=False, fold_time=False))
    return simplify(graph)


def words() -> torch.Tensor:
    return torch.randn(2, 8, 8)


def weight(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.ones(shape))


def own(name: str, run: Callable[..., Any], **parts: nn.Module | nn.Parameter) -> nn.Module:
    """A module of the user's own: its class has this name, and its ``forward`` is ``run``."""
    return type(name, (Net,), {})(run, **parts)
