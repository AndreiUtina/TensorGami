"""The test networks (``models/zoo.py``): kinds of network Tensorgami was not tuned for. Every
one is drawn, folds only what repeats, and keeps the invariants of the layout."""

from __future__ import annotations

import dataclasses

import pytest

torch = pytest.importorskip("torch")

from layout_checks import check_scene  # noqa: E402
from models.zoo import ZOO  # noqa: E402

import tensorgami as tg  # noqa: E402
from tensorgami.ir import VOLUME  # noqa: E402
from tensorgami.layout import LayoutOptions, layout  # noqa: E402
from tensorgami.style import load_theme  # noqa: E402


@pytest.mark.filterwarnings("ignore::tensorgami.importers.UnclassifiedOpWarning")
@pytest.mark.parametrize("name", ZOO)
def test_every_network_is_drawn_and_only_true_copies_fold(name):
    network = ZOO[name]
    if network.library:
        pytest.importorskip(network.library)
    torch.manual_seed(0)
    fig = tg.draw(network.make(), network.example(), **network.options)
    assert {g.id: g.count for g in fig.graph.groups if g.count > 1} == network.stacks
    check_scene(fig.scene, fig.graph, fig.style)
    if any(VOLUME in n.params for n in fig.graph.nodes):
        return  # the volume view: always left → right, without shapes on the wires
    vertical = dataclasses.replace(LayoutOptions.for_style(fig.style), direction="TB")
    others = [(fig.style, vertical)]
    for style in map(load_theme, ("origami", "origami-extended")):
        others.append((style, LayoutOptions.for_style(style)))
    for style, options in others:
        check_scene(layout(fig.graph, style, options), fig.graph, style)
