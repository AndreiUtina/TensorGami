"""The test networks (``models/zoo.py``): kinds of network Tensorgami was not tuned for. Every
one is drawn, folds only what repeats, and keeps the invariants of the layout."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from layout_checks import check_scene  # noqa: E402
from models.zoo import ZOO  # noqa: E402

import tensorgami as tg  # noqa: E402

#: a wire still passes through a box here (docs/plan-0.3.0.md, package 2)
CROSSED = ("diffusion_unet", "densenet121", "mixtral", "t5")


@pytest.mark.filterwarnings("ignore::tensorgami.importers.UnclassifiedOpWarning")
@pytest.mark.parametrize("name", ZOO)
def test_every_network_is_drawn_and_only_true_copies_fold(name):
    network = ZOO[name]
    if network.library:
        pytest.importorskip(network.library)
    torch.manual_seed(0)
    fig = tg.draw(network.make(), network.example(), **network.options)
    assert {g.id: g.count for g in fig.graph.groups if g.count > 1} == network.stacks
    if name in CROSSED:  # once this no longer raises, the name can go from the list
        with pytest.raises(AssertionError, match="crosses node"):
            check_scene(fig.scene, fig.graph, fig.style)
    else:
        check_scene(fig.scene, fig.graph, fig.style)
