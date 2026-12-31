"""The test networks (``models/zoo.py``): kinds of network Tensorgami was not tuned for. Every
one is drawn, folds only what repeats, keeps the invariants of the layout and fits the page."""

from __future__ import annotations

import dataclasses
import warnings

import pytest

torch = pytest.importorskip("torch")

from layout_checks import check_patches, check_scene  # noqa: E402
from models.zoo import ZOO  # noqa: E402

import tensorgami as tg  # noqa: E402
from tensorgami.ir import VOLUME  # noqa: E402
from tensorgami.layout import Direction, LayoutOptions, layout  # noqa: E402
from tensorgami.style import load_theme  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::tensorgami.importers.UnclassifiedOpWarning")

#: px, along the flow: what no figure at its natural size may exceed
LONGEST = 2000

#: no module to close holds what makes these large: 28 parallel branches of sines and cosines,
#: and a loop written out (packages 5 and 4 of docs/plan-0.3.0.md)
TOO_LARGE_FOR_A_PAGE = {"nerf", "neural_ode"}


def drawn(name: str, **options) -> tg.Figure:
    network = ZOO[name]
    if network.library:
        pytest.importorskip(network.library)
    torch.manual_seed(0)
    return tg.draw(network.make(), network.example(), **{**network.options, **options})


@pytest.mark.parametrize("name", ZOO)
def test_every_network_is_drawn_and_only_true_copies_fold(name):
    fig = drawn(name)
    assert {g.id: g.count for g in fig.graph.groups if g.count > 1} == ZOO[name].stacks
    check_scene(fig.scene, fig.graph, fig.style)
    check_patches(fig.scene, fig.style)
    assert fig.scene.width <= LONGEST
    if any(VOLUME in n.params for n in fig.graph.nodes):
        return  # the volume view: always left → right, without shapes on the wires
    vertical = dataclasses.replace(LayoutOptions.for_style(fig.style), direction="TB")
    others = [(fig.style, vertical)]
    for style in map(load_theme, ("origami", "origami-extended")):
        others.append((style, LayoutOptions.for_style(style)))
    for style, options in others:
        scene = layout(fig.graph, style, options)
        check_scene(scene, fig.graph, style)
        if style is fig.style:
            check_patches(scene, style)
        left_right = options.direction is Direction.LEFT_RIGHT
        assert (scene.width if left_right else scene.height) <= LONGEST


@pytest.mark.parametrize("name", [name for name in ZOO if not name.endswith("-stages")])
def test_every_network_fits_the_width_of_a_page(name):
    """With box names of at least 7 pt, the smallest that are easy to read in print."""
    if name in TOO_LARGE_FOR_A_PAGE:
        with pytest.warns(UserWarning, match="small in print"):
            drawn(name, width="7in", level="auto")
        return
    with warnings.catch_warnings():
        warnings.filterwarnings("error", "at 7 in wide")
        fig = drawn(name, width="7in", level="auto")
    check_scene(fig.scene, fig.graph, fig.style)
    check_patches(fig.scene, fig.style)
    assert fig.inches[0] == 7.0 and fig.inches[1] <= 9.0
