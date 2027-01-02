"""The test networks (``models/zoo.py``): kinds of network Tensorgami was not tuned for. Each
folds only what repeats, keeps the invariants of the layout and fits the page. Nine are drawn here;
to try another, add its name to :data:`NETWORKS`."""

from __future__ import annotations

import dataclasses
import warnings

import pytest

torch = pytest.importorskip("torch")

from figure_checks import check_figure  # noqa: E402
from fold_checks import check_copies, check_loops  # noqa: E402
from layout_checks import check_patches, check_scene  # noqa: E402
from models.zoo import ZOO  # noqa: E402

import tensorgami as tg  # noqa: E402
from tensorgami.importers.torch import trace  # noqa: E402
from tensorgami.ir import LOOP, VOLUME  # noqa: E402
from tensorgami.layout import Direction, LayoutOptions, layout  # noqa: E402
from tensorgami.style import load_theme  # noqa: E402
from tensorgami.transforms import simplify  # noqa: E402
from tensorgami.vocabulary import OpCategory  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::tensorgami.importers.UnclassifiedOpWarning")

#: px, along the flow: what no figure at its natural size may exceed
LONGEST = 2000


#: Of all kinds of network in ``ZOO`` those that together need every rule
NETWORKS = ("gcn", "fno", "moe", "video", "diffusion_unet", "t5", "mamba", "mixtral")
#: Graphs and frequencies are all that they are about: no box of theirs is just some operation
NAMED = {"gcn", "fno"}


def network(name: str) -> tuple[torch.nn.Module, object]:
    """One of the test networks, and an input for it."""
    if ZOO[name].library:
        pytest.importorskip(ZOO[name].library)
    torch.manual_seed(0)
    return ZOO[name].make(), ZOO[name].example()


def drawn(name: str, **options) -> tg.Figure:
    return tg.draw(*network(name), **{**ZOO[name].options, **options})


@pytest.mark.parametrize("name", [*NETWORKS, "swin_t-stages"])
def test_every_network_is_drawn_and_only_true_copies_fold(name):
    fig = drawn(name)
    once = [g for g in fig.graph.groups if g.count > 1]
    assert {g.id: g.count for g in once if g.type_name != LOOP} == ZOO[name].stacks
    assert tuple(f"{g.count} {g.repeat}" for g in once if g.type_name == LOOP) == ZOO[name].loops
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


@pytest.mark.parametrize("name", ["gcn", "moe", "diffusion_unet", "mamba"])
def test_figures_are_true_to_the_network(name):
    """Though they fold its loops and hide its bookkeeping. And few boxes of a figure are just
    some operation, which says nothing about the network."""
    graph = trace(*network(name))
    check_loops(graph)
    check_copies(graph)
    check_figure(graph, simplify(graph, fold_layers=False, fold_time=False))
    shown = simplify(graph).nodes
    unnamed = sum(n.category is OpCategory.OTHER for n in shown) / len(shown)
    assert unnamed <= (0 if name in NAMED else 0.2)


@pytest.mark.parametrize("name", ["diffusion_unet", "mamba"])
def test_every_network_fits_the_width_of_a_page(name):
    """With box names of at least 7 pt, the smallest that are easy to read in print."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", "at 7 in wide")
        fig = drawn(name, width="7in", level="auto")
    check_scene(fig.scene, fig.graph, fig.style)
    check_patches(fig.scene, fig.style)
    assert fig.inches[0] == 7.0 and fig.inches[1] <= 9.0 + 1e-9
