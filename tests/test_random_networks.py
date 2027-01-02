"""Every network gets a sound figure, also one that looks like no other (no torch needed).

If one fails, its name says which it is: ``any_network(17)``, say. To look at it, draw the graph
with ``get_view("block").draw(...)`` as below."""

from __future__ import annotations

from itertools import product

import pytest
from figure_checks import check_figure
from fold_checks import check_copies, check_loops
from layout_checks import check_scene
from random_networks import any_network, encoder_decoder, looping_network, recurrent_network

from tensorgami.ir import Graph
from tensorgami.layout import Direction, LayoutOptions
from tensorgami.style import load_theme
from tensorgami.transforms import simplify
from tensorgami.views import get_view


def loops(seed: int) -> Graph:
    return looping_network(seed)[0]


@pytest.mark.parametrize(
    ("make", "seed"),
    [
        *((any_network, seed) for seed in range(2)),
        *((encoder_decoder, seed) for seed in (4, 10)),
        *((recurrent_network, seed) for seed in range(2)),
        *((loops, seed) for seed in range(2)),
    ],
)
def test_random_networks_keep_the_invariants(make, seed):
    """No overlaps, no wire through a box, no two tensors on one line, no endless rows…: in
    both directions, in level boxes and upright ones, folded as far as each level goes. And what
    is hidden at the layer level is no more than bookkeeping."""
    graph = make(seed)
    check_figure(graph, simplify(graph, fold_layers=False, fold_time=False))
    for style, direction, level in product(("default", "origami"), Direction, (1, 2, 3)):
        theme = load_theme(style)
        options = LayoutOptions(direction=direction, wrap_width=900, wrap_height=900)
        shown, scene = get_view("block").draw(graph, theme, level=level, options=options)
        try:
            check_scene(scene, shown, theme)
            length = scene.width if direction is Direction.LEFT_RIGHT else scene.height
            assert length <= 2000, f"{length:.0f} px long"
        except AssertionError as error:
            raise AssertionError(f"{style}, {direction}, level {level}: {error}") from error


def test_random_loops_are_folded_true_to_the_network():
    """Whether they are regular or have something odd about them, one drawn for N shows what the
    N do. And a regular one that is worth a frame is folded as it was made."""
    for seed, regular in product(range(60), (True, False)):
        graph, kind, n, boxes = looping_network(seed, regular=regular)
        try:
            check_loops(graph)
            check_copies(graph)
            if regular and (n - 1) * boxes >= 10:
                found = {(g.count, g.repeat) for g in simplify(graph).groups}
                assert (n, kind) in found, f"no {kind} ×{n}"
        except AssertionError as error:
            name = f"looping_network({seed}, regular={regular})"
            raise AssertionError(f"{name}: {error}") from error
